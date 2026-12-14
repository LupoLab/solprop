# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The reference backend's nonlinear pass on the crystal route (SEP 8 section 6.7).

:class:`CrystalPass` evaluates the nonlinear source of a crystal problem's two-branch
state: the quadratic polarisation and, when the tables carry a Kerr coefficient, the
isotropic Kerr term of SEP 8 section 4.10. It owns no physics: the branch field map,
the sample mask, the laboratory tensor and the Kerr coefficient are the route's tables
(:class:`~solprop.translate.crystal_tables.CrystalTables`), the prefactor is the
compiled responses', and the contractions are
:func:`~solprop.nonlinear.quadratic.contract_quadratic` and
:func:`~solprop.nonlinear.quadratic.contract_cubic` on a field grid, and on an
envelope grid :func:`~solprop.nonlinear.quadratic.contract_quadratic_envelope` and
:func:`~solprop.nonlinear.quadratic.contract_cubic_envelope` with the tables' carrier
(SEP 8 section 4.9). One evaluation:

1. synthesises the laboratory spectrum ``E~_k = sum_j F[c, k, j, b] a_j`` one
   component at a time into a component-major scratch;
2. takes each component to the laboratory nodes with the inverse transverse transform
   (none on the plane wave);
3. per chunk of nodes, takes the three components to the fine time grid with the pad
   scale, contracts the tensor, adds the Kerr term ``eps0 chi3 (E.E) E`` when its
   coefficient is not zero, applies the temporal window, and transforms back and
   crops into the scratch, with the transforms of the grid kind;
4. takes each component back to the stored columns with the forward transverse
   transform, and projects onto the branches with the same field map,
   ``sum_k F[c, k, j, b] P~_k`` (section 4.3);
5. normalises with the prefactor ``-i omega crop / (2 eps0 c)`` and returns to the
   interaction picture
   (:func:`~solprop.backends.numpy_ref.passes.stepping.stage_output`).

Every array is in the kernel's convention (``docs/dev/conventions.md`` section 2):
raw forward transforms, inverse ones divided by their length, the stored transverse
axis ``k^(s) = -q``, columns with x fastest. On an envelope grid the fine signals are
the envelopes of the field and the polarisation about the carrier, ``E = Re(A c)``
with ``c = exp(+i omega0 t)``. The envelope cores leave content at and below the zero
absolute frequency, which the field map removes at the projection: it is zero outside
the active band, which lies above zero.
"""

import math
import operator
from typing import Literal

import numpy as np
from jaxtyping import Bool, Complex, Float, Inexact

from solprop import fourier
from solprop.backends.crystal_statistics import (
    MaskShares,
    crystal_energy,
    off_mask_energy,
)
from solprop.backends.node_chunk import crystal_node_bytes
from solprop.backends.numpy_ref.passes.stepping import stage_output
from solprop.backends.numpy_ref.passes.transforms import to_frequency, to_time
from solprop.exceptions import BackendError
from solprop.fourier import GridKind
from solprop.nonlinear.quadratic import (
    contract_cubic,
    contract_cubic_envelope,
    contract_quadratic,
    contract_quadratic_envelope,
)
from solprop.translate.crystal_envelope import LATTICE_TOLERANCE
from solprop.translate.problem import PropagationProblem
from solprop.translate.routes import crystal_tables_of, route_name

__all__ = [
    "CRYSTAL_LEDGER_ROWS",
    "CrystalPass",
    "MaskShares",
    "crystal_energy",
    "crystal_ledger",
    "off_mask_energy",
]

CRYSTAL_LEDGER_ROWS = (
    "crystal_scratch",
    "crystal_node_buffers",
    "crystal_projection",
    "crystal_absorber",
    "crystal_split_transient",
    "crystal_tables",
    "crystal_operator",
    "crystal_prefactor",
)
"""The crystal route's memory-ledger rows, named on every route.

Grouped by lifetime (:func:`crystal_ledger`): first the buffers a stage allocates and
frees, the source pass's in the order it holds them (the scratch, the node buffers,
the projection), then the in-stage absorber term, which is formed before them and held
beside them, and exists only when an absorber acts in-stage; then the split step's
transient, which an accepted step's finish allocates and frees under the split scheme;
then the arrays the route holds for the whole run (its tables, operator and
prefactor)."""


class CrystalPass:
    r"""Evaluate the nonlinear source of a crystal route's branch amplitudes.

    Built once per run from a validated crystal problem. The per-stage methods
    validate nothing: they call NumPy, the temporal transforms and the unchecked
    contraction core only.

    The pass never holds a fine-grid volume. The figures below are a field grid's;
    on an envelope grid the node buffers are complex. Per (column, bin) it holds the
    component-major scratch, three complex values (48 B); the transverse transforms
    run in place on it, and the projection adds the two-branch result (32 B) beside
    it. Per node of a chunk it holds the three field components, the core's six
    products and the three polarisation components: 12 ``n_to`` reals
    (96 ``n_to`` B), the core's peak with its input. The temporal transforms' fine
    spectra, three ``n_to // 2 + 1`` complex values per node, are held only outside
    the contraction, beside at most two fine-grid arrays, so they do not raise that
    peak. The Kerr term, when present, is added once the core's products are freed:
    its ``E.E`` and one product (2 ``n_to`` reals) beside the field and the
    polarisation, 8 ``n_to`` reals in all, so it does not raise that peak either.
    Measured with :mod:`tracemalloc` on a 16 x 8 grid with ``n_to = 512`` and
    129 bins, at chunks of 1 and 16 nodes:

    - :meth:`polarisation` peaks at 48 B per (column, bin) plus 12.0 to 12.6 ``n_to``
      reals per node of the chunk;
    - :meth:`project` at 80 B per (column, bin), the scratch its caller holds and the
      result, plus 26 KiB of the einsum's buffers, whatever the size;
    - :meth:`evaluate` at 96 B per (column, bin) once the scratch is freed: the
      branch result (32 B) and the temporaries of
      :func:`~solprop.backends.numpy_ref.passes.stepping.stage_output` (64 B); or at
      the polarisation's peak, when the chunk's node buffers exceed 48 B per
      (column, bin).

    Parameters
    ----------
    problem : PropagationProblem
        A crystal problem: its route carries the tables, its grids the crop indices,
        the pad scale and the temporal window, and its transform the transverse
        geometry (``None`` on the plane wave).
    node_chunk : int
        The nodes taken to the fine time grid together, a positive integer (a NumPy
        integer is accepted, a ``bool`` is not). A chunk larger than the number of
        nodes takes them all at once. The result depends on the chunk at rounding
        level, within the bound of one temporal transform pair: the transform
        library computes batched rows in pairs and an odd row by another path,
        whose last bits differ. Equal chunks give identical bits. Results taken
        with different chunks, as after a resume under another memory budget,
        compare to a rounding bound, not exactly.

    Raises
    ------
    BackendError
        If the problem's route is not a crystal route, or `node_chunk` is not a
        positive integer.

    Examples
    --------
    A plane wave in a uniaxial crystal with ``d22`` alone, one node; a state on the
    mask gives a source on the mask only:

    >>> import numpy as np
    >>> from solprop.backends.numpy_ref.crystal_pass import CrystalPass
    >>> from solprop.crystal import (
    ...     CrystalFrame, CrystalMedium, CrystalOrientation, CrystalThresholds)
    >>> from solprop.grid import FieldGrid, PlaneWaveGrid
    >>> from solprop.physdata import SellmeierGlass
    >>> from solprop.stepper import PIController
    >>> from solprop.translate.crystal_assembly import assemble_crystal
    >>> from solprop.translate.routes import crystal_tables_of
    >>> def constant(n):
    ...     return SellmeierGlass(
    ...         name="test", source="constant", wavelength_range=(2e-7, 5e-6),
    ...         citation="a dispersionless index", poles=((n**2 - 1.0, 0.0),))
    >>> d = np.zeros((3, 6))
    >>> d[1, 1] = 2e-12  # d22, m/V
    >>> medium = CrystalMedium.uniaxial(
    ...     ordinary=constant(1.6), extraordinary=constant(1.5), chi2=d, form="d",
    ...     source="a test tensor", symmetry_tolerance=0.0)
    >>> thresholds = CrystalThresholds(  # illustrative values: SEP 8 sets none yet
    ...     cutoff_fraction=0.05, separation_margin=1e-3, angular_margin=0.05,
    ...     birefringence_tolerance=1e-4, n_band_samples=16, anchor_tolerance=1e-3,
    ...     sign_bound=0.5, product_margin=0.5)
    >>> grid = FieldGrid.from_limits(1e-3, 1e-6, (5e-7, 2e-6), 1e-13)
    >>> orientation = CrystalOrientation.from_wave_normal(0.5, 0.0)
    >>> problem, _ = assemble_crystal(
    ...     grid, PlaneWaveGrid(), medium, orientation,
    ...     np.zeros((1, 2, grid.n_omega), complex),
    ...     frame=CrystalFrame.direct(5.4e-9), thresholds=thresholds,
    ...     controller=PIController(rtol=1e-6, atol=1e-12), save_planes=[1e-3],
    ...     dz_max=1e-4, dz_init=1e-5)
    >>> admitted = crystal_tables_of(problem.route).admitted
    >>> state = np.where(admitted[:, None, :], 1e8 + 0j, 0.0) * np.ones((1, 2, 1))
    >>> crystal_pass = CrystalPass(problem, node_chunk=1)
    >>> crystal_pass.polarisation(state).shape
    (3, 1, 129)
    >>> source = crystal_pass.evaluate(
    ...     state, problem.responses.prefactor_constant, np.ones(grid.n_omega),
    ...     np.ones_like(state))
    >>> bool(np.any(source != 0)), bool(np.all(source[..., ~admitted[0]] == 0))
    (True, True)
    """

    def __init__(
        self, problem: PropagationProblem, *, node_chunk: int | np.integer
    ) -> None:
        tables = crystal_tables_of(problem.route)
        if tables is None:
            msg = (
                "CrystalPass needs a crystal route, got the "
                f"{route_name(problem.route)} route"
            )
            raise BackendError(msg)
        if isinstance(node_chunk, bool) or not _is_positive_index(node_chunk):
            msg = f"node_chunk must be a positive integer, got {node_chunk!r}"
            raise BackendError(msg)
        grids = problem.grids
        geometry = problem.transform.geometry
        self._field_map = tables.field_map
        self._d_lab = tables.d_lab
        self._chi3 = tables.chi3
        # The grid kind selects the temporal transforms and the cores: on an envelope
        # grid the tables carry the carrier exp(+i omega0 t) on the fine axis and say
        # whether the Kerr term's +/- 2 omega0 groups are formed; on a field grid the
        # carrier is None (the problem's contract ties the two).
        self._kind: GridKind = problem.grid_kind
        self._carrier = tables.carrier
        self._kerr_harmonics = tables.kerr_harmonics
        self._crop_index = grids.crop_index
        self._n_to = grids.n_to
        self._omega0 = grids.omega0
        self._dt_fine = grids.dt_fine
        self._pad_scale = grids.pad_scale
        self._t_window = grids.t_window_fine
        self._node_chunk = operator.index(node_chunk)
        # The stored columns are (y, x) with x fastest; the geometry's shape is
        # (n_x, n_y). The plane wave has no transverse axis and no transform.
        self._transverse = (
            None if geometry is None else (geometry.shape[1], geometry.shape[0])
        )
        self._admitted = tables.admitted[:, None, :]
        # For the mask diagnostic alone: the band, the transverse weights of a sum
        # over nodes and over columns.
        self._active = grids.active_mask
        self._column_weight = tables.column_weight
        self._node_weight = np.ones(1) if geometry is None else geometry.spatial_weights
        # The in-stage absorbers' factors on the field: each rate is a power rate,
        # so the amplitude takes half of it. The node collar is in-stage under both
        # schemes; the temporal collar only under the "nonlinear" one, the other
        # applying it to the accepted state.
        responses = problem.responses
        collar = None if geometry is None else geometry.absorber_rate
        self._collar_factor = (
            -0.5 * collar[:, None, None]
            if collar is not None and bool(np.any(collar))
            else None
        )
        temporal = responses.temporal_absorber_fine
        self._temporal_factor = (
            -0.5 * temporal
            if temporal is not None and responses.absorber_scheme == "nonlinear"
            else None
        )

    @property
    def absorbing(self) -> bool:  # numpydoc ignore=RT01
        """Whether an absorber acts in-stage, so :meth:`absorber_term` is not ``None``.

        The node collar, under either scheme, or the temporal collar under the
        ``"nonlinear"`` one.
        """
        return self._collar_factor is not None or self._temporal_factor is not None

    def polarisation(
        self, lab: Complex[np.ndarray, "n_modes 2 n_omega"]
    ) -> Complex[np.ndarray, "3 n_modes n_omega"]:
        """Return the polarisation spectrum of a two-branch state.

        Synthesis, the transverse and temporal inverse transforms, the contraction
        and the Kerr term (when the tables carry one) times the temporal window, and
        the forward transforms and crop (SEP 8 section 6.7, steps 1 to 3 and the
        transforms of step 4).

        Parameters
        ----------
        lab : numpy.ndarray
            The branch amplitudes in the laboratory picture, complex128, shape
            ``(n_modes, 2, n_omega)``, in V/m (equal-flux, SEP 8 section 4.4), zero
            off the mask.

        Returns
        -------
        numpy.ndarray
            ``P~`` on the coarse grid, complex128, shape ``(3, n_modes, n_omega)``,
            component-major: the raw forward transforms of the polarisation in
            C/m^2, cropped with no scale (the crop scale is in the prefactor). It is
            the pass's scratch, 48 B per (column, bin), a new array.
        """
        scratch = self._synthesise(lab)
        for first in range(0, len(lab), self._node_chunk):
            rows = slice(first, first + self._node_chunk)
            polarisation = self._node_polarisation(scratch, rows)
            scratch[:, rows] = to_frequency(
                polarisation, self._crop_index, kind=self._kind
            ).transpose(1, 0, 2)
            # Freed here, so that it does not survive into the next chunk beside its
            # field and products.
            del polarisation
        self._to_columns(scratch)
        return scratch

    def _synthesise(
        self, lab: Complex[np.ndarray, "n_modes 2 n_omega"]
    ) -> Complex[np.ndarray, "3 n_modes n_omega"]:
        """Return the laboratory field's spectrum per node, the pass's scratch.

        Synthesis through the field map, then the inverse transverse transform in
        place: component-major, 48 B per (column, bin), a new array.
        """
        n_modes, _, n_omega = lab.shape
        scratch = np.empty((3, n_modes, n_omega), dtype=np.complex128)
        for component in range(3):
            np.einsum(
                "cjb,cjb->cb",
                self._field_map[:, component],
                lab,
                out=scratch[component],
            )
        shape = self._transverse
        if shape is not None:
            for component in range(3):
                # In place (`out` is the input): an assigned result would hold two
                # component volumes, one per axis of the transform, beside the scratch.
                view = scratch[component].reshape(*shape, n_omega)
                np.fft.ifft2(view, axes=(0, 1), out=view)
        return scratch

    def _node_polarisation(
        self, scratch: Complex[np.ndarray, "3 n_modes n_omega"], rows: slice
    ) -> Inexact[np.ndarray, "n_nodes 3 n_to"]:
        """Return the windowed polarisation in time of a chunk of nodes, C/m^2.

        The field to the fine time grid times the pad scale, the contraction, the
        Kerr term when the tables carry one, and the temporal window. The field and
        its products are freed at the return, so only the polarisation leaves. On a
        field grid the field and the polarisation are real; on an envelope grid they
        are the complex envelopes, and the cores take the carrier (SEP 8 section 4.9).
        """
        field = to_time(
            scratch[:, rows].transpose(1, 0, 2),
            self._crop_index,
            self._n_to,
            kind=self._kind,
        )
        # In place: a scaled copy would be one more fine-grid volume per node. The
        # scale makes `field` the physical field, so each term is formed at the field's
        # own power: the cubic needs it as much as the quadratic does.
        field *= self._pad_scale
        carrier = self._carrier
        if carrier is None:
            polarisation = contract_quadratic(self._d_lab, field)
            if self._chi3 != 0.0:
                # Added in place once the quadratic core's products are freed: E.E and
                # one product beside the field and the polarisation, 8 n_to reals per
                # node against the core's 12. Skipped at 0.0, so that a run without the
                # term keeps its bits.
                contract_cubic(self._chi3, field, out=polarisation)
        else:
            # 2 P c* less its one group at strictly negative frequencies: what it
            # holds at and below the zero frequency is removed by the field map at the
            # projection, which is zero outside the active band.
            polarisation = contract_quadratic_envelope(self._d_lab, field, carrier)
            if self._chi3 != 0.0:
                contract_cubic_envelope(
                    self._chi3,
                    field,
                    carrier,
                    harmonics=self._kerr_harmonics,
                    out=polarisation,
                )
        polarisation *= self._t_window
        return polarisation

    def _to_columns(self, scratch: Complex[np.ndarray, "3 n_modes n_omega"]) -> None:
        """Take a node-major scratch back to the stored columns, in place."""
        shape = self._transverse
        if shape is None:
            return
        n_omega = scratch.shape[-1]
        for component in range(3):
            view = scratch[component].reshape(*shape, n_omega)
            np.fft.fft2(view, axes=(0, 1), out=view)

    def project(
        self, polarisation: Complex[np.ndarray, "3 n_modes n_omega"]
    ) -> Complex[np.ndarray, "n_modes 2 n_omega"]:
        """Project a polarisation spectrum onto the two branches.

        ``sum_k F[c, k, j, b] P~_k[c, b]``: the transpose of the synthesis, with the
        same real field map (SEP 8 section 4.3). Zero off the mask, where the field
        map is.

        Parameters
        ----------
        polarisation : numpy.ndarray
            ``P~`` from :meth:`polarisation`, complex128, shape
            ``(3, n_modes, n_omega)``, in the unit it carries there.

        Returns
        -------
        numpy.ndarray
            The projection, complex128, shape ``(n_modes, 2, n_omega)``, in the unit of
            `polarisation`.
        """
        return np.einsum("ckjb,kcb->cjb", self._field_map, polarisation)

    def absorber_term(
        self,
        lab: Complex[np.ndarray, "n_modes 2 n_omega"],
        *,
        channel: Literal["node_collar", "temporal"] | None = None,
    ) -> Complex[np.ndarray, "n_modes 2 n_omega"] | None:
        """Return the in-stage absorbers' term on the branch amplitudes, or ``None``.

        ``M (-alpha_node / 2 - alpha_t(t) / 2) a`` (SEP 8 section 6.5): the node
        collar's power rate ``alpha_node`` at each laboratory node, between the
        inverse and the forward transverse transforms (none on the plane wave), and,
        under the ``"nonlinear"`` scheme, the temporal collar's power rate
        ``alpha_t`` on the fine time grid, per chunk of nodes. The node rate commutes
        with the temporal transforms, so it is applied to the node spectra. The
        product in time has content off the sample mask ``M``, which is removed, as
        the polarisation's is by the field map.

        The node collar acts on each branch amplitude at each node, as SEP 8 section
        6.5 describes it: it is not a local absorber of the laboratory field, since a
        branch amplitude at a node is not that field. The temporal product is taken
        per node, never per stored column, even without a node collar: a node's
        one-sided spectrum is that of a real signal, so ``alpha_t(t)`` couples its
        positive and negative frequencies correctly, whereas a column's signal,
        completed as if it were real, would pair the frequency ``omega`` at ``q``
        with ``-omega`` at ``q`` instead of at ``-q``.

        On an envelope grid the rate multiplies each branch's envelope ``A`` on the
        fine time grid, as SEP 8 section 6.5 applies it to the branch amplitude in
        time, and the term is ``M (-alpha_t(t) / 2) A``. The real field's term is the
        envelope of ``-alpha_t(t) Re(A c) / 2``, ``c = exp(+i omega0 t)``, which also
        holds ``-alpha_t(t) conj(A) conj(c)^2 / 2``: the rate's content at
        frequencies between twice the lowest and twice the highest active frequency
        couples the field's negative frequencies into the band. The envelope term
        leaves that coupling out. Both are passive: ``Re(conj(A) alpha_t A)`` is
        ``alpha_t |A|^2``, at least zero. The part left out is the taper's own Fourier
        content at the harmonics ``2 l`` to ``2 h`` acting on the pulse: with the
        grid's default absorber, measured at 7e-6 to 3.3e-3 of the term, by the
        pulse's spectrum and how far it reaches into the collar. It limits the
        parity of a run with a field grid's twin: with the default absorber, 2.3e-6
        of the peak for a pulse centred in the window (its spectrum, clipped at the
        band's edge, rings into the collar), 1.4e-4 with 1.5e-3 of its energy in the
        collar and 1.3e-3 with most of it there, against 6.0e-11 for a pulse well
        inside the band.

        It holds one two-branch complex volume, 32 B per (column, bin), the result, on
        which the transverse transforms and the mask run in place, and while it masks
        a Boolean of the samples off ``M``, 1 B per (column, bin). With the temporal
        collar it holds, per node of a chunk, the two branches' fine time signals
        (2 ``n_to`` reals) beside the fine spectra that
        :func:`~solprop.backends.numpy_ref.passes.transforms.to_time` and
        :func:`~solprop.backends.numpy_ref.passes.transforms.to_frequency` hold while
        they transform. Measured with :mod:`tracemalloc` with ``n_to = 512`` and 129
        bins, it peaks at 33 B per (column, bin) plus at most 6.0 ``n_to`` reals per
        node of the chunk: 5.94 on the plane wave (a chunk of one node, where fixed
        overheads count most), 5.6 on a 16-node line at a chunk of one and 5.0 to 5.2
        at four or more, 4.3 to 5.0 on a 16 x 8 grid at four or more. With the node
        collar alone it holds no node buffer, but the in-place product with the
        collar allocates a temporary of one more two-branch volume: about 64 B per
        (column, bin) in all (63.4 measured on a 32-node line). On an envelope grid
        the fine time signals are complex: measured 8.3 ``n_to`` reals per node of a
        chunk of four, on a 16-node line with ``n_to = 4096``.

        A `channel` asks for one absorber's term alone, ``M (-alpha_node / 2) a`` or
        ``M (-alpha_t(t) / 2) a``, with the same transforms and the same memory: the
        energy account of SEP 8 section 6.6 reads each absorber's power from it.
        Without one the term is the sum, formed as one pass.

        Parameters
        ----------
        lab : numpy.ndarray
            The branch amplitudes in the laboratory picture, complex128, shape
            ``(n_modes, 2, n_omega)``, in V/m.
        channel : {'node_collar', 'temporal'} or None, optional
            The one in-stage absorber whose term is wanted; both by default.

        Returns
        -------
        numpy.ndarray or None
            The term, complex128, shape ``(n_modes, 2, n_omega)``, in V/m^2, exactly
            zero off ``M``, a new array; ``None`` when no absorber of `channel` (or,
            without one, none at all) acts in-stage.

        Raises
        ------
        BackendError
            If `channel` names no in-stage absorber.
        """
        collar, temporal = self._collar_factor, self._temporal_factor
        if channel == "node_collar":
            temporal = None
        elif channel == "temporal":
            collar = None
        elif channel is not None:
            msg = (
                "absorber_term's channel is 'node_collar', 'temporal' or None, got "
                f"{channel!r}"
            )
            raise BackendError(msg)
        if collar is None and temporal is None:
            return None
        _, n_branches, n_omega = lab.shape
        term = lab.copy()
        shape = self._transverse
        if shape is not None:
            view = term.reshape(*shape, n_branches, n_omega)
            np.fft.ifft2(view, axes=(0, 1), out=view)
        if temporal is None:
            # A rate of the node alone needs no temporal pair (SEP 40 section 4.7);
            # the collar is present, or the term was None above.
            assert collar is not None
            term *= collar
        else:
            self._timed_term(term, temporal, collar)
        if shape is not None:
            view = term.reshape(*shape, n_branches, n_omega)
            np.fft.fft2(view, axes=(0, 1), out=view)
        # In place, and by a write where M is false: the masked copy would be a second
        # volume at the return, and a product with the Boolean mask is cast through
        # a NumPy buffer of up to 8192 complex values. Besides the workspace's
        # `_crystal_mask`, this is the one other place M removes content (SEP 8
        # section 6.6's accounting reads both).
        np.copyto(term, 0.0, where=~self._admitted)
        return term

    def _timed_term(
        self,
        nodes: Complex[np.ndarray, "n_nodes 2 n_omega"],
        temporal: Float[np.ndarray, " n_to"],
        collar: Float[np.ndarray, "n_nodes 1 1"] | None,
    ) -> None:
        """Replace node spectra by their absorber term, per chunk of nodes, in place.

        ``temporal`` and ``collar`` are the field factors, minus half the power
        rates: the temporal one on the fine time grid, the node one per node. The
        temporal transforms are the grid kind's: on an envelope grid the rate
        multiplies each branch's envelope.
        """
        for first in range(0, len(nodes), self._node_chunk):
            rows = slice(first, first + self._node_chunk)
            field = to_time(nodes[rows], self._crop_index, self._n_to, kind=self._kind)
            # In place: a product would be one more fine-grid array per node.
            field *= temporal
            timed = to_frequency(field, self._crop_index, kind=self._kind)
            del field
            if collar is None:
                nodes[rows] = timed
            else:
                # The node rate commutes with the temporal transforms.
                nodes[rows] *= collar[rows]
                nodes[rows] += timed
            # Freed here, so that it does not survive into the next chunk beside its
            # field and spectra.
            del timed

    def evaluate(
        self,
        lab: Complex[np.ndarray, "n_modes 2 n_omega"],
        prefactor: Complex[np.ndarray, "n_modes 2 n_omega"],
        omega_window: Float[np.ndarray, " n_omega"],
        inverse_propagator: Complex[np.ndarray, "n_modes 2 n_omega"],
        absorber: Complex[np.ndarray, "n_modes 2 n_omega"] | None = None,
    ) -> Complex[np.ndarray, "n_modes 2 n_omega"]:
        """Return the stage derivative of the crystal route's nonlinear source.

        ``inverse_propagator (prefactor omega_window sum_k F_kj P~_k + absorber)``,
        :func:`~solprop.backends.numpy_ref.passes.stepping.stage_output` of the
        projection. The scratch is freed before the output is formed. An `absorber`
        is the caller's, 32 B per (column, bin) held beside this method's peak, which
        it does not raise (measured as above).

        Parameters
        ----------
        lab : numpy.ndarray
            The branch amplitudes in the laboratory picture, complex128, shape
            ``(n_modes, 2, n_omega)``, in V/m.
        prefactor : numpy.ndarray
            The compiled prefactor ``-i omega crop / (2 eps0 c)``, zero outside the
            active band, complex128, shape ``(n_modes, 2, n_omega)``, in 1/F.
        omega_window : numpy.ndarray
            The spectral collar profile in ``[0, 1]``, float64, shape ``(n_omega,)``.
        inverse_propagator : numpy.ndarray
            ``exp(-dPhi_i)``, dimensionless, shape ``(n_modes, 2, n_omega)``.
        absorber : numpy.ndarray or None, optional
            An in-stage absorber's rate term on the amplitudes, in V/m^2, added after
            the prefactor; ``None`` for none.

        Returns
        -------
        numpy.ndarray
            The stage derivative in the interaction variable, complex128, shape
            ``(n_modes, 2, n_omega)``, in V/m^2.
        """
        branch = self.project(self.polarisation(lab))
        return stage_output(
            branch, prefactor, omega_window, inverse_propagator, absorber
        )

    def mask_shares(self, lab: Complex[np.ndarray, "n_modes 2 n_omega"]) -> MaskShares:
        r"""Return where the polarisation of a state falls (SEP 8 V-E1).

        A diagnostic, computed only on request: no stage calls it. It repeats
        :meth:`polarisation`'s steps on the un-cropped fine spectrum of each node
        chunk, so content above the coarse grid's top is counted, and accumulates
        four sums of ``nu_m w |P~_k|^2`` (:class:`MaskShares`):

        - ``below`` and ``above``: fine bins ``m`` below the lowest active bin (the
          zero frequency included) and above the highest one (up to the fine Nyquist
          bin), summed per node before the forward transverse transform, with the
          node weight ``w`` (``spatial_weights``; 1 on the plane wave);
        - ``off_mask`` and ``on_mask``: active bins, after the cropped spectrum is
          taken to the stored columns, with the column weight ``w``
          (``column_weight``), split by the mask ``M`` at each (column, bin).

        The one-sided weight ``nu_m`` is 1 at the zero frequency and at the fine
        Nyquist bin (``n_to`` is even), and 2 elsewhere: for a real ``P(t)`` with
        raw forward transform ``X``, ``n_to sum_t P(t)^2 = sum_{m=0}^{n_to-1}
        |X_m|^2`` (Parseval), and ``|X_{n_to-m}| = |X_m|``, so each interior bin
        stands for itself and its negative frequency; the zero and Nyquist bins have
        no partner. Across the columns, ``sum_nodes w_node |x|^2 = sum_c w_c
        |X_c|^2`` with ``w_c = w_node / n_nodes`` (the column weight; the node
        weights are uniform), so a sum per node and one per column measure the same
        thing. Hence

        ``total = n_to sum_nodes w_node sum_t sum_k P_k(t)^2``,

        with ``P`` the windowed polarisation of :meth:`polarisation` on the fine
        time grid. The interior factor 2 of an in-band bin attributes the negative
        frequency of column ``c`` (that is, column ``-c`` at ``-omega``) to the
        sample ``(c, omega)``, the stored sample that represents it. The active
        band is one interval of bins, which the field grid's crop places at the
        fine grid's own bins, so the three classes cover every fine bin.

        On an envelope grid the fine spectrum is the whole complex one, and its bin
        of signed offset ``j`` is the absolute frequency ``nu = mu + j`` in lattice
        steps, ``mu = omega0 n_to dt_fine / (2 pi)`` (an integer on the lattice). The
        envelope cores return ``2 P c*`` less one group of each term, each lying
        strictly below zero (the Kerr term's when the tables' ``kerr_harmonics`` is
        true; see below), so above zero bin
        ``nu`` holds twice the real polarisation's content there,
        at zero ``2 p0``, and below zero what the real signal's positive side already
        counts. The weights are therefore ``1/2`` for ``nu > 0``, ``1/4`` at ``nu = 0``
        and 0 below: the field grid's one-sided weights 2 and 1 on ``|P~|^2``, so
        that ``total`` is ``n_to`` times the node-weighted sum of the real
        polarisation's square over the fine samples, as on a field grid. ``below`` is
        ``0 <= nu`` below the lowest active bin and ``above`` beyond the highest, to
        the top of the fine window. On twin grids (one window and lattice) every sum
        is the field grid's times ``(n_to,e / n_to,f)^2``, and the shares are equal,
        when the temporal window is one where the field is; the window's harmonics
        move to bins at and above zero a part of the most negative group, which only
        the field grid forms. ``below`` and ``above`` count what the fine window
        holds: products outside ``[mu - n_to/2, mu + n_to/2)`` fold, from above to
        below zero (weight 0) or from below to above, and on a field grid products
        beyond the fine Nyquist bin fold too, onto other bins; they never fold into
        the band, which the temporal rules keep clear (SEP 8 section 6.7), so the
        in-band shares, which the mask warning reads, do not depend on that folding.
        Where the Kerr term's groups at ``+/- 2 omega0`` are skipped (``3 l > h``, the
        tables' ``kerr_harmonics`` false), the pass forms neither the third harmonic
        ``A^3 c^2 / 4`` (bins ``3 l`` to ``3 h``, all above the band) nor
        ``3 |A|^2 A* c*^2 / 4`` (bins ``-(2 h - l)`` to ``h - 2 l``): ``above`` then
        lacks the third harmonic the field grid's real cube generates (on a 700 to
        900 nm pair, 0.101 of the field's total against 6e-4 of the envelope's), and
        ``below`` the positive part of the other group. Neither reaches the band, so
        the in-band sums and the warning are unaffected.

        It is not counted in the memory ledger's stage rows, which bound a stage;
        a caller who runs it holds, beside its own arrays, the pass's scratch
        (48 B per (column, bin)) and the larger of two things. In the node loop,
        per node of a chunk, the source pass's buffers (field, products and
        polarisation, 12 ``n_to`` reals, with or without the Kerr term) or the
        polarisation beside its fine
        spectrum (6 ``n_to`` reals). In the in-band sums, a Boolean of the samples
        off ``M`` (1 B per (column, bin)) and the einsum's buffers that cast the
        mask to float, about 200 KiB whatever the size. The sums are scalars and
        it never holds a fine volume. Measured with :mod:`tracemalloc` on a
        16-node line and a 16 x 8 grid with ``n_to = 512`` and 129 bins: the node
        loop holds 12.0 to 12.6 ``n_to`` reals per node at chunks of 4 or more
        nodes, as :meth:`polarisation` does, and the einsum 151 to 198 KiB, which
        is the peak at chunks of one or two nodes. Like the pass, its sums depend
        on the chunk at rounding level.

        Parameters
        ----------
        lab : numpy.ndarray
            The branch amplitudes in the laboratory picture, complex128, shape
            ``(n_modes, 2, n_omega)``, in V/m (equal-flux), zero off the mask.

        Returns
        -------
        MaskShares
            The four sums, in (C/m^2)^2 times m^2 (Cartesian), m (line) or 1 (plane
            wave).
        """
        # The same synthesis and node polarisation as the stage (`polarisation`), so
        # the diagnostic measures the polarisation the stage projects.
        scratch = self._synthesise(lab)
        (below_bins, below_weights), (above_bins, above_weights), in_band = (
            self._mask_classes()
        )
        below = above = 0.0
        for first in range(0, len(lab), self._node_chunk):
            rows = slice(first, first + self._node_chunk)
            polarisation = self._node_polarisation(scratch, rows)
            spectrum = fourier.forward(polarisation, kind=self._kind)
            del polarisation
            weight = self._node_weight[rows]
            below += _weighted_power(spectrum[..., below_bins], below_weights, weight)
            above += _weighted_power(spectrum[..., above_bins], above_weights, weight)
            scratch[:, rows] = spectrum[..., self._crop_index].transpose(1, 0, 2)
            del spectrum
        self._to_columns(scratch)
        admitted = self._admitted[:, 0, :]
        on_mask = _masked_power(scratch, admitted, in_band, self._column_weight)
        off_mask = _masked_power(scratch, ~admitted, in_band, self._column_weight)
        return MaskShares(below=below, above=above, off_mask=off_mask, on_mask=on_mask)

    def _mask_classes(
        self,
    ) -> tuple[
        tuple[slice, Float[np.ndarray, " n_below"]],
        tuple[slice, Float[np.ndarray, " n_above"]],
        Float[np.ndarray, " n_omega"],
    ]:
        """Return the mask diagnostic's fine bins and weights by class.

        The fine bins below the band and their weights, those above it, and the
        weight of each coarse bin, zero outside the active band (so the mask's two
        sides are in band). On a field grid, slices of the one-sided spectrum; on an
        envelope grid, the whole spectrum with zero weight outside the class.
        """
        active = np.flatnonzero(self._active)
        if self._kind == "field":
            # n_to is even (the real transforms of a field grid take 2 (n_fo - 1)
            # samples), so the last bin is the Nyquist bin, which has no partner. The
            # classes assume the active band is one interval of fine bins: it is,
            # since `TimeGrid.active_mask` (solprop.grid) is an open interval of the
            # field grid's increasing omega, and a field grid's crop index is
            # arange(n_omega) (`solprop.fourier.crop_index`), the fine grid's own
            # bins.
            one_sided = np.full(self._n_to // 2 + 1, 2.0)
            one_sided[0] = one_sided[-1] = 1.0
            lowest = int(self._crop_index[active[0]])
            highest = int(self._crop_index[active[-1]])
            return (
                (slice(None, lowest), one_sided[:lowest]),
                (slice(highest + 1, None), one_sided[highest + 1 :]),
                np.where(self._active, one_sided[self._crop_index], 0.0),
            )
        nu = self._absolute_bins
        weights = np.where(nu > 0.0, 0.5, 0.0)
        weights[nu == 0.0] = 0.25
        band = nu[self._crop_index[active]]
        lowest, highest = float(band.min()), float(band.max())
        whole = slice(None)
        return (
            (whole, np.where((nu >= 0.0) & (nu < lowest), weights, 0.0)),
            (whole, np.where(nu > highest, weights, 0.0)),
            np.where(self._active, weights[self._crop_index], 0.0),
        )

    @property
    def _absolute_bins(self) -> Float[np.ndarray, " n_to"]:
        """Each fine bin's frequency in units of the lattice step, ``mu + j``.

        ``mu = omega0 n_to dt_fine / (2 pi)`` and ``j`` the bin's signed offset in FFT
        order (``n_to`` is even). On the lattice (``mu`` within
        :data:`~solprop.translate.crystal_envelope.LATTICE_TOLERANCE` of an integer)
        ``mu`` is that integer, so that the zero frequency is a bin exactly.
        """
        n_to = self._n_to
        mu = self._omega0 * n_to * self._dt_fine / (2.0 * math.pi)
        if abs(mu - round(mu)) <= LATTICE_TOLERANCE:
            mu = float(round(mu))
        offsets = np.arange(n_to)
        offsets[n_to // 2 :] -= n_to
        return mu + offsets


def crystal_ledger(
    problem: PropagationProblem, *, node_chunk: int, absorbing: bool
) -> dict[str, int]:
    """Return the crystal route's memory-ledger rows, in bytes (SEP 8 section 6.8).

    Every row of :data:`CRYSTAL_LEDGER_ROWS`, all zero on a route that is not a
    crystal's. With ``samples = n_modes * n_omega`` (one column at one frequency):

    - ``crystal_scratch``: the pass's component-major scratch, three complex values
      per sample (48 B). It also covers the absorber term's Boolean of the samples
      off the mask (1 B per sample), which is freed before the scratch is formed.
    - ``crystal_node_buffers``: ``min(node_chunk, n_modes)`` nodes of
      :func:`~solprop.backends.node_chunk.crystal_node_bytes`, the larger per-node
      peak of the two passes that take nodes to the fine time grid, the source pass
      and the absorber term, which are never live together, by the grid's kind (an
      envelope grid's fine signals are complex). The source pass's Kerr term, when
      present, stays within it (:class:`CrystalPass`).
    - ``crystal_projection``: the two-branch projection (32 B per sample), held
      beside the scratch while it is formed and beside
      :func:`~solprop.backends.numpy_ref.passes.stepping.stage_output`'s temporaries
      once the scratch is freed. The derivative that function returns is the
      march's stage row. The transverse transforms run in place on the scratch and
      hold no component volume.
    - ``crystal_absorber``: the in-stage absorber term (32 B per sample), formed
      before the source pass and held beside it, when `absorbing`; else 0.
    - ``crystal_split_transient``: the two arrays the finish of an accepted step
      holds together under the split scheme (a temporal absorber whose
      ``absorber_scheme`` is ``"split_step"``), beside the masked state it is
      given; else 0. On a line or a Cartesian grid the state in space and its
      transform back, two complex volumes (64 B per sample); on the plane wave the
      coarse time signal of each branch and its product with the absorber's
      factor, ``2 * 2 * n_t`` values of the grid's kind per column (8 B each on a
      field grid, 16 B on an envelope grid). The transforms' own temporaries, about
      as much again, are not counted.
    - ``crystal_tables``: the route's tables, every array of
      :class:`~solprop.translate.crystal_tables.CrystalTables`: the field map
      (48 B per sample), the mask (1 B per sample), the per-column and
      per-frequency vectors and the laboratory tensor.
    - ``crystal_operator``: the constant linear operator and its expansion
      coefficients (32 and 64 B per sample).
    - ``crystal_prefactor``: the prefactor table's coefficients and the compiled
      constant, two held copies (32 and 32 B per sample).

    Every array the last three rows count is held and C-contiguous, so its
    ``nbytes`` is resident memory. Measured with :mod:`tracemalloc`, one stage's
    absorber term and evaluation peak within the first four rows and one state
    volume (the returned derivative), plus a few tens of KiB of NumPy buffers.

    Parameters
    ----------
    problem : PropagationProblem
        The translated problem.
    node_chunk : int
        The nodes the pass takes to the fine time grid together, positive.
    absorbing : bool
        Whether an absorber acts in-stage (:attr:`CrystalPass.absorbing`).

    Returns
    -------
    dict
        Row name to bytes, every row of :data:`CRYSTAL_LEDGER_ROWS`.

    Examples
    --------
    A route that is not a crystal's holds none of them:

    >>> from solprop.backends.numpy_ref.crystal_pass import crystal_ledger
    >>> from solprop.grid import EnvelopeGrid
    >>> from solprop.nonlinear.gnlse import problem_from
    >>> from solprop.pulses import SechPulse
    >>> from solprop.stepper import PIController
    >>> from solprop.translate.assembly import assemble
    >>> grid = EnvelopeGrid.from_limits(0.01, 835e-9, (500e-9, 2e-6), 1e-12)
    >>> gnlse = problem_from([0.0, 0.0, -1.2e-26], omega_ref=grid.omega0, gamma=0.11)
    >>> start = SechPulse(wavelength=835e-9, width=1e-13, peak_power=1.0).build(grid)
    >>> problem, _ = assemble(grid, gnlse.mode, [gnlse.kerr], start,
    ...                       controller=PIController(rtol=1e-8, atol=1e-14),
    ...                       save_planes=[0.01], dz_max=0.01, dz_init=1e-3,
    ...                       density=1.0, shock=False, prefactor_index=1.0)
    >>> set(crystal_ledger(problem, node_chunk=1, absorbing=False).values())
    {0}
    """
    tables = crystal_tables_of(problem.route)
    if tables is None:
        return dict.fromkeys(CRYSTAL_LEDGER_ROWS, 0)
    n_modes, _, n_omega = problem.shape
    samples = n_modes * n_omega
    linear, responses = problem.linear, problem.responses
    table = responses.prefactor
    return {
        "crystal_scratch": 48 * samples,
        "crystal_node_buffers": min(node_chunk, n_modes)
        * crystal_node_bytes(problem.grids.n_to, problem.grid_kind),
        "crystal_projection": 32 * samples,
        "crystal_absorber": 32 * samples if absorbing else 0,
        "crystal_split_transient": _split_transient(problem),
        "crystal_tables": _held(
            tables.field_map,
            tables.admitted,
            tables.q,
            tables.column_weight,
            tables.product_box,
            tables.d_lab,
            tables.spectral_rate,
            tables.transverse_rate,
        ),
        # The constant operator and its coefficients are all the operator holds:
        # `PropagationProblem.validate` refuses any other representation on a crystal
        # route. A z-varying one would hold expansion terms this row does not count.
        "crystal_operator": _held(linear.phi_constant, linear.phi_coefficients),
        "crystal_prefactor": _held(
            None if table is None else table.coefficients,
            responses.prefactor_constant,
        ),
    }


def _split_transient(problem: PropagationProblem) -> int:
    """Return the bytes the split step's finish holds at once (:func:`crystal_ledger`).

    Zero unless a temporal absorber acts after each step. The finish
    (``NumpyWorkspace._split``) takes a line or a Cartesian state to space and back,
    holding both complex volumes; on the plane wave it applies
    :func:`~solprop.backends.numpy_ref.passes.stepping.apply_temporal_rate`, holding
    the inverse transform's time signal and its product with the factor, two branches
    of ``n_t`` samples each per column, real on a field grid.
    """
    responses = problem.responses
    if responses.temporal_absorber is None or responses.absorber_scheme != "split_step":
        return 0
    n_modes, n_pol, n_omega = problem.shape
    geometry = problem.transform.geometry
    if geometry is not None and geometry.kind == "free":
        return 2 * 16 * n_pol * n_modes * n_omega
    value = 8 if problem.grid_kind == "field" else 16
    return 2 * n_pol * problem.grids.n_t * value * n_modes


def _weighted_power(
    spectrum: Complex[np.ndarray, "n_nodes 3 n_bins"],
    bins: Float[np.ndarray, " n_bins"],
    nodes: Float[np.ndarray, " n_nodes"],
) -> float:
    """Return ``sum nodes * bins * |spectrum|^2``, holding no copy of `spectrum`.

    Its real and imaginary parts are strided views, which the einsum reads in place.
    """
    real, imaginary = np.real(spectrum), np.imag(spectrum)
    return float(
        np.einsum("nkm,nkm,m,n->", real, real, bins, nodes)
        + np.einsum("nkm,nkm,m,n->", imaginary, imaginary, bins, nodes)
    )


def _masked_power(
    spectrum: Complex[np.ndarray, "3 n_modes n_omega"],
    mask: Bool[np.ndarray, "n_modes n_omega"],
    bins: Float[np.ndarray, " n_omega"],
    columns: Float[np.ndarray, " n_modes"],
) -> float:
    """Return ``sum mask * columns * bins * |spectrum|^2``, holding no copy of it.

    The Boolean is cast to float in the einsum's buffers, never as a whole array.
    """
    real, imaginary = np.real(spectrum), np.imag(spectrum)
    return float(
        np.einsum("kcb,kcb,cb,b,c->", real, real, mask, bins, columns)
        + np.einsum("kcb,kcb,cb,b,c->", imaginary, imaginary, mask, bins, columns)
    )


def _held(*arrays: np.ndarray | None) -> int:
    """Return the bytes of the arrays that are present."""
    return sum(array.nbytes for array in arrays if array is not None)


def _is_positive_index(value: object) -> bool:
    """Whether `value` is an integer, Python's or NumPy's, of at least one."""
    try:
        return operator.index(value) >= 1  # pyright: ignore[reportArgumentType]
    except TypeError:
        return False
