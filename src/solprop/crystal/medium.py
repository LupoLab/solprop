# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""A birefringent χ⁽²⁾ crystal and its laboratory orientation (SEP 8 section 4.1).

- :class:`CrystalOrientation` is the proper rotation ``R`` whose columns are the
  crystal's principal axes expressed in the laboratory frame, in which light travels
  along ``z``; :meth:`CrystalOrientation.from_wave_normal` builds it from the wave
  normal's polar angles in the principal frame.
- :class:`CrystalMedium` holds the three principal permittivity models, the χ⁽²⁾
  tensor in the principal frame with its form and source, and an optional isotropic
  Kerr coefficient. It is validated once, on construction, and gives the laboratory
  permittivity ``R diag(eps) R^T`` and tensor ``R_ia R_jb R_kc d_abc``.
- :func:`laboratory_permittivity` is that permittivity's formula, given the principal
  values, for a reader that holds a run's recorded values rather than its models.

The crystal is transparent: a permittivity with an imaginary part is refused (linear
loss is not modelled yet, issue #957).
"""

import math
import numbers
import warnings
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from jaxtyping import Float

from solprop._validation import choice, finite, finite_real, real_array, real_finite
from solprop.constants import C
from solprop.crystal.tensor import (
    contract,
    expand_contracted,
    kleinman_defect,
    rotate_tensor,
    symmetric_part,
)
from solprop.exceptions import CrystalError, MaterialRangeWarning
from solprop.physdata.glasses import GlassIndex

__all__ = ["CrystalMedium", "CrystalOrientation", "laboratory_permittivity"]

_ORTHOGONALITY_TOLERANCE = 1e-12
"""Largest ``|R R^T - 1|`` entry accepted as a rotation.

A rotation composed of a few products of 3 x 3 rotations, or built from trigonometric
functions, is orthogonal to a few tens of units of rounding (about 1e-15); 1e-12
accepts such a matrix and refuses one typed to a handful of digits, which is not a
rotation to the accuracy the tensor's transformation needs.
"""


def laboratory_permittivity(
    principal: Float[np.ndarray, "*shape 3"], rotation: Float[np.ndarray, "3 3"]
) -> Float[np.ndarray, "*shape 3 3"]:
    """Return the laboratory relative permittivity ``R diag(eps) R^T``.

    The one formula :meth:`CrystalMedium.permittivity_lab` applies, given here the
    principal permittivity itself, so that a reader holding the recorded principal
    values and rotation of a run forms the run's laboratory tensor bit for bit.

    Parameters
    ----------
    principal : numpy.ndarray
        The principal relative permittivities ``eps_1, eps_2, eps_3``, dimensionless,
        shape ``(..., 3)``.
    rotation : numpy.ndarray
        The rotation ``R`` from the principal frame to the laboratory
        (:attr:`CrystalOrientation.rotation`), shape (3, 3).

    Returns
    -------
    numpy.ndarray
        The real tensor, dimensionless, shape ``principal.shape[:-1] + (3, 3)``;
        exactly symmetric.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.crystal.medium import laboratory_permittivity
    >>> quarter = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    >>> np.diag(laboratory_permittivity(np.array([2.0, 3.0, 4.0]), quarter))
    array([3., 2., 4.])
    """
    lab = np.einsum("ia,...a,ja->...ij", rotation, principal, rotation)
    # The (i, j) and (j, i) sums round differently; the mean is symmetric exactly.
    return 0.5 * (lab + np.swapaxes(lab, -1, -2))


def _read_only(array: np.ndarray) -> np.ndarray:
    """Return a copy of `array` that cannot be written, as a frozen field must be."""
    copy = np.array(array, dtype=np.float64)
    copy.setflags(write=False)
    return copy


@dataclass(frozen=True, eq=False)
class CrystalOrientation:
    """The rotation from a crystal's principal frame to the laboratory frame.

    The columns of `rotation` are the crystal's principal axes 1, 2 and 3 expressed in
    the laboratory frame, in which the light travels along ``z`` (SEP 8 section 4.1).
    A vector with principal components ``v_c`` has laboratory components
    ``v_l = R v_c``, and the rows of ``R`` are the laboratory axes expressed in the
    principal frame. Two orientations compare by identity, as the matrix is an array.

    Attributes
    ----------
    rotation : numpy.ndarray
        ``R``, shape (3, 3), dimensionless, proper (``det R = +1``) and orthogonal to
        ``max|R R^T - 1| <= 1e-12``; stored as a read-only copy.

    Raises
    ------
    CrystalError
        If `rotation` is complex, not of shape (3, 3), has a non-finite entry, is not
        orthogonal, or is improper (a mirror or the inversion).

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.crystal import CrystalOrientation
    >>> swap = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    >>> orientation = CrystalOrientation(swap)  # principal axis 1 along lab z
    >>> orientation.rotation @ np.array([1.0, 0.0, 0.0])
    array([0., 0., 1.])
    """

    rotation: Float[np.ndarray, "3 3"]

    def __post_init__(self) -> None:
        """Refuse a matrix that is not a proper rotation, and freeze a copy."""
        rotation = real_finite(self.rotation, "rotation", CrystalError, expected=(3, 3))
        departure = float(np.max(np.abs(rotation @ rotation.T - np.eye(3))))
        if departure > _ORTHOGONALITY_TOLERANCE:
            msg = (
                f"rotation must be orthogonal to {_ORTHOGONALITY_TOLERANCE:g}, got a "
                f"largest |R R^T - 1| of {departure!r}"
            )
            raise CrystalError(msg)
        determinant = float(np.linalg.det(rotation))
        if determinant < 0.0:
            msg = (
                "rotation must be proper (det R = +1); an improper one mirrors the "
                f"principal frame's handedness, got det R = {determinant!r}"
            )
            raise CrystalError(msg)
        object.__setattr__(self, "rotation", _read_only(rotation))

    @classmethod
    def from_wave_normal(
        cls, theta: float, phi: float, psi: float = 0.0
    ) -> "CrystalOrientation":
        r"""Return the orientation that puts the laboratory ``z`` axis at given angles.

        The convention, in the crystal's principal frame (axes 1, 2, 3):

        - the laboratory ``z`` axis, the wave normal at ``q = 0``, has polar angle
          `theta` from principal axis 3 and azimuth `phi` from principal axis 1
          towards axis 2:
          ``z_l = (sin theta cos phi, sin theta sin phi, cos theta)``;
        - at ``psi = 0`` the laboratory ``x`` axis lies in the plane of ``z_l`` and
          axis 3, along increasing `theta`,
          ``x_l = (cos theta cos phi, cos theta sin phi, -sin theta)``, and
          ``y_l = z_l x x_l = (-sin phi, cos phi, 0)``, normal to that plane;
        - `psi` turns ``x_l`` and ``y_l`` about ``z_l`` by the right-hand rule:
          ``x_l -> cos psi x_l + sin psi y_l`` and
          ``y_l -> -sin psi x_l + cos psi y_l``.

        These three vectors are the rows of the returned
        :attr:`~CrystalOrientation.rotation`. This is SEP 8 Phase 0's convention,
        chosen where the proposal left the angles of its ``from_angles`` undefined.

        Parameters
        ----------
        theta : float
            Polar angle of the laboratory ``z`` axis from principal axis 3, in rad,
            finite.
        phi : float
            Azimuth of the laboratory ``z`` axis from principal axis 1 towards axis 2,
            in rad, finite.
        psi : float, optional
            Rotation of the laboratory ``x`` and ``y`` axes about ``z``, right-handed,
            in rad, finite. Default 0.

        Returns
        -------
        CrystalOrientation
            The orientation, with rows ``x_l``, ``y_l`` and ``z_l`` above.

        Raises
        ------
        CrystalError
            If an angle is not finite.

        Examples
        --------
        >>> import numpy as np
        >>> from solprop.crystal import CrystalOrientation
        >>> orientation = CrystalOrientation.from_wave_normal(np.pi / 2, 0.0)
        >>> np.round(orientation.rotation.T @ np.array([0.0, 0.0, 1.0]), 12)
        array([1., 0., 0.])
        """
        theta = finite(theta, "theta", CrystalError)
        phi = finite(phi, "phi", CrystalError)
        psi = finite(psi, "psi", CrystalError)
        sin_theta, cos_theta = math.sin(theta), math.cos(theta)
        sin_phi, cos_phi = math.sin(phi), math.cos(phi)
        z_lab = np.array([sin_theta * cos_phi, sin_theta * sin_phi, cos_theta])
        x_lab = np.array([cos_theta * cos_phi, cos_theta * sin_phi, -sin_theta])
        y_lab = np.array([-sin_phi, cos_phi, 0.0])
        sin_psi, cos_psi = math.sin(psi), math.cos(psi)
        return cls(
            np.stack(
                [
                    cos_psi * x_lab + sin_psi * y_lab,
                    -sin_psi * x_lab + cos_psi * y_lab,
                    z_lab,
                ]
            )
        )


@dataclass(frozen=True, kw_only=True, eq=False)
class CrystalMedium:
    """A transparent birefringent crystal with a χ⁽²⁾ tensor (SEP 8 sections 4.1, 5.2).

    Everything is given in the crystal's principal frame, in which the permittivity is
    diagonal; :class:`CrystalOrientation` carries it into the laboratory. The tensor is
    contracted, a 3 x 6 matrix whose columns are the field products in the order
    (xx, yy, zz, yz, xz, xy), and drives ``P = 2 eps0 d (Ex^2, Ey^2, Ez^2, 2 Ey Ez,
    2 Ex Ez, 2 Ex Ey)^T``. The route's model is a fully (Kleinman) symmetric tensor,
    whose interaction conserves energy: a tensor whose
    :func:`~solprop.crystal.tensor.kleinman_defect` exceeds `symmetry_tolerance` is
    refused, unless `symmetrise` asks for its symmetric part. Two media compare by
    identity, as the tensor is an array.

    Attributes
    ----------
    permittivity : tuple of GlassIndex
        The index models along principal axes 1, 2 and 3; their squares are the
        principal relative permittivities. A uniaxial crystal passes one model
        object, its ordinary index, for axes 1 and 2 (as :meth:`uniaxial` does), and
        its optic axis is then principal axis 3; two distinct models that happen to
        be equal make a biaxial medium (see :attr:`optic_class`).
    chi2 : numpy.ndarray
        The tensor as given, shape (3, 6), m/V, finite, in the principal frame.
    form : {"d", "chi2"}
        Whether `chi2` holds ``d`` or ``chi2 = 2 d``. A published ``d`` in pm/V is
        multiplied by 1e-12 for m/V.
    source : str
        Where the tensor comes from: its citation, reference wavelengths, and whether
        each sign was measured or set by convention. Not empty.
    symmetry_tolerance : float
        Largest Kleinman defect, relative to the largest entry, accepted as
        symmetric; finite and non-negative. A threshold of SEP 8 Appendix E, with no
        default.
    symmetrise : bool, optional
        Whether to take the tensor's fully symmetric part, recording what was
        discarded in :attr:`discarded`. Default False.
    handedness : {"right"}, optional
        The handedness of the principal frame. Only a right-handed frame is
        supported; default "right".
    chi3 : float or None, optional
        The coefficient of the isotropic, instantaneous Kerr term, χ⁽³⁾ in m^2/V^2:
        the polarisation ``P = eps0 chi3 (E.E) E`` on the real three-component field
        (SEP 8 section 4.10), an approximation to the crystal's anisotropic
        third-order response, which it replaces by one scalar. Finite and real, of
        either sign; held as a float (a 0-d real array is taken as its value, and
        ``-0.0`` is held as ``0.0``). ``None`` (the default) for no Kerr term.
        ``0.0`` gives the same fields as ``None``, but is a different stated input,
        with a different configuration hash. A quoted ``n2`` of a quadratic crystal
        may contain the cascaded χ⁽²⁾ part, which the χ⁽²⁾ term already models.
    chi3_source : str or None, optional
        Where `chi3` comes from, required when it is given.
    d : numpy.ndarray
        The model's tensor ``d`` in m/V, shape (3, 6), read-only: `chi2` itself, or
        half of it for ``form="chi2"``, or its symmetric part when `symmetrise` is
        set.
    discarded : float
        The Kleinman defect of the given tensor when `symmetrise` is set, which is
        the size of the part discarded, relative to the largest entry; 0.0 when
        nothing was discarded.
    optic_class : {"biaxial", "uniaxial", "isotropic"}
        The symmetry the models state, by object identity and never by value:
        "isotropic" if the three are one object, "uniaxial" if axes 1 and 2 share
        one object and axis 3 has another, and "biaxial" otherwise. The optic axis of
        a uniaxial medium is principal axis 3. The degeneracy check
        (:func:`~solprop.crystal.gauge.check_no_degeneracy`) exempts the pair of
        axes 1 and 2 of a uniaxial medium alone from its birefringence refusal.

    Raises
    ------
    CrystalError
        If `permittivity` is not three index models; if the tensor is not of shape
        (3, 6), complex or not finite; if `form` is neither "d" nor "chi2"; if
        `source` is not a non-empty string; if `symmetrise` is not a bool; if
        `symmetry_tolerance` is not a finite non-negative number; if the tensor's
        Kleinman defect exceeds `symmetry_tolerance` and `symmetrise` is not set; if
        `handedness` is not "right"; or if `chi3` is not a finite real number (a
        ``bool``, a complex number of Python or NumPy, a string or an array of one or
        more dimensions included) or is given without a non-empty string
        `chi3_source`.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.crystal import CrystalMedium
    >>> from solprop.physdata import SellmeierGlass
    >>> def constant(n):
    ...     return SellmeierGlass(
    ...         name="test", source="constant", wavelength_range=(2e-7, 5e-6),
    ...         citation="a dispersionless index", poles=((n**2 - 1.0, 0.0),))
    >>> ordinary, extraordinary = constant(1.5), constant(1.6)
    >>> d = np.zeros((3, 6))
    >>> d[2, 2] = 2e-12  # d_33 = 2 pm/V
    >>> medium = CrystalMedium(
    ...     permittivity=(ordinary, ordinary, extraordinary), chi2=d, form="d",
    ...     source="an illustrative tensor", symmetry_tolerance=1e-12)
    >>> np.round(medium.principal_permittivity(np.array(2.0e15)), 6)
    array([2.25, 2.25, 2.56])
    """

    permittivity: tuple[GlassIndex, GlassIndex, GlassIndex]
    chi2: Float[np.ndarray, "3 6"]
    form: Literal["d", "chi2"]
    source: str
    symmetry_tolerance: float
    symmetrise: bool = False
    handedness: Literal["right"] = "right"
    chi3: float | None = None
    chi3_source: str | None = None
    d: Float[np.ndarray, "3 6"] = field(init=False, repr=False)
    discarded: float = field(init=False)
    optic_class: Literal["biaxial", "uniaxial", "isotropic"] = field(init=False)

    def __post_init__(self) -> None:
        """Validate the inputs once and derive the model's tensor and optic class."""
        self._check_inputs()
        first, second, third = self.permittivity
        # Stated by identity, never inferred from equal values (SEP 8 section 6.3
        # part 1): two equal models that are distinct objects may differ between
        # the frequencies at which a check could compare them.
        optic_class: Literal["biaxial", "uniaxial", "isotropic"] = "biaxial"
        if first is second:
            optic_class = "isotropic" if second is third else "uniaxial"
        object.__setattr__(self, "optic_class", optic_class)
        given = real_finite(self.chi2, "chi2", CrystalError, expected=(3, 6))
        # chi2_ijk = 2 d_ijk (SEP 8 section 4.1); the form is stated, never guessed.
        d = given / 2.0 if self.form == "chi2" else given
        full = expand_contracted(d)
        defect = kleinman_defect(full)
        discarded = 0.0
        if self.symmetrise:
            d = contract(symmetric_part(full))
            discarded = defect
        elif defect > self.symmetry_tolerance:
            msg = (
                "chi2 must be fully (Kleinman) symmetric within symmetry_tolerance "
                f"{self.symmetry_tolerance!r}, got a Kleinman defect of {defect!r}; "
                "pass symmetrise=True to take its symmetric part"
            )
            raise CrystalError(msg)
        object.__setattr__(self, "chi2", _read_only(given))
        object.__setattr__(self, "d", _read_only(d))
        object.__setattr__(self, "discarded", discarded)

    @classmethod
    def uniaxial(
        cls,
        *,
        ordinary: GlassIndex,
        extraordinary: GlassIndex,
        chi2: Float[np.ndarray, "3 6"],
        form: Literal["d", "chi2"],
        source: str,
        symmetry_tolerance: float,
        symmetrise: bool = False,
        chi3: float | None = None,
        chi3_source: str | None = None,
    ) -> "CrystalMedium":
        """Return a uniaxial crystal, its optic axis along principal axis 3.

        States the uniaxial case (SEP 8 sections 5.2 and 6.3 part 1): the medium has
        ``permittivity=(ordinary, ordinary, extraordinary)``, one model object for
        principal axes 1 and 2, so its :attr:`optic_class` is "uniaxial". The other
        arguments are passed to the constructor unchanged.

        Parameters
        ----------
        ordinary : GlassIndex
            The ordinary index model, along principal axes 1 and 2.
        extraordinary : GlassIndex
            The extraordinary index model, along principal axis 3, the optic axis; a
            model distinct from `ordinary`.
        chi2 : numpy.ndarray
            The tensor in the principal frame, shape (3, 6), m/V, as for the class.
        form : {"d", "chi2"}
            Whether `chi2` holds ``d`` or ``chi2 = 2 d``.
        source : str
            Where the tensor comes from; not empty.
        symmetry_tolerance : float
            Largest Kleinman defect accepted as symmetric, as for the class; a
            threshold of SEP 8 Appendix E, with no default.
        symmetrise : bool, optional
            Whether to take the tensor's fully symmetric part. Default False.
        chi3 : float or None, optional
            The coefficient of the isotropic, instantaneous Kerr term in m^2/V^2, as
            for the class; None (the default) for none.
        chi3_source : str or None, optional
            Where `chi3` comes from, required when it is given.

        Returns
        -------
        CrystalMedium
            The medium, with :attr:`optic_class` "uniaxial".

        Raises
        ------
        CrystalError
            If `ordinary` and `extraordinary` are one object, which would be an
            isotropic medium; and as the class for the other arguments.

        Examples
        --------
        >>> import numpy as np
        >>> from solprop.crystal import CrystalMedium
        >>> from solprop.physdata import SellmeierGlass
        >>> def constant(n):
        ...     return SellmeierGlass(
        ...         name="test", source="constant", wavelength_range=(2e-7, 5e-6),
        ...         citation="a dispersionless index", poles=((n**2 - 1.0, 0.0),))
        >>> medium = CrystalMedium.uniaxial(
        ...     ordinary=constant(1.66), extraordinary=constant(1.55),
        ...     chi2=np.zeros((3, 6)), form="d", source="no tensor",
        ...     symmetry_tolerance=0.0)
        >>> medium.optic_class
        'uniaxial'
        >>> medium.permittivity[0] is medium.permittivity[1]
        True
        """
        if ordinary is extraordinary:
            msg = (
                "extraordinary must be a model distinct from ordinary (one object for "
                f"both is an isotropic medium), got the same object {extraordinary!r}"
            )
            raise CrystalError(msg)
        return cls(
            permittivity=(ordinary, ordinary, extraordinary),
            chi2=chi2,
            form=form,
            source=source,
            symmetry_tolerance=symmetry_tolerance,
            symmetrise=symmetrise,
            chi3=chi3,
            chi3_source=chi3_source,
        )

    def _check_inputs(self) -> None:
        """Refuse the inputs other than the tensor, each by name."""
        if len(self.permittivity) != 3 or not all(
            isinstance(model, GlassIndex) for model in self.permittivity
        ):
            msg = (
                "permittivity must be three GlassIndex models, one per principal "
                f"axis, got {self.permittivity!r}"
            )
            raise CrystalError(msg)
        choice(self.form, "form", ("d", "chi2"), CrystalError)
        if not isinstance(self.symmetrise, bool):
            msg = f"symmetrise must be True or False, got {self.symmetrise!r}"
            raise CrystalError(msg)
        if not isinstance(self.source, str) or not self.source.strip():
            msg = f"source must name where the tensor comes from, got {self.source!r}"
            raise CrystalError(msg)
        tolerance = self.symmetry_tolerance
        if not (
            isinstance(tolerance, numbers.Real)
            and math.isfinite(tolerance)
            and tolerance >= 0.0
        ):
            msg = (
                f"symmetry_tolerance must be finite and non-negative, got {tolerance!r}"
            )
            raise CrystalError(msg)
        if self.handedness != "right":
            msg = (
                f"handedness must be 'right', got {self.handedness!r}: left-handed "
                "principal frames are not supported yet"
            )
            raise CrystalError(msg)
        if self.chi3 is not None:
            object.__setattr__(
                # + 0.0 holds -0.0 as 0.0: one stated value, one configuration hash.
                self,
                "chi3",
                finite_real(self.chi3, "chi3", CrystalError) + 0.0,
            )
            source = self.chi3_source
            if not isinstance(source, str) or not source.strip():
                msg = (
                    "chi3_source must name where chi3 comes from when chi3 is given, "
                    f"got {self.chi3_source!r}"
                )
                raise CrystalError(msg)

    def principal_permittivity(
        self, omega: Float[np.ndarray, "*shape"]
    ) -> Float[np.ndarray, "*shape 3"]:
        """Return the three principal relative permittivities.

        Parameters
        ----------
        omega : numpy.ndarray
            Angular frequency in rad/s, any shape, finite and positive, inside every
            model's wavelength range.

        Returns
        -------
        numpy.ndarray
            ``eps_a(omega) = n_a(omega)^2`` along principal axes 1, 2 and 3,
            dimensionless, real and positive, shape ``omega.shape + (3,)``.

        Raises
        ------
        CrystalError
            If `omega` is complex or a frequency not finite and positive; if its
            vacuum wavelength lies outside a model's ``wavelength_range``; if a
            model raises
            :class:`~solprop.exceptions.MaterialRangeWarning` while it is evaluated;
            or if a permittivity has an imaginary part or a non-positive real part,
            so that the crystal is not transparent there.

        Notes
        -----
        Three refusals are direct and hold on every call: a frequency that is not
        finite and positive, a wavelength outside a model's ``wavelength_range``, and
        a permittivity that is not real and positive. The others come from a
        :class:`~solprop.exceptions.MaterialRangeWarning` that the model raises
        while it is evaluated, and are only as reliable as that warning. An optmat
        model (:class:`~solprop.physdata.glasses.OptmatGlass`) raises it for a band in a
        gap between its qualified intervals, and a transparent one for an absorption
        it drops beyond its bound; it raises each such warning once per adapter
        outside a run and once per evaluation context inside one. A call after the
        warning has been raised elsewhere is therefore accepted silently.

        Examples
        --------
        >>> import numpy as np
        >>> from solprop.crystal import CrystalMedium
        >>> from solprop.physdata import SellmeierGlass
        >>> index = SellmeierGlass(
        ...     name="test", source="constant", wavelength_range=(2e-7, 5e-6),
        ...     citation="a dispersionless index", poles=((1.25, 0.0),))
        >>> medium = CrystalMedium(
        ...     permittivity=(index, index, index), chi2=np.zeros((3, 6)), form="d",
        ...     source="no tensor", symmetry_tolerance=0.0)
        >>> medium.principal_permittivity(np.array([2.0e15, 3.0e15])).shape
        (2, 3)
        """
        values = real_array(omega, "omega", CrystalError)
        # Refused before any model divides by omega (a wavelength of 2 pi c / omega).
        valid = np.isfinite(values) & (values > 0.0)
        if not np.all(valid):
            index = tuple(int(i) for i in np.argwhere(~valid)[0])
            msg = (
                "omega must be finite and positive in rad/s, got "
                f"{float(values[index])!r} at index {index}"
            )
            raise CrystalError(msg)
        return np.stack(
            [
                self._axis_permittivity(axis, model, values)
                for axis, model in enumerate(self.permittivity, start=1)
            ],
            axis=-1,
        )

    @staticmethod
    def _axis_permittivity(
        axis: int, model: GlassIndex, omega: Float[np.ndarray, "*shape"]
    ) -> Float[np.ndarray, "*shape"]:
        """Return one axis's real permittivity, refusing a range or loss by name."""
        # The range is tested directly, so that its refusal does not depend on
        # whether the model has warned before (SEP 8 section 5.5). The wavelength is
        # formed as GlassIndex forms it; at an exact endpoint the two may differ by
        # an ulp, and the model's own warning below then refuses instead.
        shortest, longest = model.wavelength_range
        wavelength = 2.0 * math.pi * C / omega
        outside = (wavelength < shortest) | (wavelength > longest)
        if np.any(outside):
            first = float(wavelength[outside].flat[0])
            msg = (
                f"principal permittivity {axis} is evaluated outside its model's "
                f"range, {shortest!r} to {longest!r} m ({model.source}), at a "
                f"wavelength of {first!r} m"
            )
            raise CrystalError(msg)
        with warnings.catch_warnings():
            # What else a model reports in this category (a gap between optmat's
            # qualified intervals, an absorption a transparent adapter drops) is a
            # refusal too, but only when the model raises it: see the Notes of
            # principal_permittivity.
            warnings.simplefilter("error", MaterialRangeWarning)
            try:
                permittivity = np.asarray(model.permittivity(omega))
            except MaterialRangeWarning as model_warning:
                msg = f"principal permittivity {axis}: its model warns: {model_warning}"
                raise CrystalError(msg) from model_warning
        # A transparent model returns an exactly real square (k = 0), so any
        # imaginary part is loss, which the crystal model does not carry (#957).
        if np.any(np.imag(permittivity) != 0.0):
            largest = float(np.max(np.abs(np.imag(permittivity))))
            msg = (
                f"principal permittivity {axis} must be real (a transparent crystal; "
                f"loss is not supported yet), got an imaginary part of {largest!r}"
            )
            raise CrystalError(msg)
        real = np.real(permittivity)
        if np.any(real <= 0.0):
            msg = (
                f"principal permittivity {axis} must be positive (a transparent "
                f"crystal), got {float(np.min(real))!r}"
            )
            raise CrystalError(msg)
        return real

    def permittivity_lab(
        self, omega: Float[np.ndarray, "*shape"], orientation: CrystalOrientation
    ) -> Float[np.ndarray, "*shape 3 3"]:
        """Return the laboratory relative permittivity tensor ``R diag(eps) R^T``.

        Parameters
        ----------
        omega : numpy.ndarray
            Angular frequency in rad/s, any shape, as for
            :meth:`principal_permittivity`.
        orientation : CrystalOrientation
            The rotation ``R`` from the principal frame to the laboratory.

        Returns
        -------
        numpy.ndarray
            The real symmetric tensor, dimensionless, shape ``omega.shape + (3, 3)``;
            exactly symmetric.

        Raises
        ------
        CrystalError
            As :meth:`principal_permittivity`.

        Examples
        --------
        >>> import numpy as np
        >>> from solprop.crystal import CrystalMedium, CrystalOrientation
        >>> from solprop.physdata import SellmeierGlass
        >>> def constant(n):
        ...     return SellmeierGlass(
        ...         name="test", source="constant", wavelength_range=(2e-7, 5e-6),
        ...         citation="a dispersionless index", poles=((n**2 - 1.0, 0.0),))
        >>> medium = CrystalMedium(
        ...     permittivity=(constant(1.5), constant(1.5), constant(1.6)),
        ...     chi2=np.zeros((3, 6)), form="d", source="no tensor",
        ...     symmetry_tolerance=0.0)
        >>> along_axis_1 = CrystalOrientation.from_wave_normal(np.pi / 2, 0.0)
        >>> lab = medium.permittivity_lab(np.array(2.0e15), along_axis_1)
        >>> np.round(np.diag(lab), 6)  # axis 3, the extraordinary one, lies along lab x
        array([2.56, 2.25, 2.25])
        """
        return laboratory_permittivity(
            self.principal_permittivity(omega), orientation.rotation
        )

    def d_lab(self, orientation: CrystalOrientation) -> Float[np.ndarray, "3 6"]:
        """Return the contracted tensor in the laboratory frame.

        Parameters
        ----------
        orientation : CrystalOrientation
            The rotation ``R`` from the principal frame to the laboratory.

        Returns
        -------
        numpy.ndarray
            ``R_ia R_jb R_kc d_abc`` contracted, in m/V, shape (3, 6), columns in the
            order (xx, yy, zz, yz, xz, xy).

        Examples
        --------
        >>> import numpy as np
        >>> from solprop.crystal import CrystalMedium, CrystalOrientation
        >>> from solprop.physdata import SellmeierGlass
        >>> index = SellmeierGlass(
        ...     name="test", source="constant", wavelength_range=(2e-7, 5e-6),
        ...     citation="a dispersionless index", poles=((1.25, 0.0),))
        >>> d = np.zeros((3, 6))
        >>> d[2, 2] = 2e-12  # d_333
        >>> medium = CrystalMedium(
        ...     permittivity=(index, index, index), chi2=d, form="d",
        ...     source="an illustrative tensor", symmetry_tolerance=1e-12)
        >>> along_axis_1 = CrystalOrientation.from_wave_normal(np.pi / 2, 0.0)
        >>> # Principal axis 3 lies along lab -x, so d_xxx = -d_333.
        >>> f"{medium.d_lab(along_axis_1)[0, 0]:.3e}"
        '-2.000e-12'
        """
        rotation = orientation.rotation
        return contract(rotate_tensor(expand_contracted(self.d), rotation))
