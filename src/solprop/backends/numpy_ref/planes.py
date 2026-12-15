# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The reference's two operations of a transverse index profile (SEP 57).

- **The phase plane**: the state is taken to real space, multiplied at each point and
  frequency by ``exp(-i k(omega) (a u + b g))`` and taken back, then masked as after a
  step. ``u = sqrt(1 - 2 Delta f) - 1`` and ``g = |grad u|^2``; a unit's end planes
  take ``a = delta/3, b = 0`` and its middle plane ``a = 4 delta/3, b = delta^3/9``,
  which is ``(4 delta/3) (u + (delta^2/12) |grad u|^2)`` (SEP 57 section 4.4).
- **The remainder**: the stage's extra term ``-i R E = C (F (-i k u) B E)``, with
  ``C = W (k/K_z - 1)`` the windowed obliquity factor of each column
  (:func:`~solprop.translate.index_profile.obliquity`).

On the radial grid the transform to real space is the inverse of the projection,
``B = F^-1``, formed once: the quasi-discrete Hankel pair is only approximately
self-inverse (:class:`~solprop.hankel.QDHT`), and a plane is applied tens of thousands
of times a metre, so ``F diag(phi) F^-1`` keeps a constant phase exactly a constant and
the plane's eigenvalues exactly the phases. The remainder's matrix ``F diag(u) F^-1`` is
formed once too. On the Cartesian and line grids the transverse FFT pair is exact, and
nothing of the state's size is stored: the phases and the column factor are formed per
chunk of points or columns.
"""

import numpy as np
from jaxtyping import Complex, Float

from solprop.exceptions import BackendError
from solprop.stepper.lattice import PlaneKind
from solprop.translate.index_profile import (
    ProfilePath,
    gradient_term,
    local_shape,
    obliquity,
)
from solprop.translate.problem import PropagationProblem
from solprop.transverse_profile import PowerLawProfile

__all__ = ["IndexPlanes", "plane_weights"]

_State = Complex[np.ndarray, "n_modes n_pol n_omega"]


def plane_weights(kind: PlaneKind, delta: float) -> tuple[float, float]:
    """Return a plane's weights ``(a, b)`` on ``u`` and ``|grad u|^2``.

    Parameters
    ----------
    kind : solprop.stepper.lattice.PlaneKind
        Which plane of a unit.
    delta : float
        The unit's interval, m.

    Returns
    -------
    tuple of float
        ``(delta/3, 0)`` at a unit's ends, ``(4 delta/3, delta^3/9)`` at its middle,
        in m and m^3.
    """
    if kind is PlaneKind.MIDDLE:
        return 4.0 * delta / 3.0, delta**3 / 9.0
    return delta / 3.0, 0.0


class IndexPlanes:
    """The phase planes and the remainder of one problem's profile, on the reference.

    Parameters
    ----------
    problem : solprop.translate.problem.PropagationProblem
        A validated problem whose geometry carries a profile.
    node_chunk : int
        Points (or columns) formed at once, at least one.
    path : solprop.translate.index_profile.ProfilePath or None, optional
        A taper's numbers: each plane's phase is formed from the power law at that
        plane, and the remainder from it at the centre of the interval the march is
        in, composed again when the interval changes (SEP 57 section 4.7).

    Raises
    ------
    BackendError
        If the problem carries no profile.
    """

    def __init__(
        self,
        problem: PropagationProblem,
        node_chunk: int,
        path: ProfilePath | None = None,
    ) -> None:
        """Form the fields at the nodes and, radially, the two dense matrices."""
        transform = problem.transform
        geometry = transform.geometry
        if geometry is None or geometry.profile is None:
            raise BackendError("the problem carries no transverse index profile")
        profile = geometry.profile
        self._profile = profile
        self._kind = geometry.kind
        self._shape = geometry.shape
        self._chunk = max(1, int(node_chunk))
        self._path = path
        self._coordinates = geometry.coordinates
        self._interval = -1
        contrast, squared = profile.contrast_fields(geometry.coordinates)
        self._u = local_shape(contrast)
        self._g = gradient_term(contrast, squared)
        self._remainder_u = self._u
        self._active = np.flatnonzero(profile.active)
        self._k = profile.wavenumber[self._active]
        if self._kind == "radial":
            forward = np.asarray(transform.projection, dtype=np.float64)
            inverse = np.linalg.inv(forward)
            self._forward = forward
            self._inverse = inverse
            self._remainder_matrix = forward @ (self._u[:, None] * inverse)
            kperp_sq = geometry.spectral_axes[0] ** 2
            # Radially the column factor is (n_r, n_omega), a tenth of a gigabyte at
            # the use case's size, and stored (SEP 57 section 6.3, rule 1).
            self._column_factor: Float[np.ndarray, "n_cols n_act"] | None = (
                -1j * obliquity(profile, kperp_sq)[:, self._active] * self._k
            )
        else:
            kx, ky = geometry.spectral_axes
            self._kperp_sq = np.add.outer(ky**2, kx**2).reshape(-1)
            self._column_factor = None

    @property
    def matrix_bytes(self) -> int:  # numpydoc ignore=RT01
        """The radial matrices' and column factor's bytes, for the memory ledger."""
        if self._kind != "radial":
            return 0
        assert self._column_factor is not None
        return (
            self._forward.nbytes
            + self._inverse.nbytes
            + self._remainder_matrix.nbytes
            + self._column_factor.nbytes
        )

    def _fields(self, radius: float, contrast: float) -> tuple[np.ndarray, np.ndarray]:
        """Return ``u`` and ``|grad u|^2`` at the nodes of a taper's cross-section."""
        profile = self._profile
        law = PowerLawProfile(contrast, radius, profile.exponent, profile.centre)
        x, y = self._coordinates[:, 0], self._coordinates[:, 1]
        values = law.contrast_shape(x, y)
        gx, gy = law.contrast_gradient(x, y)
        return local_shape(values), gradient_term(values, gx * gx + gy * gy)

    def _enter(self, path: ProfilePath, interval: int) -> None:
        """Take the remainder at the centre of an interval of a taper's lattice.

        A unit reopened after an abandoned step enters its interval again, which it
        holds already.
        """
        if interval == self._interval:
            return
        self._interval = interval
        u, _ = self._fields(
            float(path.centre_radius[interval]),
            float(path.centre_contrast[interval]),
        )
        self._remainder_u = u
        if self._kind == "radial":
            self._remainder_matrix = self._forward @ (u[:, None] * self._inverse)

    def _phase(
        self,
        rows: slice,
        weight: float,
        gradient: float,
        fields: tuple[np.ndarray, np.ndarray],
    ) -> Complex[np.ndarray, "n_rows n_act"]:
        u, g = fields
        exponent = weight * u[rows] + gradient * g[rows]
        return np.exp(-1j * exponent[:, None] * self._k[None, :])

    def _to_real(self, state: _State) -> _State:
        if self._kind == "radial":
            flat = state.reshape(state.shape[0], -1)
            return (self._inverse @ flat).reshape(state.shape)
        nx, ny = self._shape
        shape = (ny, nx, *state.shape[1:])
        return np.fft.ifft2(state.reshape(shape), axes=(0, 1)).reshape(state.shape)

    def _to_spectrum(self, physical: _State) -> _State:
        if self._kind == "radial":
            flat = physical.reshape(physical.shape[0], -1)
            return (self._forward @ flat).reshape(physical.shape)
        nx, ny = self._shape
        shape = (ny, nx, *physical.shape[1:])
        return np.fft.fft2(physical.reshape(shape), axes=(0, 1)).reshape(physical.shape)

    def apply(
        self, state: _State, kind: PlaneKind, delta: float, plane: int = 0
    ) -> _State:
        """Return the state after one phase plane, unmasked.

        Parameters
        ----------
        state : numpy.ndarray
            The committed state, shape ``(n_modes, n_pol, n_omega)``; not modified.
        kind : solprop.stepper.lattice.PlaneKind
            Which plane of a unit.
        delta : float
            The unit's interval, m.
        plane : int, optional
            The plane's number on the lattice: a taper's numbers are read there, and
            the interval it opens or divides becomes the remainder's.

        Returns
        -------
        numpy.ndarray
            A new array; bins off the active band are untouched.
        """
        weight, gradient = plane_weights(kind, delta)
        fields = (self._u, self._g)
        path = self._path
        if path is not None:
            fields = self._fields(
                float(path.radius[plane]), float(path.contrast[plane])
            )
            if kind is not PlaneKind.CLOSE:
                self._enter(path, plane)
        physical = self._to_real(state)
        active = self._active
        for first in range(0, physical.shape[0], self._chunk):
            rows = slice(first, first + self._chunk)
            # One advanced index, on the last axis: the selection keeps the layout
            # (rows, n_pol, n_active).
            physical[rows, :, active] = (
                physical[rows, :, active]
                * self._phase(rows, weight, gradient, fields)[:, None]
            )
        return self._to_spectrum(physical)

    def remainder(self, lab: _State) -> _State:
        """Return the stage's remainder term ``-i R E`` in the lab frame.

        Parameters
        ----------
        lab : numpy.ndarray
            The stage's lab-frame field, shape ``(n_modes, n_pol, n_omega)``.

        Returns
        -------
        numpy.ndarray
            ``C F (-i k u) B E``, zero off the active band, a new array.
        """
        active = self._active
        out = np.zeros_like(lab)
        if self._kind == "radial":
            assert self._column_factor is not None
            flat = lab[..., active].reshape(lab.shape[0], -1)
            mixed = (self._remainder_matrix @ flat).reshape(
                lab.shape[0], lab.shape[1], active.size
            )
            out[..., active] = mixed * self._column_factor[:, None, :]
            return out
        physical = self._to_real(lab)
        product = np.zeros_like(physical)
        for first in range(0, physical.shape[0], self._chunk):
            rows = slice(first, first + self._chunk)
            weight = (-1j * self._remainder_u[rows])[:, None] * self._k[None, :]
            product[rows, :, active] = physical[rows, :, active] * weight[:, None]
        spectrum = self._to_spectrum(product)
        for first in range(0, spectrum.shape[0], self._chunk):
            columns = slice(first, first + self._chunk)
            factor = obliquity(self._profile, self._kperp_sq[columns])[:, active]
            out[columns, :, active] = spectrum[columns, :, active] * factor[:, None]
        return out
