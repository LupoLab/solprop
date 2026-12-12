# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The magnetic field of a branch and the axial Poynting flux (SEP 8 sections 4.3, 6.5).

``magnetic_map`` forms ``h_j = k_j x e_j / (omega mu0)`` from a branch's electric field
and axial wavenumber, the map ``F_H`` that section 6.5 never tabulates;
``axial_flux_density`` is the cycle-averaged ``S_z`` of two phasors. The references do
not pass through the code under test: the solver's own ``h_x`` and ``h_y``, which come
from the Berreman eigenvector rather than from ``k x e``; the equal-flux normalisation
``eps0 c / 2`` the branch tables are built to; Ampere's law for the two waves of a
uniaxial crystal written in closed form; and a vacuum plane wave by hand.

Tolerances of class R (``docs/dev/testing.md`` section 3). The solver comparisons use
the bound of the branch tests: ``gamma(64)`` (LAPACK's backward error on a 4 x 4 matrix
and a few tens of roundings) times the eigenproblem's condition number
``cond(V) ||K|| / (omega / c)`` of the scaled eigenvector matrix, per sample.
"""

import inspect
import re

import numpy as np
import pytest

import solprop.crystal.poynting as poynting_module
from bounds import EPS, assert_within, gamma
from builders import biaxial_medium, scaled_berreman
from runtime_types import unchecked
from solprop.constants import EPS0, C
from solprop.crystal import CrystalOrientation, forward_branches, masked_branches
from solprop.crystal.poynting import axial_flux_density, magnetic_map
from solprop.exceptions import CrystalError

# Test values: SEP 8 Appendix E sets no separation margin or cutoff fraction.
_SEPARATION_MARGIN = 1e-3
_CUTOFF_FRACTION = 0.05

# See the module docstring: the branch tests' rounding budget.
_EIGEN_ROUNDING = gamma(64)

_Z0 = 1.0 / (EPS0 * C)
"""The vacuum impedance from EPS0 and C, ohm."""

_MEDIUM = biaxial_medium(1.5, 1.6, 1.7)
"""A biaxial crystal of constant indices."""

_ORIENTATION = CrystalOrientation.from_wave_normal(0.4, 0.3, 0.7)
"""A generic tilt: no principal axis along a laboratory axis."""


def _samples() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return 20 samples (omega, k_x, k_y): q = 0 among them, |q| up to 1.2 omega / c.

    Frequencies from 1.6 um to 600 nm; the transverse wavevector's size grows to
    1.2 omega / c, inside the smallest index 1.5 (every root propagating), at azimuths
    that turn through the plane.
    """
    count = 20
    omega = 2.0 * np.pi * C / np.linspace(1.6e-6, 600e-9, count)
    size = np.linspace(0.0, 1.2, count) * omega / C
    azimuth = np.linspace(0.0, 2.0 * np.pi, count, endpoint=False) + 0.3
    return omega, size * np.cos(azimuth), size * np.sin(azimuth)


def _conditioning(permittivity, omega, k_x, k_y) -> np.ndarray:
    """Return cond(V) ||K|| / (omega / c) of each sample's scaled Berreman matrix.

    Recomputed here as the branch tests compute it, per sample at its own frequency.
    """
    scaled, _ = scaled_berreman(permittivity, omega, k_x, k_y)
    _, vectors = np.linalg.eig(scaled)
    return (
        np.linalg.cond(vectors) * np.linalg.norm(scaled, 2, axis=(-2, -1)) / (omega / C)
    )


def _cross_z(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Return ``(left x right)_z`` of two (..., 3) vectors."""
    return left[..., 0] * right[..., 1] - left[..., 1] * right[..., 0]


def test_magnetic_map_matches_forward_branches():
    # SEP 8 section 4.3: h_j = k_j x e_j / (omega mu0). The solver's h_x and h_y are
    # rows of its Berreman eigenvector, not formed from k x e, so the two agree to the
    # eigenvector's residual.
    omega, k_x, k_y = _samples()
    permittivity = _MEDIUM.permittivity_lab(omega, _ORIENTATION)
    branches = forward_branches(
        permittivity, omega, k_x, k_y, separation_margin=_SEPARATION_MARGIN
    )
    actual = magnetic_map(branches.electric, branches.k_z, omega, k_x, k_y)
    expected = np.asarray(branches.magnetic)
    conditioning = _conditioning(permittivity, omega, k_x, k_y)
    largest = np.max(np.abs(expected), axis=(-2, -1))
    bound = (_EIGEN_ROUNDING * conditioning * largest)[:, None, None]
    assert_within(
        actual,
        expected,
        np.broadcast_to(bound, expected.shape),
        elementwise=True,
        what="k x e / (omega mu0) against the solver's h",
    )


def test_magnetic_map_equal_flux():
    # SEP 8 section 4.3 (equal flux, section 4.4): (e_j x h_j)_z / 2 = eps0 c / 2 at
    # every admitted sample, and no cross-branch flux at one frequency and q,
    # (e_0 x h_1 + e_1 x h_0)_z = 0 (power orthogonality of a lossless medium).
    omega, k_x, k_y = _samples()
    permittivity = _MEDIUM.permittivity_lab(omega, _ORIENTATION)
    masked = masked_branches(
        permittivity,
        omega,
        k_x,
        k_y,
        separation_margin=_SEPARATION_MARGIN,
        cutoff_fraction=_CUTOFF_FRACTION,
    )
    assert masked.admitted.all()
    branches = masked.branches
    magnetic = magnetic_map(branches.electric, branches.k_z, omega, k_x, k_y)
    e_0, e_1 = branches.electric[..., 0], branches.electric[..., 1]
    h_0, h_1 = magnetic[..., 0], magnetic[..., 1]
    unit = EPS0 * C
    flux = np.stack([_cross_z(e_0, h_0), _cross_z(e_1, h_1)], axis=-1) / 2.0
    cross = _cross_z(e_0, h_1) + _cross_z(e_1, h_0)
    bound = _EIGEN_ROUNDING * _conditioning(permittivity, omega, k_x, k_y)
    assert_within(
        flux / unit,
        np.full(flux.shape, 0.5),
        np.broadcast_to(bound[:, None], flux.shape),
        elementwise=True,
        what="(e_j x h_j)_z / 2 over eps0 c",
    )
    assert np.all(np.abs(cross) / unit <= bound), np.max(np.abs(cross) / unit / bound)


@pytest.mark.parametrize("transverse", [0.2, 0.7, 1.2])
def test_magnetic_map_obeys_amperes_law_in_a_uniaxial_crystal(transverse):
    # SEP 8 section 4.2's plane-wave Maxwell equations: given k and e of each wave in
    # closed form, h must satisfy k x h = -omega eps0 eps e, a law that involves the
    # permittivity, which magnetic_map never sees. A uniaxial crystal, its optic axis
    # along laboratory x, k in the xz plane at q = (k_x, 0), k_x = transverse k0:
    # - ordinary: e = (0, 1, 0), k_z = sqrt(n_o^2 k0^2 - k_x^2);
    # - extraordinary: e = (-k_x k_z, 0, n_e^2 k_x^2 / n_o^2), from the x row of
    #   k (k . e) - |k|^2 e + k0^2 eps e = 0, k_z = n_e sqrt(k0^2 - k_x^2 / n_o^2)
    #   (its z row then vanishes identically).
    n_o, n_e = 1.66, 1.55
    omega = 2.0 * np.pi * C / 1030e-9
    k0 = omega / C
    k_x = transverse * k0
    k_z = np.array(
        [np.sqrt(n_o**2 * k0**2 - k_x**2), n_e * np.sqrt(k0**2 - k_x**2 / n_o**2)]
    )
    electric = np.array(
        [[0.0, -k_x * k_z[1]], [1.0, 0.0], [0.0, n_e**2 * k_x**2 / n_o**2]]
    )
    electric[:, 1] /= np.linalg.norm(electric[:, 1])
    permittivity = np.diag([n_e**2, n_o**2, n_o**2])
    magnetic = magnetic_map(
        electric, k_z, np.array(omega), np.array(k_x), np.array(0.0)
    )
    for j in range(2):
        wavevector = np.array([k_x, 0.0, k_z[j]])
        # Each component of k x (k x e) / (omega mu0) cancels between two terms of
        # size |k|^2 |e| / (omega mu0), |e| = 1: the scale of the rounding.
        scale = np.linalg.norm(wavevector) ** 2 * EPS0 * C**2 / omega
        assert_within(
            np.cross(wavevector, magnetic[:, j]),
            -omega * EPS0 * permittivity @ electric[:, j],
            gamma(16),
            scale=scale,
            what=f"Ampere's law, wave {j}",
        )
    # Walk-off (SEP 8 section 4.7): the Poynting vector of the extraordinary wave is
    # normal to its index surface k_x^2 / n_o^2 + k_z^2 / n_e^2 = k0^2, whose
    # gradient is 2 (k_x / n_o^2, 0, k_z / n_e^2); so S_x / S_z =
    # k_x n_e^2 / (k_z n_o^2). The ordinary wave's S is along k, S_x / S_z = k_x / k_z.
    poynting = np.cross(electric, magnetic, axisa=0, axisb=0) / 2.0
    expected = np.array([k_x / k_z[0], k_x * n_e**2 / (k_z[1] * n_o**2)])
    # A few roundings in each S component and the closed forms.
    assert_within(
        poynting[:, 0] / poynting[:, 2], expected, gamma(16), what="S_x / S_z"
    )


def test_magnetic_map_is_zero_off_mask():
    # SEP 8 section 4.5: off the mask F_E = 0, so F_H = 0 there, exactly, whatever
    # the sample's frequency (the zero bin and negative bins included).
    omega, k_x, k_y = _samples()
    # Beyond every index: evanescent, off the mask.
    k_x = k_x.copy()
    k_x[::3] = 2.0 * omega[::3] / C
    masked = masked_branches(
        _MEDIUM.permittivity_lab(omega, _ORIENTATION),
        omega,
        k_x,
        k_y,
        separation_margin=_SEPARATION_MARGIN,
        cutoff_fraction=_CUTOFF_FRACTION,
    )
    off = ~masked.admitted
    assert off.sum() == 7
    branches = masked.branches
    magnetic = magnetic_map(branches.electric, branches.k_z, omega, k_x, k_y)
    assert np.all(magnetic[off] == 0.0)
    assert np.all(np.any(magnetic[~off] != 0.0, axis=(-2, -1)))
    # Samples that carry no field at a frequency that is zero or negative.
    zero = magnetic_map(
        np.zeros((3, 3, 2)),
        np.zeros((3, 2)),
        np.array([0.0, -1e15, 1e15]),
        np.array([1e6, 0.0, 0.0]),
        np.zeros(3),
    )
    assert np.all(zero == 0.0)


def test_magnetic_map_broadcasts_over_leading_axes():
    # A column's q against a frequency axis: (n_columns, 1) with (n_omega,).
    omega, k_x, k_y = _samples()
    permittivity = _MEDIUM.permittivity_lab(omega, _ORIENTATION)
    branches = forward_branches(
        permittivity, omega, k_x, k_y, separation_margin=_SEPARATION_MARGIN
    )
    electric = np.broadcast_to(branches.electric, (2, *branches.electric.shape))
    k_z = np.broadcast_to(branches.k_z, (2, *branches.k_z.shape))
    stacked = magnetic_map(electric, k_z, omega, k_x[None, :], k_y)
    single = magnetic_map(branches.electric, branches.k_z, omega, k_x, k_y)
    assert stacked.shape == (2, 20, 3, 2)
    assert np.array_equal(stacked[1], single)


def test_magnetic_map_takes_a_route_tables_layout_with_the_frequency_axis_moved():
    # The tables keep F_E as (n_columns, 3, 2, n_omega) and k_z as
    # (n_columns, 2, n_omega). With n_columns == n_omega a q of shape (n_columns,)
    # would broadcast along the frequency axis without an error; the correct call
    # moves the frequency axis and passes q as (n_columns, 1). Reference: one call
    # per sample.
    count = 4
    omega = 2.0 * np.pi * C / np.linspace(1.4e-6, 700e-9, count)
    q_x = np.linspace(0.0, 0.3, count) * omega[0] / C
    q_y = np.linspace(0.1, -0.2, count) * omega[0] / C
    columns, bins = np.meshgrid(np.arange(count), np.arange(count), indexing="ij")
    branches = forward_branches(
        _MEDIUM.permittivity_lab(omega[bins], _ORIENTATION),
        omega[bins],
        q_x[columns],
        q_y[columns],
        separation_margin=_SEPARATION_MARGIN,
    )
    field_map = np.moveaxis(np.asarray(branches.electric), 1, -1)
    k_z = np.moveaxis(np.asarray(branches.k_z), 1, -1)
    assert field_map.shape == (count, 3, 2, count)
    assert k_z.shape == (count, 2, count)

    magnetic = magnetic_map(
        np.moveaxis(field_map, -1, 1),
        np.moveaxis(k_z, -1, 1),
        omega,
        q_x[:, np.newaxis],
        q_y[:, np.newaxis],
    )
    looped = np.empty((count, count, 3, 2))
    for column in range(count):
        for bin_ in range(count):
            looped[column, bin_] = magnetic_map(
                field_map[column, :, :, bin_],
                k_z[column, :, bin_],
                np.array(omega[bin_]),
                np.array(q_x[column]),
                np.array(q_y[column]),
            )
    assert np.array_equal(magnetic, looped)
    # The silent mistake this layout avoids.
    misplaced = magnetic_map(
        np.moveaxis(field_map, -1, 1), np.moveaxis(k_z, -1, 1), omega, q_x, q_y
    )
    assert not np.allclose(misplaced, looped, rtol=1e-3, atol=0.0)


def test_magnetic_map_refuses_a_non_positive_frequency_where_a_field_is():
    electric = np.zeros((2, 3, 2))
    electric[1, 0, 0] = 1.0
    with pytest.raises(
        CrystalError, match=re.escape("omega must be positive where electric is")
    ) as caught:
        magnetic_map(
            electric, np.zeros((2, 2)), np.array([1e15, 0.0]), np.zeros(2), np.zeros(2)
        )
    assert "0.0 rad/s at sample (1,)" in str(caught.value)


@pytest.mark.parametrize(
    ("electric", "k_z", "omega", "words"),
    [
        (np.zeros((3, 3)), np.zeros(2), np.array(1.0), "electric must have shape"),
        (np.zeros(2), np.zeros(2), np.array(1.0), "electric must have shape"),
        (np.zeros((3, 2)), np.zeros(3), np.array(1.0), "k_z must have shape"),
        (np.zeros((3, 2)), np.array(0.0), np.array(1.0), "k_z must have shape"),
        (np.zeros((3, 2)), np.zeros(2), np.full(2, np.nan), "omega must be finite"),
        (np.zeros((4, 3, 2)), np.zeros((3, 2)), np.array(1.0), "must broadcast"),
        # A phasor where the real map belongs is refused, never truncated.
        (
            np.zeros((3, 2), complex),
            np.zeros(2),
            np.array(1.0),
            "electric must be real",
        ),
    ],
)
def test_magnetic_map_refuses_malformed_arguments(electric, k_z, omega, words):
    with pytest.raises(CrystalError, match=re.escape(words)):
        # Past the runtime annotation checks, as production calls it.
        unchecked(magnetic_map)(electric, k_z, omega, np.array(0.0), np.array(0.0))


def test_axial_flux_density_of_a_vacuum_plane_wave():
    # S_z = Re(E x H*)_z / 2 = E0^2 / (2 Z0) for E = (E0, 0, 0), H = (0, E0 / Z0, 0),
    # Z0 = 1 / (eps0 c); and the same for the wave polarised along y,
    # H = (-E0 / Z0, 0, 0), whose flux enters through the second term.
    e0 = 3.0e9 * np.exp(0.7j)
    expected = abs(e0) ** 2 / (2.0 * _Z0)
    along_x = axial_flux_density(
        np.array([e0, 0.0, 0.0]), np.array([0.0, e0 / _Z0, 0.0])
    )
    along_y = axial_flux_density(
        np.array([0.0, e0, 0.0]), np.array([-e0 / _Z0, 0.0, 0.0])
    )
    # A handful of roundings: E0 / Z0, the product with the conjugate, the halving.
    assert_within(along_x, expected, 4 * EPS, what="S_z of the x-polarised wave")
    assert_within(along_y, expected, 4 * EPS, what="S_z of the y-polarised wave")
    assert along_x.shape == ()


def test_axial_flux_density_broadcasts_and_reads_only_transverse_components():
    # The cycle average of quadrature phasors is zero, and E_z, H_z carry no axial flux.
    electric = np.array([[1.0, 0.0, 5.0], [1.0, 0.0, 5.0]], dtype=complex)
    magnetic = np.array([[0.0, 1j, 7.0], [0.0, 2.0, -7.0]], dtype=complex)
    assert np.array_equal(axial_flux_density(electric, magnetic), [0.0, 1.0])


@pytest.mark.parametrize(
    ("electric", "magnetic", "words"),
    [
        (np.zeros(2, complex), np.zeros(3, complex), "electric must have shape"),
        (np.zeros(3, complex), np.zeros((1, 2), complex), "magnetic must have shape"),
        (
            np.array([np.inf, 0, 0], complex),
            np.zeros(3, complex),
            "electric must be finite",
        ),
        (
            np.zeros(3, complex),
            np.array([0, complex(0, np.nan), 0]),
            "magnetic must be finite",
        ),
        (np.zeros((2, 3), complex), np.zeros((4, 3), complex), "must broadcast"),
    ],
)
def test_axial_flux_density_refuses_malformed_arguments(electric, magnetic, words):
    with pytest.raises(CrystalError, match=re.escape(words)):
        unchecked(axial_flux_density)(electric, magnetic)


def test_poynting_never_imports_mu0():
    # #1009: the rounded CODATA MU0 breaks mu0 eps0 c^2 = 1 by about 1e-12; the module
    # derives mu0 from EPS0 and C instead.
    assert "MU0" not in inspect.getsource(poynting_module)
