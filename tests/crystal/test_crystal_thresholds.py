# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The thresholds of SEP 8 Appendix E, carried as one object with no defaults.

``CrystalThresholds`` holds every threshold a crystal run's translation uses, each a
required field, and hands them to the branch, gauge and degeneracy functions as keyword
dictionaries. The comparisons here are structural (class P of ``docs/dev/testing.md``
section 3): a call with the splatted keywords is the same call as the explicit one, so
its results are compared bit for bit.
"""

import dataclasses
import math

import numpy as np
import pytest

from builders import uniaxial_medium
from runtime_types import unchecked
from solprop.constants import C
from solprop.crystal import (
    CrystalOrientation,
    CrystalThresholds,
    apply_gauge,
    check_no_degeneracy,
    forward_branches,
    masked_branches,
)
from solprop.exceptions import CrystalError

# Test values: SEP 8 Appendix E sets none of these thresholds yet.
_VALUES: dict[str, float | int] = {
    "cutoff_fraction": 0.01,
    "separation_margin": 1e-3,
    "angular_margin": 1e-3,
    "birefringence_tolerance": 1e-6,
    "n_band_samples": 32,
    "anchor_tolerance": 1e-3,
    "sign_bound": 0.5,
    "product_margin": 0.5,
}

_OMEGA = 2.0 * np.pi * C / 800e-9
"""800 nm, inside the test models' range, rad/s."""


def _thresholds(**changes: object) -> CrystalThresholds:
    """Build thresholds from the test values, with `changes`, as production does.

    The test session's annotation check would refuse a value of the wrong type (a
    bool, a string, a NumPy integer) before the constructor's own check runs; a
    user's session has none, so the constructor is called past it.
    """
    thresholds = object.__new__(CrystalThresholds)
    unchecked(CrystalThresholds.__init__)(thresholds, **{**_VALUES, **changes})
    return thresholds


def test_thresholds_have_no_defaults() -> None:
    """Appendix E: no threshold has a value yet, so none has a default."""
    fields = dataclasses.fields(CrystalThresholds)
    assert {field.name for field in fields} == set(_VALUES)
    for field in fields:
        assert field.default is dataclasses.MISSING, field.name
        assert field.default_factory is dataclasses.MISSING, field.name
    with pytest.raises(TypeError):
        CrystalThresholds()  # pyright: ignore[reportCallIssue]
    with pytest.raises(TypeError):
        CrystalThresholds(*_VALUES.values())  # pyright: ignore[reportCallIssue]


_REFUSED = [
    ("cutoff_fraction", np.nextafter(0.0, -1.0)),
    ("cutoff_fraction", math.nan),
    ("cutoff_fraction", math.inf),
    ("separation_margin", 0.0),
    ("separation_margin", -1e-3),
    ("separation_margin", math.inf),
    ("angular_margin", np.nextafter(0.0, -1.0)),
    ("angular_margin", math.nan),
    ("birefringence_tolerance", -1e-6),
    ("birefringence_tolerance", math.inf),
    ("n_band_samples", True),
    ("n_band_samples", 1),
    ("n_band_samples", 32.0),
    ("n_band_samples", "32"),
    ("anchor_tolerance", 0.0),
    ("anchor_tolerance", 0.5),
    ("anchor_tolerance", math.nan),
    ("sign_bound", 0.0),
    ("sign_bound", 1.0),
    ("sign_bound", math.nan),
    ("product_margin", 0.0),
    ("product_margin", np.nextafter(2.0 / 3.0, 1.0)),
    ("product_margin", math.nan),
    ("cutoff_fraction", "0.01"),
]


@pytest.mark.parametrize(("name", "value"), _REFUSED)
def test_thresholds_refuse_each_field_out_of_range(name: str, value: object) -> None:
    """Appendix E: a value outside a threshold's range is refused, naming the field."""
    with pytest.raises(CrystalError, match=rf"^{name} must"):
        _thresholds(**{name: value})


_ADMITTED = [
    ("cutoff_fraction", 0.0),
    ("angular_margin", 0.0),
    ("birefringence_tolerance", 0.0),
    ("separation_margin", 5e-324),
    ("n_band_samples", 2),
    ("n_band_samples", np.int64(3)),
    ("anchor_tolerance", np.nextafter(0.5, 0.0)),
    ("sign_bound", np.nextafter(1.0, 0.0)),
    ("product_margin", 2.0 / 3.0),
]


@pytest.mark.parametrize(("name", "value"), _ADMITTED)
def test_thresholds_admit_each_bound(name: str, value: float) -> None:
    """Appendix E: each range's closed end is admitted, and stored as a plain number."""
    stored = getattr(_thresholds(**{name: value}), name)
    expected_type = int if name == "n_band_samples" else float
    # Exact: the stored value is the given one, converted to a plain Python number.
    assert type(stored) is expected_type
    assert stored == value


def test_thresholds_are_frozen() -> None:
    """The thresholds a run records cannot change after construction."""
    thresholds = _thresholds()
    with pytest.raises(dataclasses.FrozenInstanceError):
        thresholds.sign_bound = 0.9  # pyright: ignore[reportAttributeAccessIssue]


def test_threshold_keywords_call_the_phase_one_functions() -> None:
    """Sections 4.5 and 6.3 parts 1-4: each view is the keywords its function takes.

    A splatted call must be the explicit call, so the results are compared exactly.
    """
    thresholds = _thresholds()
    assert thresholds.masked_keywords() == {
        "separation_margin": _VALUES["separation_margin"],
        "cutoff_fraction": _VALUES["cutoff_fraction"],
    }
    assert thresholds.gauge_keywords() == {
        "anchor_tolerance": _VALUES["anchor_tolerance"],
        "sign_bound": _VALUES["sign_bound"],
    }
    assert thresholds.degeneracy_keywords() == {
        "angular_margin": _VALUES["angular_margin"],
        "birefringence_tolerance": _VALUES["birefringence_tolerance"],
        "n_band_samples": _VALUES["n_band_samples"],
    }

    medium = uniaxial_medium(1.66, 1.55)
    orientation = CrystalOrientation.from_wave_normal(0.5, 0.0)
    omega = np.full(5, _OMEGA)
    k_x = np.linspace(-0.3, 0.3, 5) * _OMEGA / C
    k_y = np.zeros(5)
    permittivity = medium.permittivity_lab(omega, orientation)

    splatted = masked_branches(
        permittivity, omega, k_x, k_y, **thresholds.masked_keywords()
    )
    explicit = masked_branches(
        permittivity,
        omega,
        k_x,
        k_y,
        separation_margin=_VALUES["separation_margin"],
        cutoff_fraction=_VALUES["cutoff_fraction"],
    )
    assert np.array_equal(splatted.admitted, explicit.admitted)
    assert np.array_equal(splatted.reason, explicit.reason)
    assert np.array_equal(splatted.branches.k_z, explicit.branches.k_z)
    assert np.array_equal(splatted.branches.electric, explicit.branches.electric)

    margin = thresholds.separation_margin
    table = forward_branches(permittivity, omega, k_x, k_y, separation_margin=margin)
    anchor = forward_branches(
        permittivity[2],
        np.array(omega[2]),
        np.array(0.0),
        np.array(0.0),
        separation_margin=margin,
    )
    gauged = apply_gauge(table, anchor, **thresholds.gauge_keywords())  # pyright: ignore[reportArgumentType]
    reference = apply_gauge(
        table,
        anchor,
        anchor_tolerance=_VALUES["anchor_tolerance"],
        sign_bound=_VALUES["sign_bound"],
    )
    assert np.array_equal(gauged.electric, reference.electric)
    assert np.array_equal(gauged.magnetic, reference.magnetic)

    # A splatted dict[str, float | int] cannot be matched to typed keywords by the
    # type checker; the runtime check of the test session checks the call instead.
    check_no_degeneracy(
        medium,
        orientation,
        omega_min=0.9 * _OMEGA,
        omega_max=1.1 * _OMEGA,
        cone_half_angle=0.1,
        **thresholds.degeneracy_keywords(),  # pyright: ignore[reportArgumentType]
    )
