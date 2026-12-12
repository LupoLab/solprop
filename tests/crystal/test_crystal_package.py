# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The crystal package and its error exist where the rest of the package expects them.

SEP 8 Phase 0: ``solprop.crystal`` holds the plane-wave physics of birefringent
second-order crystals, and every refusal in it raises :class:`CrystalError`.
"""

import importlib
import pickle

import numpy as np
import pytest

import solprop
from builders import uniaxial_medium
from runtime_types import unchecked
from solprop.constants import C
from solprop.crystal import (
    CrystalMedium,
    CrystalOrientation,
    ForwardBranches,
    branch_coupling,
    contract,
    expand_contracted,
    forward_branches,
    kleinman_defect,
    optic_axes,
    rotate_tensor,
    source_map,
    symmetric_part,
)
from solprop.exceptions import (
    CrystalError,
    PlaneNormalRequiredError,
    SignAmbiguityError,
    SolpropError,
)


def test_crystal_error_is_a_solprop_error():
    assert issubclass(CrystalError, SolpropError)
    assert issubclass(CrystalError, ValueError)


_CRYSTAL_ERRORS = {
    CrystalError: ({}, ()),
    SignAmbiguityError: (
        {"sample": (3, 7), "branch": 1, "cosine": -0.25},
        ("sample", "branch", "cosine"),
    ),
    PlaneNormalRequiredError: ({"axes": (1, 2)}, ("axes",)),
}
"""Each crystal error, the keywords it is built with, and the attributes they set."""


def test_every_crystal_error_survives_pickling():
    # A refusal raised in a scan worker returns by pickle as itself: its class, its
    # message, its keyword-only fields and the parameter every SolpropError carries.
    # The table must name every subclass, so a new one is not left out.
    def _subclasses(cls):
        return {cls} | {one for sub in cls.__subclasses__() for one in _subclasses(sub)}

    assert _subclasses(CrystalError) == set(_CRYSTAL_ERRORS)
    for cls, (keywords, names) in _CRYSTAL_ERRORS.items():
        error = cls("refused here", **keywords)
        error.parameter = "thresholds"
        copy = pickle.loads(pickle.dumps(error))
        assert type(copy) is cls
        assert str(copy) == "refused here" and copy.args == error.args
        assert copy.parameter == "thresholds"
        for name in names:
            assert getattr(copy, name) == getattr(error, name), name


def test_crystal_package_imports():
    crystal = importlib.import_module("solprop.crystal")
    assert "rotate_tensor" in crystal.__all__
    # A submodule of solprop is a lazy attribute of the package (PEP 562).
    assert solprop.crystal is crystal


# A complex array is refused by name at every public entry of the package that takes
# one, never truncated to its real part with a warning: a phasor or an envelope passed
# where a real quantity belongs is the caller's mistake (SEP 8 section 5.5).

_OMEGA = 2.0 * np.pi * C / 1e-6
_COMPLEX_D = np.zeros((3, 6), dtype=complex)
_COMPLEX_D3 = np.zeros((3, 3, 3), dtype=complex)


def _medium():
    return uniaxial_medium(1.5, 1.6)


def _branches():
    return forward_branches(
        2.25 * np.eye(3),
        np.array(_OMEGA),
        np.array(0.0),
        np.array(0.0),
        separation_margin=1e-3,
    )


def _construct(cls, **fields):
    # Past the test session's annotation checks, as production constructs it.
    instance = object.__new__(cls)
    unchecked(cls.__init__)(instance, **fields)
    return instance


def _complex_frequency_table() -> ForwardBranches:
    # A hand-built table whose recorded omega is complex: source_map reads it.
    table = _branches()
    return _construct(
        ForwardBranches,
        k_z=table.k_z,
        electric=table.electric,
        magnetic=table.magnetic,
        omega=table.omega + 0j,
        k_x=table.k_x,
        k_y=table.k_y,
    )


# forward_branches and permittivity_lab pass their arrays to berreman_matrices and
# principal_permittivity first, whose refusals are in the table and in
# test_crystal_berreman.py.
_COMPLEX_CALLS = {
    "expand_contracted": (lambda: unchecked(expand_contracted)(_COMPLEX_D), "d"),
    "contract": (lambda: unchecked(contract)(_COMPLEX_D3), "d3"),
    "rotate_tensor d3": (
        lambda: unchecked(rotate_tensor)(_COMPLEX_D3, np.eye(3)),
        "d3",
    ),
    "rotate_tensor rotation": (
        lambda: unchecked(rotate_tensor)(np.zeros((3, 3, 3)), np.eye(3) + 0j),
        "rotation",
    ),
    "symmetric_part": (lambda: unchecked(symmetric_part)(_COMPLEX_D3), "d3"),
    "kleinman_defect": (lambda: unchecked(kleinman_defect)(_COMPLEX_D3), "d3"),
    "CrystalOrientation": (
        lambda: _construct(CrystalOrientation, rotation=np.eye(3) + 0j),
        "rotation",
    ),
    "CrystalMedium": (
        lambda: _construct(
            CrystalMedium,
            permittivity=_medium().permittivity,
            chi2=_COMPLEX_D,
            form="d",
            source="a test value",
            symmetry_tolerance=0.0,
        ),
        "chi2",
    ),
    "principal_permittivity": (
        lambda: unchecked(CrystalMedium.principal_permittivity)(
            _medium(), np.array([_OMEGA + 0j])
        ),
        "omega",
    ),
    "source_map": (
        lambda: unchecked(source_map)(_complex_frequency_table()),
        "branches.omega",
    ),
    "optic_axes": (
        lambda: unchecked(optic_axes)(np.array([2.25, 2.25, 2.56 + 0j])),
        "principal_permittivity",
    ),
    "branch_coupling": (
        lambda: unchecked(branch_coupling)(
            _COMPLEX_D, e_3=np.ones(3), e_1=np.ones(3), e_2=np.ones(3)
        ),
        "d_lab",
    ),
}


@pytest.mark.parametrize("case", list(_COMPLEX_CALLS))
def test_a_complex_array_is_refused_by_name(case: str) -> None:
    # Called past the test session's annotation checks, as production calls it.
    call, name = _COMPLEX_CALLS[case]
    with pytest.raises(CrystalError, match=rf"^{name} must be real"):
        call()
