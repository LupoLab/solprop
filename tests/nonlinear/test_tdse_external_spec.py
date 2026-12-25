# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Declare an external atom: the record, its rules and its descriptor (SEP 64, V4, V6).

The pinned identities are those the package gave before the external atom existed: it
adds no field to another model's record.
"""

import json
import sys

import pytest
from tests.external_atoms import external_response as response
from tests.hacc_cases import (
    argon_response,
    hacc_response,
    preset_basis,
    tiny_argon_basis,
)

from solprop import sol
from solprop.exceptions import MaterialError
from solprop.grid import FieldGrid
from solprop.nonlinear.tdse import (
    ExternalAtom,
    TDSEBasis,
    TDSECalibration,
    TDSEExecution,
    TDSEGasResponse,
    TDSESampling,
)
from solprop.translate.tdse import TDSEDescriptor

_GRID = FieldGrid.from_limits(1e-3, 800e-9, (400e-9, 1600e-9), 10e-15)


def factory(**changes):
    """Return a factory record; its module need not exist."""
    values = {
        "form": "factory",
        "factory": "no_such_package.atoms:make",
        "parameters": {"gamma": 5.2e-53, "table": [1, 2.5, None, True, "x"]},
        "closed_current": True,
        "source": "a test",
    }
    return ExternalAtom("atom-1", **{**values, **changes})


def law(**changes):
    """Return a law record."""
    values = {"form": "law", "closed_current": True, "source": "a test"}
    return ExternalAtom("atom-1", **{**values, **changes})


def test_the_record_is_inert_and_every_field_enters_its_identity():
    atom = factory()
    assert sol.ExternalAtom is ExternalAtom
    assert atom.label == "external atom atom-1"
    assert atom.preset is None and atom.qualified is False
    assert atom.arguments == {"gamma": 5.2e-53, "table": [1, 2.5, None, True, "x"]}
    assert law().arguments == {}
    assert "no_such_package" not in sys.modules
    records = [
        atom,
        law(),
        law(closed_current=False),
        law(escaped_norm=True),
        law(escaped_norm=True, escape_radius=1e-9),
        law(max_peak_intensity=1e18),
        law(source="another"),
        ExternalAtom("atom-2", form="law", closed_current=True, source="a test"),
        factory(factory="no_such_package.atoms:other"),
        factory(parameters={"gamma": 5.3e-53}),
        factory(parameters=None),
        factory(module_sha256="0" * 64),
    ]
    assert len({record.identity for record in records}) == len(records)
    # The parameters' order is not a difference, and their JSON text is what is held.
    assert (
        factory(parameters={"b": 1, "a": 2}).identity
        == factory(parameters='{"a": 2, "b": 1}').identity
    )


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda: ExternalAtom("", form="law", source="x"), "declared_identity"),
        (lambda: ExternalAtom("a b", form="law", source="x"), "declared_identity"),
        (lambda: law(source=" "), "source"),
        (lambda: law(factory="a:b"), "takes no factory"),
        (lambda: law(parameters={}, module_sha256="0" * 64), "no parameters, module"),
        (lambda: factory(factory=None), "requires factory="),
        (lambda: factory(factory="no.colon"), "requires factory="),
        (lambda: factory(parameters={"x": float("nan")}), "finite numbers"),
        (lambda: factory(parameters={"not a name": 1}), "identifiers"),
        (lambda: factory(parameters={"x": object()}), "JSON"),
        (lambda: factory(parameters="[1]"), "identifiers"),
        (lambda: factory(parameters="{"), "JSON"),
        (lambda: factory(module_sha256="ABC"), "64 lowercase hex"),
        (
            lambda: law(closed_current=False, escaped_norm=True),
            "escaped_norm requires closed_current",
        ),
        (lambda: law(escape_radius=1e-9), "escape_radius requires escaped_norm"),
        (lambda: law(escaped_norm=True, escape_radius=0.0), "escape_radius"),
        (lambda: law(max_peak_intensity=-1.0), "max_peak_intensity"),
    ],
)
def test_a_malformed_record_is_refused(make, message):
    with pytest.raises(MaterialError, match=message):
        make()


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("form", "worker", "must be 'factory' or 'law'"),
        ("closed_current", 1, "closed_current must be a bool"),
    ],
)
def test_a_mistyped_stored_record_is_refused(name, value, message):
    # In place, as persisted data would be: the session's annotation checker would
    # refuse the value before the record's own rules.
    record = law()
    object.__setattr__(record, name, value)
    with pytest.raises(MaterialError, match=message):
        record.__post_init__()


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"kerr_model": "optmat_cubic"}, "refuses kerr_model='optmat_cubic'"),
        ({"remainder_scale": 1.1}, "remainder_scale == 1.0"),
        ({"target": "neon"}, "'helium' or 'argon'"),
    ],
)
def test_the_response_refuses_what_an_external_atom_does_not_have(changes, message):
    with pytest.raises(MaterialError, match=message):
        response(law(), **changes)


def test_the_model_and_its_record_must_agree():
    with pytest.raises(MaterialError, match="requires a HaccBasis"):
        response(law(), model="hacc")
    with pytest.raises(MaterialError, match="requires a ExternalAtom"):
        hacc_response(preset_basis(1), model="external")
    with pytest.raises(MaterialError, match="trust_declared_identity must be a bool"):
        record = TDSEExecution()
        object.__setattr__(record, "trust_declared_identity", 1)
        record.__post_init__()


@pytest.mark.parametrize("atom", [factory(), law(escaped_norm=True)])
@pytest.mark.parametrize("target", ["helium", "argon"])
def test_a_descriptor_round_trips_without_importing_the_factory(atom, target):
    descriptor = TDSEDescriptor.from_response(response(atom, target=target), _GRID)
    assert descriptor.whole_atom and descriptor.model == "external"
    assert descriptor.outputs == "total_current"
    stored = json.loads(descriptor.configuration_json)["response"]
    assert stored["basis"]["kind"] == "external"
    assert descriptor.response.basis == atom
    assert descriptor.response.basis.identity == atom.identity
    assert "no_such_package" not in sys.modules


def test_the_other_models_keep_the_identities_they_had():
    basis = TDSEBasis("sae", (0.0, 1e-9), (4,), 3, 1e-17, source="sae control")
    sae = TDSEGasResponse(
        "helium",
        basis,
        1e-19,
        "tdse_native",
        1.0,
        TDSECalibration(
            "sae",
            "research",
            basis.identity,
            (100e-9, 2e-6),
            source="test",
            limitations=("test",),
        ),
        TDSESampling(),
    )
    pinned = {
        "sae": (
            "15149cac619f75e2483ab4bb1d3e19ce78326c1031bf31f9f77cb3f05dfb33d3",
            "295b6102aa82af677ede0c803a84cd0c8a67cb21aa1cbf157bfb5108871d4cf1",
        ),
        "hacc": (
            "0a029b10ae1b05194f7f7da3dc2d16c9bd449392c1add370c1c5e94e89159d0e",
            "3c2bd8f30a95d9a63e30737e083991578435b87929893188262d47e2458525a8",
        ),
        "tdcis": (
            "626530742c7178f3cd84b8142436d344b7055f1d96215f0185b7f3ac8181663c",
            "9210a7df8c08979a66ddae49a3a0d592c03cf84f27c88645807cebd0dd424f8d",
        ),
    }
    found = {}
    for one in (
        sae,
        hacc_response(preset_basis(1)),
        argon_response(tiny_argon_basis()),
    ):
        descriptor = TDSEDescriptor.from_response(one, _GRID)
        found[one.model] = (one.basis.identity, descriptor.identity)
    assert found == pinned
