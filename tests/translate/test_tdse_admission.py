# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Refuse unsupported TDSE declarations and tampered seam records before setup."""

import copy
import dataclasses

import numpy as np
import pytest

from solprop.exceptions import TranslationError
from solprop.grid import FieldGrid
from solprop.modes import MarcatiliMode, transverse_quadrature
from solprop.nonlinear.responses import DispersiveKerrResponse, KerrResponse
from solprop.nonlinear.tdse import (
    TDSEBasis,
    TDSECalibration,
    TDSEGasResponse,
    TDSESampling,
)
from solprop.physdata import Component, Mixture, species
from solprop.physdata.nonlinear_data import OptmatKerr
from solprop.profiles import Constant, DensityPath, Linear
from solprop.stats import StatsSpec
from solprop.stepper import PIController
from solprop.stepper.multistep import Multistep
from solprop.translate.assembly import _route, assemble
from solprop.translate.masks import AbsorberScheme
from solprop.translate.problem import validate_run
from solprop.translate.responses import (
    compile_responses,
    kerr_coefficients,
)
from solprop.translate.routes import route_name, tdse_descriptor, tdse_of
from solprop.translate.tdse import TDSEDescriptor, refine_response_grid
from solprop.translate.tdse_source import admit_tdse, current_numerator


@pytest.fixture
def declaration():
    # The native source is gated by the grid collar, which this short 8 fs lattice
    # resolves only refined: q = 64 certifies it.
    grid = refine_response_grid(
        FieldGrid.from_limits(0.001, 800e-9, (500e-9, 1e-6), 8e-15), TDSESampling(64)
    )
    mode = MarcatiliMode(125e-6, "He", 0.1, cladding=1.45, loss_scale=0.0)
    basis = TDSEBasis(
        "manufactured", (0.0, 1e-9), (8,), 3, 1e-16, source="admission fixture"
    )
    calibration = TDSECalibration(
        "admission-fixture",
        "research",
        basis.identity,
        (500e-9, 1e-6),
        source="admission fixture",
        limitations=("no atomic qualification",),
    )
    response = TDSEGasResponse(
        "helium", basis, 1e-19, "tdse_native", 1.0, calibration, TDSESampling(64)
    )
    return grid, mode, response


def compile_declaration(
    declaration, *, density=None, absorber_scheme: AbsorberScheme = "nonlinear"
):
    grid, mode, response = declaration
    return assemble(
        grid,
        mode,
        [response],
        np.zeros((1, 1, grid.n_omega), dtype=np.complex128),
        controller=PIController(rtol=1e-2, atol=1e-12),
        save_planes=[0.001],
        dz_init=1e-5,
        dz_max=1e-4,
        density=density,
        absorber_scheme=absorber_scheme,
        quadrature=transverse_quadrature([mode], n_r=4),
        components=("x",),
        integrator=Multistep(formulation="interaction"),
        stats_spec=StatsSpec(names=("energy",)),
    )


@pytest.fixture
def admitted_translation(declaration):
    return compile_declaration(declaration)


@pytest.fixture
def admitted(admitted_translation):
    return admitted_translation.problem


@pytest.fixture
def admitted_request(admitted_translation):
    return admitted_translation.request


def test_a_single_gas_helium_mode_refuses_a_separate_nonlinear_density(declaration):
    _, mode, _ = declaration
    assert mode.mixture is None
    with pytest.raises(TranslationError, match=r"density.*gas fill"):
        compile_declaration(declaration, density=1.0)


def test_admitted_native_problem_needs_no_optional_provider(admitted, admitted_request):
    validate_run(admitted, admitted_request)
    assert admitted.route.tdse is not None
    assert admitted.route.tdse.descriptor.shadow_order == 1
    # The TDSE response is the modal route's reference-only extension.
    assert tdse_of(admitted.route) is admitted.route.tdse
    assert tdse_descriptor(admitted.route) is admitted.route.tdse.descriptor
    assert route_name(admitted.route) == "modal with TDSE"
    assert admitted.responses.kerr_coefficients is None


@pytest.mark.parametrize("z", [-1.0, np.nan, np.inf])
def test_initial_seam_refuses_invalid_absolute_positions(admitted, z):
    with pytest.raises(TranslationError, match=r"initial.z.*non-negative"):
        dataclasses.replace(admitted.initial, z=z)


@pytest.mark.parametrize("periodic", [False, True])
def test_manual_atomic_seam_refuses_the_rate_model_statistics(
    admitted, admitted_request, periodic
):
    stats = StatsSpec(
        names=("energy", "electron_density"),
        periodic=("electron_density",) if periodic else (),
    )
    with pytest.raises(TranslationError, match="TDSE does not define the rate-model"):
        validate_run(admitted, admitted_request.for_run(stats=stats))


def _with_source(problem, **fields):
    """Return `problem` with fields of its modal route's TDSE source replaced."""
    route = problem.route
    source = dataclasses.replace(route.tdse, **fields)
    return dataclasses.replace(problem, route=dataclasses.replace(route, tdse=source))


def test_current_factor_must_be_read_only_even_when_numerically_correct(
    admitted, admitted_request
):
    assert admitted.route.tdse.current_numerator is not None
    current = admitted.route.tdse.current_numerator.copy()
    assert current.flags.writeable
    with pytest.raises(TranslationError, match="frozen finite source row"):
        validate_run(
            _with_source(admitted, current_numerator=current), admitted_request
        )


@pytest.mark.parametrize("offset", [0.0, 1e-5])
def test_manual_seam_refuses_save_planes_at_or_before_entrance(
    admitted, offset, admitted_request
):
    initial = dataclasses.replace(
        admitted.initial, z=admitted_request.stepper.save_planes[0] + offset
    )
    with pytest.raises(TranslationError, match="save planes must follow"):
        validate_run(dataclasses.replace(admitted, initial=initial), admitted_request)


def test_atomic_assembly_refuses_a_split_step_collar(declaration):
    with pytest.raises(TranslationError, match="in-stage collar"):
        compile_declaration(declaration, absorber_scheme="split_step")


@pytest.mark.parametrize("change", ["samples", "spacing"])
def test_seam_rejects_a_descriptor_for_a_different_response_lattice(
    admitted, change, admitted_request
):
    grids = dataclasses.replace(
        admitted.grids,
        **(
            {
                "n_to": admitted.grids.n_to * 2,
                "t_window_fine": np.repeat(admitted.grids.t_window_fine, 2),
                "t_window_fine_derivative": np.repeat(
                    admitted.grids.t_window_fine_derivative, 2
                ),
            }
            if change == "samples"
            else {"dt_fine": admitted.grids.dt_fine * 2}
        ),
    )
    with pytest.raises(TranslationError, match="sampling differs"):
        validate_run(dataclasses.replace(admitted, grids=grids), admitted_request)


def test_seam_rejects_a_descriptor_resolved_on_another_refinement(
    admitted, declaration, admitted_request
):
    grid, _, response = declaration
    refined = refine_response_grid(grid, TDSESampling(2))
    descriptor = TDSEDescriptor.from_response(
        dataclasses.replace(response, sampling=TDSESampling(2)),
        refined,
    )
    with pytest.raises(TranslationError, match="sampling differs"):
        validate_run(_with_source(admitted, descriptor=descriptor), admitted_request)


@pytest.mark.parametrize("scale", [0.0, 0.5, -1.0])
def test_seam_rejects_a_changed_current_sign_or_crop_factor(
    admitted, scale, admitted_request
):
    assert admitted.route.tdse.current_numerator is not None
    changed = admitted.route.tdse.current_numerator * scale
    changed.setflags(write=False)
    # A positive row is refused by the source itself, a frozen but rescaled one by
    # validation against the physical coefficient.
    with pytest.raises(TranslationError, match=r"current numerator"):
        validate_run(
            _with_source(admitted, current_numerator=changed), admitted_request
        )


@pytest.mark.parametrize(
    ("flag", "reason"),
    [
        ("has_plasma", "a plasma response"),
        ("has_raman", "a Raman response"),
        ("mode_averaged", "a mode-averaged transform"),
    ],
)
def test_seam_rejects_unsupported_flags_before_atomic_setup(
    admitted, flag, reason, admitted_request
):
    damaged = dataclasses.replace(
        admitted, flags=dataclasses.replace(admitted.flags, **{flag: True})
    )
    with pytest.raises(
        TranslationError, match=f"scalar resolved modal Adams route, not {reason}$"
    ):
        validate_run(damaged, admitted_request)


@pytest.mark.parametrize("model", ["input", "modified"])
def test_seam_admits_the_input_draw_and_rejects_the_modified_one(
    admitted, model, admitted_request
):
    """The input draw is part of the launch that drives the atom (SEP 37, section 6).

    The modified draw is kept apart from the field and added at every stage, so the
    atom would be driven by a field without it; that seam is refused by name.
    """
    noisy = dataclasses.replace(
        admitted,
        initial=dataclasses.replace(
            admitted.initial,
            noise0=np.zeros_like(admitted.initial.field0),
            noise_model=model,
        ),
        flags=dataclasses.replace(admitted.flags, has_noise=True),
    )
    if model == "input":
        validate_run(noisy, admitted_request)
        return
    with pytest.raises(
        TranslationError, match=r"Adams route, not the 'modified' noise model$"
    ):
        validate_run(noisy, admitted_request)


@pytest.mark.parametrize(
    ("interpolate", "reason"),
    [(False, "a method other than Adams"), (True, "interpolated save planes")],
    ids=["no-adams", "dense"],
)
def test_seam_requires_adams_and_landed_save_planes(
    admitted, interpolate, reason, admitted_request
):
    damaged, damaged_request = (
        admitted,
        admitted_request.with_stepper(
            dataclasses.replace(
                admitted_request.stepper,
                integrator=Multistep(formulation="interaction")
                if interpolate
                else None,
                interpolate_planes=interpolate,
            )
        ),
    )
    with pytest.raises(TranslationError, match=f"Adams route, not {reason}"):
        validate_run(damaged, damaged_request)


def test_seam_refuses_split_step_absorption(admitted, admitted_request):
    damaged = dataclasses.replace(
        admitted,
        responses=dataclasses.replace(admitted.responses, absorber_scheme="split_step"),
    )
    with pytest.raises(
        TranslationError,
        match=r"Adams route, not the 'split_step' absorber scheme \(it takes the "
        "in-stage 'nonlinear' one\\)$",
    ):
        validate_run(damaged, admitted_request)


@pytest.mark.parametrize("model", ["tdse_native", "tdse_shadow"])
def test_atomic_cubic_models_refuse_an_extra_compiled_kerr(
    admitted, declaration, model, admitted_request
):
    grid, _, response = declaration
    response = dataclasses.replace(
        response,
        kerr_model=model,
        cubic_scale=2.0 if model == "tdse_shadow" else None,
    )
    ordinary = dataclasses.replace(
        admitted.responses,
        kerr_coefficients=kerr_coefficients(KerrResponse(chi3=1e-50, thg=True), grid),
    )
    damaged = dataclasses.replace(
        _with_source(admitted, descriptor=TDSEDescriptor.from_response(response, grid)),
        responses=ordinary,
    )
    with pytest.raises(TranslationError, match=r"cubic|Kerr"):
        validate_run(damaged, admitted_request)


def test_optmat_closure_refuses_an_absent_compiled_cubic(
    admitted, declaration, admitted_request
):
    grid, _, response = declaration
    replacement = dataclasses.replace(
        response, kerr_model="optmat_cubic", remainder_scale=2.0
    )
    damaged = _with_source(
        admitted, descriptor=TDSEDescriptor.from_response(replacement, grid)
    )
    with pytest.raises(TranslationError, match=r"cubic|Kerr"):
        validate_run(damaged, admitted_request)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"responses": "duplicate"}, "owns"),
        ({"shape": (1, 2, 16)}, "requires a scalar field grid"),
        ({"shape": (2, 1, 16)}, "one for each of the state's 2"),
        ({"modes": "multiple"}, "resolved HE_11"),
        ({"modes": "rotated"}, "x-polarised"),
        ({"modes": "tapered"}, "tapered"),
        ({"modes": "argon"}, "helium fill"),
        ({"modes": "mixture"}, "gas mixtures"),
        ({"modes": "preionised"}, "preionised"),
        ({"modes": "custom"}, "selected optmat"),
        ({"quadrature": None}, "radial quadrature"),
        ({"integrator": None}, "Multistep"),
        ({"interpolate_planes": True}, "landed"),
        ({"modified_noise": True}, "refuses the 'modified' noise model"),
        ({"shock": False}, "normalisation"),
        ({"prefactor_index": 1.0}, "normalisation"),
    ],
)
def test_unsupported_physical_routes_fail_before_operator_setup(
    declaration, change, message
):
    grid, mode, response = declaration
    options = {
        "responses": (response,),
        "grid": grid,
        "modes": (mode,),
        "shape": (1, 1, grid.n_omega),
        "quadrature": transverse_quadrature([mode], n_r=4),
        "integrator": Multistep(formulation="interaction"),
        "modified_noise": False,
        "shock": True,
        "prefactor_index": None,
    }
    change = dict(change)
    kind = change.get("modes")
    if kind == "multiple":
        change["modes"] = (mode, mode)
    elif kind == "rotated":
        change["modes"] = (dataclasses.replace(mode, phi=0.5),)
    elif kind == "tapered":
        change["modes"] = (
            MarcatiliMode(
                Linear(125e-6, 126e-6, grid.length), "He", 0.1, cladding=1.45
            ),
        )
    elif kind == "argon":
        change["modes"] = (MarcatiliMode(125e-6, "Ar", 0.1, cladding=1.45),)
    elif kind in ("mixture", "preionised", "custom"):
        material = species("He")
        if kind == "custom":
            material = dataclasses.replace(material, kerr=None)
        components = [
            Component(
                material,
                Constant(1e23),
                preionisation=(0.01 if kind == "preionised" else 0.0),
            )
        ]
        if kind == "mixture":
            components.append(Component(species("Ar"), Constant(1e23)))
        change["modes"] = (
            MarcatiliMode(125e-6, mixture=Mixture.of(*components), cladding=1.45),
        )
    if change.get("responses") == "duplicate":
        change["responses"] = (response, KerrResponse(chi3=1e-50))
    options.update(change)
    with pytest.raises(TranslationError, match=message):
        admit_tdse(**options)


@pytest.mark.parametrize("model", ["tdse_native", "optmat_cubic", "ordinary"])
def test_admission_preserves_the_selected_cubic_ownership(declaration, model):
    grid, mode, response = declaration
    if model == "optmat_cubic":
        response = dataclasses.replace(response, kerr_model=model, remainder_scale=2.0)
    declarations = [KerrResponse(chi3=1e-50)] if model == "ordinary" else [response]
    ordinary, descriptor = admit_tdse(
        declarations,
        grid,
        [mode],
        shape=(1, 1, grid.n_omega),
        quadrature=transverse_quadrature([mode], n_r=4),
        integrator=Multistep(formulation="interaction"),
        modified_noise=False,
        shock=True,
        prefactor_index=None,
    )
    if model == "tdse_native":
        assert ordinary == ()
        assert descriptor is not None and descriptor.kerr_model == model
    elif model == "ordinary":
        assert ordinary == tuple(declarations)
        assert descriptor is None
    else:
        assert len(ordinary) == 1 and isinstance(ordinary[0], KerrResponse)
        assert ordinary[0].thg
        assert descriptor is not None and descriptor.kerr_model == model


def test_filtered_seam_refuses_a_collar_not_bound_to_its_descriptor(declaration):
    problem, run_request = compile_declaration(declaration)
    validate_run(problem, run_request)
    changed = problem.grids.t_window_fine.copy()
    changed[changed.size // 2] *= 0.5
    changed.setflags(write=False)
    grids = dataclasses.replace(problem.grids, t_window_fine=changed)
    with pytest.raises(TranslationError, match="source collar differs"):
        validate_run(dataclasses.replace(problem, grids=grids), run_request)


def test_a_dispersive_kerr_response_beside_the_tdse_is_refused(
    admitted, declaration, admitted_request
):
    """The TDSE owns its gas's whole electronic response (SEP 6, section 2)."""
    grid, mode, _ = declaration
    helium = OptmatKerr("He").dispersive_model()
    leaf = compile_responses(
        [DispersiveKerrResponse(helium, "symmetric")],
        grid,
        mode,
        density=Constant(2.5e24),
        z_max=0.001,
    ).dispersive_kerr
    damaged = dataclasses.replace(
        admitted,
        responses=dataclasses.replace(admitted.responses, dispersive_kerr=leaf),
    )
    with pytest.raises(TranslationError, match="refuses a dispersive Kerr response"):
        validate_run(damaged, admitted_request)


def test_the_tdse_source_is_the_modal_route_s_alone(admitted):
    """Assembly refuses it beside a transform that belongs to another route."""
    source = admitted.route.tdse
    assert source is not None
    general = copy.copy(admitted.transform)
    object.__setattr__(general, "modal_tables", object())
    with pytest.raises(TranslationError, match="scalar resolved modal Adams"):
        _route(general, tdse=source, flux=None, transverse=None, channel_mask=None)


# --- several modes (SEP 63 section 5) -------------------------------------------------


def _several(declaration, modes, **changes):
    """Admit a response over supplied modes, on a Gauss rule unless changed."""
    grid, _, response = declaration
    options = {
        "responses": (response,),
        "grid": grid,
        "modes": tuple(modes),
        "shape": (len(modes), 1, grid.n_omega),
        "quadrature": transverse_quadrature(
            [MarcatiliMode(125e-6, m=1)], n_r=4, radial_rule="gauss"
        ),
        "integrator": Multistep(formulation="interaction"),
        "modified_noise": False,
        "shock": True,
        "prefactor_index": None,
    }
    options.update(changes)
    return admit_tdse(**options)


def _filled(*orders, radius: float | Linear = 125e-6, pressure=0.1, **changes):
    return [
        MarcatiliMode(radius, "He", pressure, n=n, m=m, cladding=1.45, **changes)
        for n, m in orders
    ]


class _OwnProfile(MarcatiliMode):
    """A capillary mode with another transverse profile."""

    def field(self, points, z=0.0):
        return 2.0 * super().field(points, z)


@pytest.mark.parametrize("n_modes", [2, 3, 4])
def test_the_modes_of_one_capillary_with_one_constant_fill_are_admitted(
    declaration, n_modes
):
    """Separately built modes of one constant pressure share it by value; the atomic
    identity does not hold the mode count (the run's own identity does)."""
    modes = _filled(*((1, m) for m in range(1, n_modes + 1)))
    responses, descriptor = _several(declaration, modes)
    _, single = _several(declaration, modes[:1])
    assert responses == ()
    assert descriptor is not None and single is not None
    assert descriptor.identity == single.identity


def test_one_shared_gradient_is_one_fill(declaration):
    """Modes built on one Mixture hold its one density path object."""
    path = DensityPath(species("He"), Linear(0.0, 0.2, 1.0))
    mixture = Mixture.of(Component(species("He"), path))
    modes = [MarcatiliMode(125e-6, mixture=mixture, m=m) for m in (1, 2)]
    assert modes[0].density is modes[1].density
    _, descriptor = _several(declaration, modes)
    assert descriptor is not None


@pytest.mark.parametrize(
    "pressures",
    [(0.1, 0.2), (Linear(0.1, 0.2, 1.0), Linear(0.1, 0.3, 1.0)), (0.1, None)],
    ids=["unequal", "equal-at-the-entrance", "constant-and-path"],
)
def test_modes_with_another_density_path_are_refused(declaration, pressures):
    pressures = [Linear(0.1, 0.2, 1.0) if one is None else one for one in pressures]
    modes = [
        MarcatiliMode(125e-6, "He", pressure, m=m, cladding=1.45)
        for m, pressure in enumerate(pressures, start=1)
    ]
    with pytest.raises(
        TranslationError, match=r"requires one fill.*one shared Mixture"
    ):
        _several(declaration, modes)


def test_a_mode_with_another_gas_is_refused(declaration):
    modes = [
        MarcatiliMode(125e-6, gas, 0.1, m=m, cladding=1.45)
        for m, gas in enumerate(("He", "Ar"), start=1)
    ]
    with pytest.raises(TranslationError, match="declared helium fill"):
        _several(declaration, modes)


@pytest.mark.parametrize(
    "modes",
    [
        _filled((1, 1), (2, 1)),
        _filled((1, 1), (1, 3)),
        _filled((1, 2), (1, 1)),
        [*_filled((1, 1)), *_filled((1, 2), phi=np.pi / 2)],
        [*_filled((1, 1)), MarcatiliMode(125e-6, "He", 0.1, kind="TE", n=0, m=1)],
        [*_filled((1, 1)), _OwnProfile(125e-6, "He", 0.1, m=2, cladding=1.45)],
    ],
    ids=["azimuthal", "skipped", "reversed", "rotated", "TE", "own-profile"],
)
def test_a_set_that_is_not_he11_to_he1m_in_order_is_refused_with_its_list(
    declaration, modes
):
    with pytest.raises(TranslationError, match=r"HE_11 to HE_1M in order") as refused:
        _several(declaration, modes)
    assert all(repr(mode) in str(refused.value) for mode in modes)


@pytest.mark.parametrize(
    ("modes", "message"),
    [
        (
            [*_filled((1, 1)), *_filled((1, 2), radius=126e-6)],
            "every mode in one capillary",
        ),
        (
            _filled((1, 1), (1, 2), radius=Linear(125e-6, 126e-6, 1.0)),
            "tapered",
        ),
    ],
    ids=["unequal-radii", "tapered"],
)
def test_several_modes_need_one_untapered_bore(declaration, modes, message):
    with pytest.raises(TranslationError, match=message):
        _several(declaration, modes)


@pytest.mark.parametrize(
    ("rule", "message"),
    [
        ({"radial_rule": "field_scale", "n_r": 4}, "'gauss' or 'gauss_kronrod'"),
        ({"radial_rule": "gauss", "n_r": 4, "full": True}, "radial-only polar"),
    ],
    ids=["field-scale", "azimuthal"],
)
def test_several_modes_refuse_another_rule(declaration, rule, message):
    quadrature = transverse_quadrature([MarcatiliMode(125e-6, m=1)], **rule)
    with pytest.raises(TranslationError, match=message):
        _several(declaration, _filled((1, 1), (1, 2)), quadrature=quadrature)


@pytest.mark.parametrize("policy", ["optmat_cubic", "tdse_shadow"])
def test_several_modes_refuse_the_single_electron_model_s_cubic_policies(
    declaration, policy
):
    grid, mode, response = declaration
    changes = {"remainder_scale": 2.0} if policy == "optmat_cubic" else {}
    if policy == "tdse_shadow":
        changes = {"cubic_scale": 2.0}
    response = dataclasses.replace(response, kerr_model=policy, **changes)
    with pytest.raises(TranslationError, match=f"admits kerr_model .*not '{policy}'"):
        _several((grid, mode, response), _filled((1, 1), (1, 2)))
    # One mode keeps every policy.
    assert _several((grid, mode, response), _filled((1, 1)))[1] is not None


def test_the_current_numerator_is_one_row_for_every_mode(declaration):
    grid = declaration[0]
    single = current_numerator(grid)
    several = current_numerator(grid, 3)
    assert several.shape == (3, 1, grid.n_omega)
    np.testing.assert_array_equal(several, np.broadcast_to(single, several.shape))
    assert not several.flags.writeable
    with pytest.raises(TranslationError, match="needs a mode"):
        current_numerator(grid, 0)
