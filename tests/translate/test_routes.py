# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The closed route union of the propagation problem (SEP 47 section 6.2)."""

import dataclasses
import re

import numpy as np
import pytest

from crystal_route_cases import (
    N_OMEGA,
    column_q,
    crystal_transform,
    hand_route,
    hand_tables,
)
from modal_provider_cases import GENERAL_Z_END, general_grid, general_guide
from solprop.backends.numpy_ref.backend import NumpyRefBackend
from solprop.boundaries import SpatialAbsorber
from solprop.driver import Simulation, SimulationSettings
from solprop.exceptions import BackendError, TranslationError
from solprop.grid import EnvelopeGrid, FreeGrid, LineGrid, RadialGrid
from solprop.modes import PlanarGrid, SlabMode
from solprop.pulses import GaussianPulse, PlanarPulse, SpatialPulse
from solprop.spatial import SpatialMedium
from solprop.spatial_absorber import SpatialAbsorberDesign
from solprop.stepper import PIController
from solprop.translate.assembly import _route
from solprop.translate.problem import Initial
from solprop.translate.routes import (
    CRYSTAL_KINDS,
    SPATIAL_KINDS,
    CrystalKind,
    CrystalRoute,
    GeneralRoute,
    ModalRoute,
    SpatialKind,
    SpatialRoute,
    crystal_tables_of,
    flux_of,
    route_name,
    spatial_kind,
    tdse_descriptor,
    tdse_of,
    transverse_of,
)

LENGTH = 1e-3


def gnlse():
    """A mode-averaged fibre: the modal route."""
    return Simulation.from_gnlse(
        0.11,
        LENGTH,
        [0.0, 0.0, -1.183e-26],
        wavelength=835e-9,
        wavelength_limits=(500e-9, 2e-6),
        trange=1e-12,
        width=100e-15,
        peak_power=9.8,
        shape="sech",
        noise=None,
    )


def spatial(kind):
    """A short free-space run on a grid of each spatial kind."""
    settings = SimulationSettings(
        controller=PIController(rtol=1e-7, atol=0.0),
        save_planes=[LENGTH],
        dz_max=LENGTH / 8,
        dz_init=LENGTH * 1e-3,
        backend="numpy_ref",
        spatial_absorber=SpatialAbsorber(real_space=False),
    )
    grid = EnvelopeGrid.from_limits(LENGTH, 800e-9, (700e-9, 900e-9), 200e-15)
    temporal = GaussianPulse(wavelength=800e-9, fwhm=50e-15, energy=1e-9)
    if kind == "planar":
        modes = [SlabMode(63.5e-6, "Ar", 1.0, order=p) for p in (1, 3)]
        return Simulation.from_planar(
            EnvelopeGrid.from_limits(LENGTH, 800e-9, (650e-9, 1000e-9), 600e-15),
            PlanarGrid(modes, 1e-4, 16),
            [],
            PlanarPulse(
                GaussianPulse(wavelength=800e-9, fwhm=100e-15, energy=1e-3),
                20e-6,
                waist_x=0.735 * 63.5e-6,
            ),
            settings=settings,
        )
    pulse = SpatialPulse(temporal, 40e-6)
    if kind == "radial":
        return Simulation.from_free(
            grid,
            RadialGrid(300e-6, 16),
            SpatialMedium(1.0),
            [],
            pulse,
            settings=settings,
            noise=None,
        )
    space = LineGrid(300e-6, 16) if kind == "line" else FreeGrid(300e-6, 16, 300e-6, 16)
    return Simulation.from_free(
        grid, space, SpatialMedium(1.0), [], pulse, settings=settings, noise=None
    )


def general():
    """A general modal guide: the general route."""
    # Translated, not run: the grid is the tenth it would run (SEP 51).
    grid = general_grid(GENERAL_Z_END / 10)
    return Simulation.from_waveguide(
        (),
        GENERAL_Z_END / 10,
        provider=general_guide(grid=grid),
        grid=grid,
        noise=None,
        wavelength=835e-9,
        fwhm=20e-15,
        energy=1e-12,
        shape="gauss",
        save_planes=[GENERAL_Z_END / 10],
    )


@pytest.fixture(scope="module")
def modal_problem():
    return gnlse().translate()


@pytest.fixture(scope="module")
def general_problem():
    return general().translate()


@pytest.fixture(scope="module", params=SPATIAL_KINDS)
def spatial_problem(request):
    return request.param, spatial(request.param).translate()


def test_a_fibre_translates_to_the_modal_route(modal_problem):
    route = modal_problem.route
    assert isinstance(route, ModalRoute)
    assert route.tdse is None and tdse_of(route) is None
    assert tdse_descriptor(route) is None
    assert flux_of(route) is None and transverse_of(route) is None
    assert modal_problem.transform is route.transform
    assert route_name(route) == "modal"


def test_each_spatial_kind_translates_to_its_spatial_route(spatial_problem):
    kind, problem = spatial_problem
    route = problem.route
    assert isinstance(route, SpatialRoute)
    geometry = route.transform.geometry
    assert geometry is not None
    assert route.kind == kind == spatial_kind(geometry)
    assert flux_of(route) is route.flux
    assert transverse_of(route) is route.transverse
    assert tdse_of(route) is None
    assert route_name(route) == f"{kind} spatial"


def test_a_general_guide_translates_to_the_general_route():
    route = general().translate().route
    assert isinstance(route, GeneralRoute)
    assert route.transform.modal_tables is not None
    assert flux_of(route) is None and tdse_of(route) is None
    assert route_name(route) == "general modal"


def test_a_modal_route_refuses_another_route_s_transform(spatial_problem):
    _, problem = spatial_problem
    with pytest.raises(TranslationError, match="a modal route carries a modal"):
        ModalRoute(transform=problem.transform)


def test_a_modal_route_refuses_general_tables(general_problem):
    with pytest.raises(TranslationError, match="with general modal tables"):
        ModalRoute(transform=general_problem.transform)


def test_a_general_route_requires_its_tables(modal_problem):
    with pytest.raises(TranslationError, match=r"carries transform\.modal_tables"):
        GeneralRoute(
            transform=modal_problem.transform,
            channel_mask=np.ones((1, modal_problem.grids.active_mask.size), bool),
        )


@pytest.mark.parametrize("spoil", ["dtype", "ndim", "rows"])
def test_a_general_route_requires_one_boolean_mask_row_per_channel(
    general_problem, spoil
):
    route = general_problem.route
    assert isinstance(route, GeneralRoute)
    mask = np.asarray(route.channel_mask)
    bad = {
        "dtype": mask.astype(float),
        "ndim": mask[0],
        "rows": np.concatenate([mask, mask[:1]]),
    }[spoil]
    # The hook refuses a rank or dtype before validate sees it; validate's own check
    # is what holds in production, so it is run past the hook.
    copy = dataclasses.replace(route)
    object.__setattr__(copy, "channel_mask", bad)
    with pytest.raises(TranslationError, match="one Boolean row per channel"):
        copy.validate()


def test_a_spatial_route_requires_a_geometry_a_measure_and_its_own_kind(
    modal_problem, spatial_problem
):
    _, problem = spatial_problem
    route = problem.route
    assert isinstance(route, SpatialRoute)
    with pytest.raises(TranslationError, match="spatial geometry"):
        SpatialRoute(
            kind=route.kind, transform=modal_problem.transform, flux=route.flux
        )
    # Refused by the annotation under the test session's type checks, and by the
    # route itself without them.
    with pytest.raises((TranslationError, TypeError), match="flux"):
        SpatialRoute(kind=route.kind, transform=route.transform, flux=None)  # pyright: ignore[reportArgumentType]
    other: SpatialKind = next(one for one in SPATIAL_KINDS if one != route.kind)
    with pytest.raises(TranslationError, match=f"a {other!r} spatial route"):
        SpatialRoute(kind=other, transform=route.transform, flux=route.flux)


@dataclasses.dataclass(frozen=True)
class _Unknown:
    """A route variant no backend knows, as a later SEP might add one."""

    transform: object


def test_validation_and_each_backend_refuse_an_unknown_route_by_name(modal_problem):
    spoiled = dataclasses.replace(modal_problem)
    object.__setattr__(spoiled, "route", _Unknown(modal_problem.transform))
    run_request = gnlse().run_request()
    with pytest.raises(BackendError, match="numpy_ref does not execute the"):
        NumpyRefBackend(spoiled, run_request)
    native = pytest.importorskip("solprop_native")
    with pytest.raises(BackendError, match="solprop-native does not execute the"):
        native.NativeBackend(spoiled, run_request)


def test_assembly_gives_each_leaf_to_the_route_that_carries_it(
    modal_problem, spatial_problem
):
    _, problem = spatial_problem
    flux = problem.route.flux
    with pytest.raises(TranslationError, match="requires its plane measure"):
        _route(
            problem.transform, tdse=None, flux=None, transverse=None, channel_mask=None
        )
    with pytest.raises(TranslationError, match="requires its plane measure"):
        _route(
            modal_problem.transform,
            tdse=None,
            flux=flux,
            transverse=None,
            channel_mask=None,
        )
    design = problem.route.transverse
    assert design is not None
    with pytest.raises(TranslationError, match="belongs to a spatial route"):
        _route(
            modal_problem.transform,
            tdse=None,
            flux=None,
            transverse=design,
            channel_mask=None,
        )
    rebuilt = _route(
        problem.transform, tdse=None, flux=flux, transverse=design, channel_mask=None
    )
    assert isinstance(rebuilt, SpatialRoute)
    assert rebuilt.transverse is design


# --- the crystal route (SEP 8 sections 6.4 and 6.5, C1) ------------------------------


def _design(n_columns):
    """A transverse design whose ramp rate, 1/m, rises across `n_columns` columns."""
    ramp = np.linspace(0.0, 30.0, n_columns)
    return SpatialAbsorberDesign(
        specification=SpatialAbsorber(real_space=False),
        ramp_rate=ramp,
        ramp_strength=float(ramp.max()),
        kappa_s=(0.0,),
    )


def test_crystal_route_kind_follows_its_transform():
    """SEP 8 6.5: the kind is read off the transform, and another kind is refused."""
    assert CRYSTAL_KINDS == ("plane_wave", "line", "cartesian")
    for kind in CRYSTAL_KINDS:
        route = hand_route(kind)
        assert route.kind == kind
        for other in CRYSTAL_KINDS:
            if other != kind:
                with pytest.raises(
                    TranslationError, match=f"a {other!r} crystal route"
                ):
                    CrystalRoute(
                        kind=other, transform=route.transform, tables=route.tables
                    )
    # The plane wave is a one-node transform (SEP 8 6.4 item 7), not a 1 x 1 line: the
    # spatial kinds' rule would call a one-column line "line".
    assert hand_route("plane_wave").transform.geometry is None


@pytest.mark.parametrize("spatial_problem", ["radial", "planar"], indirect=True)
def test_crystal_route_refuses_a_transform_of_another_route(spatial_problem):
    """Only the free transform (line or Cartesian) or the one-node plane wave."""
    _, problem = spatial_problem
    with pytest.raises(TranslationError, match=f"not a {problem.transform.kind!r}"):
        CrystalRoute(
            kind="cartesian", transform=problem.transform, tables=hand_tables("line")
        )


def test_crystal_route_refuses_a_mode_averaged_transform(modal_problem):
    """A geometry-free transform is the plane wave's only when it is the modal kind."""
    with pytest.raises(TranslationError, match="not a 'mode_averaged'"):
        CrystalRoute(
            kind="plane_wave",
            transform=modal_problem.transform,
            tables=hand_tables("plane_wave"),
        )


def test_crystal_route_column_to_q_map():
    """SEP 8 6.4: column c is solved at q = 0.0 - k^(s)_c, x fastest, without -0.0."""
    route = hand_route("cartesian")
    geometry = route.transform.geometry
    assert geometry is not None
    k_x, k_y = geometry.spectral_axes
    assert (k_x.size, k_y.size) == (16, 8)
    q = route.tables.q
    for c in range(16 * 8):
        assert np.array_equal(q[c], (0.0 - k_x[c % 16], 0.0 - k_y[c // 16]))
    assert not np.signbit(q[0]).any()
    # The Nyquist column: k^(s) = -pi/dx in unshifted FFT order, solved at +pi/dx.
    dx = 2 * 300e-6 / 16
    assert q[8, 0] == np.pi / dx
    assert k_x[8] == -np.pi / dx
    # A table built at +k^(s) is refused, and so is a negative zero at the anchor.
    plus = np.column_stack((np.tile(k_x, 8), np.repeat(k_y, 16)))
    plus.setflags(write=False)
    # The first column that differs is named with both values: column 1 here.
    held, wanted = (float(plus[1, 0]), 0.0), (float(q[1, 0]), 0.0)
    first = re.escape(f"column 1 holds {held!r} and must hold {wanted!r}")
    with pytest.raises(TranslationError, match=first):
        CrystalRoute(
            kind="cartesian",
            transform=route.transform,
            tables=hand_tables("cartesian", q=plus),
        )
    signed = route.tables.q.copy()
    signed[0] = -0.0
    signed.setflags(write=False)
    with pytest.raises(TranslationError, match=r"column 0 .*\(the sign of zero\)"):
        CrystalRoute(
            kind="cartesian",
            transform=route.transform,
            tables=hand_tables("cartesian", q=signed),
        )
    with pytest.raises(TranslationError, match=r"tables\.q has shape \(16, 2\)"):
        CrystalRoute(
            kind="cartesian",
            transform=route.transform,
            tables=hand_tables("line"),
        )
    # The plane wave is solved at q = 0 alone.
    assert np.array_equal(hand_route("plane_wave").tables.q, [[0.0, 0.0]])
    assert np.array_equal(
        column_q(crystal_transform("line")), hand_route("line").tables.q
    )


def test_crystal_route_refuses_a_transverse_design_on_the_plane_wave():
    """SEP 8 6.4 item 7: the plane wave has no transverse axis for a boundary."""
    route = hand_route("plane_wave")
    with pytest.raises(TranslationError, match="plane-wave crystal route"):
        CrystalRoute(
            kind="plane_wave",
            transform=route.transform,
            tables=route.tables,
            transverse=_design(1),
        )
    line = hand_route("line")
    design = _design(16)
    with_design = CrystalRoute(
        kind="line",
        transform=line.transform,
        tables=hand_tables("line", transverse_rate=design.ramp_rate),
        transverse=design,
    )
    assert transverse_of(with_design) is design


def test_crystal_route_checks_its_weights_and_rates_against_grid_and_design():
    """SEP 8 6.5: the column weights and ramp rate are the grid's and the design's."""
    line = hand_route("line")
    design = _design(16)
    # A ramp in the tables without a design, and a design whose ramp they do not hold.
    with pytest.raises(TranslationError, match="zero without a transverse design"):
        CrystalRoute(
            kind="line",
            transform=line.transform,
            tables=hand_tables("line", transverse_rate=design.ramp_rate),
        )
    with pytest.raises(TranslationError, match="design's ramp_rate"):
        CrystalRoute(
            kind="line", transform=line.transform, tables=line.tables, transverse=design
        )
    # Weights that are positive but not the grid's: the last column's, doubled.
    for kind in ("line", "plane_wave"):
        route = hand_route(kind)
        weight = route.tables.column_weight.copy()
        weight[-1] *= 2.0
        weight.setflags(write=False)
        with pytest.raises(TranslationError, match=r"tables\.column_weight"):
            CrystalRoute(
                kind=kind,
                transform=route.transform,
                tables=hand_tables(kind, column_weight=weight),
            )


def test_crystal_route_refuses_a_plane_wave_of_more_than_one_node():
    """SEP 8 6.4 item 7: the plane wave is one node at q = 0, carrying one mode."""
    one = hand_route("plane_wave").transform
    two_nodes = dataclasses.replace(
        one,
        synthesis=np.ones((2, 1)),
        projection=np.ones((1, 2)),
        projection_coarse=np.ones((1, 2)),
        node_weights=np.ones(2),
    )
    assert two_nodes.n_modes == 1
    with pytest.raises(TranslationError, match=r"2 node\(s\) and 1 mode"):
        CrystalRoute(
            kind="plane_wave", transform=two_nodes, tables=hand_tables("plane_wave")
        )


def test_route_name_and_accessors_of_a_crystal_route(modal_problem):
    """SEP 8 6.5: each kind is named, and the accessors read the crystal route."""
    names: dict[CrystalKind, str] = {
        "plane_wave": "plane-wave crystal",
        "line": "line crystal",
        "cartesian": "Cartesian crystal",
    }
    for kind, name in names.items():
        route = hand_route(kind)
        assert route_name(route) == name
        assert transverse_of(route) is None
        assert flux_of(route) is None
        assert tdse_of(route) is None
        assert tdse_descriptor(route) is None
        assert crystal_tables_of(route) is route.tables
    assert crystal_tables_of(modal_problem.route) is None


@pytest.mark.parametrize("spatial_problem", ["line"], indirect=True)
def test_a_problem_checks_its_crystal_route_against_its_state(spatial_problem):
    """The crystal case of the route visit: the state's shape, components and grid."""
    _, problem = spatial_problem
    route = hand_route("line")
    n_modes = route.tables.q.shape[0]
    shape = (n_modes, 2, N_OMEGA)

    def crystal(**changes):
        """The line problem with the crystal route and a matching field state."""
        state = changes.pop("state", shape)
        initial = Initial(
            field0=np.zeros(state, complex), noise0=None, noise_model="none"
        )
        values = {
            "route": route,
            "shape": shape,
            "grid_kind": "field",
            "initial": initial,
        }
        values.update(changes)
        return dataclasses.replace(problem, **values)

    assert crystal()._check_route(None) is None
    with pytest.raises(TranslationError, match="two forward branches"):
        crystal(shape=(n_modes, 1, N_OMEGA), state=(n_modes, 1, N_OMEGA))._check_route(
            None
        )
    with pytest.raises(TranslationError, match=r"initial\.field0"):
        crystal(state=(n_modes, 2, N_OMEGA - 1))._check_route(None)
    with pytest.raises(TranslationError, match=r"tables\.field_map"):
        crystal(
            shape=(n_modes, 2, N_OMEGA - 1), state=(n_modes, 2, N_OMEGA - 1)
        )._check_route(None)
    # SEP 8 section 4.9: an envelope grid needs the carrier on the fine time axis, and
    # a field grid carries none.
    # The carrier is exp(+i omega0 t_n) on the centred fine axis, the grids' own.
    grids = problem.grids
    times = (np.arange(grids.n_to) - grids.n_to / 2) * grids.dt_fine
    carrier = np.exp(1j * grids.omega0 * times)
    carrier.setflags(write=False)
    with_carrier = dataclasses.replace(
        route, tables=dataclasses.replace(route.tables, carrier=carrier)
    )
    with pytest.raises(TranslationError, match=r"needs tables\.carrier"):
        crystal(grid_kind="envelope")._check_route(None)
    assert crystal(grid_kind="envelope", route=with_carrier)._check_route(None) is None
    with pytest.raises(TranslationError, match=r"tables\.carrier has 7 samples"):
        short = dataclasses.replace(route.tables, carrier=carrier[:7])
        crystal(
            grid_kind="envelope", route=dataclasses.replace(route, tables=short)
        )._check_route(None)
    with pytest.raises(TranslationError, match="a field grid carries no carrier"):
        crystal(route=with_carrier)._check_route(None)
