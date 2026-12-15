# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Check the benchmark cases' definitions without timing them (SEP 38)."""

import dataclasses
import math
import warnings

import numpy as np
import pytest
from benchmarks import builders
from benchmarks.builders import (
    build,
    capillary,
    crystal,
    crystal_boundaries,
    crystal_inputs,
    gnlse,
    spatial_grids,
)
from benchmarks.index_profiles import guide_grids
from benchmarks.records import SuiteError
from benchmarks.registry import (
    CASES,
    CRYSTAL_LENGTH,
    CRYSTAL_VARIANTS,
    SEED,
    STEPPERS,
    select,
)

from selected_backend import selected_backend
from solprop.driver import Simulation
from solprop.driver.defaults import CAPILLARY_RTOL, DEFAULT_RTOL
from solprop.exceptions import MaterialRangeWarning, SolpropWarning
from solprop.nonlinear.responses import PlasmaResponse
from solprop.pulses import SechPulse
from solprop.stats.catalogue import CRYSTAL_STATISTICS
from solprop.stepper import LowStorageRungeKutta, Multistep, RungeKutta


def configuration(name, stepper="default", fraction=1.0):
    return CASES[name].configuration(stepper, 1, "numpy_ref", fraction)


CRYSTAL_CASES = tuple(name for name, case in CASES.items() if case.builder == "crystal")
"""Every registered crystal case (SEP 8 section 6.8)."""

SMALL_COPY = (9, 65)
"""The crystal cases' small copy: nine nodes (3 x 3 on the plane) and 65 bins."""

_FROM_CRYSTAL = Simulation.__dict__["from_crystal"].__func__


@pytest.fixture(autouse=True)
def _no_large_crystal(monkeypatch):
    """Fail any test of this file that would build a crystal larger than a small copy.

    ``Simulation.from_crystal`` builds the branch tables at construction, so a
    registered crystal case is never built here: a construction of more than
    :data:`SMALL_COPY`'s nodes or bins fails before anything is built.
    """

    def guarded(cls, grid, space, *args, **keywords):
        nodes, bins = SMALL_COPY
        if space.n_columns > nodes or grid.n_omega > bins:
            pytest.fail(
                f"a test built a crystal of {space.n_columns} nodes x {grid.n_omega} "
                f"bins, beyond the small copy's {nodes} x {bins}"
            )
        return _FROM_CRYSTAL(cls, grid, space, *args, **keywords)

    monkeypatch.setattr(Simulation, "from_crystal", classmethod(guarded))


@pytest.mark.parametrize(
    ("name", "integrator", "rtol"),
    [
        ("gnlse_raman_shock", RungeKutta, DEFAULT_RTOL),
        ("rdw", Multistep, CAPILLARY_RTOL),
        ("he_rdw_averaged", Multistep, CAPILLARY_RTOL),
    ],
)
def test_cases_run_with_the_interface_defaults_and_a_fixed_seed(name, integrator, rtol):
    simulation = build(configuration(name))
    assert isinstance(simulation.settings.integrator, integrator)
    assert simulation.settings.controller is not None
    assert simulation.settings.controller.rtol == rtol
    assert simulation.noise is not None
    assert simulation.noise.seed == SEED
    assert simulation.noise.model == "input"


@pytest.mark.parametrize(
    ("stepper", "integrator"),
    [
        ("multistep", Multistep),
        ("multistep-interaction", Multistep),
        ("rk", RungeKutta),
    ],
)
def test_a_stepper_override_replaces_the_integrator_only(stepper, integrator):
    default = build(configuration("he_rdw_averaged"))
    chosen = build(configuration("he_rdw_averaged", stepper))
    assert isinstance(chosen.settings.integrator, integrator)
    assert chosen.settings.controller is not None
    assert default.settings.controller is not None
    assert chosen.settings.controller.rtol == default.settings.controller.rtol
    assert chosen.settings.controller.atol == default.settings.controller.atol
    if stepper == "multistep-interaction":
        assert isinstance(chosen.settings.integrator, Multistep)
        assert chosen.settings.integrator.formulation == "interaction"


def test_runs_save_evenly_to_their_stop_and_a_fraction_stops_early():
    case = CASES["argon_blueshift"]
    full = build(configuration("argon_blueshift"))
    np.testing.assert_allclose(
        np.asarray(full.settings.save_planes),
        np.linspace(0, case.length, case.planes + 1)[1:],
    )
    short = build(configuration("argon_blueshift", fraction=0.25))
    assert np.asarray(short.settings.save_planes)[-1] == pytest.approx(case.length / 4)
    # A run ends at its grid's length (SEP 51): the shortened case is the whole one on
    # its grid cut at the stop, its collar and steps those of the whole length.
    assert short.grid.length == np.asarray(short.settings.save_planes)[-1]
    assert full.settings.absorber is not None and short.settings.absorber is not None
    assert short.settings.absorber.reference_length == (
        full.settings.absorber.reference_length
    )
    assert short.settings.dz_max == full.settings.dz_max


def test_fixed_step_cases_run_their_schedule_and_refuse_overrides():
    case = CASES["kerr_beam_192"]
    assert case.steppers == ("default",)
    with pytest.raises(SuiteError, match="admits only default"):
        case.configuration("rk", 1)
    # The case keeps SEP 28's ultraviolet extrapolation of the silica fit.
    with pytest.warns(MaterialRangeWarning, match="Malitson"):
        simulation = build(configuration("kerr_beam_192"))
    assert isinstance(simulation.settings.integrator, LowStorageRungeKutta)
    schedule = simulation.settings.schedule
    assert schedule is not None
    assert len(schedule.steps) == 4
    np.testing.assert_allclose(schedule.edges[-1], case.length, rtol=1e-12)
    assert simulation.settings.fields == "planes"
    # Four steps are timed, not the route's default statistics at the observed plane.
    assert simulation.settings.stats is not None
    assert simulation.settings.stats.names == ()


@pytest.mark.parametrize(
    ("resolved", "averaged"),
    [
        ("rdw_one_mode", "he_rdw_averaged"),
        ("argon_blueshift", "argon_blueshift_averaged"),
        ("h2_raman_6ps", "h2_raman_6ps_averaged"),
    ],
)
def test_averaging_is_a_distinct_route_with_the_original_grid(resolved, averaged):
    first, second = capillary(resolved), capillary(averaged)
    assert first.settings.quadrature is not None
    assert second.settings.quadrature is None
    assert second.settings.components is None
    # A route change must not change the launch, guide or temporal axes.
    assert first.grid.length == second.grid.length
    np.testing.assert_array_equal(first.grid.omega, second.grid.omega)
    assert first.settings.stats != second.settings.stats
    if resolved == "h2_raman_6ps":
        assert not any(
            isinstance(response, PlasmaResponse) for response in first.responses
        )


def test_the_reduced_ctc_case_is_the_fundamental_alone():
    # The reduced comb-to-continuum case of the tests; its two-mode twin keeps the
    # same window and guide.
    one, two = capillary("ctc_reduced"), capillary("ctc_reduced_two_mode")
    assert (len(one.modes), len(two.modes)) == (1, 2)
    assert one.grid.length == two.grid.length == 0.1
    np.testing.assert_array_equal(one.grid.omega, two.grid.omega)


def test_the_raman_shock_case_launches_the_published_pulse():
    # Dudley, Genty and Coen's supercontinuum: a 50 fs FWHM sech, T0 = 28.4 fs.
    launch = gnlse("gnlse_raman_shock").initial
    assert isinstance(launch, SechPulse)
    assert launch.fwhm == pytest.approx(50e-15, rel=1e-15)
    assert launch.peak_power == pytest.approx(10e3, rel=1e-15)


# Building a Cartesian case allocates its whole launch (12 and 35 GB at the peak for
# the 384- and 768-square Kerr beams, and gigabytes for SEP 57's graded-index fibre),
# so free-space sizes are read from the builders' grids; the solved-mode guides and
# their twins solve their modes (5 and 8 GB, and SEP 55's use case tens of gigabytes)
# and are left out.
SOLVED_GUIDES = ("grin_nonlinear", "moving_solid_guide", "grin_long", "grin_wide")


def _solved(name):
    return any(name == guide or name.startswith(f"{guide}_") for guide in SOLVED_GUIDES)


@pytest.mark.parametrize("name", [name for name in CASES if not _solved(name)])
def test_declared_dimensions_follow_the_builders(name):
    case = CASES[name]
    if case.builder == "crystal":
        # The inputs alone: construction builds the branch tables at the case's size.
        grid, space, *_ = crystal_inputs(name)
        columns, modes = space.n_columns, None
    elif case.builder in ("kerr", "spatial") and name != "planar":
        grid, space = spatial_grids(name)
        columns, modes = space.n_columns, None
    elif case.builder == "guide":
        grid, space = guide_grids(name)
        columns, modes = space.n_columns, None
    else:
        # Some builders keep their sources' model warnings (an ultraviolet
        # extrapolation, a guide shorter than the absorber's walk-off); only the sizes
        # are read here.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SolpropWarning)
            simulation = build(configuration(name))
        grid, modes = simulation.grid, len(simulation.modes)
        transverse = simulation.spatial_grid
        columns = None if transverse is None else transverse.n_columns
    assert case.dimensions[-2:] == (grid.n_t, grid.n_to)
    leading = case.dimensions[:-2]
    if columns is not None:
        assert math.prod(leading) == columns
    else:
        assert leading[0] == modes


def test_the_envelope_case_differs_from_its_field_twin_only_in_the_grid():
    field = capillary("argon_blueshift")
    envelope = capillary("argon_blueshift_envelope")
    assert field.grid.length == envelope.grid.length
    assert type(field.grid).__name__ == "FieldGrid"
    assert type(envelope.grid).__name__ == "EnvelopeGrid"


def test_the_tracking_set_is_the_default_selection():
    tracked = select()
    assert [case.name for case in tracked] == [
        "gnlse_raman_shock",
        "gnlse_soliton",
        "rdw",
        "he_rdw_averaged",
        "argon_blueshift",
        "argon_blueshift_averaged",
        "argon_blueshift_envelope",
        "h2_raman_averaged",
        "ctc",
        "radial_filament_256",
        "grin_nonlinear",
        "kerr_beam_384",
        "kerr_beam_192",
    ]
    # Every tracked width has a cost, so the default plan has an estimate.
    assert all(
        case.tracked and case.cost[0 if width == "1" else 1] is not None
        for case in tracked
        for width in case.widths
    )
    assert {case.name for case in select(all_cases=True)} == set(CASES) - {"smoke"}
    assert len({case.digest for case in CASES.values()}) == len(CASES)
    assert STEPPERS[0] == "default"


def test_selection_and_builders_refuse_unknown_names():
    with pytest.raises(SuiteError, match="unknown case"):
        select(("absent",))
    with pytest.raises(SuiteError, match="unknown set"):
        select(sets=("absent",))
    with pytest.raises(SuiteError, match="fraction"):
        CASES["rdw"].configuration("default", 1, fraction=0.0)
    with pytest.raises(SuiteError, match="not implemented"):
        capillary("absent")
    with pytest.raises(SuiteError, match="not implemented"):
        gnlse("absent")


def test_tracked_definitions_change_only_with_a_new_revision():
    # A changed definition must raise its revision: rows compare within one. The
    # digest covers the registry's declared fields; builder edits need the same.
    # Every case starts at revision 1 with the first history rows, at the release.
    assert [(case.name, case.revision, case.digest[:12]) for case in select()] == [
        ("gnlse_raman_shock", 2, "97204c0a07ba"),
        ("gnlse_soliton", 2, "de9ed1210817"),
        ("rdw", 1, "dbbc8e09cd88"),
        ("he_rdw_averaged", 1, "f9ebec0f93a7"),
        ("argon_blueshift", 1, "a48ead7cf1dc"),
        ("argon_blueshift_averaged", 1, "06b8b09e4444"),
        ("argon_blueshift_envelope", 2, "b3c8b3d1e195"),
        ("h2_raman_averaged", 1, "4b7440bfae07"),
        ("ctc", 1, "5e88b5b3b60f"),
        ("radial_filament_256", 2, "a7bd268f25df"),
        ("grin_nonlinear", 1, "5a1ddf84368a"),
        ("kerr_beam_384", 2, "d4cabe38992d"),
        ("kerr_beam_192", 2, "deab15ce327b"),
    ]
    # Revision 2 for SEP 40: spatial_absorber requests a collar, and the radial
    # filaments' wall moves out to 1.5 mm, which their light no longer reaches.
    revisions = {case.name: case.revision for case in CASES.values()}
    for name in ("spatial_absorber", "radial_filament_256", "radial_filament_512"):
        assert revisions.pop(name) == 2, name
    # Revision 2 for the default envelope oversampling (ffac 4): the tracked envelope
    # cases' fine grids doubled.
    for name in (
        "gnlse_raman_shock",
        "gnlse_soliton",
        "argon_blueshift_envelope",
        "kerr_beam_384",
        "kerr_beam_192",
    ):
        assert revisions.pop(name) == 2, name
    assert set(revisions.values()) == {1}


def test_a_noiseless_variant_is_noiseless_and_a_pow2_grid_a_power_of_two():
    quiet = build({**configuration("he_rdw_averaged"), "noise": "none"})
    assert quiet.noise is None or quiet.noise.model is None
    pow2 = build({**configuration("he_rdw_averaged"), "fft_size": "pow2"})
    n_t = pow2.grid.n_t
    assert n_t & (n_t - 1) == 0
    assert build(configuration("he_rdw_averaged")).grid.n_t == 5120
    spatial = build({**configuration("radial_filament_256"), "fft_size": "pow2"})
    assert spatial.grid.n_t & (spatial.grid.n_t - 1) == 0


def test_every_configuration_runs_on_the_backend_asked_for():
    from benchmarks.runner import plan_rows  # noqa: PLC0415
    from benchmarks.track import BACKENDS  # noqa: PLC0415

    assert BACKENDS == ("numpy_ref", "native")  # mlx was retired in SEP 47
    cases = (CASES["he_rdw_averaged"], CASES["planar"])
    rows, skipped = plan_rows(
        cases,
        ("default", "multistep", "multistep-interaction"),
        "1",
        1,
        backend="numpy_ref",
        fft_size="pow2",
    )
    assert "he_rdw_averaged.multistep-interaction.t1" in [row["id"] for row in rows]
    assert all(row["configuration"]["backend"] == "numpy_ref" for row in rows)
    assert all(row["configuration"]["fft_size"] == "pow2" for row in rows)
    assert all("fixed-step case" in reason for reason in skipped)


def test_a_node_budget_reaches_every_builder_s_settings(monkeypatch):
    """SOLPROP_BENCH_NODE_BUDGET sets the sources' chunk for an A/B's arm (#361)."""
    from benchmarks.builders import NODE_BUDGET  # noqa: PLC0415

    assert build(configuration("radial_filament_256")).settings.node_budget is None
    monkeypatch.setenv(NODE_BUDGET, str(2**34))
    for name in ("radial_filament_256", "he_rdw_averaged"):
        assert build(configuration(name)).settings.node_budget == 2**34
    monkeypatch.setenv(NODE_BUDGET, "lots")
    with pytest.raises(SuiteError, match="positive number of bytes"):
        build(configuration("radial_filament_256"))


def test_the_benchmark_node_budget_reaches_the_timed_backend(monkeypatch):
    """The budget plans the timed backend's chunk: translation no longer reads it."""
    from benchmarks.builders import NODE_BUDGET  # noqa: PLC0415
    from benchmarks.worker import measure  # noqa: PLC0415

    import solprop.backends  # noqa: PLC0415
    from solprop.backends.node_chunk import plan_node_chunk  # noqa: PLC0415

    simulation = build(configuration("radial_filament_256"))
    problem = simulation.translate()
    automatic = plan_node_chunk(problem, simulation.settings.execution_options())
    monkeypatch.setenv(NODE_BUDGET, str(2**24))
    budgeted = build(configuration("radial_filament_256"))
    options = budgeted.settings.execution_options()
    assert options.node_budget == 2**24
    assert plan_node_chunk(budgeted.translate(), options).chunk < automatic.chunk

    class BuiltError(Exception):
        """The timed backend's construction, stopped once its options are seen."""

    seen = []

    def capture(*_: object, options=None, **__: object):
        seen.append(options)
        raise BuiltError

    monkeypatch.setattr(solprop.backends, "select", capture)
    with pytest.raises(BuiltError):
        measure(configuration("radial_filament_256"), 1, None)
    assert [one.node_budget for one in seen] == [2**24]


# -- SEP 8 section 6.8: the crystal cases ------------------------------------------


def test_no_test_builds_a_registered_crystal_case(monkeypatch):
    """The file's parametrised builds read a crystal case's inputs, never construct it.

    Every registered crystal case through ``test_declared_dimensions_follow_the_
    builders`` with spies on ``builders.crystal`` and on ``Simulation.from_crystal``:
    neither is called. And the file's guard refuses a registered case's construction
    before anything is built, so a later test that built one would fail."""
    calls = []

    def spy(*args, **keywords):
        calls.append((args, keywords))
        raise AssertionError("a crystal case was constructed")

    with monkeypatch.context() as patched:
        patched.setattr(builders, "crystal", spy)
        patched.setattr(Simulation, "from_crystal", classmethod(spy))
        for name in CRYSTAL_CASES:
            test_declared_dimensions_follow_the_builders(name)
    assert calls == []
    with pytest.raises(pytest.fail.Exception, match="beyond the small copy"):
        crystal("crystal_line_bare_rk", backend="numpy_ref")


def test_the_crystal_cases_are_in_no_tracking_plan():
    """Seventeen cases in a set of their own, out of the default selection; ``--all``
    selects them, which is why no larger crystal case is registered."""
    assert [case.name for case in select(sets=("sep8",))] == [
        *(
            f"crystal_{kind}_{variant}_{march}"
            for kind in ("line", "cart")
            for variant in ("bare", "default", "planes", "all")
            for march in ("rk", "ls")
        ),
        "crystal_line_envelope_rk",
    ]
    assert len(CRYSTAL_CASES) == 17
    assert not any(case.builder == "crystal" for case in select())
    assert set(CRYSTAL_CASES) <= {case.name for case in select(all_cases=True)}
    for name in CRYSTAL_CASES:
        case = CASES[name]
        assert case.sets == ("sep8",)
        assert case.own_integrator and case.step is None
        assert case.steppers == ("default",)
    assert CASES["crystal_line_bare_rk"].dimensions == (256, 4096, 8192)
    assert CASES["crystal_cart_bare_rk"].dimensions == (64, 64, 2048, 4096)


@pytest.mark.parametrize("name", CRYSTAL_CASES)
def test_every_crystal_case_takes_ten_steps(name):
    """Ten equal steps over the case's length, the march its name says, the
    propagators as a user gets them, the planes and fields its definition declares."""
    case = CASES[name]
    grid, space, _, _, settings = crystal_inputs(name)
    schedule = settings.schedule
    assert schedule is not None
    assert len(schedule.steps) == 10
    np.testing.assert_allclose(schedule.steps, CRYSTAL_LENGTH / 10, rtol=1e-12)
    assert schedule.edges[-1] == pytest.approx(CRYSTAL_LENGTH, rel=1e-15)
    assert grid.length == case.length == CRYSTAL_LENGTH
    march = LowStorageRungeKutta if name.endswith("_ls") else RungeKutta
    assert type(settings.integrator) is march
    assert settings.propagator_mode == "auto"
    planes = np.asarray(settings.save_planes)
    assert planes.shape == (case.planes,)
    assert planes[-1] == CRYSTAL_LENGTH
    assert settings.fields == case.fields == "planes"
    assert tuple(settings.field_planes) == (case.planes,)
    envelope = name == "crystal_line_envelope_rk"
    assert settings.backend == ("numpy_ref" if envelope else "native")
    assert type(grid).__name__ == ("EnvelopeGrid" if envelope else "FieldGrid")
    assert space.n_columns == (256 if "_line_" in name else 64 * 64)


def _value(item):
    """A comparable form of a setting: dataclasses and arrays by their contents."""
    if dataclasses.is_dataclass(item) and not isinstance(item, type):
        return (
            type(item).__name__,
            tuple(
                (field.name, _value(getattr(item, field.name)))
                for field in dataclasses.fields(item)
            ),
        )
    if isinstance(item, np.ndarray | list | tuple):
        array = np.asarray(item)
        if array.dtype != object:
            return (array.shape, tuple(array.ravel().tolist()))
        return tuple(_value(one) for one in item)
    return item


def _differences(first, second):
    """The settings fields and the boundary keywords two crystal cases differ in."""
    (*_, one), (*_, two) = crystal_inputs(first), crystal_inputs(second)
    fields = {
        field.name
        for field in dataclasses.fields(one)
        if _value(getattr(one, field.name)) != _value(getattr(two, field.name))
    }
    left, right = crystal_boundaries(first), crystal_boundaries(second)
    keywords = {key for key in left if _value(left[key]) != _value(right[key])}
    return fields, keywords


@pytest.mark.parametrize("kind", ["line", "cart"])
@pytest.mark.parametrize("march", ["rk", "ls"])
def test_the_crystal_cases_differ_only_in_what_their_names_say(kind, march):
    """bare, default, planes, all: each differs from the next in its declared fields
    and nothing else; the two marches in the integrator alone; the envelope case from
    the line's default case in its grid alone."""
    names = [f"crystal_{kind}_{variant}_{march}" for variant in CRYSTAL_VARIANTS]
    bare, default, planes, every = names
    assert _differences(bare, default) == (
        {"stats"},
        {"absorber", "spatial_absorber", "boundary_check"},
    )
    assert _differences(default, planes) == ({"save_planes", "field_planes"}, set())
    assert _differences(planes, every) == ({"stats"}, {"mask_warning"})
    other = "ls" if march == "rk" else "rk"
    for name in names:
        assert _differences(name, name.replace(f"_{march}", f"_{other}")) == (
            {"integrator"},
            set(),
        )
    # What each variant holds.
    alone, twenty = crystal_inputs(bare)[-1].stats, crystal_inputs(every)[-1].stats
    assert alone is not None and alone.names == ("energy",)
    assert crystal_inputs(default)[-1].stats is None  # the route's defaults, at build
    assert twenty is not None and set(twenty.names) == CRYSTAL_STATISTICS
    keywords = crystal_boundaries(bare)
    assert keywords["absorber"] is False and keywords["boundary_check"] is None
    assert crystal_boundaries(default)["absorber"] is None
    assert crystal_boundaries(every)["mask_warning"] == builders.CRYSTAL_MASK_WARNING
    if (kind, march) == ("line", "rk"):
        envelope = "crystal_line_envelope_rk"
        assert _differences(envelope, default) == ({"backend"}, set())
        assert type(crystal_inputs(envelope)[0]) is not type(crystal_inputs(default)[0])


def test_a_shortened_crystal_window_is_refused(monkeypatch):
    """A crystal case runs whole (no ``ab --length``): refused before it is built.
    The whole length builds the case for the backend the configuration names."""
    seen = []
    monkeypatch.setattr(
        builders, "crystal", lambda name, **keywords: seen.append((name, keywords))
    )
    for name in CRYSTAL_CASES:
        with pytest.raises(SuiteError, match="run it whole"):
            build(configuration(name, fraction=0.5))
    assert seen == []
    build(configuration("crystal_cart_all_ls"))
    build(CASES["crystal_line_bare_rk"].configuration("default", 1, "native"))
    assert seen == [
        ("crystal_cart_all_ls", {"backend": "numpy_ref"}),
        ("crystal_line_bare_rk", {"backend": "native"}),
    ]


def test_the_crystal_builder_refuses_what_it_cannot_build():
    """Native for the envelope case (native builds no envelope grid), a bin count
    that is not one more than a power of two, a plane whose nodes are not a square,
    and a case that is not a crystal's."""
    with pytest.raises(SuiteError, match="numpy_ref only"):
        crystal_inputs("crystal_line_envelope_rk", backend="native")
    with pytest.raises(SuiteError, match=r"2\*\*k \+ 1"):
        crystal_inputs("crystal_line_bare_rk", (9, 64))
    with pytest.raises(SuiteError, match="a square"):
        crystal_inputs("crystal_cart_bare_rk", (8, 65))
    with pytest.raises(SuiteError, match="not implemented"):
        crystal_inputs("rdw")
    grid, space, *_ = crystal_inputs("crystal_cart_bare_rk", SMALL_COPY)
    assert (space.n_columns, grid.n_omega) == SMALL_COPY


def test_a_crystal_case_s_node_chunk_reaches_the_execution_options():
    """``node_chunk`` forces the backend's chunk through the options a run's backend is
    prepared with; without it the settings are the driver's own and the plan is the
    backend's."""
    from solprop.backends.node_chunk import plan_node_chunk  # noqa: PLC0415
    from solprop.driver import SimulationSettings  # noqa: PLC0415

    assert type(crystal_inputs("crystal_line_bare_rk")[-1]) is SimulationSettings
    chunked = crystal("crystal_line_bare_rk", SMALL_COPY, 2, backend="numpy_ref")
    options = chunked.settings.execution_options()
    assert options.node_chunk == 2
    plan = plan_node_chunk(chunked.translate(), options)
    assert (plan.chunk, plan.source) == (2, "forced")
    assert crystal_inputs("crystal_line_bare_rk")[-1].execution_options() == (
        dataclasses.replace(options, node_chunk=None)
    )


@pytest.mark.slow
@pytest.mark.parametrize("name", CRYSTAL_CASES)
@pytest.mark.filterwarnings("ignore:the temporal collar removed:Warning")
def test_a_small_copy_of_each_crystal_case_runs(name):
    """The case at nine nodes and 65 bins runs its ten steps on the reference.

    The copy's window is too short for the case's pulse: it launches an eighth of the
    window and its collar removes up to 2e-4 of the energy (measured), which warns.

    Slow: it propagates a copy of a registered benchmark case (testing.md)."""
    case = CASES[name]
    simulation = crystal(name, SMALL_COPY, backend="numpy_ref")
    output = simulation.run()
    accepted = np.asarray(output["step_history/accepted"], dtype=bool)
    assert int(accepted.sum()) == 10
    assert not np.any(~accepted)
    assert output.n_saved == case.planes + 1
    assert np.all(np.isfinite(np.asarray(output["stats/energy"])))
    if "_all_" in name:
        assert set(output.stat_names) == CRYSTAL_STATISTICS
    elif "_bare_" in name:
        assert list(output.stat_names) == ["energy"]


def _watched_worker(monkeypatch):
    """Spy on the worker's ``run_problem`` and session starts, and on each warm-up's
    session status as it closes; return the three lists they fill."""
    import solprop.driver.run as driver_run  # noqa: PLC0415
    from solprop.backends import sessions  # noqa: PLC0415

    runs, starts, closed = [], [], []
    run_problem, start_session = driver_run.run_problem, sessions.start_session

    def recording_run(*args, **keywords):
        runs.append(keywords)
        return run_problem(*args, **keywords)

    def recording_start(*args, **keywords):
        starts.append((len(args), keywords))
        session = start_session(*args, **keywords)
        close = session.close

        def closing():
            closed.append(session.status())
            close()

        session.close = closing
        return session

    monkeypatch.setattr(driver_run, "run_problem", recording_run)
    monkeypatch.setattr(sessions, "start_session", recording_start)
    return runs, starts, closed


# Medium: it runs the worker on the smoke case, about a second (testing.md section 2).
@pytest.mark.medium
def test_a_run_of_another_route_reaches_the_worker_s_calls_unchanged(monkeypatch):
    """The crystal level is passed and bound only on a crystal problem: on the smoke
    fibre the worker's ``run_problem`` and session-start calls take exactly the
    arguments they took before the crystal route, and no ``mask_warning``."""
    from benchmarks.worker import _run_options, measure  # noqa: PLC0415

    runs, starts, _ = _watched_worker(monkeypatch)
    measure(CASES["smoke"].configuration("default", 1, "numpy_ref"), 1, None)
    # Structurally: a problem off the crystal route has no run options to pass.
    simulation = build(CASES["smoke"].configuration("default", 1, "numpy_ref"))
    assert _run_options(simulation) == {}
    assert [sorted(keywords) for keywords in runs] == [
        sorted(
            (
                "metadata",
                "stats_spec",
                "progress",
                "resume_history",
                "fields",
                "field_planes",
                "snapshots",
                "boundary_monitor",
                "start",
            )
        )
    ]
    # The warm-up's start (four positional arguments and `owns`), then the timed run's.
    assert starts[0] == (4, {"owns": False})
    assert all("mask_warning" not in keywords for _, keywords in starts)


WORKER_BACKENDS = tuple(sorted({"numpy_ref", selected_backend()}))
"""The reference and the lane's selected backend (testing.md, tiers and backends)."""

CRYSTAL_RUNS = tuple(
    (name, backend)
    for name in CRYSTAL_CASES
    for backend in WORKER_BACKENDS
    if CASES[name].runs_on(backend)
)
"""Each crystal case on each worker backend it declares it runs on."""


@pytest.mark.slow
@pytest.mark.parametrize(("name", "backend"), CRYSTAL_RUNS)
@pytest.mark.filterwarnings("ignore:the temporal collar removed:Warning")
def test_a_crystal_case_s_warm_up_accepts_a_step(name, backend, monkeypatch):
    """The worker's warm-up of a case's small copy accepts at least one step, so the
    timed repeats carry no planning, and its timed run is not refused: the case's
    level reaches ``run_problem`` and the run takes its ten steps.

    The warm-up runs to the session's first yield at or past 2 % of the length: a
    whole step whatever the fraction (one step with a plane at every step, the whole
    run with planes at the ends). Through ``worker.measure``, the builder's copy in
    place of the case, on the reference and on the lane's backend.

    Slow: it propagates a copy of a registered benchmark case (testing.md)."""
    from benchmarks.worker import measure  # noqa: PLC0415

    from solprop.driver.routes.crystal import native_refusal  # noqa: PLC0415
    from solprop.exceptions import DriverError  # noqa: PLC0415

    runs, _, closed = _watched_worker(monkeypatch)
    copy = builders.crystal
    monkeypatch.setattr(
        builders,
        "crystal",
        lambda case, size=None, node_chunk=None, *, backend=None: copy(
            case, SMALL_COPY, node_chunk, backend=backend
        ),
    )
    configured = CASES[name].configuration("default", 1, backend)
    grid, *_, settings = crystal_inputs(name, SMALL_COPY, backend=backend)
    refusal = native_refusal(settings, grid)
    # Native refuses the low-storage march on the crystal route by name; when it runs
    # it, the refusal is None here and the case runs below. Delete this block then.
    if refusal is not None:
        assert name.endswith("_ls")
        assert refusal.startswith(
            "backend='native' does not yet run the crystal route with the "
            "low-storage march"
        )
        with pytest.raises(DriverError, match="does not yet run the crystal route"):
            measure(configured, 1, None)
        return
    record = measure(configured, 1, None)
    warm = closed[0]
    assert warm.attempts - warm.rejected >= 1
    level = crystal_boundaries(name)["mask_warning"]
    assert [keywords["mask_warning"] for keywords in runs] == [level]
    assert [one["accepted"] for one in record["repetitions"]] == [10]
    assert record["finite"] is True


def test_a_native_plan_of_the_crystal_set_leaves_the_envelope_case_out():
    """The envelope case declares the reference as its only backend: a native plan of
    the set (and an A/B with a native arm) has the sixteen field-grid cases and
    reports the envelope case as not run, with no failing row; a reference plan has
    all seventeen. No other case declares backends, so no other plan changes."""
    from benchmarks.runner import plan_rows  # noqa: PLC0415

    cases = select(sets=("sep8",))
    native, skipped = plan_rows(cases, ("default",), "1", 1)
    assert len(native) == 16
    assert "crystal_line_envelope_rk" not in {
        row["configuration"]["case"] for row in native
    }
    assert skipped == [
        "crystal_line_envelope_rk: not run on the native backend "
        "(it runs on numpy_ref only)"
    ]
    reference, none = plan_rows(cases, ("default",), "1", 1, backend="numpy_ref")
    assert (len(reference), none) == (17, [])
    mixed, _ = plan_rows(cases, ("default",), "1", 1, arms=("numpy_ref", "native"))
    assert len(mixed) == 16
    # Both arms overridden to the reference: --backend, native by default, is no arm.
    overridden, none = plan_rows(
        cases, ("default",), "1", 1, arms=("numpy_ref", "numpy_ref")
    )
    assert (len(overridden), none) == (17, [])
    assert [name for name, case in CASES.items() if case.backends is not None] == [
        "crystal_line_envelope_rk"
    ]
