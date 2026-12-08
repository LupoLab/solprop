# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""A general guide's maps carry the Cartesian components its field occupies.

An LP guide's field is ``E_x`` alone, so its maps, its node transforms and its
cubic run on one component instead of three (SEP 55, phase 1). These tests check
the count each guide gets, the refusals, and that a run on the reduced count is the
run on all three.
"""

from dataclasses import replace
from typing import cast

import numpy as np
import pytest
from numpy.testing import assert_allclose

from modal_provider_cases import (
    GENERAL_CHI3,
    GENERAL_Z_END,
    general_grid,
    general_guide,
    grin_grid,
    grin_guide,
    grin_provider,
)
from solprop.driver import Simulation
from solprop.exceptions import ModeError, TranslationError
from solprop.modes import MaterialKerr
from solprop.modes.guide import ModalGuide
from solprop.nonlinear.raman import SilicaTensorResponse
from solprop.output.memory import MemoryOutput
from solprop.stepper import FixedSchedule
from solprop.translate import general
from solprop.translate.general import general_modal_route
from solprop.translate.modal_tables import field_components, modal_transform_tables

KERR = MaterialKerr(chi3=GENERAL_CHI3)

# The graded-index fixture's interpolated basis leaves its budget at the long end
# of the active band, which the launch never reaches (tests/driver/
# test_grin_system.py marks the same); what is under test here is the component
# count, not the knot spacing.
pytestmark = pytest.mark.filterwarnings(
    "ignore::solprop.exceptions.GeneralModalBasisWarning"
)


def route(guide, grid):
    """Return a guide's route on a grid, over the shared test extent."""
    return general_modal_route(
        guide, grid, z_max=GENERAL_Z_END, omega_reference=float(grid.omega0)
    )


def test_an_lp_guide_carries_one_component_and_its_cubic_one_entry():
    grid = grin_grid()
    lp = route(grin_guide(grid, knots=9, kerr=KERR), grid)
    assert lp.tables.n_components == 1
    assert lp.tables.identity["n_components"] == 1
    assert lp.responses is not None
    assert lp.responses.n_components == 1
    # T_xxxx of the isotropic tensor, three quarters in the analytic form, is all
    # an E_x-only field reads.
    assert lp.responses.instantaneous_tensor.shape == (1, 1, 1, 1, 1)


def test_a_vector_guide_keeps_every_component_its_field_occupies():
    # A step-index HE channel fills all three.
    grid = general_grid()
    assert route(general_guide(grid=grid), grid).tables.n_components == 3


def test_a_te_sector_occupies_the_two_transverse_components():
    grid = grin_grid()
    provider = replace(grin_provider(), family="TE")
    active = grid.omega[grid.active_mask]
    guide = ModalGuide.from_provider(
        provider,
        np.linspace(0.99 * float(active[0]), 1.01 * float(active[-1]), 9),
        nodes=provider.node_rule(0.99 * float(active[0]), n_r=2),
    )
    assert route(guide, grid).tables.n_components == 2


def test_a_delayed_response_keeps_the_three_components_it_is_executed_on():
    grid = grin_grid()
    provider = grin_provider(kerr=KERR)
    raman = replace(
        provider,
        core_responses=(*provider.core_responses, SilicaTensorResponse()),
    )
    sampling = grin_guide(grid, knots=9).sampling
    assert sampling is not None
    guide = ModalGuide.from_provider(raman, sampling.omega, nodes=sampling.nodes)
    tables = route(guide, grid).tables
    assert tables.n_components == 3
    # The rebuild of a saved plane makes the same choice as the run.
    rebuilt, _ = general.reference_tables(guide, grid, z_end=float(tables.z_edges[-1]))
    assert rebuilt.identity == tables.identity


def test_a_record_refuses_a_count_its_field_does_not_fit():
    grid = grin_grid()
    table = route(grin_guide(grid, knots=9), grid).reference_table
    assert table is not None
    assert field_components(table) == 1
    kept = modal_transform_tables(table, grid.omega, profile_error=0.0, components=3)
    assert kept.n_components == 3
    assert not np.any(kept.synthesis[:, :, :, 1:])
    for count in (0, 4):
        with pytest.raises(ModeError, match="1 to 3 Cartesian components"):
            modal_transform_tables(
                table, grid.omega, profile_error=0.0, components=count
            )


def test_responses_restrict_to_a_leading_block_and_no_further():
    grid = grin_grid()
    responses = route(grin_guide(grid, knots=9, kerr=KERR), grid).responses
    assert responses is not None
    with pytest.raises(TranslationError, match="restrict to 1 to 1"):
        responses.restricted(2)
    assert responses.restricted(1) is responses


@pytest.mark.medium
@pytest.mark.parametrize("backend", ["numpy_ref", "native"])
def test_a_run_on_one_component_is_the_run_on_three(backend, monkeypatch):
    """Four nonlinear steps of an LP guide, on one component and forced onto three.

    The two runs differ only by exact zeros: the dropped components of S and Q are
    zero, so their transforms, their monomials and their projections add zeros. The
    order of every non-zero sum is the same, but a transform batched over three
    times the rows may take another FFTW algorithm, so the two are held to 1e-12 of
    the field's scale rather than to the bit.
    """
    if backend == "native":
        pytest.importorskip("solprop_native")
    length = 1e-4
    grid = grin_grid(length)
    guide = grin_guide(grid, knots=9, kerr=KERR)
    step = length / 4

    def run() -> np.ndarray:
        simulation = Simulation.from_waveguide(
            (),
            length,
            provider=guide,
            grid=grid,
            wavelength=1.03e-6,
            fwhm=30e-15,
            # About ten megawatts in a 25 um core: a nonlinear phase of order one
            # over the 0.1 mm, so the cubic is exercised rather than negligible.
            energy=3e-7,
            noise=None,
            dz_max=step,
            dz_init=step,
            schedule=FixedSchedule(np.full(4, step)),
            save_planes=[length],
            backend=backend,
        )
        # The collar's explicit stability would need sub-micrometre steps on a
        # grid this short, and the boundary monitor watches a window the short
        # pulse does not reach; neither is what is compared.
        simulation.settings = replace(
            simulation.settings, absorber=None, boundary_check=None
        )
        output = cast("MemoryOutput", simulation.run(progress="none"))
        return np.asarray(output.fields("fft")[-1])

    reduced = run()
    monkeypatch.setattr(general, "_map_components", lambda guide: 3)
    full = run()
    scale = float(np.max(np.abs(full)))
    assert scale > 0.0
    assert_allclose(reduced, full, rtol=0.0, atol=1e-12 * scale)
