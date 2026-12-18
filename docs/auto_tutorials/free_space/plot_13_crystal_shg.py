# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

r"""
Type I second-harmonic generation in BBO, with walk-off
=======================================================

A χ⁽²⁾ crystal run (:doc:`/guide/free-space/crystals`) on a line: an 800 nm pulse on the
ordinary branch of BBO, cut for type I phase matching (o + o → e), generates its second
harmonic on the extraordinary branch, whose energy flows at the walk-off angle ``rho``
to the wave normal. Over a crystal of length ``L`` the harmonic, made all along the
pump's path and carried sideways from where it was made, comes out centred at
``tan(rho) L / 2`` in the limit of negligible diffraction, while the ordinary pump stays
put. The run measures that centre and compares it with ``rho`` from optmat's BBO
indices.

The indices are optmat's BBO models, one per ray. The nonlinear tensor is a **model
tensor for illustration (d22 = 1 pm/V)**, not BBO's measured coefficients: take a
measured tensor from its cited source for real work. The thresholds, the controller's
tolerance and the mask-warning level are illustrative values for this example; SEP 8
sets none of them, and none of them is a recommendation. The launch budget is left at
its default, which admits only rounding off the sample mask, as the free-space route's
launch does: the 20 µm waist on this grid needs no more.

The run takes about ten seconds on the reference backend.
"""

import math

import matplotlib.pyplot as plt
import numpy as np
from optmat.solid.models.registry import default_model

from solprop.constants import C
from solprop.crystal import (
    CrystalLaunch,
    CrystalMedium,
    CrystalOrientation,
    CrystalThresholds,
    crystal_phase_matching,
)
from solprop.driver import Simulation, SimulationSettings
from solprop.grid import FieldGrid, LineGrid
from solprop.physdata.glasses import OptmatGlass
from solprop.processing.crystal import branch_amplitudes, crystal_statistic
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.stats import StatsSpec
from solprop.stepper import PIController

# %%
# The crystal: optmat's BBO index for each ray, and a model tensor in the contracted
# (Voigt) form of the principal frame, in m/V: ``d22`` with ``d21 = d16 = -d22``. The
# medium refuses a tensor that is not fully symmetric beyond the stated tolerance.
ordinary = OptmatGlass.from_model(default_model("BBO", axis="o"))
extraordinary = OptmatGlass.from_model(default_model("BBO", axis="e"))
d = np.zeros((3, 6))
d[1, 1] = 1e-12  # d22
d[1, 0] = d[0, 5] = -1e-12  # d21, d16
medium = CrystalMedium.uniaxial(
    ordinary=ordinary,
    extraordinary=extraordinary,
    chi2=d,
    form="d",
    source="model tensor for illustration (d22 = 1 pm/V), not BBO's coefficients",
    symmetry_tolerance=1e-15,  # illustrative
)

# %%
# The phase-matching angle. At ``phi = 90°`` the ordinary wave is polarised along
# principal axis 1, where this tensor drives the extraordinary harmonic with
# ``d_eff = d22 cos(theta)``. The helper returns the angle from principal axis 3 and
# the walk-off of each wave.
wavelength, length = 800e-9, 200e-6
omega = 2 * math.pi * C / wavelength
(match,) = crystal_phase_matching(
    medium,
    omega_pair=(omega, omega),
    branches=("ordinary", "ordinary", "extraordinary"),
    interval=(0.3, 0.7),
    phi=math.pi / 2,
    length=length,
    tangential_fraction=0.1,  # illustrative
    n_scan=16,
)
print(f"phase matched at theta = {math.degrees(match.theta):.3f} deg")

# %%
# The run: a 64-column line of half-width 100 µm (3.1 µm spacing), a 20 µm waist on the
# ordinary branch, 200 µm of crystal. The laboratory ``x`` axis lies in the plane of
# the wave normal and the optic axis, so the walk-off is along ``x``. The launch's
# energy is per metre of ``y``.
grid = FieldGrid.from_limits(length, wavelength, (350e-9, 1.2e-6), 600e-15)
space = LineGrid(100e-6, 64)
thresholds = CrystalThresholds(  # illustrative values for this example
    cutoff_fraction=1.0,
    separation_margin=1e-3,
    angular_margin=0.05,
    birefringence_tolerance=1e-4,
    n_band_samples=16,
    anchor_tolerance=1e-3,
    sign_bound=0.5,
    product_margin=0.5,
)
pump = SpatialPulse(
    GaussianPulse(wavelength=wavelength, fwhm=100e-15, energy=1e-4), 20e-6
)
planes = np.linspace(0.0, length, 11)
simulation = Simulation.from_crystal(
    grid,
    space,
    medium,
    CrystalOrientation.from_wave_normal(match.theta, math.pi / 2),
    CrystalLaunch.ordinary(pump),
    thresholds=thresholds,
    settings=SimulationSettings(
        backend="numpy_ref",
        controller=PIController(rtol=1e-6, atol=0.0),  # illustrative tolerance
        save_planes=list(planes),
        stats=StatsSpec(names=("energy", "branch_energy")),
    ),
    mask_warning=1e-3,  # illustrative
)

# %%
# The construction report states what the grid admits before the run. The degeneracy
# cone, the widest wave-normal angle the grid and the mask admit, is set here by the
# grid's spacing at the lowest active frequency; the optic axis must lie outside it by
# the angular margin.
report = simulation.crystal_report()
direction, axis_angle, _, clearance = report.cone.axes[0]
print(
    f"cone {math.degrees(report.cone.cone):.1f} deg; optic axis "
    f"{math.degrees(axis_angle):.1f} deg from z; clearance "
    f"{math.degrees(clearance):.1f} deg after the angular margin"
)
print(f"launch: removed share {report.launch_removed_share:.2g}")

# %%
# The run, and its harmonic. The branches are ordered slow first: the ordinary wave is
# the slower at both the pump and the harmonic here, so branch 0 holds the pump and
# branch 1, the extraordinary branch, the harmonic.
output = simulation.run(progress="none")
z, energy = crystal_statistic(output, "branch_energy")
print(f"harmonic share at the exit {energy[-1, 1] / energy[0, 0]:.3g}")

# %%
# The laboratory field at the exit nodes, branch by branch, from the record's
# synthesis recipe (:doc:`/guide/results/output`): the kernel's amplitudes ``a``, then
# ``(1 / n_columns) sum_c a_c exp(-i q_c (x - x_0))`` with the record's physical
# transverse wavenumbers ``q_c``. Equal-flux amplitudes give a fluence proportional to
# ``sum |a(x)|^2`` over the bins of each branch.
amplitudes = branch_amplitudes(output, length, convention="kernel")
q = np.asarray(output.metadata.crystal["q"])[:, 0]
phase = np.exp(-1j * np.outer(space.x - space.x[0], q)) / q.size
fluence = np.sum(np.abs(np.einsum("mc,cbw->mbw", phase, amplitudes)) ** 2, axis=-1)
centres = (fluence * space.x[:, None]).sum(axis=0) / fluence.sum(axis=0)

# %%
# The closed form: the extraordinary harmonic's walk-off ``rho`` at ``theta``,
# ``tan(rho) = n_e(theta)^2 (1 / n_e^2 - 1 / n_o^2) sin(2 theta) / 2`` with the indices
# at ``2 omega``, from the same optmat models.
n_o = float(np.real(ordinary.index(np.array(2 * omega))))
n_e = float(np.real(extraordinary.index(np.array(2 * omega))))
theta = match.theta
n_theta = (math.cos(theta) ** 2 / n_o**2 + math.sin(theta) ** 2 / n_e**2) ** -0.5
tan_rho = 0.5 * n_theta**2 * (1 / n_e**2 - 1 / n_o**2) * math.sin(2 * theta)
expected = tan_rho * length / 2
print(
    f"walk-off {math.atan(tan_rho) * 1e3:.2f} mrad "
    f"(the helper: {match.walk_off[2] * 1e3:.2f} mrad)"
)
print(
    f"harmonic centre {centres[1] * 1e6:.3f} um, "
    f"tan(rho) L / 2 = {expected * 1e6:.3f} um "
    f"(relative difference {centres[1] / expected - 1:.1e}); "
    f"pump centre {centres[0] * 1e6:.3f} um"
)

# %%
# The harmonic's centre agrees with ``tan(rho) L / 2`` to about one part in a thousand
# (printed above). The closed form leaves out diffraction (the crystal is under a tenth
# of the pump's Rayleigh length in BBO) and the change of ``rho`` across the harmonic's
# band; the run includes both. The harmonic grows along the crystal and comes out
# displaced towards ``+x``, away from the optic axis, which leans towards ``-x``; the
# pump does not move.
figure, (left, right) = plt.subplots(1, 2, figsize=(9, 3.6))
left.plot(z * 1e6, energy[:, 1] / energy[0, 0] * 1e3, "C1o-")
left.set(xlabel="z (µm)", ylabel="harmonic energy / launched (‰)")
for branch, colour, name in (
    (0, "C0", "pump (ordinary)"),
    (1, "C1", "harmonic (extr.)"),
):
    right.plot(
        space.x * 1e6, fluence[:, branch] / fluence[:, branch].max(), colour, label=name
    )
right.axvline(0.0, color="C0", ls=":")
right.axvline(expected * 1e6, color="C1", ls="--", label=r"$\tan\rho\,L/2$")
right.set(xlabel="x (µm)", ylabel="fluence at the exit (norm.)", xlim=(-60, 60))
right.legend(fontsize="small")
figure.tight_layout()

# %%
# Related reading
# ---------------
# :doc:`/guide/free-space/crystals` states the route's inputs, its thresholds (none
# has a default) and its limits; :doc:`/guide/results/output` describes the crystal
# file and its readers. The model and its derivations are
# `SEP 8 <https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0008-quadratic-crystal-optics.md>`_.
