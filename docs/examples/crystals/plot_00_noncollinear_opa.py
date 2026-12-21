# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

r"""
Noncollinear parametric amplification in BBO
============================================

A 400 nm pump on the extraordinary branch of BBO amplifies a weak, broadband visible
seed on the ordinary branch and generates the idler beside it, type I
(e → o + o), on a line (:doc:`/guide/free-space/crystals`). The same crystal is run
twice, with the same pump, seed and grids:

- **collinear**, seed along the pump, the crystal cut to phase-match 600 nm;
- **noncollinear**, seed crossed with the pump at the internal angle :math:`\alpha`
  at which the signal's group velocity equals the projection of the idler's on the
  signal direction, :math:`v_{gs} = v_{gi}\cos\Omega` with :math:`\Omega` the
  signal-idler angle (Cerullo and De Silvestri, Rev. Sci. Instrum. 74, 1 (2003),
  `doi:10.1063/1.1523642 <https://doi.org/10.1063/1.1523642>`_, Eqs. (33) and (34)),
  and the crystal recut to phase-match 600 nm at that angle.

The script solves both conditions from optmat's BBO indices (Tamošauskas *et al.*,
`doi:10.1364/OME.8.001410 <https://doi.org/10.1364/OME.8.001410>`_); the route's
phase-matching helper is collinear only, so the noncollinear one is solved here.

**What to look for.** The collinear gain is a narrow peak at 600 nm. The noncollinear
gain covers about 550 to 710 nm at a similar height, because signal and idler move
together and a change of signal frequency leaves the mismatch unchanged to first
order. The idler leaves the signal at an angle that changes with its wavelength:
:math:`\beta(\lambda)` from momentum conservation across the line.

**The tensor is a model.** The nonlinear tensor is a **model tensor for illustration
(d22 = 1 pm/V, d21 = d16 = -d22)**, not BBO's measured coefficients, so every gain
here is this model's: the bandwidths and the angles come from optmat's BBO indices,
the size of the gain from the model tensor and the pump intensity chosen,
100 GW/cm². That intensity is used only because the illustrative tensor is weak: the
gain coefficient scales as :math:`\Gamma \propto d_\text{eff}\sqrt{I_p}`, so a tensor
:math:`k` times stronger reaches the same gain at :math:`I_p/k^2`. Enter a measured
tensor from its cited source for real work. The thresholds, the controller's
tolerance and the mask-warning level are illustrative values for this example, not
recommendations.

**What this example does not show.** The route carries no noise, so there is no
superfluorescence or parametric generation from vacuum. The run's energy is not an
exact balance (:doc:`/guide/free-space/crystals`), and this example checks none. The
route's thresholds were measured on a collinear amplifier among other cases, not on
this one. The pump is flat-topped in space and time, so that the seed meets one
intensity and the gain can be compared with the plane-wave estimate; under a Gaussian
pump the seed meets less than the peak intensity. The line has no :math:`y`:
diffraction and walk-off act in the noncollinear plane only. The medium has no Kerr
term and the route models no multiphoton absorption; at 100 GW/cm² neither would be
negligible in a real crystal. The signal's own second harmonic, phase-matched inside
the gain band in this geometry (below), lies outside the grid's band.

The two runs take five to seven minutes on the native backend, which the settings choose
by default (on an 18-core arm64 CPU). The reference backend runs them too, with
``backend="numpy_ref"`` added to ``settings`` below; its step on this grid took about
8.5 times as long, so expect about 45 minutes (an estimate from that step time; the
whole example has not been run on it).
"""

# %%
# The crystal and its angles
# --------------------------
# optmat's BBO index for each ray and the model tensor in the contracted (Voigt) form
# of the principal frame, in m/V, as the SHG tutorial declares it.

import logging
import math
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
from optmat.solid.models.registry import default_model
from scipy.optimize import brentq

from solprop.constants import EPS0, C
from solprop.crystal import (
    CrystalFrame,
    CrystalLaunch,
    CrystalMedium,
    CrystalOrientation,
    CrystalThresholds,
    branch_coupling,
    crystal_phase_matching,
    forward_branches,
)
from solprop.driver import Simulation, SimulationSettings
from solprop.driver.routes.crystal import cutoff_fraction_for_angle
from solprop.grid import FieldGrid, LineGrid
from solprop.physdata.glasses import OptmatGlass
from solprop.processing.crystal import branch_amplitudes, crystal_statistic
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.stats import StatsSpec
from solprop.stepper import PIController, band_weights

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


def wavenumber(glass, omega):
    """Return the wavenumber n omega / c of an index model, rad/m."""
    return float(np.real(glass.index(np.array(omega)))) * omega / C


def group_delay(glass, omega, step=1e-5):
    """Return dk / domega of an index model by a centred difference, s/m."""
    upper = wavenumber(glass, omega * (1 + step))
    lower = wavenumber(glass, omega * (1 - step))
    return (upper - lower) / (2 * step * omega)


def pump_wavenumber(omega, theta):
    """Return the extraordinary wavenumber at polar angle theta from the optic axis."""
    n_o = float(np.real(ordinary.index(np.array(omega))))
    n_e = float(np.real(extraordinary.index(np.array(omega))))
    index = (math.cos(theta) ** 2 / n_o**2 + math.sin(theta) ** 2 / n_e**2) ** -0.5
    return index * omega / C


# %%
# The angles. The pump travels along laboratory :math:`z`; the signal at the internal
# angle :math:`\alpha` from it, the idler at :math:`\beta` on the other side, with
# equal and opposite transverse wavenumbers, :math:`k_s\sin\alpha = k_i\sin\beta`.
# The signal and idler are both ordinary, so their wavenumbers do not depend on
# direction: :math:`v_{gs} = v_{gi}\cos(\alpha+\beta)` fixes :math:`\alpha` from the
# ordinary index alone, and the axial phase match
# :math:`k_p(\theta) = k_s\cos\alpha + k_i\cos\beta` then fixes the cut
# :math:`\theta` of the pump's wave normal from the optic axis. All angles are inside
# the crystal.
pump_wavelength, signal_wavelength, length = 400e-9, 600e-9, 1e-3
omega_p = 2 * math.pi * C / pump_wavelength
omega_s = 2 * math.pi * C / signal_wavelength
omega_i = omega_p - omega_s
k_s, k_i = wavenumber(ordinary, omega_s), wavenumber(ordinary, omega_i)


def idler_angle(alpha, k_signal=k_s, k_idler=k_i):
    """Return the idler's angle from the pump for a signal at alpha, rad."""
    return math.asin(k_signal * math.sin(alpha) / k_idler)


alpha = brentq(
    lambda a: (
        group_delay(ordinary, omega_i)
        - group_delay(ordinary, omega_s) * math.cos(a + idler_angle(a))
    ),
    1e-3,
    0.15,
)
beta = idler_angle(alpha)
theta_noncollinear = brentq(
    lambda t: (
        pump_wavenumber(omega_p, t) - k_s * math.cos(alpha) - k_i * math.cos(beta)
    ),
    0.3,
    0.8,
)
(collinear_match,) = crystal_phase_matching(
    medium,
    omega_pair=(omega_s, omega_i),
    branches=("ordinary", "ordinary", "extraordinary"),
    interval=(0.3, 0.7),
    phi=math.pi / 2,
    length=length,
    tangential_fraction=0.1,  # illustrative
    n_scan=16,
)
theta_collinear = collinear_match.theta
n_s = k_s * C / omega_s
print(
    f"idler at {2 * math.pi * C / omega_i * 1e9:.0f} nm; internal angles: "
    f"alpha {math.degrees(alpha):.3f} deg, beta {math.degrees(beta):.3f} deg, "
    f"Omega {math.degrees(alpha + beta):.3f} deg"
)
print(
    f"cut: theta {math.degrees(theta_noncollinear):.3f} deg noncollinear, "
    f"{math.degrees(theta_collinear):.3f} deg collinear; pump walk-off "
    f"{math.degrees(collinear_match.walk_off[2]):.2f} deg (collinear cut)"
)
print(
    f"outside a face normal to the pump the signal leaves at "
    f"{math.degrees(math.asin(n_s * math.sin(alpha))):.2f} deg from it"
)

# %%
# Which side of the pump. The laboratory :math:`x` axis lies in the plane of the
# pump's wave normal and the optic axis (:math:`\phi = 90°`), and the optic axis leans
# towards :math:`-x`; the pump's energy walks off away from it, towards :math:`+x`.
# The seed is tilted towards :math:`+x`, on the walk-off side, so that it travels with
# the pump's energy (walk-off compensation): its wave normal lies at
# :math:`\theta + \alpha` from the optic axis, and the idler's on the optic axis's side.
# In this geometry the signal's own type I second harmonic (o + o → e) is
# phase-matched inside the gain band. Its harmonic lies above the grid's active band
# (printed below), so this run cannot show it; with the seed on the other side of the
# pump, at :math:`\theta - \alpha`, the match falls outside the seed's band.


def harmonic_match(theta_signal):
    """Return the wavelength whose o + o -> e harmonic is matched at theta_signal, m."""
    return brentq(
        lambda wavelength_s: (
            pump_wavenumber(4 * math.pi * C / wavelength_s, theta_signal)
            - 2 * wavenumber(ordinary, 2 * math.pi * C / wavelength_s)
        ),
        450e-9,
        1000e-9,
    )


for side, theta_signal in (
    ("walk-off side", theta_noncollinear + alpha),
    ("other side", theta_noncollinear - alpha),
):
    print(
        f"signal on the {side}, {math.degrees(theta_signal):.2f} deg from the axis: "
        f"its second harmonic is matched at {harmonic_match(theta_signal) * 1e9:.0f} nm"
    )

# %%
# The runs
# --------
# One line, 2.2 mm wide in 1920 columns (1.15 µm spacing), so that the signal's
# transverse wavenumber, about 1.2 rad/µm at 600 nm, lies inside the product box;
# the laboratory :math:`x` axis lies in the plane of the pump's wave normal and the
# optic axis, the noncollinear plane. Launch energies are per metre of :math:`y`.
#
# The pump is flat-topped in space (an order-4 super-Gaussian of half-width 700 µm)
# and in time (order 3, 500 fs FWHM), so that the seed, 300 µm wide and 7 fs long,
# meets one intensity; its peak intensity is 100 GW/cm². The seed carries 1e-6 of the
# pump's energy and starts 50 fs behind the pump's centre: in the pump's frame,
# which the run moves with, the signal drifts forward by about 0.1 ps over the
# crystal, and the collinear idler by about 0.2 ps. The tilted seed's pulse front
# reaches the crystal about 0.1 ps early or late at the seed's 1/e² half-width; the
# pump's flat top holds that too. The seed's weak band is held to the controller's
# tolerance by per-bin weights (:doc:`/guide/free-space/crystals`, error control).
#
# The grid's active band reaches to 3.98 µm (printed below), and BBO's ordinary index
# falls towards that end (1.57 there against 1.64 at 2 µm). The cone of admitted wave
# normals must stay clear of the optic axis, and the least forward index sets the
# narrowest cone the cutoff fraction can give, so the window is about 2° wide: the
# cutoff fraction is set for a cone of 25.5°, which holds the idler's angles and
# clears the axis in both cuts. ``product_margin`` is 0.66, just under its 2/3
# ceiling, so that the short-wavelength edge of the tilted seed lies inside the
# product box. 100 GW/cm² is at the top of the range of intensities at which the
# controller's tolerance was measured, and that was on a second-harmonic case.
intensity = 1e15  # W/m^2, peak axial flux of the pump
pump_shape = GaussianPulse(wavelength=pump_wavelength, fwhm=500e-15, m=3, energy=1.0)
pump_width, pump_order = 700e-6, 4
times = np.linspace(-1.5e-12, 1.5e-12, 30001)
duration = float(np.trapezoid(pump_shape.intensity(times), times))
xs = np.linspace(-3 * pump_width, 3 * pump_width, 30001)
width = float(np.trapezoid(np.exp(-2 * (xs / pump_width) ** (2 * pump_order)), xs))
pump_energy = intensity * duration * width  # J/m
seed_energy = 1e-6 * pump_energy

grid = FieldGrid.from_limits(length, pump_wavelength, (385e-9, 2.0e-6), 1.2e-12)
space = LineGrid(1.1e-3, 1920)
low, high = grid.active_band
print(
    f"active band {2 * math.pi * C / high * 1e9:.1f} nm to "
    f"{2 * math.pi * C / low * 1e6:.2f} um"
)
weights = band_weights(grid, [(450e-9, 790e-9), (810e-9, 2.0e-6)], 1e-3)  # illustrative
settings = SimulationSettings(
    controller=PIController(rtol=1e-6, atol=0.0, weights=weights),  # illustrative
    save_planes=[0.0, length],
    dz_init=length / 100,
    stats=StatsSpec(names=("energy", "branch_energy", "mask_shares")),
)


def run(theta, tilt):
    """Build and run the amplifier cut at theta with the seed at the internal tilt."""
    orientation = CrystalOrientation.from_wave_normal(theta, math.pi / 2)
    thresholds = CrystalThresholds(  # illustrative values for this example
        cutoff_fraction=cutoff_fraction_for_angle(
            medium, grid, math.radians(25.5), n_band_samples=16, orientation=orientation
        ),
        separation_margin=1e-3,
        angular_margin=0.02,
        birefringence_tolerance=1e-4,
        n_band_samples=16,
        anchor_tolerance=1e-3,
        sign_bound=0.5,
        product_margin=0.66,
    )
    pump = SpatialPulse(
        GaussianPulse(
            wavelength=pump_wavelength, fwhm=500e-15, m=3, energy=pump_energy
        ),
        pump_width,
        m=pump_order,
    )
    seed = SpatialPulse(
        GaussianPulse(
            wavelength=signal_wavelength, fwhm=7e-15, energy=seed_energy, t0=50e-15
        ),
        300e-6,
        tilt=(tilt, 0.0),
    )
    simulation = Simulation.from_crystal(
        grid,
        space,
        medium,
        orientation,
        CrystalLaunch.extraordinary(pump) + CrystalLaunch.ordinary(seed),
        thresholds=thresholds,
        settings=settings,
        mask_warning=1e-3,  # illustrative
        frame=CrystalFrame.branch("extraordinary", wavelength=pump_wavelength),
    )
    return simulation, simulation.run(progress="none")


class _Collected(logging.Handler):
    """Keep the warnings solprop logs, such as the mask-share warning."""

    def __init__(self):
        super().__init__(logging.WARNING)
        self.records = []

    def emit(self, record):
        self.records.append(record.getMessage())


logged = _Collected()
logging.getLogger("solprop").addHandler(logged)
started = time.perf_counter()
with warnings.catch_warnings(record=True) as raised:
    warnings.simplefilter("always")
    noncollinear, noncollinear_output = run(theta_noncollinear, alpha)
    collinear, collinear_output = run(theta_collinear, 0.0)
elapsed = time.perf_counter() - started
logging.getLogger("solprop").removeHandler(logged)
print(f"warnings logged by solprop: {len(logged.records)}; raised: {len(raised)}")
for message in [*logged.records, *(str(item.message) for item in raised)]:
    print(f"  {message}")

# %%
# The noncollinear run's construction report: the cone, the optic axis's clearance
# and the launch's removed share.
print(noncollinear.crystal_report())

# %%
# The route's own checks at the exit: :math:`r_2`, the in-band part of the nonlinear
# polarisation off the sample mask over the part on it (``mask_shares[2]``, the
# ratio the warning level of 1e-3 is compared with at every saved plane; the
# warnings the runs logged are counted above), and the change of the total energy
# over the crystal, which the run does not hold exactly. In the collinear run all
# the light and its products lie near :math:`q = 0`, well inside the mask, so
# :math:`r_2` is at rounding level; the tilted seed and the idler put products at
# larger :math:`q`, some of them off the mask.
for name, output in (
    ("noncollinear", noncollinear_output),
    ("collinear", collinear_output),
):
    _, shares = crystal_statistic(output, "mask_shares")
    _, total = crystal_statistic(output, "energy")
    print(
        f"{name}: off-mask ratio r2 {shares[-1, 2]:.2g}; energy change "
        f"{total[-1] / total[0] - 1:.1g}"
    )

# %%
# Gain spectra
# ------------
# The kernel's amplitudes at the entrance and the exit, summed over the columns:
# :math:`\sum_c |a_c(\omega)|^2` on the ordinary branch (branch 0, the slow one at
# every frequency here) is proportional to the energy per unit angular frequency, on
# bins uniform in :math:`\omega`. The gain is its ratio at the exit to the entrance,
# frequency by frequency, so the Jacobian to a wavelength axis cancels in it; the
# seed's spectrum below is plotted per unit frequency against wavelength, without it.
omega = grid.omega
wavelength = 2 * math.pi * C / np.where(omega > 0, omega, np.inf)


def spectrum(output, z):
    """Return the ordinary branch's sum over columns of |a|^2 at a plane."""
    return np.sum(
        np.abs(branch_amplitudes(output, z, convention="kernel")[:, 0]) ** 2, 0
    )


seed_spectrum = spectrum(noncollinear_output, 0.0)
visible = (wavelength > 500e-9) & (wavelength < 760e-9)
gains = {
    name: spectrum(output, length)[visible] / spectrum(output, 0.0)[visible]
    for name, output in (
        ("noncollinear", noncollinear_output),
        ("collinear", collinear_output),
    )
}

# %%
# The plane-wave estimate. For a constant pump of peak axial flux :math:`I_p` the
# signal's small-signal gain is :math:`1 + (\Gamma/g)^2\sinh^2(gL)`, with
# :math:`g^2 = \Gamma^2 - \Delta k^2/4` and
# :math:`\Gamma^2 = 2\omega_s\omega_i\,\mathcal C^2 I_p / (\varepsilon_0 c^3)`, which
# is :math:`\cosh^2(\Gamma L)` where :math:`\Delta k = 0`.
# :math:`\mathcal C` is the tensor contracted with the three waves' equal-flux fields
# (:func:`~solprop.crystal.limits.branch_coupling`), which reduces to
# :math:`d_\text{eff}/\sqrt{n_pn_sn_i}` in an isotropic medium; it is taken here from
# the crystal's eigenmodes at each wave's transverse wavenumber. These are Eqs. (9a),
# (10) and (11) of Cerullo and De Silvestri with :math:`d_\text{eff}^2/(n_pn_sn_i)`
# replaced by :math:`\mathcal C^2`. For this tensor at :math:`\phi = 90°`
# (:math:`d_{31} = 0`), :math:`d_\text{eff} = d_{22}\cos(\theta + \rho)`, with
# :math:`\rho` the pump's walk-off; :math:`\mathcal C` also holds the difference
# between the axial flux and the flux along the ray, and the tilt of the
# noncollinear waves. The mismatch :math:`\Delta k` is the axial one at fixed
# :math:`\alpha`, from the same indices.


def coupling(theta, tilt, omega_signal):
    """Return the equal-flux coupling of pump, signal and idler, m/V."""
    orientation = CrystalOrientation.from_wave_normal(theta, math.pi / 2)
    omega_idler = omega_p - omega_signal
    q = wavenumber(ordinary, omega_signal) * math.sin(tilt)
    fields = []
    for frequency, k_x, ordinary_wave in (
        (omega_p, 0.0, False),
        (omega_signal, q, True),
        (omega_idler, -q, True),
    ):
        branches = forward_branches(
            medium.permittivity_lab(np.array([frequency]), orientation),
            np.array([frequency]),
            np.array([k_x]),
            np.array([0.0]),
            separation_margin=1e-3,
        )
        electric = branches.electric[0]
        # The ordinary field lies along laboratory y here, the extraordinary in x-z.
        j = (
            int(np.argmax(np.abs(electric[1])))
            if ordinary_wave
            else int(np.argmin(np.abs(electric[1])))
        )
        fields.append(electric[:, j])
    pump_field, signal_field, idler_field = fields
    return branch_coupling(
        medium.d_lab(orientation), e_3=pump_field, e_1=signal_field, e_2=idler_field
    )


def plane_wave_gain(theta, tilt, omega_signal):
    """Return the plane-wave small-signal gain of the signal at one frequency."""
    omega_idler = omega_p - omega_signal
    k_signal = wavenumber(ordinary, omega_signal)
    k_idler = wavenumber(ordinary, omega_idler)
    q = k_signal * math.sin(tilt)
    mismatch = (
        pump_wavenumber(omega_p, theta)
        - math.sqrt(k_signal**2 - q**2)
        - math.sqrt(k_idler**2 - q**2)
    )
    gamma_squared = (
        2
        * omega_signal
        * omega_idler
        * coupling(theta, tilt, omega_signal) ** 2
        * intensity
        / (EPS0 * C**3)
    )
    g_squared = gamma_squared - mismatch**2 / 4
    if g_squared > 0:
        return (
            1
            + gamma_squared / g_squared * math.sinh(math.sqrt(g_squared) * length) ** 2
        )
    return (
        1 + gamma_squared / -g_squared * math.sin(math.sqrt(-g_squared) * length) ** 2
    )


cases = {
    "noncollinear": (theta_noncollinear, alpha),
    "collinear": (theta_collinear, 0.0),
}
estimates = {
    name: np.array([plane_wave_gain(*angles, w) for w in omega[visible]])
    for name, angles in cases.items()
}
at_600 = np.argmin(np.abs(wavelength[visible] - signal_wavelength))
for name, angles in cases.items():
    print(
        f"{name}: gain at {wavelength[visible][at_600] * 1e9:.1f} nm "
        f"{gains[name][at_600]:.1f}, plane-wave estimate {estimates[name][at_600]:.1f} "
        f"(coupling {coupling(*angles, omega_s) * 1e12:.4f} pm/V)"
    )
gain_band = wavelength[visible][
    gains["noncollinear"] > 0.5 * gains["noncollinear"].max()
]
peak = wavelength[visible][np.argmax(gains["noncollinear"])]
print(
    f"noncollinear gain above half its peak from {gain_band.min() * 1e9:.0f} to "
    f"{gain_band.max() * 1e9:.0f} nm, peak at {peak * 1e9:.0f} nm"
)

# %%
# The runs' gains lie a little below the plane-wave estimates (printed above), which
# hold a constant pump over a constant seed for the whole length; the shape of the
# noncollinear band follows its estimate's. In the line the idler leaves the
# noncollinear signal sideways, at :math:`\Omega`, and the pump's flat top is not
# flat at its edges. The noncollinear gain peaks near 660 nm rather than at the
# 600 nm it was matched at: :math:`\Gamma^2 \propto \omega_s\omega_i` grows towards
# degeneracy (800 nm) while the mismatch stays small across the band.
figure, (left, right) = plt.subplots(
    1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": (2, 1)}
)
nanometres = wavelength[visible] * 1e9
for name, colour in (("noncollinear", "C0"), ("collinear", "C1")):
    left.plot(nanometres, gains[name], colour, label=f"{name}, run")
    left.plot(nanometres, estimates[name], colour, ls="--", lw=1, label="plane wave")
left.set(xlabel="signal wavelength (nm)", ylabel="gain", xlim=(500, 760))
left.legend(fontsize="small")
right.plot(nanometres, seed_spectrum[visible] / seed_spectrum.max(), "0.3")
right.set(
    xlabel="wavelength (nm)",
    ylabel="seed per unit frequency (norm.)",
    xlim=(500, 760),
    ylim=(0, 1.05),
)
figure.tight_layout()

# %%
# The idler's angular dispersion
# ------------------------------
# Each column's transverse wavenumber :math:`q` and a bin's frequency give the internal
# angle of an ordinary wave from the pump, :math:`\arcsin(q c / (n_o\omega))`. At the
# noncollinear exit, the energy-weighted mean of that angle over the columns, bin by
# bin, is plotted where the bin holds at least 1e-3 of the largest bin's energy. The
# signal stays at :math:`\alpha` at every wavelength, as launched; the idler lies on
# the angle momentum conservation across the line predicts at fixed
# :math:`\alpha`, :math:`-\arcsin(k_s\sin\alpha/k_i)` (dashed), which turns by
# several degrees over its band.
q = np.asarray(noncollinear_output.metadata.crystal["q"])[:, 0]
exit_density = (
    np.abs(branch_amplitudes(noncollinear_output, length, convention="kernel")[:, 0])
    ** 2
)


def mean_angle(band):
    """Return the energy-weighted internal angle (deg) of the ordinary branch's bins."""
    index = np.real(ordinary.index(omega[band]))
    angle = np.degrees(np.arcsin(np.outer(q, C / (index * omega[band]))))
    weights = exit_density[:, band]
    energy = weights.sum(axis=0)
    mean = (angle * weights).sum(axis=0) / energy
    return np.where(energy > 1e-3 * energy.max(), mean, np.nan)


infrared = (wavelength > 0.82e-6) & (wavelength < 2.0e-6)
predicted = [
    -math.degrees(
        idler_angle(alpha, wavenumber(ordinary, omega_p - w), wavenumber(ordinary, w))
    )
    for w in omega[infrared]
]
signal_angle, idler_angles = mean_angle(visible), mean_angle(infrared)
print(
    f"signal {np.nanmin(signal_angle):.3f} to {np.nanmax(signal_angle):.3f} deg; "
    f"idler {np.nanmax(idler_angles):.2f} to {np.nanmin(idler_angles):.2f} deg, "
    f"at most {np.nanmax(np.abs(idler_angles - predicted)):.3f} deg from the prediction"
)
figure, (left, right) = plt.subplots(1, 2, figsize=(10, 3.6))
left.plot(nanometres, signal_angle, "C0")
left.axhline(math.degrees(alpha), color="k", ls="--", lw=1)
left.set(xlabel="signal wavelength (nm)", ylabel="internal angle from the pump (deg)")
right.plot(wavelength[infrared] * 1e6, idler_angles, "C3", label="run")
right.plot(wavelength[infrared] * 1e6, predicted, "k--", lw=1, label="predicted")
right.set(xlabel="idler wavelength (µm)", ylabel="internal angle from the pump (deg)")
right.legend(fontsize="small")
figure.tight_layout()

# %%
# Runtime
# -------
backend = noncollinear_output.metadata.backend.name
print(f"{elapsed:.0f} s for both runs; backend {backend}")

# %%
# Related reading
# ---------------
# :doc:`/guide/free-space/crystals` states the route's inputs, its thresholds (none
# has a default) and its limits, and the
# :doc:`type I SHG tutorial </auto_tutorials/free_space/plot_13_crystal_shg>` the
# measurement of the walk-off. The model and its derivations are
# `SEP 8 <https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0008-quadratic-crystal-optics.md>`_.
