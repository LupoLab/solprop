# Grids and Fourier conventions

A propagation calculation needs enough time to contain the pulse and enough
bandwidth to contain the frequencies it generates. These choices affect the
physics you can resolve, the interpretation of the output, and the cost of the
run. They should be checked independently of the stepper's tolerance.

This chapter starts with those choices, then explains the sampling and Fourier
conventions in detail. For a complete calculation using a field grid, see the
[introductory capillary run](../../introduction/lessons/plot_01_rdw.rst); for an envelope
calculation, see the [N = 3 soliton](../../introduction/lessons/plot_02_soliton.rst).
The spatial grid or mode set is a separate choice, described in
[spatial decompositions](spatial-decompositions.md).
A χ⁽²⁾ crystal run ([crystals](../free-space/crystals.md)) also takes a
{py:class}`~solprop.grid.PlaneWaveGrid`, a transverse grid of one column at zero
transverse wavevector with unit measure: the field is uniform and unbounded in x and y,
so its energies are fluences in J/m² and its powers intensities in W/m². It has no
transverse window or transverse collar, and it is the crystal route's alone: the other routes refuse it by
name.

## Choose a field or an envelope

A **field grid**, {py:class}`~solprop.grid.FieldGrid`, represents a real field and
resolves its optical oscillations. It is a natural choice for very broad spectra,
few-cycle dynamics, or a response that depends on the instantaneous electric
field. An **envelope grid**, {py:class}`~solprop.grid.EnvelopeGrid`, represents a
complex amplitude around a reference angular frequency $\omega_0$. When the
bandwidth is small compared with the carrier frequency, this can substantially
reduce the required number of samples. Both share one energy functional, so a
narrowband problem run both ways gives the same answer; the tests compare the two.

The envelope description is not restricted to the GNLSE. solprop also supports
envelope propagation in modal and free-space problems (including the
[general modal route](../waveguides/general-modal.md#on-an-envelope-grid), the
capillary's coherent wall and its taper coupling), envelope third-harmonic
terms where supported, and a separately derived
[cycle-averaged plasma model](../media/envelope-plasma.md). The last has different
physical assumptions from carrier-resolved ionisation; envelope plasma combined
with third-harmonic generation is refused. Choose the response model as well as
the grid.

```{eval-rst}
.. plot::
   :filename-prefix: grids-field-envelope
   :include-source: False
   :alt: A rapidly oscillating real field under a smooth Gaussian envelope, followed by coarse and fine samples of the same pulse near its peak.
   :caption: Two ways to describe a pulse, and two sampling scales within a calculation. The upper panel is an illustrative 800 nm pulse with a Gaussian amplitude envelope, not a propagated result. The lower panel shows that coarse and fine samples coincide; finer sampling is used when evaluating nonlinear responses.

   import matplotlib.pyplot as plt
   import numpy as np
   from solprop.constants import C

   time = np.linspace(-25e-15, 25e-15, 2001)
   amplitude = np.exp(-(time / 9e-15)**2)
   field = amplitude * np.cos(2 * np.pi * C / 800e-9 * time)
   fig, axes = plt.subplots(2, 1, figsize=(8.4, 5.4), layout="constrained")
   axes[0].plot(time * 1e15, field, color="#2468a2", lw=1.2, label="real field")
   axes[0].plot(time * 1e15, amplitude, color="#bd512c", lw=2, label="envelope magnitude")
   axes[0].plot(time * 1e15, -amplitude, color="#bd512c", lw=1, ls="--")
   axes[0].set(xlabel="time (fs)", ylabel="amplitude (normalised)", xlim=(-25, 25))
   axes[0].legend(loc="upper right", frameon=False, fontsize=11)
   fine_time = np.arange(-4, 4.001, 0.125)
   fine_field = np.exp(-(fine_time / 9)**2) * np.cos(2 * np.pi * C / 800e-9 * fine_time * 1e-15)
   axes[1].plot(time * 1e15, field, color="0.75", lw=1)
   axes[1].plot(fine_time, fine_field, ".", color="#bd512c", label="fine samples")
   axes[1].plot(fine_time[::4], fine_field[::4], "o", ms=5, mfc="none", color="#2468a2", label="coarse samples")
   axes[1].set(xlabel="time near the pulse peak (fs)", ylabel="amplitude (normalised)", xlim=(-4, 4))
   axes[1].legend(loc="lower right", bbox_to_anchor=(1, 1), ncol=2, frameon=False, fontsize=11)
   for axis in axes:
       axis.tick_params(labelsize=11)
       axis.xaxis.label.set_fontsize(12)
       axis.yaxis.label.set_fontsize(12)
```

| | Field grid | Envelope grid |
|---|---|---|
| Time-domain representation | A real signal | A complex envelope |
| Frequency coordinates | $\omega_k=k\,\delta\omega$, from zero to Nyquist | $\omega=\omega_0+\nu$, where $\nu$ is the relative frequency |
| Spectral samples | `n_omega = n_t/2 + 1` | `n_omega = n_t` |
| Ordering of the spectral array | Non-negative frequencies | FFT order: non-negative relative frequencies followed by negative ones |

The stored envelope spectrum stays in FFT order: the kernels never shift it, and
only processing and plotting reorder it for display.

The units of the amplitude depend on the spatial description. Guided modal
amplitudes use power normalisation; free-space fields use physical field units.
See [power, energy and intensity](../results/power-and-intensity.md).

When using the low-level functions in {py:mod}`solprop.fourier`, pass `kind=`
explicitly. The array's dtype does not identify its physical meaning: an
unchirped envelope can be real, and a real field can be stored in a complex array.

## Choose the window and wavelength range

`wavelength_limits=(lambda_min, lambda_max)` specifies the band of interest, in
metres. `trange` specifies the requested time window, in seconds. The reference
wavelength sets the envelope carrier and is also used in defining the moving
frame. These quantities are distinct from the input pulse's duration and spectral
width.

Choose a wavelength range that contains both the input and the expected generated
light. **The limits are where absorption starts, not where it is complete**: with the
default collar, light 10% beyond the long-wavelength limit loses about 40% of its power
over a run of any length, and light 15% beyond it loses 96%
([the table](../numerics/boundaries.md#light-beyond-the-requested-band)). So choose the
long-wavelength limit where the spectrum at the *end* of the run is negligible, not the
input's, and check it by moving it: a pulse that compresses itself makes a red wing that
the input does not have.

Choose a time window that contains the pulse throughout propagation,
including dispersion, splitting, and the relative delay of different components.
The [dispersive-wave example](../../introduction/lessons/plot_01_rdw.rst)
shows why a generated pulse may move away from the pump in time.

For a realised duration $T$ and time spacing $\delta t$,

$$T=n_t\delta t,\qquad \delta\omega=\frac{2\pi}{T}.$$

A longer window therefore gives finer frequency spacing. Finer time sampling
increases the frequency range that can be represented. These are independent
requirements: improving one does not automatically resolve the other.

Start with the defaults for oversampling and transform size, then inspect the
realised grid. solprop rounds sample counts to FFT-friendly sizes, so the realised
window is generally different from the requested one.

```python
from solprop.grid import FieldGrid

grid = FieldGrid.from_limits(
    length=1.5,  # propagation distance, m; no run is made here
    reference_wavelength=800e-9,  # m
    wavelength_limits=(90e-9, 4e-6),
    trange=400e-15,  # s
)
print(grid.n_t, grid.n_to, grid.n_omega)
print(f"Time window: {grid.n_t * grid.dt * 1e15:.1f} fs")
```

This grid has 5120 coarse time samples, 10240 fine time samples, and 2561 stored
spectral samples. Its realised window is about 512.4 fs: the 400 fs request, which stays
flat, and a temporal collar outside it at each end. The grid's length is a
propagation parameter; constructing it does not run a simulation.

(the-time-axis)=

## Coarse and fine sampling

The **coarse grid** carries the propagated spectrum. The **fine grid** resolves
the nonlinear response before its contribution is projected back onto that
spectrum. This matters because a nonlinear operation generates higher frequencies:
for example, cubing a real field produces frequency components beyond the
original band. Insufficient sampling can fold those frequencies back into the
band of interest, an error called aliasing.

Both time axes are centred on zero:

$$t_n=\left(n-\frac{n_t}{2}\right)\delta t,\qquad n=0,\ldots,n_t-1.$$

The sample count is even. By default (`fft_size="auto"`) the fine size is the
cheapest even number with prime factors 2, 3 and 5 between the requirement and the next
power of two, by a transform-cost model fitted to measured FFT timings
({py:func}`solprop.grid.fft_cost`), FFTW's. `fft_size="pow2"` takes the next power of two and
`fft_size="smooth"` the next 2-3-5 size. For example, a requirement of 4100 samples
rounds to 8192 with the power-of-two choice and 4320 with the smooth choice.

### Building a field grid

Write $\omega_{\min}=2\pi c/\lambda_{\max}$ and
$\omega_{\max}=2\pi c/\lambda_{\min}$. The upper edge of the spectral collar is
$\omega_{\max}^{\mathrm{win}}=1.1\omega_{\max}$.

1. The fine spacing is $\delta t_{\mathrm{fine}}=2\pi/(\mathtt{ffac}\,\omega_{\max})$,
   or the requested `dt` if that is finer. The default is `ffac=6`, providing
   sampling for the third-harmonic content of a cubic response. `ffac=4` suffices
   for a response without that content. The allowed minimum is 2.2, which puts the
   fine Nyquist frequency $\mathtt{ffac}\,\omega_{\max}/2$ at the collar's upper edge
   $1.1\omega_{\max}$; a smaller value is refused, because the coarse Nyquist bin
   would then lie inside the collar and keep field.
2. The fine size `n_to` is an allowed transform size at least
   `trange/((1 - 2 f_c) dt_fine)`, the request widened to hold the temporal collar
   outside it ($f_c$ below). The realised duration is $T=n_{to}\delta t_{\mathrm{fine}}$,
   and both grids have the same $\delta\omega=2\pi/T$.
3. The coarse size `n_t` is the smallest even divisor of `n_to` that holds the
   required spectral bins through the upper collar. Its spectral size is
   `n_omega=n_t/2+1` and $\delta t=\pi/\omega[-1]$.

With a smooth transform, the initially rounded fine size can have too few
divisors to retain the available oversampling. In that case the constructor
enlarges the fine size to a compatible multiple and recomputes the two sizes.
The realised window can therefore grow by more than the initial FFT rounding.

For the grid constructed above, the fine spacing is about 50.03 as. The requested
400 fs window, widened for its collar, requires about 9993 fine samples, which the cost
model takes to 10240. The coarse size is the smallest even divisor of that holding the
bins through the upper collar, 5120, and the stored half-spectrum has 2561 bins.

:::{important}
Changing `ffac` can change the whole grid: its fine spacing, rounded size,
realised duration, frequency spacing, and coarse size. Compare results on their
common physical frequency range, with interpolation where needed; equal array
indices need not represent equal frequencies.
:::

### Building an envelope grid

The envelope uses relative frequencies $\nu=\omega-\omega_0$. The state lives on the
coarse grid, which holds the window; the nonlinear response is evaluated on the fine grid,
`ffac` times the widest relative frequency, and cropped back. A cubic response's products
of a band $[a,b]$ reach $[2a-b,\,2b-a]$, and none folds back into the band once the fine
grid's period is at least $2(b-a)$: {py:func}`~solprop.grid.alias_free_ffac`, between 2 and
4. Without third harmonic the default is {py:data}`~solprop.grid.ENVELOPE_FFAC`, 4, alias
free for a cubic response for every band; the coarse size divides the fine one, so the
least oversampling that keeps the state on the window's bins is twice. With `thg=True` the
default is `ffac=6`. The band $[a,b]$ in the rule is the active band, whose ends are the
spectral collar's feet, where the field is zero and which the active mask excludes, so a
fine period of exactly $2(b-a)$ is safe. The rule is for the bare cubic on the periodic
fine time grid: the response is then multiplied by the temporal window, which convolves
its spectrum with the window's. A pulse that stays inside the flat part of the window is
unaffected; one that reaches the temporal collar is not covered by the rule and needs the
usual check that the window is wide enough.

The rule is for a cubic response. The intermediate $|A|^2$ of a delayed response, such as
Raman's, spans $[-(b-a),\,b-a]$ and just fits: its Nyquist bin holds only the product of
the band's two feet, which the spectral collar takes to zero. A response that is not a
cubic polynomial of the envelope is less aliased on the default grid than on the
coincident one, but not alias free: the [envelope plasma](../media/envelope-plasma.md)
source, whose rate is not a polynomial, and any quintic term, whose products reach
$[3a-2b,\,3b-2a]$ and would need a fine period of $3(b-a)$.
`ffac=2` reproduces the grids of solprop 0.4 and earlier, whose coarse and fine grids
coincide: there a spectrum that fills the window aliases its Kerr products into it, which
creates or destroys energy (a supercontinuum reaching both ends of the band gained energy
steadily in the blue). The rule and its measured cost are set out in
[SEP 59](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0059-band-filling-fields.md).

The required relative span must cover both sides of the carrier:

$$\Omega=\max\left(\left|\omega_{\mathrm{hi}}-\omega_0\right|,
                   \left|\omega_0-\tfrac12\omega_{\min}\right|\right),$$

where $\omega_{\mathrm{hi}}=1.1\omega_{\max}$ without third harmonic and
$\omega_{\mathrm{hi}}=\omega_{\max}$ with it. The fine-spacing requirement is
$2\pi/(\mathtt{ffac}\,\Omega)$. When oversampling is used, the coarse grid still
covers the active band through $1.1\omega_{\max}$.

The lower-frequency reach matters when the carrier lies near the blue end of
the band. Measuring only the upper side and applying the result to both would
silently drop the low-frequency half of the band, for instance for a 100 nm
reference with limits of 90 nm to 4 µm.

### Matching the two time axes

The coarse size divides the fine size. With the integer ratio $r=n_{to}/n_t$,

$$t_n=\left(n-\frac{n_t}{2}\right)r\,\delta t_{\mathrm{fine}}
     =\left(nr-\frac{n_{to}}{2}\right)\delta t_{\mathrm{fine}}
     =t^{\mathrm{fine}}_{nr}.$$

Thus every coarse sample coincides with a fine sample: `t == t_fine[::r]`.
Selecting the coarse size from the divisors of the fine size preserves this
relationship for both power-of-two and smooth transforms. It also keeps the two
coarse halves of an envelope spectrum from overlapping, which would corrupt the
spectrum without any error.

### Oversampling: pad, evaluate, crop

A nonlinear evaluation zero-pads the coarse spectrum onto the fine grid,
transforms it to time, evaluates the response, transforms back, and crops to the
coarse band. Padding scales the spectrum by `n_to/n_t`, and cropping applies the
reciprocal factor. This compensates for the different $1/N$ factors in the
inverse transforms, so coincident time samples retain the same amplitude.

For a field grid, the retained bins are the leading `n_omega` bins. For an
envelope grid, they are the leading and trailing `n_t/2` bins, representing the
positive and negative relative frequencies in FFT order.

(the-active-band-the-in-band-mask-and-the-collars)=

## The active band and absorbing collars

Three frequency regions have different roles:

- The **requested band**, $[\omega_{\min},\omega_{\max}]$, is the band of interest.
- The **active band**, $\omega_{\min}/2<\omega<1.1\omega_{\max}$, also includes
  the spectral collars. It is where dispersion and noise are evaluated and where
  the default stepper error norm is scored.
- Frequencies outside the active band are held at zero.

The collar profiles are smooth Planck tapers. The spectral profile rises from
zero to one over $[\omega_{\min}/2,\omega_{\min}]$ and falls back to zero over
$[\omega_{\max},1.1\omega_{\max}]$. A temporal collar absorbs light near each end
of the time window. The [boundary model](../numerics/boundaries.md) explains how
these profiles become absorption rates during propagation.

The temporal profile is flat over the whole request, $|t|\leq\mathtt{trange}/2$:
the realised window is at least $\mathtt{trange}/(1-2f_c)$, with
$f_c=\mathtt{collar\_fraction}$ 0.1 by default, so each collar occupies at least that
fraction of it, outside the request. `collar_fraction=0` is no collar at all: a periodic
window of the realised length ({py:attr}`~solprop.grid.TimeGrid.periodic`), whose window is
one on every sample, as a continuous wave needs. It admits instantaneous responses and a
delayed one whose kernel has decayed within the window (the kernel wraps around it once,
and one that has not decayed is refused), but no ionisation or TDSE response;
`collar_placement="inside"` rebuilds the geometry used before SEP 21, in which the
collar could extend inside the request when FFT rounding left too little room. The
[boundary model](../numerics/boundaries.md#geometry-and-the-collar-that-is-not-one) says
why, and how a run watches its window's edges.

```{eval-rst}
.. plot::
   :filename-prefix: grids-absorbing-collars
   :include-source: False
   :alt: The spectral collar surrounding the requested band and the temporal collar surrounding the flat part of a 512.4 fs window.
   :caption: The actual collar profiles of the grid constructed in this chapter. The spectral shading marks the requested band. In time, shading marks the flat region and dotted lines mark the requested ±200 fs limits, which coincide with it: the collar lies outside the request.

   import matplotlib.pyplot as plt
   from solprop.grid import FieldGrid

   grid = FieldGrid.from_limits(1.5, 800e-9, (90e-9, 4e-6), 400e-15)
   fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.4), layout="constrained")
   left.plot(grid.omega * 1e-15, grid.omega_window, color="#2468a2")
   left.axvspan(grid.omega_min * 1e-15, grid.omega_max * 1e-15, color="#2468a2", alpha=0.12)
   left.axvline(grid.omega_max_window * 1e-15, color="0.4", lw=0.8, ls="--")
   left.set(xlim=(0, 1.15 * grid.omega_max_window * 1e-15), xlabel="angular frequency (rad/fs)", ylabel="spectral window", ylim=(-0.05, 1.1))
   right.plot(grid.t * 1e15, grid.t_window, color="#bd512c")
   half_flat = grid.t_collar.one_high
   right.axvspan(-half_flat * 1e15, half_flat * 1e15, color="#bd512c", alpha=0.12)
   for edge in (-200, 200):
       right.axvline(edge, color="0.4", lw=0.8, ls=":")
   right.set(xlabel="time (fs)", ylabel="temporal window", ylim=(-0.05, 1.1))
   for axis in (left, right):
       axis.tick_params(labelsize=11)
       axis.xaxis.label.set_fontsize(12)
       axis.yaxis.label.set_fontsize(12)
```

Absorbers help prevent boundary artefacts, but they remove light. If an observable
changes when the window or wavelength range is enlarged, its earlier value may
have been affected by the boundary. The [solver chapter](../numerics/solver.md)
explains step-size control; it does not replace these grid checks.

(signs-the-optics-convention-outside-the-fft-convention-inside)=

Field-grid plasma also uses the analytic derivative of this temporal collar to hold
the post-pulse current ([field plasma](../media/field-plasma.md)). Translation refuses
a steady-current certificate above 1e-10, naming each taper's sample count. This is
a sampling requirement on the collar, separate from the optical field absorber and
from convergence with respect to the physical time window.

## Fourier signs and the phase origin

User-facing spectra and phases use the optics convention,

$$\widetilde E(\omega)=\int E(t)e^{+i\omega t}\,\mathrm{d}t,$$

with a plane wave written as $e^{i(\beta z-\omega t)}$. A delay by $\tau$ multiplies
the spectrum by $e^{+i\omega\tau}$, and positive group-delay dispersion contributes
a positive quadratic spectral phase. Saved fields and processing accessors use
this convention; see [input phase](pulses.md#signs-where-a-pulse-lands-and-which-way-it-chirps).

The underlying transforms use the FFT sign. Their spectra are raw forward DFTs,
with no $1/N$ or $\delta t$ factor; the inverse transform supplies $1/N$. There is
also a phase-origin difference: a raw DFT starts at the first sample, whereas a
saved optical spectrum is referenced to $t=0$ at the centre of the time window.
For both layouts the conversion is

$$\widetilde E_{\mathrm{optics},k}=(-1)^k\,
  \operatorname{conj}(\widetilde E_{\mathrm{internal},k}),$$

where $k$ is the storage index. Use
{py:func}`~solprop.fourier.spectrum_to_optics` and
{py:func}`~solprop.fourier.spectrum_to_internal` for spectral arrays. They apply
both the sign conversion and the origin shift. The simpler
{py:func}`~solprop.fourier.to_optics` and
{py:func}`~solprop.fourier.to_internal` perform conjugation alone and are suitable
for time-domain arrays. The conversions are their own inverses.

The [processing accessors](../results/processing.md) handle these conventions for
ordinary analysis. Use the low-level conversions when constructing a custom
spectrum or working directly with raw arrays. Amplitude normalisation is a
separate operation, described in [power and intensity](../results/power-and-intensity.md).

## Energy and spectral density

For saved modal spectra, let $B_k$ denote a power-normalised spectral amplitude
on a field grid and $A_k$ the corresponding envelope amplitude. Their discrete
energies are

$$U_{\mathrm{field}}=\frac{\delta t}{n_t}
 \left[|B_0|^2+4\sum_{k=1}^{n_t/2-1}|B_k|^2+|B_{n_t/2}|^2\right],$$

$$U_{\mathrm{env}}=\frac{\delta t}{n_t}\sum_k|A_k|^2.$$

Sum over modes and polarisations for the total energy. These are discrete
Parseval identities: the equivalent time and frequency integrals agree to
round-off. The factor four in the field expression comes from doubling the
interior positive-frequency amplitudes when forming the analytic signal.

The squared magnitude of the power-normalised temporal amplitude integrates to
the energy, but it need not equal the temporal Poynting-flux statistic in a
broadband dispersive mode. The latter includes the frequency-dependent effective
index in a different way. See [the definitions and interpretation](../results/power-and-intensity.md)
before comparing a temporal trace with an intensity measurement. Spatial fields
also require their transverse integration measure; these modal formulas alone
do not give a free-space beam's energy.

The spectral energy densities per angular frequency are

$$S_{\mathrm{field}}(\omega)=\frac{2\delta t^2}{\pi}|B|^2,
\qquad S_{\mathrm{env}}(\omega)=\frac{\delta t^2}{2\pi}|A|^2,$$

in J/(rad/s). For a density per wavelength, apply the Jacobian
$S(\lambda)=S(\omega)\,2\pi c/\lambda^2$. Use
{py:func}`~solprop.processing.fields.get_spectral_density` to obtain a density in the
coordinate you intend to plot. The normalisation also gives the
[shot-noise model](../media/noise.md) one photon of energy per occupied spectral bin.

### Zero frequency and Nyquist

{py:func}`~solprop.fourier.analytic_signal` retains the zero-frequency and Nyquist
bins, doubles the interior positive-frequency bins, and removes the negative
ones. Retaining the endpoints makes the real part of the analytic signal recover
the original real signal, following {py:func}`scipy.signal.hilbert`.

The field spectral-density formula above uses the interior-bin prefactor. For an
arbitrary array with nonzero endpoint bins, summing that density over all bins
therefore differs from the exact energy formula. Use
{py:func}`~solprop.fourier.energy_omega` for exact discrete energy. On a field grid
both endpoints lie outside the spectral collar, where its window is exactly zero, so a
windowed spectrum carries nothing there; {py:meth}`~solprop.grid.TimeGrid.validate`
refuses a field grid whose collar reaches either endpoint.

## Check a sampled pulse

The following continues the grid construction above. It builds a pulse without
propagating it, pads and crops its spectrum, and compares its energy in both
domains. `GaussianPulse.build` returns the internal Fourier convention, so the
inverse transform can be applied directly.

```python
import numpy as np

from solprop import fourier
from solprop.pulses import GaussianPulse

spectrum = GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=1e-6).build(grid)
fine = fourier.oversample(spectrum, grid.n_to, kind=grid.kind)
coarse = fourier.crop(fine, grid.n_t, kind=grid.kind)
energy_frequency = fourier.energy_omega(spectrum, grid.dt, kind=grid.kind)
energy_time = fourier.energy_t(
    fourier.inverse(spectrum, kind=grid.kind), grid.dt, kind=grid.kind
)
print(f"Pad/crop difference: {np.max(np.abs(coarse - spectrum)):.3e}")
print("Energy in frequency and time (J):", energy_frequency, energy_time)
```

Both energies are $10^{-6}$ J, up to floating-point rounding. For an actual
propagation, repeat the calculation with a wider band or time window and, where
needed, finer response sampling. Compare the observables that matter for your
experiment on common physical axes.

Continue with [input pulses](pulses.md), or return to the
[introduction](../../introduction/index.md) to use these choices in a complete
simulation. The [conventions reference](../../dev/conventions.md) records the
precise interface and internal conventions for developers.
