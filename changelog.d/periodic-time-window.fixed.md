A time grid built with `collar_fraction=0` is a periodic window: its window is one on
every coarse and fine sample (`TimeGrid.periodic`). Before, the zero-width collar sat at
the ends of the realised window, so the default absorber damped the slack the
transform's rounding adds beyond the request (a continuous wave lost about a tenth of its
energy in a few millimetres), and with no slack the window was zero at the first sample,
which the nonlinear stage multiplies in at every step. On a periodic grid the default
absorbers are spectral only, `absorber(grid)` refuses a temporal collar by name, the
boundary check reads no temporal guards (a continuous wave fills them by design, and the
launch was refused), and `warn_walkoff` returns without a warning. The delayed Raman
response wraps around a periodic window: its kernel is kept whole but for its last four
fine samples (`translate.raman.PERIODIC_TAPER_SAMPLES`) and repeated in the doubled
transform's padding, so the convolution is circular and the response at the window's
start sees the light at its end, one period earlier (a linear convolution started it
from rest every step, and a continuous wave through Kerr and Raman shed 1.4e-3 of its
energy from its one bin per metre). A general modal guide's tensor Raman response
wraps the same way. The wrap keeps one period of the kernel, which is exact only for a
kernel that has decayed within the window, so a Raman term that still has more than
`translate.raman.WINDOW_RESIDUAL_TOLERANCE` of its amplitude over the window's last tenth, such as
a molecular gas's rotational coherence on a short window, is refused at translation by
name, with the window that would hold it; a collared window is unchanged. A field or envelope plasma response refuses a periodic grid: its
free-electron density integrates from the window's start and has no periodic form. A
TDSE response refuses a periodic grid, whose atom
the absent temporal collar would never switch on. A saved periodic grid is rebuilt from
its record exactly.
