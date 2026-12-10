A time grid built with `collar_fraction=0` is a periodic window: its window is one on
every coarse and fine sample (`TimeGrid.periodic`). Before, the zero-width collar sat at
the ends of the realised window, so the default absorber damped the slack the
transform's rounding adds beyond the request (a continuous wave lost about a tenth of its
energy in a few millimetres), and with no slack the window was zero at the first sample,
which the nonlinear stage multiplies in at every step. On a periodic grid the default
absorbers are spectral only, `absorber(grid)` refuses a temporal collar by name, the
boundary check reads no temporal guards (a continuous wave fills them by design, and the
launch was refused), and `warn_walkoff` returns without a warning.
