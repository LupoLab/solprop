An envelope grid built without third harmonic is oversampled by default (SEP 59):
`ffac` is 4
(`solprop.grid.ENVELOPE_FFAC`) where it was 2, and its coarse grid, which holds the
state, is cropped from a fine grid twice its size, the path `thg=True` grids already
take. A cubic response's products of the active band `[a, b]` reach `[2a - b, 2b - a]`;
with coincident grids those beyond the fine grid's ends wrapped back into the band,
creating or destroying energy wherever the spectrum filled the window (a supercontinuum
reaching both ends of its band gained energy steadily in the blue). They no longer can:
the fine period is at least `2 (b - a)` for every band (`solprop.grid.alias_free_ffac`
gives the least `ffac` for a given band, between 2 and 4). The grid is alias free for a
cubic response only: the envelope plasma source, whose rate is not a polynomial, and a
quintic term alias less than before but still alias. The state still holds the
window's bins, and usually the same grid as before: with `fft_size="auto"` the size
chooser now prices the doubled fine transform too and can round the coarse size
differently (`(400 nm, 2 um)` about 1550 nm over 1 ps takes 1728 bins instead of 1600),
so a sampled input spectrum should be built on the grid it is run on. The nonlinear
response's temporal transforms are twice as long, and so is the nonlinear
stage's working memory (its per-column scratch rows, not the state); on CUDA and HIP a
free-space envelope Kerr run no longer takes the single rank-3 transform, which needs
coincident grids, but separate transverse and temporal ones. A run's results change
where its spectrum reached the window's edges, and its nonlinear stage costs more.
`ffac=2` reproduces the earlier grids, and so does an explicit `ffac` between 2 and 4,
whose coarse grid is still the fine one (the coarse size must be a whole fraction of the
fine size, half or less, to crop). An explicit `ffac` of 4 or more without third harmonic
now crops the coarse grid from the fine one, where it used to make the state as large as
the fine grid. The coarse time axis of every grid is now taken from the fine one, every
`n_to / n_t`-th sample: the two coincide exactly for any ratio, where a crop by three
(an explicit `ffac` of 6, say) had left them an ulp apart; grids whose ratio is a power
of two are unchanged bit for bit.
