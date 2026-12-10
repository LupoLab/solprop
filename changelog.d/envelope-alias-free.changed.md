An envelope grid built without third harmonic is oversampled by default: `ffac` is 4
(`solprop.grid.ENVELOPE_FFAC`) where it was 2, and its coarse grid, which holds the
state, is cropped from a fine grid twice its size, the path `thg=True` grids already
take. A cubic response's products of the active band `[a, b]` reach `[2a - b, 2b - a]`;
with coincident grids those beyond the fine grid's ends wrapped back into the band,
creating or destroying energy wherever the spectrum filled the window (a supercontinuum
reaching both ends of its band gained energy steadily in the blue). They no longer can:
the fine period is at least `2 (b - a)` for every band (`solprop.grid.alias_free_ffac`
gives the least `ffac` for a given band, between 2 and 4). The state still holds the
window's bins, and usually the same grid as before: with `fft_size="auto"` the size
chooser now prices the doubled fine transform too and can round the coarse size
differently (`(400 nm, 2 um)` about 1550 nm over 1 ps takes 1728 bins instead of 1600),
so a sampled input spectrum should be built on the grid it is run on. The nonlinear
response's temporal transforms are twice as long; a run's results change where its
spectrum reached the window's edges, and its nonlinear stage costs more. `ffac=2`
reproduces the earlier grids.
