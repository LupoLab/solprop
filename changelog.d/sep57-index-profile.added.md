The radial, Cartesian and line free-space routes take a weak transverse index profile
(SEP 57): `SpatialMedium(..., profile=)` with a `PowerLawProfile` (a graded-index fibre,
or a graded slab on a `LineGrid`) or a `SeparableProfile`, from the new module
`solprop.transverse_profile`. The profile enters through its local wavenumber, applied
as phase multiplications on a lattice of planes along z (Chin and Chen's algorithm 4A,
gradient-corrected), and a small obliquity remainder carried in the stages, so every mode
the grid resolves propagates, bound or not, and any launch the grid resolves can be made.
`SimulationSettings(index_planes=)` sets the planes' spacing; by default it is a fortieth
of the guide's shortest ray period. A run with a profile steps with `RungeKutta()` by
default on every grid (the new `"radial guide"` and `"free guide"` rows of the defaults
table), refuses `Multistep()`, `interpolate_planes` and `step_planes`, and gives
`LowStorageRungeKutta()` the lattice's intervals as its schedule when none is given.
Both backends run it on the CPU. A recipe may give `index_planes`; recipe format 1 holds no
profile, so a run with one is built in Python. A line grid takes a power law centred on
y = 0 only, and a separable profile's section there.
