A radial free-space run takes the free-space default node budget, 1 GiB, as the
Cartesian, line and planar grids do and as the manual already stated; it took the modal
routes' 64 MiB. On 163 840 fine time samples that held 8 of 200 nodes a chunk, and every
chunk streamed the whole projection again: the 52 µm fibre's ten intervals on 200 radial
points took 25 to 36 s and now take 11.4 to 11.7 s (native, six threads, Apple M5 Max),
for 0.36 GB more peak memory. Radial results change at the level of rounding, the
projection's sums being taken over fewer chunks. `SimulationSettings.node_budget` still
sets the budget explicitly.
