solprop-native runs a transverse index profile (SEP 57) on its CPU and device builds:
the phase planes as an event of the Runge-Kutta and low-storage marches, landed on and
applied at the lattice's planes, and the obliquity remainder in every stage, on the radial,
Cartesian and line grids, matching `numpy_ref` to rounding. A taper (a power law whose
radius and contrast vary along the fibre) runs too: each plane forms its own phase from
its two numbers, and the remainder takes its interval's centre profile. Snapshots, stops
and the periodic statistics wait for a unit's boundary, and a run that fails inside a
unit writes no checkpoint there. The low-storage march on a Cartesian or line grid
refuses a response, an in-stage absorber and a profile together (three in-stage terms).
On the Cartesian and line grids beside a response, the remainder is folded into the
response's pass at the cost of one more state of memory.
