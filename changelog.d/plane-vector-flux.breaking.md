The energy of a spatial `FieldPlane`, and every energy a `solprop.coupling.transport`
report gives, is now the exact axial Poynting flux, the axial field component included. It
rises at second order in the beam's angles: by 1.6e-6 for a 100 µm waist at 800 nm, 1.6e-4
for 10 µm and 1 % for a p-polarised beam tilted by 0.1 rad. `FieldPlane.component_energy()`
gives the previous reading, which a run's `stats/energy` keeps. `FieldPlane.from_pulse`
rescales each frequency so that the exact energy is the one requested, so its samples
change slightly. `PlaneMetric("admittance", ...)` now needs the transverse grid as
`space=`; plane files written before still load (SEP 62).
