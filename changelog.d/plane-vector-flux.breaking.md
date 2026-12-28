The energy of a spatial `FieldPlane`, and every energy a `solprop.coupling.transport`
report gives, is now the exact axial Poynting flux, the axial field component included. It
rises at second order in the beam's angles: by 1.6e-6 for a 100 µm waist at 800 nm, 1.6e-4
for 10 µm and 1 % for a p-polarised beam tilted by 0.1 rad. `FieldPlane.component_energy()`
gives the previous reading, which a run's `stats/energy` keeps. `FieldPlane.from_pulse`
rescales each frequency so that the exact energy is the one requested, so its samples
change slightly. The `source metric` item of `solprop.coupling.couple` now compares the
common measure with this net flux, in which s- and p-polarised light err in opposite
directions, so a coupling near its budget can change verdict either way. At
`model_error=0.05`, whose limit for the item is 0.63 %, a beam with 2.2 % of its light at
45° in equal s and p parts now passes (0.13 %, before 0.65 %), and one with 1 % of its
light p-polarised at 60° is now refused (1.0 %, before 0.5 %).
`PlaneMetric("admittance", ...)` now needs the transverse grid as `space=`; plane files
written before still load (SEP 62).
