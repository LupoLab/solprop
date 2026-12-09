The kernel seam gains the phase planes of a transverse index profile (SEP 57):
`RunRequest.lattice` and `StepperSettings.lattice`, a `solprop.stepper.lattice.PlaneLattice`
or `None`, and `SpatialGeometry.profile`, a `solprop.translate.index_profile.IndexProfile`
or `None`. `LandingTarget` gains `PHASE_PLANE`, and `landing()` takes the next plane as
`plane=`. `FixedSchedule` gains `knots` and `FixedSchedule.from_edges`, a schedule whose
edges are given positions rather than a running sum of its steps. A backend that reads
the request whole must refuse a problem whose geometry carries a profile until it
implements one. `LowStorageRungeKutta()` without a schedule is now refused when a route
adopts the settings, rather than when they are built, so that a profile run can take its
lattice's intervals.
