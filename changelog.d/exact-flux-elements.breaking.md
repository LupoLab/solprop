The thin-screen certificate of `ThinLens`, `Aperture`, `TransmissionMask` and an
`Alignment` tilt now bounds the change of the exact axial Poynting flux, wave by wave, in
place of a cone of angles. `ScreenCertificate.cone_cosine` is removed, and the defects and
the ratio are smaller for a gentle beam: 1e-6 where the cone rule gave 2.5e-4 for a 1 mm
beam and an f = 0.5 m lens. Read `ratio` instead, the defect that `model_error` bounds. A
screen that sends p-polarised light close to grazing is now refused at budgets that admitted
it: raise `model_error` if that error is acceptable, or use a weaker screen or a wider beam. `PolarisationTransform` and `Mirror` act on equal-flux
amplitudes on Cartesian and line planes, so a passive matrix never raises the energy of an
oblique wave; before, a map from s to p at 0.1 rad raised it by 1.0 %.
Two-component fields change at second order in the angle. A one-component plane keeps its
one component, and its field, through a mirror or a matrix that makes no y field of an x
one; for the full map give the plane two components, `jones=(1, 0)` in its `SpatialPulse`.
A column within 1e-6 of grazing in cos θ, where a window of a whole number of half
wavelengths puts one, carries no flux and counts whole in the certificate; `FreeSpace`
carries it forwards and backwards, subject to its ray test. Every element report gives
both planes' energies without the axial field as `component_energy_in` and
`component_energy_out` in its diagnostics (SEP 62).
