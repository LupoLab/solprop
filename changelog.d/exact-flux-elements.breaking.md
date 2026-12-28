The thin-screen certificate of `ThinLens`, `Aperture`, `TransmissionMask` and an
`Alignment` tilt now bounds the change of the exact axial Poynting flux, wave by wave, in
place of a cone of angles. `ScreenCertificate.cone_cosine` is removed, and the defects and
the ratio are smaller for a gentle beam: 1e-6 where the cone rule gave 2.5e-4 for a 1 mm
beam and an f = 0.5 m lens. A screen that sends p-polarised light close to grazing is now
refused at budgets that admitted it. `PolarisationTransform` and `Mirror` act on equal-flux
amplitudes on Cartesian and line planes, so a passive matrix never raises the energy of an
oblique wave; before, a map from s to p at 0.1 rad raised it by 1.0 %.
Fields change at second order in the angle, and a one-component Cartesian plane becomes a
two-component one where the map treats s and p differently. Every element report gives both
planes' energies without the axial field as `per_component_in` and `per_component_out` in
its diagnostics (SEP 62).
