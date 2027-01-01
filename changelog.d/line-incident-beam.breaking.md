`FieldPlane.from_pulse(..., index=...)` on a `LineGrid` now meets the requested energy or
peak power per metre of y, as it does with `medium=`. Before, it normalised a round beam
over the whole x-y plane and put that beam's field at y = 0 on the line, so 1 µJ asked at a
10 µm waist read 0.0798 J/m.
`SpatialPulse.incident` takes `line=True` for such a beam. A script that scaled the energy to make up
for it must drop the factor.
