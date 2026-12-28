`FieldPlane.from_pulse(..., index=...)` on a `LineGrid` now meets the requested energy or
peak power per metre of y, as it does with `medium=`. Before, it normalised the beam over a
two-dimensional plane and kept its cut, so 1 µJ asked at a 10 µm waist read 0.0798 J/m.
`SpatialPulse.incident` takes `line=True` for such a beam.
