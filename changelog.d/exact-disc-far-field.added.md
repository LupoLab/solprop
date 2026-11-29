Far-field aperture statistics can reduce the nonlinear part of the field and integrate
their holes exactly (SEP 53, #938): `ApertureSet(field="nonlinear")` makes
`aperture_spectrum` and `aperture_on_axis_spectrum` reduce the state less the launch
field carried by the run's linear flow, and `profile="exact"` integrates a circular hole
over the grid's spectrum to rounding for a field of compact support, through the new
`solprop.spatial.exact_disc_weights`, on `numpy_ref` and the native backend, CPU and
device. A recorded `ApertureSet` now carries its `field`.
