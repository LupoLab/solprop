`solprop.coupling.to_cartesian` puts a radial `FieldPlane` on a Cartesian `FreeGrid`, so
that a beam from a radial run can go on into a stage that needs two transverse dimensions.
It sums each Cartesian column with the radial grid's own Hankel quadrature, without
interpolation or renormalisation, and returns a `CartesianReport` with the energy on both
sides and the shares outside the window and beyond the band, in total and per frequency.
It refuses shares above `tolerance` (default 1e-4), and, whatever the tolerance, a field
with more than 1e-4 of its content in the last tenth of the radial grid's own band, whose
remedy is a radial run with more nodes. That limit is on the total: a weak colour can be
unresolved within it, which `CartesianReport.edge_spectrum` shows, so look at the seed's own
colours (SEP 62 section 4.8).
