A free-space run's nonlinear source is switched off smoothly beyond a nonlinear
aperture, 45° in the medium by default: a propagating column with
`Re k_z < a = cos(aperture) sqrt(Re k²)` has its prefactor `-i ω²/(2 ε0 c² Re k_z)` multiplied by
the smooth step `x²(3 − 2x)`, `x = Re k_z / a`, which is one with zero slope at the edge
and zero at grazing incidence, so no column's source exceeds `9/(8 cos(aperture))` (1.59)
times the axial one. On a fine radial or Cartesian grid the exact `1/Re k_z` gave columns
just inside the propagating cone a Kerr rate hundreds of times the axial one, and a strong
field on a fixed schedule (a transverse index profile's lattice, `LowStorageRungeKutta()`)
diverged, its energy rising, the finer the grid the sooner; a source capped at four
times the axial rate beyond 60° still let a wide-band continuous wave in a graded-index
fibre build up content near grazing incidence, where an aperture of 45° or less did not. Columns inside the aperture are unchanged bit for bit; a
run whose columns all lie within 45° of the axis gives the same result as before.
`SimulationSettings(nonlinear_aperture=...)` sets the angle in rad; a spatial run records
it in its configuration at its default too, so a checkpoint of the exact prefactor does
not resume under the aperture; `math.pi / 2` restores the exact prefactor.
`SpatialDispersion.prefactor` applies the same aperture as the propagated operator. The separable
operator gains an `aperture` vector (`SeparableOperator.aperture`, the native problem's
`Spatial.aperture`).
