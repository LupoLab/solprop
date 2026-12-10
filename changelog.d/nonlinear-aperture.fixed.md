A free-space run's nonlinear prefactor `-i ω²/(2 ε0 c² Re k_z)` is bounded beyond a
nonlinear aperture, 60° in the medium by default: a propagating column with
`Re k_z < a = cos(aperture) Re k` divides by `(Re k_z² + a²)/(2a)`, so no column's
source exceeds `2/cos(aperture)` (four) times the axial one. On a fine radial or
Cartesian grid the exact `1/Re k_z` gave columns just inside the propagating cone a Kerr
rate hundreds of times the axial one, and a strong field on a fixed schedule (a
transverse index profile's lattice, `LowStorageRungeKutta()`) diverged, its energy
rising, the finer the grid the sooner. Columns inside the aperture are unchanged bit for
bit; a run whose columns all lie within 60° of the axis gives the same result as before.
`SimulationSettings(nonlinear_aperture=...)` sets the angle in rad; a spatial run records
it in its configuration at its default too, so a checkpoint of the exact prefactor does
not resume under the bound; `math.pi / 2` restores the exact prefactor. The separable
operator gains an `aperture` vector (`SeparableOperator.aperture`, the native problem's
`Spatial.aperture`).
