`PlaneGeometry.held`, a pair of lengths in metres along the plane's own axes, says that a
plane's window sits displaced from the path's axis, and the beam in it with it, so that a
beam can be moved by more than the window allows. `transport` carries it, a `Mirror` images it, and a plane file
keeps it: a file written before has none, and a plane that holds a shift is written with
schema 2, which earlier releases refuse. `PlaneGeometry.oriented_as` compares it. `couple`
moves a Cartesian or line field by the shift into the port's window, so a displaced beam
couples alike whether the plane holds its displacement or shows it, warns
(`OffAxisWarning`) where such a beam lies off a guide's axis, and refuses a shift held by
a radial or modal plane. `CouplingReport` gains `offset` and `radius`, the beam's distance
from the port's axis and its rms radius, and prints them; the report is part of the record of
a run made with `from_waveguide(incident=...)`, so such a run saved before does not resume
(SEP 62 sections 4.7 and 4.8). An element of your own can move the plane on by reporting
`axial_advance` in its diagnostics.
