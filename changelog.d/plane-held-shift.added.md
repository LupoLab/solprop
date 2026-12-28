`PlaneGeometry.held`, a pair of lengths in metres along the plane's own axes, says that a
plane's window sits displaced from the path's axis, and the beam in it with it, so that a
beam can be moved by more than the window allows. `transport` carries it, a `Mirror` images it, and a plane file
keeps it: a file written before has none, and a plane that holds a shift is written with
schema 2, which earlier releases refuse. `PlaneGeometry.oriented_as` compares it, and
`couple` refuses a plane that holds a shift by name. An element of your own can move the
plane on by reporting `axial_advance` in its diagnostics (SEP 62 section 4.7).
