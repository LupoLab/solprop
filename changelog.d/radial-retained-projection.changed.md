A radial free-space field run on the native backend projects each node's polarisation on
the spectrum's retained bins, as its synthesis already did: each node's response is
transformed forward and only its retained bins are projected onto the modes, in place
of projecting every fine time sample and then transforming the modes. The 52 µm fibre's
ten intervals on 200 radial points took 11.6 s and now take 9.3 s (native, six threads,
Apple M5 Max), the projection with its transforms 5.4 → 3.1 s, and peak memory fell by
0.1 GB, the modes' fine time rows no longer being held. Radial field results change at
the level of rounding. A field plasma, whose currents already projected after cropping,
and an embedded rule's coarse projection keep their paths.
