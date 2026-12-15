Building a Cartesian `SpatialPulse` launch takes about 1.8 times the field's memory on
the host, where it took about four times. Its normalising sum is now formed block by
block, so a launch differs from an earlier version's at the level of rounding (#991).
