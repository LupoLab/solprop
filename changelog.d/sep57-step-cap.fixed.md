A run with a transverse index profile (SEP 57) caps its step where the remainder stays
inside the march's stability margin, so a profile with no finite ray period (a constant
offset), whose lattice is one unit an interval, runs with the default settings instead
of being refused; and `LowStorageRungeKutta()` without a schedule cuts each of the
lattice's intervals into equal steps under `dz_max`, keeping every phase plane an edge,
instead of refusing a cap shorter than the interval. The `"modified"` noise model is
refused beside a profile: its retained draw is advanced by the uniform medium's
operator alone.
