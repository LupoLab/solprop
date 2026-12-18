`SpatialFlux.whole_admittance()` is replaced by `SpatialFlux.distinct_admittance()`,
which returns the admittance of each distinct transverse column with every column's
index into it, an eighth of the array on a Cartesian grid. `rows if index is None else
rows[index]` is what `whole_admittance()` returned (#991).
