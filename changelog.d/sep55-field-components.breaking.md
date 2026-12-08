A general modal run now carries only the Cartesian field components its guide's
electric field occupies. An LP guide's field is `E_x` alone, so its synthesis and
projection maps, its per-node transforms and its cubic run on one component instead of
three, a third of the record and of the per-node work. A TE sector carries two, and a
hybrid guide, or any guide with a delayed (Raman) response or a gas fill, keeps three.
`ModalTransformTables.n_components` is now 1 to 3, `modal_transform_tables` and
`path_transform_tables` take `components=`, `field_components` reports the count, and
`RegionalResponseTables.restricted` cuts a record's tensors to it. Nodes that see the
same field in the same region are merged into one with their summed weight
(`node_classes`, and `fold=` on both builders), which halves an azimuthally uniform
guide's nodes. The record's identity names both counts, so a file written before this
change does not resume (SEP 55).
