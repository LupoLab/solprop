A general modal run no longer holds its guide's E/H reference. `ModalTransformTables`
now carries the synthesis and projection maps and the node rule only, so a run's peak
memory drops by the reference's size: on a two-channel 52 µm graded-index fibre with
40 961 bins, that is about six sevenths of the record. The fields come back where they are
read. `modal_reference` builds a `ModalReference` from the guide's dense table, which
has the E and H and their `coordinate_dual()`. `GeneralModalRoute.reference()` and
`solprop.processing.modal.reference_tables` rebuild it for a run, and the latter now
returns a `ReferenceTables` (the tables with their fields) that every reconstruction
accessor takes as `tables=`. `project_transverse_field` takes a `ModalReference`.
`input_port` takes `reference=` in place of `tables=`. `channel_amplitudes` refuses a
moving guide. The record's `electric`, `magnetic`, `backward_*`, `reciprocal_gram` and
`coordinate_dual` fields, its `has_*` identity entries and the matching memory-ledger
rows are gone, and a file written before this change does not resume (SEP 55). The
fields of a general modal file written by 0.4.0 or earlier are not reconstructed either:
the reconstruction accessors refuse its record by name, and solprop 0.4.x reads it.
`InputPort` holds that `ModalReference` itself, in its internal convention and without
a copy, as `reference`; its `nodes`, `node_weights`, `electric` and `magnetic` fields are
gone. A vector-paraxial launch therefore reads the guide's E/H once instead of holding up
to five copies of it, which was the build's peak memory.
