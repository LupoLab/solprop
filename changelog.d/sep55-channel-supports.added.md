A general modal guide can carry each channel over only the part of the band where its
provider certifies it (SEP 55). `ModalGuide.from_provider` and `ModalGuide.on_grid` take
`cutoff="drop"` (the default) or `"refuse"`, and `limits=`, a mapping from a channel's
label to a frequency in rad/s that raises its limit. A provider that can report a
partial set is a `PartialModalProvider`; `GradedIndexProvider.solve_partial` ends the
valid block at the first channel below cutoff or above the tail floor, where `solve`
still refuses it. A table interpolates each channel over its own knots
(`DenseModalTable.supports`, `limits` and `channel_valid`, `channel_supports`,
`raised_supports`), each channel reports its band as `ProviderChannelMode.support`, and
a guide that drops a channel warns when it is built (`ChannelSupportWarning`) and
reports each limit with its tail fraction and the Gram defect above it
(`ChannelLimit`, in `ModalSampling.limit_report` and the printed guide). `masked_sample`
makes channels of a sample absent. Recipes take `cutoff` and `limits` on
`ModalGuide.on_grid`. A run on a guide with a partial channel is not yet supported:
the general modal route takes per-channel supports in a later phase.
