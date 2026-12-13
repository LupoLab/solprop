A general modal run now propagates a guide whose channels cover different parts of the
band (SEP 55). `GeneralRoute` carries a new leaf, `channel_mask`, a Boolean
`(n_modes, n_omega)` array holding each channel's bins: the active band from its limit
up, given by the new `solprop.linear.channel_band`. On this route it replaces the active
mask in the in-stage absorber term and in the hard mask of every march, under both
absorber schemes, and the operator, the prefactor and the maps are zero outside it. A
guide whose channels all cover the band has the active mask in every row and runs as
before. Both backends run it: solprop-native reads the mask at the same sites, per
column, and evaluates the new `edge_energy` statistic.
`ProviderChannelMode` gains `limit` (`None` for a channel with the guide's whole band)
and `collar`; `ModalGuide.from_provider` and `ModalGuide.on_grid` take
`cutoff_collar`, the relative width of an absorbing window above each channel's limit
(`DEFAULT_CUTOFF_COLLAR`, none), which `solprop.boundaries.channel_collar_rate` turns
into a rate. A guide's identity records `cutoff_collar`, so a file written before this
change does not resume. Recipes take `cutoff_collar` on `ModalGuide.on_grid`.
