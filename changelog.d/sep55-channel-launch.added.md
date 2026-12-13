A run on a general guide with channels present over part of the band (SEP 55) cuts a
named-channel launch to each channel's band and warns of what it removed
(`ChannelSupportWarning`), refusing a launch with nothing left. It refuses an input
(`with_input`, or a problem's initial field) that holds light where a channel is
absent, projects a coupled beam onto the channels present at each bin, and cuts its
shot-noise draw to the bands after drawing. It records the new `edge_energy` statistic,
each channel's energy in its edge band (`StatsSpec.edge_bands`, `edge_labels` and
`edge_threshold`; `solprop.modes.guide.edge_bands`, `EDGE_BAND_WIDTH`,
`EDGE_WARNING_FRACTION`), and warns once per channel with `ChannelEdgeWarning` when the
band holds more than 1e-3 of a plane's energy.
