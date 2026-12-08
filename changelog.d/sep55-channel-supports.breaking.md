`GradedIndexProvider.node_rule` now certifies the channels bound at its frequency and
names them (`certified_channels`, with `tail_power_bound` holding theirs alone) instead
of refusing the rule when a later channel is not bound; it still refuses when the first
is not. `GradedIndexProvider.tail_bound` returns `nan` for a channel that is not bound.
A `ModalSample` with a channel marked not valid must hold zeros there and the identity's
row and column of the flux metric, and is refused otherwise; tracking now aligns the
channels valid in both samples instead of refusing a partial one. A guide's identity
records `cutoff`, `limits` and `supports` at their defaults too, so a file written
before this change does not resume (SEP 55).
