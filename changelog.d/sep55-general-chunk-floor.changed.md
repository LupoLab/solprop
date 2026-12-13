A general modal run under the default node budget now holds at least 16 nodes in each
chunk (`GENERAL_MIN_NODE_CHUNK`). On a long window the 64 MiB budget admitted only a few
nodes, and a chunk's batched transforms then left most threads waiting: the
two-channel 52 µm graded-index fibre on 40 961 bins steps 2.5 times faster at 16
threads. An explicit `node_budget` is still authoritative (SEP 55).
