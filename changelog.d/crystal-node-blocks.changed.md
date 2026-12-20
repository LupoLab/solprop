The native crystal route on a CPU build runs its node pass, in-stage absorber term and
mask diagnostic in per-thread blocks of nodes sized to the core's L2 cache, each block
taken through every stage on its own thread, and packs and crops the plane-major scratch
a contiguous run of nodes at a time: less buffer memory and fewer passes over it, with
results unchanged within their rounding budgets. A `node_chunk` too small for every
thread's block runs the chunked pass at that chunk.
