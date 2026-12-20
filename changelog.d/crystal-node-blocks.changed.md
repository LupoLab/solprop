The native crystal route on a CPU build runs its node pass, in-stage absorber term and
mask diagnostic in per-thread blocks of nodes sized to the core's L2 cache, each block
taken through every stage on its own thread, and packs and crops the plane-major scratch
a contiguous run of nodes at a time: less buffer memory and fewer passes over it, with
results unchanged within their rounding budgets. The blocks shrink to fit the node chunk;
a problem with fewer nodes than threads, or a chunk smaller than the threads, keeps the
chunked pass. The blocks are decided once from the problem's extents, the process's
thread count and the cache, and the driver's memory check counts the node buffers
the pass will hold.
The node blocks plan one transform pair, shared by a short last block and the absorber
term, and the forward transverse transform over every frequency plane (made only when
the mask leaves a plane dead) is no longer measured, which shortens the backend's
construction.
