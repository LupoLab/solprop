A GPU run sizes its transforms' work area and its automatic node chunk from the memory
left after the state, the march's registers and the transverse scratch; the chunk took a
quarter of the free memory before any of them existed, and an explicit `node_budget` is
unchanged. On a Cartesian grid the transverse planes are transformed a slab at a time
where the whole batch's work area, a full state on an NVIDIA device, would pass an
eighth of what is left: the same numbers, in less memory. Free space's three-dimensional
Kerr transform, whose work area is one more state, is held only where that fits. The
backend ledger names the work area in a new row, `transform_work`, which
`fft_plan_device_growth` no longer includes, and the in-stage absorber's chunk buffers
are held only with an in-stage absorber (#991).
