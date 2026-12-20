The native crystal route's stage input and finish (and their absorbing forms and the
low-storage pass) run on the CPU build in tiles of transverse nodes and frequency bins
over the live bins, with vectorised propagators, skipping runs of bins outside the sample
mask, reusing the step's propagator between stages and taking the finish's propagator as
the conjugate of the input's on lossless dispersion. Results agree with the earlier kernels
within a few ulp a sample; the low-storage march's reductions now depend on the thread
count within the documented rounding allowance.
