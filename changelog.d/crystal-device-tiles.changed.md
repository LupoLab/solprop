The native crystal route on a GPU build moves its stage input, finish and low-storage
input between the state and the plane-major scratch in tiles held in team scratch, over
the live bins only, and adds each stage into the step's solution and error as it writes
it instead of in a pass of its own. Results agree within their rounding budgets.
