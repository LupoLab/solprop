The native crystal route's node pass and in-stage absorber term transform, pack and crop
only the frequency planes that some transverse column admits (the run of bins the sample
mask spans), and so does the split step's write-back and forward transform when no
absorbed-energy account is held (the account reads the volumes off the mask), leaving
results unchanged within their rounding budgets.
