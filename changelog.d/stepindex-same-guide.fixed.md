Fixed a runtime type-check failure when comparing step-index fibre modes with NumPy
scalar refractive indices. `StepIndexMode.same_guide()` now returns a Python boolean
for these inputs (#945).
