On an NVIDIA GA10x device (compute capability 8.6, such as the A40), the native backend
now transforms every large batch of even-length real rows as half-length complex rows
through one batched complex transform, instead of cuFFT's real transforms, which are
slower there; every route's real-row transforms take it, and results agree to rounding.
