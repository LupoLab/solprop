The native backend's low-storage march (`LowStorageRungeKutta()`) forms the stiffness
indicator `h rho = 2 ||F3 - F2|| / ||F2 - g1||` (SEP 24 section 6.3) on the radial,
mode-set and general modal routes, and logs the reference's warning (once a session),
when a replayed step passes RK4's stability interval: a strong nonlinear rate, plasma
loss or an in-stage collar near the step's limit, which makes a fixed schedule diverge.
It is formed in the register passes the step already makes, from the stage register C
those routes hold, and reduced beside the step's norm. The Cartesian and line routes,
which elide C, and the planar route form none and stay silent. The warning's text, on
both backends, now names a strong nonlinear rate among its causes.
