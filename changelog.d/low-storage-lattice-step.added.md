`LowStorageRungeKutta()` on a transverse index profile logs a warning at translation
when it takes one step for each interval of the lattice and the run has a nonlinear
response: the interval is chosen for the guide's linear propagation, not calibrated as a
step for the field, and the march has no error estimate, so its fourth-order error in
the nonlinear term shows as a slow gain of energy (#1004; SEP 59 section 4.4). The
warning names the interval
and the `dz_max` that takes two steps an interval with the planes unchanged; a run given
a shorter `dz_max` or its own schedule, a linear run, and `RungeKutta()`, a profile run's
default, are not warned.
