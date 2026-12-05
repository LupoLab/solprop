A TDSE run's provider worker now runs on every CPU the process may use when OpenMP binding
is on (`OMP_PROC_BIND`, or `OMP_PLACES` alone). It inherited the affinity of the thread that
started it, which the OpenMP runtime had bound to one place, so all its threads shared one
core: a propagation call on a 16-core host ran on one core without a warning (#970).
