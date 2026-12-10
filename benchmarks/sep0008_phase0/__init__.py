# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The three one-off measurements of SEP 8 Phase 0 (section 11, *Measures*).

- :mod:`.longitudinal_feedback`: the phase the forward model omits, against the slab
  reference (section 4.6, Q3).
- :mod:`.eigen_rate`: the batched eigenproblem rate of ``forward_branches`` (6.8).
- :mod:`.carrier_lattice`: the error of an incommensurate carrier on the existing
  envelope route with the third-harmonic Kerr term (section 4.9, Q4).

Each writes one HDF5 file per run into a directory given on its command line and
prints its tables. They are measurements, not tests: nothing here asserts a bound.
Written by Claude (Opus 5.5) for SEP 8 Phase 0, Task 12.
"""
