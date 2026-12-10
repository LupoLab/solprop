# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Second-order nonlinear optics of plane waves in birefringent crystals (SEP 8).

The kernel-independent physics of a χ⁽²⁾ crystal: its nonlinear tensor, medium and
orientation, the forward branches of its linear eigenproblem, their gauge, and the
phase matching between them. Every refusal raises
:class:`~solprop.exceptions.CrystalError`.

- **The tensor**: :mod:`~solprop.crystal.tensor`, the contracted and full forms of
  ``d``, its rotation between frames and its departure from full symmetry.
- **The medium**: :mod:`~solprop.crystal.medium`, :class:`CrystalMedium` (principal
  permittivities, tensor and its provenance, validated once) and
  :class:`CrystalOrientation` (the rotation from the principal frame to the
  laboratory).
- **The branches**: :mod:`~solprop.crystal.branches`, the Berreman matrices
  :func:`berreman_matrices` of a sample, the flux form :data:`FLUX_FORM`, the
  forward branches :func:`forward_branches` (:class:`ForwardBranches`, the roots
  and the equal-flux field map) and the :func:`source_map`.
- **The gauge**: :mod:`~solprop.crystal.gauge`, the :func:`optic_axes` of a
  principal permittivity and :func:`check_no_degeneracy`, which refuses a band and
  cone of wave normals in which the two forward branches coincide.
- **The memory**: :mod:`~solprop.crystal.memory`, :func:`crystal_memory`, the bytes
  of each allocation of a run (:class:`CrystalMemory`), by section 6.8's arithmetic.

The polarisations the tensor drives are in :mod:`solprop.nonlinear.quadratic`.
"""

from solprop.crystal.branches import (
    FLUX_FORM,
    ForwardBranches,
    berreman_matrices,
    forward_branches,
    source_map,
)
from solprop.crystal.gauge import check_no_degeneracy, optic_axes
from solprop.crystal.medium import CrystalMedium, CrystalOrientation
from solprop.crystal.memory import CrystalMemory, crystal_memory
from solprop.crystal.tensor import (
    contract,
    expand_contracted,
    kleinman_defect,
    rotate_tensor,
    symmetric_part,
)

__all__ = [
    "FLUX_FORM",
    "CrystalMedium",
    "CrystalMemory",
    "CrystalOrientation",
    "ForwardBranches",
    "berreman_matrices",
    "check_no_degeneracy",
    "contract",
    "crystal_memory",
    "expand_contracted",
    "forward_branches",
    "kleinman_defect",
    "optic_axes",
    "rotate_tensor",
    "source_map",
    "symmetric_part",
]
