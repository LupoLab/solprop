# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Second-order nonlinear optics of plane waves in birefringent crystals (SEP 8).

The kernel-independent physics of a χ⁽²⁾ crystal: its nonlinear tensor, medium and
orientation, the forward branches of its linear eigenproblem, their gauge, and the
phase matching between them. Every refusal of a malformed value, or of a structure
the plane-wave model cannot represent, raises
:class:`~solprop.exceptions.CrystalError`; an argument of another type altogether (an
object that is not a medium, an orientation or a table of branches) may raise
``TypeError`` or ``AttributeError`` instead.

- **The tensor**: :mod:`~solprop.crystal.tensor`, the contracted and full forms of
  ``d``, its rotation between frames and its departure from full symmetry.
- **The medium**: :mod:`~solprop.crystal.medium`,
  :class:`~solprop.crystal.medium.CrystalMedium` (principal permittivities, tensor and
  its provenance, validated once; a uniaxial crystal is stated by
  :meth:`~solprop.crystal.medium.CrystalMedium.uniaxial`) and
  :class:`~solprop.crystal.medium.CrystalOrientation` (the rotation from the principal
  frame to the laboratory), with
  :func:`~solprop.crystal.medium.laboratory_permittivity`, the laboratory
  permittivity of given principal values.
- **The branches**: :mod:`~solprop.crystal.branches`, the Berreman matrices
  :func:`~solprop.crystal.branches.berreman_matrices` of a sample, the flux form
  :data:`~solprop.crystal.branches.FLUX_FORM`, the forward branches
  :func:`~solprop.crystal.branches.forward_branches`
  (:class:`~solprop.crystal.branches.ForwardBranches`, the roots and the equal-flux
  field map) and the :func:`~solprop.crystal.branches.source_map`; the sample mask
  :func:`~solprop.crystal.branches.masked_branches`
  (:class:`~solprop.crystal.branches.MaskedBranches`, the branches on the mask and the
  reason of every sample off it: :data:`~solprop.crystal.branches.BRANCH_ADMITTED`,
  :data:`~solprop.crystal.branches.BRANCH_EVANESCENT`,
  :data:`~solprop.crystal.branches.BRANCH_BELOW_CUTOFF`,
  :data:`~solprop.crystal.branches.BRANCH_CROWDED`).
- **The magnetic field**: :mod:`~solprop.crystal.poynting`, the magnetic field map
  :func:`~solprop.crystal.poynting.magnetic_map` of the branches, formed from their
  electric fields and axial wavenumbers where it is needed and never tabulated, and
  the cycle-averaged axial Poynting flux
  :func:`~solprop.crystal.poynting.axial_flux_density` (sections 4.3 and 6.5).
- **The gauge**: :mod:`~solprop.crystal.gauge`, the
  :func:`~solprop.crystal.gauge.optic_axes` of a principal permittivity and
  :func:`~solprop.crystal.gauge.check_no_degeneracy`, which refuses a band and cone of
  wave normals in which the two forward branches coincide; the order and sign rule
  :data:`~solprop.crystal.gauge.GAUGE_RULE`, which signs the anchor's fields by
  :func:`~solprop.crystal.gauge.anchor_signs` and every sample's by
  :func:`~solprop.crystal.gauge.apply_gauge`.
- **The labels**: :mod:`~solprop.crystal.labels`, names of the two forward branches
  that follow their polarisation (:data:`~solprop.crystal.labels.BranchLabel`):
  :func:`~solprop.crystal.labels.label_rule` fixes the direction they are told apart
  by (:class:`~solprop.crystal.labels.LabelRule`), and
  :func:`~solprop.crystal.labels.root_of_label` the root index of a labelled branch
  at each sample (sections 5.4 and 6.3 part 2).
- **The launch**: :mod:`~solprop.crystal.launch`,
  :class:`~solprop.crystal.launch.CrystalLaunch`, the light launched into a crystal:
  beams on named branches or as laboratory ``x``/``y`` fields, each requesting an
  energy (section 5.2); beams from outside an entrance face
  (:class:`~solprop.crystal.launch.ExternalBeam`), sampled fields inside the
  crystal (:class:`~solprop.crystal.launch.SampledLaunch`) and field planes of an
  earlier stage (:class:`~solprop.crystal.launch.PlaneLaunch`; SEP 62 sections 5.2 and
  5.3); its realisation on a run's grid is
  :func:`solprop.translate.crystal_launch.crystal_launch_state`.
- **The face**: :mod:`~solprop.crystal.face`, a plane face between an isotropic medium
  and a crystal (SEP 62): :class:`~solprop.crystal.face.Face`, the medium outside it and
  its model (:data:`~solprop.crystal.face.FaceModel`), and the module's 2 x 2 maps
  between the equal-flux amplitudes on its two sides.
- **The plate**: :mod:`~solprop.crystal.plate`, a linear plate of a crystal or an
  isotropic medium between two such faces, tilted or not, per plane wave (SEP 62 section
  4.7): :class:`~solprop.crystal.plate.PlateSolver` gives its Jones matrix and each
  mode's phase, delay and displacement, and
  :func:`~solprop.crystal.plate.reference_branch` the mode that light polarised along x
  or y takes; :mod:`~solprop.crystal.uniaxial`, the forward branches of a uniaxial
  crystal in closed form.
- **The memory**: :mod:`~solprop.crystal.memory`,
  :func:`~solprop.crystal.memory.crystal_memory`, the bytes of each allocation of a run
  (:class:`~solprop.crystal.memory.CrystalMemory`), by section 6.8's arithmetic, and
  :func:`~solprop.crystal.memory.construction_memory`, the lower bound on what a run
  holds at one time that construction checks against the machine's memory limit
  (:class:`~solprop.crystal.memory.ConstructionMemory`).
- **The analytic limits**: :mod:`~solprop.crystal.limits`, the plane-wave references of
  section 4.11: the coupled-wave equations
  :func:`~solprop.crystal.limits.coupled_wave_derivative` and
  :func:`~solprop.crystal.limits.shg_derivative`, the sinc^2 law
  :func:`~solprop.crystal.limits.shg_undepleted_intensity`, the parametric gain
  :func:`~solprop.crystal.limits.opa_gain_coefficient`, the cascaded phase
  :func:`~solprop.crystal.limits.cascading_phase_rate` and the general
  :func:`~solprop.crystal.limits.branch_coupling`; and of section 4.10's isotropic Kerr
  term, the Kerr index of a branch :func:`~solprop.crystal.limits.kerr_index`, its
  transverse value :func:`~solprop.crystal.limits.kerr_index_transverse`, the
  self-phase rate :func:`~solprop.crystal.limits.kerr_phase_rate` and the cross-phase
  rate :func:`~solprop.crystal.limits.kerr_cross_phase_rate`.
- **The phase matching**: :mod:`~solprop.crystal.phase_matching`,
  :func:`~solprop.crystal.phase_matching.crystal_phase_matching`, the angles at which a
  collinear three-wave process is phase matched
  (:class:`~solprop.crystal.phase_matching.PhaseMatch`), tangential zeros and near
  misses included, for waves named by root order or by label, with walk-off, group
  delays, angular sensitivity and curvature; its tolerance follows from the crystal
  length (sections 4.7 and 5.4).
- **The omitted feedback**: :mod:`~solprop.crystal.feedback`,
  :func:`~solprop.crystal.feedback.longitudinal_feedback_index`, the nonlinear index
  equivalent to the ``2 omega`` self-phase the forward model omits, per branch at
  normal incidence: the longitudinal feedback plus the backward-harmonic cascade, each
  part given (:class:`~solprop.crystal.feedback.FeedbackIndex`; sections 4.6 and 5.6).
- **The thresholds and the frame**: :mod:`~solprop.crystal.thresholds`,
  :class:`~solprop.crystal.thresholds.CrystalThresholds`, every threshold of SEP 8
  Appendix E a run's translation uses, each stated by the caller, with the keywords
  of the functions above as typed dictionaries
  (:class:`~solprop.crystal.thresholds.MaskedKeywords`,
  :class:`~solprop.crystal.thresholds.GaugeKeywords`,
  :class:`~solprop.crystal.thresholds.DegeneracyKeywords`); and
  :mod:`~solprop.crystal.frame`,
  :class:`~solprop.crystal.frame.CrystalFrame`, the reference of the moving frame (a
  branch at a wavelength or a group delay), whose group delay per length
  :func:`~solprop.crystal.frame.frame_group_delay` returns (section 4.8).

The polarisations the tensor drives are in :mod:`solprop.nonlinear.quadratic`.
"""

from solprop.crystal.branches import (
    BRANCH_ADMITTED,
    BRANCH_BELOW_CUTOFF,
    BRANCH_CROWDED,
    BRANCH_EVANESCENT,
    FLUX_FORM,
    ForwardBranches,
    MaskedBranches,
    berreman_matrices,
    forward_branches,
    masked_branches,
    source_map,
)
from solprop.crystal.face import Face, FaceModel
from solprop.crystal.feedback import FeedbackIndex, longitudinal_feedback_index
from solprop.crystal.frame import CrystalFrame, frame_group_delay
from solprop.crystal.gauge import (
    GAUGE_RULE,
    anchor_signs,
    apply_gauge,
    check_no_degeneracy,
    optic_axes,
)
from solprop.crystal.labels import BranchLabel, LabelRule, label_rule, root_of_label
from solprop.crystal.launch import (
    CrystalLaunch,
    ExternalBeam,
    PlaneLaunch,
    SampledLaunch,
)
from solprop.crystal.limits import (
    branch_coupling,
    cascading_phase_rate,
    coupled_wave_derivative,
    kerr_cross_phase_rate,
    kerr_index,
    kerr_index_transverse,
    kerr_phase_rate,
    opa_gain_coefficient,
    shg_derivative,
    shg_undepleted_intensity,
)
from solprop.crystal.medium import (
    CrystalMedium,
    CrystalOrientation,
    laboratory_permittivity,
)
from solprop.crystal.memory import (
    ConstructionMemory,
    CrystalMemory,
    construction_memory,
    crystal_memory,
)
from solprop.crystal.phase_matching import PhaseMatch, crystal_phase_matching
from solprop.crystal.poynting import axial_flux_density, magnetic_map
from solprop.crystal.tensor import (
    contract,
    expand_contracted,
    kleinman_defect,
    rotate_tensor,
    symmetric_part,
)
from solprop.crystal.thresholds import (
    CrystalThresholds,
    DegeneracyKeywords,
    GaugeKeywords,
    MaskedKeywords,
)

__all__ = [
    "BRANCH_ADMITTED",
    "BRANCH_BELOW_CUTOFF",
    "BRANCH_CROWDED",
    "BRANCH_EVANESCENT",
    "FLUX_FORM",
    "GAUGE_RULE",
    "BranchLabel",
    "ConstructionMemory",
    "CrystalFrame",
    "CrystalLaunch",
    "CrystalMedium",
    "CrystalMemory",
    "CrystalOrientation",
    "CrystalThresholds",
    "DegeneracyKeywords",
    "ExternalBeam",
    "Face",
    "FaceModel",
    "FeedbackIndex",
    "ForwardBranches",
    "GaugeKeywords",
    "LabelRule",
    "MaskedBranches",
    "MaskedKeywords",
    "PhaseMatch",
    "PlaneLaunch",
    "SampledLaunch",
    "anchor_signs",
    "apply_gauge",
    "axial_flux_density",
    "berreman_matrices",
    "branch_coupling",
    "cascading_phase_rate",
    "check_no_degeneracy",
    "construction_memory",
    "contract",
    "coupled_wave_derivative",
    "crystal_memory",
    "crystal_phase_matching",
    "expand_contracted",
    "forward_branches",
    "frame_group_delay",
    "kerr_cross_phase_rate",
    "kerr_index",
    "kerr_index_transverse",
    "kerr_phase_rate",
    "kleinman_defect",
    "label_rule",
    "laboratory_permittivity",
    "longitudinal_feedback_index",
    "magnetic_map",
    "masked_branches",
    "opa_gain_coefficient",
    "optic_axes",
    "root_of_label",
    "rotate_tensor",
    "shg_derivative",
    "shg_undepleted_intensity",
    "source_map",
    "symmetric_part",
]
