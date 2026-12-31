# Radial nodes for expensive responses

This chapter is for single-mode capillary runs where the nonlinear response is so
expensive that the number of transverse nodes sets the cost, such as the optional
[TDSE response](../media/tdse.md) and any all-electron atomic model after it. Each node
is one atom per call. The chapter says why the radial integral of one HE₁₁ mode is an
integral over the *field scale*, what
the effective-area (mode-averaged) model is in those terms and what it gets wrong for
ionisation, how the field-scale rules compare with the default, and how to choose. The
rules and their qualification are described in
[SEP 19](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0019-field-scale-quadrature.md), which also records
the evidence. The general modal route of a solid fibre takes its nodes from its provider
instead, and merges the nodes that see the same field; the
[last section](#folded-nodes-on-the-general-modal-route) says when.

## The radial integral is an integral over the field scale

For one HE₁₁ mode in a gas that is uniform across the core, the field at radius $r$ is
the axial waveform scaled by $\eta = J_0(u_{01} r/a)$, with $u_{01}$ the first zero of
$J_0$. A node's response depends on $r$ only through $\eta$, so the projected source is

$$
S(t) = \int_0^1 F[\eta A](t)\, d\mu(\eta),
\qquad d\mu = J_0(u_{01}\xi)\,\xi\,d\xi ,
$$

one atom per intensity. The linear and Kerr terms are $\eta$ and $\eta^3$, so a Gauss rule
*in $\eta$* for the measure $\mu$ integrates both exactly from two nodes, and every error
it makes is in the beyond-cubic part: ionisation, the plasma current, the
non-perturbative atomic response. Pressure gradients change only the density, and a
radius that varies along $z$ leaves the rule in $r/a$ unchanged.

## The effective-area model is the one-node rule

The mode-averaged model evaluates one response at the effective-area intensity
$P/A_\text{eff}$. In the field scale that is one node at $\eta_e^2 = M_3/M_1$, with
$M_k = \int\eta^k d\mu$, weighted so that the Kerr term is exact; the linear term is then
exact too. For HE₁₁, $\eta_e = 0.752$: the one atom sees 57% of the axial intensity.

That is why it does badly for ionisation-driven sources. On the SEP 12 helium parent
(800 nm, 1 mJ, 6 fs, peak ionised fraction about $1.6\times10^{-3}$) it gets the
source at the launch plane 85% wrong, and over the run it is 30% off in the generated
120–200 nm energy and up to 16% off in peak power. `radial_rule="field_scale", n_r=1`
is exactly this model on the resolved route, so it serves as a baseline beside the
others -- including for a TDSE response, which the mode-averaged route does not take.

## How the rules compare

```{figure} ../figures/radial-rate-model.png
:width: 100%
:alt: Error of the ionisation-driven source against node count for five rules on two waveforms; the field-scale rules reach 1e-3 at five or six nodes.

The rate model (PPT ionisation and Kerr) on the SEP 12 waveforms: every rule converges
exponentially, and the rules in the field scale need five or six nodes for 0.1%.
```

The TDSE is different: its current is smooth but oscillates along $\eta^2$, by about 2%
per atom with a period of about 0.15, so a rule must resolve that structure and not
only the onset of ionisation. A 157-atom SAE scan of the SEP 12 launch waveform
resolves it:

```{figure} ../figures/radial-dense-scan.png
:width: 100%
:alt: Left, rule error against node count on the dense TDSE scan; right, the fine structure of the current along eta squared.

The dense SAE scan. Left: rules at their exact nodes against the 157-atom integral;
below about 15 nodes the error is 0.5–2% and depends on where the nodes fall. Right:
the per-atom structure the rules have to integrate.
```

| Rule | Nodes | Source error, TDSE scan | 120–200 nm field, propagated |
|---|---|---|---|
| Gauss–Kronrod in $r/a$ (default) | 33 | 0.14% | $3\times10^{-8}$ |
| Gauss in $r/a$ | 20 | 0.12% | ≤ 0.02% |
| Gauss in the field scale | 16 | 0.28% | ≤ 0.02% |
| Gauss in the field scale | 8 | 1.4% | 0.1–1.1% |
| Gauss in the field scale | 5 | 1.5% | 0.4–2.0% |
| Gauss–Radau in the field scale | 5 | 0.38% | -- |
| Gauss in the field scale | 4 | 2.1% | 2.2–3.6% |
| Effective area (one node) | 1 | -- | 150% |

The propagated column is the rate-model parent run with a calibrated stand-in for the
TDSE structure, over four phases of it: it shows how a source error carries through a
run, not what a TDSE run gives. In this comparison, a 1–2%
source error gives a comparable error in the generated ultraviolet and about ten times
less in the field and the peak power. This is not a general bound on error
accumulation. **Placement matters below about 15 nodes in this study:** five
Radau nodes happen to land well on this waveform and six do not, so plan on the worst
case of a size, not on its luckiest.

These numbers are one waveform and one SAE setup. A stronger field probably puts more
periods of structure into $\eta^2$, and an all-electron model needs its own study: the
rule construction carries over, the node counts do not.

## Choosing

The following are starting points from the study above, not accuracy guarantees
for a different waveform or atomic model. Converge the observable you need.

| Goal | Setting |
|---|---|
| The default, with the quadrature alarm | `radial_rule="gauss_kronrod"`, `n_r=32` (33 nodes) |
| Sub-percent, no special rule | `radial_rule="gauss"`, `n_r=20` |
| Sub-percent, fewer atoms | `radial_rule="field_scale"`, `n_r=16` |
| Percent level, for exploration and all-electron models | `radial_rule="field_scale"`, `n_r=5` to `8` |
| As above, with an atom on the axis | `radial_rule="field_scale_radau"`, `n_r=5` to `8` |
| The effective-area comparison | `radial_rule="field_scale"`, `n_r=1` |
| Not for quantitative ionisation | fewer than four nodes |

A rule is chosen where the capillary is built:

```python
import warnings

from solprop.driver import Simulation
from solprop.exceptions import MaterialRangeWarning
from solprop.stats import StatsSpec

with warnings.catch_warnings():
    warnings.simplefilter("ignore", MaterialRangeWarning)
    simulation = Simulation.from_capillary(
        125e-6,
        0.1,
        "Ar",
        1.0,
        wavelength=800e-9,
        fwhm=10e-15,
        energy=1e-4,
        plasma=True,
        modes=1,
        trange=100e-15,
        wavelength_limits=(300e-9, 2e-6),
        radial_rule="field_scale_radau",
        n_r=5,
        stats=StatsSpec(
            names=("energy", "electron_density", "on_axis_electron_density")
        ),
    )
print(simulation.settings.quadrature.n_nodes)  # 5 atoms per call instead of 33
```

and for an explicitly configured response such as the TDSE, on the rule itself:

```python
from solprop.modes import MarcatiliMode, transverse_quadrature

mode = MarcatiliMode(125e-6, "He", 1.0)
rule = transverse_quadrature([mode], n_r=8, radial_rule="field_scale")
# then Simulation(grid, [mode], [tdse], initial,
#                 settings=replace(tdse_settings, quadrature=rule))
print(rule.n_nodes, rule.has_embedded_rule)
```

**The cost.** On a CPU, and for all-electron models, the cost of a call is nearly linear
in the node count, so eight nodes cost about a quarter of 33. A GPU running SAE atoms is
far from full at 33 rows, so fewer rows save little there (1.2–2.2× on the measured
cards); the same budget may be better spent on more rows.

**What the rules refuse.** The field-scale rules need exactly one Marcatili HE₁₁ mode:
several modes ([below](#several-modes)), a higher HE₁ₘ mode, or a mode whose radial profile is not $J_0$ are
refused by name, because the field at a node is then no longer one waveform times a
scale. They have no embedded coarse rule, so the quadrature alarm is off, as with
`"gauss"`. Their area weights integrate the *source*, not the area: five Gauss nodes'
weights sum to 0.96 of the core, and integrated quantities such as the ionised inventory
`species_ionisation_energy` carry that quadrature error and need their own check. The
Radau rule needs at least four nodes; one node is admitted for `"field_scale"` alone.

## Several modes

With several HE₁ₘ modes the field at a node is a sum of waveforms with different
profiles, so the nodes differ in shape and not only in scale, and there is no field-scale
rule. The rule is Gauss or Gauss–Kronrod in $r/a$, and its integrand holds every mode's
profile. For a cubic response it is a quartic of the profiles. The largest error over all
combinations of the modes, relative to the largest overlap, falls with the Gauss nodes as

| Modes | 8 nodes | 12 nodes | 16 nodes | 20 nodes | 24 nodes |
|---|---|---|---|---|---|
| 2 | $9.3\times10^{-4}$ | $3.8\times10^{-8}$ | $5.5\times10^{-14}$ | rounding | rounding |
| 3 | $5.0\times10^{-2}$ | $3.2\times10^{-4}$ | $4.6\times10^{-8}$ | $6.0\times10^{-13}$ | rounding |
| 4 | $1.9\times10^{-1}$ | $1.8\times10^{-2}$ | $1.2\times10^{-4}$ | $3.3\times10^{-8}$ | $1.3\times10^{-12}$ |
| 6 | $2.3\times10^{-1}$ | $1.7\times10^{-1}$ | $8.8\times10^{-2}$ | $3.6\times10^{-3}$ | $1.7\times10^{-5}$ |

This worst case is an overlap of the highest mode with itself. It is no tolerance for a
weak mode, nor for an observable with cancellation, and a TDSE current is not a
polynomial in the field: on one waveform with one mode it needed 15 to 20 Gauss nodes in
$r/a$ for a sub-percent source.

**For a [TDSE run of four modes](../media/tdse.md#several-modes), start with 8 Gauss nodes for
scans and 12 for final results.** Take 24 if the weakest mode is itself the result. Each node is an
atom in every call, so 24 nodes are three times the atoms of 8. Check the observable you
report on a larger rule at one point of the scan, the most intense one.

These counts come from one case, 5 fs and 1.25 mJ at 800 nm in helium in a 4.05 m capillary of
265 µm radius, looked at in three ways.

*The output of a whole run,* with the built-in rate model at a uniform 140, 200 and 260 mbar:
the largest error at the three pressures in the 90–200 nm light leaving the fibre, against
four modes on 48 nodes. The field error is the relative $L_2$ norm over all modes.

| Modes | Gauss nodes | Energy | Field | Energy in HE₁₄ |
|---|---|---|---|---|
| 1 | 48 | 15% | 87% | -- |
| 2 | 8 | 3.5% | 43% | -- |
| 3 | 8 | 0.23% | 12% | -- |
| 4 | 8 | 0.02% | 0.8% | 11% |
| 4 | 10 | 0.01% | 0.05% | 0.5% |
| 4 | 12 | < 0.01% | 0.01% | 0.02% |

Leaving modes out costs far more than taking few nodes. HE₁₄ needs more nodes than the rest
because it varies fastest with radius; it holds less than 0.5% of this light.

*The source at three planes of the 200 mbar run,* with haCC(1) fast, whose current has
structure in the local intensity that a rate model lacks. The largest difference from a
64-node rule's, for the source summed over the modes and for the worst single mode, each
relative to its own norm:

| Gauss nodes | All modes, 90 nm–3.2 µm | All modes, 90–200 nm | Worst mode, 90 nm–3.2 µm | Worst mode, 90–200 nm |
|---|---|---|---|---|
| 8 | 1.2% | 2.1% | 4.0% | 5.6% |
| 12 | 0.5% | 1.4% | 1.5% | 2.4% |
| 16 | 0.3% | 0.9% | 1.3% | 2.3% |
| 24 | 0.2% | 0.5% | 0.4% | 0.8% |
| 32 | 0.1% | 0.4% | 0.5% | 0.9% |
| 48 | 0.01% | 0.04% | 0.06% | 0.1% |

[SEP 63](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0063-multimode-tdse.md)
records the source ladder; its acceptance test asks for every mode within 1% over the whole
band and 2% in the ultraviolet and the infrared, which takes 24 nodes. The convergence is not
steady: at the first plane the worst mode is no better on 16 nodes than on 12.

*The output of a whole haCC run,* with haCC(1) fast and four modes at a peak pressure of
200 mbar, on a grid of 90 nm–1.6 µm: 8 nodes against 12. No finer rule was run, so this is the
difference between the two and not the error of either.

| Light leaving the fibre | Energy | Spectrum | Field |
|---|---|---|---|
| 90 nm–1.6 µm | −0.01% | 0.08% | 0.34% |
| 90–200 nm | −0.06% | 0.4% | 0.9% |

The spectrum is summed over the modes and compared by the integral of the absolute
difference. The source errors above do not add up along the fibre to an error of their own
size in the total. By mode, the energy in 90–200 nm differs by −0.2%, +1.0%, −0.4% and −11%
from HE₁₁ to HE₁₄: the total is right on 8 nodes, HE₁₄ alone is not. A step on 12 nodes took
about 1.3 times as long as on 8 (32 cores of an AMD EPYC 7763 each, on one shared machine).

## The plasma statistics and the axis

`electron_density` and the peak rates are read at the rule's nodes -- the densest node,
and maxima over nodes. With the default rule a node sits near the axis, so they approximate
the axial values; they remain sampled maxima. With five Gauss field-scale nodes the innermost sees 92% of the axial
intensity, and the reported density can be half the axial one; such a run warns with a
`SampledPeakWarning`. Ask for the on-axis statistics instead:
`on_axis_electron_density`, `on_axis_peak_ionisation_rate` and their species forms read
the field synthesised on the axis, at the cost of one extra row's rate scan per saved
plane -- or none with the Radau rule, whose first node is the axis. The TDSE route
defines no plasma statistic and never evaluates an atom for one. The definitions are on
[the statistics page](../results/statistics.md).

## Folded nodes on the general modal route

The [general modal route](general-modal.md) does not use the rules of this chapter. It
evaluates the material's response at each node of its provider's own rule
(`node_rule`): Gauss nodes in each radial panel, at equally spaced angles. Synthesis,
response and projection are each done for every node at every stage, so there too the node count sets
much of the cost of a step. The capillary rules above fold nothing.

When a run's execution maps are built
({py:func}`~solprop.translate.modal_tables.modal_transform_tables`), nodes that lie in
one material region and whose stored E is the same, bit for bit, in every channel at
every frequency knot (and, on a moving guide, at every position) are merged into one
node ({py:func}`~solprop.translate.modal_tables.node_classes`). The merged node keeps the
first node's position and the sum of the class's area weights; its row of the synthesis
is the field they share, and its column of the projection is the sum of their columns.
Every response the route evaluates is local in the field, so nodes that see the same
field in the same material give the same polarisation, and the merge is exact. Measured
on an LP guide over four nonlinear steps on both backends, the folded run agreed with
the unfolded one to within 1e-12 of the field's scale, and the folded maps equal the unfolded
ones summed over each class, bit for bit
([SEP 55](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0055-per-channel-frequency-support.md), phase 1). The radial
rule itself is unchanged.

Which nodes fold is read from the samples, not assumed from the mode family:

- An `LP` sector of azimuthal order zero of
  {py:class}`~solprop.modes.graded_index.GradedIndexProvider` on its default rule. Its
  field does not depend on the angle, and the rule takes two angles, $\pi/2$ and
  $3\pi/2$, which put the nodes on the y axis, where the radius is recovered exactly. Every
  pair folds, and the run steps on half the rule's nodes.
- On a rule of more angles, only the nodes whose radius the provider recovers alike to
  the last bit fold. Fewer fold, and how many may differ between machines.
- A field that varies with the angle, such as a hybrid guide's, folds nothing.

**What you see.** {py:class}`~solprop.translate.modal_tables.ModalTransformTables` counts
the folded nodes in `n_nodes`, its printed block and its `repr`, and the rule's in
`n_rule_nodes`. The run's identity (`output.metadata.modal`, its `tables` entry) records
the rule's count, because the folded count depends on rounding. The guide's own rule and
the reconstruction accessors of {py:mod}`solprop.processing.modal` (`plane_nodes`,
`electric_field` and the rest) work on every node of the rule, since they rebuild the
fields from the guide. `modal_transform_tables(..., fold=False)` keeps every node, for a
comparison. The maps' memory scales with the folded count
([memory](../performance/resources.md#memory)). On the 52 µm graded-index fibre of
SEP 55, with 384 radial positions at two angles, folding took a step of the `grin_long`
benchmark from 7.6 s to 3.8 s (an AMD EPYC 7763 at 16 threads, single runs on a shared
node; [benchmarks](../../dev/benchmarks.md#the-general-route-on-a-long-window-sep-55)).
