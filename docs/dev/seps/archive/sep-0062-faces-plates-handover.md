# SEP 62 — Faces, linear plates and hand-over between stages

| | |
|---|---|
| **SEP** | 62 |
| **Title** | Faces, linear plates and hand-over between stages |
| **Author** | Chris Brahms |
| **Drafting agent** | Claude Opus 5.5 (2026-12-18) |
| **Status** | Final |
| **Review status** | Reviewed |
| **Reviewers** | Astra 6.3 (AI); Opus 5.6 (AI); Chris Brahms (human) |
| **Type** | Feature |
| **Created** | 2026-12-18 |
| **Resolution** | Accepted 2026-12-27 by Chris Brahms in pull request [#1082](https://github.com/LupoLab/solprop/pull/1082), after the AI reviews and the author's own review recorded in Part III. |
| **Requires** | [SEP 8](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0008-quadratic-crystal-optics.md) (the crystal route: branch amplitudes, field maps, the branch solver); [SEP 31](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0031-simulation-coupling.md) (field planes, `transport`, `couple`, input ports); [SEP 34](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0034-medium-flux.md) (the axial-admittance flux measure) |
| **Supersedes** | — |
| **Superseded-by** | — |
| **Implementation** | By Claude Opus 5.6 (AI) for Chris Brahms, on branch `feature/sep-0062-faces-plates-handover`, pull request [#1083](https://github.com/LupoLab/solprop/pull/1083); complete 2026-12-31 in six phases, reported in Part II. Native runs the crystal route on field grids only; envelope grids are in [#1053](https://github.com/LupoLab/solprop/issues/1053) |
| **Manual pages** | [Faces and plates](../../../guide/free-space/faces-and-plates.md), the page this SEP produced; its parts of [χ⁽²⁾ crystals](../../../guide/free-space/crystals.md), [Coupling simulations](../../../guide/workflows/coupling.md) and [Energy and flux in a medium](../../../guide/free-space/flux.md); the gallery examples `plot_01_crossed_beam_frog` and `plot_02_frequency_tripler` and the tutorial `plot_16_wedge_interferometer` |

## Part I — Proposal

### 1. Abstract

This SEP adds the plane faces that a field crosses on its way into and out of a crystal
or a plate, a linear plate element, and the hand-over of a field between a crystal run,
free-space optics and a guided run. A face is declared with one of two models.
`"reflectionless"` carries every plane wave across at equal axial flux, with refraction and
without reflection. `"fresnel"` imposes the continuity of the tangential electric and
magnetic fields and reports the reflected energy. Both reduce, per plane wave, to one
2×2 overlap between the outside waves and the crystal's forward branches.
Both act between an isotropic outside medium and either an isotropic medium or a
birefringent crystal, in a single pass. With them a crystal run can be launched from
outside, at an external angle, in s, p or laboratory polarisation and with its energy
stated before the face, or from a sampled field plane, which is used as given; and its
output can be read as a field plane in the outside medium. A plate element for
`transport`, isotropic or birefringent and tilted, applies to each plane wave the exact
transfer of a parallel plate between identical media, so that its group delay, lateral
displacement, walk-off and polarisation mixing follow from its thickness, orientation and
tilt. Line grids join `transport` for the elements that make sense on them. Success is
judged against the isotropic Fresnel coefficients at every angle, flux balance per plane
wave in uniaxial and biaxial crystals, plate delays, displacements and walk-off against
closed forms, a plate against a crystal run with no χ⁽²⁾, a second harmonic driven only
through $E_z$ across a tilted face, and a crystal run split in two against the same run
in one piece. A prototype of every part was built and measured; Part III records it,
with a worked example: a two-crystal optical parametric amplifier with a birefringent
plate between its stages, on a Cartesian grid.

### 2. Motivation and scope

**Use cases.**

- *Noncollinear optical parametric amplification* (NOPA) with delay compensation. The
  pump and the seed cross at an angle of a few degrees in a β-barium borate (BBO)
  crystal. Between two stages the group-velocity mismatch of the first is compensated by
  a delay [3], and birefringent and noncollinear walk-off are design parameters of each
  stage [4]. A birefringent plate is a common way to delay one polarisation against the
  other. Its χ⁽²⁾ is not phase matched, so it is a linear component. It is tilted to tune
  its effective thickness, and the tilt also displaces the beam and changes its walk-off.
- *Crossed-beam second-harmonic frequency-resolved optical gating* (SHG FROG). Two
  replicas of a pulse cross at a small angle in a thin doubling crystal, and the
  background-free second harmonic between the transmitted beams is spectrally resolved
  [5]. The crossing angle is set outside the crystal.
- *Cascaded crystals*: a walk-off-compensating pair; second-harmonic generation followed
  by sum-frequency generation; a crystal, a telescope and a second crystal.
- *Chains with other stages*: a crystal into a plate, a crystal into a fibre, a plate
  into a crystal.

Experiments state the beam outside the crystal: its angle in air and its energy before
the crystal. Today the user converts both by hand. A bare face of index $n=1.66$
reflects $((n-1)/(n+1))^2\approx6.2\,\%$ at normal incidence, so two faces change an
absolute conversion efficiency by more than a tenth. Inside a birefringent crystal the
internal angle depends on the branch and on the frequency, and the conversion for an
extraordinary or biaxial branch is easy to get wrong.

The author decided on 2026-12-18 that the faces of issue #955 and the hand-over of issue
#1018 are designed together in this SEP, with isotropic faces and the linear plate. They
meet at one plane, where a field enters or leaves a crystal, and the hand-over needs a
declared face model before any of it can be built.

**What each hand-over needs.** Issue #1018 lists the cases; this table says which part
of this SEP each needs.

| Hand-over | Needs | Grids |
|---|---|---|
| Crystal → crystal, shared grid | Sampled launch, or exit and entrance | Plane wave, line, Cartesian |
| Crystal → optics → crystal | Exit, line or Cartesian `transport`, input port | Line, Cartesian |
| Crystal → plate → crystal | Exit, plate, input port | Line, Cartesian |
| Free-space plate run → crystal | Input port with a face; for a radial run, `to_cartesian` (§5.5) | Cartesian, from a radial or Cartesian run |
| Crystal → fibre | Exit, `transport`, `couple` | Cartesian |

**In scope.**

- Bare plane faces, single pass, between an isotropic outside medium and an isotropic
  medium or a crystal, under the declared models `"reflectionless"` and `"fresnel"`.
- Oblique incidence on line and Cartesian grids. Normal incidence only on radial grids,
  and on SEP 8's plane-wave grid, which serves tests and analytic comparison. Untilted
  plates on radial grids, by the azimuthal approximation of §4.7 with its error
  computed.
- A crystal launch from outside, a sampled crystal launch, and the crystal run's exit as
  a field plane outside.
- A linear plate element, isotropic or birefringent, tilted.
- Line-grid planes in `transport` for the elements of §5.5.
- A radial plane put on a Cartesian grid (§4.8, §5.5), so that an axisymmetric run can
  feed a crystal.
- The crystal route's input port, and a crystal run that starts from a field plane,
  exempt from SEP 8's product box (§4.8).
- The identity key of the realised launch (#1028, item 6), and where an energy request
  applies relative to the face.

**Out of scope.**

- Coatings. A reflectionless face is the closest declared model to an anti-reflection-coated
  face (§4.9).
- Multiple reflections, etalon fringes, and the propagation of reflected beams.
- The nonlinear response of a plate. A plate whose χ⁽²⁾ or Kerr term matters is a
  crystal run.
- Peak- and average-power crystal launches (#1028, item 2). They stay in #1028; this SEP
  fixes only where they apply relative to the face (§4.5).
- A sign rule on the transverse field for large internal tilts (#1028, item 7).
- A fibre's end face beyond what an oblique `PlanarInterface` gives (#199).
- A physically tilted face on a nonlinear crystal run: a crystal run's faces are normal
  to its laboratory $z$. A tilted crystal is a crystal whose beams arrive at an external
  angle.
- An exact rotation of a field plane onto a tilted beam's own axis (Q11).
- Elements with non-parallel faces: single wedges and prisms such as Wollaston and
  Rochon prisms, which send each polarisation in its own direction and so mix the
  columns of a plane; faces between two crystals of different orientation; and wedge
  pairs cut with different orientations. They are left to a later proposal. A wedge pair
  of one crystal and one orientation with parallel outer faces is a plate (§4.7).

### 3. Context

**The crystal route** (SEP 8 §5). `Simulation.from_crystal`
builds a run from a `CrystalMedium`, a `CrystalOrientation`, a `CrystalFrame`, a
`CrystalLaunch` and a transverse grid: a `LineGrid`, a `FreeGrid`, or the plane-wave
grid `PlaneWaveGrid`. The state is two equal-flux branch amplitudes per transverse column
and frequency (SEP 8 §4.4). The launch lies inside the crystal at its entrance plane, with
no Fresnel factor (SEP 8 §5.2). Each member is rescaled to its requested energy in the
crystal's own axial flux. A beam's `tilt` is the internal wave-normal angle of its branch;
a laboratory-field member is projected on the branches by the 2×2 inverse of the $x$ and
$y$ rows of the field map, and takes no tilt (`src/solprop/crystal/launch.py`,
`src/solprop/translate/crystal_launch.py`). There is no exit. The far-field aperture
statistics are refused, because they describe propagation outside the crystal (SEP 8
§6.5, note 2). `Simulation.input_port`, `with_input`, `with_mixture` and `runner` are
refused on the route (`src/solprop/driver/routes/crystal.py`).
Every processing reader but the crystal file's own refuses a crystal file (SEP 8 §5.6),
so `field_plane` cannot read one, and a crystal run does not start from a saved plane.
A launch is cut at SEP 8's mask and at its product box, a bound on the transverse
wavenumbers a launch may fill, so that the launch's quadratic products do not alias; the
seam refuses a launch with light outside the box, at assembly and again in the
propagation problem. The box bounds only what a launch puts in: a run's own state fills
samples beyond it as it propagates. The crystal record holds the branch tables
(`field_map`, `admitted`, `k_z`), so a crystal file can be read without rebuilding them.
Its plane-reference record names no frame, so the reference it gives is the origin's
alone, without the group delay $\beta_1z$ that the route removes.

The branch solver (`src/solprop/crystal/branches.py`) ranks the four roots of
Berreman's matrix $K$ by flux, keeps the real parts of the two backward roots, and builds
the forward pair by a Ritz step on the forward invariant subspace, the range of
$(K-b_0)(K-b_1)$ with $b_{0,1}$ the backward roots, orthonormalised in the flux form by a
Cholesky step. The table `ForwardBranches` holds $k_{z,j}$, $\mathbf e_j$ and
$\mathbf h_j$ of the forward pair. The backward eigenvectors are not formed.

**Coupling** ([SEP 31](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0031-simulation-coupling.md),
[coupling simulations](../../../guide/workflows/coupling.md)). A `FieldPlane`
(`src/solprop/coupling/plane.py`) holds a field's native coefficients in the optics
convention, referenced to the window centre, with a `PlaneReference` (phase and delay,
and which of them is calibrated), a `PlaneGeometry` (position, origin, normal and axes)
and a `PlaneProvenance` (source, lineage and the history of preparation steps). Its
kinds are `"modal"`, `"general_modal"`, `"radial"`, `"cartesian"` and `"planar"`; there
is no line kind, no plane-wave kind and no crystal kind. `transport`
(`src/solprop/coupling/transport.py`) carries a radial or Cartesian plane through
`FreeSpace`, `ThinLens`, `Aperture`, `TransmissionMask`, `Alignment`,
`PolarisationTransform`, `Mirror`, `PlanarInterface` and `SpectralTransfer`
(`src/solprop/coupling/elements.py`). The elements act on a `SpatialState`, which
refuses a `LineGrid` by name. `FreeSpace` removes an affine frame term, which
`transport` adds to the plane's reference; `SpectralTransfer` declares the affine phase
it removes through a `SpectralCalibration`. `couple` projects a plane into a receiving
run's `InputPort` under a declared model; it has no test for a line grid by name.
`Outcouple` (`src/solprop/coupling/outcouple.py`) synthesises a guide's exit field under
one declared model, `"matched"`, and leaves a change of index to a `PlanarInterface`
applied once. Its `"matched"` is an exit into a medium of the guide's own core index, an
index-matched face without refraction; the reflectionless face of §4.3 is a different
model, which refracts, and is named to keep the two apart. SEP 31 §4.3 treats a projection, a power measure and an interface as
different objects; this SEP follows it.

**`PlanarInterface`** applies the normal-incidence field coefficient
$t_E=2n_1/(n_1+n_2)$ to every column, reports the reflectance
$((n_1-n_2)/(n_1+n_2))^2$, reports the departure of oblique columns as approximation
error, and refuses a plane that is not in its first medium, so that a Fresnel factor is
applied once. `Mirror` uses the frame $(\hat p,\hat s,\hat k)$ with
$\hat p=\hat s\times\hat k$, in which a dielectric at normal incidence has $r_p=-r_s$.

**The flux measure** ([energy and flux in a medium](../../../guide/free-space/flux.md),
SEP 34). A free-space plane's energy is $U=\tfrac12\sum Y_z|E|^2$ over columns,
components and bins, with the axial admittance $\mathcal Y_c=\varepsilon_0c^2k_z/\omega$
and $Y_z={\rm Re}\,\mathcal Y_c$. The manual states that the admittance is applied to each
Cartesian component, as the scalar equation does, so that it is not the full TE/TM metric
at high numerical aperture, and that a launch does not model a window's Fresnel
transmission.

**Interior launches.** A free-space run has no faces. An interior launch requires an
explicit modal spectrum (`src/solprop/driver/inputs.py`, `_check_initial_position`), so
no spatial route starts from an interior plane. The crystal input port of §5.3 is the
first.

**SEP 31 and SEP 8 on the interface solver.** SEP 31 §3 says that SEP 8 retains its
crystal interface solver. SEP 8 §2.4 then deferred it to #955. This SEP takes it on.

**Issues.**

- [#955](https://github.com/LupoLab/solprop/issues/955), the crystal's faces: fixed by
  Phases 1, 2, 5 and 6.
- [#1018](https://github.com/LupoLab/solprop/issues/1018), chaining crystal runs: fixed
  by Phases 1 to 4.
- [#1028](https://github.com/LupoLab/solprop/issues/1028), item 6, the identity key of
  the realised launch: fixed by Phase 1. Item 2, peak- and average-power launches, will
  follow the placement fixed here. Items 1, 3, 4, 5, 7, 8 and 9 stay in #1028.
- [#199](https://github.com/LupoLab/solprop/issues/199), a fibre's exit face: changed. An
  oblique `PlanarInterface` makes the two-step exit it describes exact per plane wave;
  the declared `Outcouple` model it asks for stays in #199.
- [#221](https://github.com/LupoLab/solprop/issues/221), `FreeSpace`'s Fresnel output
  (diffraction, not reflection): not touched. It applies downstream of an exit unchanged.

**The assumed state of SEP 8.** This SEP is written against `main` with SEP 8's crystal
route as merged in pull request #1014. It changes nothing in SEP 8's Part I. Everything it
needs from the crystal route is proposed here, including the exemption of its new launch
kind, a launch from a plane, from the product box (§4.8): SEP 8's box stays as it is for
every launch SEP 8 defines and for the requested launches of this SEP.

### 4. Theory

Equations are in SI units and in the optics convention of
[conventions §2](../../conventions.md): plane waves $e^{i(\mathbf k\cdot\mathbf r-\omega t)}$,
and $\mathbf q=(k_x,k_y)$ is the physical transverse wavevector, as in SEP 8 §4.0. Two
bookkeeping rules of conventions §2 apply where a quantity reaches stored arrays, and
they are restated where they bite: the kernel and `SpatialState` hold the internal
(conjugate) temporal spectrum, and the stored transverse axis is
$\mathbf k^{(s)}=-\mathbf q$. A `FieldPlane` holds the optics-convention spectrum. A third
rule bites at the launch: the stored transverse spectrum is the discrete transform of
samples that start at the window's first node $\mathbf r_0$, not at its centre, so a
field centred on the axis is stored with the factor $e^{i\mathbf k^{(s)}\cdot\mathbf r_0}$
(on an even count, $(-1)^m$). This holds for every spatial plane and state, and an
angular spectrum written onto the columns in closed form must carry it (measured in the
prototype: without it, the beam sits at the window's edge).

#### 4.1 What a plane face conserves

Let the face be the plane $z=0$ with normal $\hat z$. The outside medium $a$ is
isotropic, with a real positive index $n_a(\omega)$. The inside medium is isotropic or a
crystal with a real symmetric permittivity $\boldsymbol\varepsilon(\omega)$ in the
laboratory frame (SEP 8 §4.1). The tangential components of $\mathbf E$ and $\mathbf H$
are continuous across the face at every point and time. Every field is a superposition of
plane waves $e^{i(\mathbf q\cdot\mathbf r_\perp+k_zz-\omega t)}$, and the continuity holds
for all $\mathbf r_\perp$ and $t$ only if the waves it relates share $\omega$ and
$\mathbf q$. A face therefore couples only waves of the same $(\omega,\mathbf q)$. It is
diagonal in the grid's frequency bins and transverse columns.

Outside, the axial wavenumbers are $\pm k_z^a$, with

$$
k_z^a(\omega,\mathbf q)=\sqrt{n_a^2\omega^2/c^2-|\mathbf q|^2},
$$

taken with nonnegative real and imaginary parts. Inside, they are the four roots of $K$
(SEP 8 §4.2), two forward and two backward.

**Snell's law.** Conservation of $\mathbf q$ is Snell's law for every branch at once.
With $\theta_a$ the external angle and $\hat{\mathbf q}$ the direction of the plane of
incidence, $|\mathbf q|=n_a(\omega/c)\sin\theta_a$, and branch $j$ travels inside along
the wave normal $(\mathbf q,k_{z,j})/|(\mathbf q,k_{z,j})|$, with $k_{z,j}(\omega,\mathbf q)$
from SEP 8's solver. Fixing $\mathbf q$ fixes the problem: no iteration over the
direction-dependent index of an extraordinary or biaxial branch is needed. In an
isotropic medium of index $n$ this is $n_a\sin\theta_a=n\sin\theta$.

A beam at a fixed external angle has $|\mathbf q|=n_a(\omega/c)\sin\theta_a$, which grows
with $\omega$. Its content lies in different transverse columns at different
frequencies, and inside the crystal it meets each branch at a direction that depends on
frequency. That is the physics of a tilted beam, not a choice of the model; SEP 8's
tilted launch puts a tilted beam on the grid in the same way.

**Total internal reflection.** A column with $|\mathbf q|>n_a\omega/c$ is evanescent
outside. At an exit face it carries no flux into the outside medium: it is totally
reflected, and it has no equal-flux outside basis (§4.2), so it needs no face solve
(§4.4). At an entrance face the outside field has no such column, since a field plane
holds no evanescent content (SEP 34's admittance is zero there). An outside index above a
crystal index would make some entrance columns evanescent inside. They lie off SEP 8's
mask, so the launch zeroes them and counts their share against the launch budget, which
refuses the launch only when the share matters (§4.5); no separate refusal is needed.

**Total reflection in practice.** SEP 8's admitted cone limits which columns a crystal
run holds at all, and so whether an exit ever meets total reflection. Measured in the
prototype: a type I β-barium borate (BBO) run, optic axis 29° from $z$, admits a cone
below about 26°, inside air's acceptance of $\arcsin(1/n)\approx37°$, so its exit is free
of total reflection; reaching it (V7) needed a crystal with its optic axis along $y$ and
a cone of 58°. The total-reflection paths of §4.6 and the grazing refusal of V18 are
therefore reachable only in such geometries. How a tilted launch meets the cone is §4.5.

#### 4.2 Flux normalisation on both sides

**Outside: s and p at equal flux.** For a forward plane wave in medium $a$ with
$\mathbf q\ne0$, let

$$
\hat{\mathbf s}=\hat{\mathbf z}\times\hat{\mathbf q},\qquad
\hat{\mathbf k}=\frac{(\mathbf q,\,k_z^a)}{n_a\omega/c},\qquad
\hat{\mathbf p}=\hat{\mathbf s}\times\hat{\mathbf k}
=\cos\theta_a\,\hat{\mathbf q}-\sin\theta_a\,\hat{\mathbf z} .
$$

This is the frame of `Mirror` (§3). For a backward wave $\hat{\mathbf k}$ carries
$-k_z^a$, and the same rule defines its $\hat{\mathbf p}$. A field
$\mathbf E=E_s\hat{\mathbf s}+E_p\hat{\mathbf p}$ has
$\mathbf H=\mathbf k\times\mathbf E/(\omega\mu_0)=n_a\varepsilon_0c\,(E_p\hat{\mathbf s}-E_s\hat{\mathbf p})$,
from $\hat{\mathbf k}\times\hat{\mathbf s}=-\hat{\mathbf p}$ and
$\hat{\mathbf k}\times\hat{\mathbf p}=\hat{\mathbf s}$. Its cycle-averaged axial flux is

$$
S_z=\tfrac12{\rm Re}(\mathbf E\times\mathbf H^*)\cdot\hat{\mathbf z}
=\frac{\varepsilon_0c}{2}\,\eta\,\big(|E_s|^2+|E_p|^2\big),\qquad
\eta=n_a\cos\theta_a=\frac{c\,{\rm Re}\,k_z^a}{\omega} .
$$

$\eta$ is SEP 34's axial admittance divided by $\varepsilon_0c$. The *equal-flux
amplitudes* $b_s=\sqrt\eta\,E_s$ and $b_p=\sqrt\eta\,E_p$ carry
$S_z=\tfrac{\varepsilon_0c}{2}(|b_s|^2+|b_p|^2)$, which is the measure of SEP 8's branch
amplitudes, $\tfrac{\varepsilon_0c}{2}\sum_j|a_j|^2$ (SEP 8 §4.4). In these amplitudes the
energy balance of a face is a sum of squares, and its scattering matrix is unitary on
propagating columns (§4.4). They are defined on propagating columns only: on a column
that is evanescent outside $\eta=0$, and the vectors below, which carry $1/\sqrt\eta$, do
not exist.

At $\mathbf q=0$ the s/p split is a choice of axes, and the code takes
$\hat{\mathbf s}=\hat{\mathbf y}$. The choice does not change a transmitted field, because
the s/p basis and the face's transmission turn together: turning the basis by a unitary
$D$ turns the outside amplitudes by $D^\dagger$ and the transmission of §4.4 by $D$ on its
outside side, so their product is unchanged, and so is the reflectionless face's, since the
polar factor is covariant (§4.3). The transmission at $\mathbf q=0$ is a multiple of the
identity only for an isotropic inside medium; in a crystal $t_o\ne t_e$. Near
$\mathbf q=0$ the split turns with the azimuth of $\mathbf q$, the transmission in the s/p
basis turns with it, and the transmitted field is continuous.

**Column-wise s and p are not a beam's s and p.** Each column has its own s/p frame,
which turns with the azimuth of its $\mathbf q$. A beam whose angular spread is
comparable with its tilt therefore spreads over both column-wise polarisations whatever
its own polarisation: measured in the prototype, an s-polarised beam of 20 µm waist at
tilts of (0.02, 0.015) rad has 6.9 % of its energy in the column-wise p, while it is
cross-polarised by only $2.5\times10^{-8}$ about its central ray's s. The face is
correct column by column; a report of s and p energies must say which split it uses
(§5.2).

As 4-vectors $\psi=(E_x,E_y,H_x,H_y)^T$ in the basis of SEP 8 §4.2, the equal-flux
outside waves are, with $\hat{\mathbf q}=(\cos\varphi,\sin\varphi)$ and $Y=\varepsilon_0c$,

$$
\psi_{s,\pm}=\frac{1}{\sqrt\eta}\begin{pmatrix}-\sin\varphi\\\cos\varphi\\\mp Y\eta\cos\varphi\\\mp Y\eta\sin\varphi\end{pmatrix},\qquad
\psi_{p,\pm}=\frac{1}{\sqrt\eta}\begin{pmatrix}\pm\cos\theta_a\cos\varphi\\\pm\cos\theta_a\sin\varphi\\-Yn_a\sin\varphi\\Yn_a\cos\varphi\end{pmatrix},
$$

so that $\tfrac14\psi^\dagger G\psi=\pm\varepsilon_0c/2$ for the forward and backward
waves. The sign of the backward p vector follows from $\hat{\mathbf p}=\hat{\mathbf s}\times\hat{\mathbf k}$
with the reversed $\hat{\mathbf k}$. Phase 1 tests the four vectors against
$\psi^\dagger G\psi$ and against the eigenvectors of $K$ for an isotropic medium.

**Outside: stored components and $E_z$.** A Cartesian or line plane stores two
components $(E_x,E_y)$ per column. This SEP reads them as the transverse part of a
transverse vector field. Then $E_s=\hat{\mathbf s}\cdot\mathbf E_\perp$,
$E_p=\hat{\mathbf q}\cdot\mathbf E_\perp/\cos\theta_a$, and from $\mathbf k\cdot\mathbf E=0$

$$
E_z=-\frac{\mathbf q\cdot\mathbf E_\perp}{k_z^a} .
$$

On a stored column $\mathbf q=-\mathbf k^{(s)}$, so $E_z=+\mathbf k^{(s)}\cdot\mathbf E_\perp/k_z^a$
there. The coefficients are real on a propagating column, so the temporal conjugation
between the conventions does not change the relation. A scalar plane ($n_{\rm pol}=1$)
is polarised along the plane's local $x$ axis, as `SpatialState` defines it. A linear
free-space transport (`FreeSpace`) propagates $E_x$ and $E_y$ of each column by the same
$e^{ik_z^az}$, which is exact for a transverse vector field, so this reading is
consistent with `transport`.

**The scalar measure and the vector flux.** With this reading SEP 34's per-component
measure is exact for an s wave and low by $\cos^2\theta_a$ for a p wave, since it weighs
the transverse part $|E_p\cos\theta_a|^2$ with the full admittance. This is the TE/TM
difference that the flux page names. It is second order in the angle:
$3\times10^{-3}$ at 3°, 6.7 % at 15°, and 25 % at 30°. The faces of this SEP work in the
vector flux above, which is exact. A plane's energy, and every account of this SEP, is
the vector flux (Q9 and Q14, decided by the author on 2026-12-21):

$$
\mathcal E=\sum_{\omega,\mathbf q}w\,Y_z\left(|E_x|^2+|E_y|^2+|E_z|^2\right),
\qquad E_z=-\frac{\mathbf q\cdot\mathbf E_\perp}{k_z^a},
$$

with $w$ and $Y_z$ the weights and real admittance of SEP 34's `SpatialFlux`. On a radial
grid, whose components are azimuthally symmetric, the azimuthal mean of $|E_z|^2$ gives
$Y_z|\mathbf E_\perp|^2\,(1+q^2/2|k_z^a|^2)$. `transport` also takes absorbing media,
where $k_z^a$ is complex and $Y_z=\mathrm{Re}(ck_z^a/\omega)$ in units of
$\varepsilon_0c$; the expression holds there with $|E_z|^2=|\mathbf q\cdot\mathbf E_\perp|^2/|k_z^a|^2$.
The per-component reading is reported beside it
as a diagnostic. A run's statistics per step are unchanged: the scalar forward equation
conserves the per-component measure, and its error for oblique p content is the model's,
not the bookkeeping's; a crystal run's statistic, SEP 8's equal-flux branch energy, is
already the vector flux inside. The vector flux needs no transform, since `SpatialFlux`
already works per column: in a numpy sketch at the worked example's size
(6400 × 2 × 48 × 48) it took 92 ms against 53 ms for the per-component sum and 138 ms
for one 2-D FFT of the field, and it is evaluated once per plane, not per step. This
replaces SEP 34's plane statistic. SEP 34 is Final, so its text stays: the phase
that makes the change records it as a decision (§9).

*The thin-screen certificate changes with it.* SEP 31 admits a `ThinLens`, `Aperture`,
`TransmissionMask` or `Alignment` tilt by bounding how far the plane's energy departs from
the reference measure $U_0=\sum w\,Y_0|\mathbf E_\perp|^2$, $Y_0=n_a\varepsilon_0c$ up to the
common factor, which a phase-only screen conserves. Its bound assumes the factor
$\cos\theta_a\le1$ of the per-component measure. In the vector flux a p wave carries
$1/\cos\theta_a$ instead, which has no limit towards grazing, so light scattered to steep
p waves can change the energy by more than the certificate allows. The defect of each
plane becomes, over propagating columns,

$$
\delta=\sum_{\omega,\mathbf q}w\,Y_0\left[(1-\cos\theta_a)|\mathbf E_s|^2
+\left(\frac1{\cos\theta_a}-1\right)|\mathbf E_q|^2\right],
$$

with $\mathbf E_q$ and $\mathbf E_s$ the parts of $\mathbf E_\perp$ along and across
$\mathbf q$, and $U_0$'s own content for evanescent columns, whose flux is zero. In an
absorbing medium the two factors are $|1-Y_z/Y_0|$ and
$|Y_z(1+q^2/|k_z^a|^2)/Y_0-1|$. By the
triangle inequality the energy changes by at most
$\delta_{\rm in}+\delta_{\rm out}$ through a phase-only screen; the screen is refused when
that, over the input's vector flux and with the numerical term, exceeds `model_error`, as
now. On a radial grid each part is half of $|\mathbf E_\perp|^2$, the azimuthal mean. The s
and p terms have opposite signs in the flux and are added in magnitude: their signed sum
also bounds the energy, but it cancels to second order in the angle for a circular wave or
a radial ring, and the prototype then admitted a radial lens that SEP 31's tests refuse.
Measured in the prototype on a line plane: a phase grating that puts $2\times10^{-4}$ of a
p beam at $\cos\theta_a=0.05$ changes the vector flux by $3.9\times10^{-3}$; the bound is
$3.9\times10^{-3}$ and refuses it under a budget of $10^{-3}$. The same grating on an s beam
changes it by $-1.9\times10^{-4}$ and is admitted. In 300 random gratings and polarisations
the change never exceeded the bound, and reached 0.9999 of it.

*Uniform Jones maps act on equal-flux amplitudes.* `PolarisationTransform` and `Mirror`
multiply $(E_x,E_y)$ of every column by one matrix $J$ and call it passive when its singular
values are at most one. That bounds the per-component measure, not the vector flux: a
half-wave map that turns an s wave at 30° into a p wave would multiply its flux by
$1/\cos^2\theta_a=4/3$ and report a negative loss. On a line or Cartesian plane $J$ therefore
acts on the amplitudes whose squares are the flux,

$$
\mathbf E_\perp(\mathbf q_{\rm out})=S(\mathbf q_{\rm out})^{-1}JS(\mathbf q_{\rm in})\,
\mathbf E_\perp(\mathbf q_{\rm in}),\qquad
S(\mathbf q)=\frac{1}{\sqrt{\cos\theta_a}}\,\hat{\mathbf q}\hat{\mathbf q}^T
+\sqrt{\cos\theta_a}\,\hat{\mathbf s}\hat{\mathbf s}^T,
$$

per propagating column, with $\hat{\mathbf q}$ and $\hat{\mathbf s}$ the transverse unit
vectors along and across $\mathbf q$ (at $\mathbf q=0$, $S=1$). This is the lossless form
of the square root of the plane's metric, which an absorbing medium needs in full:

$$
S(\mathbf q)=\sqrt{\frac{Y_z}{Y_0}\left(1+\frac{q^2}{|k_z^a|^2}\right)}\,
\hat{\mathbf q}\hat{\mathbf q}^T+\sqrt{\frac{Y_z}{Y_0}}\,\hat{\mathbf s}\hat{\mathbf s}^T .
$$

With the reciprocal cosines, $\cos\theta_a=k_z^a/nk_0$ in modulus, an s wave at $q=k_0$ in
$n=1.5+0.5i$ turned into p would gain 12 %.
`PolarisationTransform` leaves a wave's direction alone, $\mathbf q_{\rm out}=\mathbf
q_{\rm in}$; `Mirror` images it along its p axis, $q_p\to-q_p$, and each side must take
its own column's $S$: with $S(\mathbf q_{\rm in})$ on both, a perfect mirror would gain the
same 4/3 for a p wave at 30° between the axes. With the two, a perfect conductor
($r_p=1$, $r_s=-1$) gives exactly the present map, on every column whose image is on the
grid. On an even axis the Nyquist column has none: the image maps it to itself, so with a
wavevector component along the other axis the stored direction is not the reflected one.
It takes the metric of the column it is stored in, $S(\mathbf q)$ on both sides, which
conserves its flux; the present map there would raise it, fourfold for a wave at 60°
midway between the axes. $|S\mathbf E_\perp|^2$ is the
column's vector flux up to a common factor, so a passive $J$ is passive and a unitary one
conserves the flux in every column, with no threshold. It is the ideal element that treats
each plane wave as it treats the central one, each wave's transverse field first turned to
the plane's axis. It differs from the present map at second order in the angle, and not at
all for a `PolarisationTransform` with $J$ proportional to the identity; a `Mirror` with
$r_p=r_s$ still needs both metrics, since the reflected wave has another direction.
Evanescent columns, which carry no flux, keep the present map, and so does a radial grid,
whose azimuthal mean metric is the same for both components. In the prototype, random
unitary maps and lossless mirrors keep the flux of random content reaching
$\sin\theta_a=0.9$ to $10^{-13}$, on a line and on a Cartesian plane.

The prototype's element reports are in the vector flux, with the per-component reading in
their diagnostics. Its `FieldPlane.energy` and the incident energy of `couple` are still the
per-component measure, so a transport report and the plane it returns differ there by the
energy of $E_z$; Phase 2 changes them together.

**Inside.** SEP 8's equal-flux forward branch vectors $v_j=(e_x,e_y,h_x,h_y)^T$ carry
$\tfrac14v_j^\dagger Gv_j=\varepsilon_0c/2$, with $e_z$ from the linear $E_z$ relation of
SEP 8 §4.2, held in the field map $F_E$; $V_+=[v_0\ v_1]$. The crystal's backward pair
$V_-$, normalised to $\tfrac14v^\dagger Gv=-\varepsilon_0c/2$, enters the derivations
below but is never formed (§4.4). On both sides of a face the $G$-orthogonality of SEP 8
§4.2 holds: waves of distinct real $k_z$ carry no cross flux. $G$ is real and symmetric.
The forward left eigenvectors are $L_+=V_+^\dagger G/(2\varepsilon_0c)$ (SEP 8 §4.4), with
$L_+V_+=\mathbf 1$ and $L_+V_-=0$; outside, on a propagating column, they are
$L_\pm^a=\pm\Psi_\pm^{a\dagger}G/(2\varepsilon_0c)$ with
$\Psi_\pm^a=[\psi_{s,\pm}\ \psi_{p,\pm}]$, so that $L_\pm^a\Psi_\pm^a=\mathbf 1$ and
$L_\pm^a\Psi_\mp^a=0$.

#### 4.3 The reflectionless model

The reflectionless model carries each plane wave across a face at equal axial flux, with
refraction and without reflection. Its name says what distinguishes it from the Fresnel
model; it is not an index- or impedance-matched face, which would not refract
(`Outcouple`'s `"matched"`, §3). $\omega$ and $\mathbf q$ are conserved (§4.1), so the
transmitted direction is the refracted one. The model chooses only the transmitted
amplitudes.

**Isotropic to isotropic.** The equal-flux amplitudes are carried unchanged:
$b'_s=b_s$ and $b'_p=b_p$. On the full field amplitudes this is
$E'_{s,p}=\sqrt{\eta/\eta'}\,E_{s,p}$, with $\eta$ on the incident side and $\eta'$ on the
transmitted side. On the stored transverse components it is

$$
\hat{\mathbf s}\cdot\mathbf E'_\perp=\sqrt{\eta/\eta'}\;\hat{\mathbf s}\cdot\mathbf E_\perp,\qquad
\hat{\mathbf q}\cdot\mathbf E'_\perp=\sqrt{\eta/\eta'}\,\frac{\cos\theta'}{\cos\theta}\;
\hat{\mathbf q}\cdot\mathbf E_\perp ,
$$

which at normal incidence is the single factor $\sqrt{n/n'}$ on both components. The
p part's extra factor $\cos\theta'/\cos\theta$ is the price of conserving the vector
flux rather than SEP 34's per-component measure (Q9).

**A crystal face.** The reflectionless crystal face is defined from the Fresnel transmission of
§4.4. On a propagating column let $T_F$ be the 2×2 Fresnel transmission between
equal-flux amplitudes, from outside s/p to the forward branches at the entrance
($a=T_Fb$, $T_F=T_{\rm in}=C^{-1}$) or from the branches to outside s/p at the exit
($\tau=T_Fa$, $T_F=T_{\rm out}=T_{\rm in}^\dagger$), with $C$ the overlap of §4.4. Its polar
decomposition $T_F=U_FP_F$, with $U_F$ unitary and $P_F=(T_F^\dagger T_F)^{1/2}$
Hermitian and positive, splits it into a lossless part and a loss. The reflectionless face is
the lossless part:

$$
a=U_F\,b\ \ \text{(entrance)},\qquad b=U_F\,a\ \ \text{(exit)},\qquad
U_F=T_F\,(T_F^\dagger T_F)^{-1/2},
$$

so that $|a|^2=|b|^2$ on every propagating column. The definition has four properties
that the rest of this SEP relies on.

- **Fresnel is the reflectionless face times a loss.** $T_F=U_FP_F$, and $P_F$ holds the face's
  transmittance and its diattenuation (the difference between the transmittances of its
  two principal polarisations). Changing the model from `"reflectionless"` to `"fresnel"` applies
  $P_F$ and nothing else: never a change of direction. $P_F$ is a general Hermitian
  diattenuator, whose principal polarisations need be neither the branches nor s and p,
  so it changes the polarisation too, at the order of its diattenuation ($10^{-3}$ to
  $8\times10^{-3}$ in the cases of Part III).
- **Entrance and exit are inverses.** With $C=U_CP_C$, the polar factor of
  $T_{\rm in}=C^{-1}=P_C^{-1}U_C^\dagger$ is $U_{\rm in}=U_C^\dagger$, and that of
  $T_{\rm out}=T_{\rm in}^\dagger$ is $U_{\rm out}=U_C=U_{\rm in}^\dagger$. For one face
  crossed in the two directions the reflectionless maps are therefore inverse unitaries, and a
  reflectionless plate of zero thickness is the identity.
- **The branch signs cancel.** Replacing $V_+$ by $V_+D$ with $D$ unitary (SEP 8's sign
  gauge, or any other basis of the forward subspace) replaces $C$ by $CD$, $T_{\rm in}$ by
  $D^\dagger T_{\rm in}$ and $U_{\rm in}$ by $D^\dagger U_{\rm in}$, since the polar factor
  is covariant under a unitary factor. A launched field $V_+a$ does not depend on the
  gauge.
- **The isotropic limit.** In an isotropic medium $T_F$ is diagonal in s and p with
  positive entries, so $U_F$ is the identity: the isotropic rule above.

The reflectionless face therefore needs only the 2×2 overlap $C$ of §4.4 and its singular-value
decomposition, and so does the Fresnel face without the decomposition. Neither needs the
crystal's backward pair or a 4×4 solve. The measurements recorded in Part III find this
well conditioned.

Simpler definitions do not conserve flux. Projecting the tangential field on s and p and
renormalising each column, or carrying the branches across by the projection that the
crystal route's laboratory launch uses ($a=F_{xy}^{-1}\mathbf E_\perp$), conserves the
flux of a pure branch but not of a superposition off the principal planes, where the two
branches' transverse fields are not orthogonal. For the illustrative uniaxial and biaxial
cases of Part III the first misses flux by $2\times10^{-2}$ at an internal angle of 10°
off the principal planes, growing as the square of the angle; the second departs from
equal flux by up to 5 % at that angle. The laboratory launch's projection remains the
right map for a field stated *inside* the crystal, which is what that launch takes. Both
projections use the transverse electric field alone. The projection with the outside
left eigenvectors, which use $\mathbf E_\perp$ and $\mathbf H_\perp$ together, is not of
this kind: $b=L_+^aV_+a=Ca$ is the Fresnel relation of §4.4, and the polar factor $U_C$
of $C$ is the reflectionless exit, its adjoint the reflectionless entrance.

**What it keeps and what it loses.** It keeps the refraction (the directions, the beam's
footprint, the angular dispersion inside), the exact energy of every propagating column,
and the polarisation where the branches meet s and p one to one. It loses the
reflection, a few per cent per bare face; the difference in transmission between s and p
and between branches; the polarisation change of an oblique face; and the phase of total
reflection. Near a grazing exit $\eta'\to0$, and the outside field $E'=b'/\sqrt{\eta'}$
grows without bound where a Fresnel face would transmit little. The share of the transmitted flux in
columns with $\eta'<0.1\,n_a$, within 5.7° of grazing, is reported, and above $10^{-4}$
the exit is refused (V18). Both numbers are fixed, like the other budgets of a hand-over.
The reflectionless `PlanarInterface` has the same rule on its second side.

#### 4.4 The Fresnel model

The Fresnel model imposes the continuity of $(E_x,E_y,H_x,H_y)$ at the face. This is
Berreman's formulation [1]: the four transverse components are the state of the 4×4
system, and the face matches the state vectors on its two sides.

**Entrance.** An incident outside wave of equal-flux amplitudes $b$ produces a reflected
pair $\rho$ outside and a transmitted pair of branch amplitudes $a$, with

$$
\Psi_+^a\,b+\Psi_-^a\,\rho=V_+\,a
\quad\Longleftrightarrow\quad
\begin{pmatrix}V_+ & -\Psi_-^a\end{pmatrix}\begin{pmatrix}a\\\rho\end{pmatrix}=\Psi_+^a\,b ,
$$

a 4×4 linear system per column. Only the crystal's forward pair enters, since nothing
returns from inside in a single pass.

**Exit.** A forward field $V_+a$ produces a transmitted pair $\tau$ outside and a
reflected backward pair $a_-$ inside,

$$
V_+\,a+V_-\,a_-=\Psi_+^a\,\tau
\quad\Longleftrightarrow\quad
\begin{pmatrix}\Psi_+^a & -V_-\end{pmatrix}\begin{pmatrix}\tau\\a_-\end{pmatrix}=V_+\,a .
$$

**The overlap.** Neither system has to be solved as written. On a propagating column
define the 2×2 overlap of the outside forward waves with the crystal's forward branches,

$$
C=\frac{\Psi_+^{a\dagger}G\,V_+}{2\varepsilon_0c}=L_+^aV_+ .
$$

Applying $L_+^a$ to the entrance equation removes $\rho$ ($L_+^a\Psi_-^a=0$) and gives
$b=Ca$. Applying the crystal's $L_+$ to the exit equation removes $a_-$ ($L_+V_-=0$) and
gives $a=L_+\Psi_+^a\,\tau=C^\dagger\tau$, since $G$ is real and symmetric. Hence

$$
T_{\rm in}=C^{-1},\qquad T_{\rm out}=\big(C^\dagger\big)^{-1}=T_{\rm in}^\dagger .
$$

The reflected outside amplitudes at the entrance are $\rho=L_-^aV_+a$, from the
analytic outside vectors of §4.2. At the exit the reflected energy is $|a|^2-|\tau|^2$;
the reflected amplitudes inside, which would need the crystal's backward pair, are not
formed, since nothing in this SEP uses them (§4.9). Each face is therefore one 2×2
overlap and its inverse per sample. On a propagating column the outside vectors and
SEP 8's branch vectors are real, so $C$, its inverse and its polar factor are real; they
act unchanged on amplitudes in either convention, and the conjugation between the
conventions needs no care at a face. The 4×4 systems above remain the independent
reference of V5. Measured for this draft (Part III), the 2×2 forms agree with the 4×4
solves to rounding, at the exit with the eigensolver's backward pair in the 4×4 system,
and $T_{\rm out}=T_{\rm in}^\dagger$ holds to $2\times10^{-16}$.

**Unitarity.** With every wave at equal flux, $G$-orthogonality on each side makes the
incident flux the sum of the outgoing fluxes on a propagating column:

$$
|b|^2=|a|^2+|\rho|^2\ \text{(entrance)},\qquad |a|^2=|\tau|^2+|a_-|^2\ \text{(exit)} .
$$

The map from incoming to outgoing amplitudes is then unitary, and the singular values of
$C$ are at least 1. This is checked per column in V4. An exit column that is evanescent
outside has no equal-flux outside basis (§4.2) and needs no solve: all its flux is
reflected, and it is reported and dropped (§4.6). The argument needs the forward and
backward roots on each side to be distinct, which fails only at grazing, $k_z^a\to0$,
where $C$ grows as $\eta^{-1/2}$ and the Fresnel transmission vanishes; such columns are
within the grazing share of §4.3.

**The isotropic limit.** Between isotropic media of indices $n_1$ and $n_2$ the system
splits into s and p. The p convention of §4.2 is Convention A of [2], Appendix A: a
forward p wave has $\mathbf E$ along $\cos\theta\,\hat{\mathbf x}-\sin\theta\,\hat{\mathbf z}$
and a backward one along $-\cos\theta\,\hat{\mathbf x}-\sin\theta\,\hat{\mathbf z}$, for a
plane of incidence $x$–$z$ [2, eq. (5)]. On the full field amplitudes the coefficients are
then those of Byrnes [2, eq. (6)]:

$$
r_s=\frac{n_1\cos\theta_1-n_2\cos\theta_2}{n_1\cos\theta_1+n_2\cos\theta_2},\qquad
t_s=\frac{2n_1\cos\theta_1}{n_1\cos\theta_1+n_2\cos\theta_2},
$$

$$
r_p=\frac{n_2\cos\theta_1-n_1\cos\theta_2}{n_2\cos\theta_1+n_1\cos\theta_2},\qquad
t_p=\frac{2n_1\cos\theta_1}{n_2\cos\theta_1+n_1\cos\theta_2} .
$$

On the equal-flux amplitudes the transmission is $\sqrt{\eta_2/\eta_1}\,t$ and the
reflection is $r$, so for s, $\sqrt{\eta_2/\eta_1}\,t_s=2\sqrt{\eta_1\eta_2}/(\eta_1+\eta_2)$
and $R+T=r_s^2+(\eta_2/\eta_1)t_s^2=1$. At normal incidence $r_p=-r_s$, as `Mirror`'s
convention states, and $t_s=t_p=2n_1/(n_1+n_2)$, `PlanarInterface`'s present coefficient.
$r_p$ vanishes at Brewster's angle, $\tan\theta_1=n_2/n_1$. These are the closed forms of
V3.

**The oblique `PlanarInterface`.** The same coefficients applied per column of a
Cartesian or line plane, through the s/p decomposition of §4.2, make an exact oblique
isotropic interface. At normal incidence they are the present coefficient, so a field
near normal incidence is unchanged to rounding (V16). A radial plane holds one azimuthal
order and cannot carry the s/p split of an oblique column; it keeps the
normal-incidence coefficient, with its error reported, as today.

**Glass that absorbs.** An index model of a real glass has a small imaginary part near the
edges of its range: for optmat's fused silica $\mathrm{Im}\,n/\mathrm{Re}\,n$ reaches
$4\times10^{-4}$ on a band of 500 to 1400 nm, with nothing at 800 nm. `PlanarInterface`
today refuses above $10^{-12}$ on any bin, light or none, and so refuses fused silica. The
isotropic faces of this SEP, `PlanarInterface`'s and an isotropic plate's, use the real
index. They refuse a medium in which $\epsilon=|\mathrm{Im}\,n|/(\mathrm{Re}\,n\,\cos^2\theta)$,
averaged over the plane's energy, exceeds $10^{-4}$, with $\theta$ each wave's angle in that
medium and the totally reflected waves left out. The factor $1/\cos^2\theta$ is the
relative change of $k_z$, which diverges at the critical angle; with it $\epsilon$ bounds
the relative error of $t_s$ and $t_p$ (over random index pairs and angles the error never
exceeded it). Near normal incidence, glass above the limit absorbs $1-e^{-4\pi n\,10^{-4}d/\lambda}$ of the light, 90 % in 1 mm at 800 nm
for $n=1.45$, so a plate in use is far below it. The bulk absorption of a plate is kept (§4.7).

#### 4.5 Launch through a face

**A member from outside.** Each member of an outside launch is a beam in the outside
medium: a temporal pulse, a transverse shape and waist, and

- an external direction: two tilts $(\theta_x,\theta_y)$ as for `SpatialPulse`, or an
  angle with the azimuth of its plane of incidence;
- a polarisation: `"s"`, `"p"` or a Jones vector in the beam's own transverse axes;
- an energy, later also a peak or average power (#1028), measured in the outside medium
  before the face.

Its field is built at the face plane on the grid's columns, decomposed into s and p at
equal flux (§4.2), carried through the face by the declared model (§4.3, §4.4) and
written into the branch amplitudes. Its energy is normalised before the face, in the
outside medium's vector flux, on what the crystal grid can carry: as SEP 8's launch does,
the outside field is first cut at the mask, at the product box and at the columns
evanescent outside, the removed share is judged against the launch budget, and only then
is the kept field rescaled to the request. The share the budget lets through is not part
of what the meter reads; without this order the realised energies do not add up. What
crosses is then the request under a reflectionless face, and the request less the
reflected energy under a Fresnel face. Both are reported per member (measured in the
prototype: the request equals the outside vector flux to $10^{-12}$; for BBO at 0.1 rad
the Fresnel reflection is 5.4 %, between the ordinary and extraordinary values of 6.2 %
and 4.6 %).

**The tilted beam on the face.** A beam whose axis makes the angle $\theta_a$ with the
face normal crosses the face plane obliquely. Its footprint is longer by $1/\cos\theta_a$
in the plane of incidence, and the plane cuts it at distances from the waist that vary
across the footprint. SEP 8's tilt, like `SpatialPulse`'s, multiplies a profile given in
the launch plane by the screen $e^{ik\,x\sin\theta}$: the waist is then the footprint's,
and the screen is a paraxial model of the tilt. That suffices at a few degrees and fails
at the angles of a Brewster plate. This SEP builds an outside member in its own frame,
where it is near-axial, and maps each laboratory column $(\omega,\mathbf q)$ to the
beam-frame wavevector. Let $R$ be the rotation that takes the beam's axis to $\hat z$;
the beam-frame components of a laboratory wavevector $\mathbf k=(\mathbf q,k_z^a)$ are
then $\mathbf k'=R\mathbf k=(\boldsymbol\kappa',k'_z)$. The member's angular spectrum
$\tilde A'(\boldsymbol\kappa')$, defined per unit $d^2\kappa'$ in its own frame, is
evaluated there, in closed form for a Gaussian and by an interpolated transform for other
shapes. The laboratory angular spectrum per unit $d^2q$ is

$$
\tilde A(\mathbf q)=\tilde A'\big(\boldsymbol\kappa'(\mathbf q)\big)\,\frac{k'_z}{k_z^a},
$$

since $d^2\kappa/k_z$ is invariant under a rotation: both measure the same plane waves.
Written onto the stored columns it carries the phase origin $e^{i\mathbf k^{(s)}\cdot\mathbf r_0}$
of §4. With the sign of conventions §2, a positive tilt $\theta_x$ puts the
content at physical $q_x>0$, which is stored at $k_x^{(s)}<0$.

**The polarisation of a tilted beam.** Two rules make it definite. The beam's own
transverse axes $x'$, $y'$ are the laboratory $x$ and $y$ carried by the least rotation
$R^{T}$ that takes $\hat z$ to the beam's axis; for a tilt in one plane this is the
obvious frame, and for two tilts it is the one choice without a twist about the axis.
A plane wave of the beam with $\boldsymbol\kappa'\ne0$ is not normal to $x'$ and $y'$, so
the Jones vector $(J_1,J_2)$ is read, as §4.2 reads a stored plane, as the transverse part
of a transverse field in the beam frame,
$\mathbf E'=\big(J_1,\,J_2,\,-(\boldsymbol\kappa'\cdot\mathbf J)/k'_z\big)$, which is then
rotated into the laboratory. Measured in the prototype: an s beam of 20 µm waist at
(0.02, 0.015) rad is cross-polarised by $2.5\times10^{-8}$ about its central ray's s.

**Where and when it arrives.** The beam's axis crosses the face at the `SpatialPulse`'s
`displacement`, measured in the face plane, and the pulse's centre reaches that point at
the run's $t=0$, which beside a plane member is the plane's (§4.8). The waist lies on the
axis, `propz` before the face (behind it if negative): each plane wave gains
$e^{i(k'_z-\beta_a\omega)\,\mathrm{propz}}$ in the optics convention, with $\beta_a$ the
outside medium's inverse group velocity at the grid's reference frequency. A beam's
`tilt`, and a Jones vector of two components, are refused, since `angle` and
`polarisation` state them.

**A beam that would wrap.** The member is written in closed form on the columns and bins of
periodic windows, so a part that leaves a window returns on the other side, and the mask,
the box and the budget do not see it. The front of a tilted beam arrives
$n_a x\sin\theta_a/c$ late across its footprint: for a 300 µm waist at 0.2 rad on a period
of 253 fs, the pulse at $x=200$ µm is due at 132 fs and appeared at $-119$ fs. An outside
member is therefore held to the rules of `SpatialPulse` for a moved beam, tilted or not.
The front's delay across the footprint, out to a fluence of $10^{-6}$ of the peak, may be
at most half the time window; the fluence of its transverse field at the window's edge may
be at most $10^{-6}$ of the peak; and its centre must lie inside the window. The footprint
is the beam's width at the face, `propz` included, over $\cos\theta_a$.

The alternatives are compared in §6.4 and measured in V21. Q10 is settled: the beam is
built in its own frame (§6.4, option A).

**The tilted launch and SEP 8's limits.** Two of SEP 8's limits set the grid. The product
box, the product margin $f_p$ times $\pi/\Delta x$, must hold the beam's transverse
wavenumber, so $\Delta x<f_p\lambda/(2n_a\sin\theta_a)$ less the room for its divergence and
bandwidth: at 0.1 rad, 800 nm and $f_p=1/2$ the bound is 2 µm, and a 60 µm beam of 30 fs
was admitted at 1.5 µm. The degeneracy check and the sign gauge then cover a cone of wave
normals of half-angle

$$
\theta_c=\min\!\Big(\arcsin\min\big(1,\tfrac{q_{\max}c}{n_{\rm lo}\omega_{\rm low}}\big),\
\arccos\tfrac{f}{n_{\rm hi}}\Big),
$$

with $q_{\max}$ the grid's corner, $\omega_{\rm low}$ the lowest active frequency,
$n_{\rm lo}$ and $n_{\rm hi}$ the least and largest index, and $f$ the `cutoff_fraction`.
SEP 8 refuses the run if an optic axis lies inside it, or wave normals beyond its sign
bound of 60°. A fine grid with a long-wavelength band edge opens the first term: for BBO
with its optic axis 40° from $z$ and $f=0.05$, $\Delta x=1$ µm gives 36°, 40° and 51° for
active bands that reach 1815, 1981 and 2370 nm, and the last two are refused. The remedy is
a larger $f$, which closes the second term whatever the grid: 1.5 gives 26° to 29° there,
and 0.85 served with the axis along $y$. It also removes light generated at steeper angles, so the
manual gives both formulas (§8). What it cannot reach is left to Q17.

**Where the energy applies (decided).** The author decided on 2026-12-18 that an energy
request on an outside launch applies before the face, measured in the outside medium,
because that is what an energy meter in front of the crystal reads. A launch inside the
crystal, SEP 8's present launch, keeps its request in the crystal's flux. A peak-power or
average-power request, when #1028 adds it, follows the same rule: it is turned into an
energy in the outside medium before the face. The realised energy inside, after the
face, is part of the realised launch (§4.8).

**Sampled launches.** A sampled launch is used as given and never rescaled. It is one of:

- a `FieldPlane` in the outside medium, on a line or Cartesian grid, taken through the
  crystal's input port and its declared entrance face (§5.3), and cut at the mask and at
  the columns evanescent outside, but not at the product box (§4.8);
- branch amplitudes per column and bin inside the crystal, in SEP 8's equal-flux
  normalisation and basis, with the recorded identifier of its gauge (SEP 8 §6.3);
- laboratory $(E_x,E_y)$ per column and bin inside the crystal, projected by SEP 8's
  2×2 inverse of the transverse rows of $F_E$.

The energy of a sampled launch is set before the launch, where the change is visible and
recorded. A fraction of a plane is taken with `Attenuator` in `transport` (§5.5). To reach
a stated energy below the plane's own, the transmission is the stated energy over the
plane's, both in the outside medium before the face, as for an outside launch. Arrays inside the
crystal are the caller's to scale, by the square root of the energy ratio. A launch takes
no energy beside a sampled field, since that would replace a computed energy without a
trace (§10).

The last two need no face. Their convention, optics or internal, is stated with the
array, and their transverse axis is the grid's stored one; they are converted with the
named helpers of conventions §2. A branch array under another gauge identifier is
refused, as SEP 8's resume is.

**Labels and the frame.** SEP 8 decides branch labels and the frame's reference at
$\mathbf q=0$. A beam launched at an external angle need not occupy $\mathbf q=0$. Its
label is still read at $\mathbf q=0$ of each frequency and applied to every column, as
SEP 8 does, and SEP 8's degeneracy check covers the cone the grid admits, which contains
the tilted content.

#### 4.6 Exit to a field plane

At its last plane a crystal run's state is $a(\omega,\mathbf q)$. The exit maps each
propagating column to outside equal-flux amplitudes $b$ by the declared model, then to
field amplitudes $E_{s,p}=b_{s,p}/\sqrt\eta$, then to the stored transverse components

$$
\mathbf E_\perp=E_s\,\hat{\mathbf s}+E_p\cos\theta_a\,\hat{\mathbf q},
$$

in V/m on a Cartesian grid and on a line, in the outside medium. $E_z$ is not stored; it
follows from transversality (§4.2) where it is needed. The crystal state is in the
internal convention on the stored axis $\mathbf k^{(s)}=-\mathbf q$; the s/p frame of each
column is built at the physical $\mathbf q$, and the plane's samples are converted to
the optics convention with the spectrum helpers, which also move the temporal phase
origin to the window centre (conventions §2). The transverse phase origin stays the
first node, as on every spatial plane (§4), so the exit plane is laid out as a free-space
run's plane is and `transport` takes it unchanged. The exit is a pure read of the crystal
file: the record holds the branch tables it needs (§3), and nothing is rebuilt.

Columns with $|\mathbf q|>n_a\omega/c$ are totally reflected. They have no equal-flux
outside basis (§4.2) and need no face solve under either model: their whole energy
$\tfrac{\varepsilon_0c}{2}|a|^2$ is removed from the plane and reported per bin as the
exit's internal-reflection loss. Under the Fresnel model the reflected energy
$|a|^2-|\tau|^2$ of every propagating column is reported too; near the critical angle a
column carries most of its energy into the reflection.

**What the plane carries.** The crystal route removes $\beta_1\omega z$ (SEP 8 §4.8),
through the origin and with no $\beta_0$ term on either grid kind, so the exit plane's
`PlaneReference` has the origin's phase and the delay $\tau_{\rm origin}+\beta_1(z-z_0)$,
each calibrated only where the origin's is: adding a known delay cannot calibrate an
unknown one, so a run launched from the lone uncalibrated plane that §4.8 allows gives an
exit plane that is uncalibrated in the same terms, as `PlaneReference.plus` already gives.
The run's plane-reference record names no frame (§3), so it does not
give this delay by itself; Phase 2 writes the crystal frame's tables into that record (a
constant $\beta_1$, frequency origin zero), so that the reference of a crystal file is read
as any other run's is. Measured in the prototype, which formed the delay from the
record's $\beta_1$: a split run's exit plane has the one run's delay to $10^{-12}$
relative. The exit plane continues the run's axis (§4.8; decided by the author on
2026-12-21): its path origin is the run's axis advanced along the normal by the length
run, $z-z_0$, with the axis's normal and transverse axes, its position $z$ the axis's
plus that length, and no held shift, since a walk-off is in the field. A run launched
from a plane has its first plane member's path as its axis, which the realised launch
records; any other run has the laboratory $z$ axis through the origin at $z_0$. The plane's medium is the outside `SpatialMedium`, and its metric is
resolved there by SEP 34's `SpatialFlux`. Its provenance records the run's configuration
hash, the exit's face and a one-line summary of its report; the full report, per bin, is
returned beside the plane (§5.4), since a `FieldPlane` has no slot that could hold it.

This re-admits what SEP 8 refused because it needs an exit: the far-field and aperture
spectra of the field outside. They are read from the exit plane through `FreeSpace` and
`Aperture` in `transport`, not as statistics of the crystal run (§5.4).

#### 4.7 A linear plate per plane wave

**Geometry.** A plate of thickness $d$ lies between two identical isotropic media of
index $n_a$. In the frame $(x,y,z)$ of the plane that meets it, the beam frame, the
plate's normal $\hat{\mathbf n}$ is turned from $\hat z$ by the tilt angle $\alpha$
about a tilt axis in the transverse plane, right-handed: a positive $\alpha$ about $+y$
turns the normal towards $+x$, and an isotropic plate then displaces the beam towards
$+x$. The plate is a crystal with its own
orientation, relative to the plate frame whose $z$ is $\hat{\mathbf n}$, or an isotropic
medium. Its faces are declared, `"reflectionless"` or `"fresnel"`. It is infinitely wide: its
edges are not modelled.

**The transfer of one plane wave.** Fix $(\omega,\mathbf k)$, with
$\mathbf k=(\kappa_x,\kappa_y,k_z^a)$ in the beam frame. In the plate frame the
wavevector is $\mathbf K=R_p\mathbf k$, with $R_p$ the tilt's rotation, and its tangential
part $\mathbf Q$ is conserved at both faces (§4.1). The plate's problem at
$(\omega,\mathbf Q)$ is SEP 8's: the forward roots $K_{z,j}(\omega,\mathbf Q)$ and branch
vectors of the plate's permittivity in the plate frame. The outside wave at the entrance
is decomposed into s and p relative to $\hat{\mathbf n}$, carried in by the entrance map
$T_{\rm in}$ (2×2), propagated by ${\rm diag}(e^{iK_{z,j}d})$ from face to face, and
carried out by the exit map $T_{\rm out}$. Between identical media the outgoing wave has
the incident $\mathbf k$, so each plane wave's amplitude on the plate's output plane is a
fixed 2×2 multiple of its amplitude on the input plane:

$$
J(\omega,\mathbf k)=P^{-1}\,T_{\rm out}\,{\rm diag}\!\left(e^{iK_{z,j}d}\right)T_{\rm in}\,P .
$$

$P$ is the 2×2 map from the stored beam-frame components $(E_x,E_y)$ of that plane
wave, through its full vector (§4.2), to its s/p amplitudes relative to
$\hat{\mathbf n}$. Because the media on the two sides are the same, the equal-flux
factors of the two faces cancel, and $P$ may act on full field amplitudes. The two faces
see the same outside medium and the same $\mathbf Q$, so they share one overlap $C$
(§4.4): $T_{\rm in}=C^{-1}$ and $T_{\rm out}=T_{\rm in}^\dagger$ under Fresnel faces,
$U_C^\dagger$ and $U_C$ under reflectionless ones. In the beam
frame the plate is therefore diagonal in $(\omega,\kappa_x,\kappa_y)$, a Jones matrix per
column and bin, exact for an infinitely wide plate in a single pass. A column
evanescent outside or inside the plate has no transfer: it is zeroed, and its energy is
reported with the energy removed off the crystal's range (§6.8); a plate whose central column
is evanescent at the carrier is refused, since its reference and displacement are read
there (§5.6). The transfer also needs $K_z^a=\hat{\mathbf n}\cdot\mathbf K>0$, a wave that
travels towards the entrance face. A steep wave can go forwards along the beam and
backwards along a tilted plate's normal: at 40° to the beam, on the side away from the
normal of a plate tilted by 60°, it makes 100° with the normal. It is not evanescent; it
would meet the plate's other face, which this element does not model. Such a wave,
grazing included, is zeroed, its share of the energy is reported by itself
(`back_facing_share`), and a share above $10^{-4}$ is refused. On stored arrays
$J$ is evaluated at the physical $\boldsymbol\kappa=-\mathbf k^{(s)}$ and applied to the
internal spectrum as its elementwise complex conjugate, not its conjugate transpose: the
rule of `solprop.optics.stored_factor`, which applies it to a scalar factor of $\omega$
alone.

**The plate's thickness (decided).** The plate is a face-to-face element with no outside
medium in it: $J$ carries a plane wave from the entrance face to the exit face. Its input
plane is the beam-frame plane through the point where the beam's axis meets the entrance
face; its output plane is the beam-frame plane through the exit-face point
$d\,\hat{\mathbf n}$, opposite the entrance point along the normal. Relative to the input plane, the output plane is advanced by
$d\cos\alpha$ along $z$, and its natural origin is moved laterally by
$d\,\hat{\mathbf n}_\perp$, of length $d\sin\alpha$ along the tilt direction; how that
offset is kept is set by the displacement mode (below). Where either plane passes
through the glass, as a tilted plane does on one side of the axis, the field on it is the
outside field extended by its plane waves; for an infinitely wide plate between identical media
this is exact. The output plane therefore lies inside the glass on one side of the axis: for
BK7, 1 mm, at 30°, the central ray leaves the exit face 0.175 mm beyond it (prototype). An
element placed closer to the plate than its exit face would overlap the glass; that is the
user's geometry to respect, not something the plate can check. Untilted, the plane advances by $d$ and each eigenpolarisation gains the
phase $K_{z,j}d$. A tilted plate advances the plane by $d\cos\alpha$, less than $d$; the
longer path in the glass is in the phase, not in the advance. The `FreeSpace` elements
around a plate measure the outside medium alone: a plate mounted directly between two
crystals needs no `FreeSpace` beside it, and a plate in a gap of length $L$ between two
planes stands with `FreeSpace` legs that sum to $L-d\cos\alpha$. The author decided this on
2026-12-20 (Q13, decided).

**An isotropic plate.** With an isotropic plate of index $n$ and reflectionless faces, $J$ is
the scalar

$$
J=\exp\!\Big[i\,\tfrac{\omega}{c}\,d\,\sqrt{n^2-n_a^2\sin^2\Theta}\,\Big],
\qquad \cos\Theta=\hat{\mathbf n}\cdot\hat{\mathbf k},
$$

the phase $K_zd$ between the faces, with $K_z=\sqrt{n^2\omega^2/c^2-|\mathbf Q|^2}$ and
$|\mathbf Q|=n_a(\omega/c)\sin\Theta$ the conserved tangential wavenumber of a plane wave
at the angle $\Theta$ to the normal. In a glass that absorbs (§4.4) $K_z$ is the complex
root with $\mathrm{Im}\,K_z\ge0$, so that $J$ attenuates each wave by
$e^{-d\,\mathrm{Im}K_z}$; the energy absorbed is reported as a specified loss, and the
delay and displacement use $\mathrm{Re}\,K_z$. With Fresnel faces it gains the product of the two
faces' s or p transmissions in the plate's s/p basis, and is no longer a scalar off
normal incidence.

**What emerges.** Nothing is put in by hand:

- the group delay of each eigenpolarisation from the input plane to the output plane,
  $\partial_\omega\arg J$; untilted, $d\,n_{g,j}/c$ with $n_{g,j}$ its group index. For an
  isotropic plate at a fixed external angle $\alpha$, differentiating $K_zd$ at fixed
  $\alpha$ gives
  $\tau=d\,\big[n\,n_g-n_an_{g,a}\sin^2\alpha\big]/(c\,n\cos\beta)$, with $\beta$ the
  refraction angle, $n_a\sin\alpha=n\sin\beta$, and $n_{g,a}$ the outside medium's group
  index: exactly half the extra delay of the internal-reflection satellite below, whose
  phase exceeds the main pulse's by $2K_zd$;
- the effective thickness of a tilted plate, through $K_{z,j}(\omega,\mathbf Q)$ at the
  central $|\mathbf Q|=n_a(\omega/c)\sin\alpha$;
- the lateral displacement: $-\partial_{\boldsymbol\kappa}\arg J$ at the beam's centre,
  relative to the output plane's natural origin $d\,\hat{\mathbf n}_\perp$, plus that
  origin's offset. For the isotropic plate above, differentiating the phase with respect
  to the angle at $\Theta=\alpha$ and using $n_a\sin\alpha=n\sin\beta$ puts the beam
  $d\tan\beta\cos\alpha$ from that origin, back towards the input axis, so that relative
  to the input axis it is displaced by
  $d\sin\alpha-d\tan\beta\cos\alpha=d\sin(\alpha-\beta)/\cos\beta$ normal to the beam, in
  the plane of incidence (V9);
- the walk-off of an extraordinary or biaxial branch, through
  $\partial K_{z,j}/\partial\mathbf Q$ (SEP 8 §4.7);
- polarisation mixing, where the plate's eigenpolarisations are not the beam's axes;
- under Fresnel faces, the transmission of each polarisation at its angle.

**The affine phase.** For a millimetre plate $\arg J$ at the reference frequency is of
order $10^4$ rad, and its frequency derivative a delay of picoseconds, which would move
the pulse out of its window. As `FreeSpace`'s frame term and `SpectralTransfer`'s
calibration do, the plate removes from the whole field the affine phase
$\phi_0+\omega\tau_0$ of a declared reference (one eigenpolarisation at the central column,
or a stated group delay) and adds it to the plane's `PlaneReference`, so that
`FieldPlane.absolute` stays exact. The differential delay between the polarisations stays
in the field. The reference branch must be named, not found from the eigenvalues, whose
phases are known only modulo $2\pi$ and which coincide for some multi-order plates; the
prototype names it by speed, slow or fast, and whether it should be named by
polarisation or role instead is Q15. The plate's eigen-axes $R(\psi)$ are taken at the
carrier; a monoclinic or triclinic plate whose axes disperse would need them per bin.

**Wrap inside the plate.** The window is periodic in time and in space, and what the
plate leaves in the field (each other branch's delay relative to the reference, and
under `"window"` the whole lateral shift) can move content by a whole period and bring
it back unseen: a delay of exactly one period changes the transfer between adjacent bins
by $e^{2\pi i}=1$, and a narrow replica lands on the reference pulse with nothing in the
collar. An edge test on the output cannot see it.

The plate therefore finds how far each plane wave moves by itself. Every sample
$(\boldsymbol\kappa,\omega)$ and branch has its own delay and displacement between the two
planes, the derivatives of $\phi_j=K_{z,j}d-\boldsymbol\kappa\cdot\hat{\mathbf n}_\perp d$ in
$\omega$ and $-\boldsymbol\kappa$. They need no difference between samples: for a lossless
branch the group velocity is the energy flux over the energy density, so in the plate's
frame, from the fields that the solve already holds,

$$
-\frac{\partial K_{z,j}}{\partial\mathbf Q}=\frac{\mathbf S_\perp}{S_z},\qquad
\frac{\partial K_{z,j}}{\partial\omega}
=\frac{\varepsilon_0\,\mathbf e\cdot\partial_\omega(\omega\varepsilon)\,\mathbf e+\mu_0h^2}
{2S_z},\qquad \mathbf S=\mathbf e\times\mathbf h,
$$

and the chain rule through $\mathbf Q(\boldsymbol\kappa,\omega)$ gives them in the beam's.
Less the delay and shift removed or held, each is compared with half the window less its
collar or edge band, which is what a pulse at the window's centre can move and stay
inside. The plate warns when more than $10^{-6}$ of the energy moves by more, in time
(`WindowDelayWarning`) or in space (`WindowShiftWarning`), and names the share, the
wavelength where most of it lies, and the move.

No mean is taken over colours or directions, because either can hide the motion. 800 and
400 nm pulses of equal energy, through BK7 that delays the second by one period (508 fs),
land on each other while nothing moves at the carrier. Two equal beams crossing at
$\pm0.1526$ rad leave an untilted $n=1.5$ plate 0.98 mm thick 100 µm either side; in a
window of 100 µm each lands on the other, while their mean direction does not move and the
output's edge band holds $3\times10^{-6}$. The test is on energy and not on the largest
delay, because a spectrum's empty wings are delayed by more than the window in standard
plates. From the index models: a 30 fs pulse at 800 nm through 3 mm of quartz is spread by
112 to 127 fs whether bins are counted down to $10^{-3}$ or $10^{-12}$ of the strongest,
but with a flat background at $10^{-8}$ of the peak the largest delay is 3.0 ps, on
$4\times10^{-7}$ of the energy. It is a warning and not a refusal because it does not
look at where in the window the light is: a plate may over-correct. An $x$ pulse left
130 fs late in a window of $\pm200$ fs, moved by calcite 0.380 mm thick 230 fs ahead of
the $y$ reference, lands at $-100$ fs, past the $y$ pulse, correctly and with a warning;
the separation agrees with the closed form to $9.6\times10^{-5}$ (the third-order
dispersion over the 30 fs band). In the other direction, a pulse near the window's end
can leave it by a shorter move without a warning, and a part of the field weaker than
$10^{-6}$ is not warned of; the report gives the shares (`late_share`, `far_share`) in
every case. The same holds in space.

A test of where the light lands was built first and dropped. Moving each branch at its
carrier delay missed the second colour; splitting the spectrum into bands to follow the
colours broadens a short pulse in a long window, which refused a valid 3 mm calcite plate
and needed more thresholds than it removed.

*In space* the plate also refuses, for the beam as a whole. Before it solves, it moves each branch's content,
unwrapped, by the branch's displacement at the carrier and the input's mean
$\boldsymbol\kappa$, less the shift held or removed (all of it under `"window"`), and
refuses when the share landing outside the spatial window less its edge band exceeds
$\max(\text{edge\_tolerance},$ the share there before$)$, or the share carried past the
window's edge itself exceeds `edge_tolerance`, both counted as at the hand-over
(§4.8; `wrap_share_space`). A radial plane holds no displacement. The output edge test
stays, to catch spreading. Beams that part about their mean pass this test, and the
warning above is what reports them.

Measured in the prototype: calcite with its axis in the face, input at 45°, $d=0.8414$ mm,
whose branches part by one period ($5.099\times10^{-13}$ s), warns, and is silent with one
branch occupied and referenced; in a window of three periods the branches part by
$5.09912\times10^{-13}$ s against $d\,\Delta n_g/c$ to $4.2\times10^{-5}$ relative. A
stated reference delay one period from the pulse's, BK7 1 mm, warns, and in a window of
three periods moves the pulse by the period to $9.3\times10^{-5}$. The second colour above
warns at half the energy and at $10^{-5}$ of it. The crossed beams warn at a share
of 1.000, and in a window four times wider not at all ($3\times10^{-30}$); in 3.5 mm,
referenced to the axis, which delays each by 91 fs more, they warn in time in a window of
145 fs and not in one of 544 fs. The delay and displacement of single plane waves agree with
central differences of their phase to $3\times10^{-7}$ and to $10^{-7}d$, for tilted BK7,
calcite and a biaxial medium at random angles. BK7 at
0.5 rad, $d=1.615$ mm, a shift of one window (0.300 mm) under `"window"`: refused at
1.000, admitted under `"origin"`, and in a window four times wider the centroid moves
300.0116 µm against the closed form's 300.000 µm ($3.9\times10^{-5}$). Four existing
calcite cases had been wrapping a branch round a 400 fs window unseen; their windows now
hold the differential delay.

**A branch degeneracy.** The reference branch's delay and displacement are derivatives
of one speed-ordered branch's phase, and where two branches meet (a biaxial optic axis,
a conical point) neither root has a unique derivative: for
$K_\pm(q)=K_0+aq\pm b|q|$ the centred difference gives $a$ for both roots at every step,
while the one-sided slopes are $a\pm b$. The plate therefore also forms one-sided
differences, in frequency and in $\boldsymbol\kappa$, and refuses the branch-based
reference when they disagree by more than $10^{-3}$ (as a group index and as an angle),
a hundred times the one-sided truncation of a smooth branch ($h/n\approx7\times10^{-6}$
in $\kappa$); a cone narrow enough to pass leaves the displacement ambiguous by less than
$10^{-3}d$, about 1 µm per mm. The user then states the reference group delay and takes
`displacement="window"`. The Jones transfer $J$ is unaffected: it is well conditioned on
the axis (below, Q4); only the choice of reference fails. The report of a plate so
admitted gives the branches' delays and displacements as undefined (NaN), not the
centred differences. Measured in the prototype, a
biaxial medium of indices 1.5, 1.6, 1.7: 0.125 on the axis, refused under every
branch-based or held reference and admitted with a stated delay under `"window"`;
$3.9\times10^{-3}$ at $10^{-4}$ rad from the axis (refused), $4.0\times10^{-4}$ at
$10^{-3}$ rad and $4.5\times10^{-5}$ at $10^{-2}$ rad (admitted); a c-cut uniaxial plate on
its axis, whose splitting is quadratic, $7.1\times10^{-6}$, both displacements exactly 0.

**The lateral displacement (Q3, settled).** The reference branch's displacement at the
carrier, relative to the input axis, is the offset $d\,\hat{\mathbf n}_\perp$ of the
output plane's natural origin plus the part of $\arg J$ linear in $\boldsymbol\kappa$:
$d\sin(\alpha-\beta)/\cos\beta$ in all for an isotropic plate, 0.19 mm for a 1 mm plate
of index 1.5 in air at 30°.

Besides its path origin (`PlaneGeometry.origin`, the point its path runs through), a
plane carries a held transverse shift in its own axes (`PlaneGeometry.held` in the
prototype; its name and home are Q20). The beam's true lateral position is the path
origin plus the held shift plus its position in the window. Where a plate puts its
displacement is then a storage choice with no physical effect, except under
`"recentre"`, which is a physical move: no element reads the storage. Every element that
depends on position acts about the path axis, not about the window centre (§4.8,
decided by the author on 2026-12-21), so a lens, an aperture, a mask or a tilt
downstream sees the beam where it is in either storage, and a receiving crystal run
places it at its laboratory position (§4.8). `displacement` takes three values:

- `"origin"`, the default: the whole displacement is added to the plane's held shift,
  not to its path origin, and the linear part is removed from the field, which keeps the
  beam centred in its window; `transport` adds the displacement to the held shift, and
  the advance $d\cos\alpha$ to the plane's position, as it adds a removed delay to the
  reference. What stays in the field is the rest: the lateral colour and, in a
  birefringent plate, the other branch's walk-off relative to the reference branch. A
  later `Mirror` must carry the held shift into its reflected axes.
- `"window"`: the held shift is unchanged and the field holds the whole displacement,
  $d\,\hat{\mathbf n}_\perp$ included; it needs a window sized for the shift. The beam
  is where it is under `"origin"`; only the bookkeeping differs.
- `"recentre"`: the linear part is removed from the field as under `"origin"`, and the
  displacement is recorded nowhere: the beam leaves on the input beam's axis (the input
  axis, unless the input already holds a shift), as after an ideal realignment that puts
  it back there. This is a physical move, and the plate's report
  says so and gives the distance removed. The other branch's walk-off relative to the
  reference branch and the lateral colour stay in the field.

Measured in the prototype for BK7, 1 mm, 30°: the reported shift 0.196 mm agrees
with the closed form to $3\times10^{-11}$ relative; under `"window"` the beam's centroid
agrees with a ray trace to $3.4\times10^{-6}$ relative, the lateral colour, and under
`"origin"` the displacement the plane holds (in the prototype, `PlaneGeometry.held`)
moves by that centroid to $10^{-18}$ m. $J$ relates the
entrance-face plane to the exit-face plane, each referred to its own face point; held in
the input's window, whose origin stays on the input axis, the element is
$J\,e^{-i\boldsymbol\kappa\cdot\hat{\mathbf n}_\perp d}$. Applying $J$ to the window's
field without that factor puts the centroid $d\sin\alpha$ off the ray trace (measured in
the prototype): the translation $d\,\hat{\mathbf n}_\perp$ is a change of origin, not a
motion of the beam. A crystal run that receives the plane places it at its true lateral
position, path origin plus held shift, relative to the run's axis (§4.8), so `"origin"`
and `"window"` launch the same state, and the beam's offset from any other member of the
launch is the physical one.

**Conditioning near an optic axis.** Where $\mathbf K$ lies near an optic axis of the
plate, the two forward roots nearly coincide and the individual branch vectors are
ill-defined, while $J$ is not: it depends only on the forward invariant subspace and on
the restriction of $K$ to it. The recommended form computes $J$ without branch vectors.
Take the $G$-orthonormal basis $W$ of the forward subspace that SEP 8's Ritz step forms
before its final diagonalisation, form the 2×2 restriction $K_W$, and use

$$
J=P^{-1}\,\mathcal T_{\rm out}(W)\,e^{iK_Wd}\,\mathcal T_{\rm in}(W)\,P,
$$

with the face maps written in the basis $W$. A change $W\to WQ$, $Q$ unitary, changes
the three middle factors by $Q^\dagger$ and $Q$ in pairs that cancel; for reflectionless faces
this uses the covariance of the polar factor (§4.3), for Fresnel faces
$C(WQ)=C(W)\,Q$. SEP 8's sign gauge therefore drops out of the plate. The forward subspace
stays well defined as long as the forward and backward pairs are separated, which holds
away from grazing.

Measured for this draft (Part III): near and on an optic axis, including the conical
point of a biaxial crystal, the condition numbers of the branch matrices stay below 2,
and $J$ built from SEP 8's forward branches, from raw eigenvectors, from the subspace
form above or from the slab's matrix exponential agrees with a 40-digit reference to
$8\times10^{-12}$ for a 1 mm plate, the rounding of the phase $K_{z,j}d$. Sign flips and
random phases of the branches change $J$ by less than $10^{-15}$, and so, in the 4×4
form, does an arbitrary basis of the backward pair, which the overlap form never needs. Either form may therefore be used; the subspace form is kept as the
one that never separates the branches.

**A wedge pair.** Two wedges of one crystal, cut with one orientation and mounted with
their outer faces parallel, are optically a plate whose thickness is set by their
relative translation: their inner face lies between identical media. This is how the
translating-wedge birefringent interferometer of Brida, Manzoni and Cerullo [8] sets its
delay, $\tau=(d_A-d_B)\,\delta_{eo}$ with $\delta_{eo}=1/v_{ge}-1/v_{go}$, from a fixed
plate $A$ and a wedge pair $B$ whose optic axis is crossed with $A$'s, followed by a wedge pair $C$ whose
axis lies along the beam [8, 9]. Each block is a plate of this section; the thin tilted
air layer between the wedges of a pair, and its Fresnel loss, are not modelled.

**Single pass.** The waves reflected inside the plate are dropped. Their first
contribution to the transmitted field is a satellite with energy $R_{\rm in}R_{\rm out}$
of the pulse, about $4\times10^{-3}$ at $n=1.66$. On a branch that returns as itself its
phase exceeds the main pulse's by $(K_{z,j}^+-K_{z,j}^-)d$, with $K_{z,j}^-$ the backward
root at the same $\mathbf Q$. The permittivity is even in $\mathbf K$, so
$K_{z,j}^-(\mathbf Q)=-K_{z,j}^+(-\mathbf Q)$, and the forward solve gives it:

$$
\Delta\phi_j=\left[K_{z,j}^+(\mathbf Q)+K_{z,j}^+(-\mathbf Q)\right]d .
$$

This is twice the forward phase where the optic axis lies in the face or along the normal,
or $\mathbf Q=0$, and not in general: for indices 1.5 and 1.7, the axis at 45° to the
normal in the plane of incidence and $Q=0.5\,\omega/c$, the roots are 1.449044 and
$-1.573558$ in $\omega/c$, and twice the forward delay is 4.1 % low. The report takes the
derivative of $\Delta\phi_j$ per branch, and assumes no conversion between the branches at
the reflections, where a pulse of mixed delay would result. For an isotropic plate
$\Delta\phi=2K_zd$, so the delay is $\partial_\omega(2K_zd)$
at the beam's fixed external angle, $2d\,\big[n_g-(n_an_{g,a}/n)\sin^2\alpha\big]/(c\cos\beta)$,
with $n_{g,a}$ the outside medium's group index (for a non-dispersive outside medium,
$2d\,(n_g-n\sin^2\beta)/(c\cos\beta)$); the
non-dispersive estimate $2nd\cos\beta/c$ is about 10 ps for a millimetre at $n\approx1.6$.
A tilted plate also displaces the satellite laterally: $-\partial_{\boldsymbol\kappa}(2K_zd)$
puts it $2d\tan\beta\cos\alpha$ from the main beam, normal to the beam in the plane of
incidence, on the side towards which the beam advances along the face (0.61 mm for a
1 mm plate of index 1.5 in air at 30°). It is reported, not propagated (§4.9).

**Grids.** On a line grid every plane wave has $\kappa_y=0$. A tilt about the $y$ axis
keeps every $\mathbf K$ in the plate's $x$–$z$ plane of incidence and is admitted for any
plate orientation; a tilt about any other axis would create $\kappa_y\ne0$ and is
refused.

**Radial grids: the azimuthal approximation.** A radial plane holds the order-zero Hankel
spectrum, one amplitude per $|\boldsymbol\kappa|$ and frequency, times at most two
$(x,y)$ Jones components that are the same across the beam (`SpatialState`). A transfer
is exact there only if it is the same 2×2 matrix at every azimuth $\varphi$ of a ring
$|\boldsymbol\kappa|$. An untilted isotropic plate with reflectionless faces is; a birefringent
plate is not, for two reasons. The extraordinary $k_{z,e}$ depends on the direction of
$\boldsymbol\kappa$ relative to the optic axis: for an axis along $x$ in the plate's plane,
paraxially,

$$
k_{z,e}\approx n_ek_0-\frac{\kappa_y^2+(n_e/n_o)^2\,\kappa_x^2}{2n_ek_0},
$$

a weak astigmatism, a $\cos2\varphi$ term. And where the optic axis is oblique to the
beam, the extraordinary beam walks off sideways (SEP 8 §4.7), a shift that no
axisymmetric field holds. An isotropic plate with Fresnel faces has a smaller defect of
the same kind: s and p, azimuthal and radial off axis, transmit differently, at order
$\theta^2$.

A plate on a radial grid uses one matrix per ring, the ring's own polarisation change
averaged over the azimuth, with the ring's mean transmitted energy:

$$
J_{\rm rad}(\omega,|\boldsymbol\kappa|)=U\,H,\qquad
U=\operatorname{polar}\left\langle J\right\rangle_\varphi,\qquad
H=\left[\frac{\left\langle(MP)^\dagger MP\right\rangle_\varphi}
{1+q^2/2k_z^{a2}}\right]^{1/2},
$$

with $\operatorname{polar}$ the unitary polar factor (§4.4), $M=T_{\rm out}\,
{\rm diag}(e^{iK_{z,j}d})\,T_{\rm in}$, and $\langle\cdot\rangle_\varphi$ the mean over the
ring. $U$ is the unitary matrix nearest the ring's matrices in the mean square. Where the
phases vary little round the ring it gives each eigenpolarisation, on the plate's
transverse eigen-axes at $\boldsymbol\kappa=0$, its own phase averaged over the azimuth,
$\bar\phi_j=\langle K_{z,j}d\rangle_\varphi$. $H$ makes the transmitted vector flux of a ring
the azimuthal mean of the exact one, for every input. Reflectionless faces have a unitary
$M$ and $\langle P^\dagger P\rangle_\varphi=1+q^2/2k_z^{a2}$, so $H=1$ and the flux is
conserved, whatever the retardance; with Fresnel faces the energy missing is the
reflected energy.

The averaged phases alone, put on fixed axes, would not do. With the optic axis along the
beam the eigenpolarisations are radial and azimuthal, there are no fixed axes to choose,
and the ring's matrix is by symmetry a multiple of the identity: the diagonal matrix of
the two phases is a waveplate along an arbitrary axis, with $\sqrt2$ times the field error
at small retardance. Averaging the diagonal elements' magnitudes on fixed axes, as the
prototype first did, loses flux that no face reflects: a fraction 0.405 is kept at a
half-wave retardance ($4/\pi^2$; 0.364 with 16 azimuths), and 0.989 at 0.3 rad. $U$ has
neither fault, and costs at most a slightly larger field error: 0.1499 against 0.1495 at
0.3 rad, 1.41 against 1.19 at half-wave, where no single matrix stands for the ring and
the warning fires. At that point $\langle J\rangle_\varphi$ is singular and $U$'s sign
changes with frequency across it. At
$\boldsymbol\kappa=0$ it is exact at every frequency: the retardance (chromatic and
multi-order included), the polarisation conversion of a waveplate at any angle $\psi$,
and the group delay of each polarisation. A scalar input becomes a two-component state
where the plate creates a $y$ component, as `PolarisationTransform` does. What it drops
is the $\varphi$-dependent remainder: the astigmatism between e and o, the walk-off, and
the off-axis turning of the eigenpolarisations. The element computes the error from the
plane's own occupied spectrum and reports it: the rms relative field error itself, as the
spectrally weighted $L^2$ distance between $J_{\rm rad}$ and the exact per-plane-wave $J$
on each ring, by a quadrature over $M$ equally spaced azimuths, which is exact for
harmonics up to order $M-1$ of the integrand; and, beside it, the walk-off displacement over the beam's
rms radius. By Parseval's theorem the distance is the field error, not a bound. It holds
all three terms; a bound from the dropped phases and the walk-off alone would miss the
turning of the eigenpolarisations, which is the whole error of a plate with its optic
axis along the beam (both phases independent of $\varphi$, no walk-off, but
eigenpolarisations radial and azimuthal off the axis). The dropped phases are of low
order in $\varphi$ (order 2 for the astigmatism, 1 for a linear walk-off), but the
integrand $|J_{\rm rad}-J|^2$ contains exponentials of them, whose harmonics reach far
higher orders once the dropped phase is not small: an omitted astigmatic phase
$2\pi\cos2\varphi$ is a multiple of $2\pi$ at all eight azimuths $2\pi m/8$, so the
eight-point estimate of its error vanishes, while the converged rms field error is about
1.25. A fixed $M$ is therefore not enough. The quadrature is
converged: $M$ starts at 8 and doubles until the estimate changes by less than 10 % of
itself or of the warning level, whichever is larger; if $M=128$ is reached unconverged,
the element warns with the last estimate and says so. The same quadrature gives
$\langle J\rangle_\varphi$ and $H$. The prototype used a fixed $M=16$, at a cost of $16\,n_r$ exact solves per
bin, that of a Cartesian plane of $16\,n_r$ columns; in every case of V22 the dropped
phase was small; where the converged rule stops for those cases is checked in Phase 3.
It agreed with a Cartesian reference to better than 10 % in every case of V22. The
element warns above $10^{-3}$ (Q12, settled). A tilted plate on a radial grid is refused:
its common displacement alone moves the beam off the axis.

Sizes, computed for this draft (Part III) for untilted plates at 800 nm with Gaussian
beams of 1 to 2.5 mm radius and 0.2 to 3 mm thickness of MgF₂, quartz and calcite:
with the optic axis in the plate's plane, the usual compensator or waveplate cut, there
is no walk-off and the rms field error of the approximation is at most $2.5\times10^{-5}$
(calcite, 3 mm, 1 mm radius) and $2.4\times10^{-6}$ for quartz and MgF₂. Only the
extraordinary component carries the dropped astigmatism, so these figures are for a
field along the extraordinary axis; for each eigenpolarisation they do not depend on
$\psi$, and the field error scales with the extraordinary component's share. Measured in
the prototype for calcite, 3 mm, input along $x$: $2.48\times10^{-5}$ at $\psi=0$ and
$1.75\times10^{-5}$ at $\psi=45°$, in the ratio $1/\sqrt2$. With the optic axis at 45° to
the beam the error is the walk-off over the beam's $1/e^2$ radius, $d\tan\rho/w$:
$1.15\times10^{-3}$ for 0.2 mm of quartz at 1 mm radius (measured in the prototype,
against $1.16\times10^{-3}$ from the closed form), $2.1\times10^{-2}$ for 0.2 mm of
calcite, and 0.3 for 3 mm of calcite. What remains for the in-plane axis is the $\cos2\varphi$ astigmatism: the
azimuthal means of the two polarisations' curvatures differ only at second order in
$n_e-n_o$, so giving the extraordinary wave the ordinary wave's increment in
$|\boldsymbol\kappa|$ changes the error by less than its quoted digits. Keeping only the
outside medium's diffraction over the thickness, $e^{iK_z^ad}$ with
$K_z^a=\hat{\mathbf n}\cdot\mathbf K$, times the plate's phase relative to it at
$\boldsymbol\kappa=0$, raises it to $2\times10^{-4}$, the plate's extra diffraction, which
the approximation keeps exactly. These errors are distances between $J_{\rm rad}$ and
$J$ on each ring, which a common phase that depends on $|\boldsymbol\kappa|$ alone leaves
unchanged; they were measured against the outside medium's phase over $d$ and hold for
the face-to-face $J$.


#### 4.8 Hand-over between stages

A receiving run needs the following from a plane.

- **The basis**: what the columns are, in the plane's kind, units and medium (SEP 31
  §4.1). An exit plane is an ordinary Cartesian or line plane in the outside medium, so it
  enters the existing `transport` and `couple`.
- **The frame**: the plane's laboratory axes. A receiving crystal's
  `CrystalOrientation` is stated relative to the plane's axes, which become the crystal's
  laboratory frame. This fixes the sign of $d_{\rm eff}$ across stages: a second crystal
  turned by π about $z$ is a different orientation, and in a walk-off-compensating pair it
  back-converts the harmonic, as #1018 records from a run on SEP 8's branch. Of a
  plane's geometry the receiving run reads only the transverse positions of its plane
  members (below): its $z$ restarts at 0 whatever the sender's plane position. A tilt by
  `Alignment` is a phase on the samples, so it is kept and the beam enters tilted. A
  `Mirror` turns the plane's axes, and the crystal's laboratory frame is then the turned
  one.
- **The time origin (Q2, settled)**: the plane's `PlaneReference`. The receiving run has
  its own `CrystalFrame`, which must be stated, since a plane member has no branch label;
  it takes the plane's reference as its time origin and uses the samples unshifted, so
  that each of its planes has the reference $\text{plane reference}+\beta_{1,B}(z-z_0)$.
  This is SEP 31's coupling origin, and it needs no further mechanism. A second plane
  member with another reference is re-referenced to the first by the exact factor
  $e^{i(\Delta\phi+\omega\Delta\tau)}$ in the optics convention; inside and external members combined
  with a plane member are timed from the plane's $t=0$. The difference is known only
  where both references are calibrated (`PlaneReference` records which of its phase and
  delay are), so plane members are combined only when the phase and delay of each are
  calibrated; a member whose phase or delay is not calibrated cannot be re-referenced and
  is refused.
- **Positions across a hand-over (decided).** Positions are laboratory positions: how a
  plane stores a displacement has no physical effect, through any `transport` element
  (below) or at a hand-over. A plane's beam lies at its path
  origin plus its held shift plus its position in the window (§4.7). A crystal run's
  transverse axis is the path axis of its first plane member, the line through that
  member's path origin along its normal; a run without plane members keeps its own axis,
  as today. The first plane member defines the axis, so member order matters when the
  plane members' path origins differ transversely: with A's path 60 µm from B's, an
  external pump requested on the axis lies on A's path in `A + B + pump` and on B's in
  `B + A + pump`, 60 µm apart relative to A (measured in the prototype to $10^{-9}$
  relative; decided by the author on 2026-12-21, with no new argument). A run's exit
  plane continues its axis (§4.6): its path origin is the axis advanced by the length
  run, so a later stage's exit and a plane that bypassed that stage meet on one plane at
  their true transverse offset (measured: a second stage launched on a path 40 µm off the
  first's exits 40 µm off it, and a free-space bypass of the second stage is placed
  $-40$ µm from the second exit's axis to $10^{-9}$ relative; with the exit's origin at
  zero, as before, the pair was refused as lying the stage's length apart along the
  normal). Every plane member, the first included, is translated into the window by
  $\Delta\mathbf r_\perp$, its held shift plus the transverse difference of its path
  origin from the first member's, so that $\Delta\mathbf r_\perp$ is the member's
  position less the run's axis, in the plane's transverse axes. The translation is the
  exact $e^{-i\boldsymbol\kappa\cdot\Delta\mathbf r_\perp}$ in the optics convention,
  which moves the content by $+\Delta\mathbf r_\perp$. The translation is periodic, so
  content moved past an edge comes back inside unseen. Each node of the member is moved
  unwrapped by $\Delta\mathbf r_\perp$, and the share of the member's energy whose moved
  node lies outside the window less its edge band (the union over the axes, so that a
  corner counts once) must not exceed $\max(10^{-4},$ the share outside it before the
  move$)$. That allowance lets a beam that reaches into the edge band move inwards, but the
  light in the band before the move need not be the light outside after it. On a line of
  period 2.4 mm moved by $+0.48$ mm, a lobe with 2 % of the energy moves from $-1.14$ mm
  out of the band while one with 1 % moves from $+0.94$ to $+1.42$ mm and wraps to
  $-0.98$ mm: the share falls from 2 % to 1 % and the edge band is empty. The share whose
  moved node lies past the edge of the whole window, all of which wraps, must therefore
  not exceed $10^{-4}$ whatever lay in the band before. The same two rules hold in time, for
  a re-referencing delay. Light that fills the window cannot be moved under the second
  rule: a delay by a fraction $f$ of the window wraps the fraction $f$ of a continuous
  wave, and is refused above $10^{-4}$. The translated content is then checked against the window's edge band as
  `FreeSpace` checks it. A test on the centroid alone is not enough: two equal lobes at
  $\pm0.8$ mm on a line of period 2.4 mm, moved by $+0.8$ mm, have their unwrapped
  centroid at $+0.8$ mm, inside a limit of 1.08 mm, and an edge share after the move of
  $4\times10^{-12}$, while half the energy has wrapped (measured in the prototype: a
  crossing share of 0.49999999999788, refused). External and inside
  members (`CrystalLaunch.external`, `branch`, `fields`, `sampled`) sit at their
  requested positions relative to that axis. To model a pump realigned onto a displaced
  signal, the user places the pump at the displacement the plate reports, or re-centres
  the signal first (`displacement="recentre"` or `Recentre()`, §5.5).

  The rule this replaces dropped each member's origin. It lost the physics wherever a
  displaced plane member met a member placed by request. In the second stage of a NOPA, the first stage's signal crosses a
  tilted `LinearPlate`, 1 mm at 30°, and is displaced by 0.19 mm, and a fresh pump is
  launched from outside on the axis. Under the old rule the two were 0.19 mm apart under
  `displacement="window"` and coincident under the default `"origin"`, so a storage
  choice changed their overlap and the conversion; under this rule they are 0.19 mm
  apart under both. A shift common to every member, such as a lone plane member's held
  shift, changes nothing in a transversely uniform crystal but moves the beam off the
  window centre; `Recentre()` before the hand-over keeps it centred.

  **Elements that depend on position (decided by the author on 2026-12-21).** A
  `ThinLens`, `Aperture`, `TransmissionMask` and `Alignment`'s tilt act about the path
  axis: an element centred at $\mathbf c$, in the plane's own axes relative to the path
  axis ($(0,0)$ by default), acts at window position $\mathbf c-\mathbf h$, $\mathbf h$
  the held shift. This is exact: a lens decentred in the window is the centred lens
  times a linear phase and a constant, and an aperture or mask is evaluated at shifted
  coordinates. A tilt about the path axis differs from one about the window centre by
  the constant phase $k\,\boldsymbol\theta\cdot\mathbf h$, which matters between plane
  members launched together. Before this rule the elements acted about the window centre
  and ignored the held shift, so the storage mode did change the physics through them: a
  1 mm BK7 plate at 0.5 rad ($\Delta=185.76$ µm) before a `ThinLens(0.1)` left the beam
  with a mean transverse wavenumber $k\Delta/f=1.459\times10^4$ rad/m under `"window"`
  and 0.12 rad/m under `"origin"`; `Recentre()` after the lens gave fields 1.29 apart
  (relative), after a 5 mrad `Alignment` tilt 0.97, and V26's launch with a
  `ThinLens(0.5)` inserted 0.24. With the rule the two storages agree through each
  element to the screen's own sampling error (V26).

  A lens, aperture or mask on the path axis that meets a beam off it is usually a
  mistake, so `transport` warns (§5.5, `OffAxisWarning`), naming the element that
  displaced the beam when it knows it, and saying how to centre the beam (`Recentre()`,
  `displacement="recentre"`), keep the shift (a stated `centre`), or silence the warning.

  Every other input port, a guide's or a free-space run's, acts about the path axis too.
  `couple` compares the plane's path
  (origin, normal and axes) with the port's, not its held shift; it translates the field
  by the held shift into the port's coordinates, once, by the same
  $e^{-i\boldsymbol\kappa\cdot\mathbf h}$ and under the same wrap rule as a hand-over,
  before it projects onto a guide's modes or takes the samples as they are
  (`same_basis`), so that a displaced beam couples alike under `"origin"` and `"window"`. Before this rule the same beam was refused under `"origin"`
  (its held shift differed from the port's) and admitted under `"window"`. Measured in the
  prototype, BK7 0.5 mm at 0.1 rad ($\Delta=16.94$ µm) into a 75 µm argon capillary, 4
  modes: the complex amplitudes under the two storages agree to $1.0\times10^{-16}$
  relative, efficiency 0.822166 in both; after `Recentre()` to $3.2\times10^{-15}$,
  efficiency 0.99942. `couple` warns (`OffAxisWarning`) when a plane holding a shift
  meets a port on the axis under a model other than `same_basis`; it cannot tell a shift
  stored in the window from a deliberate one, so a plate's shift kept under `"window"`
  couples without a warning, and only the warning depends on the storage (Q22). The port
  sits at its own path origin: `input_port()` takes no geometry, and a plane whose path
  has been advanced (a crystal exit's origin is $(0,0,L)$, and every gap and plate moves it
  on) is declared in the port's coordinates through `transport`'s output geometry,
  `transport(plane, [lens, FreeSpace(gap)], geometry=port.geometry)`; the declared plane
  is trusted, with no check that the path arrives there (Q22). A plane on another path is
  refused, and the message names both origins.

  Plane members must lie on one plane. A tilted plate's output plane is $d\cos\alpha$
  downstream of its input (§4.7), so a member that bypasses the plate is transported to
  the same plane, by `FreeSpace` of $d\cos\alpha$ or an untilted plate of that thickness,
  before the members are combined.

  Refused, each by name: plane members whose axes or normals differ, since a turned
  frame is not a translation; path origins that differ along the normal by more than
  $10^{-9}$ m (below); a translation that moves more of the member's energy outside the
  window less its edge band than its budget (above), since the periodic translation
  would wrap it back in; one that carries more than $10^{-4}$ of it past the window's edge,
  whatever its share in the band before: on a line of half-width 1.2 mm, whose period is 2.4 mm, the edge test
  alone admitted a held shift of 2.4 mm with the centroid at 0 and one of 5.0 mm at
  +0.2 mm, and launched two members with path origins 4.8 mm apart on top of each other;
  a translation that puts in the window's edge band more of a member than
  $\max(10^{-4},$ its share there before$)$, $10^{-4}$ being `FreeSpace`'s edge
  tolerance; a member of which its re-referencing delay $\Delta\tau$ moves more energy,
  sample by sample unwrapped, outside the time window less its collar (the requested
  window) than $\max(10^{-4},$ the share there before$)$ (two pulses at $\pm0.38$ ps
  delayed by $+0.38$ ps in a window of 0.9 ps put $6\times10^{-6}$ in the collar and half
  their energy past it, measured in the prototype), or more than $10^{-4}$ past the end of
  the whole window, or whose delay raises its share in the collar above
  $\max(10^{-4},$ its share there before$)$, since a periodic delay wraps without
  warning: a free-space bypass of a 1 mm BK7 plate at 0.5 rad arrives 1.9 ps before the
  plate's output, which on a 1 ps window (a period of 1.48 ps) would wrap to about
  $-0.43$ ps, inside the window; and two or more plane members of which any has a
  reference not calibrated in both phase and delay (above). One uncalibrated plane
  alone, or beside external or inside members, is admitted: it defines the run's time
  zero.

  Path origins closer along the normal than $10^{-9}$ m are taken as one plane. The
  mismatch $\delta z$ so dropped is a vacuum step between the members: a delay
  $\delta z/c$, $3.3\times10^{-18}$ s at the tolerance, far below any time step, which
  shows in their relative carrier phase as an unrecorded piston $k\,\delta z$,
  $8\times10^{-3}$ rad at 800 nm and $3\times10^{-2}$ rad at 200 nm; its diffraction
  $q^2\delta z/2k$ is far smaller. The piston matters only where the members' relative
  phase does, as for two members sharing a band or the phase of a product; the
  tolerance is far above the rounding of metre-scale coordinates (about $10^{-16}$ m),
  and the launch reports the largest mismatch it admitted (`axial_mismatch`, m), so that
  the phase can be read off.
- **The face**: the plane's medium must be the receiving face's outside medium. The
  port's face supplies the model and the outside medium, and a plane in any other medium
  is refused (§5.3, §5.6, V15). A `FieldPlane`'s medium is isotropic, so a plane already
  inside the receiving crystal cannot exist. A face is applied once. The prototype's plane
  member, built with no port, read the outside medium from the plane.

**The product box (decided).** The author decided on 2026-12-20 that a state launched
from a plane is exempt from SEP 8's product box: only the mask applies to it, with the
outside medium's evanescent columns. Requested launches, SEP 8's and this SEP's external
members, keep the box, and in a mixed launch each member is cut as its kind requires.
This changes no text of SEP 8's Part I: SEP 62 defines the exemption for its own new
launch kind. It is safe because the box exists so that a launch's quadratic products do
not alias into it, and a run already holds and mixes light beyond the box after its first
steps, since the kernel does not dealias products during the run. The light outside the
box in a handed-over state was put there by a run's own kernel, and launching it as given
is what the one run does at the same $z$. That argument holds for a plane from a crystal
run (following from review): a plane from a free-space run, or one passed through a
`ThinLens` or a telescope, can carry content outside the box that no kernel put there.
The plane member's share outside the box is therefore reported in the entrance account,
and the launch warns when it exceeds the launch budget. Without the exemption the
hand-over is cut at the box and the split run departs from the one run by the square root of the removed
share (measured in the prototype: a share of $1.49\times10^{-9}$ gave a departure of
$3.87\times10^{-5}$, 3900 times the step tolerance); with it, V11 holds to the step
tolerance.

**From a radial run into a crystal.** White-light seeding of an OPA is the case in mind:
self-focusing, ionisation and broadening in a plate keep the beam's symmetry and need a
fine grid, which is cheap in one radial dimension and may be out of reach in two. A
crystal has no such symmetry and its route needs a Cartesian grid. The radial plane is
therefore converted once, between the runs. The two-dimensional Fourier transform of an
axisymmetric field depends on $|\boldsymbol\kappa|$ alone and is its Hankel transform, so
each Cartesian column takes

$$
\tilde E(\boldsymbol\kappa)=2\pi\int_0^RE(\rho)\,J_0(|\boldsymbol\kappa|\rho)\,\rho\,d\rho
\approx\sum_n w_n\,E(\rho_n)\,J_0(|\boldsymbol\kappa|\rho_n),
$$

with the radial grid's own nodes and area weights $w_n$, over the cell area and with the
phase of the first node (§4). At the radial grid's own wavenumbers the sum is $2\pi$ times
its stored spectrum, whose convention leaves the factor out. Between them it is as accurate as
the grid's quadrature, $10^{-15}$ of the peak for a Gaussian that its grid holds. A column beyond the
radial grid's band is zero. The rule is applied to each component of $\mathbf E_\perp$:
the radial measure of §4.2 is the azimuthal mean of the Cartesian vector flux of that
same field, so the energy is kept with no factor to choose, as far as the two grids'
sums resolve the flux. They do not near grazing, where a p wave's $1/\cos\theta$ has no
limit and a single column can hold any weight. For $w=\lambda$ the energy changes by more
than $10^{-4}$ only if a column lies within about $10^{-12}$ relative of grazing; for
$w=\lambda/2$ it changes by 0.3 to 0.5 % at an ordinary period, and by 9 % with a column
$10^{-6}$ from grazing. The vector flux per $n|\mathbf E_\perp|^2$ is therefore compared
between the two planes, and a relative difference above the tolerance below is refused. The ratio
is used because light lost or folded at the window's edge changes both of its parts alike.
It does not see a field that the radial grid itself does not resolve, whose norm and flux
change together: light at the last wavenumber of a 32-node grid gained 1.2 % with no loss
to report. The norm, $n|\mathbf E_\perp|^2$ summed over each plane, is therefore compared
too. With $\delta=(1+\sqrt M)\sqrt{s_w}+\sqrt{s_b}$, for the shares $s_w$ outside the window
and $s_b$ beyond the band and the images $M$ below, the losses can change it by at most
$2\delta+\delta^2$, and a change beyond that by more than the tolerance is refused.

A spectral sum is preferred to interpolating onto the nodes because it cannot alias in
angle: a wave beyond the Cartesian band is left out, not folded back. In space it does
fold: columns sampled at a period $L$'s wavenumbers hold the sum of the field's images in
every period, and a weak halo much wider than the window adds in phase. A Gaussian halo of
waist $w$ would add $2\pi(w/L)^2$ times its own energy: at $w=20L$, 12.6 % of the pulse for
a halo with $5\times10^{-5}$ of it, which passes the test of the window below. The field
beyond the circle through the period's corners, which is outside the window at every
azimuth, is therefore left out of the sum over $n$. What then remains outside the period
folds onto any node from at most $M$ images, $M=1$ for a square window and about the ratio
of the sides for a long one, so the folded field's energy is at most $M$ times the share outside. The pulse's energy can change
by more, since that field interferes with the light at the window's edge.

The two
things the Cartesian grid cannot hold are measured on the radial plane first, from the
arcs of each circle that lie outside a centred rectangle: the field outside the
window's requested half-widths, in the edge check's measure, and the energy beyond the
band. The first is the fraction of the circle. The second is not, when the two axes have
different bands: the field points one way all round a ring of wavenumber $q$, so its
split into s and p turns with the azimuth, and the arcs lost can be mostly one of them.
With $\alpha_{x,y}=\arccos\min(1,K_{x,y}/q)$ for the band's half-widths $K_x$ and $K_y$,
and $Y_s$, $Y_p$ the vector flux per $|\mathbf E_\perp|^2$ of an s and of a p wave
(§4.2; $n\cos\theta$ and $n/\cos\theta$ in a lossless medium), the ring loses the fraction

$$
\frac{2}{\pi}(\alpha_x+\alpha_y)+\frac{\sin2\alpha_x-\sin2\alpha_y}{\pi}\,
\frac{Y_p-Y_s}{Y_p+Y_s}\,\frac{|E_x|^2-|E_y|^2}{|E_x|^2+|E_y|^2}
$$

of its flux, and all of it once $\alpha_x+\alpha_y\ge\pi/2$. The second term vanishes for
equal bands. For light along $x$ at 30°, cut at $K_x=q/2$ only, the fraction is 0.706 where
the arcs are 0.667. The first share, times $M$, and the second are each refused above a
tolerance, $10^{-4}$ by default as for the other moves of this section. Both are also given per frequency, since the useful seed may hold a small
share of a white-light pulse's energy: a loss of all of it can pass a test of the total.
Filtering out the driving pulse first, as on the bench, makes the total mean what it says.

*Sizing the Cartesian grid.* The two grids are independent: the Cartesian one is set by
the light at the plane that is converted, not by the resolution its run needed. Its
half-width $H$ must hold the beam and its spacing the steepest wave to be kept, at an
angle $\theta$ in the plane's medium, of index $n_a$: $\Delta x\le\lambda/(2n_a\sin\theta)$
at each vacuum wavelength $\lambda$, so about $4n_aH\theta/\lambda$ points per axis. A seed at
600 nm within 10 mrad in a window of $\pm0.5$ mm needs 34 in air, and 50 in a medium of
index 1.5. Fine structure left in the beam, such as a filament's core at the
plate's exit, is steep light: it is refused, or removed and reported under a larger
`tolerance`, which then acts as a sharp angular filter.

The order on the bench is also the cheap one: exit the plate through a normal-incidence
`PlanarInterface`, collimate or image with lenses and `FreeSpace` on the radial plane, and
convert last, where the beam has the size and divergence the crystal's grid is built for.
The beam is axisymmetric until then, so tilted elements come after the conversion. The
crystal run needs the plane's temporal lattice; `regrid` moves it, and is cheapest on the
radial plane. A radial run is usually scalar, and a scalar plane is polarised along its $x$ axis
(§4.2): the crystal launch reads it as $(E_x,0)$, and a `PolarisationTransform` turns it.

A line grid is refused: a round beam is not uniform in $y$, and its energy in J has no
counterpart in J/m. The reverse, a Cartesian plane onto a radial grid, would discard
every azimuthal order but one and is not offered.

**Energy across a hand-over.** Five readings of the energy meet along one hand-over: the
crystal's equal-flux branch energy, the exit report's vector flux, the exit plane's SEP 34
per-component metric, a plate's report in the per-component metric, and the entrance
account (the vector flux before the face, its per-component reading, and the equal-flux
energy transmitted). They close, but only for a reader who knows which is which. Every
account reports the vector flux (§4.2; Q9 and Q14, decided), and the plate reports its
Fresnel loss in it; the per-component readings are diagnostics. Inside the crystal the
equal-flux branch energy is the vector flux.

**The identity key.** SEP 8's configuration hash holds the requested launch. With faces
and sampled launches the realised launch differs from the request: a face's model
changes what enters, and a sampled launch has no request at all. The key gains the
realised launch's record: the face, its model and outside medium; the requested
quantities; for a sampled launch, the source plane's provenance (configuration hash,
plane index, history), its reference and a digest of its samples; and, for each plane
member, its path origin and held shift, which set where it is placed. The key is not
invariant under the storage mode: one physical state held under `"origin"` and under
`"window"` has two keys, though it launches the same state to rounding (V26); the cost is
a missed match on resume, not a wrong result. The form of the digest
is a choice of §6.6. The prototype kept the plane itself out of the record and recorded
these; a changed face model, upstream exit model, outside medium or sample changed the
hash, and the same plane read twice did not. A digest of the realised state after the
face is not needed: it follows from the keyed inputs and the tables.

#### 4.9 What is left out, and when it matters

- **Multiple reflections.** A single pass drops the waves reflected back and forth
  inside a crystal or a plate. For a bare face at $n\approx1.66$, $R\approx0.062$; the
  first satellite has $R^2\approx4\times10^{-3}$ of the energy and arrives after the round
  trip. When the round trip is shorter than the pulse (a thin plate, a long pulse), the
  satellite overlaps the main pulse, and the transmitted power is modulated in frequency
  by up to about $\pm2R$. A single pass is then not adequate. Every plate and crystal
  report states the round-trip delay against the pulse's duration, so that the case is
  visible.
- **Coatings.** Most crystals and plates in these setups are anti-reflection coated. A
  Fresnel face then overstates the loss, and a reflectionless face, which transmits everything,
  is the closer declared model. A coating (a thin-film stack per face) would enter as a
  further face model without a change of interface.
- **Reflected beams** are reported as energies, not propagated. The amplitudes reflected
  back into a crystal or a plate at its exit face are not formed at all: they would need
  the crystal's backward branch pair, which nothing else in this SEP uses (§4.4), and only
  their energy, $|a|^2-|\tau|^2$, is reported. A later multiple-reflection model would add
  the backward pair.
- **The nonlinear response of a plate** is not modelled; a plate in which it matters is a
  crystal run.
- **The coupling models of `couple`** are paraxial and treat a guide's field without
  $E_z$; how a tilted exit beam's $E_z$ enters them is Q8.

### 5. Proposed interface

Names are proposals for review.

#### 5.1 The face

```text
FaceModel = Literal["reflectionless", "fresnel"]

face = Face(outside=SpatialMedium(air), model="reflectionless")
```

`Face` is a frozen record of the outside `SpatialMedium`, homogeneous and lossless, and of
the model. It is recorded wherever it is applied, and the identity key holds it.
Both models are offered from Phase 1 at the crystal entrance and from Phase 2 at the
exit and the isotropic interface.

#### 5.2 A crystal launch from outside

```text
pump = CrystalLaunch.external(
    SpatialPulse(GaussianPulse(wavelength=515e-9, fwhm=40e-15, energy=20e-6), 300e-6),
    angle=(0.0, 0.0), polarisation="s",          # rad, outside; energy before the face
)
seed = CrystalLaunch.external(
    SpatialPulse(GaussianPulse(wavelength=800e-9, fwhm=15e-15, energy=1e-9), 200e-6),
    angle=(0.065, 0.0), polarisation="p",
)
simulation = Simulation.from_crystal(
    grid, line_grid, medium, orientation, pump + seed,
    entrance=Face(SpatialMedium(air), "reflectionless"),
    thresholds=thresholds, settings=settings, mask_warning=None,
    frame=CrystalFrame.branch("extraordinary", wavelength=800e-9),
)
```

- `CrystalLaunch.external(beam, *, angle, polarisation, azimuth=None)`: `angle` is the
  external direction, two tilts $(\theta_x,\theta_y)$ in rad each below π/2 in magnitude
  and with $\sin^2\theta_x+\sin^2\theta_y<1$ (a pair beyond it is refused, since the
  direction it names does not exist), or one angle in rad with `azimuth`, the azimuth of the plane of incidence in rad;
  `polarisation` is `"s"`, `"p"` or a two-component Jones vector in the beam's own
  transverse axes. At normal incidence without `azimuth`, s and p take the convention of
  §4.2 at $\mathbf q=0$: s along $y$, p along $x$, as for the pump above. The beam's
  energy is measured in the outside medium before the face
  (§4.5), and its waist is its own, normal to its axis and `propz` before the face. The
  beam's `displacement` is where its axis crosses the face; it has no `tilt` and no
  two-component `jones` of its own (§4.5). On a line grid only $\theta_y=0$ is admitted.
- `entrance`: the run's entrance `Face`. Every external member crosses it. A run without
  `entrance` refuses external members, and takes SEP 8's inside members as today. Inside
  members (`CrystalLaunch.branch`, `fields`, `sampled`) may be combined with external ones
  in a run with an entrance; they do not cross the face, and the run's record says so per
  member.
- The realised launch is reported per member: the energy before the face, the
  transmitted and reflected energies, the per-component reading beside the vector flux
  (Q9), and each branch's internal direction at the carrier. An s or p energy is given
  against the member's central ray's s and p; a column-wise split, where one is given, is
  named as such (§4.2). Whether the account is also given per bin and per branch is Q16.
- On the plane-wave grid an external member is admitted only at normal incidence, since
  the grid holds $\mathbf q=0$ alone.
- The prototype carried the outside medium and model on each member
  (`CrystalLaunch.external(..., outside=, model=)`), which needed no change to
  `from_crystal`'s signature. The run-level `entrance` above fills the same fields of its
  members, so either spelling realises the same launch.

#### 5.3 Sampled launches and the input port

```text
port = simulation.input_port()                 # a crystal port: outside medium, face, frame
launch = couple(plane, port, model="crystal")  # one plane member; the port's face applied
second = simulation.with_input(launch)
part, _ = transport(plane, [Attenuator(0.3)])  # 30 % of the plane's energy (§5.5)
seeded = simulation.with_input(couple(part, port, model="crystal"))

pump = CrystalLaunch.external(beam, angle=(0.0, 0.0), polarisation="s")
second = simulation.with_input(launch + pump)  # members combined by +, as SEP 8's are
both = couple(signal_plane, port, model="crystal") + couple(idler_plane, port, model="crystal")

CrystalLaunch.sampled(branches=a, convention="optics", gauge=rule)   # inside, as given
CrystalLaunch.sampled(fields=e_xy, convention="optics")              # inside, projected
```

- `Simulation.input_port()` is admitted on the crystal route. It returns an `InputPort`
  for the crystal: the temporal lattice, the transverse grid, the outside medium and face
  of the entrance, and the crystal's laboratory frame. A crystal run built without an
  `entrance` has a port that takes inside arrays only.
- `couple(plane, port, model="crystal")` takes a line or Cartesian plane in the port's
  outside medium, on the port's temporal lattice and transverse grid, applies the port's
  face, and returns a `CrystalLaunch` of one plane member bound to the port (on other
  routes it returns SEP 31's `CouplingLaunch`, as today). A plane in another medium than
  the port's outside medium is refused (§4.8); so is a plane on another transverse
  basis or temporal lattice, by name; it may first be moved with the existing
  remapping tools. The lattice identity does not include the grid's length, so a
  receiving run of another length accepts the plane.
- A plane member combines with SEP 8's members (`CrystalLaunch.branch`, `fields`,
  `sampled`), with `CrystalLaunch.external` members and with other plane members by
  `+`, which keeps the members in order, as SEP 8's `pump + seed` does; members from
  two different ports are refused. The placement and timing of the combined members
  are those of §4.8. A plane member is `CrystalLaunch.plane(plane, model=...)` with the
  port's face model, the constructor the prototype built and tested; `couple` adds the
  port's checks of medium, lattice and basis.
- `Simulation.with_input(launch)` starts the run from a launch that holds a plane
  member, alone or combined, never rescaled (its energy is set on the plane, §4.5), cut
  at the mask but not at the product box (§4.8). The run's `frame` must be given.
- `CrystalLaunch.sampled(...)` takes arrays inside the crystal, as SEP 8's equal-flux
  branch amplitudes with their gauge identifier, or as laboratory fields; the convention
  is stated.
- `Simulation.runner` is admitted, passing the run's options as the route requires.

#### 5.4 The exit

```text
plane = field_plane(output, exit=Face(SpatialMedium(air), "reflectionless"))
plane.provenance.history      # (..., "exit: reflectionless into air; TIR 2.1e-9 J; ...")
plane, report = crystal_exit(output, Face(SpatialMedium(air), "reflectionless"))
far = transport(plane, [FreeSpace(0.5, SpatialMedium(air), output=far_grid,
                                  output_method="fresnel")])
```

- `field_plane(output, plane=None, *, z=None, exit=...)` on a crystal file returns a line
  or Cartesian plane in the exit face's outside medium. `exit` is required on a crystal
  file; there is no default face. On the plane-wave grid the exit returns a plane-wave
  record for tests, not a `FieldPlane`, and only at normal incidence.
- `crystal_exit(output, face, plane=None, *, z=None)` returns the plane and its exit
  report together; `field_plane(output, exit=...)` returns the plane alone, as its
  signature does. The report holds the energy in the crystal, the transmitted and
  reflected energies per bin, the energy of totally reflected columns per bin, the vector
  and scalar flux readings (Q9), the grazing share (V18) and the round-trip delay against
  the pulse. The plane's provenance history carries a one-line summary of it.
- `exit=` on a file that is not a crystal file is refused.

#### 5.5 Transport

- `PlanarInterface(first, second, model=...)`: `"fresnel"` applies the exact oblique s/p
  coefficients per column on a Cartesian or line plane, `"reflectionless"` the equal-flux
  transfer. How the existing behaviour is kept is Q5; it is unchanged to rounding at
  normal incidence either way, except that a glass with a small absorption is admitted
  (§4.4).
- `LinearPlate(medium, thickness, *, orientation=None, tilt=(axis, angle), outside, face,
  reference=..., displacement="origin", content_floor=0, warning_level=1e-3,
  edge_tolerance=1e-4)`: a
  plate of a `CrystalMedium` with its `CrystalOrientation` in the plate frame, or of an
  isotropic `SpatialMedium`; `thickness` in m; `tilt` an axis in the plane's transverse
  frame and an angle in rad, right-handed (§4.7); `outside` the plane's medium; `face` a
  `FaceModel`; `reference` the branch (`"slow"` or `"fast"`, Q15) or group delay whose
  affine phase moves into the plane's reference (§4.7); `displacement` what becomes of
  the reference branch's lateral shift (§4.7): `"origin"` adds it to the plane's held
  shift, `"window"` leaves it in the field, both without physical effect (every element
  downstream acts about the path axis, below), and
  `"recentre"` removes it, a physical realignment onto the input beam's axis that the
  report names as such. A stated group delay names no branch, and the displacement held
  or removed is then the slow branch's (the only one of an isotropic plate), as the
  prototype takes it;
  `content_floor` the share of the strongest sample's energy, over the whole plane,
  below which a sample is removed unsolved: 0, the default, solves every sample that
  holds any field, and a positive floor trades weak content for time (§6.8);
  `warning_level` the radial approximation's warning level (Q12); `edge_tolerance` the
  share of the output in the window's outer band above which the plate refuses, as
  `FreeSpace` does (the prototype has no ray test like `FreeSpace`'s, which a millimetre
  plate in a millimetre window does not need). The plate is a
  face-to-face element (§4.7): its output plane is advanced by $d\cos\alpha$ from its
  input plane, with no outside medium in between, and the `FreeSpace` lengths around it
  hold the outside medium alone; a plate between two butted crystals needs no
  `FreeSpace`. Its report gives the group delay and transmission of
  each eigenpolarisation at the carrier and the central column, the displacement, the
  round-trip delay against the pulse, the face losses and the energy removed
  outside the crystal's model range, by the content floor and at the evanescent columns, the
  share that would meet the plate's other face (§4.7), the shares of the energy moved by
  more than half the window in time and in space, and the share that the beam's own
  displacement would wrap (§4.7). It warns of the first two above $10^{-6}$
  (`WindowDelayWarning`, `WindowShiftWarning`), and refuses a branch that would
  wrap round the space window and a branch-based reference at a branch degeneracy
  (§4.7).
- `Attenuator(transmission)`: multiplies the field by $\sqrt{T(\omega)}$, alike in both
  polarisations and at every node. `transmission` is a power fraction in $[0,1]$, a number
  or a function of positive angular frequency in rad/s. It stands for a neutral filter,
  or for one output of a beam splitter: the two outputs are two calls on the same plane,
  with $T$ and $1-T$. It adds no phase, delay or displacement; the glass of a real
  splitter is a `LinearPlate` or a `SpectralTransfer` beside it, and a splitter whose s
  and p transmissions differ is a `PolarisationTransform`. A scalar commutes with every
  plane wave's metric, so the vector flux of each frequency falls by exactly $T(\omega)$
  on any grid. The report gives the energy taken as the element's specified loss. It is
  passive, as every element is: a sampled field is scaled up only by its samples, for
  example to match a measured energy, and that is the caller's statement about the data.
- `to_cartesian(plane, space, *, tolerance=1e-4)`: a radial plane on the `FreeGrid`
  `space` (§4.8). Like `regrid`, its counterpart in time, it is a function that returns
  the new plane and a report, not an element, since it changes the representation and
  not the light. The reference, geometry, medium and polarisation components are kept, and
  the plane's history records the conversion. The report gives the energy on both sides,
  the share outside the window and the share beyond the band, each in total and per
  frequency, to the radial quadrature (a few per cent of the share).
- `Recentre()`: moves the beam rigidly so that its energy centroid, over all frequencies
  and both polarisation components, lies at the window centre, and sets the held shift to
  zero, so that the beam lies on the plane's path axis (§4.7,
  §4.8). The centroid is that of the vector flux of §4.2: each node weighs by
  $\mathrm{Re}(\mathbf E\times\mathbf H^*)_z$, whose sum over the nodes is the plane's
  energy, with $\mathbf H$ from each plane wave's own admittance, at the cost of one more
  transverse transform. The weighting $n(\omega)|\mathbf E_\perp|^2$ of the edge check is
  not that energy for oblique light: of two packets at 30° and $\pm a$ with equal
  $|\mathbf E_\perp|^2$, one p and one s, it puts the centroid at 0, and the flux at
  $a/7$. The move is the exact translation of §4.8, exact in the periodic DFT
  representation as `Alignment`'s displacement is. It is a physical move, an ideal
  realignment, and its report gives the distance moved. A move that carries more than
  $10^{-4}$ of the energy, unwrapped, past the edge of the whole window is refused, as is
  such a displacement of `Alignment`, and the report gives the share, in the edge check's
  measure of the field: with the held shift cleared, no later hand-over could tell the wrapped light from light that belongs where it
  lands. Light that only enters the edge band has not wrapped, and is left to the tests of
  what follows. On a radial grid, whose beam is
  on its axis, it is admitted only as the identity, with no held shift, and refused
  otherwise; on a line it moves in $x$ only. After a birefringent plate it centres the
  total energy, not the reference branch, so the two branches sit either side of the
  axis; `LinearPlate(..., displacement="recentre")` centres the reference branch
  instead.
- Position-dependent elements act about the path axis (§4.8). `ThinLens(f,
  model_error, centre=None, warn_offset=True)` and `TransmissionMask(transmission,
  model_error, phase_only=False, centre=None, warn_offset=True)` gain a centre, and
  `Aperture` keeps its `centre`, now `None` by default, and gains `warn_offset`. A centre
  is `(x, y)` in m in the plane's own axes, relative to the path axis; `None` is the
  path axis. A mask's function is evaluated at the nodes' positions relative to its
  centre; a mask given as samples is the window's own and is refused unless the held
  shift is zero and the centre the axis. `Alignment`'s tilt pivots about the path axis
  and has no centre: the pivot sets only a constant phase, and the beam's direction and
  shape do not depend on it, so it never warns. On a line plane a centre's $y$ must be
  zero; on a radial plane a nonzero centre or held shift is refused, as before.
- `OffAxisWarning` (a `SolpropWarning`). `transport` keeps a ledger, local to the call,
  of the displacements its elements make as a side effect: a `LinearPlate`'s reference
  branch displacement at the carrier, known before the field is touched and the same
  under `"origin"` and `"window"` (reported as `side_shift_x`/`_y`; an untilted crystal
  plate's walk-off counts too, a plate under `"recentre"` adds nothing). `Recentre()`
  clears it, and a `Mirror` images it. Deliberate moves are not ledgered:
  `Alignment(displacement=...)` within the call, or a `SpatialPulse(displacement=...)`
  the plane was built from. Before a lens, aperture or mask with no stated centre and
  `warn_offset=True`, `transport` reads the beam's offset, its energy centroid from the
  path axis (the held shift plus the window centroid, weighted as `Recentre` weights it),
  and its rms radius, the root-mean-square distance from that centroid,
  $\sqrt{\langle(x-x_c)^2+(y-y_c)^2\rangle}$ ($x$ alone on a line), weighted by
  $n(\omega)|\mathbf E_\perp|^2$: the axial flux at a node can be negative where waves
  interfere, and then so can its variance, while the radius only sets the scale the offset
  is compared with. Nothing is said
  while the offset is within 0.1 rms radius. Beyond it, if the ledger's sum exceeds 0.1
  rms radius the warning names the elements in it (the first trigger); otherwise, if
  the offset less the call's deliberate moves still exceeds it, the warning says the
  offset came with the plane's field, for example a walk-off in a preceding crystal run,
  without naming a cause (the second trigger); a beam moved there only by a deliberate
  move draws nothing. The consequence is given per element: a lens's steering angle
  $-\mathbf a/f$, an aperture's off-centre clip, a mask acting about the axis rather than
  the beam. Each element warns at most once per call; one with a stated centre, even
  $(0,0)$, never warns, and `warn_offset=False` silences it. As emitted in the prototype
  for the plate above and a lens:

  ```text
  OffAxisWarning: ThinLens(f=0.1 m) (element 1) is centred on the optical axis, but
  LinearPlate(isotropic, d=0.001 m, tilt=0.5 rad, reflectionless) (element 0) displaced
  the beam by +185.8 µm in x (2.63 of its rms radius, 70.72 µm); the lens will steer
  it by -1.858 mrad in x. To centre the beam, add Recentre() before the lens or use
  LinearPlate(..., displacement="recentre"); to keep the shift, give the lens
  centre=(0.0001858, 0) m; if the offset is intended, pass warn_offset=False.
  ```

  The ledger lives in one `transport` call. A later call starts empty and still warns
  of the same beam through the second trigger, without the cause; whether a plane should
  carry its side-effect displacements across calls is Q21.
- Line-grid planes are admitted by `FreeSpace`, `Aperture` (a new `"slit"` shape of full
  width $D_x$, or a half-plane in $x$), `ThinLens`, `Alignment` (in $x$: a displacement in
  $x$ and $y$, a tilt in $x$ only), `Mirror` (its s axis along $x$ or $y$),
  `PolarisationTransform`, `SpectralTransfer`, `Attenuator`, `PlanarInterface`,
  `LinearPlate` (tilted
  about $y$ only) and `Recentre` (in $x$), in J/m per unit width as a line run measures energy. On a line a
  `ThinLens` is the cylindrical lens $e^{-ikx^2/2f}$, focusing in $x$; on a Cartesian plane
  the same element is spherical, so a line lens has no Cartesian counterpart of the same
  name, and V19 compares it with an $x$-only phase screen. Whether `ThinLens` gains an
  `axis=` that makes it cylindrical on any Cartesian plane is Q19. A displacement in $y$
  is the identity on a field uniform in $y$. `FreeSpace`'s Fresnel output gains the 1-D
  kernel $\sqrt{k/2\pi iL}\,e^{ikL}\sum E\,e^{ik(x-x')^2/2L}\Delta x$ (optics convention;
  the stored samples take its conjugate), the one piece of new physics a line needs.
  `TransmissionMask` refuses a line plane by name: a callable evaluated at the line's one
  $y$ sample would silently assume the mask uniform in $y$.


#### 5.6 Refusals

Each with an error that names it:

- an oblique face on a radial grid (the normal-incidence coefficient stays, with its
  error reported), and a tilted plate on a radial grid (§4.7);
- external tilts with $\sin^2\theta_x+\sin^2\theta_y\ge1$ (§5.2);
- an external angle, or a sampled plane off normal incidence, on the plane-wave grid;
- a line plane into any port but a line run's identical basis (`couple`); a line run
  continued with an exact copy of its plane is legitimate;
- `Outcouple` onto a line grid: a guide's exit is not uniform in $y$;
- a plate tilt, an external angle or an `Alignment` tilt that takes a line plane out of
  its $x$–$z$ plane; on a line, a circular, elliptical or $y$ half-plane `Aperture`, and a
  `TransmissionMask`;
- a face applied to a plane not in its outside medium, the receiving port's face
  included (§4.8);
- a plane on another transverse basis or temporal lattice than the receiving port's;
- plane members whose axes or normals differ; plane members whose path origins differ
  along the normal by more than $10^{-9}$ m; a plane member whose translation into the
  run's window, by its held shift and its path origin's transverse offset from the run's
  axis, moves more of its energy outside the window less its edge band, node by node
  unwrapped, than $\max(10^{-4},$ its share there before$)$, or puts content in the
  window's edge band above that budget, or carries more than $10^{-4}$ past the whole
  window's edge; a plane member whose re-referencing delay moves
  more of its energy outside the time window less its collar, sample by sample, than
  that budget, or puts content in the collar above it, or carries more than $10^{-4}$ past
  the whole window's end; two or more plane members of which any has a reference whose phase or delay
  is not calibrated (§4.8);
- a plate whose branches, moved unwrapped by the displacement left in the field, put
  more of the input outside the window less its edge band than $\max(\text{edge\_tolerance},$ the share there
  before$)$, or more than `edge_tolerance` past the window's edge; a plate that more than
  $10^{-4}$ of the energy would meet from its other face (§4.7); a plate's branch-based reference (slow, fast, or any held or removed
  displacement) where the one-sided differences of the branch phase disagree by more
  than $10^{-3}$ (§4.7);
- a plane that `couple` would translate by its held shift into the port's coordinates
  past the window's edge, by the rule of a hand-over; a plane whose path (origin, normal
  and axes) is not the port's (§4.8);
- `Recentre` on a radial plane that would move the beam; a `Recentre` or a displacement
  of `Alignment` that carries more than $10^{-4}$ of the energy past the window's edge
  (§5.5);
- a lens, aperture or mask on a radial plane with a nonzero centre or held shift; a
  lens centre with a nonzero $y$ on a line; a `TransmissionMask` given as samples on a
  plane with a held shift, or with a centre off the axis (§5.5);
- an `Attenuator` whose transmission is not finite or lies outside $[0,1]$ at any
  frequency of the band (§5.5);
- `to_cartesian` of a plane that is not radial or carries no medium, onto a line grid, or
  with more than its tolerance outside the window, times the images that can fold, or
  beyond the band, or with content near grazing whose flux the two grids weigh
  differently, or with a norm that changes by more than its losses allow (§4.8); a radial plane
  given to a crystal launch, with `to_cartesian` named as the remedy;
- `exit` missing on a crystal file, and `exit` on any other file;
- an external member whose `SpatialPulse` has a `tilt` or a two-component `jones`, whose
  pulse front is delayed across its footprint by more than half the time window, whose
  fluence at the window's edge exceeds $10^{-6}$ of its peak, or whose centre lies outside
  the window; a `propz` with the paraxial tilt screen, which has no beam frame (§4.5);
- a lossy outside medium, or one that varies along $z$; a medium of a `PlanarInterface` or
  of an isotropic plate whose $|\mathrm{Im}\,n|/(\mathrm{Re}\,n\,\cos^2\theta)$ over the plane's energy
  exceeds $10^{-4}$ (§4.4);
- content of a plate's plane outside the plate crystal's model range, above $10^{-12}$
  of the strongest sample's energy or a larger content floor (§6.8);
- a plate that does not propagate its central column at the carrier (§4.7);
- a grazing share of a reflectionless exit or interface above $10^{-4}$ (§4.3, V18).

An entrance column that is evanescent inside is not refused by name: it lies off SEP 8's
mask and is counted against the launch budget (§4.1).

#### 5.7 Sketches

**Crossed-beam SHG FROG on a line grid.** Two replicas of one pulse, each
`CrystalLaunch.external` at $\pm\theta$ in air, polarised for the crystal's type of phase
matching, with a delay between them; a thin BBO crystal; the exit plane's far field
through `FreeSpace` and a slit at the second harmonic's direction, which the momentum
sum fixes; one run per delay.

**NOPA with a compensation plate.** Stage one: pump and seed launched from outside.
Exit plane in air →
`LinearPlate(calcite, 1e-3, orientation=cut, tilt=("y", 0.3), outside=SpatialMedium(air), face="reflectionless")` →
`ThinLens` → a second crystal through its input port, with `calcite` a `CrystalMedium`
and `cut` its `CrystalOrientation` in the plate frame. The second stage's fresh pump is
an external member beside the plane member (§4.8). The plate displaces the signal, and
the pump goes where the bench would put it:

```text
plate = LinearPlate(calcite, 1e-3, orientation=cut, tilt=("y", 0.3),
                    outside=SpatialMedium(air), face="reflectionless")
displaced, report = transport(exit_plane, [plate])
shift = ...                     # the plate's reported displacement of its reference
                                # branch, displacement_slow_x/_y (or _fast), m
lens = ThinLens(0.3, model_error=1e-3, centre=shift)   # the lens on the beam
signal, _ = transport(displaced, [lens])
pump2 = CrystalLaunch.external(
    SpatialPulse(GaussianPulse(...), 300e-6, displacement=shift),
    angle=(0.0, 0.0), polarisation="s",
)                               # the pump realigned onto the displaced signal
port = stage2.input_port()      # stage2: Simulation.from_crystal(..., entrance=Face(...))
result = stage2.with_input(couple(signal, port, model="crystal") + pump2).run()
# or: realign the signal onto the axis and keep the pump there
signal, report = transport(
    exit_plane, [plate, Recentre(), ThinLens(0.3, model_error=1e-3)]
)
# or: LinearPlate(..., displacement="recentre"), which centres the reference branch
```

Either way the offset between the beams is the physical one, whichever way the plate
stored its displacement. A lens on the axis after the plate, with neither, steers the
displaced signal by $-\Delta/f$, and `transport` warns of it (§5.5). A line grid for a
scan of the tilt; a Cartesian grid for the final check.

**OPA with polarisation-based idler elimination.** The worked example of Part III. A
type I BBO stage amplifies the seed and makes an idler; its exit plane in air passes an
untilted MgF₂ plate cut with its optic axis in its face, which shifts the signal against
the pump by the delay the design asks for; a type II BBO stage, entered through its input
port, amplifies the signal again and makes its idler in the other polarisation, so that
the first stage's idler does not seed it. The plate's reference
is the pump's branch, so the pump stays in its window and the plate's group delay goes
into the plane's reference, which becomes the second stage's time origin.

**Crystal → fibre.** A Cartesian crystal run; the exit into air; `transport` through a
lens, declaring its output in the port's coordinates
(`transport(plane, [lens, FreeSpace(gap)], geometry=port.geometry)`, §4.8); `couple` into a
capillary's modal port, as SEP 31 does.

### 6. Implementation strategies

#### 6.1 Layers

- **Physics** (P, `docs/dev/architecture.md` §3). The s/p frame and the equal-flux maps of
  an isotropic medium, the overlap $C$ and the Fresnel and reflectionless face maps built from
  it, and the plate transfer $J$: new modules beside `solprop.crystal.branches`
  (`crystal/face.py`, `crystal/plate.py` in the prototype), written on arrays of samples,
  with no grid. `Face` and `FaceModel` beside them.
- **Translation** (T). The face maps on a grid's columns in the kernel's layout
  (`translate/crystal_face.py`); the outside launch: each member built in its frame,
  mapped on the grid's columns, carried through the face, written into the branch
  amplitudes (`translate/crystal_external.py`, `translate/crystal_launch.py`); the plane
  member and the sampled launch; the crystal input port. The plane member is realised
  inside the launch's realisation, beside SEP 8's members: a state built by hand is never
  run, since the route rebuilds the launch state from the `CrystalLaunch`.
- **Processing.** The exit: `crystal_exit`, and `field_plane` with `exit` on a crystal
  file (`processing/crystal_exit.py`).
- **Coupling.** `PlanarInterface`'s oblique models, `LinearPlate` (`coupling/plate.py`),
  `Attenuator` beside the other elements, `to_cartesian` (`coupling/cartesian.py`),
  line planes in `SpatialState` and the admitted elements, the crystal port in `couple`,
  in `transport` the held shift and the advance of the plane's position that an element
  reports (§4.7), and `Recentre` (§5.5).
- **Driver.** `input_port`, `with_input` and `runner` admitted on the crystal route; the
  record of a plane launch as the run's coupling origin; the product-box exemption
  carried to the seam's two checks for a run whose launch was handed over.

#### 6.2 Where a face lives

An isotropic face is a `transport` element. Both sides are isotropic `FieldPlane`s, the
state on each is the transverse field, and `PlanarInterface` is already that element. A
plate is a `transport` element too, because its inside never appears.

A crystal face cannot be a `transport` element. The field inside a crystal is not an
isotropic `FieldPlane`: its basis is SEP 8's branch pair, its energy is SEP 8's measure,
and its meaning depends on the crystal's permittivity, orientation and gauge. A crystal
face is therefore an adapter between a `FieldPlane` outside and the crystal run's state:
on the way in, part of the launch's translation; on the way out, part of the exit
reader. The face physics is one module for all three uses, so that a crystal face, an
isotropic face and a plate's faces agree to rounding where they overlap (V5, V10).

#### 6.3 The face solve

- **Option A (recommended).** The 2×2 overlap $C=L_+^aV_+$ per sample (§4.4), from the
  analytic outside vectors and SEP 8's forward branches (or, in a plate, the forward
  basis $W$ of §4.7): $T_{\rm in}=C^{-1}$, $T_{\rm out}=T_{\rm in}^\dagger$, the reflectionless
  factors from the singular-value decomposition of $C$, $\rho=L_-^aV_+a$ at the entrance
  and the reflected energy $|a|^2-|\tau|^2$ at the exit. It needs no backward pair.
- **Option B.** The 4×4 systems of §4.4. At the exit they need the crystal's backward
  pair, which SEP 8's solver does not form, either from the eigensolver's output, whose
  signs and order of a near pair are not deterministic, or by the mirror of SEP 8's
  forward Ritz step with its own sign gauge. The transmitted field is the same, and the
  extra output, the reflected amplitudes inside, has no consumer in this SEP.

Option A is recommended, and the prototype confirms it: built on SEP 8's forward
branches, it matched the 4×4 reference at the first attempt, to $10^{-15}$ (V4, V5), with
real maps on propagating columns (§4.4). Option B is kept only as the test reference of
V5, built in the test from the eigensolver's full basis. Forming the backward pair in the package is out
of scope (§4.9); a multiple-reflection model would bring it in.

#### 6.4 The tilted beam on the face

- **Option A (recommended).** Each member's angular spectrum in its own frame, evaluated
  at the rotated wavevector of every laboratory column and multiplied by the Jacobian
  $k'_z/k_z^a$ (§4.5), with the first-node phase origin of §4: exact per plane wave; in
  closed form for a Gaussian (about 60 lines in the prototype, exact to $10^{-13}$), by an
  interpolated transform for a super-Gaussian.
- **Option B.** SEP 8's paraxial tilt screen on the beam's footprint: its profile, with the
  waist normal to its own axis as in option A, read at each face point's distance from that
  axis, so that the footprint is longer by $1/\cos\theta$ in the plane of incidence only.
  Simpler, but it leaves out the beam's propagation across its tilted footprint, a
  distance $x'\tan\theta$ at the beam-frame position $x'$, and it gives every plane wave the
  central ray's transverse polarisation, where the beam's longitudinal field, turned to
  the laboratory, adds $-\sin\theta\,(\boldsymbol\kappa'\cdot\mathbf E')/k$ along $x$. To first
  order the relative field error, after both are scaled to the same vector flux, is

$$
\epsilon_B=c_m\,\frac{\tan\theta}{kw},\qquad
c_m^2=\frac{w^2}{4\lVert u\rVert^2}\left(\lVert x'\nabla_\perp^2u\rVert^2
+4\lVert\partial_{x'}u\rVert^2\right)\ \text{(Cartesian)},\qquad
c_m^2=\frac{w^2}{4\lVert u\rVert^2}\left(\lVert x'u''\rVert^2
+2P\lVert u'\rVert^2\right)\ \text{(line)},
$$

  with $P$ the p-polarised fraction of the member's flux. On a Cartesian grid the
  polarisation drops out: the term is $\partial_{x'}u$ in the p part and $\partial_{y'}u$ in the
  s part, of equal norm. For the profile $u=e^{-(r/w)^{2m}}$ of `SpatialPulse`

$$
c_m^2=\frac{m^2(m^2+2)}{4}\,\frac{2^{1/m}}{\Gamma(1/m)}\ \text{(Cartesian)},\qquad
c_m^2=\left[\frac{m^4}{4}(2-a+a^2)+\frac{m^2}{2}P\right]
2^{1/m}\,\frac{\Gamma(2-a)}{\Gamma(a)},\quad a=\frac1{2m}\ \text{(line)} .
$$

  It grows with the profile's order: $c_m=1.22$, 2.19, 4.86 and 12.4 for $m=1$, 2, 4
  and 8 on a Cartesian grid; on a line 0.66, 1.61, 4.27 and 11.7 for an s wave and 0.97,
  1.82, 4.41 and 11.8 for a p wave. Against a direct vector angular-spectrum calculation
  (s, p, 45° and circular; $m=1$, 2 and 4; waists of 30 to 100 µm at 800 nm; 0.1 and
  0.5 rad; line and Cartesian) $\epsilon_B$ holds to 0.1 %. For tighter s-polarised beams
  (from 10 µm) it held to 0.5 % up to 0.5 rad while below $2\times10^{-2}$; beyond that the
  true error falls below it, by 7 % at 0.09.

Q10 is settled for option A. Option B is admitted only where A is not yet available, for
super-Gaussian members until the interpolated transform exists, and only while
$\epsilon_B$, with the member's own $m$, waist and polarisation at its longest occupied wavelength, is
below the run's launch budget; otherwise the member is refused, naming the error and the
budget. The prototype refuses in this way, and refuses the screen for a Gaussian at any
budget. The launch budget is a share of energy and $\epsilon_B$ a relative field error; they
are compared as they stand, which is the stricter reading. A round footprint would not do on
a Cartesian grid: its beam is wider across the plane of incidence, an error that does not
fall with $1/kw$ and that $\epsilon_B$ does not contain ($4.7\times10^{-3}$ for $m=2$ at
0.1 rad, where $\epsilon_B=2.8\times10^{-4}$ for a waist of 100 µm at 800 nm).

#### 6.5 The kernel contract

The kernel is unchanged. Faces act at the ends of a run: the launch's translation writes
the starting state, which the kernel takes as an array already, and the exit is read on
the host from the saved state. The crystal input port starts a run from a supplied state,
which translation already builds. One flag crosses the seam: the crystal tables record
that the launch was handed over, and the two checks that refuse light outside the
product box, at assembly and in the propagation problem, are lifted for that run alone
(§4.8). The prototype needed no other change below translation; the plane launch touched
21 lines of the driver and the exemption about 40 lines of source. Phase 4 confirms this
against the frozen tables of `tests/backends/test_driver.py` and adds any new field of the
run request with its release note.

#### 6.6 The identity key

- **Option A (recommended).** The configuration hash holds the realised launch's record
  (§4.8), and for a sampled launch the provenance of its plane and a digest of its
  samples quantised as `basis_identity` quantises its tables (`coupling/plane.py`), so
  that a key does not change with the last bit of a linear-algebra library; for each
  plane member, its path origin and held shift, which set where the run places it
  (§4.8). The prototype built it, with the samples rounded to 40 bits, on the configuration hash's existing
  member-by-member serialisation (V14).
- **Option B.** An exact digest of the bytes, which changes across machines for the same
  physics.
- **Option C.** The provenance alone, which misses a plane edited in memory.

#### 6.7 Low-level access

The face and plate functions are public in the physics module and act on arrays, so
that a caller driving the crystal route below `Simulation` can apply them to its own
tables.

#### 6.8 Cost in time and memory

A face costs one 2×2 overlap $C$ per sample, a 2×4 by 4×4 by 4×2 product, and its 2×2
inverse (Fresnel) or 2×2 polar factor (reflectionless, in closed form); it needs the forward
branch vectors, which a crystal run already holds from construction. A plate costs one
branch solve of SEP 8's kind and one overlap per sample. Each is made once per run or per
element, in chunks of samples, never per step. Memory is one chunk of 4×4 matrices; no
state-sized array is held beyond the input and output planes.

The branch solve dominates. In the measurements of Part III, per $10^5$ samples, SEP 8's
forward branch solve took 0.76 s, 7.6 µs per sample, on a laptop CPU in NumPy, where a
batched 4×4 solve took 0.03 s and a batched 4×4 eigendecomposition 0.41 s; the 2×2
overlap is cheaper than the 4×4 solve. The prototype's plate took 9.9 µs per sample with
the general solve, the faces and the 2×2 algebra adding about 30 %. Solved on every
sample of the active band, $4.98\times10^6$ samples ($48^2$ columns and the 2162 of 3201
bins in the band), a plate took 49 to 56 s on one thread; a grid of $256^2$ columns and
2000 bins would take about 20 min, too slow for a scan of the tilt. Three changes, all in
the prototype, bring it down, none of them an approximation.

*Threads.* The samples are independent, and NumPy releases the interpreter's lock in the
batched operations that dominate. The plate cuts its samples into fixed blocks of 16384
(about 17 MiB of working memory each; blocks of 4096 took 1.7 times as long on eight
threads) and shares them among the threads solprop's budget allows (affinity, control-group quota,
`SOLPROP_THREADS`); the blocks do not depend on the thread count, so the result and the
reported energies are the same to rounding. On one core it runs as before.

*A closed form for uniaxial crystals.* With optic axis $\hat{\mathbf c}$, principal
permittivities $\varepsilon_o$ and $\varepsilon_e$ and $k_0=\omega/c$,

$$
|\mathbf k_o|^2=\varepsilon_ok_0^2,\qquad
\varepsilon_o|\mathbf k_e|^2+(\varepsilon_e-\varepsilon_o)(\mathbf k_e\cdot\hat{\mathbf c})^2
=\varepsilon_o\varepsilon_ek_0^2,
$$

$$
\mathbf e_o\propto\mathbf k_o\times\hat{\mathbf c},\qquad
\mathbf e_e\propto(\mathbf k_e\cdot\hat{\mathbf c})\,\mathbf k_e-\varepsilon_ok_0^2\hat{\mathbf c},
$$

a square root and a quadratic in $k_z$, whose larger roots are the forward ones, with
the fields scaled to SEP 8's equal flux. Both fields vanish along the axis, so samples
within $10^{-3}$ rad of it take SEP 8's general solver, as every sample of a biaxial
crystal does. A crystal run keeps SEP 8's solver throughout. Measured in the prototype
against that solver, over wide angles and past cutoff: the same mask, $k_z$ to
$1.1\times10^{-14}\,k_0$, and $J$ of a 1 mm plate on and around the optic axis to
$8\times10^{-12}$ under both face models. The field vectors differ by up to
$9\times10^{-10}$ near the axis, where the two branches are nearly degenerate; against
40-digit arithmetic at the worst sample the closed form's extraordinary field is right
to $1.5\times10^{-13}$ and the general solver's to $7.5\times10^{-10}$, a mixing of the
two branches that their nearly equal phases hide in $J$. The branch solve takes about a
ninetieth of the general solver's time.

*The polar factor in closed form.* The reflectionless face needs the orthogonal polar
factor of the real 2×2 overlap $C$. With $\sigma=\operatorname{sign}\det C$ it is

$$
U_C=\frac{C+\sigma\,\operatorname{cof}C}{s_1+s_2},
$$

whose denominator, the sum of the singular values, is the size of either row of the
numerator, so that it is well conditioned however close to singular $C$ is. It replaced a
batched singular-value decomposition that took over half of a uniaxial plate's time on
one thread, agrees with it to $3\times10^{-15}$, and serves the faces of a crystal run
as well.

Measured in the prototype on an 18-core laptop, for the whole element, per sample and
scaled to $4.98\times10^6$ samples:

| Plate, reflectionless faces | 1 thread | 8 threads |
|---|---|---|
| Uniaxial | 0.97 µs, 4.8 s | 0.36 µs, 1.8 s |
| Biaxial | 8.3 µs, 41 s | 1.5 µs, 7.6 s |

The delay and displacement of every sample (§4.7), added since, take 16 % more time for a
uniaxial plate and 4 % more for a biaxial one ($2.7\times10^6$ samples, all threads).

*Not taken up: biaxial crystals.* What remains there is SEP 8's general solver, 7.7 µs of
the 8.3, half of it the 4×4 eigenproblem. In a sketch the four roots of the
characteristic quartic by simultaneous iteration took 0.3 µs per sample against 4.2 µs
and agreed to $6\times10^{-15}$, at angles up to 0.14 in $q/k_0$. It would still need the
fields without the singular-value decomposition of the forward subspace, and the general
solver where roots approach each other, near the optic axes and near grazing. It is an
option for scans of biaxial plates (LBO, KTP) on few cores.

**What is left unsolved.** By default nothing inside the crystal's model range: every
sample that holds any field is solved, so a weak seed, or noise that seeds a later
stage, survives beside a strong pump. Outside that range the plate has no index, and a
broad field grid puts tiny but nonzero content there ($2\times10^{-12}$ of the energy in
the case met). Such content is dropped, and its energy reported, where no sample exceeds
$10^{-12}$ of the strongest sample's energy; above that the medium refuses it by name
(§5.6). The rule holds on radial planes too.

A positive `content_floor` also leaves unsolved the samples below it inside the range. It
is an option for a biaxial plate, or a scan on few cores: with $10^{-12}$ on the grid
above, one beam occupied 1.75 % of the samples and the plate took 1.7 s instead of 49 s;
the three separated bands of the worked example (Part III) occupied 34 %, 19 to 22 s. It
has two costs. The floor is relative to the strongest sample of the whole plane, so a
strong pump sets it for everything else: content below it is lost, though the energy
reported as removed looks negligible. And its sharp spectral-angular edge spills into the
edges of the time window at the floor's level: after the plate of the worked example the
old idler's band had $1.7\times10^{-8}$ of its energy in the outer 5 % of the window,
against $7\times10^{-18}$ before, about $10^{-11}$ J of the first stage's 0.63 mJ idler,
which the next stage's temporal absorber removed (Q18, settled).

**Memory.** Peak memory is set by full-size copies of the plane (the conjugated input,
the output, the energy weights), not by the solve: about 1.1 GiB for a 113 MiB plane,
with or without the mask. A face on the worked example's grid (2304 columns, 3201 bins)
took 13 s at the exit under the reflectionless model and 4 s under Fresnel, and raised no
peak above the crystal run's own (9.4 to 10.7 GB); these times precede the closed-form
polar factor, which the reflectionless face shares. Tiling the face's samples, as SEP 8's
branch solve tiles its own, would bound the face's memory on larger grids.

**The radial conversion.** One Bessel function per distinct $|\boldsymbol\kappa|$ and
radial node, and one matrix product. From 512 radial nodes and 384 frequency bins it took
0.3 s onto $128^2$ columns and 1.2 s onto $256^2$, with a peak of 4.6 GB for a plane of
0.4 GB, again from full-size copies. In the comparison of V30 at $96^2$ columns the glass
run took 0.9 s on the radial grid and 5.6 s on the Cartesian one.

#### 6.9 Expected size

**Measured in the prototype**, as lines added (source with its docstrings, about half of
it docstrings; tests), inside the package:

| Part | Source and docstrings | Tests | What it left out |
|---|---|---|---|
| Faces and the outside launch (Phase 1) | 1552 | 798 | Sampled inside launches, super-Gaussian members, the run-level `entrance` |
| Exit and plane launch (Phases 2 and 4) | 563 | 423 | The input port, `couple` with the crystal model, the grazing share, the frame record of §4.6 |
| Product-box exemption (Phase 4) | about 40 | replaced two tests by one | — |
| Linear plate (Phase 3) | 922 | 840 | Biaxial tests, a test of Fresnel faces on radial planes |
| Line planes in `transport` (Phase 2) | 82 | 287 | The `"slit"` shape, `ThinLens(axis=)`, the `Outcouple` refusal and `FieldPlane.from_analytic` on a line, estimated at 30 to 60 source and 40 to 80 test lines |
| Radial plane to a Cartesian grid (Phase 4) | 275 | 275 | — |
| Laboratory positions and re-centring (Phases 3 and 4) | 1022 | 863 | A launch on a Cartesian grid, a tilt off $y$, the input port's spelling of §5.3, a ledger that survives across `transport` calls (Q21) |

The plate's counts are net lines against the SEP 8 base at the end of the prototype, with
the face-to-face plate and the line plane: source, the two plate modules (887) with the
plate's changes to `transport` (32) and to the package's exports (3); tests, the two
plate test files (827) with the plate's cases in the line-transport tests (13). The
laboratory positions' counts are lines added, against the prototype before the rule:
the held shift in `PlaneGeometry` and the plane file, its carriage by `transport` and
`Mirror`, `Recentre` and `displacement="recentre"`, the placement of plane members with
its refusals (the unwrapped position, the time window) and the reported axial mismatch;
50 source and 4 test lines were removed. Of them, the position-dependent elements and the
exit's axis (decided on 2026-12-21) added 534 source and 385 test lines and removed 55
and 1: the path-axis centres of the lens, aperture, mask and tilt with their refusals,
and the mirror's reported image, in the elements' module (226); the ledger and
`OffAxisWarning` in `transport` and the warning class (224); the plate's reported side
shift (23); the run's axis in the realised launch and the exit plane's geometry (61);
the tests of the elements and the warning (274) and of the exit's axis, the first
member's axis, V26's lens and the launch state's field lists (111).

The new tests are short, each set on six workers: the face tests 1.7 s, the launch
tests 30 s, the hand-over tests 35 s and the plate tests about 20 s, with one comparison
against the crystal route of 9 s. Isotropic media needed no line-specific
work. The oblique `PlanarInterface` was not built.

**Estimates** for the implementation, to compare at Final, in `poe size`'s lines of
source, docstrings and tests, revised from the prototype:

| Phase | Source | Docstrings | Tests |
|---|---|---|---|
| 1. Face overlap, crystal entrance, outside launch, identity key | 1000 | 800 | 1100 |
| 2. Exit, oblique isotropic interface, line-grid transport | 500 | 350 | 700 |
| 3. Linear plate | 550 | 350 | 850 |
| 4. Hand-over into a crystal | 450 | 300 | 700 |
| 5. Native parity | 100 | 50 | 300 |
| **Total** | **2600** | **1850** | **3650** |

These figures date from 2026-12-20, before the laboratory positions and the off-axis
warning, the certificate and Jones maps in the vector flux, the plate's threads and closed
forms, `Attenuator` and `to_cartesian`. The parts in the table above already came to 4456 lines of source
and docstrings, against 4450 here for the whole, so Final is expected to exceed them.

Phase 6 adds about 900 lines of manual pages and three gallery examples of about 200
lines each.

#### 6.10 Dependencies

None.

### 7. Verification and validation

| | Check | Quantity | What sets the tolerance |
|---|---|---|---|
| V1 | Reflectionless face, isotropic | Vector flux per column equal on both sides, s and p, at every angle below grazing; at normal incidence the field factor $\sqrt{n/n'}$ | Rounding; measured in the prototype within $10^{-12}$, 0 to 89° |
| V2 | Snell's law per branch | The internal wave normal of each branch at a given external angle against $n_a\sin\theta_a=n_j(\theta_j)\sin\theta_j$, solved independently by root-finding in $\theta_j$ with the wave-normal index: for a uniaxial crystal $1/n_e(\vartheta)^2=\cos^2\vartheta/n_o^2+\sin^2\vartheta/n_e^2$, $\vartheta$ the angle from the optic axis [6, eq. (2.3.8)], and $n_o$ for the o branch; for one biaxial case the two roots of SEP 8 §4.2's eigenproblem $Q\boldsymbol\varepsilon^{-1}Q\hat{\mathbf D}=n^{-2}\hat{\mathbf D}$ along each trial direction, Fresnel's wave-normal relation, as in [7] | Rounding of the branch solver; the root-finder's tolerance. Measured in the prototype for BBO, uniaxial only: below $10^{-10}$ relative; the biaxial case is to be run |
| V3 | Fresnel, isotropic limit | $r_s,t_s,r_p,t_p$ against [2] at every angle to grazing; $r_p=0$ at Brewster's angle; $R+T=1$ | Rounding; measured in the prototype within $10^{-12}$ to grazing and the critical angle, $r_p$ at Brewster's angle below $10^{-14}$ |
| V4 | Fresnel, flux balance | At the entrance $|b|^2=|a|^2+|\rho|^2$ per column with $\rho=L_-^aV_+a$; at the exit $|\tau|^2\le|a|^2$ and $T_{\rm out}=T_{\rm in}^\dagger$; the reflectionless factors inverse to each other; uniaxial and biaxial, off the principal planes | Rounding and the condition number of $C$; measured in the prototype: balance $1.4\times10^{-15}$, $T_{\rm out}$ $2.2\times10^{-16}$, ${\rm cond}\,C\le1.30$ to 75° |
| V5 | Fresnel against an independent solve | Tangential $E$ and $H$ continuity of the solution, and $a$, $\rho$ and $\tau$ against the 4×4 systems of §4.4 built in the test from the eigensolver's full basis, backward pair included; the exit's reported reflection $|a|^2-|\tau|^2$ against that reference's $|a_-|^2$ | The condition number of each solve; measured in the prototype: $a$, $\rho$, $\tau$ within $10^{-15}$, the reflection within $1.4\times10^{-15}$ (one case $3.4\times10^{-14}$), against $10^{-12}$ times the 4×4 condition number, about 650 from the scale of $E$ against $H$ |
| V6 | $E_z$ through the face | A uniaxial crystal with its optic axis along the laboratory $y$, so that a p wave in the $x$–$z$ plane is ordinary at every angle, and whose only tensor element is $d_{zzz}$ (SEP 8 §4.11's $d$, with $P=2\varepsilon_0dE^2$ for a scalar response): a p-polarised fundamental at an external angle; the second harmonic against SEP 8 §4.11's undepleted coupling $\partial_za_2=i\tfrac{\omega_2}{2c}d_{zzz}\,e^{(2)}_z(e^{(1)}_z)^2a_1^2e^{-i\Delta kz}$ with $|e^{(r)}_z|=\sin\theta_r/\sqrt{n_r\cos\theta_r}$ and $\Delta k=k_{z,2}-2k_{z,1}$, times the face's transmission. $|a_2|^2$ is compared, since the sign of $e_z$ is the branch solver's gauge, not the closed form's. The χ⁽²⁾ term runs only through $E_z$ | The undepleted-pump order estimate and the beam's angular spread, which falls as $(kw\theta)^{-2}$; measured in the prototype on a line grid: +0.87 % at 0.3 rad and +0.11 % at 0.6 rad for a 10 µm waist, +0.22 % and +0.03 % at 20 µm; an s beam gives a harmonic $10^{-13}$ times smaller |
| V7 | Exit, total reflection | Columns beyond $n_a\omega/c$: zero transmitted flux; all their energy reported | Exact; measured in the prototype to $10^{-12}$ relative, with the report closing as inside = transmitted + totally reflected + reflected, in a crystal with its optic axis along $y$ and a 58° cone (§4.1) |
| V8 | Plate, untilted | $\arg J$ per bin against $d\,K_{z,j}$ from the index models; the group delay of each eigenpolarisation against $d\,n_{g,j}/c$ and the differential group delay of o and e against $d\,\Delta n_g/c$; the plane advanced by $d$; where the plate's eigenpolarisations are not the beam's axes, the eigenvalues of $J$ against $e^{iK_{z,j}d}$; a plate of fused silica from its index model, and one with a uniform small $\mathrm{Im}\,n$ against $e^{-2d\,\mathrm{Im}K_z}$ in energy | Rounding; the index model's derivative for the delay. Measured in the prototype: the isotropic $J$ within $10^{-11}$ absolute on a phase of $10^4$ rad, and the plate against the air-relative $J$ followed by `FreeSpace(d)` to $2.3\times10^{-12}$ (Cartesian) and $3.8\times10^{-12}$ (radial) of the peak; BK7, 2 mm: the removed delay $d\,n_g/c=10.1847$ ps to $1.2\times10^{-11}$ relative; calcite's o and e delays to $10^{-8}$; the group-delay dispersion, from a quartic fit of the central column's phase, to $7\times10^{-9}$ relative. Not yet measured: the absorbing plate, which the prototype refuses |
| V9 | Plate, tilted | The isotropic $J$ of §4.7 per column, with no outside-medium term; the plane advanced by $d\cos\alpha$; the group delay at a fixed external angle against $d\,[n\,n_g-n_an_{g,a}\sin^2\alpha]/(c\,n\cos\beta)$; the displacement $d\sin(\alpha-\beta)/\cos\beta$ from the input axis, the sum of the origin's offset $d\sin\alpha$ and the field's $-d\tan\beta\cos\alpha$, under `"origin"` and `"window"`; the e branch's walk-off against SEP 8 §4.7; the round-trip delay of a crystal with its axis at 45° to the normal in the plane of incidence, against the two roots of the dispersion equation, and with its axis in the face, against twice the forward delay | Rounding; the centroid's window error. Measured in the prototype: the reported displacement to $3\times10^{-11}$ relative, the centroid against a ray trace to $3.4\times10^{-6}$ (BK7, 1 mm, at 0.3 and 0.524 rad, the lateral colour), the walk-off of calcite at 45° to $7\times10^{-12}$ relative; the tilted group delay to $10^{-11}$ relative (reported) and $4.6\times10^{-11}$ (phase slope of the central column) for $\alpha$ from 0 to 0.9 rad; the round trip of §4.7's example 3.022603 $d/c$ to $10^{-6}$ relative |
| V10 | Plate against a crystal run with χ⁽²⁾ = 0 | The field after an untilted birefringent plate, with no `FreeSpace` added on either side (the plate is face to face, §4.7), against a crystal run of the same medium and length launched and read through reflectionless faces | The run's step tolerance; measured in the prototype on a Cartesian grid: $4.18\times10^{-9}$ rms relative, after the affine phase is fitted |
| V11 | A split run equals one run | Crystal → exit → entrance → crystal with reflectionless faces, one medium and orientation, against one run of the summed length | The run's step tolerance, with the product-box exemption of §4.8; rounding at the faces, which cancel. Needs the content well inside the outside acceptance cone, or the total reflection at the exit breaks the equality. Measured in the prototype: $1.4\times10^{-10}$ (χ⁽²⁾) and $1.3\times10^{-10}$ (χ⁽²⁾ and Kerr) at a relative tolerance of $10^{-8}$, $7.3\times10^{-13}$ at $10^{-10}$; the faces' round trip $9.5\times10^{-17}$. Under Fresnel faces with χ⁽²⁾ off, the transmission per bin against $(4n_o/(1+n_o)^2)^2$ to $3\times10^{-5}$, the beam's angular spread |
| V12 | Exit to a far field | A noncollinear sum-frequency run: the direction of the sum frequency after `FreeSpace` against $\mathbf q_3=\mathbf q_1+\mathbf q_2$ refracted at the exit | As SEP 8's V-N8 |
| V13 | Crystal → fibre | A Gaussian from a crystal run with a zero tensor, through the exit, a lens and `couple`, into a capillary's fundamental mode: the coupled energy against the overlap of the coupling chapter's Gaussian-into-capillary example | Quadrature. Measured in the prototype: zero-tensor BBO 50 µm, the o wave (the crystal turned 90° about $z$ to put it along $x$, the capillary port being $x$-polarised: in $y$ it coupled $6.6\times10^{-34}$, reported as uncaptured with no warning), a reflectionless exit into argon at 3 bar, a thin lens of 11.14 mm and 4.874 mm of `FreeSpace`, into HE₁₁ of a 75 µm capillary: captured over incident 0.906996 against 0.907004 from the Gaussian–$J_0$ overlap by quadrature per bin of the beam the ABCD law gives at the port, weighted by the incident spectrum ($-8.8\times10^{-6}$ relative); the port's plane declared through `transport`'s output geometry (§4.8). With a tilted plate before the port, the modal amplitudes under `"origin"` and `"window"` agree to $1.0\times10^{-16}$ (§4.8) |
| V14 | Identity key | A changed face, model, outside medium or realised array changes the hash; the same physics recomputed does not (Phase 1). A launch from a sampled plane records the plane's provenance and digest, and a changed plane, or a changed path origin or held shift of a plane member, changes the hash (Phase 4) | Exact; measured in the prototype for a plane launch: the same plane twice gives one hash; another face model, upstream exit model, outside medium, or samples scaled by $1+10^{-9}$ give others |
| V15 | No double application | A face given a plane in another medium than its outside medium is refused, the receiving port's face included. A plane already inside the receiving crystal cannot exist, since a `FieldPlane`'s medium is isotropic (§4.8) | Exact |
| V16 | `PlanarInterface` at normal incidence | The existing tests and outputs unchanged; fused silica from its index model, with $\mathrm{Im}\,n/\mathrm{Re}\,n$ up to $4\times10^{-4}$ where there is no light, into air; a medium that absorbs where there is light refused | Rounding; for fused silica the energy against $4n/(1+n)^2$ at the carrier to $10^{-4}$, the index's change over the pulse (the prototype passes) |
| V17 | Backend parity | A launch through a face and a run from a sampled plane on `numpy_ref` and native | The crystal route's parity budget |
| V18 | Reflectionless exit near grazing | The reported grazing share for a beam with content near the critical angle; the refusal above the budget | Exact |
| V19 | Line planes in `transport` | Each admitted element on a line plane against the same element on a Cartesian plane uniform in $y$; the line's cylindrical `ThinLens` against an $x$-only phase screen on the Cartesian plane (§5.5); `Alignment` with an $x$ tilt and an $(x,y)$ displacement; `Mirror` with its s axis along $x$ and along $y$; the 1-D Fresnel output against the 2-D Fresnel output on a Cartesian plane uniform in $y$, and, separately, against the exact angular output on the same nodes | Rounding and the Cartesian window in $y$, for every comparison of line against Cartesian. The Fresnel output against the angular one is a model comparison, not a rounding one: the paraxial kernel's axial wavenumber $k-\kappa_x^2/2k$ leaves a phase error of $L\kappa_x^4/(8k^3)$ at leading order (about $8\times10^{-4}$ rad at 800 nm in air, 0.03 rad and 1 mm), and the tolerance is that phase over the occupied spectrum, the bound the element already reports. Measured in the prototype for every admitted element: below $6\times10^{-16}$ of the peak in the field and $7\times10^{-16}$ in the energy per metre of $y$; the Fresnel output against the angular one at $L=0.3$ m, $7.9\times10^{-8}$ of the peak against a reported paraxial phase bound of $1.2\times10^{-3}$ rad |
| V20 | Refusals | Each refusal of §5.6, in the phase that introduces it; among them, for an external member (Phase 1), a 300 µm beam at 0.2 rad on a period of about 0.3 ps, a beam displaced to the window's edge, one displaced by a whole period, which returns to the centre, and a wide beam on the axis; for re-centring (Phase 3), `Recentre` moving a radial beam; for the positions of §4.8 (Phase 4), plane members whose axes or normals differ, path origins apart along the normal by more than the tolerance, a translation whose unwrapped position lies outside the window less its edge band, a translation into the edge band above its budget, and a re-referencing delay whose unwrapped arrival lies outside the time window less its collar | Fires; does not fire inside the limit. Measured in the prototype, on a line of half-width 1.2 mm (period 2.4 mm): held shifts of 2.4 mm and 5.0 mm, and two plane members with path origins 4.8 mm apart, refused, which the edge test alone admitted; held shifts of 0.3 and 0.6 mm admitted; a free-space bypass 1.9 ps ahead of a 1 mm plate's output on a 1 ps window refused, and an untilted plate's output 0.37 ps ahead of it admitted. The crossing rule (§4.8): two equal lobes at $\pm0.8$ mm moved $+0.8$ mm, refused at a share of 0.500 where the centroid and edge tests admitted them; a satellite at $+1.0$ mm beside a lobe at 0, moved $+0.5$ mm, refused at $10^{-3}$ of the energy (share $9.99\times10^{-4}$) and admitted at $10^{-5}$; two pulses at $\pm0.38$ ps delayed $+0.38$ ps on a 0.9 ps window refused at 0.500; a Cartesian corner counted once (3/8 exactly). Light that leaves the edge band while other light wraps (§4.8): lobes of 2 %, 97 % and 1 % at $-1.14$, 0 and $+0.94$ mm moved $+0.48$ mm refused, admitted without the last; on the count alone, the last at $5\times10^{-5}$ of the energy, under the budget, and the same lobes in time. A central beam with a wave at 40° beside it on a plate tilted by 60°: on the side away from the normal, reported at $10^{-6}$ of the energy and refused at $10^{-2}$, and nothing on the other side. The plate's spatial wrap and degeneracy refusals, its warnings of a long delay and a long shift, for two colours and for crossed beams (§4.7), and a held shift of one period at `couple` (§4.7, §4.8) |
| V21 | The tilted beam on the face (Q10) | A Gaussian at an external angle built in its own frame (§6.4, option A) and by the paraxial tilt screen (option B), each against an exact angular spectrum of the tilted beam computed independently in the test, at the use-case angles (a few degrees) and at Brewster's angle; the energy and centroid of each; positive $\theta_x$ puts the content at stored $k_x^{(s)}<0$ (conventions §2); a beam with `propz` against the beam at its waist carried by $k_z\,{\rm propz}\cos\theta$ and moved by ${\rm propz}\sin\theta$ | Rounding for option A; for option B the error $\epsilon_B$ of §6.4, for $m=1$, 2 and 4 in s and p, and its refusal above the launch budget. For `propz`, $10^{-9}$, the rounding of the group velocity's numerical derivative. Measured in the prototype for a 10 µm waist: option A within $4\times10^{-13}$; option B $1.5\times10^{-4}$ at 1°, $4.4\times10^{-4}$ at 3°, $1.5\times10^{-3}$ at 10°, $4.9\times10^{-3}$ at 30° and $1.4\times10^{-2}$ at 58.9°, a third of that at 30 µm. For super-Gaussians of 30 µm at 0.1 rad the measured error is within 0.1 % of $\epsilon_B$ on a line and on a Cartesian grid ($m=2$ and 4, s and p); the reference is the requested beam, round about its own axis; the rms footprint is longer by $1/\cos\theta$ along the plane of incidence and unchanged across it, to $10^{-3}$, for tilts about $x$, $y$ and both; the refusal is tested on both sides of the budget |
| V22 | A plate on a radial grid | The azimuthal approximation of §4.7 against the exact plate on a Cartesian grid, for a waveplate cut at $\psi=0$ and 45° and an oblique-axis plate; the reported error against the measured field error; the warning; one ring with the optic axis along the beam, retardance from 0.05 rad through $\pi$, and from two starting azimuths: flux, reported error and loss each by itself; Fresnel faces against the azimuthal mean of the exact transmittance | The sampling of the spectrum: the Cartesian reference's columns against the radial plane's rings and the quadrature's azimuths, compared by interpolation; the computed error against the measured one within 10 % relative and $2\times10^{-7}$ absolute, the floor of that comparison. Measured in the prototype in six cases, from $1.7\times10^{-6}$ (MgF₂, 3 mm) to $2.1\times10^{-2}$ (calcite, 0.2 mm, axis at 45°); the warning fires for the two oblique-axis cuts alone; the ring's flux kept to $10^{-12}$ at every retardance with 16 and 128 azimuths, its matrix a multiple of the identity, and the Fresnel transmittance the exact mean to $10^{-12}$ |
| V23 | A waveplate against its closed form | A uniaxial plate cut with its optic axis in its plane, of a thickness that makes it a half-wave and, separately, a quarter-wave plate at a design wavelength, zero-order and multi-order. **Rotation:** the axis at $\psi$ from 0 to 90° in steps of 15° from the beam's $x$; a linearly polarised input along $x$; at normal incidence the output Jones vector per frequency against $R(\psi)\,{\rm diag}(e^{i\Gamma/2},e^{-i\Gamma/2})\,R(\psi)^{\rm T}$, times the common phase, with $\Gamma(\omega)=(\omega/c)\,d\,(n_e-n_o)$ from the index models; the Stokes parameters, the transmission through a crossed analyser, $\sin^2 2\psi\,\sin^2(\Gamma/2)$, and the rotation by $2\psi$ of a half-wave plate at the design wavelength. **Incidence:** the plate tilted by $\alpha$ from 0 to 40° in steps of 10°, about the axis normal to its optic axis (plane of incidence containing the axis) and about the optic axis itself (plane of incidence normal to it); with reflectionless faces the retardance against $\Gamma=(\omega/c)\,d\,\big[(n_e/n_o)\sqrt{n_o^2-n_a^2\sin^2\alpha}-\sqrt{n_o^2-n_a^2\sin^2\alpha}\,\big]$ and $\Gamma=(\omega/c)\,d\,\big[\sqrt{n_e^2-n_a^2\sin^2\alpha}-\sqrt{n_o^2-n_a^2\sin^2\alpha}\,\big]$ respectively, from the uniaxial dispersion relation; with Fresnel faces the s and p amplitudes also against the products of the two faces' transmissions, s and p being then the eigenpolarisations, from tangential $E$ and $H$ continuity with each eigenwave's own admittance: with the plane of incidence normal to the optic axis both are the isotropic ones for $n_e$ (s) and $n_o$ (p); with the plane of incidence containing the axis, the extraordinary p wave's is $H_t/E_t=\varepsilon_0\omega\,\varepsilon_t/K_{z,e}$, with $\varepsilon_t=n_e^2$ the relative permittivity along the tangential axis in the plane of incidence, not the isotropic substitution of $n_e$ (for $n_o=1.66$, $n_e=1.55$ at 40° in air the two-face power transmission is 0.96859, against 0.96532 from the substitution). For one plane wave, by the plate function of §6.7, on a Cartesian grid at the beam's centre and, for the rotations, on a radial grid | Rounding for one plane wave; on the spatial grids, the beam's divergence through the angular dependence of $\Gamma$, estimated from the same closed forms. Measured in the prototype with MgF₂: the Jones matrices within $10^{-11}$, the tilted retardances within $10^{-10}$, the Fresnel moduli within $10^{-12}$ relative |
| V24 | A translating-wedge interferometer | The device of [8] built from plates: a plate $A$ with its optic axis along $y$, a variable plate $B$ along $x$, a plate $C$ with its axis along the beam whose thickness falls as $B$'s rises, and a polariser, with the input polarised at 45°. Over a scan of $d_B$ through $d_A$, both quantities taken for the $y$ replica relative to the $x$ replica: the delay against $\tau=(d_A-d_B)\,\delta_{eo}$, and the phase difference against $-\omega_0(\delta_{gpo}-\delta_{gpe})\,\Delta d_B$: the expression $\Delta\phi=\omega_0(\delta_{gpo}-\delta_{gpe})\,\Delta d_B$ of [8] is, in this SEP's conventions, the $x$ replica's phase relative to the $y$ replica's (measured in the prototype); and the constant arrival time of the replica that $C$ holds fixed, which with face-to-face plates is the full group delay of the glass it crosses, constant because $d_B+d_C$ is; the group delays and phase velocities from the index models. For one plane wave, by the plate function of §6.7, on a Cartesian grid and, through the approximation of §4.7, a radial grid | Rounding for one plane wave; on the spatial grids the divergence estimate of V23, and on the radial grid the reported error of §4.7. Measured in the prototype with quartz plates: delay and phase slope to $10^{-6}$ relative, the held replica's arrival constant to $10^{-9}$ |
| V25 | The worked example (Part III) | The two-crystal OPA chain on a Cartesian grid, with the plate applied face to face between the stages and no `FreeSpace` beside it, which is exact for the plate's thickness (§4.7): the energy across the hand-over against the exit, plate and entrance accounts; under Fresnel faces, the energy entering the second crystal per band against the closed-form transmission of the four faces; the efficiency against an independent radial simulation | The accounts to $10^{-9}$ (measured in the prototype: $2\times10^{-15}$ under reflectionless faces, $2.7\times10^{-10}$ under Fresnel faces, where the plate and the faces report different measures, Q14); the four-face transmission to its five quoted digits; the efficiency is a comparison, not a check with a tolerance |
| V26 | Positions across a hand-over | Transport-level cases (Phase 3), on a Cartesian grid of 64 × 32 and on a line, a 1 mm BK7 plate tilted by 0.5 rad about $y$: the beam's laboratory position, its held shift plus its window centroid, under `displacement="origin"` and `"window"`, and again after a `Mirror`; after `Recentre()`, the same field from either mode, its centroid at the window centre, its held shift zero and the move reported; under `"recentre"`, the held shift zero and the centroid at the window centre to the lateral colour, since the plate removes the reference branch's displacement at the carrier only. Launch-level cases (Phase 4), on a line grid of 128 columns and half-width 1.2 mm into a BBO run with no $\chi^{(2)}$ tensor, the same plate, each built under `"origin"` and under `"window"`: a plane member through the plate beside an external pump on the axis; and two plane members, one through the plate and one through an untilted plate of the same glass $d\cos\alpha$ thick. The launched states under the two modes against each other; the members' relative offset against the closed form $d\sin(\alpha-\beta)/\cos\beta$ at the carrier. A displaced plane into a free-space run's port under the two modes. Not tested: that port, a launch on a Cartesian grid, a tilt about $x$ or an oblique axis (a displacement in $y$) | Rounding for the launched states of the two modes, the laboratory positions and the held shift, since the translation is exact in the periodic DFT representation (the tests: $10^{-13}$ relative for the launched states, $10^{-12}$ relative and $10^{-15}$ m for the transport cases); $10^{-5}$ relative for the offset against the closed form, which the lateral colour sets. Measured in the prototype: the launched states under `"origin"` and `"window"` agree to $1.6\times10^{-16}$ (plane member and external pump) and $1.7\times10^{-16}$ (two plane members); the relative offset against the closed form to $1.2\times10^{-6}$ relative, the lateral colour of a 50 fs pulse ($\Delta=185.76$ µm); two lobes of 80 % at $-0.9$ mm and 20 % at $+0.9$ mm on a line of period 2.4 mm, which `Recentre()` moved by $+0.54$ mm to a centroid of $-0.48$ mm with nothing in the edge band, are refused with a wrapped share of 0.200, as is the same move by `Alignment`; at $\pm0.6$ mm they are centred, and a lobe of $5\times10^{-5}$ at $+0.9$ mm is moved and reported; two packets at 30° and $\pm80$ µm with equal $|\mathbf E_\perp|^2$, one p and one s, have their centroid 11.43 µm towards the p one, $a/7$ (0 with the edge check's weighting), and `Recentre()` moves it to the axis; `Recentre()` after either mode gives the same field to $1.9\times10^{-16}$ with the centroid within $2\times10^{-21}$ m of the centre; `"recentre"` leaves the lateral colour, 0.63 nm ($3.4\times10^{-6}$ of $\Delta$) for 30 fs; through a `Mirror`, the laboratory positions under the two modes agree within $10^{-15}$ m. Position-dependent elements after the plate (Phase 3, 64 × 32, then `Recentre()`): `"origin"` against `"window"` through a `ThinLens(0.1)` $1.7\times10^{-12}$ (on a line $1.7\times10^{-12}$), a smooth `TransmissionMask` $6.6\times10^{-16}$, a 1 mrad `Alignment` tilt $5.4\times10^{-14}$ and a 5 mrad one $1.2\times10^{-9}$ (its spectrum nearer the grid's band edge, where the sampled screen aliases), an `Aperture` centred on the beam with a super-Gaussian edge of order 4 $3.2\times10^{-7}$, a `tanh` edge of 60 µm $4.6\times10^{-4}$ and a hard edge $6.6\times10^{-2}$ (an edge is sampled at other points in the two storages, the displacement not being a whole number of nodes: the agreement is the edge's own sampling error, which a sub-node move of the beam shows as well; tests: $10^{-11}$, $10^{-14}$, $10^{-12}$ and $10^{-6}$); the plate then a `ThinLens(0.1)` steers the beam by $k\Delta/f$, a mean stored wavenumber of $1.4589\times10^4$ rad/m under both modes (it was 0.12 rad/m under `"origin"`); a lens centred at $c=150$ µm steers a beam on the axis by $kc/f$ to $2\times10^{-16}$ relative and one held at $c$ by nothing, to $2\times10^{-16}$ of $kc/f$. Launch level (Phase 4): with a `ThinLens(0.5)` between the plate and the launch the two modes launch states $1.7\times10^{-13}$ apart (0.24 before the rule; test $10^{-12}$); the first member's axis, a pump placed 60 µm apart relative to A between `A + B + pump` and `B + A + pump` to $10^{-9}$; a second stage's exit 40 µm off the first's axis at $(40\ \mu\text{m}, 0, L)$ and a bypass placed $-40$ µm from it to $10^{-9}$. The warning (Phase 3): the plate then a lens on the axis names the plate, $+185.8$ µm in $x$, 2.63 rms radii (70.72 µm) and a steer of $-1.858$ mrad, the same under both modes; none after `Alignment(displacement=)`, `Recentre()`, `"recentre"`, a stated centre $(0,0)$, `warn_offset=False` or a 3.4 µm shift (0.05 rms radius); one per element per call; an aperture and a mask with their own consequence; a beam built 150 µm off centre, or held there, warns without a cause and with a steer of $-1.5$ mrad. Not yet measured: the difference between `Recentre()` and `"recentre"` after a birefringent plate, the share-weighted walk-off; the second trigger from a crystal run's walk-off |
| V27 | The thin-screen certificate in the vector flux (§4.2) | A phase grating that scatters $2\times10^{-4}$ of a p-polarised beam to $\cos\theta_a=0.05$, against `model_error` $=10^{-3}$; the same grating on an s-polarised beam; and random gratings and polarisations, their change of vector flux against the certificate | The p case refused and the s case admitted; the change never above the certificate, beyond rounding. Measured in the prototype: the values in §4.2 |
| V28 | Uniform Jones maps in the vector flux (§4.2) | On a line and a Cartesian plane, a beam tilted by 30° through `PolarisationTransform`: a half-wave map s to p and back, random unitary and passive maps, and a multiple of the identity; `Mirror` with $r_p\ne r_s$ and with $r_p=-r_s$, on content off both grid axes, on an occupied Nyquist column of the reflected axis with a component along the other, and on its neighbour; the same maps on a radial plane; and a swap, a random unitary map and a lossless mirror in an absorbing medium, $n=1.5+0.5i$, its flux against $\mathrm{Re}(\mathbf E\times\mathbf H^*)_z$ from $\mathbf k\times\mathbf E$ | Vector flux conserved per bin to rounding for a unitary map and never raised by a passive one, no negative specified loss; the multiple of the identity and the radial plane as before; the perfect conductor as before on every column but the Nyquist one, which keeps its flux. Measured in the prototype: within $10^{-13}$ |
| V29 | Setting a sampled launch's energy (§4.5, §5.5) | `Attenuator` with a number and with a function of frequency, on line, Cartesian and radial planes and on a beam tilted by 30°: the vector flux per bin; its reference and geometry; $T$ and $1-T$ of one plane; $T=0$ and $T=1$. An exit plane attenuated and launched into a second crystal, against the state launched from the whole plane | The flux per bin is $T(\omega)$ times the input's, the two outputs' energies add to it, and the second crystal's launched state is $\sqrt T$ times the whole plane's, all to rounding; $T=1$ returns the samples unchanged; reference and geometry unchanged |
| V30 | A radial plane on a Cartesian grid (§4.8) | (a) A Gaussian beam, scalar and elliptically polarised, on field and envelope grids, onto even, odd, unequal and collared Cartesian grids, against the beam built there; a ring with a curved, frequency-dependent core against its samples at the nodes. (b) A lens and `FreeSpace` before the conversion against after it. (c) The energies on both sides; the shares outside the window and beyond the band against their closed forms for a Gaussian, $1-{\rm erf}^2(\sqrt2a/w)$ and $1-{\rm erf}^2(Kw/\sqrt2)$; a weak wide wing whose own share is lost within a small total; a ring at 30° on a grid with $K_x=q/2$ and $K_y>q$, polarised along $x$, along $y$, circularly and elliptically, against the flux-weighted fraction of §4.8 and the energy the columns lose; a halo of 1 mm waist with $5\times10^{-5}$ of the energy of a 30 µm core, polarised with it and across it, in a window of period 0.2 mm, against the field at the nodes, and the same refused in a 5 to 1 window; a focus of $w=\lambda/2$ in vacuum on periods of 20 wavelengths, $10^{-6}$ and $10^{-3}$ above it, refused, and one of $w=2\lambda$ admitted; the last wavenumber of a 32-node radial grid, refused for its norm. Recorded, not a test: a 60 µm waist from radial spacings of 6.3, 0.78 and 0.39 µm onto one of 15 µm, alone and with a 5 µm core added. (d) The launched state in a crystal cut off its principal planes; a scalar plane against the same with $E_y=0$. (e) Recorded, not a test: a 40 fs pulse of 60 µm waist through 1 mm of a BK7-like glass with a Kerr response, run on 128 radial nodes and converted, against the same run on the Cartesian grid | (a) $10^{-7}$ and $10^{-6}$, the beam's tails at the window's edge. (b) $10^{-6}$. (c) $10^{-12}$ for the energy; 1 % and 4 % of the shares, the quadrature across the kink where a circle first leaves the rectangle, which falls as the radial grid is refined; for the ring 0.005 and 0.01 absolute, set by its width of 5 % of $q$, where the four polarisations span 0.627 to 0.706; for the halo, an error energy below the share outside, measured $7.5\times10^{-7}$ where the whole sum gave $7.6\times10^{-3}$; for the admitted focus, the energy to $10^{-6}$. Measured in the prototype for the three radial spacings: the same departure, $7.2\times10^{-8}$, and the energy to $5\times10^{-14}$; a core with 1 % of the energy is refused, 0.5 % of the energy lying beyond the band, and one with $10^{-5}$ is admitted with $5\times10^{-6}$ left out and reported. (d) $10^{-6}$, the aliasing of the reference beam's own samples; exact for the scalar plane. (e) Measured in the prototype: $1.8\times10^{-6}$ relative on $64^2$ columns at 1.6 µJ; at 4 µJ, broadened to 718–894 nm at $10^{-3}$ of the peak, $5.9\times10^{-5}$ on $64^2$ and $2.0\times10^{-6}$ on $96^2$, so the difference is the Cartesian grid's resolution; on $32^2$ at 1.6 µJ $3.5\times10^{-4}$, the same after 0.1 mm of BBO. Not yet measured: an octave-wide spectrum or ionisation |

No test runs a full-length propagation. V10 to V13 use short crystals and few steps. V25 is a recorded run of about 45 min, not a test.

### 8. Documentation

- A new manual page, "Faces and plates": the two face models and when each is the
  better one (bare or coated faces); launching a crystal from outside, and the grid and
  cutoff a tilted launch needs (§4.5); the exit; the plate element and its bookkeeping
  (the delay moved into the reference, the displacement modes and the held shift, the
  physical realignment of `"recentre"` and `Recentre`, the input and output planes at its faces and the advance $d\cos\alpha$ of a tilted plate, the content
  floor); what a single pass leaves out; the
  vector and scalar flux readings, and which one each account across a hand-over reports.
- The crystals page (`docs/guide/free-space/crystals.md`): the outside
  launch, the sampled launch and how to set its energy (§4.5), a seed from a radial run
  (§4.8), the input port and the exit; that a receiving run needs its
  own `frame`; that it places each plane member at its laboratory position relative to
  the first plane member's path axis, and external and inside members at their requested
  positions relative to that axis, so that a pump realigned onto a displaced beam is
  placed at the displacement the plate reports; that a launch from a plane is exempt
  from the product box.
- [Coupling simulations](../../../guide/workflows/coupling.md): line planes in `transport`,
  the crystal port, the oblique `PlanarInterface`, the plate; that the two storage modes
  sample a sharp edge at different points, and how to check a result through one for
  convergence (V26); that a plane declared in a port's geometry is taken at its word, so
  that a wrong geometry overrides the path the elements gave it (§4.8).
- [Energy and flux in a medium](../../../guide/free-space/flux.md): the p-wave difference of
  §4.2, with its size at a given tilt.
- Docstrings on every public name.
- Three gallery examples: crossed-beam SHG FROG on a line grid; a two-stage OPA with a
  birefringent plate between the stages, after the worked example of Part III on a grid
  small enough for the gallery; a translating-wedge interferometer's delay scan (V24).

### 9. Compatibility and impact

- **Additive.** SEP 8's inside launches are unchanged. `PlanarInterface` is unchanged in
  its existing calls (Q5).
- **Output schema.** A crystal file records its entrance face and the realised launch;
  an exit plane's provenance records the exit and its report. `PlaneGeometry` (SEP 31's
  record) and the plane file gain a field `held`, the held transverse shift; a file
  written before it reads as $(0,0)$. Two planes whose held shifts differ are no longer
  `oriented_as` each other.
- **Identity.** The configuration hash of a crystal run gains the realised launch, so a
  hash changes across versions, as the project's hashes may. A run launched from a plane
  also records its axis (the first plane member's position, path origin, normal and x
  axis) in the realised launch, which its exit planes continue.
- **The thin-screen certificate.** Its defect is taken in the vector flux (§4.2), so a
  screen that scatters p light to steep angles can be refused where it was admitted.
- **Uniform Jones maps.** `PolarisationTransform` and `Mirror` act on equal-flux amplitudes
  on line and Cartesian planes (§4.2), so their output for oblique content changes at second
  order in the angle.
- **SEP 34's plane statistic.** A plane's energy becomes the vector flux wherever $E_z$ is
  defined, with the per-component reading as a diagnostic (§4.2, Q9). SEP 34 is Final, a
  historical record: the phase that makes the change adds a decision record (ADR), updates
  the manual's flux page, and names the ADR in SEP 34's **Superseded-by** field, with a
  note that only the plane statistic is replaced.
- **`Alignment`'s displacement.** A displacement that carries more than $10^{-4}$ of the
  energy past the window's edge is refused (§5.5); it wrapped without notice.
- **SEP 31's elements.** `ThinLens` and `TransmissionMask` gain `centre` and
  `warn_offset`, `Aperture` gains `warn_offset`, and `Aperture.centre` defaults to `None`
  (the path axis). Every centre is now relative to the path axis, and `Alignment`'s tilt
  pivots about it: on a plane with no held shift nothing changes, and with one the
  elements act where the beam is rather than about the window centre (§4.8). A
  `TransmissionMask` given as samples is refused on a plane with a held shift. A new
  warning class, `OffAxisWarning`, joins the package's catalogue of `SolpropWarning`s,
  as do `WindowDelayWarning` and `WindowShiftWarning` (§4.7).
- **Exit planes.** A crystal run's exit plane has its path origin on the run's axis
  advanced by the length run (§4.6), where it was at the laboratory origin: a run
  launched at its own axis now has its exit origin at $(0,0,z-z_0)$.
- **Kernel contract.** The kernel is unchanged; the crystal tables gain the flag that
  lifts the product-box checks for a handed-over launch (§6.5). SEP 8's rule that a
  launch is exactly zero outside the box holds for every launch SEP 8 defines.
- **Line planes.** `couple` of a line plane into any port but a line run's own basis,
  which today reports an incident energy in J/m as J, is refused (§5.6); `Outcouple`
  onto a line grid, which today returns the
  $y=0$ cut of a guide's exit, is refused.
- **Validated results.** None of SEP 8's change.
- **Luna.jl.** It has no crystal route; nothing to record.

### 10. Alternatives considered

- **Faces as launch arithmetic left to the user**, today's practice. It is error-prone for
  an extraordinary or biaxial branch, and it cannot carry a sampled field across a face.
- **A plate as a frequency-only Jones matrix** (`PolarisationTransform`). It has no angle
  dependence, so no effective thickness, no displacement and no walk-off: the tilt that a
  user turns to tune the plate would do nothing.
- **A plate as a crystal run with χ⁽²⁾ = 0.** Correct, and the reference of V10, but it
  marches a linear problem that has a closed form per plane wave, and it cannot be
  tilted, since a crystal run's faces are normal to its $z$.
- **A tilted plate on a grid in the plate's frame.** The beam then has a large central
  $\mathbf q$, and the window must hold its oblique footprint and its walk across the
  plate. The plane-wave form needs neither.
- **A projection as the reflectionless crystal face**: the laboratory launch's
  $a=F_{xy}^{-1}\mathbf E_\perp$, or the tangential field projected on s and p, scaled to
  equal flux per column. Both conserve the flux of a pure branch but not of a
  superposition off the principal planes (§4.3), and neither is the lossless part of the
  physical face.
- **The polar factor of a projection** rather than of the Fresnel transmission. For the
  flux-dual projection $b=L_+^aV_+a=Ca$, which uses $\mathbf E_\perp$ and
  $\mathbf H_\perp$ together, this is no alternative: $T_{\rm in}=C^{-1}$, so its polar
  factor is the reflectionless face up to the adjoint (§4.3, §4.4). The polar factors of the
  projections that use $\mathbf E_\perp$ alone conserve flux but are not the reflectionless face
  (they differed from it by $5\times10^{-5}$ to $9\times10^{-4}$ in the checks of Part
  III): Fresnel would then differ from the reflectionless face by more than a loss, and entrance and exit
  would not be exact inverses.
- **Two SEPs**, one for faces and one for chaining. They meet at one plane, and the
  chaining SEP would have to fix a placeholder face model for the faces SEP to replace.
- **A reflectionless model first, with Fresnel later.** Both models need only the 2×2 overlap
  $C$ of §4.4, the Fresnel face its inverse and the reflectionless face its polar factor, and
  neither needs the crystal's backward pair. Once $C$ exists the second model costs
  almost nothing (§6.8), so both arrive together.
- **A handed-over state cut at the product box.** It keeps SEP 8's seam rule for every
  launch, but the split run then departs from the one run by the square root of the
  removed share, so that V11 checks the cut, not the faces, and every hand-over needs a
  nonzero launch budget (§4.8).
- **A plate defined against the outside medium it replaces**, the draft's rule:
  $J$ times $e^{-iK_z^ad}$, with the output plane at the input plane and the `FreeSpace`
  lengths around the plate including its thickness. A plate between two butted crystals
  then needs the outside medium over its thickness subtracted by the user. It was the
  source of V10's first 5.65 % discrepancy and of the worked example's $d/z_R$ phase
  error (Q13).
- **A `replaces=` parameter**, the thickness of outside medium a plate stands in for. It
  keeps the air-relative rule and adds a parameter whose right value depends on the rest
  of the chain.
- **Negative `FreeSpace` lengths** to take away the air a plate replaced. SEP 31 §4.6
  treats a negative material length as a reconstruction operation, not as propagation, and
  a negative leg in a forward chain is easy to misread.
- **The air-relative rule documented**, with the subtraction left to the user. It leaves
  the error of the worked example in place for anyone who misses the rule.
- **An output plane at the slab's on-axis length $d/\cos\alpha$**, so that a tilted plate
  advances the plane by the beam's path in it. The plane would then lie beyond the exit
  face, with outside medium inside the element, mixed with the user's `FreeSpace` legs.
- **The plate's displacement held in the field by default.** It needs no change to
  `transport`, but a window must be sized for the shift, and `FreeSpace`'s wrap test
  refuses small windows; it remains an option of the element (§4.7).
- **The first plane member's beam position (path origin plus held shift) as the run's
  axis, with requested members placed relative to it.** That position depends on the
  storage mode: the held shift is the displacement under `"origin"` and zero under
  `"window"`, so external and inside members would move with it and the storage mode
  would change the physics (§4.8).
- **Refusing a held shift at a lens, aperture, mask or tilt**, which would keep those
  elements about the window centre and still keep the storage free of physical effect.
  It makes `"origin"` nearly useless in any chain with a lens, which is most of them:
  every such chain would need `Recentre()` or `"window"` first (§4.8).
- **The ledger as a record on the plane**, so that a later `transport` call names the
  element that displaced the beam. It needs a non-physical record beside the held shift
  that every element and the plane file must carry; within one call the ledger is
  local and the second trigger covers later calls without the cause (Q21).
- **A centre for `Alignment`'s tilt.** The pivot changes only a constant phase, so the
  tilt pivots about the path axis and neither takes a centre nor warns.
- **Refusing to mix a displaced plane member with requested members.** It would force
  `"window"` on every such launch, with a window sized for the shift, and give no way to
  re-centre a beam as a bench realignment does.
- **Dropping each plane member's origin**, the earlier rule. A displacement held under
  `"origin"` was lost and the same one held under `"window"` kept, so the storage mode
  changed the overlap of the beams and the conversion (§4.8).
- **Interpolating a radial field onto the Cartesian nodes.** Its error depends on the
  interpolant, and waves beyond the Cartesian band fold back to other angles unseen (§4.8).
- **A radial-to-Cartesian step inside `couple` or the crystal launch.** It would choose the
  place of the conversion for the user, who gains most by imaging the beam first, and would
  hide its two losses.
- **An `energy` argument on `couple` or `CrystalLaunch.plane`.** Shorter, but it would
  replace the energy that the first stage computed, up or down, with nothing in the
  plane's history to say so. An `Attenuator` records the loss and cannot add energy (§5.5).
- **A multiple of the identity in `PolarisationTransform`** as the only attenuator. It
  works, but the user must find it, and must take the square root by hand.
  `SpectralTransfer(..., efficiency=)` takes the root itself, but asks for a phase element
  to go with it.
- **An entrance column evanescent inside refused by name.** Counting it against the
  launch budget has the same effect when it matters and needs no separate refusal (§4.1).
- **Line grids deferred to a later proposal.** The prototype admitted line planes in
  `transport` with 82 lines of source, one new kernel (the 1-D Fresnel output) and no
  element redesigned, and isotropic media needed nothing more, so they stay here.
- **A bound on the radial approximation's error** from the dropped phases and the
  walk-off. It misses the turning of the eigenpolarisations; the azimuthal quadrature
  gives the error itself at the cost of a small Cartesian plane (§4.7).

### 11. Phases

1. **The face solve and the launch from outside** (`numpy_ref`). The face physics module:
   the overlap $C$ (§6.3), the Fresnel transmission and its polar factor, both models at
   the crystal entrance; `Face`; `CrystalLaunch.external`, with the member built in its
   own frame (Q10, settled); the energy before the face, on what the grid can carry; the
   sampled inside launches; the identity key. Verifies V1, V2 (uniaxial and biaxial), V4
   to V6 at the entrance, V14 for the realised launch, V21, and V20 for its refusals.
   States the measured limits of a tilted launch (§4.5); decides Q16 for the entrance.
2. **The exit, the oblique isotropic interface and line-grid transport.** `crystal_exit`
   and `field_plane` with `exit` on a crystal file, under both models, from the overlap
   of Phase 1; the crystal frame's tables in the plane-reference record (§4.6); total
   reflection; the grazing share; the oblique s/p `PlanarInterface`; line planes in
   `SpatialState` and the admitted elements, with `Attenuator`, the `"slit"` shape, the 1-D Fresnel
   output and the line refusals of §5.6; `FieldPlane.from_analytic` on a line; far-field
   and aperture readings outside. Verifies V3, V4 and V5 at the exit, V7, V12, V16, V18
   and V19. Decides Q5 and Q19, and implements the vector-flux plane energy of Q9 with
   the thin-screen certificate and the uniform Jones maps in that measure (§4.2, V27, V28).
   Verifies V29 on planes.
3. **Linear plate**, under both models: tilted, isotropic and birefringent, on line and
   Cartesian grids, and untilted on radial grids by the azimuthal approximation of §4.7
   with its computed error and warning (Q12, settled); the held shift carried by
   `transport`, the three displacement modes and `Recentre` (Q3, settled); the lens,
   aperture, mask and tilt about the path axis with their `centre` and `warn_offset`,
   and the ledger and `OffAxisWarning` in `transport` (§4.8, §5.5); the threaded solve,
   the uniaxial closed form and the range rule of §6.8. Needs
   Phase 1's overlap; its line-grid cases need Phase 2's line planes, and V10 needs
   Phase 2's exit. Verifies V8, V9, V10, V22, V23 and V24, V26's transport-level cases
   (the laboratory position independent of the storage mode through `transport`, a
   `Mirror` and every position-dependent element, `Recentre`, `"recentre"`, the warning)
   and V20 for its refusals, with the face-to-face plate
   and its advance of the plane
   (§4.7, Q13, decided). Decides Q15, Q20 and Q21.
4. **Hand-over into a crystal.** The crystal input port, `couple` with the crystal model,
   `with_input` and `runner` on the route, the start from a plane with the product-box
   exemption (§4.8); the frame, orientation and time origin carried (Q2, settled); the
   placement of plane members at their laboratory positions and its refusals (§4.8);
   the run's axis recorded in the realised launch and the exit plane continuing it
   (§4.6; the exit itself is Phase 2's);
   crystal → fibre on Cartesian grids; a radial plane into a crystal by `to_cartesian`, and
   scalar planes in the crystal launch (V30). Verifies V11, V13, V15, V14 for sampled planes
   and plane members' positions, V26's launch-level cases, V29's launch and V20 for its refusals, and records V25. Decides Q8 and Q22, implements Q14's vector-flux accounts, and decides Q16 for a launch from a plane, and
   confirms §6.5.
5. **Native backend.** The launched state and the start from a plane on the native CPU
   build. Verifies V17.
6. **Documentation and gallery.** The pages and examples of §8.

### 12. Open questions

- **Q1 (settled in the draft).** What the reflectionless crystal face is, and whether it
  conserves flux off the principal planes. Settled by the measurements of Part III: the
  simple projections do not; the reflectionless face is the polar factor of the Fresnel
  transmission $C^{-1}$ (§4.3, §4.4), which does by construction.
- **Q2 (settled by the prototype).** How the receiving run's frame relates to the
  sender's. The receiving crystal's own `CrystalFrame`, stated, with the plane's
  reference as its time origin and the samples unshifted (§4.8). It worked with SEP 31's
  coupling origin and no other mechanism: a split run's exit plane has the one run's
  delay to $10^{-12}$ relative.
- **Q3 (settled by the prototype; positions decided).** Where a plate's lateral
  displacement is held: by default in a shift the plane holds in its own axes beside its
  path origin, the reference branch's shift at the carrier, added by `transport` and
  carried by a later `Mirror`; the window remains an option, and `"recentre"` removes
  the shift as a physical realignment (§4.7). The author decided on 2026-12-21 that
  positions are laboratory positions, so the choice between the held shift and the
  window has no physical effect: a receiving crystal run places every plane member at
  its path origin plus held shift, relative to the first plane member's path axis, and
  external and inside members at their requested positions relative to that axis
  (§4.8). `Recentre()` puts a beam back on its path axis (§5.5). The author decided later
  the same day that every position-dependent element acts about the path axis, so the
  statement holds through every `transport` element too; that `transport` warns of a
  lens, aperture or mask on the axis meeting a beam off it (`OffAxisWarning`, §5.5);
  that a run's exit plane continues its axis (§4.6); and that the first plane member
  defines the axis, member order mattering when path origins differ (§4.8).
- **Q4 (settled in the draft).** The conditioning of the plate's transfer near an optic
  axis. No loss of accuracy was found, on or near the axes of a uniaxial and a biaxial
  crystal (§4.7, Part III). This concerns $J$ alone; the reference branch's delay and
  displacement at a conical point are a separate matter, refused by the one-sided test of
  §4.7, with a stated delay under `"window"` as the route round it (Q15).
- **Q5 (Phase 2).** How the exact oblique `PlanarInterface` is selected without changing
  existing results: a `model` keyword whose default keeps today's coefficient, or a new
  element.
- **Q6 (settled in the draft).** Whether SEP 8's branch sign gauge cancels in the plate's
  transfer. It does, to $10^{-15}$, under both models (§4.7, Part III).
- **Q7 (decided).** Where an energy request applies relative to the face. Decided by the
  author on 2026-12-18: before the face, in the outside medium (§4.5). #1028's peak- and
  average-power launches will follow the same rule.
- **Q8 (Phase 4).** How the paraxial coupling models of `couple` treat $E_z$ of a tilted
  exit beam, and whether a tilt beyond a stated angle is refused there.
- **Q9 (decided).** Decided by the author on 2026-12-21: a plane's energy is the vector
  flux wherever $E_z$ is defined, with the per-component reading as a diagnostic; a
  run's statistics per step keep the model's own measure; the isotropic reflectionless
  face conserves the vector flux (§4.2). It replaces SEP 34's plane statistic (§9). The question
  was: the difference between SEP 34's per-component measure and the vector
  flux for p-polarised content at large tilts (§4.2): whether a plane's energy statistic
  keeps the scalar measure with the vector reading reported beside it, or a vector
  measure is added for planes on which $E_z$ is defined; and, with it, whether the
  isotropic reflectionless face conserves the vector flux (as proposed) or the scalar
  measure. It must be settled before the exit is usable: under the scalar measure a
  p-polarised exit plane's energy reads low by $\cos^2\theta_a$. Measured in the
  prototype: a p beam at 0.1 rad reads $0.990033=\cos^2(0.1)$ of its vector flux, an s
  beam 1; at the exit the per-component reading falls below the vector flux by
  $1.4\times10^{-6}$ (line, harmonic in the extraordinary polarisation) and
  $4.5\times10^{-6}$ (Cartesian, ordinary beam through BBO), the $\cos^2$ of the angular
  spread; for 100 µm beams through a plate at 0.3 to 0.6 rad, below $10^{-12}$; across the
  worked example's hand-over, $9\times10^{-10}$. Nothing measured forces the decision at the
  use cases' angles.
- **Q10 (settled by the prototype).** The outside beam on the face: built in its own
  frame (§6.4, option A), exact to $10^{-13}$ for a Gaussian. The paraxial screen
  (option B) has a field error of $c_m\tan\theta/(kw)$, with $c_m$ set by the profile's
  order (§6.4, V21), and is admitted only for super-Gaussian members until the
  interpolated transform exists, while that error is below the launch budget.
- **Q11 (settled in part; the rest is follow-on).** The radial-to-Cartesian regrid of a plane, for a radial plate
  run into a crystal (#1018, fourth piece), was taken up by the author on 2026-12-24 and
  prototyped (§4.8, §5.5, V30). Left to a later proposal, and in no phase of this one: an
  exact rotation of a plane onto a tilted beam's own axis, for a tilted exit beam into a
  fibre. Until then `Alignment`'s paraxial tilt is the tool on a Cartesian plane.
- **Q12 (settled by the prototype).** The level at which the radial approximation of
  §4.7 warns: an rms relative field error of $10^{-3}$. In V22 the in-plane-axis plates
  ($10^{-6}$ to $2.5\times10^{-5}$) stay far below it, and the oblique-axis plates
  ($1.15\times10^{-3}$ for 0.2 mm of quartz, $2.1\times10^{-2}$ for calcite) exceed it.
- **Q13 (decided).** How a plate that fills a gap is stated. Decided by the author on
  2026-12-20: the plate is a face-to-face element, $J=P^{-1}T_{\rm out}\,{\rm diag}(e^{iK_{z,j}d})\,T_{\rm in}P$
  with no outside medium in it, from the beam-frame plane through the entrance-face point
  to the one through the exit-face point, advanced by $d\cos\alpha$ (§4.7). A plate between
  two butted crystals then needs nothing beside it, and the `FreeSpace` legs around a plate
  hold only the outside medium the beam actually crosses. Reasons: it is what the
  hardware is, so a chain is written as it is built; it puts no outside medium inside the
  element to mix with the user's `FreeSpace` legs; and it needs no new parameter and no
  negative length. The draft's rule, $J$ relative to the outside medium the plate
  replaces, made the worked example's chain, which omitted the compensating outside leg,
  carry a transverse phase error of order $d/z_R$ (about $10^{-4}$ rad there, about
  0.3 rad for a 100 µm beam and a 7 mm plate); with the face-to-face plate that chain is
  exact in this respect. The alternatives are in §10.
- **Q14 (decided).** Decided by the author on 2026-12-21 with Q9: every account across a
  hand-over reports the vector flux, the plate's included (§4.2, §4.8). The question
  was: which single energy measure the accounts across a hand-over report.
  Five are in play (§4.8). They close in the worked example only for a reader who knows
  which is which: under reflectionless faces to $2\times10^{-15}$, under Fresnel faces to
  $2.7\times10^{-10}$, because the plate reports its Fresnel loss in the per-component
  measure and the faces in the vector flux, which differ by $6\times10^{-9}$ of the energy
  there and would differ by $\cos^2\theta$ for a tilted or tightly focused beam. The
  prototype proposes the vector flux for every account, the plate's included. Tied to Q9.
- **Q15 (Phase 3).** How the plate's reference branch is named. The prototype names it by
  speed, `"slow"` or `"fast"`, but a design names it by polarisation: in the worked
  example the pump must stay in place, and its branch is the slow one in MgF₂ (positive
  uniaxial, pump along the optic axis) but the fast one in calcite with the same layout;
  a wrong guess moves the pump by 270 fs in the window instead of the signal. Proposed by
  the prototype: `reference` may also name a laboratory polarisation (`"x"`, `"y"`) or
  the branch along a stated direction, besides slow and fast.
- **Q16 (Phases 1 and 4).** Whether the entrance account is given per bin and per branch,
  as the exit report is per bin. The prototype's entrance account is a total; the share
  of each band (pump, signal, idler) on each of the receiving crystal's branches had to be
  read back from the second crystal's file. That share is the check that the receiving
  crystal's axes lie where the design wants them: nothing else would report a pump
  entering as an ordinary wave because the second crystal's azimuth was wrong. In the
  worked example the pump band entered the second crystal's extraordinary branch to
  $1-3.4\times10^{-9}$.
- **Q17 (follow-on).** How launches at large tilts meet SEP 8's admitted cone. The cone is
  set by the grid and, separately, by `cutoff_fraction` (§4.5); raising the latter admits
  a tilted launch on a fine grid, until the cone that must exclude the optic axis is too
  narrow for the beam itself (about 26° in a type I BBO run). An option for a later
  proposal: a tilted computational frame, whose $z$ follows the beam, so that the grid
  need not hold the tilt at all.
- **Q18 (settled).** The content floor's hard cut, whose edge spills into the edges of
  the time window at the floor's level. By default there is no floor and so no cut inside
  the crystal's model range; the spill of a floor the user asks for is documented (§6.8).
  Agreed by the author on 2026-12-22.
- **Q19 (Phase 2).** Whether `ThinLens` gains an `axis=` parameter that makes it a
  cylindrical lens on any Cartesian plane, so that a line lens has a Cartesian
  counterpart of the same name (for V19 and the crossed-beam and slit sketches of §5.7),
  or the asymmetry is documented.
- **Q20 (Phase 3).** The held shift's name and home. The prototype holds it as
  `PlaneGeometry.held`, beside the path origin, normal and axes, so that the plane file
  and `oriented_as` carry it with no new record; the alternative is a field of
  `FieldPlane` beside the geometry, which keeps `PlaneGeometry` to the path alone.
- **Q21 (Phase 3).** Whether a plane carries its side-effect displacements across
  `transport` calls. The prototype keeps the ledger of §5.5 within one call: a later call
  still warns of an off-axis beam, from its centroid, but cannot name the plate that
  moved it. Carrying the ledger would need a non-physical diagnostic record on the plane
  (beside the held shift, out of the identity key), cleared by `Recentre` and imaged by
  `Mirror`; it would also let the warning survive a save and reload of the plane.
- **Q22 (Phase 4).** The port's position and its warning. `couple` takes the port at its
  own path origin, and a plane whose path has advanced must be declared in the port's
  coordinates through `transport(..., geometry=port.geometry)`, which is trusted with no
  check that the path arrives there; and `couple` warns of an off-axis beam only when
  the plane holds a shift, so a plate's shift kept under `"window"` couples silently.
  Open: whether `input_port` takes a position (and `couple` then checks the plane against
  it), and whether `couple` takes the ledger of Q21 so that it can name a plate's shift in
  either storage. Warning on every displaced beam was tried and broke about 20 tests
  that couple a displaced beam on purpose.

### 13. References

1. D. W. Berreman, "Optics in stratified and anisotropic media: 4×4-matrix
   formulation," *J. Opt. Soc. Am.* **62**, 502 (1972). doi:10.1364/josa.62.000502
2. S. J. Byrnes, "Multilayer optical calculations" (2016).
   doi:10.48550/arxiv.1603.02720
3. G. Cerullo and S. De Silvestri, "Ultrafast optical parametric amplifiers," *Rev. Sci.
   Instrum.* **74**, 1 (2003). doi:10.1063/1.1523642
4. C. Manzoni and G. Cerullo, "Design criteria for ultrafast optical parametric
   amplifiers," *J. Opt.* **18**, 103501 (2016). doi:10.1088/2040-8978/18/10/103501
5. K. W. DeLong, R. Trebino, J. Hunter and W. E. White, "Frequency-resolved optical
   gating with the use of second-harmonic generation," *J. Opt. Soc. Am. B* **11**, 2206
   (1994). doi:10.1364/josab.11.002206
6. R. W. Boyd, *Nonlinear Optics* (Elsevier, 2020). doi:10.1016/c2015-0-05510-1
7. M. C. Simon, "Refraction in biaxial crystals: a formula for the indices," *J. Opt. Soc.
   Am. A* **4**, 2201 (1987). doi:10.1364/josaa.4.002201
8. D. Brida, C. Manzoni and G. Cerullo, "Phase-locked pulses for two-dimensional
   spectroscopy by a birefringent delay line," *Opt. Lett.* **37**, 3027 (2012).
   doi:10.1364/ol.37.003027
9. E. Fresch, F. V. A. Camargo, Q. Shen, C. C. Bellora, T. Pullerits, G. S. Engel,
   G. Cerullo and E. Collini, "Two-dimensional electronic spectroscopy," *Nat. Rev.
   Methods Primers* **3** (2023). doi:10.1038/s43586-023-00267-2

## Part II — Implementation record

### Phase 1 report — The entrance face and the launches from outside

*Written by Claude (Opus 5.6), an AI, on 2026-12-28, from the phase's commits, the
measurements recorded while it was built and runs made for this report. "Measured" means a
run of this code; what is inferred is said to be.*

- **Scope:** phase 1 of §11, 2026-12-28, on `numpy_ref`. Implemented by Claude Opus 5.6
  (AI) for Chris Brahms on `feature/sep-0062-faces-plates-handover`: commits 0e06bffef
  (status), da7762a2f and 73392d53a (the face), 5c3c4b96b and c30341478 (the records),
  53f0ad688, c71f81d06 and 7ce8b1f60 (the tilted beam), b74539ad2, e677a7175 and 8759be4c1
  (the launch through the face), ac3aaa1a7 and 84dbda1ba (sampled fields), 0526e36d7 (the
  run's entrance, report and file), bc7a8e199 (merge), 70c04e91b and 59d2b605d (merge),
  8e9138228 and 50fa7be8e (the manual), 845ba53e3 to 543f7c3c7 (corrections), 37f2de3a6,
  4e095b70a and 6f5f4e3bf (measured pulses) and the commits of this report.
- **Delivered:**
  - Physics: `src/solprop/crystal/face.py` (new): `Face`, `FaceModel`, the outside waves,
    the overlap $C$ and both entrance maps. `src/solprop/crystal/launch.py`:
    `CrystalLaunch.external` and `.sampled`, `ExternalBeam`, `SampledLaunch`.
  - Translation: `src/solprop/translate/crystal_external.py` (new): the beam in its own
    frame on the grid's columns, the wrap rule, the light that no column holds and the
    check next to grazing. `src/solprop/translate/crystal_face.py` (new): the maps over a
    grid, and the outside index. `src/solprop/translate/crystal_launch.py`: the three
    kinds of launch (beams inside, beams from outside, sampled fields), their budget and
    `MemberAccount`.
  - Driver and file: `Simulation.from_crystal(..., entrance=)`, the entrance and
    launch-member rows of the construction report (`src/solprop/driver/routes/crystal.py`),
    the group `/crystal/launch` (`src/solprop/driver/crystal_record.py`), the entrance in
    the configuration, and the digest of a sampled array
    (`quantised_digest`, `src/solprop/coupling/plane.py`).
  - Tests: `tests/crystal/test_crystal_face.py`, `tests/translate/test_crystal_external.py`
    and `tests/translate/test_crystal_sampled.py` (new);
    `tests/crystal/test_crystal_launch.py`, `tests/translate/test_crystal_launch_state.py`
    and `tests/driver/test_crystal_{simulation,envelope,records,report}.py`.
  - Pages: `docs/guide/free-space/crystals.md` (launching from outside, launching a sampled
    field, the construction report), `docs/guide/results/output.md`,
    `docs/guide/results/resuming.md`, `docs/api/index.md`, `docs/dev/architecture.md`, the
    noncollinear OPA example's stored output, and
    `changelog.d/crystal-outside-launch.added.md`.
- **Deviations from the proposal:**
  - *No paraxial tilt screen.* §6.4 admits option B only until the interpolated transform
    exists. The transform of $e^{-(r/w)^{2m}}$ depends on $\kappa'w$ alone, so a
    one-dimensional table and a cubic spline at a spacing of 0.02 in $\kappa'w$ give every
    super-Gaussian, within $1.1\times10^{-9}$ of the peak for $m$ = 2, 4, 8 and 20. Every
    shape is therefore built by option A, and V21's rows on option B have nothing left to
    test.
  - *The front's delay is measured from the formed beam.* A Gaussian's spreading formula
    understates the width of a super-Gaussian with `propz` by 3 to 16 times ($m$ = 2 to 8,
    30 µm, 5 mm). The footprint is instead read from the beam's fluence at the face.
  - *The wrap rule also counts the delay of the beam's divergence.* §4.5 counts the front's
    tilt alone. A beam far from its waist is also late at its edge, whatever its angle.
    The rule is now $2(L+D)\le$ half the time window, with $L=n_aX\sin\theta_a/c$ for the
    footprint's reach $X$ and $D=n_a|{\tt propz}|(1/\cos\theta'_e-1)/c$, $\theta'_e$ the
    angle beyond which $10^{-6}$ of the energy lies in the strongest bin. It was tried on 64
    super-Gaussians ($m$ = 2 to 20, waists of 5 to 30 µm, a 20 fs pulse, untilted, on line
    grids, a window of 213 fs). 27 are admitted, the worst with $8\times10^{-9}$ of its
    energy outside the window. The rule is conservative: of the 37 refused, seven have less
    than $10^{-6}$ outside. The lowest prediction was 55 fs for a measured 75 fs, a factor of
    1.37, which the factor of two in the rule covers; Gaussians are predicted 1 to 15 % low.
  - *A pulse that arrives away from the window's centre is held to the window too.* §4.5's rule
    does not see a pulse's own delay. A beam of 68 µm waist at 0.3 rad, 30 fs, in a window of
    767 fs was admitted with `t0` = 300 fs and had 1.2 % of its energy in the first tenth of
    the window. The launch is now refused as well when $T+L+D$ exceeds half the window. For a
    pulse whose delay and phases are stated, $T$ is the reach of the pulse without its delay and phases, plus the largest group delay that
    `t0`, the phases and the outside dispersion over `propz` together give the bins that hold
    all but $10^{-6}$ of the energy. It is read from the phases, so that a delay of a whole
    window is seen. The case above is admitted at 100 fs and refused at 150 fs. The rule
    applies only where these move the light by a time step or more. Applied to every pulse it
    refused 14 launches of the existing tests, whose undelayed pulse alone fills a short
    window (a reach of 80.06 fs against 79.78 fs, for example).
  - *A measured pulse is held to the window by what stands above its noise.* A `DataPulse` or
    a `TimeDataPulse` holds a delay and a chirp of its own, which the rule above cannot read
    from stated phases. The pulse is formed on a window at least eight times longer, with its
    own delay, `t0`, `phases` and the dispersion over `propz` together, so that one can undo
    another. $T$ is then the furthest time at which its power exceeds a tenth of its peak, and
    the rule applies to a pulse at the centre too. Fainter light is never refused. When more
    than $10^{-4}$ of the energy lies beyond the window the launch warns once, with the share
    and what to do about noise and about a second pulse. Holding all but $10^{-6}$ of the
    energy to the window, as for a stated pulse, refused ordinary noisy data.
    A record centred at 300 fs, in the case above, had 1.2 % of its energy on the wrong side
    and is refused. A record at 200 fs with `t0` = −200 fs is admitted. Records and spectra
    with noise floors of $10^{-4}$ to $10^{-2}$ were admitted in all 144 cases tried, at 0 and
    0.2 rad. A second pulse of 9 % at 600 fs is warned about, with a share of 0.083. In five
    cases the share agreed within 0.1 % with that of the field formed on a window 16 times
    longer.
  - *Light that no column holds is counted directly.* §4.5 judges what the mask, the box and
    grazing remove from the columns. Light beyond the grid's last column is on no column, so
    that share cannot see it. In a measured case, 800 nm and 2400 nm of equal energy at
    0.30 rad, the grid held none of the 800 nm light; the launch was admitted and the
    2400 nm light was given the energy of both. The lost light is now integrated in the
    beam's own frame, against the whole beam, and is refused above the launch budget with the
    remedy named. The same pair is admitted at 0.1 rad with 1.000 µJ/m in each colour, and
    refused at 0.28 rad (lost share 0.4953) and from 0.29 to 0.32 rad (0.5000). The count
    agrees with an independent integral over laboratory directions within the 3 % asserted,
    on line and Cartesian grids.
  - *The columns' energy is compared with the beam's own next to grazing.* $|b|^2$ grows as
    $1/k_z$ towards grazing, so a column that falls on $k_z=0$ to rounding, as on a window of
    a whole number of wavelengths, can outweigh all the others, and the scaling to the
    requested energy then moves energy from one colour to another. In every bin whose cone
    reaches grazing the columns' energy is compared with the beam's own integral. The launch
    is refused if the summed difference exceeds $10^{-6}$ of the beam, or the launch budget
    if that is larger. A launch with no such bin is not touched. Before the check, p light of
    2 to 3 µm waist at 1.2 rad and more moved up to 0.44 of the energy between colours at a
    budget of $10^{-6}$, and $7\times10^{-4}$ at the default budget. With it, 800 nm light of
    3 µm waist at 1.3 rad is refused on a window of 200 µm and admitted on one of 200.2 µm,
    with an error of $6\times10^{-9}$. A 2 µm waist at 1.25 rad stays refused on both at a
    budget of $10^{-6}$, since the sum over the columns near grazing is itself off by more.
  - *The outside medium may absorb a little.* §5.1 and §5.6 ask for a lossless one. optmat's
    fused silica has loss in bins that hold no light, and was refused on every field grid
    tried. The crystal's face now takes the rule §4.4 sets for the isotropic faces: it uses
    the real index, and refuses the launch when
    $|\mathrm{Im}\,n|/(\mathrm{Re}\,n\cos^2\theta)$, averaged over the energy of all the beams
    from outside, exceeds $10^{-4}$. A launch from fused silica is equal to the bit to one from
    its transparent version. A loss of $9\times10^{-5}$ is admitted at normal incidence and
    refused at 0.45 rad.
  - *The outside index is read on the active bins only.* A real air or glass model need not
    cover the bins outside the band. In the band, an index that is not positive where there is
    no light is interpolated from its neighbours, and is refused where there is light.
- **Decisions:** none needed an ADR.
  - *The face is the run's, not the member's*: `ExternalBeam` holds the direction and the
    polarisation, and one `entrance` serves every member from outside. An entrance with no
    such member is recorded and changes nothing else.
  - *Q16, for the entrance: per bin and per branch.* Each member's `launched` has the shape
    `(2, n_omega)`, 16 bytes per bin; the printed report gives the branch totals and the file
    the arrays. `given`, `reflected`, `component_energy` and `removed_share` are totals.
    Q16 stays open for a launch from a plane (Phase 4).
  - *A sampled array is cut at the mask and at the product box, and judged over every bin.*
    It is never rescaled, so light outside the active band would otherwise vanish without a
    word. §4.8 exempts plane members only.
  - *The file gains the group `/crystal/launch`*, outside the resume key; the output schema
    stays 4.
  - *Each launch member and its account have a `kind`*: `branch`, `fields`, `external`,
    `sampled branches` or `sampled fields`. The report's rows follow it, and the file records
    it in `/crystal/launch/kind`. Phase 4's plane members add theirs.
  - *The digest of a sampled array* rounds its values to 40 of their 53 significant bits. A
    change of one unit in the last place still alters the rounding of about one value in
    8192, so a large array computed again on another machine may give another key. The resume
    is then refused; it is never a wrong result.
  - *Every crystal run's configuration changes*, since it records the entrance and the new
    fields of a launch member even when they are unused. A crystal file written before this
    phase is read as before, and its run cannot be resumed.
- **Corrections to figures of Part I**, which is left as accepted:
  - *§4.2's 6.9 % is 6.48 %.* The share of the 20 µm s beam at (0.02, 0.015) rad in the
    column-wise p is $(1-e^{-r^2/2})/r^2$ with $r=k w\sin\theta$, 6.48 % at 800 nm. The
    launch gives it (`test_two_tilts_on_a_cartesian_grid_keep_their_polarisation`), and so
    does the prototype when run again.
  - *§4.5's 5.4 % for BBO at 0.1 rad is a principal-plane figure.* The orientation used in
    the prototype's line-grid tests, `from_wave_normal(40°, 30°)`, leaves the optic axis in
    the $x$–$z$ plane, so s and p do not mix. The 5.4 % is a p beam on the extraordinary
    branch alone, at its index for that angle, which lies between the principal indices. Run
    again: s 6.243 %, p 5.400 %. With the axis turned 30° out of the plane both branches are
    filled, and s loses 6.066 % and p 5.575 %. This phase's tests turn the axis out of the
    plane. The figures of V4 and V5 are per plane wave, with $\mathbf q$ at several azimuths,
    and do not depend on this. V30(d), on a Cartesian grid, was not checked here.
  - *§4.5's delay $n_ax\sin\theta_a/c$* uses the phase index, and the code follows it,
    with the largest index over the bins that hold light. Physically the front moves with
    the group index, about 1 % larger in fused silica: well inside the factor of two.
  - *§4.5 says that the pulse's centre crosses the face at $t=0$.* By its own formula, which
    takes off the group delay at the grid's reference frequency, that holds only for
    `propz` = 0, in vacuum, or for a carrier at the reference. Another colour arrives
    ${\tt propz}\,(1/v_g(\lambda)-1/v_g(\lambda_{ref}))$ later: 17.8 fs for 515 nm against
    800 nm over 0.5 m of air at 1 bar. The formula is kept, by the author's decision, since
    `SpatialPulse` and the members inside the crystal use it too. `t0` is then the timing at
    the waist, and the manual says how to cancel the difference with it.
- **Verification:** on the phase's branches, on macOS arm64, double precision. Tests are in
  `tests/crystal/test_crystal_face.py` (F), `tests/crystal/test_crystal_launch.py` (L),
  `tests/translate/test_crystal_external.py` (E), `tests/translate/test_crystal_sampled.py`
  (S) and `tests/driver/test_crystal_simulation.py` (D).

  | # | Measured | Test |
  |---|---|---|
  | V1 | Flux equal on both sides to the last bit at 179 angles from 0 to 89°, for indices 1 to 1.5, 1 to 1.66 and 1.33 to 1.5; the factor at normal incidence within $4.5\times10^{-16}$ | F `test_reflectionless_isotropic_face_keeps_equal_flux_amplitudes` |
  | V2 | Biaxial: largest relative error $6.7\times10^{-16}$; uniaxial within the same tolerance of $10^{-10}$; the directions a launch reports, $4.4\times10^{-16}$ | F `test_snell_per_branch_in_bbo`, `test_snell_per_branch_in_a_biaxial_crystal`; E `test_directions_obey_snell` |
  | V4, entrance | Balance $6.2\times10^{-15}$; cond $C\le1.30$ | F `test_face_against_the_four_by_four_solve` |
  | V5, entrance | Continuity $6.8\times10^{-16}$ (uniaxial) and $5.5\times10^{-16}$ (biaxial); $a$ $9.2\times10^{-16}$ and $\rho$ $6.7\times10^{-16}$ against the 4×4 solve. Of the exit's side, already covered per plane wave: $\tau$ $2.3\times10^{-15}$, the reflection $6.2\times10^{-15}$ with one case at $3.3\times10^{-13}$ (Part I records $3.4\times10^{-14}$). The 4×4 condition number is 642 to 675 | F the same, and `test_the_solution_is_continuous_across_the_face`; on a launched state, within $10^{-11}$ of the peak, E `test_the_launched_amplitudes_are_the_continuous_fields` |
  | V6 | Second harmonic against the closed form: +0.87 % at 0.3 rad and +0.11 % at 0.6 rad from vacuum, +0.28 % at 0.4 rad from an index of 1.3 (tolerances 1.5, 0.4 and 0.6 %); an s wave gives $8.4\times10^{-24}$ J/m against $10^{-10}$ to $10^{-8}$ | D `test_second_harmonic_driven_through_e_z_alone` |
  | V14, realised launch | Exact | D `test_configuration_hash_keys_an_outside_launch`, `test_an_entrance_without_an_outside_member_is_recorded`, `test_replacing_the_entrance_realises_the_launch_again`, `test_a_checkpoint_under_another_entrance_model_is_not_resumed`; S `test_the_configuration_hash_keys_the_samples`; L `test_one_external_launch_has_one_record` |
  | V20, Phase 1 | Each refused, with its cause named | E `test_a_beam_that_would_wrap_is_refused`, `test_a_cartesian_beam_that_would_wrap_is_refused`, `test_a_diverged_beam_that_would_wrap_is_refused`, `test_a_tilt_beyond_the_grid_s_band_is_refused`, `test_a_colour_off_the_grid_is_refused`, `test_light_past_grazing_is_refused_by_name`, `test_a_column_on_grazing_is_refused`, `test_a_delayed_pulse_on_a_tilted_front_is_refused`, `test_dispersion_before_the_face_is_held_to_the_window`, `test_a_delay_held_by_measured_data_is_refused`, `test_an_absorbing_outside_medium_is_refused`, `test_an_external_member_needs_an_entrance`; L `test_external_and_sampled_refusals`. Admitted: E `test_a_beam_whose_front_fits_the_window_is_admitted`, `test_a_beam_from_fused_silica_is_launched_with_its_real_index`, `test_measured_data_centred_by_its_delay_is_admitted`, `test_a_noise_floor_is_not_the_pulse`. Warned about: E `test_measured_light_beyond_the_window_is_warned_about_once` |
  | V21, option A | Gaussian, 10 µm on a line, against the exact spectrum: $2.8\times10^{-15}$ at 3°, $6.1\times10^{-15}$ at −0.1 rad, $1.3\times10^{-13}$ at 58.9°. Super-Gaussians against a direct transform: at most $6.7\times10^{-11}$ on a line and $6.4\times10^{-9}$ on Cartesian axes ($m$ = 2 and 4). `propz` against the waist beam carried by $k_z$: $4.5\times10^{-10}$ at ±5 mm | E `test_a_gaussian_matches_the_exact_tilted_beam`, `test_a_super_gaussian_matches_a_direct_transform`, `test_a_beam_past_its_waist_is_the_waist_beam_carried_along_its_axis`, `test_positive_tilt_lies_at_negative_stored_k` |

  - Energy: the request equals reflected plus launched within $2.1\times10^{-16}$, and field
    and envelope grids give the same branch energies within $1.9\times10^{-14}$.
  - V3 belongs to Phase 2, but the isotropic Fresnel coefficients are already tested against
    [2] (F `test_fresnel_isotropic_limit_against_byrnes`).
  - Independent checks of 59d2b605d, written apart from the tests: a 4×4 boundary solve
    agreed with the launch to $10^{-5}$ for uniaxial and biaxial cuts with the axes out of the
    plane of incidence, for an outside index of 1.5, and on a Cartesian grid with two tilts.
    Of 22 errors put into the source on purpose, the tests caught all 22. The late pulse and
    the refused silica of the deviations above were found in the same way.
  - A whole run against ray optics, repeated on 6f5f4e3bf: 300 µm of a linear uniaxial crystal
    with constant indices of 1.6 and 1.5, its optic axis along $y$, entered from an index of
    1.2 at 0.35 rad through a Fresnel face, by a 30 fs beam of 15 µm waist whose axis crosses
    the face at $x=-40$ µm. The p light is the ordinary wave and the s light the
    extraordinary one.

    | At the exit | p, run | p, expected | s, run | s, expected |
    |---|---|---|---|---|
    | Centroid of the energy in $x$ | 39.839 µm | 39.837 µm | 45.580 µm | 45.578 µm |
    | Mean arrival time | 55.75 fs | 55.73 fs | −40.16 fs | −40.19 fs |
    | Share reflected at the entrance | 0.016628 | 0.016629 | 0.015048 | 0.015047 |

    Expected are the refracted ray of the beam's axis, its delay
    $L(n/\cos\theta-n_o)/c$ in the run's frame, which moves with ordinary light along $z$,
    and the textbook reflectance at the angle of the axis. The p run's exit field on
    the native backend differs from that on `numpy_ref` by $7.9\times10^{-17}$ in relative
    norm. The crystal is linear, so this tests the launch and the linear step alone.
  - Local tests, at 895b4ca7c: 15744 passed, 16 skipped, 5 expected failures and 1 failure.
    The failure is `test_the_node_rows_follow_the_settings_node_budget[10-native]`. It fails
    on that machine at the base commit too, and it ran and passed in CI on 7ce8b1f60 (macOS
    arm64, Windows amd64 and the coverage lane). 543f7c3c7 then added tests for two branches
    that run had not covered. After the change for measured pulses, at 6f5f4e3bf, the launch,
    record and report tests and `tests/backends` gave 7237 passed, 4 skipped and 1 expected
    failure. The full suite, the slow tests and other platforms were not run locally on that
    commit.
  - CI: on 7ce8b1f60, before the launch through the face, every lane passed, slow and
    coverage included. **On 59d2b605d it failed**: the documentation build, on a public
    function missing from `__all__`, and the first test shard on every platform, the lowest
    dependencies and the coverage lane, on a test that compared NaN with NaN in the new
    record. Both are corrected in 845ba53e3. **On 543f7c3c7 one lane failed**, a part of the
    coverage run, on `test_a_reducing_run_keeps_no_more_alive_as_it_goes[numpy_ref]`, which
    bounds the memory a run keeps from plane to plane. It found 295 kB kept by a table of
    `src/solprop/_ownership.py`. Every other lane passed, the documentation and slow ones
    included. This phase does not touch that code or that test, so a growth of the table by
    chance is the likely cause; that is inferred, not shown. CI had not run on 6f5f4e3bf when this was written.
    **The separate `growth` check failed on 7ce8b1f60 and on 59d2b605d**: `src/solprop` had
    grown by 2120 and then 3406 lines net against a budget of 1500. A maintainer agreed to the
    `size-ok` label, and the check passes with it.
  - The native backend already takes a launch as an array of amplitudes, so a run of this
    phase on `backend="auto"` uses it where it is installed; the manual's example does. No
    test compares the two backends on such a launch. By hand, V6's values agree with
    `numpy_ref` to about $10^{-15}$. Phase 5 tests it.
- **Sources checked:** the face's equations were derived again from §4 and tested against
  the 4×4 system built in the test, and the isotropic coefficients against the formulae of
  [2]. No paper was opened again for this phase, and no reference or material constant is
  new.
- **Limitations:**
  - One plane face at the entrance, normal to $z$; no exit face, no coating and no
    reflections between the faces.
  - A plane wave takes normal incidence only, and a line grid a tilt in $x$ only.
  - The divergence delay is read at the strongest bin and grows as $\lambda^2$. The red side
    of a very broad or two-colour beam is later than the rule supposes: a 3.5 fs pulse with a
    5 µm waist is admitted with $6.1\times10^{-7}$ of its energy outside the window.
  - With a launch budget raised above $10^{-6}$, an error in the split of energy between
    colours next to grazing is accepted while it stays inside the budget, and
    `removed_share` does not show it. The worst found on a line grid is $3.9\times10^{-5}$ at
    a budget of $10^{-4}$, with a share of $1.9\times10^{-5}$; on a Cartesian grid,
    $1.2\times10^{-5}$ with a share of $3\times10^{-8}$.
  - Four gaps of the time-window rule, which can wait:
    - For stated pulses the verdict steps where the delay reaches one time step. A 160 fs
      pulse at 0.3 rad is admitted with `t0` = 0 and refused with 1 fs.
    - A stated pulse at the centre is held to §4.5's rule for the front only, so one whose own
      length fills the window can wrap. A plane wave of 300 fs that fills its window is
      admitted with $2.5\times10^{-3}$ of its energy outside.
    - A delay inside a pulse class of the user's own, or inside the shape of a `CustomPulse`,
      is not known to the rule, and alone it is never refused.
    - A second pulse of measured data below a tenth of the peak power is only warned about
      when it wraps.
  - Noise of $10^{-2}$ can itself pass a tenth of the peak. One such record, centred by `t0`,
    is refused at normal incidence; the `t0` that the message gives admits it.
  - One sample mask serves both branches. A beam from outside is refused if the cutoff
    fraction removes either at its angle, even one that would hold no light. The message says
    that the mask is common, not which branch it cut.
  - An outside medium within the loss limit is launched from as if it had no loss.
  - Only the shape of a sampled array can be checked. One from a grid with other spacings is
    launched with a wrong energy, and one transposed on a square grid, or transformed across
    the beam with the other sign, as another field.
  - `SpatialMedium()`, `SpatialMedium(material=1)` and `SpatialMedium(material=1+0j)` are the
    same vacuum but give three keys, so a resume must state the medium as the first run did.
  - The run summary does not name the entrance; the construction report does.
  - Memory of a launch from outside: 122 (reflectionless) and 135 (Fresnel) bytes per column
    and bin on a line grid of 2168 columns and 385 bins, measured at b74539ad2.
  - Time of one: 28.6 s under a profiler for $256^2$ columns and 207 of 433 bins, of which
    the crossing of the face takes 6.9 s.
- **Open questions:** Q10 is closed in code, by option A alone. Q16 is decided for the
  entrance, as above, and stays open for Phase 4. No new question is raised.
- **Cost:** net lines added from d5b34f785 to 6f5f4e3bf, counted as `poe size` counts them:

  | | §6.9's estimate | Added |
  |---|---|---|
  | Source | 1000 | 1946 |
  | Docstrings | 800 | 1659 |
  | Tests, all lines | 1100 | 4502 |

  With comments and blank lines `src/solprop` grew by 3890 lines. The source is 1.9 times the
  estimate, the docstrings 2.1 times and the tests 4.1 times.
  §6.9 was revised from a prototype of 1552 lines of source and docstrings, and its table
  names what that left out: the sampled launches, super-Gaussian members and the run-level
  `entrance`. These took more than was allowed for them. Not foreseen there were the
  divergence delay, the late pulse, measured or stated, the light that no column holds, the comparison next to
  grazing, the outside medium's loss, and the account per branch and bin with its report rows
  and file group. The tests grew most, because each refusal has an independent reference and
  the modules are covered in every branch. The estimates of the later phases rest on the same prototype and should be expected to be low too.
- **Handoff:**
  - `src/solprop/driver/routes/crystal.py` has 3925 of the 4000 lines a module may have, 147
    more than before this phase. Its code for the admitted cone, about 545 lines, should move
    to a module of its own before a phase adds to it. It was left in place here so that a pure
    move does not hide this phase's changes.
  - Phase 2 can build the exit on `crystal/face.py`: the overlap $C$ and the outside waves are
    there, and the tests already hold the 4×4 reference with the backward pair.
  - Phase 4's plane members join the kinds of `CrystalLaunch` and `MemberAccount`. They are
    exempt from the cut at the product box (§4.8), which sampled arrays are not.
  - Phase 6 writes the page on faces and plates; until then the crystal page holds what a
    user of the entrance needs.

### Phase 2 report — The exit face, the interface and line planes

*Written by Claude (Opus 5.6), an AI, on 2026-12-28, from the phase's commits, the
measurements recorded while it was built and runs made for this report. "Measured" means a
run of this code; what is inferred is said to be.*

- **Scope:** phase 2 of §11, 2026-12-28, on `numpy_ref`. Implemented by Claude Opus 5.6
  (AI) for Chris Brahms on `feature/sep-0062-faces-plates-handover`: commits e534b42df,
  d7ae9142a and 336518359 (a plane's energy as its vector flux), 521960169 and ff32a2940
  (line planes), 54888997e, d6d5c658d, b808b002d, d803aabbf and 98454aaa4 (the certificate
  and the uniform maps), ce0009637, 5b83851b4, 529343c6b, b97ea790b and bf3f37a4d (the
  exit), a76fb6959, 73b355c42, 377ec2d7e, 896f0740d, 587a44339, 62750faa9 and 301f409a1 (the
  interface), 65b04e264, 295ba9563, 5f33d9b3b, 6ed0d4602 and 0a0900025 (light outside a
  crystal, tested from end to end), 31514cfd9, 22e145949, 42039a48f and 62c1ce23f (the manual),
  312adc393 and f625b6597 (the output's spacing), 63ca19660 (the test of an incident launch), the
  merges between them and the commits of this report.
- **Delivered:**
  - A plane's energy: `src/solprop/coupling/flux.py` (new), the exact axial flux of a column,
    its s and p parts and the equal-flux amplitudes. `FieldPlane.energy()`, every energy of
    `transport` and `couple`, and the request met by `FieldPlane.from_pulse` are in this
    measure. `FieldPlane.component_energy()` and the diagnostics `component_energy_in` and
    `component_energy_out` give the reading without the axial field.
  - Thin screens and uniform maps in the same measure: `ScreenCertificate`,
    `PolarisationTransform` and `Mirror` (`src/solprop/coupling/elements.py`).
  - Line planes in `transport`: every element of §5.5 that makes sense on a line,
    `ThinLens(axis=)`, `Aperture(shape="slit")`, `Attenuator`, the one-dimensional Fresnel
    output, `FieldPlane.from_analytic` on a line, and energies in J/m.
  - The exit: `src/solprop/processing/crystal_exit.py` (new) with `crystal_exit` and
    `ExitReport`, `field_plane(..., exit=)`, `apply_exit` in
    `src/solprop/translate/crystal_face.py`, and the crystal frame's delay in the file.
  - The interface: `PlanarInterface(first, second, model=)` and
    `src/solprop/coupling/interface.py` (new).
  - Light that leaves the time window: `src/solprop/coupling/moves.py` (new) and
    `WindowDelayWarning`. Also new:
    `SlitWidthWarning`, `OutputSpacingWarning`, `OutputWindowWarning` and
    `ObliqueInterfaceWarning`.
  - Tests: `tests/coupling/test_flux.py`, `test_line_transport.py`, `test_moves.py` and
    `test_interface.py`, and `tests/processing/test_crystal_exit.py` (new);
    `tests/coupling/test_elements.py`, `test_transport.py` and `test_couple.py`, and
    `tests/processing/test_plane_file.py`.
  - Pages: `docs/guide/workflows/coupling.md`, `docs/guide/free-space/crystals.md`,
    `docs/guide/free-space/flux.md`, `docs/guide/results/output.md`, `docs/api/index.md`,
    `docs/dev/architecture.md`, ADR-083 and ten entries in `changelog.d/`.
- **Deviations from the proposal:**
  - *The time-window warning ships here, not with the plate* (§5.5). Gaps already carried
    light out of the window in silence. A beam at 0.05 rad in a window of 645 fs is due 417 fs
    late after 0.1 m of vacuum and appeared at −228 fs.
  - *The warning counts the light, not the delay alone* (§5.5). The share is that of each
    column's own temporal profile, moved by its delay $L\,dk_z/d\omega$, that falls outside the
    window. A comparison of delays with the window does not see the pulse's duration, its
    chirp or an earlier gap, and missed a case with 6.7 % of the energy outside. The ringing
    in time of an angular band that a gap cuts is not counted: $1.5\times10^{-3}$ outside was
    reported as $8\times10^{-6}$ in one case.
  - *Waves with $\cos\theta<10^{-6}$ carry no flux* (§4.2). On a window of a whole number of half
    wavelengths a column lies on $k_z=0$ to rounding, and rounding decided its weight. A map
    of a 30 µm beam on a 100 µm line was wrong by 18 % in the field; it is now $1.56\times10^{-5}$, the
    value of a line of 100.3 µm.
  - *A gap still carries such a wave* (§4.2). It neither grows nor decays, and counting it as
    evanescent refused ordinary beams over negative distances. The test of rays that leave the
    window counts it, at 90°. A 20 µm slit on a 100 µm line is therefore refused by default,
    at $1.42\times10^{-6}$ against $10^{-6}$, and admitted with a larger `sampling_tolerance`.
  - *A one-component plane stays so under a map that has no $x$-to-$y$ term* (§4.2). The map
    of §4.2 adds a second component of $10^{-13}$ to $10^{-7}$, and `couple` then refuses to
    launch the plane into a one-component run. $E_x$ differs from the full map's by
    $6\times10^{-7}$ at a 5 µm waist and $10^{-9}$ at 25 µm. A plane given two components takes the full map.
  - *The oblique interface does return two components* from a one-component Cartesian plane
    (§4.4). There s and p are transmitted differently. A one-component run refuses such a plane.
  - *The default interface refuses a plane that would gain energy* (§4.4), where §4.4 keeps the
    default as it was. The condition is more energy out than in, and an estimated error above
    the 1 % at which the warning begins; below that a gain, such as the $10^{-6}$ of p light
    from a gas into vacuum, is admitted. From glass into air p light is refused beyond 14.1°;
    at 35° the coefficient gives out 1.54 times the energy. The message names
    `model="fresnel"`, a `FreeGrid` for a radial plane, or the removal of light that is
    evanescent in the first medium.
  - *The interface's absorption is averaged over all the incident light* (§4.4), where §4.4
    leaves out what is totally reflected. By that rule a metal beyond the critical angle of its
    real index passed as a perfect mirror. One wave counts at most $\min(1,8\sqrt{x})$ with
    $x=|\mathrm{Im}\,n|/\mathrm{Re}\,n$, about what absorption changes in the reflected share at
    the critical angle. Without the cap one column on that angle refused a beam at any
    absorption.
  - *Light off the crystal's mask is refused at the exit* above $10^{-12}$ of the energy, and
    counted as reflected below it (§5.4). The crystal's tables have no field there.
  - *No plane-wave record from the public readers* (§5.4). A `FieldPlane` has no such kind, so
    they refuse the plane-wave grid; the tests use the array function `apply_exit`.
  - *The round trip in the crystal is NaN* where no three neighbouring frequencies on the axis
    are on the mask (§5.4). It only informs, and the plane is still returned.
  - *The plane's history line is shorter than §5.4's sketch*, and the exit's reading without the
    axial field is one total, not one per frequency.
  - *A crystal file without a frame record is read with an uncalibrated arrival time* (§4.6). No
    release wrote such a file.
  - *The exit plane's origin is $(0,0,z-z_0)$* (§4.6). It does not continue the axis of a plane
    the crystal was launched from, which needs Phase 4.
  - *A hard slit keeps the nodes with $X-D_x/2\le x<X+D_x/2$* (§5.5). With a closed rule rounding
    set their number: a 60 µm slit passed 50 to 70 µm. The report gives the width realised, and
    a warning is issued beyond 5 %; a soft slit that the grid does not resolve warns where the
    light it passes is as far off. A slit wider than the window clips nothing and does not warn.
  - *The two-dimensional Fresnel output is divided by its own sum over $y$ in V19* (§7). The
    Cartesian window's edge in $y$ changes it by up to 31 %, which is not an error of the line.
  - *V12's gap is behind a filter* (§7). The two inputs leave at 17 mrad and put $1.7\times10^{-4}$ of the
    energy in the outer band of the window, over the $10^{-4}$ admitted. An `Attenuator` passes
    the sum frequency alone, and every default tolerance stands.
  - *V27's random gratings reach 0.9986 of the bound, not 0.9999* (§4.2). The draws and the line
    differ from the prototype's. No change exceeded the bound.
  - *Requests and energies change at second order* (§9). `from_pulse` now meets a request in the
    exact flux: the samples of a 100 µm beam change by $0.8\times10^{-6}$ and those of a 10 µm
    beam by $0.8\times10^{-4}$ (half the measured change of energy).
  - *`couple` can change its verdict, in both directions* (§4.2). Its paraxial measure weighs the
    transverse field alone, and the plane's exact flux, which it is compared with, now includes
    the axial field. For a round beam the `source metric` item falls from about $\theta^2/2$ to
    $\theta^4$; for steep p light it rises.
- **Added beyond the proposal:**
  - `load_field_plane(path, medium=)`. A file does not hold a live medium, and without one a
    saved plane could not be carried on. The medium is compared with the stored admittance, and
    refused when more than $10^{-6}$ of the light lies where the two differ by more than
    $10^{-9}$.
  - `SpatialPulse.incident(line=)`. `from_pulse(index=)` on a line gave 0.0798 J/m for 1 µJ/m
    asked for, a fault older than this work.
  - `output_folded_share` in the report of a `FreeSpace` with an `output=`, and
    `OutputSpacingWarning` above $10^{-4}$ for the angular one. On a grid too coarse for its angle
    light was read at another angle without a word: a beam at −0.1 rad, put on a line with nodes
    6 µm apart, read +0.033 rad.
  - `output_missed_share` in the report of a `FreeSpace` with a Fresnel output, that light
    counted as `removed`, and `OutputWindowWarning` above 1 %. A screen that missed the beam
    returned an almost empty plane and showed the loss as a negative approximation error. The
    share is the integral of the Fresnel field over the output's window, in closed form in the
    source samples, so the output's own sampling error stays apart from it. It agrees with a
    Gaussian beam's closed form to $10^{-4}$ in the tests, the spread of the band.
  - `energy_unit`, J or J/m, in the reports of `couple`, `transport`, `regrid` and the exit,
    and a message of `couple` that names both origins, their sideways offset and the remedy
    when a plane does not lie where the port is.
  - `ScreenCertificate.cone_cosine` is removed, since the certificate of §4.2 has no cone.
- **Decisions:** ADR-083 records the measure of a plane's energy.
  - *Q5 is settled: a keyword.* `PlanarInterface(model=)` takes `"normal"`, `"fresnel"` or
    `"reflectionless"`. The default stays `"normal"`, so existing results do not change,
    except that a plane which would gain energy is refused, as above. It warns where its
    estimated error exceeds 1 % of the energy.
  - *Q19 is settled: `ThinLens(axis="x")`* focuses along $x$ alone, on a line or a Cartesian
    plane. On a line the default, `axis=None`, is the same lens.
  - *Grazing light under `"fresnel"` is reported and not refused.* §4.3 refuses it for the
    reflectionless model alone.
- **Verification:** on macOS arm64, double precision. Tests are in
  `tests/coupling/test_interface.py` (I), `tests/coupling/test_line_transport.py` (T),
  `tests/coupling/test_elements.py` (M), `tests/processing/test_crystal_exit.py` (X) and
  `tests/processing/test_plane_file.py` (P).

  | # | Measured | Test |
  |---|---|---|
  | V3 | Against [2] to 0.1° of grazing and of the critical angle, within $10^{-12}$; reflected p share at Brewster's angle below $10^{-14}$; $R+T=1$ within $10^{-12}$, the reflected energy formed from the reflected waves | I `test_the_coefficients_are_byrnes_at_every_angle`, `test_no_p_wave_is_reflected_at_brewsters_angle` |
  | V4 and V5, exit | Amplitudes against the 4×4 solve $3.6\times10^{-15}$, reflected energy $1.8\times10^{-14}$ relative, the reflectionless exit against the polar factor $1.9\times10^{-15}$; uniaxial and biaxial, outside indices 1 and 1.3 | X `test_the_exit_is_the_four_by_four_solution` |
  | V7 | Nothing transmitted beyond the critical angle, exactly; inside = transmitted + reflected + totally reflected within $1.4\times10^{-16}$ | X `test_the_exit_accounts_for_every_column` |
  | V12 | Mean $q$ of the sum frequency outside against $q_1+q_2$: 0.80 rad/m of $3.4\times10^4$, bound 908; angle in air 3.344779 mrad against 3.344778 by Snell's law; shift over 5 mm 16.7239 µm, as $L\langle q/k_z\rangle$ within $5\times10^{-16}$ m. The inputs' wave vectors outside, signs included, within $5.2\times10^{-6}$ of $n\omega\sin\theta/c$ | X `test_the_sum_frequency_leaves_at_the_sum_of_the_wavevectors` |
  | V12, far field | 80 mm behind the crystal, a beam tilted by 2 mrad into an index of 1.3: place within $2.5\times10^{-6}$ and radius within $1.2\times10^{-6}$ of the closed form; the share a slit passes within $7.5\times10^{-7}$ of the sum over its nodes, certificate $8.7\times10^{-6}$ | X `test_far_field_and_aperture_readings_outside` |
  | V16 | The default against the code before it, 18 cases on radial, line and Cartesian planes: spectra and loss equal to the last bit (a comparison by script). Fused silica, $|\mathrm{Im}\,n|/\mathrm{Re}\,n$ up to $4.2\times10^{-4}$ at the red end of the band, into air: energy against $4n/(1+n)^2$ at the carrier, $-3.3\times10^{-7}$ under the default and $-4.4\times10^{-7}$ under `"fresnel"`; light at the absorbing end is refused | I `test_normal_incidence_is_unchanged`, `test_fused_silica_into_air`, `test_absorption_is_judged_where_the_light_is` |
  | V18 | A share set to $0.99\times10^{-4}$ reported within $10^{-12}$ and one of $1.01\times10^{-4}$ refused, at the exit and at the interface. A beam at 38.8° in glass, whose edge passes the critical angle: $8.790\times10^{-5}$, equal to a sum over its waves within $3\times10^{-16}$; at 39.4°, $1.4\times10^{-3}$, refused | X `test_a_grazing_exit_is_reported_and_refused`; I `test_light_near_grazing_is_refused_without_reflection`, `test_a_beam_near_the_critical_angle_reports_its_grazing_share` |
  | V19 | Line against Cartesian: field $5.2\times10^{-16}$ of the peak, energy per metre $6.7\times10^{-16}$; the Fresnel outputs $3.6\times10^{-15}$; Fresnel against angular at 0.3 m $7.9\times10^{-8}$, reported bound $1.2\times10^{-3}$ rad | T `test_a_line_element_is_the_uniform_cartesian_one`, `test_the_line_fresnel_output_is_a_factor_of_the_cartesian_one`, `test_the_line_fresnel_output_against_the_angular_one` |
  | V20, Phase 2 | Each refused, with its cause named | T `test_couple_refuses_a_line_plane_into_any_other_port`, `test_an_element_refuses_a_grid_it_does_not_fit`, `test_an_attenuator_refuses_what_is_no_power_fraction`, `test_outcouple_refuses_a_line`; X `test_a_state_off_the_mask_is_refused`, `test_an_absorbing_medium_is_judged_on_the_light_that_leaves`, `test_an_exit_is_stated_on_a_crystal_run_and_no_other`; I `test_a_radial_plane_keeps_the_normal_model_and_names_the_grid`, `test_light_that_could_tunnel_is_refused`, `test_a_metal_absorbs_and_does_not_reflect_totally`; P `test_a_medium_that_is_not_the_plane_s_is_refused` |
  | V27 | The p grating changes the flux by $3.914\times10^{-3}$, bound $3.931\times10^{-3}$, and is refused at $10^{-3}$; the s one $-1.904\times10^{-4}$, bound $1.908\times10^{-4}$, admitted; 300 random gratings at most 0.9986 of the bound | M `test_a_grating_that_scatters_p_light_to_grazing_is_refused`, `test_no_grating_changes_the_flux_by_more_than_its_certificate` |
  | V28 | Net loss of 50 random unitary maps $9\times10^{-16}$ (line) and $4\times10^{-16}$ (Cartesian); a lossless mirror with an occupied Nyquist column $1.1\times10^{-15}$; no negative loss in 30 passive maps | M `test_a_unitary_map_keeps_the_flux_of_every_wave`, `test_a_passive_map_never_reports_a_negative_loss`, `test_a_lossless_mirror_keeps_the_flux`, `test_uniform_maps_keep_the_poynting_flux_in_an_absorbing_medium` |
  | V29, on planes | Flux per frequency at $T=0.3$, line and Cartesian, 0 and 30°, within $6.7\times10^{-15}$. The launch into a second crystal is Phase 4 | T `test_an_attenuator_takes_its_fraction_of_every_bin`, `test_an_attenuator_closed_and_open` |

  - Whole paths against ray optics, with no row in §7. A 30 fs s beam at 25 mrad through 1 mm of
    BBO, both faces and 2 mm of air: place within $10^{-3}$ µm, arrival within 0.07 fs and energy
    within $3\times10^{-7}$. A beam at 30 mrad in the crystal, out into a plate of index 1.5,
    through 0.5 mm of it, out of that by `PlanarInterface(model="fresnel")` and 1 mm on in air:
    place within $1.0\times10^{-5}$, arrival within $2.3\times10^{-6}$ and energy within
    $3.0\times10^{-7}$ (X `test_a_beam_through_a_crystal_and_a_gap_arrives_where_and_when_it_should`,
    `test_a_beam_leaves_through_a_window_and_a_gap`).
  - A saved plane, from a crystal's exit or not, is carried on after loading to the same bits as
    before saving, on radial, Cartesian and line grids
    (P `test_a_plane_is_transported_after_a_file_as_before_it`,
    X `test_a_file_s_exit_is_the_live_run_s`).
  - Errors put into the source on purpose: 29 in the exit's code. Two of the first 19 were not
    caught; a case was added for each, and all are now.
  - Local tests, the whole suite on macOS arm64 at 42039a48f: 27884 passed, 59 skipped, 5
    expected failures and 3 failures. One is
    `test_the_node_rows_follow_the_settings_node_budget[10-native]`, as in Phase 1. The other
    two are the cases of
    `test_an_incident_launch_keeps_what_the_channels_capture_under_the_runs_metric`, which
    compared the coupling report's paraxial energy with the request. The request is now met by
    the plane's vector flux, and the two differ by $8.8\times10^{-7}$ for a 3 µm beam in glass. 63ca19660
    compares the vector flux instead, through the ratio of the two measures in closed form, and
    agrees within the $10^{-10}$ the test had. `OutputSpacingWarning` was added after that run.
    After it only the affected tests were run: those of couplings, the crystal's exit, the
    general modal route, the relaunch, the manual's examples, the API reference and the SEPs,
    without a failure. The whole suite has not been run again.
- **Sources checked:** the interface's coefficients come from the face of Phase 1 and are tested
  against the formulae of [2]; the exit against the 4×4 system built in the test. No paper was
  opened again for this phase, and no reference or material constant is new.
- **Limitations:**
  - One exit face, normal to $z$, in a single pass. Reflected light is counted, not followed.
    The report compares the round trip in the crystal with the pulse's length.
  - Run statistics keep the forward equation's own measure (§4.2). A free-space run's `energy`
    is not the vector flux of its plane; a crystal run's is.
  - The Fresnel output is paraxial. Light at an angle $\theta$ lands $L\theta^3/2$ short and
    arrives $3L\theta^4/8c$ early: 10 µm and 2.5 fs at 0.1 rad over 20 mm. Its
    `fresnel_phase_bound` is far above this for a tilted beam, since it is taken at the grid's
    shortest wavelength and the screen's far edge.
  - The interface's `oblique_departure` is an estimate. Where the warning begins it is within
    about 25 % of the error between glass and air, and a factor of 2 at a high contrast.
  - The interface's absorption rule is an estimate too. It understates the change in the
    reflected share by up to 4 for steep p light that is totally reflected, and by up to 20 at
    the critical angle between nearly equal media. An error of a few $10^{-4}$ can be admitted;
    the largest found for one wave was $3.8\times10^{-4}$, for indices that differ by 0.01 or
    more. For a beam centred on the critical angle, close to the limit, the choice of line
    width can decide.
  - `PlanarInterface` accepts a second medium with a transverse profile and uses one index for
    it. It should refuse it, as the crystal's faces do.
  - A gap warns when the light leaves the time window. Other elements that delay light,
    `SpectralTransfer` among them, do not, and light that had wrapped before is not seen.
  - A `FreeSpace` over a long negative distance fails with a message on a non-finite spectrum
    when empty columns lie beyond cutoff: at −100 µm for a 5 µm beam. The code before this SEP
    does the same, and it is not mended here.
  - The interface on $256^2$ columns and 71 frequencies takes 1.6 to 1.7 s with six threads.
  - The exact energy costs time in every element. On $256^2$ columns and 216 frequencies, with
    four threads, a gap takes 3.8 s where it took 2.7 s, the default interface 2.3 s where it
    took 1.2 s, and `plane.energy()` 0.19 s where it took 0.06 s. These are the shortest of five
    runs each, before (a47882c36) and after, on a laptop with other work on it.
    The exit's memory is 1.05 times the state's on $256^2$ columns and 193 frequencies.
- **Open questions:** Q5 and Q19 are closed, as above. No new question is raised.
- **Cost:** net lines added from a47882c36 to f625b6597, counted as `poe size` counts them:

  | | §6.9's estimate | Added |
  |---|---|---|
  | Source | 500 | 1412 |
  | Docstrings | 350 | 1338 |
  | Tests, all lines | 700 | 4419 |

  With comments and blank lines `src/solprop` grew by 2952 lines. The source is 2.8 times the
  estimate, the docstrings 3.8 times and the tests 6.3 times. §6.9 predates the thin-screen
  certificate, the uniform maps in the vector flux and `Attenuator`, and says that the oblique
  interface was not built in the prototype. Not foreseen there were the light that leaves the
  time window, the waves at cutoff, the absorption rule's cap, the saved plane's medium and the
  energy of a beam per metre.
- **Handoff:**
  - `src/solprop/coupling/elements.py` has 3428 of the 4000 lines a module may have, 723 more
    than before this phase. The plate of Phase 3 should be a module of its own.
  - The plate's time wrap (§5.5) is to use `share_outside_window` of
    `src/solprop/coupling/moves.py`, with its two modes as the parts of a column.
  - Phase 4 continues the axis of a plane that a crystal was launched from, in the exit's origin,
    and adds V29's launch into a second crystal.
  - Phase 6 writes the page on faces and plates; until then the coupling and crystal pages hold
    what a user of the exit and the interface needs.

### Phase 3 report — The linear plate, held shifts and the path axis

*Written by Claude (Opus 5.6), an AI, on 2026-12-28, from the phase's commits, the
measurements recorded while it was built and runs made for this report. "Measured" means a
run of this code; what is inferred is said to be.*

- **Scope:** phase 3 of §11, 2026-12-28, on `numpy_ref`. Implemented by Claude Opus 5.6
  (AI) for Chris Brahms on branches of `feature/sep-0062-faces-plates-handover`: commits
  9c9b785e7 and 5b5f73f0c (the plate per plane wave), b7d1ee6b0 (a beam's position),
  1cde422a3, da86587ef, a300897f5, 817693248 and a96e786a2 (the count of light that leaves the
  window), b37d8fe74, 77dde5c21, cebae2ef4 and 2d4d7364b (the held shift), 23d6b0ac8, 5df1c5790,
  ed53b4101, fe31ccad3 and 40065d313 (elements about the path axis), 09164eabd, f17f4fa83,
  052ee4557, e10019553, f437175ea, a7a314485 and c58020329 (radial planes), 20056aadb,
  57d037b89, c47e5e1dd, 5640c5e17, a1d810f1a, b5cbf1ab4, d52c91587, 822ef5f93 and 8b8c7d48a (the
  element), 736472095, 8cd764b1a and 1fe12b9b3 (tests), 2028f6435 and 0cf856737 (the manual),
  66ca5a6a6 (memory and the plate's label), d555e5388 (the warning's words), the merges between them and
  the commit of this report.
- **Delivered:**
  - The plate per plane wave: `src/solprop/crystal/plate.py` (`PlateSolver`) and
    `src/solprop/crystal/uniaxial.py`, the closed-form modes of a uniaxial crystal (both new).
  - The element `LinearPlate`: `src/solprop/coupling/plate.py`, with
    `src/solprop/coupling/plate_radial.py` for radial planes (both new).
  - What leaves the window: `src/solprop/coupling/plate_wrap.py` (new), in time and in space,
    `WindowShiftWarning` and `RadialPlateWarning`.
  - The held shift: `PlaneGeometry.held`, carried by `transport`, imaged by `Mirror`, kept in
    the plane file, and refused by `couple`.
  - Elements about the path axis: `centre=` and `warn_offset=` on `ThinLens`, `Aperture` and
    `TransmissionMask`, the element `Recentre`, the ledger and `OffAxisWarning`
    (`src/solprop/coupling/off_axis.py` and `position.py`, both new).
  - Tests: `tests/crystal/test_crystal_plate.py` and `test_crystal_uniaxial.py`;
    `tests/coupling/test_linear_plate.py`, `test_plate_radial.py`, `test_plate_wrap.py`,
    `test_position.py`, `test_off_axis.py`, `test_recentre.py` and `test_plate_sequences.py` (all
    new).
  - Pages: `docs/guide/workflows/coupling.md`, `docs/api/index.md`, `docs/dev/architecture.md`
    and entries in `changelog.d/`.
- **Deviations from the proposal:**
  - *Light that wraps in time is counted where it lands* (§4.7), and not where a wave moves by
    more than half the window. Two calcite plates of 153 fs each in a window of 510 fs put one
    polarisation 306 fs late, and it reappears 203 fs early; §4.7's rule says nothing.
  - *The same count in space* (§4.7), beside its refusal for the beam as a whole. Two beams at
    ±0.1526 rad through two glass plates belong at ±540 µm in a window of ±400 µm and fold back.
    §4.7's share is $2\times10^{-29}$, the count's 1.0.
  - *The count follows each mode by its retardance* (§4.7). Each wave moves by the mean of its
    two modes' moves, and its light is split about that mean along the direction
    $(\cos2\theta,\sin2\theta)$ of the slow mode. A split into modes bin by bin counted light
    near an optic axis that goes nowhere: $2\times10^{-5}$ in time for untilted c-cut calcite.
  - *`WindowShiftWarning` begins at $10^{-4}$, not $10^{-6}$* (§4.7, §5.5). The ringing of a beam cut
    by a hard edge alone reads up to $2\times10^{-4}$ on 128 nodes and $9\times10^{-4}$ on 64. The
    level in time stays $10^{-6}$.
  - *Total reflection at the entrance is a specified loss* (§4.7), not energy removed: it is
    physics.
  - *Light that the crystal's cutoff mask cuts although it propagates is refused* above
    $10^{-4}$ (§4.7), where §4.7 only reports it. It is one refusal, for the sum of this light,
    the light that would meet the other face and the light near grazing.
  - *§4.3's refusal of grazing light applies to a reflectionless plate too*, outside and inside
    it. §5.6 names exits and interfaces alone. A reflectionless BK7 plate at 88.8° would pass
    everything; with bare faces it passes 2 % of the p light.
  - *`"x"` is the plane's own x axis* (Q15). Behind a `Mirror` that is not the laboratory's.
  - *Displacements come from the modes' Poynting vectors and delays from the derivatives of the
    index models* (§4.7), not from differences of phases, which left 0.7 nm in $y$ for a tilt
    about $y$. The differences are the tests' check: they agree within $6\times10^{-11}\,d$.
  - *The number of azimuths and the thresholds of the mask are not parameters* (§4.7). The
    quadrature doubles until it settles, and the thresholds are SEP 8's.
  - *The kink at an optic axis counts only a slow branch that bends up or a fast one that bends
    down* (§4.7). Three of §4.7's figures change: c-cut calcite $7.1\times10^{-6}$ to 0, and a
    biaxial crystal $4.0\times10^{-4}$ to $3.9\times10^{-4}$ at $10^{-3}$ rad from its axis and
    $4.5\times10^{-5}$ to $3.3\times10^{-5}$ at $10^{-2}$ rad. The others agree.
  - *The report's keys are `delay_wrap_share`, `shift_wrap_share_x` and `shift_wrap_share_y`*
    where §4.7 has `late_share` and `far_share`: the shares in space are given along each axis,
    since a corner would count twice in a sum.
  - *The plate's label differs from §5.5's example.* It names the material, a crystal's axes, the
    tilt's axis, the face and the reference, and `displacement=recentre` where the beam is moved.
    `"origin"` and `"window"` are one light and have one label.
  - *`reference` has a default, `"slow"`* (§5.5).
  - *A stated delay removes no phase* (§4.7), since it names no mode.
  - *Colours without a real index are dropped* up to $10^{-12}$ of the strongest wave and refused
    above it (§4.7). A real glass has none at the ends of a broad grid.
  - *A plate's medium must be homogeneous* (§5.6), and so must the second medium of a
    `PlanarInterface`. This closes a limitation of Phase 2.
  - *A plane file is of schema 2 only where the plane holds a shift* (§5.5). Other planes are
    written as before, and earlier releases read them.
  - *`couple` refuses a held shift by name* (§4.8), and names what to do. §4.8's translation is
    Phase 4's.
  - *The warning states what it knows* (§5.5): the plate and its displacement, or that the
    elements before made the offset, or that it came with the plane, or how much of it did. A slit,
    a half-plane and a cylindrical lens are judged along the axis they act on.
  - *`Alignment` refuses a displacement that carries more than $10^{-4}$ of the field round the
    window*. This is a breaking change.
  - *V10 fits no phase* (§7). Both planes state their own reference, and the absolute fields are
    compared.
  - *V24 has two devices* (§7): quartz for one plane wave, MgF₂ on the grids. The polariser is
    tested with two crossed plates on a line.
  - *V26's `Recentre()` puts the centroid of the energy's flux on the axis*, as §4.8 defines it.
    The centroid of $|\mathbf E_\perp|^2$ then lies $5.6\times10^{-16}$ m beside it, $6\times10^{-12}$ of
    the beam's radius, since it weighs the light's angles otherwise.
- **Added beyond the proposal:** `radial_error_estimate`, the azimuths used, and each mode's
  walk-off over the beam's rms radius with its share of the light, in a radial plate's report;
  `PlateSolver.at`, which evaluates the media once for several solves;
  `solprop.crystal.face.inhomogeneity`.
- **Decisions:** by the author on 2026-12-28.
  - *Q15 is settled.* `reference` takes `"slow"`, `"fast"`, `"x"`, `"y"` or a delay in seconds. `"x"`
    is the mode that carries at least 90 % of light polarised along $x$, which allows an axis up
    to 18° from it; otherwise it is refused. Where the two modes agree within $10^{-3}$ in group
    index and ray angle, the slow one is taken.
  - *Q20 is settled:* `PlaneGeometry.held`.
  - *Q21 is settled:* the ledger lasts one `transport` call.
- **Verification:** on macOS arm64, double precision. Tests are in
  `tests/crystal/test_crystal_plate.py` (C), `tests/coupling/test_linear_plate.py` (L),
  `test_plate_radial.py` (R), `test_plate_sequences.py` (S), `test_off_axis.py` (O) and
  `test_recentre.py` (E).

  | # | Measured | Test |
  |---|---|---|
  | V8 | The plate against `FreeSpace(d)` and its excess phase, of the peak: $3.2\times10^{-12}$ (Cartesian), $2.7\times10^{-12}$ (line), $3.8\times10^{-12}$ (radial). An absorbing glass against $e^{-2d\,\mathrm{Im}K_z}$: $2\times10^{-16}$ | L `test_a_plate_is_free_space_and_its_excess`; C `test_the_isotropic_plate_is_its_closed_form`, `test_glass_that_absorbs_loses_the_beer_lambert_share` |
  | V9 | Displacement against $d\sin(\alpha-\beta)/\cos\beta$: $2\times10^{-16}$ relative; the centroid against the ray: $3.4\times10^{-6}$, the lateral colour; walk-off $3\times10^{-16}$; round trip 3.0226026 $d/c$ | L `test_the_beam_leaves_where_the_ray_does`, `test_birefringent_delays_and_walk_off`; C `test_group_delays_and_walk_off`, `test_the_round_trip_uses_both_roots` |
  | V10 | The absolute field behind 100 µm of a crystal cut at 45° against a crystal run without a tensor: $3.1\times10^{-13}$, with reflectionless and with Fresnel faces, for either reference mode; no constant phase remains ($5\times10^{-14}$ rad). The prototype's $4.18\times10^{-9}$ came after a fit. The input is the run's own plane at 0. A plane from `from_pulse` differs from that by $2.17\times10^{-5}$ already: the run launches the periodic sum of the Gaussian and `from_pulse` the Gaussian alone, in a window of only 3.2 waists (the run's plane has the periodic sum's spectrum to $4\times10^{-9}$, all of it the columns that the launch's box zeroes) | S `test_the_plate_is_a_crystal_run_without_chi2` |
  | V20, plate | Each refused or warned of, with its cause named: light that meets the other face; a shift that wraps in space; a second colour, and crossed beams over two plates, that leave the time window; `Recentre` with nothing to do on a radial plane, and its move refused where it wraps | L `test_light_that_meets_the_other_face_is_refused`, `test_light_that_wraps_in_space_is_refused_or_warned`, `test_a_second_colour_delayed_by_a_window_warns`, `test_crossed_beams_that_wrap_over_two_plates_warn`; E `test_recentre_on_a_radial_plane_is_the_identity`, `test_a_move_that_wraps_is_refused` |
  | V22 | Reported error: calcite, 3 mm, at 0 and 45° $2.477\times10^{-5}$ and $1.752\times10^{-5}$; MgF₂ $1.66\times10^{-6}$; quartz $1.32\times10^{-6}$; cut obliquely, 0.2 mm, quartz $1.154\times10^{-3}$ and calcite $2.126\times10^{-2}$, which both warn. The Cartesian error agrees within 10 % and $2\times10^{-7}$. All stop at 16 azimuths. A ring's energy and its Fresnel mean: $10^{-12}$ | R `test_the_error_is_the_cartesian_one`, `test_a_ring_keeps_its_energy`, `test_a_fresnel_ring_transmits_the_mean` |
  | V23 | Jones matrices $1.8\times10^{-12}$; tilted retardance $1.9\times10^{-12}$; Fresnel moduli $1\times10^{-15}$; 0.968593 against 0.965316 from the isotropic substitution | C `test_waveplates`, `test_tilted_waveplates`, `test_an_extraordinary_wave_does_not_take_the_isotropic_substitution`; L `test_a_waveplate_at_the_central_column` |
  | V24 | MgF₂, $\pm20.09$ fs, the central wave: delay within $2.1\times10^{-10}$ fs, phase slope within $3.3\times10^{-10}$ relative, the held replica's arrival constant to $1.4\times10^{-12}$ relative. On rings the whole beam's phase is within $7.4\times10^{-8}$ rad, the reported error being up to $1.2\times10^{-4}$ | S `test_the_translating_wedge_interferometer`, `test_a_polariser_behind_the_interferometer_shows_its_fringes`; C `test_a_translating_wedge_interferometer` |
  | V26, transport | A plate, a mirror, a gap, a lens and an aperture with a Gaussian edge, the shift held against in the window: $7.3\times10^{-16}$ (Cartesian) and $8.2\times10^{-16}$ (line); with a super-Gaussian edge of order 4, $2\times10^{-10}$, the edge's sampling; with a hard one 3 to 5 %. `"recentre"` leaves $3.4\times10^{-6}$ of the displacement, and `Recentre()` then finds the energy within $6\times10^{-21}$ m of the axis. Two lobes that a move would wrap are refused at a share of 0.200 | S `test_the_storages_agree_through_a_sequence`, `test_recentring_the_axial_ray_leaves_the_centroid_beside_it`; E `test_a_move_that_wraps_is_refused` |
  | V26, the warning | The plate named in either storage, +185.8 µm, 2.63 rms radii, a steer of −1.858 mrad; each remedy it names, followed, clears it. A crystal run's walk-off draws it too, as the plane's own | S `test_the_offset_warning_names_the_plate`, `test_the_offset_remedies_clear_the_warning`, `test_the_ledger_forgets_after_recentre`, `test_a_walk_off_in_a_crystal_run_warns_at_a_lens` |
  | V26, not measured before | `Recentre()` against `"recentre"` behind 1 mm of calcite cut at 45°, half the light in each mode: the second centres its mode and leaves the other 106.3 µm away, the first puts them at ∓53.2 µm | S `test_recentre_centres_the_energy_and_the_plate_its_reference` |

  - Light along $x$ stays where it was in the time window through 1 mm of MgF₂ and 0.5 mm of
    calcite under `reference="x"`, to $7\times10^{-9}$ fs. Under `"slow"` it moves by −302.9916 fs, the
    closed form (S `test_a_held_pump_stays_through_two_plates`).
  - Two crossed beams with energies of 1 and 0.3: the place, the steer and the centre in the
    warning are those of the energy, and each remedy clears it. At ±0.05 rad a plate at 0.3 rad
    moves their centroid by 89.7 µm and the ray on the axis by 105.0 µm, the value in the
    warning (S `test_the_warning_is_true_of_crossed_beams`).
  - A plate before a capillary of 75 µm radius: the held shift of 16.94 µm is refused. With
    `Recentre()` or `"recentre"` 0.99942 of the energy is coupled, against 0.99944 without the
    plate, and with `"window"` 0.822166, the prototype's value to the digits it gave
    (S `test_couple_s_remedies_clear_its_refusal`).
  - Errors put into the joint tests on purpose, 14 in all (a plate dropped, a sign turned, a
    plate $10^{-9}$ thicker, a wrong face, no `Recentre()`): each made its test fail. A plate
    that advanced the plane by $d$ and not $d\cos\alpha$ passed them all; a test of a tilted plate
    in a gap was added, which it fails.
  - Local tests, the whole suite on macOS arm64 at 663f03559: 28590 passed, 63 skipped, 5
    expected failures and 1 failure,
    `test_the_node_rows_follow_the_settings_node_budget[10-native]`, as in Phase 1. Only this
    report has changed since. An earlier run at 2028f6435 also failed
    `test_every_numpy_comparison_states_its_absolute_tolerance`, which 8cd764b1a mends.
- **Sources checked:** the closed forms are those of §4.7 and of [8] as §7 states them. No paper
  was opened again for this phase. The Sellmeier coefficients in the tests are illustrative.
- **Limitations:**
  - One pass. Reflections between the faces are left out; the report says how late the first is.
  - A tilted plate is refused on a radial plane.
  - The radial quadrature can stop too early where its error is large: for a 20 µm beam in 3 mm
    of calcite cut at 45° it reports 1.15, and 1.32 with 128 azimuths. It warns in both cases.
  - The count of light that leaves the time window can read low, by up to 0.066, for one pulse
    spread over more than ten windows.
  - A beam with a hard edge can draw `WindowShiftWarning` with nothing amiss.
  - Behind a plate, crossed beams are described by the ray on the axis: the displacement that the
    warning gives is not their centroid's. The centroid is given beside it, except where the two
    differ by little.
  - `transport` judges the light it is given: a tilt made on purpose and then a long gap draws
    `OffAxisWarning` at the next lens.
  - A plate counts late light, and a gap does; a `SpectralTransfer` still does not.
  - `Mirror` refused a lossless matrix as active in 1 of 180 cases on radial planes, by rounding.
    This is older than the phase and is not mended here.
- **Open questions:** Q15, Q20 and Q21 are closed, as above. No new question is raised.
- **Cost:** net lines added from ca4b571e4 to 2028f6435 (what came later is not counted), counted as `poe size` counts them, without
  e92139e96, which belongs to Phase 4:

  | | §6.9's estimate | Added |
  |---|---|---|
  | Source | 550 | 2644 |
  | Docstrings | 350 | 1824 |
  | Tests, all lines | 850 | 6671 |

  The source is 4.8 times the estimate, the docstrings 5.2 times and the tests 7.8 times. §6.9
  predates the held shift, the ledger and its warning, which its own table puts at 1022 lines
  with Phase 4's part. Not foreseen there were the counts of light that leaves the window, the
  converged radial quadrature, the refusals of light that a plate cannot carry and the messages
  that name a remedy.

  Time of a plate, on eight threads:

  | Plane | Frequencies | Time |
  |---|---|---|
  | 256 × 256 | 185 | 13.8 s |
  | 256 × 256 | 742 | 60.9 s |
  | line, 2304 | 742 | 1.95 s |
  | radial, 256 rings | 209 | 0.88 s |

  The times were taken before 66ca5a6a6, which does not slow the plate.

  A plate allocates 4.8 times its plane's samples beside them at the peak, measured on 128 × 128
  nodes with 1728 frequencies and on 256 × 256 with 192 and 768. A line of 2304 nodes takes 5.2
  times. For 256 × 256 nodes, 742 frequencies and two components this scales to 9.0 GB, the 1.6 GB
  of the plane included. Before 66ca5a6a6 the figure was 6.3 times on 128 × 128 nodes.

  A plane wave at one frequency costs 0.40 to 0.55 µs in a glass or a uniaxial crystal and
  9.5 µs in a biaxial one.
- **Handoff:**
  - Phase 4 translates a held shift at a Cartesian or line port, and lifts `couple`'s refusal
    there. One sentence of the manual changes, under "A plane, and what it means".
  - `src/solprop/coupling/elements.py` has 3584 of the 4000 lines a module may have.
  - `src/solprop/coupling/plate.py` imports six private names from `elements.py`. A shared module
    for them would be better.
  - Phase 6 writes the page on faces and plates; until then the coupling page holds what a user
    of the plate needs.

### Phase 4 report — Hand-over into a crystal

*Written by Claude (Opus 5.6), an AI, on 2026-12-28, from the phase's commits, the
measurements recorded while it was built and runs made for this report. "Measured" means a
run of this code; what is inferred is said to be.*

- **Scope:** phase 4 of §11, 2026-12-28, on `numpy_ref`, with one run on the native CPU build.
  Implemented by Claude Opus 5.6 (AI) for Chris Brahms on branches of
  `feature/sep-0062-faces-plates-handover`: commits 568d4d99b and a47882c36 (the cone code in a
  module of its own, moved unchanged), e92139e96 (the flag for a launch handed over), e8af89860
  and 8b6eeaae8 (`to_cartesian`), f4ce7b70a, 2ab1db859 and c31ffbd88 (planes as members of a
  launch), 5a04129f4 and 7bf48c516 (`couple` about the path axis), 45f57c664, 22f49c7bb,
  8811667c4, b8b17bd95 and ee52c5efd (the session methods), 6cd69d321 (tolerances of Phase 3's tests),
  82d32964d and 51ecd3a17 (whole chains), 40a9ec634 (the manual), 64350900d (test tiers), the
  merges between them, the commit of this report, and d2cb322b9 after a review of the whole
  phase.
- **Delivered:**
  - A field plane as a member of a crystal launch, alone or beside others, at its true place,
    delay and carrier phase: `CrystalLaunch.plane`, `src/solprop/translate/crystal_plane.py`
    (new), and the exit that continues the run's axis and time origin.
  - The product-box exemption: `CrystalTables.handed_over`.
  - `input_port`, `with_input` and `runner` of a crystal run, and `couple(model="crystal")`:
    `src/solprop/driver/routes/crystal_session.py` (new).
  - `couple` about the path axis for a plane that holds a shift, and the beam's offset in its
    report.
  - `to_cartesian` and `CartesianReport`: `src/solprop/coupling/cartesian.py` (new).
  - Tests: `tests/translate/test_crystal_handover.py` and `test_crystal_lab_frame.py`,
    `tests/driver/test_crystal_session.py` and `test_crystal_chains.py`,
    `tests/coupling/test_cartesian.py` (all new), and cases in `tests/coupling/test_couple.py`
    and `test_plate_sequences.py`.
  - Pages: `docs/guide/free-space/crystals.md` (launching from an earlier stage, a chain of
    stages), `docs/guide/workflows/coupling.md` (a radial plane on a Cartesian grid, a beam off
    the port's axis) and entries in `changelog.d/`.
- **Deviations from the proposal:**
  - *`to_cartesian` refuses a radial plane that its own grid does not resolve* (§4.8 has no
    such test): more than $10^{-4}$ of the field above 0.9 of the radial grid's band. No option
    lifts it, and the report gives the share per frequency as well.
  - *The construction report also gives the run's length and what several members launch
    together* (§5.3 has neither). A plane's grid carries the length of the stage that made it,
    and members of one colour on one branch interfere, so their own energies do not add.
  - *Light outside the product box is warned about above $10^{-6}$* of the energy, or above the
    launch budget if that is larger (§4.8). The default budget allows rounding alone, and a
    crystal's own exit holds a little light there, so every split run would warn.
  - *`CrystalLaunch.plane(plane)` takes no `model`* (§5.3). The face is the run's `entrance`,
    as Phase 1 has it, and the plane's medium is checked against the face's.
  - *`couple` returns a `CouplingResult` on every other route*, where §5.3 says
    `CouplingLaunch`. With `model="crystal"` it returns a `CrystalLaunch`, as §5.3 says.
  - *`with_input` keeps the receiving run's resolved frame* (§5.3). The frame is stated once,
    when the run is built.
  - *A runner refuses a launch whose split temporal collar needs another step limit* than it
    was built with. `with_input` finds the limit again.
  - *A transverse collar stays the first launch's* through `with_input`. The band it was made
    for is in the configuration, as `collar_band`, so such a run and one built afresh have
    different keys.
  - *The crossing rule's test of the outer band after the move is not made apart* (§4.8). In
    time and in space the share before it wraps bounds it.
  - *`OffAxisWarning` at a port needs two things* (§4.8): the beam's centroid a tenth of its
    rms radius off the axis, and a held shift larger than that. A held shift that brings the
    beam onto the axis is silent.
  - *V11's cut at the product box is measured at `product_margin` 0.5* (§7). There it moves the
    state by $3.87\times10^{-5}$. At 0.45, the margin of V11's own runs, it is
    $1.46\times10^{-4}$.
  - *V30(d) compares two launches* (§7), so an error that both share does not show in it. Such
    errors are held by the tests of the launch itself.
- **Correction, 2026-12-30: §4.8 is wrong about the constant phase of a plane's reference.**
  *Written by Claude (Opus 5.6), an AI.*
  - *The error.* §4.8 takes the first plane's whole reference $(\phi,\tau)$ as the run's time
    origin and uses its samples unshifted. That is right for $\tau$: a run is unchanged by a shift
    in time. It is wrong for $\phi$, one phase on every colour. Light made at $2\omega$ must gain
    $2\phi$, and gained $\phi$. So the light made in the crystal had a phase wrong by $\phi$, and
    interfered wrongly with light of its colour that came from an earlier stage. The rule of
    §4.8 for later planes, the phase relative to the first, left the same error in all of them.
    A plate with a named reference leaves such a phase. An exit does not, nor does a gap without
    `frame_phase`.
  - *What the code does.* The origin is $(0,\tau)$ of the first plane
    (`PlaneReference.clock`), and every plane, the first included, takes its whole $\phi$ into
    its samples. `couple` does the same on every other route, where the rule was SEP 31's. There
    it leaves out the phase that the receiving run's own frame has removed up to its entrance,
    which is nonzero only on an envelope grid that removes $\beta_0$, and there every term
    carries a common phase along. Reading a run back is unchanged: its planes add the run's
    frame to its origin, and the absolute field of a linear run is the same as before. Between
    linear elements $\phi$ stays in the reference.
  - *Verification.* Two BBO crystals of 50 µm with a gap and a 61 µm BBO plate between them, on a
    line, against plane-wave solutions of Maxwell's equations written out in the test, with the
    first crystal's harmonic carried into the second: the absolute field of the harmonic within
    $4.0\times10^{-7}$ for a plate's `reference` of `"slow"`, `"fast"`, `"x"`, `"y"` and a number.
    Before, only the number gave that, and the others were off by 0.40 and 0.48. A
    capillary run of 5 fs pulses over more than three octaves, with a phase of 1.1 rad in the
    reference or in the samples: equal to $2\times10^{-15}$, and before off by 0.25 on a field
    grid and on an envelope grid with the third harmonic
    (`tests/driver/test_carrier_phase.py`).
  - *Recorded numbers affected.* The chain in the manual's page on plates: behind the second
    crystal the harmonic is 0.1065 and 0.0229 mJ/m, not 0.1145 and 0.0200. V25: the ordinary
    idler of crystal 1 enters crystal 2 and takes a small part there, so the efficiencies of Phase
    5 were computed with this error. The same chain at the same peak intensities on a line of 48
    columns changes by $-2.6\times10^{-4}$ points (reflectionless faces) and
    $-2.9\times10^{-4}$ points (Fresnel), so 31.61 % and 26.85 % are expected to stand
    [inferred]; the full run was not repeated. The frequency tripler: no 266 nm light enters its
    second crystal, but 800 and 400 nm light do, and weak processes between them depend on
    $\phi$. Its 266 nm energies change by at most 0.13 %. V11, V13, V26 and V30 have no such
    phase in a nonlinear run and stand.
- **Addition, 2026-12-30: a plane that arrives in the run's temporal absorber is refused.**
  *Written by Claude (Opus 5.6), an AI.*
  - *The gap.* §4.8 judges what a plane's own delay carries to the ends of the window, and admits
    what lay there before. A pulse late in its record, launched alone, was therefore not judged.
    The absorber then removed it, and an envelope grid runs no monitor to say so. A 37 fs pulse in
    a window of 400 fs (absorber beyond $\pm200$ fs), through 20 µm of quartz, lost 28 % centred at
    200 fs, 91 % at 230 fs and 99.9 % at 260 fs, without a warning. On a field grid the monitor
    stopped the run.
  - *The rule.* At most $10^{-4}$ of a plane's energy, the budget of §4.8, may lie at time samples
    where the run's absorber has a rate, wherever the plane's delay puts it. Light already there
    has no allowance. The driver judges it when the run is built, given a new input or given
    another absorber, on both kinds of grid. A run without a temporal absorber removes nothing and
    is not judged.
  - *It is stricter than the loss.* The absorber is weak near its inner edge: centred at 150 fs
    the same pulse has $4\times10^{-4}$ of its energy there and lost $9\times10^{-5}$. It is refused.
  - *The way out* is a wider window for every plane, for any launch. A later time origin is offered
    for a plane launched alone only: beside a beam or a sampled member, which stay in the window,
    it changes the delay between them, and it can carry another plane into the absorber.
  - *Tests:* `tests/driver/test_plane_near_window_end.py`, with both ways out run, the wider window
    beside each kind of member.
  - *What it refuses among the tests:* one run, V17's plane under an in-stage absorber, made with
    half of its energy in the absorber. That case now launches the plane at the centre and, beside
    it, a beam made inside that lies there. Its bound is still $1.25\times10^{-11}$ of the peak field, the departures keep
    their powers of ten, and without the absorber the final state moves by $8\times10^8$ bounds.
    The planes of the frequency tripler, for delay plates of 0 to 1.2 mm, have at most
    $3\times10^{-9}$ in the absorber.
  - *What it does not judge:* a beam made inside the crystal, or sampled amplitudes, are launched
    at the time they state, and may still start in the absorber; an envelope grid does not say so.
- **Decisions:** by the author on 2026-12-28.
  - *Q8 is settled.* The cone rule stays the only limit on tilted light in the paraxial models.
    The neglect of $E_z$ costs an energy error of $1/\cos\theta-1$ to first order, which is an
    eighth of `model_error` at the cone's edge [derived]. The budget is a share of the incident
    light and says nothing of how much couples: at half the cone's angle a 48 µm beam uses 0.29
    of its budget and couples $4.6\times10^{-7}$. The report's efficiency is the only sign.
  - *Q16 is settled:* a plane's entrance account is per bin and per branch, like that of a beam
    from outside.
  - *Q22 is settled.* `input_port()` takes no position. A path that ends at a guide or a
    free-space run is declared with `transport(..., geometry=port.geometry)`. Planes for a
    crystal are not declared: in the port's coordinates two of them would lose the distance
    between their paths. The first plane's path is the run's axis.
  - *V25's efficiency is recorded in Phase 5*, with the native backend.
  - *Launches from a plane run on the native backend without a warning*, once one split run
    agrees on both. It does (V11 below).
- **§6.5 is confirmed.** The kernel is unchanged. One field crosses the seam,
  `CrystalTables.handed_over`, and no field was added to the run request. The flag alters no
  array, and a launch without a plane gives the same state as before.
- **Verification:** on macOS arm64, double precision. Tests are in
  `tests/translate/test_crystal_handover.py` (H) and `test_crystal_lab_frame.py` (F),
  `tests/driver/test_crystal_chains.py` (N) and `test_crystal_session.py` (S),
  `tests/coupling/test_cartesian.py` (C) and `test_couple.py` (P).

  | # | Measured | Test |
  |---|---|---|
  | V11 | Two runs of 50 µm against one of 100 µm, at a step tolerance of $10^{-8}$: $1.39\times10^{-10}$ with $\chi^{(2)}$, $1.30\times10^{-10}$ with $\chi^{(2)}$ and Kerr. The second half on native against `numpy_ref`, ten equal steps: $3\times10^{-16}$ of the peak, against a budget of $9.1\times10^{-12}$. Bare faces and no tensor: each bin within $3\times10^{-5}$ of $(4n_o/(1+n_o)^2)^2$ | H `test_a_split_run_equals_one_run_within_the_step_tolerance`, `test_a_handed_over_state_marches_alike_on_native`, `test_a_hand_over_cut_at_the_product_box_is_another_run` |
  | V13 | BBO, a lens of 11.14 mm and 4.87 mm of argon into HE₁₁ of a 75 µm capillary: the test's quadrature gives 0.907004, and the coupling is $8.8\times10^{-6}$ below it, relative. The ordinary wave along $y$ couples $1.1\times10^{-34}$, and the report shows it uncaptured | N `test_a_crystal_s_light_is_focused_into_a_capillary` |
  | V14, planes | Exact. The same plane, built again or saved and loaded, gives one key; its samples scaled by $1+10^{-9}$, its path origin, held shift, delay, phase, history or medium changed each give another. `couple` and the constructor give the same key | H `test_a_plane_s_identity_is_what_it_holds`; S `test_couple_and_the_constructor_key_alike` |
  | V15 | Exact. A plane in argon at 1 bar before a face in vacuum is refused; the face's medium stated as the plane's is admitted. Light is compared where there is any | H `test_a_plane_in_another_medium_is_refused`, `test_a_medium_is_judged_only_where_there_is_light`; S `test_couple_checks_the_plane_against_the_port` |
  | V20, Phase 4 | Each refused with its cause named; the ways out of the refusals of place, time, axes and calibration are run. Light to $10^{-4}$ past an edge or an end is admitted and more is not | F `test_every_remedy_works`, `test_plane_members_on_other_axes_are_refused`, `test_plane_members_on_other_planes_are_refused`, `test_plane_members_of_unknown_references_are_not_combined`, `test_a_held_shift_beyond_the_window_is_refused`, `test_path_origins_a_whole_number_of_periods_apart_are_refused`, `test_a_lobe_moved_across_the_edge_is_refused`, `test_a_weak_satellite_across_the_edge_is_held_to_the_budget`, `test_light_moved_into_the_edge_band_is_refused`, `test_a_pulse_delayed_across_the_window_is_refused`, `test_light_moved_into_the_collar_is_refused`, `test_a_bypass_that_would_wrap_in_time_is_refused`; H `test_a_plane_on_other_grids_is_refused`, `test_a_plane_needs_an_entrance`, `test_light_in_an_absorbing_medium_is_refused`, `test_a_plane_on_a_grid_whose_carrier_moves_is_refused` |
  | V29, launch | A plane through `Attenuator(0.3)` launches $\sqrt{0.3}$ of every amplitude, within $10^{-14}$ | F `test_an_attenuated_plane_launches_its_share` |
  | V25, short | Two crystals of 100 µm with different cuts, an MgF₂ plate face to face with both, 32 × 32 columns: every account closes to $1.6\times10^{-15}$ and hands its energy to the next. Four bare faces against the closed form: pump $-1.3\times10^{-9}$, signal $-2.5\times10^{-10}$, idler $+2.9\times10^{-9}$ (0.84033, 0.84012, 0.84436) | N `test_two_crystals_with_a_plate_between_them` |
  | V25, recorded | The worked example's crystals and beams (5.1 mJ at 1032 nm, 16 µJ at 1800 nm), 0.1 mm each, 6.8785 mm of MgF₂ between them, 48 × 48 columns, `numpy_ref`, at 51ecd3a17, 80 and 98 to 99 steps. Every account closes to $4\times10^{-16}$ and hands on what the next is given, under both faces. Plate delay, signal against pump, −269.98 fs. Four Fresnel faces against the closed form weighted with the run's own exit spectrum: pump 0.842207 ($-7\times10^{-11}$), signal 0.842709 ($-5\times10^{-9}$), idler 0.846681 ($-1.4\times10^{-6}$); reflectionless ones pass 1 less $5\times10^{-11}$, $5\times10^{-9}$ and $1.4\times10^{-6}$. These differences are what the plate's `content_floor=1e-12` leaves out of each colour: $5\times10^{-11}$, $5\times10^{-9}$ and $1.4\times10^{-6}$ of it. Nothing was cut or lay outside the product box | by hand |
  | V26, launch | With the plate itself, its displacement held or in the window: the same launched state within $10^{-13}$ beside an external pump and beside a second plane, $10^{-12}$ behind a lens; the offset against $d\sin(\alpha-\beta)/\cos\beta$ within $10^{-5}$. A second stage 40 µm off exits there, and light that went round it lands 40 µm from it | F `test_a_plate_s_storage_of_its_displacement_changes_no_launch`; H `test_a_stage_beside_the_laboratory_s_axis_meets_what_bypassed_it` |
  | V26, port | A plate before a capillary, its shift held or in the window: the same coupling, 0.8222, and 0.9994 after `Recentre()` | P `test_a_displaced_beam_couples_alike_in_either_storage` |
  | V30(a) to (c) | Against the closed form at the nodes $6.4\times10^{-10}$ at worst; energies to $4\times10^{-16}$ | C |
  | V30(d) | A radial beam, scalar and elliptical, into BBO cut at (40°, 30°) against the beam built on the Cartesian grid: within $10^{-6}$. A scalar plane against the same with $E_y=0$: equal to the bit | N `test_a_radial_beam_enters_a_crystal_through_a_cartesian_grid`; H `test_a_scalar_plane_is_polarised_along_its_x_axis` |
  | V30(e), recorded | 40 fs, 60 µm waist, 1 mm of BK7 with $n_2=3.2\times10^{-20}$ m²/W, 128 radial nodes over 300 µm converted, against the Cartesian run: the table below | — |

  | V30(e) | Columns | Half-width 240 µm | Half-width 300 µm |
  |---|---|---|---|
  | 1.6 µJ, 744–862 nm at $10^{-3}$ of the peak | $32^2$ | $5.1\times10^{-4}$ | $2.9\times10^{-3}$ |
  | 1.6 µJ | $64^2$ | $1.8\times10^{-7}$ | $3.3\times10^{-6}$ |
  | 4 µJ, 707–902 nm | $64^2$ | $1.5\times10^{-4}$ | $7.3\times10^{-4}$ |
  | 4 µJ | $96^2$ | $4.8\times10^{-6}$ | $3.7\times10^{-5}$ |

  - The departures of V30(e) fall with the Cartesian spacing, in either window, so they are
    the Cartesian grid's resolution, as §7 found. They are not the prototype's figures, whose
    window and glass response §7 does not give.
  - A split run's exit has the whole run's arrival time, phase and calibration, and
    `with_input` gives the state that `from_crystal` does, exactly (S).
  - Errors put into the code or the chains on purpose, 14 in all (among them a wrong sign, a
    lens 1 % off, a gap 5 % off, a plate turned by 90°, a second cut 1° off, one plate too
    many): 13 made a test of the chains or the hand-over fail. The last, a launch without the
    conjugation, is one that V30(d) cannot see; twelve tests of the launch fail with it.
  - Local tests, the whole default lane on macOS arm64 at 93189f4f2, `tests/backends` included:
    28868 passed, 63 skipped, 5 expected failures, none failed. For d2cb322b9, which changes
    messages, the construction report, the treatment of offsets below $10^{-12}$ m and the
    manual, only the tests of the crystal and coupling modules were run again:
    3300 passed and one failed, `test_the_node_rows_follow_the_settings_node_budget[10-native]`.
    That test passed in the whole run. Run by itself it passes with one native thread and fails
    with two or more, with the sources of 93189f4f2 as well, so the cause is not d2cb322b9.
- **Faults between the parts**, found by joining them:
  - Phase 3's test of the plate before a capillary expected `couple` to refuse the held shift.
    It now warns, and both of the remedies it names are run.
  - A row of the manual said that a receiver takes no held shift.
  - Four comparisons in Phase 3's tests expected a zero with a relative tolerance alone. One
    failed on Linux, whose rounding differs.
- **Sources checked:** no paper was opened for this phase. The indices of BBO and MgF₂ are
  optmat's, and the tensors in the tests are illustrative.
- **Limitations:**
  - The default temporal absorber's rate follows each run's own length. A crystal split in two
    then differs from the whole one, by $8\times10^{-5}$ in one case, unless every stage is given
    the whole run's `settings.absorber`; with it the exits agree to $8\times10^{-16}$.
  - The native backend is checked for one split run, on a line grid. The full set is Phase 5's.
  - §4.8's allowance for the norm in `to_cartesian`, $2\sqrt{s_b}$ for the light lost at the
    band's edge, is loose. That light is orthogonal to what is kept and lowers the norm by $s_b$
    alone, so with $s_b=10^{-6}$ an error of the norm up to $2\times10^{-3}$ passes.
  - Light that a radial run made far beyond its band has folded to smaller angles, and no test
    of the plane can tell.
  - A plate given `content_floor=1e-12` (the default is 0) takes part of a much weaker colour,
    since the floor is a share of the plane's strongest wave: $1.4\times10^{-6}$ of the idler
    of the recorded V25, $6\times10^4$ times weaker than its pump. The report counts it
    in `removed`, for all colours together.
  - `with_input` reads the axial wavenumbers back from the operator, 16 bytes per sample while
    it works, which the memory estimate does not count.
  - A plane on an envelope grid whose carrier the crystal route moves is refused, with the
    moved grid to build it on. Launches from a plane are tested on envelope grids; whole chains
    of stages are not.
  - **Every crystal run's resume key has changed**: files written before are read but not
    resumed.
- **Open questions:** Q8, Q16 and Q22 are closed, as above. No new question is raised.
- **Cost:** net lines added from f2fa7f6e5 to d2cb322b9 with those of e92139e96, counted as
  `poe size` counts them:

  | | §6.9's estimate | Added |
  |---|---|---|
  | Source | 450 | 1677 |
  | Docstrings | 300 | 1589 |
  | Tests, all lines | 700 | 4823 |

  §6.9's estimates predate `to_cartesian`, the laboratory positions and the off-axis warning,
  as it says.
- **Handoff:**
  - Phase 5 takes V17 and V25's efficiency, on the native backend.
  - `src/solprop/driver/simulation.py` has 3938 of the 4000 lines a module may have.
  - Phase 6 writes the page on faces and plates; until then the crystal and coupling pages hold
    what a user of a chain needs.

### Phase 5 report — Native backend

*Written by Claude (Opus 5.6), an AI, on 2026-12-29, from the phase's commits and the records of
its runs. "Measured" means a run of this code; what is inferred is said to be.*

- **Scope:** phase 5 of §11, 2026-12-28 to 2026-12-29: V17, and the efficiency of V25, which
  Phase 4 left to the native backend. Implemented by Claude Opus 5.6 (AI) for Chris Brahms on
  branches of `feature/sep-0062-faces-plates-handover`: commits b4c315f95 (cases and bounds,
  before any of them ran on native), 16ce8a276 (the comparisons), 55d7b3970 (statistics
  across thread counts), dd301427c (a Phase 3 test that skipped under the runtime type checks),
  the merges between them and the commit of this report.
- **Delivered:**
  - Tests: `tests/backends/test_native_crystal_launch.py`, its cases in
    `crystal_launch_cases.py` and its probe in `native_crystal_launch_thread_probe.py`.
  - Two recorded runs of the whole worked example, and one of its first crystal on a finer grid.
  - What native has been checked on, in `docs/guide/free-space/crystals.md`.
- **No source of either backend changed.** Native takes a launch as an array of branch
  amplitudes, whatever made it, and no disagreement was found. The two changes to `src/` are
  texts: the refusal of a plane that shares no path with the first now also says how to state a
  beam that follows a first one held aside, and `LinearPlate` documents that a shift of at most
  $10^{-12}$ m stays in the field.
- **Deviations from the proposal:** V17 covers field grids only. Native refuses the crystal route
  on an envelope grid by name, as before.

- **V17, what was compared.** Each case takes eight fixed steps with $\chi^{(2)}$ and Kerr terms,
  all 20 statistics and four saved planes after the launch. The bounds come from the crystal
  route's rounding budget (SEP 8) and were fixed before the native runs; none was changed
  after. A bound is a share of the peak field after eight steps, and is the guarantee. The last
  two columns are from one run of this build with one thread, to the nearest power of ten.

  | Case | Grid | Bound, of the peak field | Field, measured / bound | Statistics, measured / bound |
  |---|---|---|---|---|
  | A bare entrance face, a beam at (4, −3) mrad with light on both branches | 24 × 20 | $8.06\times10^{-12}$ | $10^{-5}$ | $10^{-3}$ |
  | Sampled amplitudes on both branches, tilted apart | line, 64 | $6.47\times10^{-12}$ | $10^{-4}$ | $10^{-4}$ |
  | A first crystal's exit plane, held aside by 20 µm, beside a beam from outside | line, 64 | $6.47\times10^{-12}$ | $10^{-5}$ | $10^{-4}$ |
  | $3.4\times10^{-3}$ of the energy outside the product box | line, 64 | $6.47\times10^{-12}$ | $10^{-5}$ | $10^{-4}$ |
  | $4.0\times10^{-3}$ of the energy outside the product box | 24 × 20 | $8.06\times10^{-12}$ | $10^{-4}$ | $10^{-3}$ |
  | A plane under an in-stage temporal absorber, a beam made inside on its ramp | line, 64 | $1.25\times10^{-11}$ | $10^{-5}$ | $10^{-4}$ |
  | One branch alone, the other exactly zero at the launch | line, 64 | $6.47\times10^{-12}$ | $10^{-5}$ | $10^{-4}$ |

  - The measured share changes from run to run and with the threads. Five runs of a separate
    review, at one, three, four and the default number of threads, reached at most
    $7\times10^{-5}$ of a bound in the fields and $1.2\times10^{-3}$ in the statistics, and
    $6\times10^{-16}$ of the peak field. The bounds are the route's budget and not a measure of the
    difference.
  - The first saved plane equals the realised launch to the bit on both backends. The field and
    the energies outside the exit face are held to bounds of their own, and reached some
    $10^{-5}$ of them.
  - A bright, a dim and again a bright launch on one native backend each equal a run on a new
    one to the bit.
  - A run stopped after its first plane and resumed on the other backend, in either direction,
    ends within $1.1\times10^{-5}$ bounds of the unbroken reference run.
  - One and four native threads: the fields within $6.8\times10^{-6}$ bounds, the statistics,
    the energies and the absorbed-energy account among them, within $7.1\times10^{-4}$.
- **V17, whether the tests can fail.**
  - Without the light, the branch, the absorber or the nonlinearity that a case is about, its
    final state moves by $7\times10^8$ to $1.5\times10^{11}$ bounds.
  - Faults planted where Python hands the state to native each made a test fail: the light
    outside the product box set to zero, a branch dropped or its sign turned, the last launch's
    field or start powers kept, and a resumed run's powers or account lost.
  - In a separate review of the tests, faults of a relative $10^{-6}$ in the tables handed to native
    all failed the bounds. Further cases there, which are not in the suite, agreed to
    $1.6\times10^{-15}$ of the peak or better: another cut, bare faces with held shifts, a Kerr
    term, adaptive steps and an in-stage absorber.
  - No fault was planted in the C++ code itself.
- **V17, what it does not say.** The realisation of a launch, the face maps, the crystal's tables
  and the exit are Python code that both backends share. Parity says nothing of their physics,
  which rests on the other rows of §7. The tests take fixed steps, on a CPU build.

- **V25, the efficiency.** The worked example of Part III at full length: 3 mm of type I BBO, an
  MgF₂ plate of 6.876 mm face to face with both crystals, 3 mm of type II BBO; pump 1032 nm,
  5.1 mJ; seed 1800 nm, 16 µJ; 48 × 48 columns and 6400 time samples; a relative step tolerance
  of $10^{-6}$. At commit 743b433d8, on the native CPU build.

  | | Native | Prototype | Radial simulation |
  |---|---|---|---|
  | Efficiency, reflectionless faces | 31.614 % | 31.615 % | 31.34 % |
  | Efficiency, Fresnel faces | 26.852 % | 26.852 % | — |
  | Efficiency after crystal 1 | 16.506 % | 16.51 % | 16.48 % |
  | Signal duration, reflectionless; Fresnel | 124.35; 129.38 fs | 124.35; 129.38 fs | 121.8 fs; — |

  - *What is counted.* The efficiency is the energy of the ordinary light from 1.45 to 2.10 µm
    inside crystal 2 at its end, less the seed's 16 µJ, over the 5.1 mJ of the pump, both launched
    inside crystal 1. The Fresnel figure therefore holds
    four faces: crystal 1's exit, the plate's two and crystal 2's entrance. The first
    entrance and the last exit are not in it.
  - *The radial simulation* is the independent one of Part III, which also traces the 0.27 points
    between the two to their inputs: 0.20 to $d_{\rm eff}$ and 0.09 to its hand-over. That was not
    examined again.
  - *Accounts.* Those of the hand-over (exit, plate, entrance) close to $6\times10^{-16}$, under
    either face. Inside the crystals the total energy drifts, relative to each crystal's own start,
    by $+4.5\times10^{-7}$ in crystal 1 and in crystal 2 by $-1.7\times10^{-6}$ (reflectionless) and
    $-1.4\times10^{-6}$ (Fresnel). The absorbers took less than $10^{-9}$, and the cause was not
    traced. The four Fresnel faces pass
    0.84221 of the pump and 0.84271 of the signal, which agrees with the closed form, weighted
    with the run's own exit spectrum, to $4\times10^{-9}$. Phase 4's short chains of 0.1 mm crystals,
    repeated on native at 743b433d8, take exactly the steps of the reference's record, made at
    51ecd3a17, and give its pump, signal and first idler energies to $4.2\times10^{-14}$.
  - *Cost*, on a laptop with 18 cores, 12 threads:

    | Run | Steps, crystal 1; 2 | Time per step | Whole run | Peak memory |
    |---|---|---|---|---|
    | Reflectionless, both crystals | 784; 1379 | 1.09; 1.07 s | 39 min 45 s | 10.1 GB |
    | Fresnel, from the stored crystal 1 | —; 1348 | 1.01 s | 23 min | 10.5 GB |
    | Crystal 1 on 64 × 64 columns | 784 | 1.45 s | 19 min | 15.5 GB |

- **V25, convergence in the transverse grid.**
  - *Crystal 1 is converged.* On 64 × 64 columns its efficiency changes by $-4\times10^{-6}$
    percentage points at its end, and by at most $1.7\times10^{-5}$ at any saved plane.
  - *Crystal 2 has not been run in full on a finer grid.* What follows is an estimate from
    measurements of a separate review, and a full run on 64 × 64 columns would replace it. Crystal 2 was
    restarted from the stored planes on 48 × 48 and on 64 × 64 columns, for 60 fixed steps of
    2.5 µm each. The 48 × 48 restart repeats the recorded run to $5\times10^{-7}$ in every band. The
    finer grid gives the higher efficiency:

    | Piece of 0.15 mm, from | Faces | 64 × 64 less 48 × 48, percentage points |
    |---|---|---|
    | 1.5 mm | reflectionless | $4.4\times10^{-5}$ |
    | 2.625 mm | reflectionless | $3.5\times10^{-4}$ |
    | 2.625 mm | Fresnel | $7.0\times10^{-5}$ |

    Over the whole crystal that makes some 0.002 to 0.003 points for reflectionless faces, and
    0.007 if the rate at the end held throughout; for Fresnel faces about 0.0005, and 0.0014. Three
    short pieces do not show it all: each starts from the 48 × 48 field, so how far earlier errors
    are amplified is not seen, and 64 × 64 columns are not themselves shown to be converged.
    **The result is therefore 31.61 % and 26.85 %.** The third decimal in the table of efficiencies serves the
    comparison with the prototype only.
  - *What solprop reports.* `product_margin_share` is the figure to watch: the share of each branch's
    energy outside the product box, where the light it generates can fold back onto the grid.
    At crystal 1's end it is $6.2\times10^{-4}$ of the ordinary and $4.0\times10^{-4}$ of the
    extraordinary light. At crystal 2's end it reaches 0.49 % and 0.78 %, and nothing warns of
    that. The one warning of these runs is given at crystal 2's entrance, for
    $4.67\times10^{-4}$ of the plane's energy. Its text now says that nothing needs doing when the plane
    is the exit of a crystal run on the same grid.
  - *Other evidence.* Agreement with the prototype is no evidence, since it used the same grid.
    Part III's plane-wave runs have no transverse grid: 24 radii, each on its own, with an ideal delay
    in place of the plate, on `numpy_ref` at an earlier commit. They were not repeated.
    For reflectionless faces the chain is 0.008 points below them at the end and within 0.05
    points at every plane. That bounds folding, walk-off, diffraction and the plate's dispersion
    together, unless these cancel. Their signal lasts 125.5 fs against the chain's 124.4 fs, so
    they bound the duration no better than about 1.2 fs. They say nothing of the Fresnel chain.
- **Not run:**
  - The new launches on a GPU build, CUDA or HIP.
  - Envelope grids, which native refuses on this route.
  - Crystal 2 of V25 in full on 64 × 64 columns.
  - Convergence of V25 in the time grid, the width of the window and the step tolerance.
  - V25 after the commits merged since 743b433d8 (d2cb322b9). They change messages, the
    construction report and the treatment of offsets below $10^{-12}$ m, so no change beyond
    rounding is expected [inferred].
- **Local tests** on macOS arm64: `tests/backends` in full at 16ce8a276, 6641 passed, 4 skipped,
  1 expected failure, none failed. After that, only tests of what changed. The whole suite was
  last run for Phase 4.
- **Open questions:** none is raised.
- **Cost:** counted as `poe size` counts it, against §6.9's estimate of 100 lines of source, 50 of
  docstrings and 300 of tests: source 2 net lines, docstrings 2, tests 761.
- **Handoff:** Phase 6 writes the pages and the gallery.

### Phase 6 report — Documentation and gallery

*Written by Claude (Opus 5.6), an AI, on 2026-12-29, from the phase's commits and the records of
its runs. "Measured" means a run of this code; what is inferred is said to be.*

- **Scope:** phase 6 of §11, 2026-12-29: the pages and examples of §8. Implemented by Claude
  Opus 5.6 (AI) for Chris Brahms on branches of `feature/sep-0062-faces-plates-handover`:
  commits 1d2db4242 and 7566f2d93 (the manual), e4fae9cd3 and 034c90fa5 (the FROG example),
  5de896bcb and cd7b50c6e (the tripler), cf31109b2 and 9096aa34f (the wedge interferometer),
  6af36c197 (the plate's warning), a41d210db and 6ff8627e9 (links between the manual and the
  gallery), 483e7e016 (a word in the manual), a280f19ad (the architecture page), 36792a236 (a
  test's name), the merges between them and the commits of this report.
- **Delivered:**
  - A manual page, [Faces and plates](../../../guide/free-space/faces-and-plates.md), with every point
    that §8 lists for it. It ends with a chain that runs in seconds: a pump from air through two
    BBO crystals with a tilted delay plate between them.
  - The [crystals](../../../guide/free-space/crystals.md) and
    [coupling](../../../guide/workflows/coupling.md) pages keep the calls, one runnable block for each
    and links; the explanations moved to the new page. The coupling page now says how to check a
    sharp edge for convergence (V26), and that a plane declared in a port's geometry is taken at its
    word. The [flux](../../../guide/free-space/flux.md) page gives the difference for p-polarised light.
  - Three gallery pages, each with its committed output: the crossed-beam FROG trace of a chirped
    30 fs pulse in BBO on a line grid, a frequency tripler, and the delay scan of a
    translating-wedge interferometer (V24). The last one is a tutorial, since it runs in seconds.
- **Deviations from the proposal:**
  - *A frequency tripler takes the place of the two-stage amplifier of §8.* Decided by the author on
    2026-12-29: it is a simpler example of a chain and well documented in the literature. It takes 30 fs
    pulses from 800 to 266 nm through a doubling crystal, a delay plate, a waveplate of two MgF₂
    plates and a tripling crystal, after Höppner *et al.*, *New J. Phys.* **17**, 053020 (2015),
    doi:10.1088/1367-2630/17/5/053020. The two-stage amplifier stays recorded as V25, in Phase 5.
  - *The FROG and tripler examples use BBO's measured nonlinear coefficients*, from Shoji *et al.*
    (1999), doi:10.1364/JOSAB.16.000620. The sign of $d_{31}$ against $d_{22}$ is from Bache *et al.*
    (2013), doi:10.1364/OME.3.000357. The route needs a symmetric tensor, so $d_{15}$ is set equal to
    $d_{31}$ (0.03 and 0.04 pm/V measured). The sign of $d_{33}$ is a choice, which the FROG page states.
- **A fault found and mended.** `WindowDelayWarning` could name the wrong colour behind a plate.
  In the tripler's design, 266 nm light left the time window behind a BBO plate and the message named 400.8 nm: strong
  light that moved but stayed was taken for the weak light that left. The share it gave was right.
  Light that moves by more than half the window now decides the colour if it makes up more than
  half of what leaves. Otherwise the energy of each colour decides, weighted by a steep power of its
  move, which covers a pulse that was late already. The regression tests use light at 800, 400 and
  266 nm in BK7, on line and radial grids. The tripler's case, run again (0.52 mm of BBO with its axis in the face, 1.45 nJ
  at 266 nm beside 204 µJ at 400 nm and 648 µJ at 800 nm, a window of 683 fs), gives
  $1.70\times10^{-6}$ of the energy, near 266.3 nm, moved by 585 fs. Two cases that still name the
  wrong colour are under the limitations.
- **Checks.** Numbers are from the committed pages unless marked *off the page*.

  | Example | Check | Result |
  |---|---|---|
  | FROG | Error against the ideal trace, 50 and 25 µm crystals | 0.00282, 0.00235 |
  | | The same with the crossing angle's blur and the crystal's filter in the ideal trace | 0.00021, 0.00012 |
  | | Width of the delay marginal, rms, against the expected one | 38.82 and 38.82 fs; 38.77 and 38.77 fs |
  | | Asymmetry in the delay, of the peak | $1.4\times10^{-3}$, $5.2\times10^{-4}$; a separate model with walk-off and $d_{\rm eff}$ by direction gives $1.45\times10^{-3}$, $5.3\times10^{-4}$ (*off the page*) |
  | | 256 against 384 columns, of the peak | $3.4\times10^{-12}$ |
  | Tripler | Energy at 400 and 266 nm, 75 µm crystal, coated faces | 204 and 41.2 µJ of 852 µJ |
  | | The same from a separate code with three envelopes, no diffraction (*off the page*) | 203.6 and 41.3 µJ |
  | | 266 nm energy with bare faces; with a 50 µm crystal | 17.0 µJ; 23.5 µJ |
  | | The 400 nm light against the 800 nm light at the second crystal, without and with the plate | 108 fs later; 8 fs earlier |
  | | 32 × 32 points for 24 × 24; a longer time window, finer time step and tighter tolerance | $-2.4\times10^{-8}$; $-1.2\times10^{-5}$ of the 266 nm energy |
  | Wedges | Delay over ±60.28 fs, and phase at the carrier, against the closed forms | 0.018 as; $4.4\times10^{-5}$ rad |
  | | The same for a beam ten times wider | $2.2\times10^{-4}$ as; $4.4\times10^{-7}$ rad (*off the page*) |
  | | The pulse's spectrum recovered from the interferogram, of the peak | $6.8\times10^{-6}$ |

  - The trace is symmetric in the delay and cannot show its sign. The sign is read from the two
    fundamentals at the exit: at a delay of 40 fs they arrive at −19.95 and +20.08 fs.
  - The measured tripler gave 200 µJ at 400 nm and 20 µJ at 266 nm. The beam's radius on the
    crystals is not published and was chosen to give the 400 nm energy, so only the 266 nm energy
    compares anything, and that to a factor of two.
  - In the manual's chain, twice the nodes, a window of 800 fs or a tolerance of $10^{-7}$ change none
    of the printed digits.
  - No warning is left in the output of the three pages.
- **Corrections to figures of the earlier reports**, which are left as they stand:
  - *Phase 1: the 17.8 fs* between 515 and 800 nm over 0.5 m of air at 1 bar is 17.74 fs. The manual has 17.7.
  - *Phase 1: the pulses of a sum are no longer judged and scaled together.* Each is held to the launch
    budget, the columns, the windows and the divergence rule by its own energy, and scaled to its own
    request, from outside and inside the crystal; a pulse of a sum with more than half of its energy
    outside the active band is refused. Measured data are held to the larger of two shares, that of what
    exceeds a tenth of the peak spectral density and that of the whole record, since a noise floor and a
    faint, broad colour cannot be told apart; where the two lie on either side of one half, the launch
    warns with both. The lost share of the 800 nm pulse beside the 2400 nm one is
    therefore 0.99 at 0.28 rad and 1.00 from 0.29 to 0.32 rad, not half of that, the divergence is read
    at each pulse's own strongest bin, and next to grazing two pulses of a sum trade no energy (the
    bins of one pulse still may, within the budget).
  - *Phase 1: the outside medium's group delay was a central difference over the active bins.* It is now
    the medium's own at the reference, as `FreeSpace` takes it. With silica outside, the difference was
    off by 8.5 rad per metre at 1030 nm in a window of 285 fs, and by 20 fs over 10 mm for a reference of
    800 nm outside a band from 900 nm, where it took the band's edge.
  - *Phases 1 and 2: a column at cutoff.* A wave whose cosine to the axis outside is $10^{-6}$ or less now
    carries no flux at either face, as at an interface and in a plane's own flux: the reflectionless
    exit let it out with a field some $10^4$ times that of an axial wave of the same energy. The 3 µm
    beam at 1.3 rad on a window of 200 µm is therefore admitted, with an error of
    $1.2\times10^{-8}$; a column just short of grazing is still refused.
  - *Phase 3, V9: the $3.4\times10^{-6}$ between a glass plate's ray and the beam's centroid is not the
    lateral colour.* It is 0.63 nm of 185.8 µm, for a 100 µm waist, 30 fs and 800 nm on a Cartesian
    grid. From the closed form of the ray's shift, the spread of the beam's angles gives
    0.65 nm and that of its colours −0.02 nm. On a line, which has angles in $x$ alone, it is 0.48 nm.
    At 1030 nm the colours give more, −0.73 nm. The sum agrees with `transport` to 0.01 nm for waists of
    100, 300 and 1000 µm at both wavelengths. The displacement and its test are right; the manual gives the cause.
- **Limitations of the plate's window warning.** The share it gives is right in each case.
  - It names the wrong colour where weak light was late already and leaves by a move of less than half the
    window, beside strong light that stays. In BK7 with a window of 512 fs, 266 nm light with
    $2\times10^{-6}$ of the energy, 0.25 windows late and moved by 0.45, leaves, and the message names
    399 nm.
  - It does so too where strong light was early, moves by more than half the window and stays
    inside: 400 nm light, 0.35 windows early and moved by 0.6, is named in place of the 800 nm light that
    leaves with $10^{-3}$ of the energy.
  - No test covers the colour named for light that leaves the window in $x$ or $y$.
- **Limitations of the pages:**
  - The tripler leaves out the Kerr effect and two-photon absorption. The page estimates them: up to
    about 0.3 rad of phase for the 800 nm light and up to four times as much for the 400 nm light, and
    a loss of the order of 10 % of the 266 nm light. For the last, the coefficient for a 266 and a
    400 nm photon was not found, and that for two of 264 nm stands in.
  - The tripler has no air gaps. Air delays the 400 nm light by 78 fs per metre.
  - The FROG example is on a line: nothing varies along $y$, and energies are per metre.
  - The wedge pairs are modelled as plane-parallel plates. The tilted air layer between two wedges
    is left out; at 100 µm and 7° it would add some 0.05 rad between the two polarisations [derived].
  - The new page takes several of its numbers from the earlier reports, among them the time and
    memory of a plate; the 9 GB for $256^2$ nodes is scaled from smaller planes, not measured.
  - optmat has no nonlinear tensors, so the two examples hold the coefficients themselves
    ([#1049](https://github.com/LupoLab/solprop/issues/1049)).
- **Local tests** on macOS arm64: `tests/coupling` with the mended warning, 1157 passed; every
  code block of the new page and of the crystals and coupling pages runs; the manual builds with
  warnings as errors.
  The whole suite on 59dbd9514, with the current `main`: 28951 passed, 59 skipped, 5 expected
  failures. A run on 31c762879, whose source is the same, had two failures in tests of native runs:
  one compares two runs bit for bit, the other missed its tolerance of $10^{-6}$ by 10 %. Neither came
  back, alone, with the same random seed or under load; the cause is not established
  ([#869](https://github.com/LupoLab/solprop/issues/869) may be related).
- **Corrections to earlier phases, made after this one** (e5b6b198a, 7c29fbdad, e1797060a, 758d0e73b,
  5eafd9dd5). The whole suite on 31de6888c, which holds them: 28999 passed, 59 skipped, 5 expected failures.
  - A plane that holds light outside its own grid's active band is refused at a hand-over, by `couple` and
    by `regrid`, which with `crop_band=True` removes and counts it. Its energy read zero there, so
    the check of the medium passed, and a crystal run with a wider band launched the light. Bare mode
    powers and a plane with an index given in every bin, which need no medium, are still admitted. `regrid` evaluates a metric with its
    medium again when only the band changes. A table without one (a plane loaded without its medium, a
    guide's Gram) and a modal plane's profiles are kept only where they cover the light of the result:
    a cut in time can spread light beyond them, and the metric is then unknown, with the reason.
  - A plane whose field outside its samples is unknown is refused before a `LinearPlate`, as it was before a
    `FreeSpace`, and at a launch into a crystal, which §5.6 does not list.
  - A position that is NaN or infinite is refused where a saved plane is chosen; it read the first plane.
  - The medium of a plane is compared with the entrance's, and with the one given to `load_field_plane`, by the
    share of the light's energy in either medium, and `FreeSpace` counts the light that leaves the time
    window by its axial flux. They weighed p light too low, by $\cos\theta$ and $\cos^2\theta$: a
    steep wave could pass in the wrong medium or leave the window unnoticed.
  - A guide's Gram carries where the guide was evaluated. `regrid` read that from its identity rows, and
    so dropped a Gram that is the identity in one lit bin.
  - The energies of a plane, not only its uses, refuse light where its metric is not evaluated (for a
    medium or a Gram, outside its own grid's active band), but only above $10^{-10}$ of the squared
    samples: a smaller share is left out of the number. Mode powers are measured in every bin.
  - `FreeSpace` counts the light whose rays leave the space window, and the numerical error in J that it
    reports for it, by the axial flux, as it does the light that leaves the time window. It took p light too
    low and s light too high, by $\cos\theta$: at 60° it admitted up to $2\times10^{-6}$ of the energy in p
    light and refused more than $5\times10^{-7}$ in s light, where the limit is $10^{-6}$. A wave at
    grazing, which has no flux, is still counted by its squared samples.
  - `Outcouple(medium=)` compares the medium with the guide's core at the plane's own position, and only
    in bins that hold light above rounding. It read a medium that varies along $z$ at $z=0$, and refused
    the guide's own gas after a `regrid`.
  - `vector_paraxial` asks for a known field at the port's nodes in the window that the plane was sampled in,
    before a held shift is moved into the samples.
  - A `LinearPlate`'s count of the light that leaves the time window no longer weighs each wave by what its
    faces pass. Behind tilted Fresnel faces the modes are not orthogonal, and that weight wrote echoes of the
    pulse into the record: up to $3\times10^{-5}$ of the energy was reported late where nothing was.
  - `recentred_x` and `recentred_y` of a `LinearPlate` are the move that took the shift away, with the sign
    that `Recentre` gives. They gave the shift itself.
  - `regrid` counts in `band_loss`, and refuses without permission, what a pulse cut by its time window
    spreads outside the target's band on another carrier or window. A pulse 4 fs from the edge of its
    window lost $1.1\times10^{-3}$ of its energy with no loss reported.
- **Open questions:** all are closed but two, which the proposal leaves to later work.
  - Q11, the rest: an exact rotation of a plane onto a tilted beam's own axis.
    [#1085](https://github.com/LupoLab/solprop/issues/1085).
  - Q17: launches at large tilts against the admitted cone. [#1086](https://github.com/LupoLab/solprop/issues/1086).
- **Cost:** §6.9 expected about 900 lines of manual pages and three examples of about 200 lines.

  | Part | Lines | Time to run |
  |---|---|---|
  | *Faces and plates* | 909 | 14 s |
  | Crystals; coupling; flux; index of the section | −208; −84; +2; +7 | — |
  | FROG example, 122 runs | 631 | 1 min 46 s |
  | Tripler | 572 | 4 min 42 s |
  | Wedge interferometer, 121 positions | 339 | 8.2 s |
  | The plate's warning: source; docstrings; tests | 9; 8; 52 | — |

  The examples took more than twice the lines expected, since each also holds what it is compared
  with and what it leaves out. Source and docstrings are net lines as `poe size` counts them. The
  examples ran on a laptop with 18 cores, on the native CPU build with default threads and with other
  work on the machine; the page's time is with four threads.
- **Handoff:** this was the last phase. What remains before `Final` is the review of the
  implementation pull request and the issues named under *Open questions*.

## Part III — History

- 2026-12-18: Drafted. Tracking issue [#1054](https://github.com/LupoLab/solprop/issues/1054).
- 2026-12-18: Measurements made for the draft, in NumPy outside the package, using SEP
  8's branch solver and Berreman matrices from its feature branch; illustrative constant
  indices at 800 nm, a uniaxial crystal with $n_o=1.66$, $n_e=1.55$ and a biaxial one with
  $n_x=1.565$, $n_y=1.590$, $n_z=1.605$; air outside.
  - Fresnel exit, 4×4 solve with the eigensolver's backward pair:
    $|\tau|^2+|a_-|^2=|a|^2$ to $3\times10^{-16}$.
  - Reflectionless face (§4.3): tangential projection with per-column renormalisation misses
    flux by $10^{-3}$ at an internal angle of 2° and $2\times10^{-2}$ at 10°, off the
    principal planes, zero on them; the laboratory launch's projection departs from
    equal flux by up to 5 % at 10°; the polar factor of the Fresnel transmission
    conserves flux, and the entrance and exit factors are inverse to $10^{-15}$. The
    Fresnel transmittance was 0.93–0.95 with a diattenuation of $10^{-3}$ to
    $8\times10^{-3}$.
  - Plate (§4.7), 1 mm: on and near the optic axis of the uniaxial crystal and at the
    conical point of the biaxial one, every construction of $J$ agrees with a 40-digit
    reference to $8\times10^{-12}$; condition numbers below 2. Branch sign flips, random
    branch phases and, in the 4×4 form, an arbitrary backward basis change $J$ by less
    than $10^{-15}$.
  - Tilted isotropic plate, $n=1.5$, 1 mm, 10° to 60°: the displacement from
    $-\partial_{\kappa_x}\arg J$ agrees with $d\sin(\alpha-\beta)/\cos\beta$ to
    $4\times10^{-9}$ relative for s and p.
- 2026-12-18: Revised after review. The faces were rewritten around the 2×2 overlap $C$ (§4.4), and
  the crystal's backward pair was taken out of scope. Checks made for the revision, in
  NumPy outside the package, with the same illustrative crystals at random orientations
  and transverse wavevectors up to $0.3\,\omega/c$:
  - the entrance from $C$ against the 4×4 solve, $a$ and $\rho$, to $4\times10^{-16}$;
    the exit from $C^\dagger$ against the 4×4 solve with the
    eigensolver's backward pair to $2\times10^{-16}$ in an independent check and to
    $3\times10^{-14}$ in this one; $T_{\rm out}=T_{\rm in}^\dagger$ to $2\times10^{-16}$;
  - the polar factor of $T_{\rm in}$ equals the adjoint of that of $C$ to
    $6\times10^{-16}$; the polar factor of the tangential-field projection differs from
    the reflectionless exit by $5\times10^{-5}$ to $9\times10^{-4}$;
  - the satellite of §4.7 for a dispersive isotropic plate, 1 mm at 30°: its delay
    $\partial_\omega(2K_zd)$ at fixed external angle and its displacement
    $2d\tan\beta\cos\alpha$ agree with finite differences to $10^{-9}$ relative.
- 2026-12-18: Measured for the radial rule of §4.7, in NumPy outside the package: untilted
  plates at 800 nm, exact uniaxial $k_z(\boldsymbol\kappa)$ against approximations that drop
  the azimuthal dependence, for Gaussian beams of 1/e² radius 1 and 2.5 mm and plates of
  0.2, 1 and 3 mm. Indices: MgF₂ from optmat's Sellmeier of Dodge (1984) ($n_o=1.3754$,
  $n_e=1.3871$); quartz ($1.538$, $1.547$) and calcite ($1.649$, $1.483$) illustrative
  values, since optmat holds no model for them yet. Optic axis in the plate's plane: no
  walk-off; rms field error of the azimuthal approximation at most $2.5\times10^{-5}$
  (calcite, 3 mm, 1 mm radius), $2.4\times10^{-6}$ (MgF₂) and $1.4\times10^{-6}$
  (quartz), the same to two digits with the ordinary wave's increment for both
  polarisations; with $J$ at $\boldsymbol\kappa=0$ alone up to $2.1\times10^{-4}$. The
  extraordinary dispersion was checked against the tilted-waveplate closed forms of V23
  to $2\times10^{-16}$, and the calcite walk-off at 45° is 6.0°. Optic axis at 45°: walk-off of 1.7, 1.2 and 21 µm per 0.2 mm
  (MgF₂, quartz, calcite), and an error equal to the walk-off over the beam radius, up to
  0.31 for 3 mm of calcite at 1 mm radius.
- 2026-12-20: The face model first drafted as `"matched"` renamed `"reflectionless"`, so that
  it is not read as an index- or impedance-matched face, which would not refract, and does
  not clash with `Outcouple`'s `"matched"`.
- 2026-12-20: Prototype. Every phase but the native backend and the documentation was
  built in a prototype inside the package, on SEP 8's crystal route on `numpy_ref`, and
  measured; Part I was revised from it. Line counts and timings are in §6.8 and §6.9, the
  measured tolerances in §7.
  - *Faces and the outside launch.* The overlap $C$ and both face models matched the 4×4
    reference at the first attempt (V4, V5, to $10^{-15}$); the maps are real on
    propagating columns. Three pieces of bookkeeping the draft had left implicit were
    needed: the first-node phase origin of the stored transverse spectrum (§4), the
    polarisation of a tilted beam's off-axis plane waves (§4.5), and the order of the
    budget cut and the energy normalisation (§4.5). A tilted launch was admitted only
    with SEP 8's `cutoff_fraction` set by hand (§4.5, Q17), which also kept total
    reflection out of reach except in a crystal chosen for it (§4.1).
  - *Exit and hand-over.* The exit plane is an ordinary Cartesian or line plane: 5 mm of
    `FreeSpace` kept its energy to $10^{-12}$. A plane from one BBO cut entered another
    orientation through air with its energy kept through both reflectionless faces to
    $10^{-12}$, and the receiving run's planes carried the sender's delay (Q2). V11 first
    failed by the square root of the share cut at SEP 8's product box; the author then
    decided the exemption of §4.8, after which V11 holds to the step tolerance with no
    share removed.
  - *Plate.* All closed forms of V8, V9, V23 and V24 held at the first attempt. V10 at
    first differed by 5.65 %, which showed that the plate as then defined, relative to the
    outside medium it replaced, occupied no path length (Q13; changed by the entry
    "Plate thickness" below). The radial error, computed by azimuthal quadrature, matched a Cartesian
    reference within 10 % (V22). V24 passed with the central column on the plate's optic
    axis, where the branches are degenerate (Q4); V10 compares two independent branch
    solves, the route's gauged tables and the plate's own, and agrees to
    $4\times10^{-9}$ (Q6). Calcite and quartz have no index model in optmat yet; their
    tests used illustrative Sellmeier fits, and a plate of either in a design needs a
    vetted model first.
  - *Line planes in `transport`.* 82 lines of source; one new kernel, the 1-D Fresnel
    output; no element redesigned; nothing extra for isotropic media. The draft's element
    list was corrected (§5.5, §5.6). Three faults of existing code were met on lines:
    `couple` reports a line plane's incident energy in J/m as J, so its efficiency is
    meaningless; `Outcouple` onto a line grid returns the $y=0$ cut of a guide's exit;
    and `FieldPlane.from_analytic` fails on a line grid. The first two are closed by the
    refusals of §5.6; the third is fixed in Phase 2.
  - *Worked example: a two-crystal OPA with polarisation-based idler elimination* (§5.7).
    Type I BBO, 3 mm → reflectionless or Fresnel exit into air → untilted MgF₂ plate,
    6.876 mm, optic axis in its face → entrance → type II BBO, 3 mm. Pump 1032 nm, 5.1 mJ,
    212 fs, waist 5.5 mm; seed 1800 nm, 16 µJ, 160 fs, waist 3.85 mm. A 48×48 Cartesian grid with 6400
    time samples; about 45 min on a laptop CPU for the whole chain, with peak memory 9.4
    to 10.7 GB set by the crystal runs. The faces and the plate were negligible beside
    the runs: the exit 13 s (Fresnel 4 s), the plate 19 to 22 s with 34 % of the samples
    above its floor, the entrance inside the second crystal's construction.
    - The energy across the hand-over closes against the accounts to $2\times10^{-15}$
      under reflectionless faces and to $2.7\times10^{-10}$ under Fresnel faces (Q14);
      the second crystal's launch removed nothing (§4.8). Under Fresnel faces the energy
      entering the second crystal is 0.84221 of the first crystal's pump and 0.84271 of
      its signal, as the closed-form transmission of the four faces gives.
    - The plate's removed group delay, 8.99 ps, went into the plane's reference and
      became the second crystal's time origin; the samples kept only the signal's shift
      against the pump, $-269.87$ fs against $-269.90$ fs from optmat's group indices.
    - Efficiency, (signal out − seed in) over the pump energy: 31.61 % with
      reflectionless faces and 26.85 % with Fresnel faces, against 31.34 % from an
      independent radial simulation of the same design (Luna.jl, with the plate applied
      between the stages). The first crystal alone gives 16.51 % against 16.48 %. The
      signal's duration is 124.3 fs (Fresnel 129.4 fs) against 121.8 fs. The Fresnel
      result is not the reflectionless one scaled by the pump's and the signal's
      transmissions (22.4 %), nor by the pump's alone (26.62 %): the stage is saturated.
    - The 0.27-point difference of the reflectionless efficiency from the radial result
      comes from what the two simulations were given, not from the faces or the plate.
      Plane-wave runs at 24 radii, changing one input at a time, separate it: the type II
      $d_{\rm eff}$ (1.622 pm/V here, from the field maps, which include the extraordinary
      wave's walk-off tilt; 1.692 pm/V in the radial simulation, which does not) accounts
      for 0.20 points, and the radial simulation's hand-over, which keeps $\mathbf E$
      continuous and so scales the pump's energy by $n_e(\theta_2)/n_e(\theta_1)=0.9939$,
      for 0.09 points. The two parts, 0.29 points together, agree with the 0.27-point
      difference to rounding and to the rest below. With the chain's own inputs the
      plane-wave runs give 31.62 % against the chain's 31.61 %, so walk-off, diffraction
      and the plate's dispersion together move the result by at most 0.05 points at any
      plane; with both of the radial simulation's inputs they give 31.32 % against the
      radial simulation's 31.34 %.
    - Met while assembling the chain, and taken into Part I: the plate in a gap (Q13), the
      five energy measures (Q14), the reference named by speed (Q15), the entrance
      account (Q16) and the content floor's spill (Q18). Not taken up: a helper that
      states a uniaxial plate's in-face axis directly, rather than through
      `CrystalOrientation.from_wave_normal`; carrying the sender's last step size into
      the receiving run, which restarts its step ramp and spends about 7 % of its steps
      on it.
- 2026-12-20: Plate thickness. The author decided that the linear plate is a
  face-to-face element: $J=P^{-1}T_{\rm out}\,{\rm diag}(e^{iK_{z,j}d})\,T_{\rm in}P$,
  without the factor $e^{-iK_z^ad}$ that defined it relative to the outside medium it
  replaced. Its input and output planes are the beam-frame planes through the
  entrance-face and exit-face points; a tilted plate advances the plane by $d\cos\alpha$
  and moves its natural origin by $d\,\hat{\mathbf n}_\perp$, and the longer path in the
  glass is in the phase. The air-relative rule was the draft's own choice, not existing
  code: `solprop.optics.Material` applies a glass's own phase $\beta(\omega)L$, not its
  excess over air, and SEP 31's other elements are thin screens except `FreeSpace`. It
  made a plate between
  butted crystals need the outside medium subtracted by the user, which caused V10's first
  5.65 % and the worked example's $d/z_R$ phase error. The group delay of an isotropic
  plate at a fixed external angle, $d\,[n\,n_g-n_an_{g,a}\sin^2\alpha]/(c\,n\cos\beta)$, was
  checked to be half the satellite's extra delay of §4.7, and its displacement from the
  input axis to be unchanged, $d\sin(\alpha-\beta)/\cos\beta$, by finite differences
  with dispersive toy indices on both sides, to $2\times10^{-11}$ relative. Changed:
  §4.7, §5.5, §6.1, §8, V8 to V10, V24, V25, Q13 (decided), §10 and §11. The prototype
  was changed to the face-to-face plate, and V8 to V10 and the displacement of §4.7
  were re-measured with it, V8's group-delay dispersion on 2026-12-21; their figures in §4.7
  and §7 are the face-to-face plate's. The worked example's chain, which
  applied the plate with no outside leg beside it, is exact for the plate's thickness under
  the new rule; its efficiencies above were measured with the old rule and were not
  re-run. The expected change to its samples is the omitted transverse phase $e^{ik_z^ad}$, about
  $10^{-4}$ rad there, and the plate's removed delay grows by $d/c$; the relative
  pump–signal shift is unchanged.
- 2026-12-21: Review of the revision. The review found that dropping each plane
  member's origin lost a displacement held in one arm's origin alone; a rule that
  re-referenced plane members to the first member's origin was drafted in response, as a
  proposal, not a decision of the author, and was replaced the same day by the entry
  "Positions across a hand-over" below. The radial
  approximation's azimuthal quadrature is converged in $M$ rather than fixed at 8: the
  error's integrand holds exponentials of the dropped phases, whose harmonics exceed the
  phases' own order (§4.7). V19's comparison of the 1-D Fresnel output with the exact
  angular output takes the paraxial phase bound as its tolerance, and the line's Fresnel
  output is compared at rounding with the Cartesian one. Corrections from a second review:
  the receiving run applies the relative origins of plane members (§4.7, §8, Q3; also
  replaced below); one
  rule for the receiving face's outside medium (§4.8, §5.3, §5.6, V15); the re-measured
  plate rows, V8's group-delay dispersion included (V8, this history); the
  `cutoff_fraction` behind a tilted launch's cone (§4.5, Q17); the plate's window-frame
  element (§4.7); the line-plane refusal of `couple` (§9); the plate's line counts, line
  planes included (§6.9); the plate's cost per sample and the idler's spill energy
  (§6.8); the worked example's efficiencies named by source (Part III); V22's tolerance;
  what each phase needs and decides (§11); the s/p convention at normal incidence
  (§5.2); refusals of uncalibrated plane members and of a plate whose central column does
  not propagate, with evanescent plate columns zeroed and reported (§4.7, §4.8, §5.6); and
  the product-box exemption's share reported for planes not from a crystal run (§4.8).
- 2026-12-21: Positions across a hand-over. The author decided that positions are
  laboratory positions: a plane holds a transverse shift in its own axes beside its path
  origin, `displacement="origin"` adds to that shift and `"window"` leaves the
  displacement in the field, and the two launch the same state. A crystal run's axis is
  the path axis of its first plane member; every plane member is translated into the
  window by its held shift and its path origin's transverse offset from that axis, and
  external and inside members sit at their requested positions relative to it. The rule
  drafted earlier the same day, which placed plane members relative to the first
  member's origin and dropped the origins otherwise, left a plane member mixed with
  requested members without its shift: for the second stage of a NOPA, a signal
  displaced 0.19 mm by a tilted plate beside a fresh pump on the axis, the offset was
  0.19 mm under `"window"` and 0 under `"origin"`. The author also asked for re-centring,
  decided as two physical moves, an ideal realignment reported as such:
  `LinearPlate(..., displacement="recentre")`, which removes the reference branch's
  displacement and records it nowhere, and the transport element `Recentre()`, which
  centres the beam's energy centroid on its path axis and zeroes the held shift. The
  realised-launch key gains each plane member's path origin and held shift. Changed:
  §4.7, §4.8, §5.5, §5.6, §5.7, §6.1, §6.6, V14, V20, V26, §8, §10, §11 and Q3. The rule
  is built in the prototype and measured in V26. The prototype also showed that members
  must lie on one plane (a member bypassing a tilted plate is $d\cos\alpha$ short of it)
  and set the axial tolerance at $10^{-9}$ m. A further review then corrected the text:
  the edge test did not catch a translation by a whole window, which wraps the periodic
  window (a held shift of one period was admitted at centroid 0), so the unwrapped
  position is now refused outside the window less its edge band, and the time-window
  refusal, first proposed, was built on the unwrapped arrival in the same way; the
  admitted axial mismatch is justified against its piston phase and reported; the
  refusal of a radial plane member, which no crystal run can receive, was removed; §5.3
  gained the public spelling of a combined launch and the NOPA sketch its launch; the
  rejected alternative of §10 names the first member's beam position; V26 states the
  cases tested and splits them between Phases 3 and 4; the plate under a stated group
  delay holds the slow branch's displacement; §6.9 gained the positions' size, §9 the
  `held` field and Q20 its name and home.
- 2026-12-21: Elements that depend on position. A review showed that the storage mode
  did have a physical effect through `ThinLens`, `Aperture`, `TransmissionMask` and
  `Alignment`'s tilt, which acted about the window centre and ignored the held shift: a
  1 mm BK7 plate at 0.5 rad before a `ThinLens(0.1)` steered the beam by $k\Delta/f$ under
  `"window"` and not at all under `"origin"`, and V26's launch with a lens inserted
  differed by 0.24. The author decided that position-dependent elements act about the
  path axis, at window position $\mathbf c-\mathbf h$, with a new `centre` on
  `ThinLens` and `TransmissionMask` (`Aperture` has one) and the tilt pivoting about the
  axis; asked for a warning when an element on the axis meets a beam off it, naming the
  element that displaced it when that is known by construction (a tilted plate) and
  otherwise reading the offset from the field (a crystal run's walk-off), with the
  remedies; decided that a crystal run's exit plane continues the run's axis; and that
  the first plane member defines the run's axis, stated plainly with no new argument.
  Built in the prototype: the two storages now agree through each element to its own
  sampling error, rounding for a resolved lens, mask or tilt, and V26's launch with a
  lens to $1.7\times10^{-13}$. Changed: §4.6, §4.7, §4.8, §5.5, §5.6, §5.7, §6.9, V26,
  §9, §10, §11, Q3 and Q21 (new). The prototype's choices: the ledger is local to one
  `transport` call (Q21); the warning also requires the beam's actual offset to exceed
  the threshold, so a plate's shift undone by a deliberate move draws none; the rms
  radius is the energy-weighted one about the centroid, in $x$ and $y$ ($x$ alone on a
  line); `Alignment`'s tilt takes no centre; a mask given as samples is refused with a
  held shift.
- 2026-12-21: Energy measure. The author decided Q9 and Q14 together: a plane's energy
  and every account of this SEP are the vector flux, the per-component reading a
  diagnostic, and a run's statistics per step keep the model's own measure, so that the
  cost falls once per plane. Changed: §4.2, §4.8, §11, Q9 and Q14. It replaces
  SEP 34's plane statistic, by a decision record when it is implemented (§9).
- 2026-12-21: Second review of the revision, by Astra 6.3 (AI), recorded
  below with the response. It found four gaps, which the author agreed to close before
  acceptance, and the prototype closed them. A plate could wrap a
  branch round the time or space window unseen, since only its output's spatial edge was
  tested: it now moves each branch's content unwrapped before it solves (§4.7). The
  hand-over's centroid test admitted two lobes of which one wrapped: it now counts the
  energy that crosses the edge, node by node (§4.8, §5.6, V20). A port compared the held
  shift, so the same beam was refused under `"origin"` and admitted under `"window"`: it
  now acts about the path axis (§4.8, V13, Q22). At a conical point the centred
  differences that give the reference branch's delay and displacement are wrong at every
  step: one-sided differences now refuse it there (§4.7, Q4). V13 was measured for the
  first time. Four existing calcite tests had been wrapping a branch round their window.
  The prototype's changes add 459 source lines and remove 75, and add 658 test lines.
- 2026-12-22: The plate's cost and its content floor. The draft skipped samples below
  $10^{-12}$ of the strongest by default, mainly for speed, which would delete a weak
  seed or noise beside a strong pump. The author agreed to make the solve faster
  instead: it takes the process's threads, solves a uniaxial crystal in closed form and
  takes the reflectionless face's polar factor in closed form.
  `content_floor` is now 0 by default and an option; content outside the crystal's model
  range is still dropped below $10^{-12}$ and refused above it, now on radial planes too.
  Changed: §4.7, §5.5, §5.6, §6.8, §11 and Q18 (settled). The worked example above was
  run with the earlier default.
- 2026-12-22: The tilt screen's error. A review found that the draft's estimate,
  $0.7\,\theta/(kw)$, taken from Gaussians, is too low for the super-Gaussian members the
  screen is admitted for: at $m=4$, a 20 µm waist, 800 nm and 0.1 rad on a line it gives
  $4.5\times10^{-4}$ where the error is $2.7\times10^{-3}$. The error is the propagation the
  screen omits across the footprint, and is now stated in closed form for each order; it
  goes as $\tan\theta$, so the old estimate was also low for a Gaussian at a large tilt.
  Changed: §6.4, V21 and Q10.
- 2026-12-22: The plate's wrap test in time. A search for thresholds that hide weak
  content found that the test missed a second colour, and a weak pulse beside a strong
  one, and a review found that it could refuse a beam crossing the plate at an angle. The
  author replaced the refusal with a warning of the energy delayed by more than half the
  time window. The spatial refusal stays, at the beam's mean direction. Changed: §4.7,
  §5.5, §5.6, §9 and V20. The hand-over's and the port's tests (§4.8) are
  unchanged: one delay or shift moves every colour there, and a part of the field below
  their budget of $10^{-4}$ can still wrap unseen.
- 2026-12-22: Review of the vector-flux energy. An automated review found that SEP 31's thin-screen
  certificate bounds the per-component measure and can admit a screen whose change of the
  vector flux exceeds its budget; the defect is now stated in the vector flux. It also
  found that §6.8 still excluded the uniaxial closed form that it adopts; the sentence is
  removed. Changed: §4.2, §6.8, §9, §11 and V27 (new).
- 2026-12-22: A further automated review found two more places that assumed the
  per-component measure or a scalar beam. `PolarisationTransform` and `Mirror` could raise
  the vector flux of oblique content: they now act on equal-flux amplitudes. The error of
  the paraxial tilt screen left out the turned longitudinal field and read 12 % low for a
  p-polarised line beam of $m=2$: $c_m$ now includes it. Changed: §4.2, §6.4, §9, §11,
  V21 and V28 (new).
- 2026-12-22: Crossed beams in a plate. An automated review found that two beams crossing
  at opposite angles can each wrap round the space window while their mean direction, at
  which the plate tested, does not move; the time test had the same limit. The plate now
  takes every plane wave's own delay and displacement from its group velocity, and warns
  in space as it does in time. The prototype has it. The review also found that `Mirror`'s
  map must take the reflected column's metric on its output side. Changed: §4.2, §4.7,
  §5.5, §6.8, §9, V20 and V28.
- 2026-12-22: Second AI review (below). A move or delay now has a fixed budget for light
  that passes the window's edge; a plate on a radial grid takes one matrix per ring that
  conserves the ring's energy; the satellite's delay uses the backward root; light that
  would meet the plate's other face is reported and refused; `Mirror`'s Nyquist column has
  a rule. The prototype has all but the last. Changed: §4.2, §4.7, §4.8, §5.5, §5.6, V9,
  V20, V22 and V28.
- 2026-12-22: The prototype gained the last three items: the thin-screen certificate, the
  uniform Jones maps with `Mirror`'s Nyquist column, and the tilt screen's refusal. Two
  statements changed. The certificate adds the s and the p defect in magnitude, because
  their signed sum cancels on a circular wave or a radial ring; and a `Mirror` with
  $r_p=r_s$ is not exempt from the metrics. Changed: §4.2, §6.4, V21, V27 and V28.
- 2026-12-22: Deliberate moves. An automated review found that `Recentre` could wrap an
  outer lobe round the window with nothing in the edge band; `Alignment`'s displacement
  could too. Both now refuse a move that carries more than $10^{-4}$ of the energy past
  the window's edge. The prototype has it. Changed: §5.5, §5.6, §9 and V26.
- 2026-12-22: Absorbing media and the screen's footprint. An automated review found that the
  Jones maps' $S$ was written for a lossless medium, while `transport` takes absorbing ones;
  the energy, the certificate and $S$ now use the plane's own s and p weights. It also found
  that the prototype's tilt screen, on a round footprint, launched a beam wider across the
  plane of incidence than requested, which the test had taken as its reference: the waist is
  now the beam's own under both models. The prototype has both. Changed: §4.2, §6.4, V21 and
  V28.
- 2026-12-23: The centroid's weighting. An automated review found that `Recentre` and the
  off-axis warning weighed the beam by $n(\omega)|\mathbf E_\perp|^2$, which is not the
  energy of §4.2 for oblique light. The centroid is now that of the axial flux at each
  node. The wrap and edge checks keep the field's own measure, and so does the warning's
  rms radius, since the flux at a node can be negative and its variance with it. The
  prototype has it. Changed: §5.5 and V26.
- 2026-12-24: The energy of a sampled launch. The author asked how to take a fraction of
  an external beam, since a sampled launch is never rescaled; the draft did not say. The
  energy is set on the plane, with a new element, `Attenuator`. The prototype does not
  have the element; there, the same scalar given to `PolarisationTransform` put 0.3 of an
  exit plane's energy into a second crystal, its launched state $\sqrt{0.3}$ times the
  whole plane's, both to rounding. Changed: §4.5, §5.3, §5.5, §5.6, §8, §10, §11 and
  V29 (new).
- 2026-12-24: Radial runs into a crystal. The author took up the first half of Q11, for
  white-light seeding of an OPA, where the plate's run may be affordable on a radial grid
  only. The prototype has it. Building it showed that the crystal launch refused scalar
  planes, which most radial runs give; it now reads them as §4.2 does. Changed: §2, §3,
  §4.8, §5.5, §5.6, §6.8, §6.9, §8, §10, §11, Q11 and V30 (new).
- 2026-12-27: The author completed the human review (below) and accepted the SEP. The
  rest of Q11 is left to a later proposal, and §6.8 states the agreement of threaded
  results to rounding, as the testing policy does. Changed: §6.8 and Q11.
- 2026-12-27: The automated review of the acceptance pull request (below) corrected two
  statements on the radial-to-Cartesian conversion. Changed: §4.8 and V30.
- 2026-12-27: Its second round found that a wide, weak halo folds into the window in
  phase. The conversion now leaves out the field beyond the period's corners. Changed:
  §4.8, §5.6 and V30.
- 2026-12-27: Its third round found that the conversion can change the energy of a field
  that reaches grazing angles. The two grids' flux is now compared. Changed: §4.8, §5.6
  and V30.
- 2026-12-27: Third AI review (below), of the whole of Part I, and a fourth round of the
  automated one. An external beam that would wrap round a window is refused; its `propz`,
  `displacement` and timing are defined; isotropic faces take glass that absorbs only
  where there is no light, and a plate keeps its absorption; the grazing budget has
  numbers; the limits of a tilted launch are stated as SEP 8 sets them; a free-space
  port applies the held shift; `to_cartesian` compares the norm. The prototype has the
  external beam, the interface and the norm. A fifth automated round added the angle to
  the limit on absorption. Changed: §4.3, §4.4, §4.5, §4.7, §4.8, §5.2,
  §5.5, §5.6, §6.1, §6.9, §10, §11, Q17, V8, V16, V20, V21, V23, V24, V26 and V30.
- 2026-12-28: Implementation started with Phase 1, on
  `feature/sep-0062-faces-plates-handover`. Status `In progress`; Part I is unchanged.
  Recorded by Claude (Opus 5.6), an AI.
- 2026-12-28: Phase 1 built and reported in Part II. Q16 is decided for the entrance: per
  bin and per branch. Q10 is closed with option A for every beam shape, so V21's option B
  rows are not tested. The report corrects two figures of §4.2 and §4.5 and
  a sentence of §4.5 on when the pulse arrives; Part I is unchanged. Recorded by Claude (Opus 5.6), an AI.
- 2026-12-28: Phase 2 built and reported in Part II. Q5 is settled by
  `PlanarInterface(model=)`, whose default keeps today's coefficient, and Q19 by
  `ThinLens(axis=)`. The report lists where the code departs from §4.2, §4.4, §4.6, §5.4,
  §5.5, §7 and §9; Part I is unchanged. Recorded by Claude (Opus 5.6), an AI.
- 2026-12-29: Phase 6 built and reported in Part II, after Phases 3 to 5. The author replaced §8's
  two-stage amplifier example by a frequency tripler. The report corrects one figure of the Phase 1
  report and the cause of one in the Phase 3 report; Part I is unchanged. Recorded by Claude
  (Opus 5.6), an AI.
- 2026-12-29: Envelope grids on native. The author confirmed that SEP 8's exception applies to this
  SEP too: native refuses the crystal route on envelope grids, launches and stages from a plane
  included, until [#1053](https://github.com/LupoLab/solprop/issues/1053) is built. `numpy_ref`
  runs them. Part I is unchanged. Recorded by Claude (Opus 5.6), an AI.
- 2026-12-31: Final. Implementation and Manual pages filled in; the file moved to the archive
  with its index row, and the links to it from the manual and the decision log follow it. In
  Part I only the targets of its relative links changed, one level deeper for the move.
  Recorded by Claude (Opus 5.6), an AI.

### AI review — 2026-12-21

*Reviewer: Astra 6.3 (AI).* The review read the revision at commit `396b6be58` and parts of
the prototype's code. Its counterexamples are analytical: it did not rerun the prototype.
It was written as a separate document and is condensed here by the drafting agent. It
recommended keeping the proposal in Draft until R1 to R4 were resolved, and made no edits
to Part I.

**R1. A plate can wrap content round the window unseen.** §4.7, §5.5. Priority: high.
The plate removes a common phase and leaves the differential delay in the field, and only
the output's spatial edge is checked. A residual delay of one period $T$ of the time grid
changes the transfer between adjacent bins by $e^{2\pi i}=1$, so a narrow replica lands on
the reference pulse with nothing in the collar, and a later nonlinear stage sees a false
overlap. A lateral shift of one window does the same in space. *Recommended:* check the
unwrapped motion of each occupied branch before accepting the output, state the limits of
a carrier-only estimate for broadband input, keep the edge test, and test a one-period
differential delay, a stated delay and a one-window shift, each with an enlarged window.

**R2. The hand-over's centroid and edge tests miss a separated lobe.** §4.8, V20.
Priority: high. Two equal lobes at $\pm0.8$ mm on a period of 2.4 mm, moved by $+0.8$ mm,
have their unwrapped centroid at $+0.8$ mm while one has wrapped to $-0.8$ mm; both tests
can pass with half the energy wrapped, and likewise in time. *Recommended:* count the
energy whose moved coordinates lie outside the window, a corner once, against a declared
budget; keep the edge check; add two-lobe and weak-satellite cases to V20.

**R3. A displaced beam's position at a fibre port is undefined.** §4.8, §9, V13.
Priority: high. The port compares the held shift and origin as well as the axes, and the
modal projection uses the stored samples, so the same beam can be refused under
`"origin"` and admitted under `"window"`; relaxing the comparison alone would drop the
displacement from the overlap. *Recommended:* define the guide's axis relative to the
incident plane, apply the displacement exactly once, say how a caller declares coincident
planes, and extend V13 to both storage modes with a tilted plate and an advanced exit
origin.

**R4. The reference branch has no derivative at a branch degeneracy.** §4.7, Q4, Q15.
Priority: medium. For a conical splitting $K_\pm=K_0+aq\pm b|q|$ the centred difference
gives $a$ at every step, where the one-sided slopes are $a\pm b$, so a test of the step's
convergence passes although no branch has a unique displacement. The whole Jones transfer
can stay well behaved. *Recommended:* separate the transfer's accuracy from the choice of
reference, say what happens without a unique displacement, and test the policy at and
near a biaxial conical point.

The review asked to keep the polar-factor model of the reflectionless face, the
face-to-face plate, the laboratory placement of plane members and V26, with the
manual qualifying V26's equivalence at a sharp edge (0.066 through a hard aperture). It
suggested settling Q9 and Q14 together.

### Response to review — 2026-12-21

*Drafting agent: Claude Opus 5.6.* The author, Chris Brahms, agreed to close all four
points before acceptance. The prototype was changed with the text.

- **R1 (accepted; the check in time changed since).** The plate first refused both wraps
  by where each branch's content lands at its carrier motion. In space that refusal
  stands, taken since at the beam's mean direction. In time it missed a second colour,
  and on 2026-12-22 the author replaced it with a warning when more than $10^{-6}$ of the
  energy is delayed by over half the time window (§4.7). A warning of the same form was
  added in space, for beams that part about their mean. The recommended cases are tested;
  the two in time warn.
- **R2 (accepted).** The hand-over counts, node by node and time sample by time sample,
  the energy that a move carries out of the window, against a budget of $10^{-4}$ (§4.8,
  §5.6). The review's lobes are refused at a share of 0.500. V20 has the two-lobe and
  satellite cases. A satellite below the budget is still admitted.
- **R3 (accepted).** `couple` acts about the path axis and applies the held shift once
  (§4.8). Coincident planes are declared by the last `transport` before the port, with the
  port's geometry. V13 is measured. The port's position and its warning stay open as Q22.
- **R4 (accepted).** One-sided differences now detect the degeneracy, and a branch-based
  reference or displacement is refused there. A stated delay with `"window"` is admitted,
  since the transfer is unaffected (§4.7, §5.6, Q4).
- **Q9 and Q14** were decided together: every account is the vector flux (§4.2, §4.8).
- **The sharp edge.** V26 gives the difference and its cause, the edge's own sampling
  error, and the coupling page is to say how to check it (§8).

### AI review — 2026-12-22

*Reviewer: Astra 6.3 (AI).* The review read the revision at commit `39d4ec596` and the
prototype at `6af20a913`, and checked its examples by direct arithmetic, without running
the prototype. It was written as a separate document and is condensed here by the drafting
agent. It found R1, R3, R4, Q9 and Q14 of the first review settled and R2 partly, and
recommended keeping the proposal in Draft for decisions on S1 and S2.

**S1. Energy already at the edge can hide another lobe that wraps.** §4.7, §4.8, §5.6.
Priority: high. The budget is the larger of $10^{-4}$ and the share in the edge band before
the move, and the two totals can be different light: lobes of 2 %, 97 % and 1 % at
$-1.14$, 0 and $+0.94$ mm moved by $+0.48$ mm pass both tests while the last wraps.
*Recommended:* a fixed budget for what crosses the periodic edge, beside the present
allowance for the edge band.

**S2. The radial plate's equation and the prototype transmit different energies.** §4.7,
V22. Priority: high. The equation conserves a ring's flux; the prototype averaged the
magnitudes of a diagonal and kept 0.405 of it at a half-wave retardance with the optic axis
along the beam, recorded as no loss. *Recommended:* choose the operator and its energy
account together, and test one ring through a sweep of retardance.

**S3. A mirror's Nyquist column.** §4.2, V28. Priority: medium. On an even axis it is its
own image, so the output metric of the reflected direction does not apply to it.
*Recommended:* state a rule, and test the column and its neighbour.

**S4. A wave facing away from the plate is not evanescent.** §4.7. Priority: medium. The
prototype zeroed it with the evanescent columns. *Recommended:* define the illuminated
half-space, report the excluded share by itself and decide when to refuse it.

**S5. Twice the forward delay is not a tilted crystal plate's round trip.** §4.7, §5.5.
Priority: medium. The two longitudinal roots need not be opposite: the example is 4.12 %
low. *Recommended:* label the value an estimate, or use the backward root.

The review also asked that a report give branch derivatives as undefined where the
degeneracy's fallback is used, and that the manual warn that declaring a port's geometry
overrides the inferred path.

### Response to review — 2026-12-22

*Drafting agent: Claude Opus 5.6.* Each example was reproduced by a separate calculation.
All five points are accepted. The author, Chris Brahms, agreed to the choices made for S1
and S2.

- **S1.** What passes the edge of the whole window has a fixed budget: $10^{-4}$ at a
  hand-over and at `couple`, `edge_tolerance` at a plate. The allowance for the edge band
  stays. Light that fills the window can then no longer be moved by more than $10^{-4}$ of
  the window (§4.8).
- **S2.** Neither operator was kept. On this example the equation also acts as a waveplate
  along an arbitrary axis. The unitary polar factor of the ring's mean matrix, times the
  root of its mean transmittance, conserves the flux with reflectionless faces and gives the
  exact mean loss with Fresnel ones. The V22 figures are unchanged to the digits quoted.
- **S3.** The column takes its own metric on both sides, and the agreement with the present
  map is stated for the other columns.
- **S4.** The share is reported by itself and refused above $10^{-4}$.
- **S5.** The report uses the backward root, which is the forward one at $-\mathbf Q$.
- **The report at a degeneracy** gives the branch delays and displacements as NaN. The
  manual's warning on a port's declared geometry is added to §8.

### Human review — 2026-12-27

*Reviewer: Chris Brahms, the author.* The review raised two points on Part I and one
question, all answered in the text before it was completed:

- how the energy of a beam entering a crystal is set when a sampled launch is never
  rescaled, which added `Attenuator` (§4.5, §5.5, V29);
- that the radial-to-Cartesian regrid of Q11 belongs in this SEP, for radial runs that
  would be expensive on a Cartesian grid, which added `to_cartesian` (§4.8, §5.5, V30);
- whether the two grids may differ much in resolution: they may, and §4.8 now says how to
  size the Cartesian one.

The reviewer found no further issues and accepted the SEP. The AI reviews above were made
before these additions and do not cover them.

### Automated review of the pull request — 2026-12-27

Codex (AI), reviewing the acceptance pull request
[#1082](https://github.com/LupoLab/solprop/pull/1082). It is not a review of the whole of
Part I, so it is not listed among the reviewers. Two points:

- **P1 (medium, §4.8, V30). The band loss of a rectangle is not the arcs' fraction.** On a
  grid with different bands in $x$ and $y$, the arcs lost of a polarised ring can be mostly
  p or mostly s. An $x$-polarised ring at 30° cut at $K_x=q/2$ loses 70.6 % of its vector
  flux and 66.7 % of its circumference, so a loss above the tolerance can be admitted.
  Recommended: integrate the vector flux over the arcs, and test a polarised ring on an
  unequal grid.
- **P2 (medium, §4.8). The spacing rule lacks the medium's index.** The wavelength is the
  vacuum one, so $\Delta x\le\lambda/(2n_a\sin\theta)$, and the example needs 50 points at
  index 1.5, not 34.

### Response to the automated review — 2026-12-27

*Drafting agent: Claude Opus 5.6.* Both points were checked by a separate calculation and
are accepted.

- **P1.** A direct integral over the azimuth gives 0.706. The integral has a closed form,
  now in §4.8, and V30 gains the ring. The prototype had the arcs' fraction, gave 0.666 for
  every polarisation and failed the new test; it now uses the closed form. A grid with
  equal bands was not affected.
- **P2.** The index is in the rule, and the example gives both numbers.

### Automated review of the pull request, second round — 2026-12-27

Codex (AI), on the revision above. One point:

- **P3 (medium, §4.8, V30). The window's share does not bound the folding.** Columns on a
  periodic lattice sum translated images of the field. A halo of waist $20L$ with
  $5\times10^{-5}$ of the energy of a core of waist $0.1L$ passes both tests, and adds
  about 12.6 % to the converted energy. Recommended: exclude the exterior before the
  transform or bound the periodisation, and test a wide halo.

### Response to the second round — 2026-12-27

*Drafting agent: Claude Opus 5.6.*

- **P3.** Accepted. The number follows from $2\pi(w/L)^2$, and a smaller case of the same
  kind in the prototype gained the 0.8 % this predicts. The exterior is excluded before
  the transform, not refused, since a wide, weak halo is to be expected of white light.
  A rectangle would break the symmetry, so the cut is the circle through the period's
  corners, and the few images left are counted in the test of the window. The prototype
  has it.

### Automated review of the pull request, third round — 2026-12-27

Codex (AI), on the revision above. One point:

- **P4 (medium, §4.8, V30). The two energy sums part near grazing.** A Cartesian column
  just below grazing carries a p-flux weight far above those of the radial nodes. For
  $w=\lambda$ and a period immediately above $20\lambda$ the energy rises at the per cent
  scale with both loss shares zero. Recommended: a guard on grazing or on the conversion's
  error, and a test.

### Response to the third round — 2026-12-27

*Drafting agent: Claude Opus 5.6.*

- **P4.** Accepted. In the prototype the reviewer's case gave 0.4 % at a period $10^{-15}$
  relative above $20\lambda$ and $4.6\times10^{-6}$ at $10^{-9}$, so at $w=\lambda$ it needs a
  coincidence; at $w=\lambda/2$ it does not. The conversion compares the flux per
  $n|\mathbf E_\perp|^2$ of the two planes and refuses a difference above its tolerance.
  Comparing the energies themselves was tried and dropped: it also refuses light folded at
  the window's edge, which has its own test, and names the wrong cause.

### AI review — 2026-12-27

*Reviewer: Claude Opus 5.6 (AI), in a fresh context, at `63be6671a`.* It read the whole of
Part I and the history, re-derived the main equations and ran small cases in the prototype.
It found no error in the core equations and nothing settled to reopen.

- **R1. An external beam can wrap unseen** (blocking; §4.5, §5.6, V20, V21). A 300 µm beam
  at 0.2 rad on a period of 253 fs is admitted with nothing removed, and its pulse at
  $x=200$ µm, due at 132 fs, appears at $-119$ fs. A beam displaced to 0.9 mm in a ±1 mm
  window is admitted with 0.80 of its peak fluence at the edge. `SpatialPulse` and SEP 8's
  inside launch refuse both. *Recommended:* the same refusals.
- **R2. Glass that absorbs is undefined, and today's rule refuses fused silica** (blocking;
  §4.4, §4.7, §4.8, §5.6). `PlanarInterface` refuses optmat's fused silica on each of five
  ordinary grids, so the white-light route of §4.8 fails for it. *Recommended:* real
  indices at the faces, the absorption kept in the plate, a refusal weighted by energy.
- **R3. An external beam's own `tilt`, `jones`, `propz` and `displacement`** (should fix;
  §4.5, §4.8, §5.2) are not specified, nor its timing beside a plane member.
- **R4. The grazing refusal has no numbers** and nowhere to give them (should fix; §4.3,
  §5.4, V18).
- **R5. The cutoff is not tied to $\Delta x$** (should fix; §4.5, Q17). The cone is the
  smaller of a term set by the grid and one set by `cutoff_fraction`; the 88° cone is not
  reached, and 1 µm is stricter than needed at 0.1 rad.
- **R6. `Alignment` does not turn a plane's axes** (should fix; §4.8). Its tilt is in the
  samples and is kept.
- **R7. The held shift is stated for a guide's port only** (should fix; §4.8, V26).
- **R8. Stale statements** (should fix): the questions Phase 3 decides (§11), the layers of
  two elements (§6.1), the size estimates (§6.9).
- **R9. Smaller points** (can wait): V23 and V24 name a grid that `transport` does not
  take; `SpectralTransfer`'s efficiency is missing from §10.

### Response to review — 2026-12-27

*Drafting agent: Claude Opus 5.6.* R1, R2 and R5 were reproduced and the others checked
against the text and the code. All are accepted.

- **R1.** The refusals are in §4.5 and §5.6 and in the prototype, with the edge test on
  every external beam. A beam displaced by a whole period, which returns to the centre
  and passes the edge test, is refused by its position.
- **R2.** As recommended, with a limit of $10^{-4}$ on the energy's mean
  $|\mathrm{Im}\,n|/\mathrm{Re}\,n$. The prototype has it for `PlanarInterface`; its plate still takes
  lossless glass only.
- **R3.** `tilt` and a two-component `jones` are refused, `displacement` is the point where
  the axis crosses the face, and external members are timed as inside ones. `propz` is
  admitted, since the beam's own frame gives it in closed form; the prototype has it.
- **R4.** Fixed at $0.1\,n_a$ and $10^{-4}$. Not in the prototype.
- **R5.** §4.5 gives both formulas, and Q17 keeps only the tilted frame.
- **R6 to R9.** Changed as recommended. The size estimates are dated, not redone.

### Automated review of the pull request, fourth round — 2026-12-27

Codex (AI), at `63be6671a`. One point:

- **P5 (medium, §4.8, V30). The flux ratio does not bound the norm.** A 32-node plane with
  only its highest Hankel column occupied gains 1.16 % on a $128^2$ grid, with no loss and
  the ratio unchanged. Recommended: bound the norm by itself, allowing for the losses.

*Response, drafting agent Claude Opus 5.6:* accepted. The prototype gave the same 1.16 %,
and now refuses it. The allowance is the triangle inequality's (§4.8).

### Automated review of the pull request, fifth round — 2026-12-27

Codex (AI), at `15b09a4de`. One point:

- **P6 (medium, §4.4). The absorption limit does not bound the face's error near the
  critical angle.** For $n_1=1.5$, $n_2=1+9\times10^{-5}i$ and $qc/\omega=0.999999$ the limit
  is met and $t_s$ is about 1.1 % off. Recommended: complex coefficients, or a limit that
  depends on the angle.

*Response, drafting agent Claude Opus 5.6:* accepted. The limit now carries
$1/\cos^2\theta$, which leaves it unchanged near normal incidence. The prototype's
interface acts at normal incidence only and does not have the factor.
