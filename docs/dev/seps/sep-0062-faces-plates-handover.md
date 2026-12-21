# SEP 62 — Faces, linear plates and hand-over between stages

| | |
|---|---|
| **SEP** | 62 |
| **Title** | Faces, linear plates and hand-over between stages |
| **Author** | Chris Brahms |
| **Drafting agent** | Claude Opus 5.5 (2026-12-18) |
| **Status** | Draft |
| **Review status** | Not reviewed |
| **Reviewers** | — |
| **Type** | Feature |
| **Created** | 2026-12-18 |
| **Resolution** | — |
| **Requires** | [SEP 8](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0008-quadratic-crystal-optics.md) (the crystal route: branch amplitudes, field maps, the branch solver); [SEP 31](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0031-simulation-coupling.md) (field planes, `transport`, `couple`, input ports); [SEP 34](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0034-medium-flux.md) (the axial-admittance flux measure) |
| **Supersedes** | — |
| **Superseded-by** | — |
| **Implementation** | — |
| **Manual pages** | — |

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
in one piece.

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
| Free-space plate run → crystal | Input port with a face | Cartesian (a radial run needs Q11) |
| Crystal → fibre | Exit, `transport`, `couple` | Cartesian |

**In scope.**

- Bare plane faces, single pass, between an isotropic outside medium and an isotropic
  medium or a crystal, under the declared models `"reflectionless"` and `"fresnel"`.
- Oblique incidence on line and Cartesian grids. Normal incidence only on radial grids,
  and on SEP 8's plane-wave grid, which serves tests and analytic comparison. Untilted
  plates on radial grids, by the azimuthal approximation of §4.7 with a computed error
  estimate.
- A crystal launch from outside, a sampled crystal launch, and the crystal run's exit as
  a field plane outside.
- A linear plate element, isotropic or birefringent, tilted.
- Line-grid planes in `transport` for the elements of §5.5.
- The crystal route's input port, and a crystal run that starts from a field plane.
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
- An exact rotation of a field plane onto a tilted beam's own axis, and a
  radial-to-Cartesian regrid (Q11).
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

The branch solver (`src/solprop/crystal/branches.py`) ranks the four roots of
Berreman's matrix $K$ by flux, keeps the real parts of the two backward roots, and builds
the forward pair by a Ritz step on the forward invariant subspace, the range of
$(K-b_0)(K-b_1)$ with $b_{0,1}$ the backward roots, orthonormalised in the flux form by a
Cholesky step. The table `ForwardBranches` holds $k_{z,j}$, $\mathbf e_j$ and
$\mathbf h_j$ of the forward pair. The backward eigenvectors are not formed.

**Coupling** ([SEP 31](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0031-simulation-coupling.md),
[coupling simulations](../../guide/workflows/coupling.md)). A `FieldPlane`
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

**The flux measure** ([energy and flux in a medium](../../guide/free-space/flux.md),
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
  by Phases 1 to 4, apart from the radial-to-Cartesian regrid of its fourth piece (Q11).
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
needs from the crystal route is proposed here.

### 4. Theory

Equations are in SI units and in the optics convention of
[conventions §2](../conventions.md): plane waves $e^{i(\mathbf k\cdot\mathbf r-\omega t)}$,
and $\mathbf q=(k_x,k_y)$ is the physical transverse wavevector, as in SEP 8 §4.0. Two
bookkeeping rules of conventions §2 apply where a quantity reaches stored arrays, and
they are restated where they bite: the kernel and `SpatialState` hold the internal
(conjugate) temporal spectrum, and the stored transverse axis is
$\mathbf k^{(s)}=-\mathbf q$. A `FieldPlane` holds the optics-convention spectrum.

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
crystal index would make some entrance columns evanescent inside; that case is refused
(§5.6).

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
vector flux above, which is exact. Every face report gives both readings, and what a
plane's energy statistic should report is Q9.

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
grows without bound where a Fresnel face would transmit little. The share of flux in
columns with $\eta'$ below a stated fraction of $n_a$ is reported, and above a stated
budget the exit is refused (V18).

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
overlap and its inverse per sample. The 4×4 systems above remain the independent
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
outside medium's vector flux. What crosses is then the request under a reflectionless face, and
the request less the reflected energy under a Fresnel face. Both are reported per member.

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
The polarisation is carried with it, since $R^{T}$ maps the beam's transverse axes onto
the plane wave's. With the sign of conventions §2, a positive tilt $\theta_x$ puts the
content at physical $q_x>0$, which is stored at $k_x^{(s)}<0$. The alternatives are
compared in §6.4, measured in V21 and decided in Q10.

**Where the energy applies (decided).** The author decided on 2026-12-18 that an energy
request on an outside launch applies before the face, measured in the outside medium,
because that is what an energy meter in front of the crystal reads. A launch inside the
crystal, SEP 8's present launch, keeps its request in the crystal's flux. A peak-power or
average-power request, when #1028 adds it, follows the same rule: it is turned into an
energy in the outside medium before the face. The realised energy inside, after the
face, is part of the realised launch (§4.8).

**Sampled launches.** A sampled launch is used as given and never rescaled. It is one of:

- a `FieldPlane` in the outside medium, on a line or Cartesian grid, taken through the
  crystal's input port and its declared entrance face (§5.3);
- branch amplitudes per column and bin inside the crystal, in SEP 8's equal-flux
  normalisation and basis, with the recorded identifier of its gauge (SEP 8 §6.3);
- laboratory $(E_x,E_y)$ per column and bin inside the crystal, projected by SEP 8's
  2×2 inverse of the transverse rows of $F_E$.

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
the optics convention with the spectrum helpers, which also move the phase origin to the
window centre (conventions §2).

Columns with $|\mathbf q|>n_a\omega/c$ are totally reflected. They have no equal-flux
outside basis (§4.2) and need no face solve under either model: their whole energy
$\tfrac{\varepsilon_0c}{2}|a|^2$ is removed from the plane and reported per bin as the
exit's internal-reflection loss. Under the Fresnel model the reflected energy
$|a|^2-|\tau|^2$ of every propagating column is reported too; near the critical angle a
column carries most of its energy into the reflection.

**What the plane carries.** The crystal route removes $\beta_1\omega z$ (SEP 8 §4.8), so
the exit plane's `PlaneReference.delay` is the frame's group delay over the crystal,
calibrated; on an envelope grid the reference phase is calibrated as the run's frame
states it. `PlaneGeometry` takes the crystal's laboratory axes, with the exit face at the
run's last position. The plane's medium is the outside `SpatialMedium`, and its metric is
resolved there by SEP 34's `SpatialFlux`. Its provenance records the run's configuration
hash, the exit's face and its report.

This re-admits what SEP 8 refused because it needs an exit: the far-field and aperture
spectra of the field outside. They are read from the exit plane through `FreeSpace` and
`Aperture` in `transport`, not as statistics of the crystal run (§5.4).

#### 4.7 A linear plate per plane wave

**Geometry.** A plate of thickness $d$ lies between two identical isotropic media of
index $n_a$. In the frame $(x,y,z)$ of the plane that meets it, the beam frame, the
plate's normal $\hat{\mathbf n}$ is turned from $\hat z$ by the tilt angle $\alpha$
about a tilt axis in the transverse plane. The plate is a crystal with its own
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
$T_{\rm in}$ (2×2), propagated by ${\rm diag}(e^{iK_{z,j}d})$, carried out by the exit
map $T_{\rm out}$, and compared with the outside medium that the plate replaces, whose
phase over the same path is $e^{iK_z^ad}$ with $K_z^a=\hat{\mathbf n}\cdot\mathbf K$.
Between identical media the outgoing wave has the incident $\mathbf k$, so the field with
the plate is a fixed 2×2 multiple of the field without it, everywhere downstream:

$$
J(\omega,\mathbf k)=P^{-1}\,T_{\rm out}\,{\rm diag}\!\left(e^{iK_{z,j}d}\right)T_{\rm in}\,P\;
e^{-iK_z^ad} .
$$

$P$ is the 2×2 map from the stored beam-frame components $(E_x,E_y)$ of that plane
wave, through its full vector (§4.2), to its s/p amplitudes relative to
$\hat{\mathbf n}$. Because the media on the two sides are the same, the equal-flux
factors of the two faces cancel, and $P$ may act on full field amplitudes. The two faces
see the same outside medium and the same $\mathbf Q$, so they share one overlap $C$
(§4.4): $T_{\rm in}=C^{-1}$ and $T_{\rm out}=T_{\rm in}^\dagger$ under Fresnel faces,
$U_C^\dagger$ and $U_C$ under reflectionless ones. In the beam
frame the plate is therefore diagonal in $(\omega,\kappa_x,\kappa_y)$, a Jones matrix per
column and bin, exact for an infinitely wide plate in a single pass. On stored arrays
$J$ is evaluated at the physical $\boldsymbol\kappa=-\mathbf k^{(s)}$ and applied to the
internal spectrum as its elementwise complex conjugate, not its conjugate transpose: the
rule of `solprop.optics.stored_factor`, which applies it to a scalar factor of $\omega$
alone.

**An isotropic plate.** With an isotropic plate of index $n$ and reflectionless faces, $J$ is
the scalar

$$
J=\exp\!\Big[i\,\tfrac{\omega}{c}\,d\Big(\sqrt{n^2-n_a^2\sin^2\Theta}-n_a\cos\Theta\Big)\Big],
\qquad \cos\Theta=\hat{\mathbf n}\cdot\hat{\mathbf k},
$$

the phase of the effective thickness along each plane wave's own internal direction.
With Fresnel faces it gains the product of the two faces' s or p transmissions in the
plate's s/p basis, and is no longer a scalar off normal incidence.

**What emerges.** Nothing is put in by hand:

- the delay of each eigenpolarisation relative to the replaced outside path,
  $\partial_\omega\arg J$; untilted, $d\,(n_{g,j}-n_{g,a})/c$ with $n_g$ the group indices;
- the effective thickness of a tilted plate, through $K_{z,j}(\omega,\mathbf Q)$ at the
  central $|\mathbf Q|=n_a(\omega/c)\sin\alpha$;
- the lateral displacement, $-\partial_{\boldsymbol\kappa}\arg J$ at the beam's centre.
  For the isotropic plate above, differentiating the phase with respect to the angle at
  $\Theta=\alpha$ and using $n_a\sin\alpha=n\sin\beta$ gives the displacement
  $d\sin(\alpha-\beta)/\cos\beta$ normal to the beam, in the plane of incidence (V9);
- the walk-off of an extraordinary or biaxial branch, through
  $\partial K_{z,j}/\partial\mathbf Q$ (SEP 8 §4.7);
- polarisation mixing, where the plate's eigenpolarisations are not the beam's axes;
- under Fresnel faces, the transmission of each polarisation at its angle.

**The affine phase.** For a millimetre plate $\arg J$ at the reference frequency is of
order $10^3$ rad, and its frequency derivative a delay of picoseconds, which would move
the pulse out of its window. As `FreeSpace`'s frame term and `SpectralTransfer`'s
calibration do, the plate removes from the whole field the affine phase
$\phi_0+\omega\tau_0$ of a declared reference (an eigenpolarisation at the central column,
or a stated group delay) and adds it to the plane's `PlaneReference`, so that
`FieldPlane.absolute` stays exact. The differential delay between the polarisations stays
in the field.

**The lateral displacement.** The part of $\arg J$ linear in $\boldsymbol\kappa$ is a
transverse shift of the beam, $d\sin(\alpha-\beta)/\cos\beta$ for an isotropic plate:
0.19 mm for a 1 mm plate of index 1.5 in air at 30°. Held in the field it moves the beam
across the window; held in the plane's `PlaneGeometry.origin` it keeps the beam centred
and records where it is. Which is the default is Q3.

**Conditioning near an optic axis.** Where $\mathbf K$ lies near an optic axis of the
plate, the two forward roots nearly coincide and the individual branch vectors are
ill-defined, while $J$ is not: it depends only on the forward invariant subspace and on
the restriction of $K$ to it. The recommended form computes $J$ without branch vectors.
Take the $G$-orthonormal basis $W$ of the forward subspace that SEP 8's Ritz step forms
before its final diagonalisation, form the 2×2 restriction $K_W$, and use

$$
J=P^{-1}\,\mathcal T_{\rm out}(W)\,e^{iK_Wd}\,\mathcal T_{\rm in}(W)\,P\;e^{-iK_z^ad},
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
of the pulse, about $4\times10^{-3}$ at $n=1.66$. For an isotropic plate its phase
exceeds the main pulse's by $2K_zd$ per plane wave, so its delay is $\partial_\omega(2K_zd)$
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

A plate on a radial grid uses each eigenpolarisation's own phase averaged over the
azimuth, which a radial state represents exactly:

$$
J_{\rm rad}(\omega,|\boldsymbol\kappa|)=R(\psi)\,
{\rm diag}\!\left(e^{i\bar\phi_e(\omega,|\boldsymbol\kappa|)},\,e^{i\phi_o(\omega,|\boldsymbol\kappa|)}\right)R(\psi)^{\rm T},
\qquad
\bar\phi_j(\omega,|\boldsymbol\kappa|)=\frac{1}{2\pi}\int_0^{2\pi} d\varphi\;
d\,\big[K_{z,j}(\omega,\boldsymbol\kappa)-K_z^a(\omega,\boldsymbol\kappa)\big],
$$

with $R(\psi)$ the rotation from the plate's transverse eigen-axes to the beam's $x$, $y$
(for an oblique optic axis, the axes of the eigenpolarisations at $\boldsymbol\kappa=0$),
and Fresnel transmissions, when declared, averaged the same way. At
$\boldsymbol\kappa=0$ it is exact at every frequency: the retardance (chromatic and
multi-order included), the polarisation conversion of a waveplate at any angle $\psi$,
and the group delay of each polarisation. A scalar input becomes a two-component state
where the plate creates a $y$ component, as `PolarisationTransform` does. What it drops
is the $\varphi$-dependent remainder: the astigmatism between e and o, the walk-off, and
the off-axis turning of the eigenpolarisations. The element estimates each from the
plane's own occupied spectrum and reports them: the walk-off displacement over the beam
radius, and the rms relative field error itself, as the spectrally weighted distance
between $J_{\rm rad}$ and the exact per-plane-wave $J$ on each ring, sampled in $\varphi$.
The distance holds all three terms; a bound from the dropped phases and the walk-off alone
would miss the turning of the eigenpolarisations, which is the whole error of a plate with
its optic axis along the beam (both phases independent of $\varphi$, no walk-off, but
eigenpolarisations radial and azimuthal off the axis). It warns above a stated level (Q12). A tilted plate on a
radial grid is refused: its common displacement alone moves the beam off the axis.

Sizes, computed for this draft (Part III) for untilted plates at 800 nm with Gaussian
beams of 1 to 2.5 mm radius and 0.2 to 3 mm thickness of MgF₂, quartz and calcite:
with the optic axis in the plate's plane, the usual compensator or waveplate cut, there
is no walk-off and the rms field error of the approximation is at most $2.5\times10^{-5}$
(calcite, 3 mm, 1 mm radius) and $2.4\times10^{-6}$ for quartz and MgF₂, independent of
$\psi$; with the optic axis at 45° to the beam the error is the walk-off, from
$2\times10^{-3}$ of the beam radius for 0.2 mm of quartz to 0.3 for 3 mm of calcite at
1 mm radius. What remains for the in-plane axis is the $\cos2\varphi$ astigmatism: the
azimuthal means of the two polarisations' curvatures differ only at second order in
$n_e-n_o$, so giving the extraordinary wave the ordinary wave's increment in
$|\boldsymbol\kappa|$ changes the error by less than its quoted digits. Dropping all
$|\boldsymbol\kappa|$ dependence
(the plate's $J$ at $\boldsymbol\kappa=0$ alone) raises it to $2\times10^{-4}$, the plate's
extra diffraction, which the approximation keeps exactly.


#### 4.8 Hand-over between stages

A receiving run needs four things from a plane.

- **The basis**: what the columns are, in the plane's kind, units and medium (SEP 31
  §4.1). An exit plane is an ordinary Cartesian or line plane in the outside medium, so it
  enters the existing `transport` and `couple`.
- **The frame**: the plane's laboratory axes. A receiving crystal's
  `CrystalOrientation` is stated relative to the plane's axes, which become the crystal's
  laboratory frame. This fixes the sign of $d_{\rm eff}$ across stages: a second crystal
  turned by π about $z$ is a different orientation, and in a walk-off-compensating pair it
  back-converts the harmonic, as #1018 records from a run on SEP 8's branch.
- **The time origin**: the plane's `PlaneReference`. A receiving crystal run takes the
  plane's delay as its time origin and measures its own frame from there. How the
  receiving frame's velocity and origin relate to the sender's is Q2.
- **The face**: the plane's medium is the receiving face's outside medium, and its
  provenance does not already record a face into the receiving medium. A face is applied
  once.

**The identity key.** SEP 8's configuration hash holds the requested launch. With faces
and sampled launches the realised launch differs from the request: a face's model
changes what enters, and a sampled launch has no request at all. The key gains the
realised launch's record: the face, its model and outside medium; the requested
quantities; and, for a sampled launch, the source plane's provenance (configuration hash,
plane index, history) and a digest of its samples. The form of the digest is a choice of
§6.6.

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
  transverse axes. The beam's energy is measured in the outside medium before the face
  (§4.5), and its waist is its own, normal to its axis. On a line grid only
  $\theta_y=0$ is admitted.
- `entrance`: the run's entrance `Face`. Every external member crosses it. A run without
  `entrance` refuses external members, and takes SEP 8's inside members as today. Inside
  members (`CrystalLaunch.branch`, `fields`, `sampled`) may be combined with external ones
  in a run with an entrance; they do not cross the face, and the run's record says so per
  member.
- The realised launch is reported per member: the energy before the face, the
  transmitted and reflected energies, and each branch's internal direction at the carrier.

#### 5.3 Sampled launches and the input port

```text
port = simulation.input_port()                 # a crystal port: outside medium, face, frame
launch = couple(plane, port, model="crystal")  # the port's face applied here
second = simulation.with_input(launch)

CrystalLaunch.sampled(branches=a, convention="optics", gauge=rule)   # inside, as given
CrystalLaunch.sampled(fields=e_xy, convention="optics")              # inside, projected
```

- `Simulation.input_port()` is admitted on the crystal route. It returns an `InputPort`
  for the crystal: the temporal lattice, the transverse grid, the outside medium and face
  of the entrance, and the crystal's laboratory frame. A crystal run built without an
  `entrance` has a port that takes inside arrays only.
- `couple(plane, port, model="crystal")` takes a line or Cartesian plane in the port's
  outside medium, on the port's temporal lattice and transverse grid, applies the port's
  face, and returns a `CouplingLaunch` bound to the port. A plane on another grid is first
  moved with the existing remapping tools or is refused.
- `Simulation.with_input(launch)` starts the run from it, never rescaled.
- `CrystalLaunch.sampled(...)` takes arrays inside the crystal, as SEP 8's equal-flux
  branch amplitudes with their gauge identifier, or as laboratory fields; the convention
  is stated.
- `Simulation.runner` is admitted, passing the run's options as the route requires.

#### 5.4 The exit

```text
plane = field_plane(output, exit=Face(SpatialMedium(air), "reflectionless"))
plane.provenance.history      # (..., "exit: reflectionless into air; TIR 2.1e-9 J; ...")
far = transport(plane, [FreeSpace(0.5, SpatialMedium(air), output=far_grid,
                                  output_method="fresnel")])
```

- `field_plane(output, plane=None, *, z=None, exit=...)` on a crystal file returns a line
  or Cartesian plane in the exit face's outside medium. `exit` is required on a crystal
  file; there is no default face. On the plane-wave grid the exit returns a plane-wave
  record for tests, not a `FieldPlane`, and only at normal incidence.
- The exit report is returned with the plane and recorded in its provenance: the energy
  in the crystal, the transmitted and reflected energies per bin, the energy of totally
  reflected columns per bin, the vector and scalar flux readings (Q9), the grazing share
  (V18) and the round-trip delay against the pulse.

#### 5.5 Transport

- `PlanarInterface(first, second, model=...)`: `"fresnel"` applies the exact oblique s/p
  coefficients per column on a Cartesian or line plane, `"reflectionless"` the equal-flux
  transfer. How the existing behaviour is kept is Q5; it is unchanged to rounding at
  normal incidence either way.
- `LinearPlate(medium, thickness, *, orientation=None, tilt=(axis, angle), outside, face,
  reference=...)`: a plate of a `CrystalMedium` with its `CrystalOrientation` in the
  plate frame, or of an isotropic `SpatialMedium`; `thickness` in m; `tilt` an axis in the
  plane's transverse frame and an angle in rad; `outside` the plane's medium; `face` a
  `FaceModel`; `reference` the eigenpolarisation or group delay whose affine phase moves
  into the plane's reference (§4.7). Its report gives the group delay and transmission of
  each eigenpolarisation at the carrier and the central column, the displacement, the
  round-trip delay against the pulse, and the face losses.
- Line-grid planes are admitted by `FreeSpace`, `Aperture` (a slit or a half-plane),
  `ThinLens` (cylindrical, focusing in $x$), `Mirror` (its s axis along $y$),
  `PolarisationTransform`, `SpectralTransfer`, `PlanarInterface` and `LinearPlate`, in J/m
  per unit width as a line run measures energy. `TransmissionMask` and `Alignment` refuse
  a line plane by name.


#### 5.6 Refusals

Each with an error that names it:

- an oblique face on a radial grid (the normal-incidence coefficient stays, with its
  error reported), and a tilted plate on a radial grid (§4.7);
- external tilts with $\sin^2\theta_x+\sin^2\theta_y\ge1$ (§5.2);
- an external angle, or a sampled plane off normal incidence, on the plane-wave grid;
- a line plane into a guide's port (`couple` into a modal, radial or Cartesian port);
- a plate tilt, or an external angle, that takes a line plane out of its $x$–$z$ plane;
- a face applied twice: a plane not in the face's outside medium, or one whose provenance
  records a face into the receiving medium;
- `exit` missing on a crystal file;
- a lossy outside medium, or one that varies along $z$;
- an entrance column that is evanescent inside;
- a grazing share of a reflectionless exit above its budget (V18).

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
and `cut` its `CrystalOrientation` in the plate frame. A line grid for a scan of the
tilt; a Cartesian grid for the final check.

**Crystal → fibre.** A Cartesian crystal run; the exit into air; `transport` through a
lens; `couple` into a capillary's modal port, as SEP 31 does.

### 6. Implementation strategies

#### 6.1 Layers

- **Physics** (P, `docs/dev/architecture.md` §3). The s/p frame and the equal-flux maps of
  an isotropic medium, the overlap $C$ and the Fresnel and reflectionless face maps built from
  it, and the plate transfer $J$: a new module beside
  `solprop.crystal.branches`, written on arrays of samples, with no grid. `Face` and
  `FaceModel` beside it.
- **Translation** (T). The outside launch: each member built in its frame, mapped on the
  grid's columns, carried through the face, written into the branch amplitudes
  (`translate/crystal_launch.py`); the sampled launch; the crystal input port.
- **Processing.** The exit: `field_plane` with `exit` on a crystal file.
- **Coupling.** `PlanarInterface`'s oblique models, `LinearPlate`, line planes in
  `SpatialState` and the admitted elements, the crystal port in `couple`.
- **Driver.** `input_port`, `with_input` and `runner` admitted on the crystal route.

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

Option A is recommended. Option B is kept only as the test reference of V5, built in the
test from the eigensolver's full basis. Forming the backward pair in the package is out
of scope (§4.9); a multiple-reflection model would bring it in.

#### 6.4 The tilted beam on the face

- **Option A (recommended).** Each member's angular spectrum in its own frame, evaluated
  at the rotated wavevector of every laboratory column and multiplied by the Jacobian
  $k'_z/k_z^a$ (§4.5): exact per plane wave; in closed form for a Gaussian, by an
  interpolated transform for a super-Gaussian.
- **Option B.** SEP 8's paraxial tilt screen on a waist stretched to the footprint.
  Simpler; it agrees with A to the screen's own order in the tilt and fails at large
  angles.

Q10 decides, after V21 has measured both against an exact angular spectrum at the angles
of the use cases (a few degrees) and at Brewster's angle.

#### 6.5 The kernel contract

Expected unchanged. Faces act at the ends of a run: the launch's translation writes the
starting state, which the kernel takes as an array already, and the exit is read on the
host from the saved state. The crystal input port starts a run from a supplied state,
which translation already builds. Phase 4 confirms this against the frozen tables of
`tests/backends/test_driver.py`. If a start from a plane needs a new field of the run
request, that phase adds it with its release note.

#### 6.6 The identity key

- **Option A (recommended).** The configuration hash holds the realised launch's record
  (§4.8), and for a sampled launch the provenance of its plane and a digest of its
  samples quantised as `basis_identity` quantises its tables (`coupling/plane.py`), so
  that a key does not change with the last bit of a linear-algebra library.
- **Option B.** An exact digest of the bytes, which changes across machines for the same
  physics.
- **Option C.** The provenance alone, which misses a plane edited in memory.

#### 6.7 Low-level access

The face and plate functions are public in the physics module and act on arrays, so
that a caller driving the crystal route below `Simulation` can apply them to its own
tables.

#### 6.8 Cost in time and memory

A face costs one 2×2 overlap $C$ per sample, a 2×4 by 4×4 by 4×2 product, and its 2×2
inverse (Fresnel) or 2×2 singular-value decomposition (reflectionless); it needs the forward
branch vectors, which a crystal run already holds from construction. A plate costs one
branch solve of SEP 8's kind and one overlap per sample. Each is made once per run or per
element, in chunks of samples, never per step. Memory is one chunk of 4×4 matrices; no
state-sized array is held beyond the input and output planes.

The branch solve dominates. In the measurements of Part III, per $10^5$ samples, SEP 8's
forward branch solve took 0.76 s, 7.6 µs per sample, on a laptop CPU in NumPy, where a
batched 4×4 solve took 0.03 s and a batched 4×4 eigendecomposition 0.41 s; the 2×2
overlap is cheaper than the 4×4 solve. A Cartesian grid of $256^2$ columns and 2000 bins
has about $1.3\times10^8$ samples, so a plate's branch solve on every sample would take
about 17 min per application of the plate. That is too slow for a scan of the tilt. Two
reductions are proposed for Phase 3, which measures them:

- solve only the occupied columns: a content mask from the incoming plane's spectrum,
  with the share of its energy in the columns left out reported;
- for a uniaxial plate, the closed-form roots and branch vectors in place of the general
  solve.

#### 6.9 Expected size

Estimates, to compare at Final, in `poe size`'s lines of source, docstrings and tests.
They are rough: nothing has been prototyped inside the package.

| Phase | Source | Docstrings | Tests |
|---|---|---|---|
| 1. Face overlap, crystal entrance, outside launch, identity key | 1200 | 500 | 1400 |
| 2. Exit, oblique isotropic interface, line-grid transport | 1150 | 500 | 1300 |
| 3. Linear plate | 600 | 250 | 700 |
| 4. Hand-over into a crystal | 600 | 250 | 700 |
| 5. Native parity | 100 | 50 | 300 |
| **Total** | **3650** | **1550** | **4400** |

Phase 6 adds about 900 lines of manual pages and three gallery examples of about 200
lines each.

#### 6.10 Dependencies

None.

### 7. Verification and validation

| | Check | Quantity | What sets the tolerance |
|---|---|---|---|
| V1 | Reflectionless face, isotropic | Vector flux per column equal on both sides, s and p, at every angle below grazing; at normal incidence the field factor $\sqrt{n/n'}$ | Rounding |
| V2 | Snell's law per branch | The internal wave normal of each branch at a given external angle against $n_a\sin\theta_a=n_j(\theta_j)\sin\theta_j$, solved independently by root-finding in $\theta_j$ with the wave-normal index: for a uniaxial crystal $1/n_e(\vartheta)^2=\cos^2\vartheta/n_o^2+\sin^2\vartheta/n_e^2$, $\vartheta$ the angle from the optic axis [6, eq. (2.3.8)], and $n_o$ for the o branch; for one biaxial case the two roots of SEP 8 §4.2's eigenproblem $Q\boldsymbol\varepsilon^{-1}Q\hat{\mathbf D}=n^{-2}\hat{\mathbf D}$ along each trial direction, Fresnel's wave-normal relation, as in [7] | Rounding of the branch solver; the root-finder's tolerance |
| V3 | Fresnel, isotropic limit | $r_s,t_s,r_p,t_p$ against [2] at every angle to grazing; $r_p=0$ at Brewster's angle; $R+T=1$ | Rounding |
| V4 | Fresnel, flux balance | At the entrance $|b|^2=|a|^2+|\rho|^2$ per column with $\rho=L_-^aV_+a$; at the exit $|\tau|^2\le|a|^2$ and $T_{\rm out}=T_{\rm in}^\dagger$; the reflectionless factors inverse to each other; uniaxial and biaxial, off the principal planes | Rounding and the condition number of $C$ |
| V5 | Fresnel against an independent solve | Tangential $E$ and $H$ continuity of the solution, and $a$, $\rho$ and $\tau$ against the 4×4 systems of §4.4 built in the test from the eigensolver's full basis, backward pair included; the exit's reported reflection $|a|^2-|\tau|^2$ against that reference's $|a_-|^2$ | The condition number of each solve |
| V6 | $E_z$ through the face | A uniaxial crystal with its optic axis along the laboratory $y$, so that a p wave in the $x$–$z$ plane is ordinary at every angle, and whose only tensor element is $d_{zzz}$ (SEP 8 §4.11's $d$, with $P=2\varepsilon_0dE^2$ for a scalar response): a p-polarised fundamental at an external angle; the second harmonic against SEP 8 §4.11's undepleted coupling $\partial_za_2=i\tfrac{\omega_2}{2c}d_{zzz}\,e^{(2)}_z(e^{(1)}_z)^2a_1^2e^{-i\Delta kz}$ with $|e^{(r)}_z|=\sin\theta_r/\sqrt{n_r\cos\theta_r}$ and $\Delta k=k_{z,2}-2k_{z,1}$, times the face's transmission. $|a_2|^2$ is compared, since the sign of $e_z$ is the branch solver's gauge, not the closed form's. The χ⁽²⁾ term runs only through $E_z$ | The undepleted-pump order estimate and the beam's angular spread |
| V7 | Exit, total reflection | Columns beyond $n_a\omega/c$: zero transmitted flux; all their energy reported | Exact |
| V8 | Plate, untilted | $\arg J$ per bin against $d\,(K_{z,j}-K_z^a)$ from the index models; the differential group delay of o and e against $d\,\Delta n_g/c$; where the plate's eigenpolarisations are not the beam's axes, the eigenvalues of $J$ against $e^{i(K_{z,j}-K_z^a)d}$ | Rounding; the index model's derivative for the delay |
| V9 | Plate, tilted | The isotropic $J$ of §4.7 per column; the displacement $d\sin(\alpha-\beta)/\cos\beta$; the e branch's walk-off against SEP 8 §4.7 | Rounding; the centroid's window error |
| V10 | Plate against a crystal run with χ⁽²⁾ = 0 | The field after an untilted birefringent plate against a crystal run of the same medium and length launched and read through reflectionless faces | The run's step tolerance |
| V11 | A split run equals one run | Crystal → exit → entrance → crystal with reflectionless faces, one medium and orientation, against one run of the summed length | The run's step tolerance; rounding at the faces, which cancel. Needs the content well inside the outside acceptance cone, or the total reflection at the exit breaks the equality, and Q2 settled first |
| V12 | Exit to a far field | A noncollinear sum-frequency run: the direction of the sum frequency after `FreeSpace` against $\mathbf q_3=\mathbf q_1+\mathbf q_2$ refracted at the exit | As SEP 8's V-N8 |
| V13 | Crystal → fibre | A Gaussian from a crystal run with a zero tensor, through the exit, a lens and `couple`, into a capillary's fundamental mode: the coupled energy against the overlap of the coupling chapter's Gaussian-into-capillary example | Quadrature |
| V14 | Identity key | A changed face, model, outside medium or realised array changes the hash; the same physics recomputed does not (Phase 1). A launch from a sampled plane records the plane's provenance and digest, and a changed plane changes the hash (Phase 4) | Exact |
| V15 | No double application | A plane already through a face into the receiving medium is refused; a face given a plane in another medium is refused | Exact |
| V16 | `PlanarInterface` at normal incidence | The existing tests and outputs unchanged | Rounding |
| V17 | Backend parity | A launch through a face and a run from a sampled plane on `numpy_ref` and native | The crystal route's parity budget |
| V18 | Reflectionless exit near grazing | The reported grazing share for a beam with content near the critical angle; the refusal above the budget | Exact |
| V19 | Line planes in `transport` | Each admitted element on a line plane against the same element on a Cartesian plane uniform in $y$ | Rounding; the Cartesian window in $y$ |
| V20 | Refusals | Each refusal of §5.6, in the phase that introduces it | Fires; does not fire inside the limit |
| V21 | The tilted beam on the face (Q10) | A Gaussian at an external angle built in its own frame (§6.4, option A) and by the paraxial tilt screen (option B), each against an exact angular spectrum of the tilted beam computed independently in the test, at the use-case angles (a few degrees) and at Brewster's angle; the energy and centroid of each; positive $\theta_x$ puts the content at stored $k_x^{(s)}<0$ (conventions §2) | Rounding for option A; for option B the measured error, which sets the largest angle Q10 admits |
| V22 | A plate on a radial grid | The azimuthal approximation of §4.7 against the exact plate on a Cartesian grid, for a waveplate cut at $\psi=0$ and 45° and an oblique-axis plate; the reported estimate against the measured field error; the warning | Rounding of the Cartesian reference; the estimate bounds the measured error |
| V23 | A waveplate against its closed form | A uniaxial plate cut with its optic axis in its plane, of a thickness that makes it a half-wave and, separately, a quarter-wave plate at a design wavelength, zero-order and multi-order. **Rotation:** the axis at $\psi$ from 0 to 90° in steps of 15° from the beam's $x$; a linearly polarised input along $x$; at normal incidence the output Jones vector per frequency against $R(\psi)\,{\rm diag}(e^{i\Gamma/2},e^{-i\Gamma/2})\,R(\psi)^{\rm T}$, times the common phase, with $\Gamma(\omega)=(\omega/c)\,d\,(n_e-n_o)$ from the index models; the Stokes parameters, the transmission through a crossed analyser, $\sin^2 2\psi\,\sin^2(\Gamma/2)$, and the rotation by $2\psi$ of a half-wave plate at the design wavelength. **Incidence:** the plate tilted by $\alpha$ from 0 to 40° in steps of 10°, about the axis normal to its optic axis (plane of incidence containing the axis) and about the optic axis itself (plane of incidence normal to it); with reflectionless faces the retardance against $\Gamma=(\omega/c)\,d\,\big[(n_e/n_o)\sqrt{n_o^2-n_a^2\sin^2\alpha}-\sqrt{n_o^2-n_a^2\sin^2\alpha}\,\big]$ and $\Gamma=(\omega/c)\,d\,\big[\sqrt{n_e^2-n_a^2\sin^2\alpha}-\sqrt{n_o^2-n_a^2\sin^2\alpha}\,\big]$ respectively, from the uniaxial dispersion relation; with Fresnel faces the s and p amplitudes also against the products of the two faces' transmissions, s and p being then the eigenpolarisations, from tangential $E$ and $H$ continuity with each eigenwave's own admittance: with the plane of incidence normal to the optic axis both are the isotropic ones for $n_e$ (s) and $n_o$ (p); with the plane of incidence containing the axis, the extraordinary p wave's is $H_t/E_t=\varepsilon_0\omega\,\varepsilon_t/K_{z,e}$, with $\varepsilon_t=n_e^2$ the relative permittivity along the tangential axis in the plane of incidence, not the isotropic substitution of $n_e$ (for $n_o=1.66$, $n_e=1.55$ at 40° in air the two-face power transmission is 0.96859, against 0.96532 from the substitution). On the plane-wave grid, on a Cartesian grid at the beam's centre and, for the rotations, on a radial grid | Rounding on the plane-wave grid; on the spatial grids, the beam's divergence through the angular dependence of $\Gamma$, estimated from the same closed forms |
| V24 | A translating-wedge interferometer | The device of [8] built from plates: a plate $A$ with its optic axis along $y$, a variable plate $B$ along $x$, a plate $C$ with its axis along the beam whose thickness falls as $B$'s rises, and a polariser, with the input polarised at 45°. Over a scan of $d_B$ through $d_A$: the delay between the two replicas against $\tau=(d_A-d_B)\,\delta_{eo}$, their phase difference against $\Delta\phi=\omega_0(\delta_{gpo}-\delta_{gpe})\,\Delta d_B$ [8], and the constant arrival time of the replica that $C$ holds fixed; the group delays and phase velocities from the index models. On the plane-wave grid, a Cartesian grid and, through the approximation of §4.7, a radial grid | Rounding on the plane-wave grid; on the spatial grids the divergence estimate of V23, and on the radial grid the reported estimate of §4.7 |

No test runs a full-length propagation. V10 to V13 use short crystals and few steps.

### 8. Documentation

- A new manual page, "Faces and plates": the two face models and when each is the
  better one (bare or coated faces); launching a crystal from outside; the exit; the plate
  element and its bookkeeping (the delay moved into the reference, the displacement);
  what a single pass leaves out; the vector and scalar flux readings.
- The crystals page (on SEP 8's branch, `docs/guide/free-space/crystals.md`): the outside
  launch, the sampled launch, the input port and the exit.
- [Coupling simulations](../../guide/workflows/coupling.md): line planes in `transport`,
  the crystal port, the oblique `PlanarInterface`, the plate.
- [Energy and flux in a medium](../../guide/free-space/flux.md): the p-wave difference of
  §4.2, with its size at a given tilt.
- Docstrings on every public name.
- Three gallery examples: crossed-beam SHG FROG on a line grid; a two-stage NOPA with a
  compensation plate; a translating-wedge interferometer's delay scan (V24).

### 9. Compatibility and impact

- **Additive.** SEP 8's inside launches are unchanged. `PlanarInterface` is unchanged in
  its existing calls (Q5).
- **Output schema.** A crystal file records its entrance face and the realised launch;
  an exit plane's provenance records the exit and its report.
- **Identity.** The configuration hash of a crystal run gains the realised launch, so a
  hash changes across versions, as the project's hashes may.
- **Kernel contract.** Expected unchanged (§6.5).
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

### 11. Phases

1. **The face solve and the launch from outside** (`numpy_ref`). The face physics module:
   the overlap $C$ (§6.3), the Fresnel transmission and its polar factor, both models at
   the crystal entrance; `Face`; `CrystalLaunch.external`, with the member built in its
   own frame; the energy before the face; the sampled inside launches; the identity key.
   Verifies V1, V2, V4 to V6 at the entrance, V14 for the realised launch, V21, and V20
   for its refusals. Decides Q10.
2. **The exit, the oblique isotropic interface and line-grid transport.** `field_plane`
   with `exit` on a crystal file, under both models, from the overlap of Phase 1;
   total reflection; the grazing share; the oblique s/p `PlanarInterface`; line planes in
   `SpatialState` and the admitted elements; far-field and aperture readings outside.
   Verifies V3, V4 and V5 at the exit, V7, V12, V16, V18 and V19. Decides Q5 and Q9.
3. **Linear plate**, under both models: tilted, isotropic and birefringent, on line and
   Cartesian grids, and untilted on radial grids by the azimuthal approximation of §4.7
   with its error estimate and warning; the content mask and the
   uniaxial closed form of §6.8, with the plate's cost measured on a full Cartesian grid.
   Needs Phase 1's overlap; its line-grid cases need Phase 2's line planes. Verifies V8,
   V9, V10, V22, V23 and V24. Decides Q3 and Q12.
4. **Hand-over into a crystal.** The crystal input port, `couple` with the crystal model,
   `with_input` and `runner` on the route, the start from a plane; the frame, orientation
   and time origin carried; crystal → fibre on Cartesian grids. Verifies V11, V13, V15
   and V14 for sampled planes.
   Decides Q2 and Q8, and confirms §6.5.
5. **Native backend.** The launched state and the start from a plane on the native CPU
   build. Verifies V17.
6. **Documentation and gallery.** The pages and examples of §8.

### 12. Open questions

- **Q1 (settled in the draft).** What the reflectionless crystal face is, and whether it
  conserves flux off the principal planes. Settled by the measurements of Part III: the
  simple projections do not; the reflectionless face is the polar factor of the Fresnel
  transmission $C^{-1}$ (§4.3, §4.4), which does by construction.
- **Q2 (Phase 4).** How the receiving run's frame relates to the sender's: the receiving
  crystal's own `CrystalFrame`, with the plane's delay as its time origin (proposed), or
  the sender's frame continued.
- **Q3 (Phase 3).** Where a plate's lateral displacement is held: in the window, or in the
  plane's `PlaneGeometry.origin`.
- **Q4 (settled in the draft).** The conditioning of the plate's transfer near an optic
  axis. No loss of accuracy was found, on or near the axes of a uniaxial and a biaxial
  crystal (§4.7, Part III).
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
- **Q9 (Phase 2).** The difference between SEP 34's per-component measure and the vector
  flux for p-polarised content at large tilts (§4.2): whether a plane's energy statistic
  keeps the scalar measure with the vector reading reported beside it, or a vector
  measure is added for planes on which $E_z$ is defined; and, with it, whether the
  isotropic reflectionless face conserves the vector flux (as proposed) or the scalar measure.
  It must be settled before the exit is usable: under the scalar measure a p-polarised
  exit plane's energy reads low by $\cos^2\theta_a$.
- **Q10 (Phase 1).** The outside beam on the face: built in its own frame (§6.4, option
  A) or by the paraxial tilt screen (option B), and the largest angle at which B would be
  admitted. Decided from V21.
- **Q11 (not in this SEP unless taken up).** A radial-to-Cartesian regrid of a plane, for
  a radial plate run into a crystal (#1018, fourth piece); and an exact rotation of a plane
  onto a tilted beam's own axis, for a tilted exit beam into a fibre. Until then
  `Alignment`'s paraxial tilt is the tool on a Cartesian plane.
- **Q12 (Phase 3).** The level at which the radial approximation of §4.7 warns. Proposed:
  an estimated rms relative field error of $10^{-3}$, which an in-plane-axis plate of the
  sizes measured in Part III stays far below and an oblique-axis plate with visible
  walk-off exceeds.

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
