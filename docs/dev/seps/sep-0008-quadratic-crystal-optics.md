# SEP 8 — Second-order nonlinearity and birefringent crystal optics

| | |
|---|---|
| **SEP** | 8 |
| **Title** | Second-order nonlinearity and birefringent crystal optics |
| **Author** | John Travers |
| **Drafting agent** | GPT-6 Astra; GPT-6 (2026-10-22 coordination with SEP 31; 2026-10-23 split to SEP 34); Opus 5.5 (2026-12-01 narrowed to the core route); Fable 5.2 (2026-12-09 focused-beam verification case) |
| **Status** | Draft |
| **Review status** | In review |
| **Reviewers** | Fable 5.2 (AI); GPT-6 (AI) |
| **Type** | Feature |
| **Created** | 2026-09-27 |
| **Resolution** | — |
| **Requires** | SEP 3 (optmat materials and identities) |
| **Supersedes** | — |
| **Superseded-by** | — |
| **Implementation** | — |
| **Manual pages** | — |

## Part I — Proposal

### 1. Abstract

Add a forward-propagating route for bulk crystals with a second-order nonlinearity:
second-harmonic, sum- and difference-frequency generation and seeded parametric
amplification, with depletion, back-conversion and cascading, in uniaxial and biaxial
crystals of any fixed orientation. The linear part is the exact pair of forward Maxwell
modes at every frequency and transverse wavevector, so birefringence, spatial walk-off,
anisotropic diffraction and group-velocity mismatch need no separate model. The
nonlinear part is a constant, user-supplied χ⁽²⁾ tensor contracted with the full
three-component electric field and projected back onto the two forward modes; an
optional isotropic Kerr term, a labelled approximation, acts on the same field. The state
is the pair of forward-branch amplitudes, normalised to unit axial flux, so their squared
norm is the E × H energy; the linear step is a new dense diagonal operator on the line and
Cartesian kinds, carried by a new route variant. It runs on
real-field and analytic-envelope grids, in plane-wave, line and Cartesian geometries, on
`numpy_ref` and the native CPU build, and reports the true axial (E × H) energy. Success is
judged against analytic mixing limits, an independent coupled-wave solution, Maxwell
eigenmode checks, conservation laws and field/envelope and backend parity. Optical
parametric generation from vacuum, interfaces, dispersive χ⁽²⁾, domain reversal and loss
are left to later proposals (§2.3).

### 2. Motivation and scope

#### 2.1 Use cases

The first problems are femtosecond type I and type II frequency conversion in BBO,
seeded noncollinear parametric amplification in BBO, and second-harmonic and
sum-frequency generation in LBO. They need more than two independently supplied
refractive indices. A focused beam samples a range of directions; the eigenpolarisations
depend on frequency and direction; the electric field is not perpendicular to the
wavevector; and LBO has three principal indices, not an ordinary and extraordinary pair.
A simulation that handles one of these and approximates the rest is easy to build and hard
to trust; this proposal builds the smallest route that is consistent with Maxwell's
equations throughout, and leaves the rest to later proposals that build on it.

#### 2.2 In scope

- Homogeneous, transparent, non-magnetic dielectric crystals with a real symmetric
  dielectric tensor, uniaxial or biaxial, at a fixed orientation given by a proper
  rotation from the crystal's principal frame to the laboratory.
- The two forward modes at every $(\omega,k_x,k_y)$ from the 4×4 Maxwell system,
  with the three-component electric field and the magnetic field of each.
- A constant (instantaneous, dispersionless) χ⁽²⁾ tensor supplied by the user with its
  provenance, in a declared frame. The conservative (fully index-symmetric) form is the
  model; a measured tensor that is not symmetric is symmetrised only on explicit request
  (§4.1, Q2).
- An optional isotropic, instantaneous Kerr term with a user-supplied intrinsic χ⁽³⁾,
  acting on the three-component physical field alongside χ⁽²⁾, as an explicitly labelled
  approximation to the crystal's anisotropic third-order response (§4.7).
- Real-field and analytic-envelope grids, with the exact envelope products and
  positive-frequency projection.
- Plane-wave, line and Cartesian geometries, including noncollinear beams.
- A launch already inside the crystal, with its energy measured by the crystal's own
  axial flux.
- True axial E × H energy and fluence, and per-branch diagnostics.
- A phase-matching helper that finds every root in an interval of angle and returns
  the branches, mismatch, walk-off and group-velocity mismatch.
- `numpy_ref` and the native CPU build, with parity.

#### 2.3 Not in scope

Each of these goes to an issue linked from the tracking issue, and from there to its own
proposal when someone needs it:

- optical parametric generation from vacuum, and any quantum noise model in crystals
  ([#954](https://github.com/LupoLab/solprop/issues/954));
- interfaces: entrance and exit faces, Fresnel loss, external incidence angles
  ([#955](https://github.com/LupoLab/solprop/issues/955));
- dispersive (Miller-type or general two-frequency) χ⁽²⁾
  ([#277](https://github.com/LupoLab/solprop/issues/277));
- domain reversal and quasi-phase matching
  ([#956](https://github.com/LupoLab/solprop/issues/956));
- linear loss, including weak absorption near band edges
  ([#957](https://github.com/LupoLab/solprop/issues/957));
- temperature as a run parameter, beyond what the chosen material models already fix;
- the anisotropic χ⁽³⁾ tensor of a crystal (beyond the isotropic term of §4.7), Raman
  and multiphoton absorption;
- propagation whose band and cone of directions contain an optic axis or a crossing of the
  two forward branches (§4.3), which needs a stored basis without a fixed gauge.

Also out of scope: radial geometry (a birefringent crystal breaks cylindrical symmetry),
guided-wave quadratic routes, media that vary along $z$, resonators, bidirectional
propagation, terahertz generation and optical rectification.

### 3. Context

solprop's free-space routes (`SpatialRoute` in `translate.routes`, kinds radial,
Cartesian, planar and line) propagate a scalar medium. The relevant facts about them, at
commit `750ab2ff`:

| Existing facility | Today | What a crystal needs |
|---|---|---|
| `grid.FreeGrid`, `grid.LineGrid` | One or two transverse FFT axes, line per unit width | Admission of a crystal; a plane-wave case (§5, Q1) |
| `translate.spatial.SeparableOperator` | A frequency-only $k^2$ and a transverse $k_\perp^2$; "every coefficient is shared by" the two polarisation rows; no array of size `n_modes*n_omega` | A different $k_z$ for each of two branches at each $(\omega,\mathbf q)$ |
| `LinearOperator` (`kernel-contract.md` §3) | Free and slab geometries **require** the separable representation (`translate/problem.py`, "propagation requires a constant separable operator"); a dense constant $D$ (`phi_constant`) is carried on a spatial route only by the radial kind, with its own exponent bounds (`radial_rate_bounds`) and the transverse ramp folded into it | A dense constant $D$ in the branch basis on the line and Cartesian kinds (§6.2) |
| `SpatialRoute.flux` (`translate/routes.py`) | A mandatory `FluxPlan` whose `base` is a `SeparableOperator`; every spatial statistic weights columns by its scalar admittance or synthesises fields with it | A crystal measure; each statistic, absorber and monitor redefined or refused (§6.3) |
| `spatial.SpatialMedium` | A scalar index (gas, glass, constant, mixture) | A principal-axis permittivity, an orientation and a χ⁽²⁾ tensor |
| `physdata` optmat adapters | Uniaxial crystals one ray at a time (`axis="o"` or `"e"`) | The two or three principal-axis models together |
| `nonlinear.responses.ResponseTraits`, `translate.responses.CompiledResponses` | Scalar, vector-isotropic and tensor (Raman) responses on two transverse components; no quadratic response | A quadratic contraction on three physical components |
| General-modal E/H tables (`Transform.modal_tables`) | Three physical components with `n_pol = 1` | The precedent for three components alongside a two-row state |
| `SpatialFlux` and `translate.flux` (SEP 34) | Scalar TE admittance $\varepsilon_0c^2k_z/\omega$ on each component, "not the full TE/TM Maxwell metric" | The crystal's E × H flux |
| Envelope grids | $\omega=\omega_0+v$; THG frame subtracts only $\beta_1\omega$; carrier $e^{2i\omega_0t}$ when a harmonic is compiled | A carrier-mixing frame for χ⁽²⁾, and a carrier commensurate with the window (§4.6) |
| Active band (`grid.py`, `active_mask`) | $\omega>\omega_{\min}/2$ and below the window's apodised edge | The low-frequency difference-frequency source below it is not generated; energy is still conserved (§4.6) |

The kernel contract is extended only by typed route variants or components, never by an
untyped optional field (`kernel-contract.md` §10); each backend prepares a new piece or
refuses it by name; the seam has no version number (ADR-068), and a change to its fields
rewrites the frozen tables of `tests/backends/test_driver.py`. There are two backends,
`numpy_ref` and native, both binary64 (ADR-077).

optmat (at its 0.10.0 release) holds BBO's ordinary and extraordinary indices as two
separate per-axis models (Tamošauskas et al. [12]), and nothing for LBO, no χ⁽²⁾
quantity, no crystal frame and no combined crystal identity. This proposal therefore takes
the χ⁽²⁾ tensor and the crystal frame from the user, and the principal-axis indices from
optmat per-axis models or from user-supplied models; curated crystal records in optmat
replace the user-supplied parts later, without a change to the route.

Issues: the tracking issue is [#118](https://github.com/LupoLab/solprop/issues/118).
[#194](https://github.com/LupoLab/solprop/issues/194) (scalar free-space flux) is
answered for the crystal route only. [#206](https://github.com/LupoLab/solprop/issues/206)
(media constant along $z$) is unchanged: a crystal is constant along $z$.
[#277](https://github.com/LupoLab/solprop/issues/277) (spectral responses left open)
gains dispersive χ⁽²⁾ as a deferred item. The aliasing of transverse products left to this
SEP by [#216](https://github.com/LupoLab/solprop/issues/216) is treated in §4.6.

### 4. Theory

All equations use the optics convention of [conventions §2](../conventions.md):
$\widetilde E(\omega)=\int E(t)e^{+i\omega t}\,dt$ and plane waves
$e^{i(\mathbf k\cdot\mathbf r-\omega t)}$. The internal FFT convention is reached through
the named boundary conversions; nothing here changes them. Units are SI.

#### 4.1 Frames, tensor and contraction

The material law is

$$
\mathbf D=\varepsilon_0\boldsymbol\varepsilon\,\mathbf E+\mathbf P^{(2)},\qquad
\mathbf B=\mu_0\mathbf H ,
$$

with $\boldsymbol\varepsilon(\omega)$ real and symmetric (transparent) and
dimensionless. Let the columns of $R\in SO(3)$ be the crystal's principal axes expressed
in the laboratory frame. Then

$$
\boldsymbol\varepsilon_l=R\,{\rm diag}(\varepsilon_1,\varepsilon_2,\varepsilon_3)R^T,\qquad
\chi^{(2),l}_{ijk}=R_{ia}R_{jb}R_{kc}\,\chi^{(2),c}_{abc}.
$$

The rotation applies to all three tensor indices. The incident wavevector, the electric
polarisation, the Poynting vector and the tensor axes are separate quantities. Two cut
angles leave the rotation about the cut normal open, so an orientation is a full rotation
matrix or three angles under one documented convention. The principal frame in which the
user gives the tensor must be the frame of the principal indices, with a stated
handedness: reordering axes by index magnitude does not fix the signs of the tensor.

For an instantaneous response

$$
P_i^{(2)}(t)=\varepsilon_0\sum_{jk}\chi^{(2)}_{ijk}E_j(t)E_k(t)
           =2\varepsilon_0\sum_{jk}d_{ijk}E_j(t)E_k(t),
$$

and in contracted notation with the column order $(xx,yy,zz,yz,xz,xy)$

$$
\mathbf P^{(2)}=2\varepsilon_0\,d
\begin{pmatrix}E_x^2&E_y^2&E_z^2&2E_yE_z&2E_xE_z&2E_xE_y\end{pmatrix}^{T},
$$

so a published $d$ in pm/V is multiplied by $10^{-12}$ for SI and by two for
$\chi^{(2)}$ [5]. The factor two in the mixed products is separate. The input
states which form it carries ($d$ or $\chi^{(2)}$); nothing guesses.

**The conservative model.** For a real, frequency-independent tensor, a cubic energy
density $V_3=\tfrac13\varepsilon_0\chi^{(2)}_{ijk}E_iE_jE_k$ with $P_i=\partial V_3/\partial E_i$
exists only when $\chi^{(2)}$ is symmetric in all three indices (Kleinman symmetry). Then
$\mathbf E\cdot\partial_t\mathbf P^{(2)}=2\partial_tV_3$, whose pulse integral vanishes,
and the total energy of a lossless run is conserved. A table with only the intrinsic
symmetry of its two input indices need not conserve energy [1]. Measured tensors are not
fully symmetric: for BBO, Shoji et al. report $d_{31}$ and $d_{15}$ that differ [6]. The
route's model is the symmetric tensor; an input that is not symmetric within a stated
tolerance is refused, unless the user asks for its symmetric part, which is then recorded
with the size of the discarded part (Q2).

#### 4.2 The two forward modes

For a fixed $\omega>0$ and transverse wavevector $\mathbf q=(k_x,k_y)$, eliminating the
longitudinal components from Maxwell's curl equations gives, for
$\psi=(E_x,E_y,H_x,H_y)^T$,

$$
H_z=\frac{k_xE_y-k_yE_x}{\omega\mu_0},\qquad
E_z=-\frac{\varepsilon_{zx}E_x+\varepsilon_{zy}E_y}{\varepsilon_{zz}}
    -\frac{k_xH_y-k_yH_x}{\omega\varepsilon_0\varepsilon_{zz}}
    -\frac{P_z}{\varepsilon_0\varepsilon_{zz}},
$$

$$
\begin{aligned}
\partial_zE_x&=ik_xE_z+i\omega\mu_0H_y,&
\partial_zE_y&=ik_yE_z-i\omega\mu_0H_x,\\
\partial_zH_x&=ik_xH_z-i\omega
 [\varepsilon_0(\varepsilon_{yx}E_x+\varepsilon_{yy}E_y+\varepsilon_{yz}E_z)+P_y],&
\partial_zH_y&=ik_yH_z+i\omega
 [\varepsilon_0(\varepsilon_{xx}E_x+\varepsilon_{xy}E_y+\varepsilon_{xz}E_z)+P_x],
\end{aligned}
$$

all in the laboratory frame. This is the Berreman 4×4 system [2],
$\partial_z\psi=iB\psi+iC\mathbf P$, with

$$
C=
\begin{pmatrix}
0&0&-k_x/(\varepsilon_0\varepsilon_{zz})\\
0&0&-k_y/(\varepsilon_0\varepsilon_{zz})\\
0&-\omega&\omega\varepsilon_{yz}/\varepsilon_{zz}\\
\omega&0&-\omega\varepsilon_{xz}/\varepsilon_{zz}
\end{pmatrix}.
$$

(The drafting agent re-derived these from $\nabla\times\mathbf E=i\omega\mu_0\mathbf H$
and $\nabla\times\mathbf H=-i\omega\mathbf D$ on 2026-12-01; they agree with the earlier
draft.) The source includes $P_z$; dropping it before the projection loses an
anisotropic contribution even in some collinear problems.

The eigenvalues of $B$ are the four longitudinal wavenumbers $k_{z,j}$. In a transparent
crystal, away from cutoff, two are real and carry positive axial flux: these are the
forward branches. Select them by the sign of their flux, not of $k_z$ alone, and refuse a
sample where a forward root is evanescent or the forward and backward pairs are not well
separated (§4.6). Rescale the magnetic rows by the vacuum impedance $Z_0$ before solving,
and transform $C$ with them.

An independent check for a given direction $\hat{\mathbf k}$: with
$Q=I-\hat{\mathbf k}\hat{\mathbf k}^T$, the wave-normal indices solve
$Q\boldsymbol\varepsilon^{-1}Q\,\mathbf d_j=n_j^{-2}\mathbf d_j$ with
$\mathbf d_j\perp\hat{\mathbf k}$ and $\mathbf e_j\parallel\boldsymbol\varepsilon^{-1}\mathbf d_j$.
$\mathbf D$ is transverse; $\mathbf E$ in general is not. For a uniaxial crystal
$1/n(\theta)^2=\cos^2\theta/n_o^2+\sin^2\theta/n_e^2$, so $n(0)=n_o$ and
$n(\pi/2)=n_e$: two mandatory tests. A biaxial crystal uses all three principal values;
an effective uniaxial index is not the model.

Where the two forward roots coincide (an optic axis, or a frequency where the
birefringence vanishes), individual branch vectors are not unique. The propagator, the
source and every statistic that synthesises $F_Ea$ would not mind, but the stored rows
would: the absorbers, the edge monitor and the output act on $a_j$ across samples
(§6.3), and a branch label ordered by $k_z$ changes meaning where the roots cross. Around
an optic axis no smooth choice of eigenvectors exists at all. This route therefore admits
no degeneracy in its domain (§4.3, gauge and labelling); a crystal run whose band and cone
of directions contain one is refused, and propagation near an optic axis is a follow-up.

#### 4.3 Forward projection and the stored state

Let $V_+$ hold the two forward right eigenvectors of $B$ and $L_+$ the matching rows of
the inverse of the full 4×4 eigenvector matrix, so $L_+V_+=I$. Projecting the Maxwell
system onto the forward subspace gives, for the branch amplitudes $a_j$,

$$
\partial_z a_j=ik_{z,j}\,a_j+i\,(L_+C\,\widetilde{\mathbf P})_j .
$$

This is the forward (unidirectional) approximation: the nonlinear driving of the backward
pair is dropped [3]. It is not paraxial. In the isotropic, collinear, scalar limit it must
reduce to

$$
\partial_z\widetilde E=i\frac{n\omega}{c}\widetilde E
       +i\frac{\omega}{2\varepsilon_0cn}\widetilde P ,
$$

which fixes the sign, the factor of two and the units independently.

**The source map follows from the field map.** Let $J$ be the matrix of the axial flux
form, $\psi^\dagger J\psi=2{\rm Re}(E_xH_y^*-E_yH_x^*)=4S_z$ (in unscaled units). For a
real symmetric $\boldsymbol\varepsilon$ and real $\mathbf q$, $JB$ is Hermitian, so
eigenvectors of distinct real $k_z$ are $J$-orthogonal and the left eigenvectors are
$v_j^\dagger J/(4w_j)$, with $w_j=\tfrac14 v_j^\dagger Jv_j$ the flux of branch $j$ at unit
amplitude. Multiplying out $JC$ with the linear $E_z$ relation gives

$$
S_j=(L_+C)_j=\frac{\omega}{4w_j}\,\mathbf e_j^{\dagger},\qquad
\partial_z a_j=ik_{z,j}\,a_j+\frac{i\omega}{4w_j}\,\mathbf e_j^*\!\cdot\widetilde{\mathbf P},
$$

with $\mathbf e_j$ the three-component electric field of branch $j$. (Derived by the
reviewer, R3, and confirmed numerically for a rotated biaxial tensor at oblique
$\mathbf q$; the isotropic case gives the scalar limit above.)

**Normalisation: equal flux.** Each forward eigenvector is scaled so that every branch
carries the flux of a unit-amplitude plane wave in vacuum, $w_j=\varepsilon_0c/2$:

$$
\tfrac12{\rm Re}(\mathbf e_j\times\mathbf h_j^*)_z=\frac{\varepsilon_0c}{2} .
$$

This is unit flux in the measure the free-space routes already use: their spectral
weights are built for a common $\varepsilon_0c/2$ energy measure on amplitudes in V/m
(`kernel-contract.md` §4, `spectral_weights`), so the amplitudes stay in V/m, equal the
field in vacuum, and the existing weights apply unchanged. Then

$$
\partial_za_j=ik_{z,j}a_j+\frac{i\omega}{2\varepsilon_0c}\,\mathbf e_j^*\cdot\widetilde{\mathbf P},
$$

the spectral energy is $\tfrac{\varepsilon_0c}2\sum_j|a_j|^2$ with no per-branch weights
(§4.8), the step controller's norm is a power norm, and the amplitudes are true-power
amplitudes in the sense of ADR-030 with a conversion factor of one. The left vectors are
taken as $v_j^\dagger J/(4w_j)$ rather than as rows of an inverted 4×4 eigenvector matrix.
With this normalisation the scalar-limit test of §7 checks $|\mathbf e|^2=1/n$ and the
prefactor $i\omega/(2\varepsilon_0cn)$ together.

**The maps are real.** For a real symmetric $\boldsymbol\varepsilon$ and real $\mathbf q$,
$B$ is real and the forward roots are real, so each eigenvector is real up to one overall
phase. Taking it real, $F_E$ is a real 3×2 matrix and the source map is
$\tfrac{\omega}{2\varepsilon_0c}F_E^{T}$. (Checked by the reviewer on 2000 random biaxial
samples with $|\mathbf q|$ up to $0.7k_0$.)

**Gauge and labelling.** The rows are therefore fixed up to one sign per branch and
sample, and the assignment of branches to rows. Both are fixed by rule, because the
absorbers, the edge monitor and the output act on $a_j$ across samples (§6.3):

- **No degeneracy in the domain.** The domain is the active band and every direction of
  the window up to the mask's limit, taken as a continuous set, not as its samples: a test
  on the gap between sampled roots misses an optic axis that falls between bins. At each
  frequency of the band the optic axes are computed in closed form from the principal
  permittivities (one for a uniaxial crystal, two for a biaxial one), and the run is
  refused if any lies within a stated angular margin of the cone of wave-normal directions
  the domain spans; a frequency where the birefringence vanishes is found by a sign change
  of the principal-index differences between band edges, and refused the same way. The
  refusal names the direction and frequency. An isotropic medium, and a uniaxial crystal
  at $\theta=0$, are therefore refused at the public constructor; the checks that need
  them run on the physics module (§7).
- **Rows** are ordered by $k_z$ (row 0 the slow branch, larger $k_z$), which is then
  continuous over the domain; the `ordinary`/`extraordinary` names map to rows at the
  anchor below and are recorded.
- **The anchor** is a grid bin, never an interpolated frequency: at $\mathbf q=0$, the
  active-band bin nearest the frame's reference frequency when the frame names a branch and
  wavelength, and the grid's reference bin when the caller gives the group delay directly
  (§5). Its vectors $\mathbf e_j^{\rm a}$ are fixed in sign without the eigensolver's help:
  the first laboratory component, in the order $x$, $y$, $z$, whose magnitude exceeds half
  the vector's largest component is made positive; a vector with a component within a
  stated tolerance of that threshold is refused by name rather than resolved by rounding.
- **Every other sample** takes the sign with $\mathbf e_j\cdot\mathbf e_j^{\rm a}>0$;
  construction refuses the run if $|\hat{\mathbf e}_j\cdot\hat{\mathbf e}_j^{\rm a}|$ falls
  below a stated bound anywhere in the domain, where the rule would be ambiguous.

Only positive frequencies are stored, so the real-field pairing needs no table. The rule
makes $F_E$ a deterministic function of the material tables, the orientation and the grid,
independent of the eigensolver's own sign choices, including at the anchor (the additional
AI review's T2 showed that propagating the eigensolver's anchor sign alone does not). The
output records the rule's identifier and the anchor bin, whose permittivities the stored
tables contain, and a resume refuses a mismatch (§5). A new launch is projected with the
same rule, so the relative sign of the two branches of a coherent launch is part of the
recorded state.

From $V_+$ follow the map $F_E(\omega,\mathbf q)$ (3×2) from branch amplitudes to the full
electric field, including $E_z$ from the linear relation above. The magnetic field needs no
table: for a plane wave in a non-magnetic medium
$\mathbf h_j=\mathbf k_j\times\mathbf e_j/(\omega\mu_0)$ with
$\mathbf k_j=(k_x,k_y,k_{z,j})$, formed where it is needed (§6.3). The source map is
$\tfrac{\omega}{2\varepsilon_0c}F_E^T$ and is not stored. The nonlinear polarisation is
evaluated from the linear reconstruction $\mathbf E=F_E\,a$; feeding the algebraic
$-P_z/(\varepsilon_0\varepsilon_{zz})$ term back into the constitutive evaluation would add
corrections of higher order in $\chi^{(2)}E$, which this model omits, as it omits backward
feedback. The small parameter is $\|\chi^{(2)}E\|/\|\boldsymbol\varepsilon\|$, together with
weak coupling to the backward pair; accumulated conversion need not be small. Near a
backward degeneracy or grazing propagation, a small $d$ alone does not make the
approximation valid (Q3).

**When the omitted feedback is the leading effect.** "Higher order" is relative to the
first-order conversion, not to every observable. The additional AI review (T5) gives the
isolating case: distinct diagonal principal permittivities, $\mathbf q=0$, an
$x$-polarised pump, and a tensor whose only nonzero entries are $\chi^{(2)}_{zxx}=\gamma$
and its permutations. Both forward modes are transverse, so the projection discards the
whole driven $P_z(2\omega)$, and the model predicts no cascaded phase at all. Maxwell's
equations give $E_z(2\omega)=-P_z(2\omega)/[\varepsilon_0\varepsilon_{zz}(2\omega)]$ from
$D_z=0$, which mixes with the pump through $P_x=2\varepsilon_0\gamma E_xE_z$ into a
fundamental polarisation of order $\gamma^2E_x^3$: a nonlinear phase the model misses
entirely, while the pump energy agrees. More generally the omitted term is (by the drafting agent's estimate) a local,
Kerr-like $\gamma^2/\varepsilon_{zz}$ phase, of the same order in $\gamma$ as the cascaded
phase but without its $1/\Delta k$, so it matters when the cascade is weak or absent. This
is a limitation of the model, stated in the manual and the output: the weak cascaded phase
is predicted only to an absolute error that Phase 0 bounds with this case in the slab
reference, and Phase 1 compares the route against it (§7). Including the local
longitudinal feedback is a follow-up.

In the branch basis the linear propagation over $\Delta z$ is diagonal,
$a_j\to e^{ik_{z,j}\Delta z}a_j$, and local in $(\omega,\mathbf q)$: no coupling between
transverse columns. It is not separable: $k_{z,j}$ depends on $\omega$ and $\mathbf q$
jointly and differs between the branches (§6.2).

#### 4.4 Walk-off, dispersion and phase matching

The axial wavenumber surface $k_z(\omega,\mathbf q)$ of each branch carries all the linear
transport:

$$
\frac{d\mathbf r_\perp}{dz}=-\nabla_{\mathbf q}k_z,\qquad
\frac{dt}{dz}=\left.\frac{\partial k_z}{\partial\omega}\right|_{\mathbf q},
$$

the sign of the walk-off following by stationary phase of
$e^{i(\mathbf q\cdot\mathbf r_\perp+k_zz)}$; in a transparent medium it equals
$\mathbf S_\perp/S_z$. Its Hessian in $\mathbf q$ gives anisotropic diffraction, and its
frequency derivatives group delay and dispersion. Exact angular-spectrum propagation
therefore contains walk-off already; a separate walk-off shift would count it twice.

For $\omega_3=\omega_1+\omega_2$, translation invariance gives
$\mathbf q_3=\mathbf q_1+\mathbf q_2$ and the mismatch
$\Delta k=k_{z,3}-k_{z,1}-k_{z,2}$. DFG and OPA use the negative-frequency conjugate of one
input. Type I and II name the branches involved, not laboratory $x$ and $y$. The
phase-matching helper returns every root in the requested interval, with its branches and
its sensitivities, never the minimum of a coarse scan. "Every root" includes tangential
ones: in noncritical phase matching $\Delta k$ can touch zero without changing sign (the
additional AI review's synthetic uniaxial case, $n_e(2\omega)=n_o(\omega)=1.5$ and
$n_o(2\omega)=1.7$, has an exact root at $\theta=\pi/2$ with positive mismatch on both
sides), and a sign-change scan misses it. The helper therefore brackets the zeros of both
$\Delta k$ and $\partial_\theta\Delta k$, refines each critical point, and reports one as a
tangential root when $|\Delta k|$ there is below a stated tolerance, and as a near miss with
its residual otherwise; the interval's endpoints are evaluated as candidates too.

#### 4.5 Analytic limits

With a real scalar projection
$E(t)=\tfrac12\sum_r[A_re^{i(k_rz-\omega_rt)}+{\rm c.c.}]$, the collinear, transparent,
lossless coupled-wave equations [1] with real $d_{\rm eff}$ and
$\Delta k=k_3-k_1-k_2$ are

$$
A_3'=i\frac{\omega_3d_{\rm eff}}{n_3c}A_1A_2e^{-i\Delta kz},\quad
A_1'=i\frac{\omega_1d_{\rm eff}}{n_1c}A_3A_2^*e^{+i\Delta kz},\quad
A_2'=i\frac{\omega_2d_{\rm eff}}{n_2c}A_3A_1^*e^{+i\Delta kz},
$$

with $I_j=n_j\varepsilon_0c|A_j|^2/2$, $I_1'/\omega_1=I_2'/\omega_2=-I_3'/\omega_3$ (Manley–Rowe)
and $\sum I_j$ conserved. For SHG the harmonic equation is
$A_2'=i\omega_2d_{\rm eff}A_1^2e^{-i\Delta kz}/(2n_2c)$, the fundamental
$A_1'=i\omega_1d_{\rm eff}A_2A_1^*e^{+i\Delta kz}/(n_1c)$; $I_1+I_2$ and $N_1+2N_2$ are
conserved. With an undepleted fundamental and no injected harmonic,

$$
I_2(L)=\frac{2\omega_1^2d_{\rm eff}^2}{n_1^2n_2\varepsilon_0c^3}\,I_1^2L^2\,
{\rm sinc}^2(\Delta kL/2),\qquad {\rm sinc}\,x=\frac{\sin x}{x}.
$$

For nondegenerate OPA with a constant pump,

$$
g^2=\frac{\omega_s\omega_id_{\rm eff}^2|A_p|^2}{n_sn_ic^2}-\frac{\Delta k^2}{4},
$$

and the seeded signal gains $\cosh^2(gL)$ at $\Delta k=0$ with no initial idler. Strongly
mismatched SHG gives a Kerr-like phase on the fundamental proportional to
$-d_{\rm eff}^2/\Delta k$; it emerges from the propagated harmonic and is never added as a
fitted $n_2$. (The drafting agent re-derived the SHG and OPA expressions from the
coupled-wave equations on 2026-12-01.) These limits qualify signs and constants; the
general anisotropic coupling is the projection of §4.3, not this scalar coefficient.

**Focused beams.** The limits above are plane waves. For a Gaussian fundamental with its
waist $w_0$ at $z=0$, confocal parameter $b=k_1w_0^2$ and $\zeta=2z/b$,

$$
A_1(r,z)=\frac{\mathcal A_1}{1+i\zeta}\,e^{-r^2/[w_0^2(1+i\zeta)]},
$$

in a medium where both waves diffract isotropically and without walk-off, the undepleted
paraxial harmonic is a Gaussian beam of the same $b$ [5, §2.10.3, eqs 2.10.10–2.10.11]:

$$
A_2(r,z)=\frac{\mathcal A_2(z)}{1+i\zeta}\,e^{-2r^2/[w_0^2(1+i\zeta)]},\qquad
\mathcal A_2(z)=i\frac{\omega_2d_{\rm eff}}{2n_2c}\,\mathcal A_1^2\,J(z),\qquad
J(z)=\int_{z_0}^{z}\frac{e^{-i\Delta kz'}}{1+2iz'/b}\,dz',
$$

with $z_0$ the entrance plane. This is Boyd's result converted to this section's amplitude
convention and to its sign of the mismatch, $\Delta k=k_2-2k_1$; Boyd's is $2k_1-k_2$. With
$P_j$ the beam powers,

$$
P_2=\frac{2\omega_1^2d_{\rm eff}^2}{\pi w_0^2\,n_1^2n_2\varepsilon_0c^3}\,P_1^2\,|J|^2 .
$$

On the line geometry the beam factors are $(1+i\zeta)^{-1/2}$, the integrand of $J$ is
$e^{-i\Delta kz'}(1+2iz'/b)^{-1/2}$, and with powers per width
$P_2'=2\omega_1^2d_{\rm eff}^2P_1'^2|J|^2/(\sqrt\pi\,w_0n_1^2n_2\varepsilon_0c^3)$; Boyd does
not give this case, and the drafting agent derived it by the same substitution. Three
properties make $J$ a sharper check than the sinc² law:

- For $b\gg L$ it reduces to $|J|^2=L^2{\rm sinc}^2(\Delta kL/2)$ [5, eq. 2.10.12], and
  $P_2$ to the plane-wave law integrated over the beam.
- It is not even in $\Delta k$: the Gouy phase of the driving polarisation is twice that
  of a free harmonic, so conversion favours $\Delta k<0$ (in this section's sign). For a
  focus deep inside the medium, $J\to\pi b\,e^{b\Delta k/2}$ for $\Delta k<0$ and $J\to0$
  for $\Delta k>0$ [5, eq. 2.10.13b with $q=2$]. A sign error between the diffraction
  phase and the mismatch phase, which sinc² cannot show, reverses this asymmetry.
- With the waist at the centre of a crystal of length $L$, $|J|^2/(bL)$ has its maximum
  1.068 at $L/b=2.84$ and $|\Delta k|L=3.2$, the optimum of Boyd and Kleinman
  [18, eq. 2.32] as quoted in [5, eq. 2.10.14].

The second-harmonic integrand falls only as $1/z'$, so a finite crystal approaches the
deep-focus limit slowly ($|J|$ is still 7% from it at $L/b=10$ and $b\Delta k=-2$) and $J\to\pi b/2$,
not zero, at $\Delta k=0$; a test therefore evaluates $J$ over the crystal's own length by
quadrature. Boyd's solution also takes $k_2=2k_1$ in the harmonic's diffraction, an error
of order $\Delta k/k_1$. (The drafting agent checked these statements on 2026-12-09:
quadrature gives the maximum 1.0677 at $L/b=2.838$, $|\Delta k|L=3.255$, and 1.0675 at
the quoted point; a direct integration of the paraxial undepleted equations on one and
two transverse dimensions agrees with both power formulas and with the complex on-axis
amplitude to $3\times10^{-4}$ at $|\Delta k|L=3.2$, where $\Delta k/k_1=8\times10^{-5}$,
and to rounding at $\Delta k=0$.)

A crystal meets Boyd's assumptions only in part. In a uniaxial crystal with propagation
normal to the optic axis ($\theta=90°$), o + o → e has no walk-off. The extraordinary wave
then obeys $k_z^2=n_e^2\omega^2/c^2-q_a^2-(n_e^2/n_o^2)q_c^2$, with $q_c$ the transverse
wavevector along the optic axis and $q_a$ the one normal to it: its diffraction is
isotropic in the plane normal to the axis and scaled by $n_e^2/n_o^2$ along it. The line
geometry with its transverse axis normal to the optic axis therefore reproduces the line
integral up to paraxial terms, and the Cartesian geometry reproduces $J$ up to a
departure of order $n_e^2/n_o^2-1$ at the harmonic, small only for a weakly birefringent
medium.

**Focused beams with walk-off.** Under critical phase matching the extraordinary
harmonic walks off at the angle $\rho$ in the plane holding the optic axis. Boyd and
Kleinman [18] treat this case for o + o → e with the same Gaussian fundamental, the
harmonic radiated from each slab travelling along its ray as a Gaussian beam of the same
$b$. In this section's notation their result [18, eqs 2.22–2.24] replaces $|J|^2$ in the
power formulas above by its average over a spread of mismatch set by the walk-off,

$$
\langle|J|^2\rangle=\frac{2}{\sqrt\pi}\int_{-\infty}^{\infty}ds\,e^{-4s^2}\,
\bigl|J(\Delta k+4\rho s/w_0)\bigr|^2 ,
$$

with $J$ taken over the whole crystal. For a waist at the centre this is
$\langle|J|^2\rangle=bL\,h(\sigma,B,\xi)$, with their function [18, eqs 2.23, 2.25, 2.28]

$$
h(\sigma,B,\xi)=\frac1{4\xi}\int_{-\xi}^{\xi}\!\!\int_{-\xi}^{\xi}d\tau\,d\tau'\,
\frac{e^{i\sigma(\tau-\tau')-(B^2/\xi)(\tau-\tau')^2}}{(1+i\tau)(1-i\tau')},\qquad
\xi=\frac Lb,\quad B=\frac{\rho\sqrt{Lk_1}}2,\quad \sigma=-\frac{b\,\Delta k}2 ,
$$

so that $P_2=2\omega_1^2d_{\rm eff}^2k_1L\,h\,P_1^2/(\pi n_1^2n_2\varepsilon_0c^3)$. Their
mismatch is $2k_1-k_2$, hence the sign in $\sigma$; their prefactor [18, eq. 2.20] is in
Gaussian units, and the drafting agent converted it. The result is even in $\rho$ and
holds for positive uniaxial crystals too [18, Appendix 1]. Checks a test can use: at
$B=0$, $h=|J|^2/(bL)$ with the maximum 1.068 at $\xi=2.84$ [18, eq. 2.32]; for large
walk-off $h$ optimised over $\sigma$ tends to $\sqrt\pi\,\tan^{-1}\xi/(2B\sqrt\xi)$ for
$4B^2>\xi>6/B^2$, whose maximum is $0.714/B$ at $\xi=1.392$ [18, eqs 2.61–2.62]. On the
line geometry with its transverse axis in the walk-off plane the same average applies to
the line integrand; Boyd and Kleinman do not give this case, and the drafting agent
derived it.

(The drafting agent checked these statements on 2026-12-10. Quadrature of $h$ gives
1.0677 at $\xi=2.838$, and $Bh$ optimised over $\sigma$ and $\xi$ rising to 0.706 at
$B=16$ with the optimum at $\xi=1.40$. A direct integration of the paraxial undepleted
equations with a harmonic walking off, for $B$ from 0 to 4 and both signs of $\sigma$,
agrees with the Cartesian power formula to $2\times10^{-6}$ and with the line analogue to
$2\times10^{-5}$. One quoted value was not reproduced: at $B=2$, $\xi=1.7$ the optimum
$\sigma$ is 0.74, not the 0.86 of [18, Appendix 4]; $h$ differs by 0.14% between the two,
so the maximum is flat and the difference does not matter to a test of $h$ at a stated
$\sigma$. Several equations of the derivation in the library's copy of [18], eq. 2.6
among them, carry disputed readings; the formulas used here are from undisputed blocks
and the direct integration is independent of them.)

Like Boyd's, this result takes the harmonic's diffraction as isotropic with the
fundamental's $b$, and the walk-off as a constant small angle. A crystal's extraordinary
wave diffracts anisotropically in the walk-off plane by an amount of the order of its
birefringence, so the comparison again needs a weakly birefringent medium; $B$ of order
one is still reached there, because $B=(\rho/\delta_0)\sqrt\xi$ with
$\delta_0=2/(w_0k_1)$ the beam's divergence, and a wide waist makes $\delta_0$ as small
as $\rho$.

#### 4.6 Envelopes, frames and resolution

**Envelopes.** With the analytic field $\mathcal E=2\Pi_+E$, $\Pi_+$ keeping strictly
positive frequencies, and $\mathcal E=Ae^{-i\omega_0t}$, the symmetric instantaneous
response gives

$$
\mathcal P_i^{(2)}=\frac{\varepsilon_0}{2}\,\Pi_+\sum_{jk}\chi^{(2)}_{ijk}
 \left(\mathcal E_j\mathcal E_k+\mathcal E_j\mathcal E_k^*+\mathcal E_j^*\mathcal E_k\right),
$$

from $E=(\mathcal E+\mathcal E^*)/2$; the doubly conjugated product has only negative
frequencies. In envelope variables, before projection,

$$
P_{A,i}^{(2)}=\frac{\varepsilon_0}{2}\sum_{jk}\chi^{(2)}_{ijk}
\left[A_jA_ke^{-i\omega_0t}+(A_jA_k^*+A_j^*A_k)e^{+i\omega_0t}\right],
$$

and the projection keeps $\omega_0+v>0$ [4]. Both terms, the factor ½ and the projection
are essential: neither the real-field square of a complex envelope nor the sum-frequency
term alone is the envelope response. The window must contain the harmonic; otherwise the
generated band is truncated, which is a choice of model, not a prediction.

Equivalently, and exactly, $P_A=e^{i\omega_0t}\,2\Pi_+[\mathbf P({\rm Re}\,\mathcal E)]$:
the envelope response is the analytic part of the real-field response, shifted by the
carrier. This is the definition; the term expansion above (and in §4.7) is how it is
evaluated on the envelope fine grid, which does not resolve the carrier and so cannot form
${\rm Re}\,\mathcal E$ itself. Every term with positive support is kept.

**Carrier lattice.** The carrier factors $e^{\pm i\omega_0t}$ are periodic on the time
window only if $\omega_0$ is an integer multiple of the frequency spacing
$\delta\omega=2\pi/T$. Today's envelope grid puts $\omega_0$ at bin zero of its offset
axis but does not make it commensurate. An incommensurate carrier puts a phase jump at the
window's wrap; the error is of the size of the field there, negligible for a pulse that
vanishes at the edges, and today's third-harmonic envelope runs live with it. Moving
$\omega_0$ to the nearest commensurate value is harmless, so construction does that and
reports the shift; Phase 0 measures the error of not doing so on the existing envelope
route, and nothing is refused on this ground (Q4).

**Frame.** A moving frame that subtracts only $\beta_1\omega$ leaves every resonant
frequency sum unchanged. A constant phase $\beta_0$ does not: it adds
$e^{\pm i\beta_0z}$ factors to the quadratic source, a false mismatch. The THG frame
already subtracts only $\beta_1\omega$; the crystal route uses it on both grids, and the
choice is declared as "this run mixes carriers" rather than borrowed from a flag named for
third harmonics. The frame is common to both branches and all frequencies: their
difference is physics. Its reference is explicit: $\beta_1=\partial_\omega k_{z,j}$ of a
named branch $j$ at a named frequency, at $\mathbf q=0$, or a group delay per length given
directly (§5). With group-velocity mismatch of order 100 fs/mm between the bands of a
crystal run, the reference decides where each band sits in the window, so it is recorded
in the output. A transverse shear frame (subtracting $\mathbf g\cdot\mathbf q$ as well) is
exact for the same reasons but is not part of this proposal (§10,
[#959](https://github.com/LupoLab/solprop/issues/959)).

**Sample mask.** The maps are defined on a fixed mask $M(\omega,\mathbf q)$, built at
translation: the active band; both forward roots real, with $k_{z,j}$ above a stated
fraction of the branch's cutoff; and the forward and backward pairs separated by a stated
margin. Off $M$, $F_E=0$ (no field is synthesised there and no source is projected there)
and $D$ is the evanescent attenuation cap the separable route uses, so anything that
reaches those samples decays and nothing drives them. Generated light that would populate
samples outside $M$ (an idler beyond the band, a sum frequency above it, a harmonic beyond
the cutoff fraction) is therefore not generated. In particular, intrapulse
difference-frequency generation drives every bin from zero up to the bandwidth, and its
source below the active band ($\omega\le\omega_{\min}/2$) is dropped; that is the
intended model here, since optical rectification is out of scope.

This truncation does not break energy conservation. The back-action of a source on the
field needs a field at the same sample, and off $M$ there is none, so those samples
contribute nothing to the energy identity of §4.8; the masked model is conservative. (The
first AI review, R6, said otherwise; the re-review's S2 corrected it, with a numerical check
in which 87 % of the source fell off the mask and energy was conserved to rounding.) What
the mask changes is the physics modelled, so it is reported, not policed: a recorded
diagnostic of $\widetilde{\mathbf P}$ alone, split by where it lands (below the active band,
above it, beyond the cutoff in $\mathbf q$), relative to the part on $M$. Whether it warns,
and at what level, is decided from the Phase 1 measurements on the use cases of §2.1;
nothing stops a run on it.

**Resolution.** A real quadratic product reaches twice the highest frequency present, so
the fine temporal grid must hold that support before cropping. The same holds in
transverse wavevector: two populated wavevectors sum. Temporal padding does not prevent
transverse aliasing; the transverse product is padded, or the populated band is admitted
only with a demonstrated margin, in both axes. The mask excludes zero frequency: nothing
divides by it or replaces a missing index by vacuum.

#### 4.7 An isotropic Kerr term

An isotropic, instantaneous third-order response with a scalar
$\chi^{(3)}$ (m²/V²) is

$$
\mathbf P^{(3)}=\varepsilon_0\chi^{(3)}(\mathbf E\cdot\mathbf E)\,\mathbf E ,
$$

evaluated on the three-component physical field $\mathbf E=F_E\,a$, never on the
branch amplitudes or on the two transverse components alone. It is conservative (its
energy density is $\tfrac14\varepsilon_0\chi^{(3)}(\mathbf E\cdot\mathbf E)^2$), so it
leaves the lossless energy budget of §4.1 intact, and it adds into the same polarisation
that the source $\tfrac{i\omega}{2\varepsilon_0c}F_E^T\widetilde{\mathbf P}$ projects (optics convention, §4.3). A crystal's third-order response is anisotropic (BBO's
is discussed by Bache et al. [7]); the isotropic form is an approximation, named as such
in the interface and the output, and the anisotropic tensor is a follow-up.

For a linearly polarised wave of index $n$, with $E=\tfrac12(Ae^{i(kz-\omega t)}+{\rm c.c.})$
and $I=n\varepsilon_0c|A|^2/2$, the self-phase index change is $n_2I$ with

$$
n_2=\frac{3\chi^{(3)}}{4\varepsilon_0cn^2},
$$

so a quoted $n_2$ converts with the index of the branch it was measured on, which the
input records. The intensity relation assumes $\mathbf E\perp\mathbf k$; on an
extraordinary branch it is not, the intensity is $\varepsilon_0c|a|^2/2$ in the branch amplitude, and the conversion is exact
only to order $\rho^2$ in the walk-off angle. The input records the branch and the
conversion states this. (The drafting agent derived this on 2026-12-01 from the phasor of
$(\mathbf E\cdot\mathbf E)\mathbf E$ at $\omega$, $\tfrac34\varepsilon_0\chi^{(3)}|A|^2A$.)
The coefficient must be the **intrinsic** electronic response. A measured $n_2$ of a
quadratic crystal can include the cascaded χ⁽²⁾ phase of §4.5, which this route computes
from the propagated harmonic; using such a value would count cascading twice [7].

On the envelope grid, $(\mathbf E\cdot\mathbf E)\mathbf E$ expands with
$E=(\mathcal E+\mathcal E^*)/2$ into products at $+3\omega_0$ ($(\mathcal E\cdot\mathcal
E)\mathcal E$), at $+\omega_0$ ($(\mathcal E\cdot\mathcal E)\mathcal E^*$ and
$2(\mathcal E\cdot\mathcal E^*)\mathcal E$), and their conjugates. A product with two
conjugated factors has support $\omega_c-\omega_a-\omega_b$. On this route the populated
band always spans an octave (a fundamental and its harmonic), so this support reaches
positive frequencies and the term is kept under the projection of §4.6, like every other
term with positive support; the definition is the exact statement of §4.6,
$P_A=e^{i\omega_0t}\,2\Pi_+[\mathbf P({\rm Re}\,\mathcal E)]$.

**The full cubic, always.** The terms of the expansion are not independent. The
third-harmonic product $(\mathcal E\cdot\mathcal E)\mathcal E$ and the doubly conjugated
products that land on the fundamental are the two halves of one exchange,
$\omega+\omega+\omega\leftrightarrow3\omega$, and the energy identity of §4.8 holds only for
the pair. The additional AI review (T1) shows it with two tones at $\omega$ and $3\omega$:
dropping the third-harmonic product alone leaves a net energy rate of $+3/4$ in scaled
units, with no aliasing, absorber or stepper involved. Unlike the existing envelope Kerr
response, the crystal route therefore has no third-harmonic switch: it always evaluates the
positive-frequency part of the full real cubic, on both grids, and the carrier lattice of
§4.6 applies to the $e^{\pm 2i\omega_0t}$ factors as well. A reduced interaction, with its
own conservation and parity tests, is a follow-up. A cubic product reaches three times the
highest populated frequency, which sets the fine temporal support and the transverse
product margin when the Kerr term is present; content beyond the mask is not generated and
costs no energy (§4.6).

#### 4.8 Flux and energy

The cycle-averaged axial flux of the analytic fields is

$$
S_z=\tfrac12{\rm Re}\left[\mathcal E_x\mathcal H_y^*-\mathcal E_y\mathcal H_x^*\right],
\qquad U=\int dt\,dA\,S_z .
$$

In a transparent medium two forward modes of distinct $k_z$ carry no cross flux
($J$-orthogonality, §4.3), and the domain admits no degeneracy. With the equal-flux
normalisation of §4.3 the spectral energy is therefore $\tfrac{\varepsilon_0c}2\sum_j|a_j|^2$
at every $(\omega,\mathbf q)$, with the existing Parseval weights and temporal factors; a line gives
J/m and a plane wave fluence in J/m². Multiplying a vacuum energy by one carrier index does
not give this; nor does SEP 34's scalar admittance, which the crystal route does not use.

**The energy identity.** From the projected equation of §4.3, sample by sample,

$$
\partial_z\,\frac{\varepsilon_0c}{2}\sum_j|a_j|^2=-\frac{\omega}{2}\,{\rm Im}\!\left(\widetilde{\mathbf E}^*\cdot\widetilde{\mathbf P}\right),
\qquad \widetilde{\mathbf E}=F_E\,a .
$$

Summed over all samples (only those on the mask contribute, since $\widetilde{\mathbf E}$
vanishes elsewhere), the right side is the pulse integral of
$\mathbf E\cdot\partial_t\mathbf P$, which vanishes for a Kleinman-symmetric χ⁽²⁾ (§4.1)
and for the isotropic Kerr term (§4.7). Energy conservation is therefore exact for the
forward model with $\mathbf P$ evaluated on $F_Ea$, with the mask, up to two named
departures: aliasing of the products (§4.6, resolution) and the absorbers (§6.3). The identity is a test row in §7, per sample and in total.

#### 4.9 Material inputs

The route needs, for the chosen crystal:

- two or three principal permittivities $\varepsilon_a(\omega)$ in one principal frame
  with stated handedness, covering every populated frequency, from optmat per-axis models
  or user models;
- a χ⁽²⁾ (or $d$) tensor in that frame, in SI units, with its form named, and its
  source: citation, reference wavelengths, and whether each sign was measured or set by
  convention;
- the orientation $R$.

Group index, walk-off, phase-matching angles and $d_{\rm eff}$ are derived, never
supplied; measured values of them are validation data. The curated BBO and LBO records
that will replace the user-supplied tensor and frame belong in optmat (a crystal record
with point group, signed frame, per-axis models, tensor and one identity). This proposal
does not depend on them, and transcribes no BBO or LBO tensor coefficients. Examples and
tutorials take their tensors from cited sources, with the citation in the example.

For orientation, the published BBO coefficients illustrate the data's limits: Shoji et
al. measured $|d_{22}|$ absolutely at several second-harmonic wavelengths and $d_{33}$,
$d_{31}$ and $d_{15}$ only relative to it, at 1.064 µm [6]. LBO's tensor needs the same
tracing to its primary measurements [10, 11]. Signs, and the frame they refer to, must be traced
to primary sources before a default is written (Bache et al. discuss the BBO sign trail
[7]).

### 5. Proposed interface

Names are provisional; the implementation follows the existing frozen-dataclass and
`Simulation` patterns, and acceptance settles them.

| Object | Contract |
|---|---|
| `CrystalMedium` | Principal-axis permittivity models (two or three), the principal frame's handedness, a χ⁽²⁾ tensor in that frame with its form (`"d"` or `"chi2"`), its provenance, and an explicit `symmetrise=False`; optionally an isotropic intrinsic `chi3` (m²/V²) with its provenance and the branch a quoted $n_2$ was measured on (always the full cubic, §4.7); validated once |
| `CrystalOrientation` | A proper 3×3 rotation, or three angles in rad under one documented convention |
| `Simulation.from_crystal` | Medium, orientation, length (m), temporal grid, transverse grid (`FreeGrid`, `LineGrid`, or the plane-wave case), launch, frame and backend, with the existing run and output interface |
| `CrystalFrame` | The moving frame's reference (§4.6): a branch and a wavelength, at $\mathbf q=0$, or a group delay per length (s/m). Defaults to the launch's branch at the grid's reference wavelength when the launch has one branch; required, and refused by name when missing, when it has two |
| Launch | Laboratory $x$/$y$ fields inside the crystal, projected on the forward branches by the 2×2 inverse of the transverse rows of $F_E$ at each sample; energy normalised by $\tfrac{\varepsilon_0c}2\sum|a|^2$ (J, J/m or J/m²); branch-aware helpers (`ordinary`, `extraordinary`, `slow`, `fast`) that keep the frequency-dependent eigenpolarisation |
| `crystal_phase_matching` | Roots in an interval of angle, with branches, $\Delta k$, walk-off, group-velocity mismatch and sensitivities |

```text
medium = CrystalMedium(
    permittivity=(eps_o, eps_o, eps_e),          # per-axis models, principal frame
    chi2=d_bbo, form="d", source=bbo_reference,  # 3x6, m/V, cited
)
orientation = CrystalOrientation.from_angles(theta=0.51, phi=0.52, psi=0.0)
simulation = Simulation.from_crystal(
    medium=medium, orientation=orientation, length=1e-3,
    grid=field_grid, transverse=line_grid,
    launch=CrystalLaunch.branch("ordinary", pulse, energy_per_width=2e-6),
    frame=CrystalFrame.branch("extraordinary", wavelength=400e-9),
    backend="native",
)
result = simulation.run()
```

Refused, by name, at construction: a rotation that is not proper; a tensor that is not
symmetric within tolerance unless `symmetrise=True`; a frequency in the active band
outside a model's range; a launch with content outside the sample mask (§4.6);
insufficient temporal or transverse product support; a degeneracy of the forward roots
in the domain, or a sign rule that would be ambiguous (§4.3); a radial grid; a missing
frame reference for a two-branch launch; any response other than the χ⁽²⁾ tensor and the
medium's isotropic Kerr term (Q5); a third-harmonic switch on that term (§4.7); the
polarisation taper (§6.4); any noise model (Q6); and the statistics, absorbers and
options §6.3 lists as refused.

**Output.** The raw output is the state: the branch amplitudes on the grid, equal-flux
normalised, so energy and spectra are recovered from a file without any map. Beside them
the file stores what rebuilds the maps: the principal permittivities sampled at the grid's
frequencies (tables, since a user callable is not reconstructible), the orientation, the
grid, the mask's parameters, the frame, and the identifier of the gauge and labelling rule
of §4.3, which the resume hash includes; a resume or read under another rule is refused. The results interface returns
laboratory fields $(E_x,E_y,E_z)$ through $F_E$, rebuilt by the same `solprop.crystal`
function that translation used, on the host; the backend never forms laboratory fields.
The output also records the tensor and its provenance and the flux convention, and older
processing refuses a crystal file rather than computing a scalar energy from it.

### 6. Implementation strategies

#### 6.1 Layers

Physics (`solprop.crystal` and `solprop.nonlinear.quadratic`): the medium, orientation,
tensor validation and rotation, the 4×4 system and the forward-mode solver, the analytic
limits and the phase-matching helper. Translation: `CrystalRoute` and its tables, the
mask, the dense operator, admission (support, cutoff, conditioning, memory). Output: the
laboratory conversion and the file record. Backends: arrays only; they
never evaluate a material model, solve an eigenproblem or find a root. No new dependency:
NumPy and SciPy cover the decompositions and the reference solutions.

#### 6.2 The state and the linear step

Two options for the state, compared on what the line and Cartesian kinds carry today: a
separable operator only, with no array of size `n_modes*n_omega` (§3). Neither option
reuses an existing linear leaf on those kinds.

| Option | Linear step | Nonlinear step | Assessment |
|---|---|---|---|
| Laboratory $(E_x,E_y)$ | A 2×2 block $U{\rm diag}(e^{ik_{z,j}\Delta z})U^{-1}$ per sample: a new non-diagonal leaf on spatial kinds, its exponential inside the interaction picture, and a singular-$U$ refusal | $F_E$ on the laboratory state, through $U^{-1}$ | Saved meaning kept inside the kernel; four complex numbers per sample for the block, plus $U^{-1}$ for the source; a new kind of linear step in both backends |
| **Branch amplitudes $a_j$** (recommended) | A dense constant diagonal $D$ over `(n_modes, n_pol, n_omega)`, the form the radial kind already carries (`phi_constant`) | $F_E$ and $\tfrac{\omega}{2\varepsilon_0c}F_E^T$ act on $a$ directly | Admits on the line and Cartesian kinds a representation the backends already execute radially; two complex numbers per sample; the laboratory field is formed only at the launch and output boundaries, on the host |

The branch basis still wins, but not because it needs "no new linear machinery": it needs
the dense constant representation admitted on two more kinds, which the backends already
execute for the radial kind, instead of a non-diagonal step that nothing executes today.
With branch amplitudes the kernel's `(n_modes, n_pol, n_omega)` state is reinterpreted on
this route only: `n_pol = 2` indexes the two forward branches. The interaction-picture
steppers are unchanged.

**The kernel's convention.** §4 is written in the optics convention. Behind the seam the
kernel uses the other one (`conventions.md` §2): plane waves $e^{i(\omega t-\beta z)}$, the
conjugate spectrum in time, and a stored transverse axis $\mathbf k^{(s)}=-\boldsymbol\kappa$,
where $\boldsymbol\kappa$ is the physical transverse wavevector. No scalar route has had to
care about the last of these, because a scalar $k_z$ is even in $\mathbf q$. A crystal's is
not: $k_z(\mathbf q)-k_z(-\mathbf q)$ is the walk-off, of order $10^{-2}k_0$ for the
re-review's test tensor, so a table evaluated at $\mathbf k^{(s)}$ instead of
$\boldsymbol\kappa$ sends every beam the wrong way. The tables the seam carries are
therefore, at the stored column $\mathbf k^{(s)}$ and frequency $\omega>0$:

$$
D_j=-i\left(k_{z,j}(\omega,-\mathbf k^{(s)})-\beta_1\omega\right)-(\text{rates})/2,\qquad
F_E^{\rm int}(\omega,\mathbf k^{(s)})=F_E(\omega,-\mathbf k^{(s)}),
$$

with the source $-\tfrac{i\omega}{2\varepsilon_0c}F_E^{{\rm int}\,T}\widetilde{\mathbf P}$ on the
internal spectrum ($F_E$ is real, §4.3, so the conjugation of the internal convention acts
on the amplitudes only), and the carrier factors of §4.6 conjugated. On a field grid the
frame term is $\beta_1\omega$ through the origin and no $\beta_0$ is removed, as
`conventions.md` §2 already states for field grids. The walk-off row of §7 asserts the
direction in laboratory coordinates.

Off the mask $D$ is the evanescent attenuation cap; the transverse safety ramp's
`kperp_rate/2` per column and the spectral collar's `spectral_rate/2` per frequency are
subtracted, folded in at translation exactly as the radial kind folds them in, and the two
rate vectors are kept in the tables for `absorbed_power` (§6.3). What changes in the
contract (`kernel-contract.md` §1 and §3, and §9 below):

- `PropagationProblem.validate`: the crystal route variant (§6.3) carries
  `phi_representation="constant"` with `phi_constant` on its line and Cartesian kinds; the
  "requires a constant separable operator" rule stays for the scalar kinds.
- The exponent budget: bounds read off the dense table, the constant-table extremes of
  `Re D` that `translate.radial.radial_rate_bounds` already computes, generalised to the
  crystal kinds; the refusal names the crystal operator.
- `propagator_mode`: on this route `"auto"` resolves to `"recompute"`, which forms
  $\exp(hD)$ from `phi_constant` per stage. Today the reference resolves `"auto"` to
  `"tabulate"` for any dense operator under the Runge–Kutta march
  (`numpy_ref/backend.py`), which would hold six exponent volumes; that rule changes for
  this route. `"tabulate"` is admitted only under the low-storage march, as on the free
  kinds (`translate/problem.py`).
- The transverse ramp: no `kperp_rate` field on the crystal route; the ramp is in $D$.
- Free geometry without a separable operator: both backends use
  `linear.separable is not None` to mean "free geometry" (in `backends/memory.py`,
  `backends/ledger.py`, `backends/records.py`, `numpy_ref/source.py`,
  `numpy_ref/statistics.py`, and about 36 lines of the native Python layer). Each such test
  becomes a test of the route variant, so that a crystal route takes the node-chunked
  free-space paths with a dense operator.
- The split temporal collar (`split_crossing`, `kernel-contract.md` §1), the default on
  free-space routes: each bin's walk-off bucket is formed from the dense operator's group
  delay, $\partial_\omega{\rm Im}\,D$, the fastest of the two branches and of the columns,
  as a coupled flow's channels are today.
- The plane-wave case (Q1): `LineGrid`, `FreeGrid` and `SpatialGeometry` refuse fewer than
  two transverse samples. The crystal route admits a one-column line geometry at
  $\mathbf q=0$, reporting fluence, with the measure recorded in the output; the scalar
  kinds keep the minimum.
- Both backends: `_refuse_unsupported` admits `phi_constant` beside a crystal route on a
  line or Cartesian geometry, and the dense path's indexing is checked for the transverse
  column order (x fastest).

Storage: one more state-sized complex volume (two complex numbers per sample).

#### 6.3 The route, its measure, and every consumer of the rows

The crystal problem is a **new route variant**, `CrystalRoute`, in the route union, rather
than a component on `SpatialRoute` (this settles Q7). `SpatialRoute` requires a
`FluxPlan` whose base is a separable operator, and every scalar-route consumer reads its
admittance; a crystal has neither. `CrystalRoute` carries the transform with its spatial
geometry (kind line or Cartesian, or the one-column plane-wave case), the transverse
absorber design, and a `CrystalTables` leaf: $F_E$ (real, 3×2 per sample, §4.3), the
mask $M$, the frame's $\beta_1$, the spectral collar's and the ramp's rate vectors, and the
gauge rule's identifier. The two $k_{z,j}$ are not stored: they are $-{\rm Im}\,D+\beta_1\omega$.
With equal flux the plane measure is the common $\varepsilon_0c/2$ measure on branch
amplitudes with the existing Parseval weights, so no admittance table replaces `FluxPlan`.

The absorbers and the edge monitor below act on $a_j$ across samples, so they depend on
the gauge and labelling rule of §4.3; under that rule $a_j(x)$ of a smooth beam is
localised where the beam is.

Branch amplitudes transformed to $(t,x,y)$ are not a field: the eigenvectors depend on
$\mathbf q$. Every consumer of the stored rows is therefore either redefined or refused:

| Consumer | On the crystal route | Exact? |
|---|---|---|
| `energy`, `spectral_flux`, `beam_spectrum`, `region_spectrum` (boxes of transverse wavevector); new per-branch energy and spectrum | $\tfrac{\varepsilon_0c}2\sum|a_j|^2$ with Parseval weights, per sample | Exact (equal flux) |
| `energy_window`, `peak_power`, `peak_power_window`, `peak_power_total`, `analytic_flux` | Per transverse column, synthesise $\mathcal E=F_Ea$ and $\mathcal H$ from $\mathbf k_j\times\mathbf e_j/(\omega\mu_0)$, inverse temporal transform, $S_z(t)$ summed over columns (transverse Parseval); no transverse transform | Exact for the analytic fields |
| `aperture_spectrum`, `aperture_on_axis_spectrum` | Refused by name: far-field apertures describe propagation outside the crystal, which needs the exit face (#955) | — |
| `peak_intensity`, `on_axis_intensity`, `on_axis_spectrum`, `fwhm_r`, `beam_radius` | Synthesise $\mathcal E$ and $\mathcal H$ in real space; intensity is the local $S_z$, not $\varepsilon_0cn|E|^2/2$ | Exact for the analytic fields; "axis" is the laboratory $z$ axis through the window centre |
| `absorbed_power` | Its five entries (`spatial.ABSORBED_CHANNELS`) keep their meaning and units: the energy per metre of propagation each channel removes at the plane (J/m for a Cartesian beam, J/m² per width on a line, J/m³ per area for a plane wave), formed from per-sample power rates in 1/m. `spectral` uses the spectral collar's rate vector and `transverse` the ramp's, each $\tfrac{\varepsilon_0c}2\sum{\rm rate}\,|a_j|^2$ with the Parseval weights; `evanescent` from the cap off the mask, which is zero at an accepted plane because the mask is re-applied (below); `material` zero (transparent crystal); `custom` refused (loss is out of scope, #957). The node collar and the temporal absorber remove energy in finite steps, not at a rate at a plane, and are not folded into any entry: a new statistic, `absorbed_energy`, reports the energy each has removed since the launch, in J, J/m or J/m² as the geometry gives | Exact (equal flux); one single-channel excitation per mechanism checks its slot and normalisation (§7) |
| Plasma and ionisation statistics | Refused by name | — |
| Spectral collar, transverse safety ramp | Folded into $D$ (§6.2) | Passive by construction |
| Transverse collar on the nodes (`absorber_rate`, SEP 40) | Applied to each branch's amplitude after the inverse transverse transform, $-\tfrac12\,{\rm rate}\,a_j$, inside the nonlinear evaluation; the result is transformed back and the full mask $M(\omega,\mathbf q)$ applied before it enters the stage | Passive in the energy norm by Parseval; not a local field absorber, since $a_j(x)$ is not the field; its reflection qualified as SEP 40's is |
| Temporal absorber, either scheme | Applied to each branch's amplitude in time, per column; then the full mask $M$, in place of the frequency-only active mask the scalar routes re-apply | Passive in the energy norm by Parseval; same caveat |
| Mask after absorbers | A multiplication in $x$ or $t$ convolves in $\mathbf q$ or $\omega$ and can move amplitude off $M$, where $F_E=0$ and the raw sum would count energy that E × H does not contain (additional AI review, T4). Every absorber update is therefore followed by $M$; the amplitude it removes is counted with that absorber in `absorbed_energy` | Raw $\tfrac{\varepsilon_0c}2\sum|a_j|^2$ equals reconstructed E × H energy at every accepted plane |
| Boundary monitor, temporal and transverse edges | Reads $\tfrac{\varepsilon_0c}2|a_j|^2$ in the edge cells, under the gauge rule | A guard, not a statistic |
| Mask diagnostic (§4.6) | Recorded share of $\widetilde{\mathbf P}$ landing below the band, above it, and beyond the cutoff in $\mathbf q$ | A diagnostic; no stop |
| Noise, dense observation | Noise refused (Q6); dense observation admitted with the conversion below | — |
| `Observation` and saved fields | Branch amplitudes are the raw output; laboratory fields formed on the host by the output layer through $F_E$ (§5) | Exact |

$F_H$ is never tabulated: it is formed from $F_E$ and $k_{z,j}$ where a statistic needs it.
The scalar route's real-space intensity convention ($\varepsilon_0cn|E|^2/2$) is never used.

#### 6.4 The nonlinear evaluation and the seam

One evaluation:

1. Synthesise the three electric components, $\widetilde{\mathbf E}=F_E\,a$, per sample.
2. Inverse transverse transforms, then inverse temporal transforms, to three real
   components (or three complex envelopes) on the fine grid.
3. Contract the laboratory tensor (rotated once, at translation) with the six products;
   on the envelope grid, form the two carrier terms of §4.6. Add the isotropic Kerr term
   of §4.7 on the same three components, when present, into the same polarisation.
4. Forward transforms of the three components, the projection to positive frequencies,
   and, on the mask, the kernel source
   $-\tfrac{i\omega}{2\varepsilon_0c}F_E^{{\rm int}\,T}\widetilde{\mathbf P}$ of §6.2 (its optics
   form is $+\tfrac{i\omega}{2\varepsilon_0c}F_E^T\widetilde{\mathbf P}$, §4.3); the share of
   $\widetilde{\mathbf P}$ off the mask is accumulated for the diagnostic when it is
   requested. The existing polarisation taper (`omega_window`,
   `assemble(..., polarisation_taper=True)`) is refused on this route: it weakens the drive
   at a populated harmonic while leaving its back-action on the fundamental at full
   strength, so the two energy-transfer rates of §4.5 no longer cancel with every absorber
   off (additional AI review, T8).

The seam carries `CrystalRoute` and `CrystalTables`: $F_E$, the mask, the rate vectors,
the laboratory tensor (3×6 real) and the Kerr coefficient, beside the dense `phi_constant`.
The pass follows the existing free-space pattern (`numpy_ref/source.py`, SEP 22): the
transverse inverse transforms on the coarse frequency grid into scratch, then the temporal
transforms and the response in node chunks; the products need transverse padding, which
the scalar pass does not have (#216). The Kerr term adds no transforms. The existing Kerr response is not reused on this route,
because it acts on the stored rows, which here are branch amplitudes; the crystal pass
owns the term. The seam change rewrites the frozen tables of
`tests/backends/test_driver.py` and adds a release-note fragment, in the phase that
introduces it. Each backend's `_refuse_unsupported` refuses the route until it prepares it.

#### 6.5 Memory and time

**Memory.** Per $(\omega,\mathbf q)$ position: the real $F_E$ is six real numbers, so the
tables are 48 B ($k_{z,j}$ is not stored, §6.3); the dense $D$ is 32 B and the state 32 B.
The default Runge–Kutta march (a seven-stage 5(4) pair) holds about nine state volumes
(stages, state and error); this is an estimate, to be read from the memory ledger in
Phase 1. The nonlinear pass follows the free-space pattern of §6.4: it never holds a
fine-grid volume, only the three electric components on the transversely padded coarse
grid, overwritten in place by the polarisation one node chunk at a time, plus a bounded
chunk. With twice each transverse axis that is three state volumes on a line and six on a
Cartesian grid; without padding, one and a half.

| Grid (columns × frequencies) | State | Tables | $D$ | Stepper (≈9 states) | Nonlinear scratch, padded (unpadded) |
|---|---|---|---|---|---|
| line, 256 × 2049 | 16 MiB | 24 MiB | 16 MiB | 144 MiB | 48 MiB (24 MiB) |
| Cartesian, 64 × 64 × 1025 | 128 MiB | 192 MiB | 128 MiB | 1.1 GiB | 768 MiB (192 MiB) |
| Cartesian, 256 × 256 × 2049 | 4 GiB | 6 GiB | 4 GiB | 36 GiB | 24 GiB (6 GiB) |

Allocation arithmetic (the drafting agent's, 2026-12-01, on the pattern the re-review
described), not recommended grids. Line and small Cartesian problems fit a workstation;
the stepper's registers dominate large Cartesian ones, then the padded scratch, then the
tables. Large Cartesian runs are admitted or refused by the memory ledger; Q8 is about the
tables alone. The tables are built in bounded tiles at translation and counted in the
ledger.

**Translation time.** One 4×4 eigenproblem per position in the domain: from about
$5\times10^5$ (line) to $1.3\times10^8$ (large Cartesian), solved batched with NumPy in
tiles, plus the degeneracy and sign checks of §4.3. Phase 0 measures the rate; until then
the cost of the largest case is not known.

**Steps.** On a carrier-resolved grid every product is present, not only the
phase-matched one, and in the interaction picture each oscillates at its own $\Delta k$.
For BBO at 800 nm the non-phase-matched o + o → o harmonic has
$\Delta k=2\omega[n_o(2\omega)-n_o(\omega)]/c\approx5.1\times10^5$ m⁻¹, a coherence length
$\pi/\Delta k\approx6.2$ µm (computed by the drafting agent from optmat's BBO model,
Tamošauskas et al. [12]; 12.4 µm at 1030 nm). The fastest product is set by the highest
band the mask admits: when the grid holds the third harmonic, the cascaded
ω + 2ω → 3ω products at the 800 nm type I angle have coherence lengths of 1.4 µm
(o + e → o) and 2.3 µm (o + e → e) (computed by the re-reviewer from the same models). The
cascaded phase that §4.5 says "emerges from the propagated harmonic" requires these
products to be resolved: steps of the order of a micrometre or less, $10^3$ or more per
millimetre, each with seven evaluations of the pass (six on native, which reuses the last
stage, `stepper.md` §2). This is independent of how the controller's norm is chosen (Q9): a
norm that does not see the weak mismatched bands takes longer steps and gets their phase
wrong, which the mixed-process test of §7 detects. Phase 1 measures the step count for the
use cases of §2.1.

**Time per evaluation.** The contraction is $O(M_f)$ on the fine grid; the cost that
matters is the transforms. Three components instead of two, and twice each transverse
axis for the products, make the pass about three vector Kerr passes on a line and six on
a Cartesian grid. The physics adds to it: the harmonic or idler band widens the grid,
walk-off and noncollinearity widen the transverse window, and the mismatched products
shorten steps. Benchmarks follow `benchmarks.md`: ten steps, both grids, line and small
Cartesian, translation reported separately.

#### 6.6 Backends

`numpy_ref` first, as the oracle; native CPU after, with the same route and the same
order of operations, validated against it within summation bounds (one linear application,
one nonlinear evaluation, one step, eight steps, each statistic, a short run). The
eigenproblems run at translation, in Python, for both backends. GPU qualification follows
the standing policy of `backends.md`, later.

#### 6.7 Cost

An estimate, to be compared with `poe size` at Final: about 3400–5150 lines of code, by
part:

| Part | Lines of code |
|---|---|
| Physics: medium, tensor, modes, maps, gauge rule and optic axes, analytic limits, phase matching with tangential roots | 900–1400 |
| Translation: `CrystalRoute`, tables, mask, dense operator admission and exponent budget | 800–1100 |
| Statistics, absorbers and monitor on the crystal route, `absorbed_energy` (§6.3) | 350–550 |
| Interface, output and processing (launch, laboratory conversion, file record) | 400–600 |
| `numpy_ref` | 300–450 |
| native | 650–1050 |

with 1600–2400 lines of docstrings and 4000–6000 lines of tests. The isotropic Kerr term
accounts for about 150–300 lines of code and 300–500 of tests. The main uncertainties are
the native route and the statistics; the first estimate (2200–3300 lines of code) omitted
the operator admission and the consumers of §6.3.

### 7. Verification and validation

Three questions stay separate: whether the discrete code solves its equations (parity,
convergence), whether the forward model is adequate (Maxwell checks), and whether a
material record describes a crystal (data validation, mostly optmat's).

| Test | Reference or invariant | Quantity; what sets the tolerance |
|---|---|---|
| Contraction | Explicit 3×3×3 sum; one- and two-tone expansions | Full $\mathbf P$ with mixed factors; operation-count rounding |
| Rotations | Rotating fields, tensor and geometry together | Laboratory observables invariant; norm and conditioning bound |
| Symmetry | Point-group operations on the user tensor | Forbidden entries; Kleinman check and its tolerance |
| Modes | The 4×4 system against $Q\varepsilon^{-1}Q$ and the Maxwell nullspace; isotropic, uniaxial ($n_o$, $n_e$ limits) and biaxial cases, on the physics module (the degenerate ones cannot pass the public constructor, §4.3) | Roots, E/H residuals, flux sign, and the forward subspace where roots coincide; backward error times condition number |
| Near degeneracy | Samples just inside the degeneracy margin of §4.3 | $J$-form left vectors against the inverted eigenvector matrix; the margin's conditioning bound holds |
| Walk-off and diffraction | Gaussian centroid against $-\nabla_{\mathbf q}k_zL$, its direction in laboratory coordinates against $\mathbf S_\perp/S_z$ from the eigenvectors (§6.2, kernel convention); width against the Hessian | Taylor remainder plus window and sampling error |
| Delay | Narrowband arrival against $\partial_\omega k_zL$ | Taylor and window error |
| Scalar limit | Isotropic collinear source prefactor and $|\mathbf e|^2=1/n$ at equal flux (§4.3), on the physics module; end to end, a diagonal biaxial medium at normal incidence driven along one principal axis, whose roots are distinct | Exact to rounding |
| Real maps | $F_E$ real on random rotated biaxial samples at oblique $\mathbf q$ | Imaginary part zero to rounding |
| Gauge and labelling | Tables re-signed per sample at random: laboratory output with absorbers off unchanged; the rule's tables rebuilt from the file equal the run's | Rounding |
| Anchor | Saved amplitudes held fixed and the eigensolver's signs reversed on read, at the anchor included: complex laboratory fields and the relative phase of a coherent two-branch launch unchanged; both frame options (a named branch and wavelength between grid bins, and a direct group delay) | Rounding |
| Degeneracy refusal | Through the public constructor: an isotropic medium; a uniaxial crystal at $\theta=0$; an optic axis inside the cone but between angular FFT bins; BBO's zero-birefringence wavelength inside the band | Exact refusal, naming direction and frequency |
| Source identity | The forward rows of $V^{-1}C$ after flux normalisation against $\tfrac{\omega}{2\varepsilon_0c}F_E^T$, random rotated biaxial $\boldsymbol\varepsilon$, oblique $\mathbf q$ (§4.3); one complex source evaluation in both conventions, optics $+i$ and kernel $-i$ at $-\mathbf k^{(s)}$ (§6.2), against the directly projected Maxwell system | Backward error times condition number; a conversion test alone cannot tell the two signs apart |
| Energy identity | $\partial_z\tfrac{\varepsilon_0c}2\sum|a_j|^2$ against $-\tfrac\omega2{\rm Im}(\widetilde{\mathbf E}^*\cdot\widetilde{\mathbf P})$ per sample, for one evaluation (§4.8) | Rounding |
| Mask | Content placed off the mask is not driven and decays; the diagnostic's shares against a direct sum | Exact; rounding |
| Undepleted SHG, SFG | sinc² law and the SFG solution, versus length and mismatch | Complex amplitude; envelope and depletion bounded separately |
| Focused SHG | The Gaussian-beam integral $J$ of §4.5 [5], by quadrature over the crystal's own length: o + o → e at $\theta=90°$ in a synthetic, weakly birefringent uniaxial medium, undepleted, with a pulse long enough that the harmonic power follows $P_1(t)^2$; line geometry with the transverse axis normal to the optic axis, and Cartesian; mismatch of both signs, and $L/b$ from the plane-wave limit through the optimum at 2.84 | Harmonic energy, and the complex on-axis amplitude with its Gouy phase; the asymmetry in the sign of $\Delta k$ fixes the sign of diffraction against that of the mismatch in the kernel convention (§6.2). Tolerance from the paraxial terms $(\lambda/\pi w_0)^2$, $\Delta k/k_1$, the pulse's bandwidth and group-delay mismatch, and on Cartesian the harmonic's diffraction anisotropy $n_e^2/n_o^2-1$ |
| Focused SHG with walk-off | Boyd and Kleinman's $h(\sigma,B,\xi)$ of §4.5 [18], by quadrature: critically phase-matched o + o → e in a synthetic, weakly birefringent uniaxial medium, undepleted, quasi-continuous as in the row above; Cartesian, and line with the transverse axis in the walk-off plane; $B$ from 0 to about 4 at fixed $\xi$, both signs of $\sigma$ and of $\rho$, and the large-$B$ form $\sqrt\pi\tan^{-1}\xi/(2B\sqrt\xi)$ | Harmonic energy; at $B=0$ equal to the row above. Tests the walk-off of the generated wave inside a nonlinear run, where the walk-off row tests only linear propagation. Tolerance from the paraxial terms, $\rho^2$, the pulse's bandwidth and group-delay mismatch, and the harmonic's diffraction anisotropy, of the order of the birefringence |
| Depletion | High-accuracy coupled-wave ODE [1] | Amplitudes, phases and Manley–Rowe invariants; ODE tolerance below the tested error |
| OPA | Analytic gain with mismatch; phase-sensitive degenerate case | Signal gain, idler phase |
| Cascading | Large-mismatch asymptotic phase, both signs | Phase and its $1/\Delta k$ scaling |
| Mixed processes | A phase-matched and a strongly mismatched process in one carrier-resolved run (type I SHG with the o + o → o product present) | Conversion of the matched process, and the mismatched phase against its $1/\Delta k$ value; detects a step controller that does not resolve the weak band (§6.5) |
| Isotropic Kerr | With χ⁽²⁾ off, a diagonal biaxial medium at normal incidence driven along one principal axis (distinct roots, so it passes admission), against the existing scalar Kerr response at $\mathbf q=0$ with that axis's index (the existing route has no $E_z$ and uses the scalar admittance); self-phase $B$-integral of a narrowband pulse | Phase and spectrum; stepper envelope; off-axis departures of order $q^2/k^2$ are not a failure |
| Kerr pairing | The seeded two-tone case of the additional review ($\omega$ and $3\omega$, the full cubic): $\sum\omega\,{\rm Im}(\widetilde{\mathbf E}^*\cdot\widetilde{\mathbf P})$ zero, on both grids; with the third-harmonic product removed by hand, the $+3/4$ imbalance reproduced | Rounding |
| Octave-spanning Kerr | Field against envelope grid with a fundamental and its harmonic populated, Kerr on | Complex spectra; exercises the doubly conjugated terms (§4.7) |
| Kerr with cascading | χ⁽³⁾ alone, χ⁽²⁾ alone at large mismatch, and both: the nonlinear phases add at leading order | Phase versus intensity; the $1/\Delta k$ expansion's remainder |
| Longitudinal feedback | The $\chi^{(2)}_{zxx}$-only case of §4.3 at $\mathbf q=0$: the route's fundamental phase against the Phase 0 slab reference | The stated absolute phase-error bound, or the stated limitation |
| Absorbers and mask | A populated bin next to the cutoff with the node collar and the temporal absorber on: raw $\tfrac{\varepsilon_0c}2\sum|a_j|^2$ against reconstructed E × H energy at an accepted plane; the energy removed by the mask counted in `absorbed_energy` | Rounding |
| Absorbed power | One single-channel excitation per mechanism (spectral collar, ramp, node collar, temporal absorber): its slot in `absorbed_power` or `absorbed_energy`, its normalisation in J/m, J/m² or J/m³, and zero in the others | Rounding; quadrature |
| Polarisation taper | A seeded SHG case with `polarisation_taper=True` | Refused by name |
| Energy | Total E × H energy in a lossless run, with and without the Kerr term, absorbers off, mask on with a large share of the source off it (including the intrapulse difference-frequency source below the active band) | Conservation to the stepper's accuracy envelope: the mask is not a departure (§4.8) |
| Field/envelope | The same physical problem on both grids | Complex spectra and conversion, not harmonic magnitudes alone |
| Geometry | Line against a $y$-invariant Cartesian problem; both transverse axes | Per-width units; parity of axes |
| Noncollinear SFG | Transverse momentum sum and spatial separation | Centroids and mismatch |
| Material-name independence | A generic supplied tensor and permittivity | Same results as a named crystal with the same numbers |
| Non-Kleinman tensor | A tensor with $d_{31}\ne d_{15}$ | Refused by name; with `symmetrise=True`, the symmetric part and the recorded size of the discarded part |
| Launch round trip | Laboratory fields → branches → laboratory fields; requested energy against $\tfrac{\varepsilon_0c}2\sum|a|^2$ and against $\int S_z$ from synthesised E and H | Rounding; the transverse 2×2 inverse's condition number |
| Output round trip | Saved branch amplitudes and permittivity tables → rebuilt $F_E$ under the recorded gauge rule → laboratory fields, against the run's own conversion; a file with another rule's identifier refused | Rounding (the rule makes the rebuild independent of the eigensolver's signs) |
| Phase-matching helper | The closed-form uniaxial type I angle (unrounded), and the mismatch residual at the returned root; an interior tangency (the synthetic case of §4.4), a root at an interval endpoint, and a nearby extremum with nonzero mismatch reported as a near miss; BBO type I SHG at 800 nm against optmat's pinned value | Root-finding tolerance on the unrounded angle and the residual; the BBO regression to optmat's own 0.002° on its rounded 29.226° (`tests/solid/test_crystals.py` in optmat) |
| Frame | A narrowband pulse on the reference branch stays centred; changing the reference shifts every band by the group-delay difference | Taylor and window error |
| Statistics | Each statistic of §6.3: whole-plane ones against $\tfrac{\varepsilon_0c}2\sum|a|^2$, real-space ones against a direct E × H synthesis on a small grid; each refused one refused by name | Rounding; Parseval |
| Backends | `numpy_ref` against native | Summation bounds, `testing.md` |

The forward approximation (Q3) is bounded against a small independent Maxwell
calculation: a resolved, weakly nonlinear one-dimensional slab solved in the frequency
domain without the forward projection, comparing generated fields, longitudinal fields
and backward energy as the angle and intensity vary, and including the
$\chi^{(2)}_{zxx}$-only case of §4.3, where the omitted longitudinal feedback is the whole
nonlinear phase of the fundamental. Published frequency-domain theory for
anisotropic media [8] is a further consistency check. A stored Luna.jl run of uniaxial,
in-plane SHG is a witness for the line route, not a reference.

Convergence: three levels each in step, temporal band and window, and transverse spacing
and window, on smooth problems. The step controller's global norm can hide error in a weak
generated band behind the pump; Phase 1 measures it against absolute weak-band error, and
the provisional weighted norm (`stepper.md`) is assessed before anything route-specific is
proposed (Q9).

No test runs a full-length crystal; full problems run only in the galleries.

### 8. Documentation

A manual page, `docs/guide/media/crystals.md` (or under free space, as the guide's
structure suggests at implementation), with the Maxwell construction, frames and tensor
conventions, the conservative model, envelopes and the carrier lattice, flux, phase
matching and what is refused; a short how-to for setting up a crystal from optmat models
and a cited tensor. A tutorial of type I SHG in BBO on a line grid, showing walk-off, and a
gallery worked example of noncollinear OPA; LBO examples when optmat has its record.
Updates to the free-space, polarisation, nonlinear, materials, grids and output pages,
and to `architecture.md`, `conventions.md` (the branch meaning of `n_pol` and the
equal-flux internal amplitude on this route) and `kernel-contract.md` (§9). Differences from Luna.jl's crystal propagation go on
[Differences from Luna](../../guide/workflows/luna.md). Each manual page ends with a link to
this SEP at Final.

### 9. Compatibility and impact

No existing route, default or result changes behaviour; the crystal route is absent
elsewhere and allocates nothing. SEP 34's scalar flux is unchanged for scalar media. The
output schema change below is the one cost every user sees.

Changes to the kernel contract, made in Phase 1 (frozen tables of
`tests/backends/test_driver.py` rewritten, release-note fragment added):

- a new route variant, `CrystalRoute`, in the route union, with its `CrystalTables` leaf
  (real $F_E$, mask, $\beta_1$, rate vectors, gauge rule identifier, laboratory tensor,
  Kerr coefficient) and no `FluxPlan` (§6.3);
- the dense constant representation (`phi_constant`) admitted beside it on the line and
  Cartesian kinds, in the kernel's sign convention and stored transverse axis (§6.2), with
  exponent bounds read off the table, the transverse ramp folded into $D$, `"auto"`
  resolving to `"recompute"`, and the split collar's crossing buckets formed from the
  dense group delay (§6.2);
- every backend test of `linear.separable is not None` as "free geometry" replaced by a
  test of the route variant (§6.2);
- a one-column line geometry at $\mathbf q=0$, admitted on the crystal route only, for the
  plane-wave case (Q1);
- on this route only, `n_pol = 2` indexes forward branches, and the statistics,
  absorbers and monitor act as §6.3 says: the full mask re-applied after every absorber
  update, the polarisation taper refused, and a new statistic, `absorbed_energy`, for the
  energy removed by the node collar, the temporal absorber and the mask after them.

Changes to `conventions.md`: on this route the internal amplitude is normalised so that
each branch carries the flux of a unit vacuum plane wave, a departure from the rule that
internal amplitudes are vacuum-normalised (ADR-030, conventions §4); the common
$\varepsilon_0c/2$ measure and the Parseval weights are unchanged. The interface's
true-power amplitude is then the internal one, with a conversion factor of one, as on the
GNLSE route. The branch rows follow the gauge and labelling rule of §4.3.

The output schema gains the crystal record of §5, which raises `output.SCHEMA_VERSION`.
A release reads only its own schema (`output/metadata.py`, ADR-058), so the release that
ships the crystal route cannot read files written by earlier releases, as with any schema
change; the change should ride with another schema change where one is planned, and the
release notes say so. The branch amplitudes are the raw field, and the interface returns
laboratory fields through $F_E$. Deliberate differences from Luna.jl's crystal
propagation (three-component field and $P_z$, biaxial media, flux normalisation, the
carrier lattice, and a Kerr term on the three-component field rather than on the two
transverse components) are recorded on the differences page.

### 10. Alternatives considered

| Alternative | Assessment |
|---|---|
| A scalar $d_{\rm eff}$ response on today's free-space medium | Fine for teaching; no modes, rotations, flux or noncollinear mixing |
| Laboratory $x$/$y$ as ordinary/extraordinary branches with $E_z=0$ | Valid only with the optic axis in a laboratory plane and small angles; misses $E_z$, $P_z$, biaxial media and out-of-plane directions |
| Laboratory state with a 2×2 linear block | Viable (§6.2); a non-diagonal linear step that no backend executes today, against a dense diagonal one the backends already execute radially, for no physical gain |
| Branch amplitudes normalised to unit electric field | Keeps the scalar-limit test's form, but needs a flux-weight table, a weighted controller norm and a conversion at the interface; equal flux removes all three (§4.3) |
| A switch for the third-harmonic Kerr products, as on the existing envelope Kerr response | Not conservative on its own: the third-harmonic product and the doubly conjugated products at the fundamental are one exchange (§4.7). A reduced interaction that drops both halves of each such exchange, with its own conservation and parity tests, is a follow-up |
| Absorbers and monitor on the synthesised field instead of on $a_j$ | Gauge-free, but a node absorber on $\mathbf E$ must be projected back through the source map each stage, and the monitor needs a synthesis; deferred with propagation near optic axes, where no gauge exists (§2.3) |
| A transverse shear frame, subtracting $\mathbf g\cdot\mathbf q$ with one constant $\mathbf g$ from every $k_z$ | Exact in a transversely uniform crystal (transverse momentum is conserved, so $\Delta k$ is unchanged), one more term in $D$; keeps a chosen walking beam centred but does not shrink the window two diverging beams need. Left out of the core and tracked as [#959](https://github.com/LupoLab/solprop/issues/959). A frame shift that depends on frequency or branch is rejected: it adds a false mismatch, as $\beta_0$ does |
| Laboratory fields as the saved raw output | Needs the maps to recover energy, and an inverse map to resume; branch amplitudes with the permittivity tables are exact and smaller (§5) |
| Three electric components as the state | A constrained longitudinal component and redundant integration |
| Separate pump, signal and idler envelopes | Cheapest for isolated narrow bands [9]; misses unforeseen cascades and overlapping bands; kept as an independent reference |
| A full two-frequency convolution | General, $O(N_\perp N_\omega^2)$; small oracle tests only |
| FDTD or bidirectional propagation | Broader validity, different state and cost; outside a forward route |

### 11. Phases

All phases are commits on the one branch `feature/sep-0008-quadratic-crystal-optics`,
in one draft pull request (SEP 0), each with targeted checks locally, a report in Part II
and the full gate on CI.

**Phase 0 — Mathematical qualification.** Qualifiable without a crystal route. The
physics module's mode solver (including the isotropic and degenerate cases the public
constructor refuses), tensor handling, the gauge rule and its anchor, the closed-form
optic axes, the source and energy identities, the Kerr pairing and analytic limits, with
their tests; the independent frequency-domain Maxwell slab reference of §7, standalone,
with the bound for the $\chi^{(2)}_{zxx}$-only case of §4.3; the phase-matching helper with
tangential roots; the batched eigenproblem rate (§6.5); the memory model; and the error of an
incommensurate carrier, measured on the existing envelope route (Q4).

**Phase 1 — `numpy_ref` field-grid route.** The contract changes of §9: `CrystalRoute`,
its tables, mask and gauge rule, the dense operator on the line and Cartesian kinds in the
kernel's convention, the backends' free-geometry tests, the one-column plane-wave
geometry; plane wave, line and Cartesian; launch, frame and output; the statistics, absorbers and monitor of §6.3; the
phase-matching helper; native refusal by name. The forward-approximation bounds (Q3), the
weak-band controller measurement (Q9) and the measured step counts (§6.5), all of which
need the propagator. The tensor, mode, identity, mask, walk-off, SHG, SFG, focused-SHG, depletion, OPA,
cascading, mixed-process, energy, gauge, geometry, round-trip, frame and statistics rows of
§7.
The manual page and the SHG tutorial.

**Phase 2 — `numpy_ref` envelope grid and isotropic Kerr.** The envelope products,
projection, carrier lattice and carrier-mixing frame; the isotropic Kerr term on both
grids; field/envelope parity in complex spectra, conversion and back-conversion; the Kerr
rows of §7, including the octave-spanning one.

**Phase 3 — native CPU.** The same route and passes; the backend parity matrix; memory
ledger; the map-storage decision for large Cartesian runs (Q8); benchmarks on ten steps.

**Phase 4 — Closure.** The gallery worked example, the Luna differences, remaining
manual updates; open questions moved to issues; Final.

### 12. Open questions

1. **Q1 — Plane waves; at acceptance.** Proposed in this revision: a one-column line
   geometry at $\mathbf q=0$, admitted on the crystal route only, reporting fluence, with
   the measure recorded in the output so that no box area becomes a pulse energy; it is a
   grid and contract change listed in §9 and built first in Phase 1. The alternative is a
   separate plane-wave grid. To confirm at acceptance.
   Recommendation of Chris Brahms, the contributor revising this SEP (2026-12-10): 
   the one-column grid. The maintainers' confirmation is still to come.
2. **Q2 — Non-symmetric tensors; before acceptance, maintainers' decision.** Refuse a
   tensor that is not fully symmetric unless the user asks for its symmetric part
   (recommended), or admit the non-conservative tensor as given? The latter breaks energy
   conservation in lossless runs and the energy identity of §4.8.
   Recommendation of Chris Brahms, the contributor revising this SEP (2026-12-10): 
   keep the refusal. The maintainers' decision is still to come.
3. **Q3 — Forward accuracy; Phase 1.** What bounds on angle, intensity and branch
   separation make the omitted backward and longitudinal feedback negligible? Recommend
   admission limits (the mask's margins, §4.6) measured against the Maxwell slab
   reference of Phase 0, not promised in advance. For tensors whose driven $P_z$ projects
   away (§4.3), the longitudinal feedback can be the whole weak nonlinear phase; Phase 0
   gives its absolute bound, and if it is not small the manual states the limitation and
   the local feedback becomes a follow-up.
4. **Q4 — Carrier lattice and transverse support.** Phase 0: the error of an
   incommensurate carrier on the existing envelope route; construction moves $\omega_0$
   either way, and nothing is refused on this ground (§4.6). Phase 1: transverse product
   padding, or admission with a measured margin?
5. **Q5 — Other responses; before acceptance, maintainers' confirmation.** The proposal
   admits one isotropic intrinsic Kerr term on the three-component field, as a labelled
   approximation (§4.7), and refuses every other response. It was added at the request of
   the contributor revising this SEP; the maintainers have still to confirm that it is
   wanted in the core, and that anisotropic crystal Kerr remains a follow-up (#277).
   Recommendation of Chris Brahms, the contributor revising this SEP (2026-12-10): 
   keep the isotropic Kerr term. The maintainers' confirmation is still to come.
6. **Q6 — Noise; before acceptance, maintainers' decision.** Refuse noise on the crystal
   route (recommended): input shot noise in a crystal is the subject of the OPG follow-up
   (#954).
   Recommendation of Chris Brahms, the contributor revising this SEP (2026-12-10): 
   refuse noise. The maintainers' decision is still to come.
7. **Q7 — Seam shape. Resolved in this revision:** a new route variant, `CrystalRoute`,
   not a component on `SpatialRoute`, because the latter's mandatory `FluxPlan` and
   separable operator do not describe a crystal (§6.3, §9).
8. **Q8 — Table storage; Phase 3.** Dense real tables for the sizes the memory ledger
   admits (Phases 1–2 use them as they are); in Phase 3, compression or tiled
   recomputation of the tables for large Cartesian runs, with errors bounded in
   $L\,\delta k_z$, source and flux, never by relative index error alone; or a refusal by
   the ledger. The products are already chunked by the free-space pattern (§6.5).
9. **Q9 — Weak-band error control; Phase 1.** Is the global norm, or the provisional
   weighted norm, adequate for small conversion and for the mismatched products (§6.5)?
   A broader controller change needs its own agreement.

### 13. References

The construction above is derived in solprop's conventions; the references give
independent theory, data and checks.

1. J. A. Armstrong, N. Bloembergen, J. Ducuing and P. S. Pershan, "Interactions between
   light waves in a nonlinear dielectric," *Phys. Rev.* **127**, 1918 (1962).
   [doi:10.1103/PhysRev.127.1918](https://doi.org/10.1103/PhysRev.127.1918).
2. D. W. Berreman, "Optics in stratified and anisotropic media: 4×4-matrix formulation,"
   *J. Opt. Soc. Am.* **62**, 502 (1972).
   [doi:10.1364/JOSA.62.000502](https://doi.org/10.1364/JOSA.62.000502).
3. M. Kolesik and J. V. Moloney, "Nonlinear optical pulse propagation simulation: from
   Maxwell's to unidirectional equations," *Phys. Rev. E* **70**, 036604 (2004).
   [doi:10.1103/PhysRevE.70.036604](https://doi.org/10.1103/PhysRevE.70.036604).
4. M. Conforti, F. Baronio and C. De Angelis, "Nonlinear envelope equation for broadband
   optical pulses in quadratic media," *Phys. Rev. A* **81**, 053841 (2010).
   [doi:10.1103/PhysRevA.81.053841](https://doi.org/10.1103/PhysRevA.81.053841).
5. R. W. Boyd, *Nonlinear Optics* (Elsevier, 2020).
   [doi:10.1016/C2015-0-05510-1](https://doi.org/10.1016/C2015-0-05510-1).
6. I. Shoji et al., "Absolute measurement of second-order nonlinear-optical coefficients
   of β-BaB₂O₄ for visible to ultraviolet second-harmonic wavelengths," *J. Opt. Soc. Am. B*
   **16**, 620 (1999).
   [doi:10.1364/JOSAB.16.000620](https://doi.org/10.1364/JOSAB.16.000620).
7. M. Bache, H. Guo, B. Zhou and X. Zeng, "The anisotropic Kerr nonlinear refractive index
   of the beta-barium borate (β-BaB₂O₄) nonlinear crystal," *Optical Materials Express* **3**,
   357 (2013). [doi:10.1364/OME.3.000357](https://doi.org/10.1364/OME.3.000357).
8. H. Guo, X. Zeng, B. Zhou and M. Bache, "Nonlinear wave equation in frequency domain:
   accurate modeling of ultrafast interaction in anisotropic nonlinear media,"
   *J. Opt. Soc. Am. B* **30**, 494 (2013).
   [doi:10.1364/JOSAB.30.000494](https://doi.org/10.1364/JOSAB.30.000494).
9. G. Arisholm, "General numerical methods for simulating second-order nonlinear
   interactions in birefringent media," *J. Opt. Soc. Am. B* **14**, 2543 (1997).
   [doi:10.1364/JOSAB.14.002543](https://doi.org/10.1364/JOSAB.14.002543).
10. S. Lin, Z. Sun, B. Wu and C. Chen, "The nonlinear optical characteristics of a
    LiB₃O₅ crystal," *J. Appl. Phys.* **67**, 634 (1990).
    [doi:10.1063/1.345765](https://doi.org/10.1063/1.345765).
11. C. Chen et al., "New nonlinear-optical crystal: LiB₃O₅," *J. Opt. Soc. Am. B* **6**,
    616 (1989). [doi:10.1364/JOSAB.6.000616](https://doi.org/10.1364/JOSAB.6.000616).
12. G. Tamošauskas, G. Beresnevičius, D. Gadonas and A. Dubietis, "Transmittance and phase
    matching of BBO crystal in the 3−5 μm range and its application for the
    characterization of mid-infrared laser pulses," *Optical Materials Express* **8**, 1410
    (2018). [doi:10.1364/OME.8.001410](https://doi.org/10.1364/OME.8.001410).
13. D. Eimerl, L. Davis, S. Velsko, E. K. Graham and A. Zalkin, "Optical, mechanical, and
    thermal properties of barium borate," *J. Appl. Phys.* **62**, 1968 (1987).
    [doi:10.1063/1.339536](https://doi.org/10.1063/1.339536).
14. S. P. Velsko, M. Webb, L. Davis and C. Huang, "Phase-matched harmonic generation in
    lithium triborate (LBO)," *IEEE J. Quantum Electron.* **27**, 2182 (1991).
    [doi:10.1109/3.135177](https://doi.org/10.1109/3.135177).
15. K. Kato, "Temperature-tuned 90° phase-matching properties of LiB₃O₅," *IEEE J.
    Quantum Electron.* **30**, 2950 (1994).
    [doi:10.1109/3.362711](https://doi.org/10.1109/3.362711).
16. K. Kato, S. G. Grechin and N. Umemura, "New thermo-optic dispersion formula for
    LiB₃O₅," *Laser Phys.* **28**, 095403 (2018).
    [doi:10.1088/1555-6611/aac9df](https://doi.org/10.1088/1555-6611/aac9df).
17. W. J. Alford and A. V. Smith, "Wavelength variation of the second-order nonlinear
    coefficients of KNbO₃, KTiOPO₄, KTiOAsO₄, LiNbO₃, LiIO₃, β-BaB₂O₄, KH₂PO₄, and LiB₃O₅
    crystals: a test of Miller wavelength scaling," *J. Opt. Soc. Am. B* **18**, 524
    (2001). [doi:10.1364/JOSAB.18.000524](https://doi.org/10.1364/JOSAB.18.000524).
18. G. D. Boyd and D. A. Kleinman, "Parametric interaction of focused Gaussian light
    beams," *J. Appl. Phys.* **39**, 3597 (1968).
    [doi:10.1063/1.1656831](https://doi.org/10.1063/1.1656831).

References 13–17 are validation and data sources for later material records and
examples; this proposal transcribes none of their numbers.

## Part II — Implementation record

## Part III — History

- 2026-09-27: Drafted. Proposed a Maxwell-based vector crystal route, constant
  and dispersive quadratic responses, BBO/LBO material curation, explicit
  statistical OPG qualification, and staged qualification on all CPU backends.
- 2026-10-22: Linked SEP 31's shared uniform isotropic scalar flux work and clean
  breaking changes. The crystal E/H metric, interfaces and quadratic physics
  remain separate; no scalar-flux substitution is implied.

- 2026-10-23: Reassigned the shared medium-flux prerequisite to
  [SEP 34](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0034-medium-flux.md) following SEP 31's review and split.
  SEP 31 retains field exchange and coupling; the shared flux proposal
  includes admitted radial adiabatic transport and complex local flux.
- 2026-11-01: Tracking issue [#118](https://github.com/LupoLab/solprop/issues/118).
- 2026-11-02: [SEP 43](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0043-retire-numba-cpu.md) retired `numba_cpu` (ADR-064). Where this
  proposal names Numba or `numba_cpu`, it was written before that: such a phase or check falls
  away, and the feature goes on `numpy_ref` and the native backend (SEP 0).
- 2026-11-18: Written before the current architecture. Where this proposal names
  solprop-kokkos or its files, read the native package in this repository (`native/`,
  [SEP 29](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0029-compiled-backend-distribution.md)); the backends have since been
  cut to two, binary64 only, with one shape and a native seam that only marshals
  ([SEP 52](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0052-backend-shape.md), ADR-077, ADR-079).
- 2026-11-18: The native lockstep `Batch` named in Part I went with the batch executor
  ([SEP 52](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0052-backend-shape.md), ADR-079); ensembles run as Local or Pool
  scans, and that admission falls away.
- 2026-12-01: Narrowed to the core route, as agreed with the maintainer: constant χ⁽²⁾
  in uniaxial and biaxial crystals, field and envelope grids, plane-wave, line and
  Cartesian geometries. OPG and crystal noise, interfaces, dispersive χ⁽²⁾, domain
  reversal and loss left to issues and later proposals. Rewritten for the current
  architecture (two backends, no seam version, no batch axis), with the χ⁽²⁾ tensor and
  crystal frame supplied by the user until optmat holds crystal records, a branch-amplitude
  state that keeps the existing diagonal linear operator, a commensurate envelope carrier,
  and a cost estimate in lines. Drafting agent Opus 5.5.
- 2026-12-01: Added an optional isotropic, intrinsic Kerr term on the three-component
  field as a labelled approximation (§2.2, §4.7, §6, §7, Phase 2, Q5).
  Drafting agent Opus 5.5.
- 2026-12-01: AI review by Fable 5.2 recorded below (R1–R10); responses and revisions to
  follow.
- 2026-12-01: Revised Part I in response to the AI review (response below): branch
  amplitudes normalised to unit flux, the source and energy identities, a new
  `CrystalRoute` with a dense operator on the line and Cartesian kinds, every consumer of
  the rows redefined or refused, the sample mask, the frame reference, the step count and
  memory, and phases and open questions rearranged. The user chose unit flux and asked for
  the transverse shear frame to be left out (#959). Drafting agent Opus 5.5.
- 2026-12-01: AI re-review by Fable 5.2 recorded below (S1–S11), and Part I revised in
  response: a fixed gauge and labelling rule with degeneracies refused, the mask shown not
  to break energy conservation, the kernel-convention forms, the remaining contract
  changes, the memory and time on the chunked free-space pattern, real maps, the
  $\varepsilon_0c/2$ flux measure, and housekeeping. Drafting agent Opus 5.5.
- 2026-12-01: Additional AI review by GPT-6 (T1–T9) recorded by the maintainer, and Part I
  revised in response: the full Kerr cubic always, an eigensolver-independent anchor,
  consistent source factors and signs, the mask re-applied after absorbers, the
  longitudinal-feedback limitation, degeneracies found in closed form, tangential
  phase-matching roots, the polarisation taper refused, and `absorbed_power`'s entries
  mapped with a new `absorbed_energy`. Drafting agent Opus 5.5.
- 2026-12-09: Added the focused-Gaussian SHG integral of Boyd's §2.10 as an analytic limit
  (§4.5) and a verification row (§7, Phase 1), at the request of the contributor revising
  this SEP. None of the reviews below covers this addition. Drafting agent Fable 5.2.
- 2026-12-10: Added Boyd and Kleinman's focused SHG with walk-off (§4.5, §7, reference 18)
  on the same request; not covered by the reviews below. Drafting agent Fable 5.2.
- 2026-12-10: Recorded the revising contributor's recommendations on Q1, Q2, Q5 and Q6
  (§12). They are recommendations, not the maintainers' decisions.

### AI review — 2026-12-01

Reviewer: Fable 5.2 (AI). Scope: Part I as of commit 8f611e07. Recorded by the drafting
agent from the reviewer's report, without changes to its content.

**What was checked, and how.** Conventions: $\widetilde E(\omega)=\int E e^{+i\omega t}dt$,
plane waves $e^{i(\mathbf k\cdot\mathbf r-\omega t)}$, so $\nabla\times\mathbf E=i\omega\mu_0\mathbf H$
and $\nabla\times\mathbf H=-i\omega\mathbf D$.

- *Re-derived by hand, all correct:*
  - §4.2: $H_z$, $E_z$, the four $\partial_z$ equations and every entry of $C$.
  - §4.3: the isotropic limit $i\omega\widetilde P/(2\varepsilon_0cn)$, with unit-$E$
    eigenvectors.
  - §4.4: both walk-off and delay signs, by stationary phase and against
    $k_z=\sqrt{k^2-q^2}$.
  - §4.5: the three-wave and SHG equations, Manley–Rowe, $N_1+2N_2$, the sinc²
    prefactor, $g^2$, and the sign of the cascading phase.
  - §4.6: both envelope formulas, and the negative support of the doubly conjugated term.
  - §4.1 and §4.7: $\mathbf E\cdot\partial_t\mathbf P^{(2)}=2\partial_tV_3$, the Kerr energy
    density, $n_2=3\chi^{(3)}/(4\varepsilon_0cn^2)$, and the six-term envelope expansion.
  - §4.8: zero cross flux between modes of distinct real $k_z$.
- *Checked numerically* (random rotated biaxial $\boldsymbol\varepsilon$, oblique
  $\mathbf q$): the 4×4 system with source against a direct 3×3 Maxwell solve (residual
  $4\times10^{-17}$), flux orthogonality, and the identity of R3 (both to $4\times10^{-15}$).
- *Checked against code:* the points citing files below, and the §6.4 table arithmetic,
  which is right.
- *Only read:* §4.9, the references (none opened), and the §6.6 line counts.

No error was found in the equations of §4. The problems are in the implementation strategy
and in what is left unspecified.

**R1 — §3, §6.2, §9, §10: the "existing diagonal $D$" does not exist on line and Cartesian
routes. Priority: high.**
§6.2 recommends branch amplitudes because they need "no new linear machinery". Today a
free or slab geometry must carry the separable representation, and anything else is
refused.
- Evidence: `src/solprop/translate/problem.py:1019–1025` ("propagation requires a
  constant separable operator"); `translate/free.py:239`; `kernel-contract.md` §3 ("There
  are no arrays proportional to `n_modes*n_omega` in this leaf").
- `SeparableOperator` has one $k^2(\omega)$ shared by both polarisation rows, so it
  cannot express two branches. The dense `phi_constant` is carried on spatial routes only
  by the radial kind (`kernel-contract.md` §3, "The radial kind carries a dense
  operator").
- The step-exponent budget (`rate_bounds`), the propagator mode ("recompute … for a
  separable free-space operator") and the transverse safety ramp (`kperp_rate`, a field
  of the separable leaf) are all written against the separable form.
- Recommended change: say that the route admits a dense constant $D$ on the line and
  Cartesian kinds, or a new two-branch representation. List what that changes in
  `PropagationProblem.validate`, both backends, the exponent budget and the ramp. Add its
  storage (one more state-sized volume, more if tabulated) to §6.4 and its lines to
  §6.6. Re-compare with the 2×2-block option on that basis.

**R2 — §5, §6.2, §6.3, §7: nothing says what happens to every consumer of the stored rows
in real space. Priority: high.**
Branch amplitudes transformed to $(t,x,y)$ are not a field: the eigenvectors depend on
$\mathbf q$.
- `SpatialRoute.flux` is a mandatory `FluxPlan` whose `base` is a `SeparableOperator`
  (`translate/routes.py:267–300`, `translate/spatial.py:875–900`).
- Every spatial statistic weights columns by that scalar admittance or synthesises
  real-space fields from the rows (`kernel-contract.md` §1, `flux` row). This covers
  energy, spectra, fluence width, `peak_intensity`, `on_axis_intensity`,
  `on_axis_spectrum`, aperture and region spectra (`stats/catalogue.py:439–518`).
- The temporal absorber's split step, the transverse collar (`absorber_rate` on nodes)
  and the transverse monitor act on the rows too.
- §6.3 carries only "per-branch flux weights"; §7 says "each statistic" without defining
  any.
- Recommended change: add a table of statistic, absorber and monitor, each either
  redefined (through $F_E$, and $F_H$ where E × H is needed in real space; $F_H$ is not in
  the 14 numbers of §6.4) or refused by name. Say what replaces `FluxPlan` in the route
  type.
- Also say where the branch→laboratory conversion of an `Observation` runs, and how
  processing recovers energy from saved $E_x,E_y$. That needs the maps again, so the file
  must hold either reconstructible permittivity models (a user callable is not) or the
  tables.

**R3 — §4.3, §4.8, §6.3, §6.4: the source map is not independent of $F_E$, and the
eigenvector normalisation is unspecified. Priority: medium.**
For real symmetric $\boldsymbol\varepsilon$ and real $\mathbf q$, $JB$ is Hermitian, with
$J$ the matrix of the flux form $\psi^\dagger J\psi=4S_z$. The left eigenvectors are
therefore $v_j^\dagger J/(4w_j)$. Multiplying out $JC$ and using the linear $E_z$ relation
gives

$$S_j=(L_+C)_j=\frac{\omega}{4w_j}\,\mathbf e_j^{\dagger},\qquad
\partial_za_j=ik_{z,j}a_j+\frac{i\omega}{4w_j}\,\mathbf e_j^*\!\cdot\widetilde{\mathbf P}.$$

(Derived by hand and confirmed numerically; the isotropic case gives §4.3's limit.)
Consequences:
1. $S$ need not be stored. $F_E$, two real $k_z$ and two real $w_j$ are 128 B per sample,
   not about 300 B, so the 37 GiB row becomes about 16 GiB.
2. $d_z\sum_jw_j|a_j|^2=-(\omega/2)\,{\rm Im}(\widetilde{\mathbf E}^*\!\cdot\widetilde{\mathbf P})$
   sample by sample. This is the statement behind the "Energy" row of §7. It shows
   conservation is exact for the forward model with $\mathbf P$ evaluated on $F_Ea$, given a
   Kleinman tensor and no aliasing or masking. The SEP asserts this without proof.
3. Near a degeneracy, rows of the inverse of the 4×4 eigenvector matrix are
   ill-conditioned; a flux-orthogonalised basis with $L=V^\dagger J/(4w)$ is not.

Separately, "unit amplitude" in §4.8 is undefined. The scalar-limit test ("exact to
rounding") implies unit $E$. Unit flux ($w_j=1$) would instead make $\sum|a|^2$ the energy,
make the controller's norm a power norm, remove the weights table, and match the
contract's "true-power amplitudes". Recommended change: state the identity, choose the
normalisation, and add the identity as a test row.

**R4 — §11, §12: Phase 0 cannot be qualified as written, and three deferrals do not meet
SEP 0. Priority: medium.**
- Phase 0 has "no route yet", but it owns the forward-approximation bounds (Q3) and the
  weak-band controller measurement (Q9). Both need a forward propagator and the stepper.
- Q8 is deferred to "Phases 1–3", not to a named phase.
- Q7 (seam shape) is deferred to Phase 1, while acceptance requires the effect on the
  kernel contract. With R1 and R2 that effect is larger than one leaf.
- Q2, Q5 and Q6 are "before acceptance" and carry recommendations; they need the
  maintainers' decisions recorded.
- Recommended change: move Q3 and Q9 to Phase 1 (or give Phase 0 a declared throwaway
  plane-wave integrator), name one phase for Q8, and state the contract changes now.

**R5 — §6.4, §7, Q9: the step count set by non-phase-matched products is missing from the
cost. Priority: medium.**
On a carrier-resolved grid every product is present, not only the phase-matched one. In
the interaction picture each oscillates at its own $\Delta k$. In BBO at 800 nm the
o+o→o harmonic has a coherence length of about 6 µm ($\Delta n\approx0.03$; indices from
memory, not checked). §4.5 says the cascaded phase from such products "emerges from the
propagated harmonic", so they must be resolved: steps of about a micrometre, $10^3$ or
more per millimetre, each with six multi-dimensional transforms. These bands are weak, so
a global error norm will not see them. That is Q9, but the cost is independent of Q9's
answer.
- Recommended change: add a step-count estimate to §6.4 for the named use cases. Add a
  test with a phase-matched and a mismatched process together, the mismatched phase
  checked against its $1/\Delta k$ value.

**R6 — §4.6, §5: admission by "populated sample" is a run-time property with no owner.
Priority: medium.**
The second harmonic, the idler and the cascades populate samples that were empty at
launch, so a translation-time check cannot refuse them. The SEP also does not say what
the maps hold on samples it will not propagate (evanescent corners, the inactive band).
- Intrapulse difference-frequency generation drives every bin from zero up to the
  bandwidth. Below the active band (`grid.py:1367`, $\omega>\omega_{\min}/2$) that source is
  discarded, which is the right model here (rectification is out of scope). But it is a
  truncation, and energy is conserved only up to it.
- Recommended change: define the $(\omega,\mathbf q)$ mask and the maps' values off it. Say
  which component monitors population during the run and how it stops. State the
  discarded low-frequency source in §4.6 and in the energy test's tolerance.

**R7 — §4.6, §5: the frame is underspecified, and a free walk-off frame is not
considered. Priority: medium.**
- "The common $\beta_1\omega$" does not say which branch, frequency and direction define
  $\beta_1$, and §5 has no parameter for it. With group-velocity mismatch of order
  100 fs/mm between bands, the choice decides the window.
- A term linear in $\mathbf q$ subtracted from every branch's $k_z$ is a transverse shear,
  exact in a diagonal operator. It would keep a chosen extraordinary beam centred instead
  of widening the grid by $\rho L$.
- Recommended change: define the reference and expose it. Adopt the shear frame or reject
  it in §10.

**R8 — §4.7, §7: Kerr statements that are moot or approximate on this route. Priority:
low.**
- The "less than an octave" case never applies: a fundamental with its harmonic spans an
  octave by construction. The exact statement is
  $P_A=e^{i\omega_0t}\,2\Pi_+[\mathbf P({\rm Re}\,\mathcal E)]$, which also covers §4.6's
  quadratic formula. Evaluating the real product on the fine grid avoids enumerating terms.
- The $n_2$ conversion assumes $I=n\varepsilon_0c|A|^2/2$. On an extraordinary branch
  $\mathbf E\not\perp\mathbf k$ and $I=w|a|^2$; the difference is of order $\rho^2$. Say so.
- The row "the existing scalar Kerr response" can agree only at $\mathbf q=0$. The existing
  route has no $E_z$ and uses the scalar admittance; set the tolerance accordingly.
- Add an octave-spanning Kerr parity test.

**R9 — §4.6, Q4: the carrier-lattice requirement is overstated. Priority: low.**
An incommensurate $\omega_0$ puts a phase jump at the window wrap. The error is the size of
the field there, negligible for a pulse that vanishes at the edges, and today's
third-harmonic envelope runs live with it. Moving $\omega_0$ is harmless. Phase 0 should
measure the error before it becomes a refusal ("an incommensurate carrier", §5), since
construction already moves the carrier.

**R10 — §6.4, §6.6, §7: omissions in the cost and the test table. Priority: low.**
- §6.4 counts the state and the maps only. Missing: the three fine-grid components and
  their polarisation (with transverse padding, larger than the maps on Cartesian grids);
  the stepper's registers; and the translation time of up to $1.3\times10^8$ 4×4
  eigenproblems in Python.
- §6.6 itemises no statistics, no operator admission (R1) and no processing.
- §7 lacks rows for: the launch round trip and its energy normalisation; an output round
  trip; refusal of a non-Kleinman tensor; the phase-matching helper against the
  closed-form uniaxial angle; and each statistic.

**Assessment.** Against SEP 0:
- Use case: named (BBO type I and II, noncollinear OPA, LBO) but without pulse or grid
  numbers, so the cost cannot be tested against it.
- Theory: correct and nearly complete. It lacks the normalisation and the source identity
  (R3), the mask (R6) and the frame reference (R7).
- Options and contract effect: not met. The recommended option rests on a linear operator
  the line and Cartesian kinds do not carry (R1), and the route's flux, statistics,
  absorbers and output are unspecified for a branch state (R2).
- Verification: references and tolerances are named for most rows; R5 and R10 list the
  gaps.
- Documentation: adequate.
- Phases: Phase 0 is not independently qualifiable (R4).
- Open questions: Q7 and Q8 are not properly deferred; Q2, Q5 and Q6 await decisions.
- Cost: given in lines, but it omits R1 and R2 and is likely low.

Revision on R1–R4 is recommended before acceptance. R5–R7 should be answered in Part I;
R8–R10 can be answered point by point.

### Response to review — 2026-12-01

By the drafting agent, Opus 5.5, to the AI review above. Section numbers in the review refer
to commit 8f611e07; the revised §6 is renumbered (§6.3 is new, the old §6.3–§6.6 are now
§6.4–§6.7). The review record above is unchanged, and this response does not imply
acceptance; the human review and the maintainers' decisions on Q2, Q5 and Q6 are still
needed.

- **R1 — Accepted.** The claim that branch amplitudes need "no new linear machinery" was
  wrong and is withdrawn. §6.2 now says that the route admits the dense constant
  representation (`phi_constant`) on the line and Cartesian kinds, as the radial kind
  carries it, and lists the changes to `PropagationProblem.validate`, the exponent budget,
  the propagator mode, the transverse ramp (folded into $D$) and both backends. The 2×2
  block is re-compared on that basis and still loses (§6.2, §10). Storage is in §6.5
  (one state volume), lines in §6.7.
- **R2 — Accepted.** New §6.3: a new route variant, `CrystalRoute`, without a `FluxPlan`
  (unit flux makes the measure the identity times the Parseval weights), and a table of
  every statistic, absorber and monitor, redefined or refused. $F_H$ is formed from $F_E$
  and $\mathbf k_j$ where needed, never tabulated. §5 now states the output: the branch
  amplitudes are the raw field, the file holds the permittivities sampled on the grid (not
  a callable), and laboratory fields are formed on the host by the output layer through
  $F_E$. The transverse collar and the temporal absorber act on branch amplitudes; with
  unit flux they are passive in the energy norm by Parseval, though not local field
  absorbers, and §6.3 says so.
- **R3 — Accepted.** §4.3 states the source identity, attributes it to this review, and
  takes left vectors from the $J$-form rather than an inverted eigenvector matrix. The
  normalisation is unit flux, the user's choice: the weights table goes, the controller's
  norm is a power norm, and the internal amplitude is the true-power amplitude. That
  departs from the conventions' vacuum-normalised internal amplitude; §9 says so and §8
  lists the `conventions.md` change. §4.8 states the energy identity and its three
  departures (aliasing, mask, absorbers). §7 gains the source-identity and
  energy-identity rows, and the scalar-limit row checks $|\mathbf e|^2=2/(n\varepsilon_0c)$.
  Tables are 112 B per sample (§6.5); the review's 128 B included the two weights.
- **R4 — Accepted.** Phase 0 now holds only what is qualifiable without a route; Q3 and Q9
  move to Phase 1. Q8 is assigned to Phase 3. Q7 is resolved by R2 (`CrystalRoute`), and
  the contract changes are listed in §9 now rather than at Phase 1. Q2, Q5 and Q6 are
  marked as maintainers' decisions before acceptance; they are not made here.
- **R5 — Accepted.** §6.5 gives the step count. From optmat's BBO model, o + o → o at
  800 nm has a coherence length of 6.2 µm (12.4 µm at 1030 nm), confirming the review's
  estimate, so about $10^3$ steps per millimetre. §7 adds the mixed-process row. Phase 1
  measures the step counts for the use cases. Pulse and grid numbers for §2.1's use cases
  are not added; they come with those measurements.
- **R6 — Accepted.** §4.6 defines the sample mask and the maps' values off it ($F_E=0$, the
  evanescent cap in $D$). Population off the mask is not an admission question: nothing
  drives those samples. The boundary monitor reads the discarded share of the source and
  stops the run above a threshold (§6.3). The discarded intrapulse difference-frequency
  source below the active band is stated in §4.6 and included in the energy row's
  tolerance (§7). The "populated sample" refusals are removed from §5, except for a
  launch with content off the mask.
- **R7 — Accepted in part.** The frame's reference is defined in §4.6 and exposed as
  `CrystalFrame` in §5, with a default only for a one-branch launch; it is recorded in the
  output, and §7 adds a frame row. The transverse shear frame is not adopted: at the
  user's request it is left out of the core and tracked as #959; §10 says why it is exact
  and what it would and would not buy.
- **R8 — Accepted.** §4.7 drops the "less than an octave" case, which never applies here,
  and refers to the exact statement $P_A=e^{i\omega_0t}\,2\Pi_+[\mathbf P({\rm Re}\,\mathcal E)]$,
  now in §4.6 as the definition. The implementation keeps the term expansion, because the
  envelope fine grid does not resolve the carrier and cannot form ${\rm Re}\,\mathcal E$.
  The $n_2$ conversion states its order-$\rho^2$ error on an extraordinary branch. The
  scalar-Kerr comparison is restricted to $\mathbf q=0$ with that tolerance, and an
  octave-spanning Kerr parity row is added.
- **R9 — Accepted.** The carrier is still moved to a commensurate value, but an
  incommensurate one is no longer refused. Phase 0 measures the error on the existing
  envelope route (§4.6, §5, Q4).
- **R10 — Accepted.** §6.5 adds the fine-grid components, the stepper's registers (an
  estimate, to be read from the ledger) and the translation's eigenproblem count, whose
  rate Phase 0 measures. The padded fine grid, not the tables, dominates large Cartesian
  runs. §6.7 itemises statistics, operator admission and output, raising the estimate to
  3300–5000 lines of code. §7 adds the launch and output round trips, the non-Kleinman
  refusal, the phase-matching helper against the closed-form angle and optmat's pinned
  value, and a statistics row.

### AI re-review — 2026-12-01

Recorded by the drafting agent from the reviewer's report, without changes to its content.

Reviewer: Fable 5.2 (AI). Scope: Part I as of commit 31d872a3, read whole, with the diff
from 8f611e07 and the response to review R1–R10. Not relitigated, as decided by the
maintainer: unit-flux normalisation, the shear frame (#959), the user-supplied tensor, the
isotropic Kerr term and the scope split. Written by Claude; no file in the repository was
changed.

**What was checked, and how.**

- *Derived by hand:*
  - §4.3: the unit-flux scalar limit, $|\mathbf e|^2=2/(n\varepsilon_0c)$ and the prefactor
    $i\omega/(2\varepsilon_0cn)$; the units of $\tfrac{i\omega}4\mathbf e_j^*\cdot\widetilde{\mathbf P}$.
  - §4.6: $P_A=e^{i\omega_0t}\,2\Pi_+[\mathbf P({\rm Re}\,\mathcal E)]$ against both term
    expansions. Correct.
  - §4.8: the per-sample energy identity from the projected equation, and its sum as the
    pulse integral of $\mathbf E\cdot\partial_t\mathbf P$. Correct, but see S2 for what the sum
    runs over.
  - §6.3: passivity of the node collar and temporal absorber on branch amplitudes,
    $d_z\sum|a_j(x)|^2=-\sum{\rm rate}(x)|a_j(x)|^2\le0$ with Parseval. Correct.
  - §6.5: every entry of the memory table and the eigenproblem counts. The arithmetic is
    right; the model behind the fine-grid column is not (S5).
- *Checked numerically* (scripts in the session scratchpad: `modes_check.py`,
  `energy_mask_check.py`, `gauge_check.py`, `real_modes_check.py`, `bbo_check.py`,
  `bbo_thg_check.py`):
  - Random rotated biaxial $\boldsymbol\varepsilon$, oblique $\mathbf q$: $JB$ Hermitian
    ($10^{-18}$); $V_+^\dagger JV_+/4=I$ at unit flux ($2\times10^{-16}$); left vectors from
    the $J$ form against rows of the inverted eigenvector matrix ($3\times10^{-16}$); the
    source identity ($3\times10^{-17}$); $\mathbf h_j=\mathbf k_j\times\mathbf e_j/(\omega\mu_0)$
    ($5\times10^{-16}$); $S_z$ of a two-branch superposition equal to $\sum|a_j|^2$; the launch's
    2×2 inverse round trip.
  - The energy identity per sample ($2\times10^{-16}$), and its sum with a mask on (S2).
  - BBO, with optmat 0.10.0's default models: $n_o(800\,{\rm nm})=1.66086$,
    $n_o(400\,{\rm nm})=1.69335$, $\Delta k=5.10\times10^5$ m⁻¹, $\pi/\Delta k=6.16$ µm;
    12.42 µm at 1030 nm; type I angle 29.226°; group-velocity mismatch e(2ω)−o(ω) 193 fs/mm
    at 800 nm and 95 fs/mm at 1030 nm. §6.5's and §4.6's numbers hold.
- *Checked against code* (file:line in the points below): the dense radial operator and
  its bounds, the validation rule for free geometries, both backends' refusal functions
  and their handling of `phi_constant`, the propagator-mode rule, the free-space
  nonlinear pass, the statistic catalogue, the grid's active band and envelope carrier,
  the minimum grid sizes, the output schema rule; `conventions.md` §2 and §4,
  `kernel-contract.md` §1, §3 and §4, `stepper.md` §2 (seven stages: DOPRI5, and the
  reference "evaluates all seven", line 209); optmat `tests/solid/test_crystals.py:127`
  for the pinned angle.
- *Only read:* §4.9, §6.7's line counts, §8, the references (none opened).
- *Not run:* `tests/test_seps.py` and the docs build (the worktree's environment does not
  build here).

**Verdicts on R1–R10.**

- **R1 — resolved.** §6.2 withdraws "no new linear machinery", lists the contract
  changes and re-compares the options. The claims about today's code are true: the radial
  kind builds a dense constant operator with the ramp and collar folded in
  (`translate/radial.py:202, 209, 265`), `radial_rate_bounds` reads the extremes of
  `phi_constant` (`radial.py:428–431`), and both backends execute `phi_constant` without
  reference to the geometry (`translate/stage.py:160, 395`;
  `native/src/solprop_native/backend.py:601`). What the list still misses is in S3 and S4.
- **R2 — partly resolved.** §6.3 has the route, the measure and the table, and §5 the
  output record. Remaining: the absorbers, the monitor and the output rebuild depend on
  an eigenvector gauge that §4.2 says is not needed (S1); details of the table (S8).
- **R3 — resolved.** Identity, normalisation, $J$-form left vectors and both test rows
  are in. Two refinements: S6 (the maps are real) and S7 (the scale against the existing
  energy measure).
- **R4 — resolved, with one loose end.** Phase 0 is qualifiable without a route; Q3 and
  Q9 are in Phase 1, Q8 in Phase 3, Q7 settled. Q1 is still "before Phase 1", which is
  not a phase, and it needs a change the SEP does not list (S4).
- **R5 — resolved.** The step count and the mixed-process row are in and the numbers are
  right. S9 notes that the quoted product is not the fastest one a grid can hold. Pulse
  and grid numbers for §2.1 are still absent; the response says so.
- **R6 — partly resolved.** The mask, the maps' values off it and the monitor are
  defined. But the monitor's reading cannot be formed as described, and the statement
  that energy is conserved "only up to" the mask is wrong. That statement came from R6
  itself; it was my error (S2).
- **R7 — resolved.** The reference is defined, exposed, recorded and tested; the shear
  frame is in §10 and #959 by the maintainer's decision.
- **R8 — resolved.**
- **R9 — resolved.** The grid indeed places $\omega_0$ at offset zero without making it
  commensurate (`grid.py:1995–1996`).
- **R10 — partly resolved.** The rows and the cost items were added. The fine-grid memory
  and the time per evaluation are not modelled on how the free-space pass works (S5).

**New findings.**

**S1 — §4.2, §5, §6.3, §7: the route depends on the eigenvector gauge and on how the two
rows are labelled, and neither is specified. Priority: high.**
§4.2 says "Bases are never interpolated between samples, so no continuity of the
eigenvector gauge is needed." That holds for the propagator, the source and every
statistic that first synthesises $F_Ea$. It does not hold for anything that transforms
$a_j$ itself across samples, and §6.3 adds four such things: the node collar, the temporal
absorber, the boundary monitor's edge cells, and (on a field grid) the real transform of
the rows.
- Evidence (`gauge_check.py`): a 150 µm Gaussian beam on the extraordinary branch, 2 mm
  window. With a smooth gauge the outer fifth of the window holds $4\times10^{-26}$ of
  $\sum|a_j(x)|^2$. With an independent sign per $\mathbf q$ sample, which §4.2 allows, it
  holds 7 %. $\sum|a_j|^2$ is identical. A collar would then absorb the beam and the
  monitor would stop the run. In this example LAPACK happened to return a consistent
  sign; nothing guarantees it.
- The output record has the same dependence. §5 rebuilds $F_E$ at read time "by the same
  `solprop.crystal` function", and §7 tests it "bitwise on one backend". A file read, or a
  run resumed, on another machine, LAPACK or solprop version can rebuild $F_E$ with other
  signs per sample, and the laboratory fields are then wrong without any error.
- The row index is also undefined. If row $j$ is ordered by $k_z$ (slow, fast), the
  physical branch in a row changes where the branches cross. They do cross: optmat tests
  that BBO's birefringence vanishes at 4.62 µm (`test_crystals.py:130`), and every optic
  axis inside the grid's cone of directions is a crossing. Per-branch energy,
  `CrystalFrame.branch` and the `ordinary`/`extraordinary` launch helpers all use the label.
- A smooth gauge cannot exist around an optic axis (the eigenpolarisations wind around
  it), so there the absorbers and the monitor are not meaningful on $a_j$ in any gauge.
- Recommended change: (a) state a deterministic labelling and gauge rule. S6 shows the
  eigenvectors are real, so the gauge is one sign per sample; fix it by a stated rule
  (for example a positive projection on the branch's vector at the frame's reference
  sample) and fix the real-field pairing $F_E(-\omega,-\mathbf q)=F_E(\omega,\mathbf q)^*$.
  (b) Record a gauge identifier in the file and in the resume hash, and refuse a mismatch.
  (c) Say what happens when an optic axis or a branch crossing lies inside the mask: refuse
  node absorbers and the edge monitor there, or refuse the grid. (d) Withdraw the sentence
  in §4.2. (e) Add a test row: re-gauge the tables by random signs; laboratory output with
  absorbers off is unchanged to rounding; the absorber and monitor rows run in the stated
  gauge only.

**S2 — §4.6, §4.8, §6.3, §7: the mask does not break energy conservation, and the
"discarded share of the projected source" is not defined. Priority: medium.**
- The sum in §4.8 runs over the samples where $\widetilde{\mathbf E}=F_Ea$ is non-zero.
  Off the mask $F_E=0$, so those samples contribute nothing to
  $\sum\omega\,{\rm Im}(\widetilde{\mathbf E}^*\cdot\widetilde{\mathbf P})$, and the pulse
  integral of $\mathbf E\cdot\partial_t\mathbf P$ still vanishes for the synthesised
  $\mathbf E$. The masked model is conservative. A source that lands off the mask is not
  generated, but it removes no energy, because the back-action needs a field there.
- Evidence (`energy_mask_check.py`, plane wave, dispersive rotated biaxial medium,
  fundamental and harmonic populated on both branches, mask ending at 1.15 times the
  harmonic): 87 % of $\sum|\omega\widetilde{\mathbf P}|^2$ lies off the mask, and
  $\sum_M$ of the energy rate is $9\times10^{-17}$ of $\sum_M|{\rm rate}|$. With a tensor
  that has only intrinsic symmetry it is $1.5\times10^{-2}$; with the Kerr term,
  $1\times10^{-16}$ with 49 % of the source off the mask.
- So §4.6 ("energy is conserved only up to it"), §4.8 (the mask as one of "three named
  departures") and the §7 energy row ("plus the measured discarded source") are wrong.
  The first review's R6 said the same and was wrong. The departures are aliasing and the
  absorbers only.
- The reading itself: §4.6 calls it "the discarded share of the projected source". Off
  the mask there are no modes to project on (evanescent roots, or frequencies outside
  the material model's range), so the projection does not exist. The SEP gives no
  normaliser and no units. Any share of $|\widetilde{\mathbf P}|^2$ will be of order one in
  an ordinary depleted run, as above, because sum frequencies above the band and
  rectification below it are always driven; a stop threshold on it would stop valid runs.
- Recommended change: correct the three statements, and make the energy row exact to the
  stepper's accuracy with the mask on, which is a stronger test. Define the reading from
  $\widetilde{\mathbf P}$ alone, split by where it lands (below the active band, above the
  band, beyond cutoff in $\mathbf q$), as a recorded diagnostic. Decide whether it warns or
  stops, and at what level, from Phase 1 measurements on the §2.1 use cases; do not
  promise a stop now.

**S3 — §6.2, §6.4, §9: the seam's tables are written in the optics convention; the kernel
uses the other one, and in a crystal the sign of $\mathbf q$ matters. Priority: medium.**
- §6.2 defines the kernel operator as $D=i(k_{z,j}-\beta_1\omega)$. `conventions.md` §2
  fixes the kernel's as $D=-i(\beta-\ldots)$, with plane wave $e^{i(\omega t-\beta z)}$, and
  says "the linear operator … and everything behind the backend seam" use it. As written
  the operator propagates backwards.
- The internal spectrum is the conjugate of the optics one in time, and its transverse
  axis is $k^{(s)}=-\kappa$ (`conventions.md` §2, "Transverse axes and their signs"). For a
  scalar medium $k_z$ is even in $\mathbf q$ and no route has had to care. Here it is not:
  for the test tensor, $k_z(\mathbf q)-k_z(-\mathbf q)=0.011\,k_0$ on one branch
  (`modes_check.py`). That difference is the walk-off. Tables evaluated at the stored
  $k^{(s)}$ instead of $\kappa=-k^{(s)}$ send every beam the wrong way.
- Recommended change: add one paragraph giving the kernel forms: $D=-i(k_{z,j}-\beta_1\omega)$
  minus the rates; $F_E^{\rm int}(\omega,\mathbf k^{(s)})=F_E(\omega,-\mathbf k^{(s)})^*$; the
  source $-\tfrac{i\omega}4F_E^{{\rm int}\dagger}\widetilde{\mathbf P}$; and the carrier
  factors conjugated. Make the walk-off row of §7 assert the direction in laboratory
  coordinates against $\mathbf S_\perp/S_z$ computed from the eigenvectors.

**S4 — §6.2, §9, Q1: the list of contract and backend changes is incomplete.
Priority: medium.**
- Both backends use `linear.separable is not None` to mean "free geometry". With a dense
  operator on a free geometry each of these takes the other branch:
  `backends/memory.py:93` (node-chunked temporal columns), `backends/ledger.py:292`,
  `backends/records.py:367`, `numpy_ref/source.py:241` (which nonlinear pass),
  `numpy_ref/statistics.py:499` (node synthesis), and 36 lines of the native Python layer.
  §6.2 names only `_refuse_unsupported` and "the dense path's indexing".
- `propagator_mode`: §6.2 says recompute "as radially". For a dense operator under the
  Runge–Kutta march the reference resolves `"auto"` to `"tabulate"`, six exponent volumes
  (`numpy_ref/backend.py:394–402`); only a separable operator resolves to recompute. The
  rule has to change for this route, or §6.5 gains six state volumes on `numpy_ref`. And
  the free kinds do admit `"tabulate"` under the low-storage march
  (`translate/problem.py:1026–1038`), so "refused under the same rule" needs the exception.
- The split temporal collar is the default on free-space routes, and its crossing limit
  (`split_crossing`, `kernel-contract.md` §1) is built from each bin's walk-off rate. The
  SEP does not say how it is formed from a dense two-branch operator.
- The plane-wave case: Q1 recommends "a one-column `LineGrid`/`FreeGrid`". Both grids and
  `SpatialGeometry` refuse fewer than two samples (`grid.py:660, 889`;
  `translate/spatial.py:145`). Every analytic row of §7 runs on a plane wave, so this is
  needed first, and it is a grid and contract change that §9 does not list. "Before
  Phase 1" is not a named phase (SEP 0, acceptance).
- Recommended change: add these to §6.2 and §9; settle Q1 now or assign it to Phase 0.

**S5 — §6.5, Q8: the fine-grid memory is modelled on a pass the free-space routes do not
use, and the time per evaluation omits the transverse padding. Priority: medium.**
- The existing free-space pass never holds a fine-grid volume. It inverse-transforms
  the transverse axes on the coarse frequency grid into one state-sized scratch volume,
  then runs the temporal transforms and the response in node chunks
  (`numpy_ref/source.py:428–460`; SEP 22). §6.5's "four to six fine-grid volumes", and
  the conclusion that large Cartesian runs "need tiling of the products or are refused",
  assume whole fine-grid volumes. "Tiling of the products", deferred to Phase 3 in Q8, is
  what the route's pattern already is.
- On that pattern the crystal pass holds three components on the transversely padded
  coarse grid: $3\times4\times16$ B = 192 B per state sample on a Cartesian grid, six state
  volumes (24 GiB for the largest row, 12 GiB if the padding is dropped), plus a bounded
  chunk. That is well below 64–96 GiB, and comparable to the tables.
- Time: "3/2 of the vector Kerr pass" counts components only. The existing pass has no
  transverse padding (#216 left it to this SEP). With twice each transverse axis the
  temporal transforms run on four times the nodes, so the pass costs about six vector
  Kerr passes on a Cartesian grid and three on a line.
- Recommended change: redo the fine-grid column and the time estimate on the chunked
  pattern, with and without transverse padding, and narrow Q8 to the tables.

**S6 — §4.3, §6.3, §6.5: $F_E$ is real, and $k_{z,j}$ is stored twice. Priority: low.**
- For real symmetric $\boldsymbol\varepsilon$ and real $\mathbf q$ the matrix $B$ is real and
  the forward roots are real, so the eigenvectors are real up to one phase. Checked on
  2000 random biaxial samples with $|\mathbf q|$ up to $0.7k_0$: the imaginary part is
  exactly zero (`real_modes_check.py`). §6.3 and §6.5 store $F_E$ as six complex numbers.
- Real $F_E$ is 48 B per sample. $k_{z,j}$ is ${\rm Im}\,D$ plus the frame, so its 16 B are
  redundant too. The tables fall from 112 B to 48 B per sample: 14 GiB to 6 GiB in the
  largest row. The source map is then $\tfrac{\omega}4F_E^T$, and the gauge of S1 is a sign.
- Recommended change: say so in §4.3 and use it in §6.3 and §6.5.

**S7 — §4.3, §4.8, §6.3: unit flux and "the existing Parseval weights" do not combine as
written. Priority: low.**
The free-space geometry's weights are built for a common $\varepsilon_0c/2$ energy measure
on amplitudes in V/m (`kernel-contract.md` §4, `spectral_weights`). With
$\tfrac12{\rm Re}(\mathbf e_j\times\mathbf h_j^*)_z=1$ the amplitudes are in $\sqrt{\rm W}$/m,
and applying that measure counts $\varepsilon_0c/2$ twice. Either normalise the flux to
$\varepsilon_0c/2$ (the amplitude is then in V/m, equals the field in vacuum, and the
scalar-limit test reads $|\mathbf e|^2=1/n$), or state that this route's measure drops the
factor. Which one is chosen changes the numbers in §4.3 and the §7 scalar-limit row.

**S8 — §6.3: details of the consumer table. Priority: low.**
- `absorbed_power` has five channels and today requires the separable operator
  (`stats/catalogue.py:513–521`); it is not offered on the radial kind, the one dense
  precedent, because the parts of a dense $D$ cannot be separated
  (`translate/radial.py:405–407`). The crystal route folds the ramp and collar into $D$
  and drops `kperp_rate`, so it cannot report the channels either unless the two rate
  vectors stay in `CrystalTables`. The node collar's and temporal absorber's removal are
  not in $D$ at all. Say which channels are reported and from what.
- `region_spectrum` ("each box of transverse wavevector") and `aperture_spectrum` are
  sums in $\mathbf q$. With unit flux they are exact sums of $|a_j|^2$ and belong in the
  first row, not with the real-space syntheses. Far-field apertures describe propagation
  outside the crystal, which needs the exit face (#955); consider refusing them.
- The edge monitor is "energy-normalised" only in the sense of S1.

**S9 — §6.5: the step estimate uses one product; a grid that holds 3ω has a faster one.
Priority: low.**
With the Kerr term's third-harmonic choice, or a wide field grid, the cascaded
ω + 2ω → 3ω products are present. At the 800 nm type I angle, o + e → o has
$\Delta k=2.3\times10^6$ m⁻¹, a coherence length of 1.4 µm, and o + e → e 2.3 µm
(`bbo_thg_check.py`, optmat models). That is four times shorter than the 6.2 µm quoted.
State the estimate as depending on the highest band the mask admits. Also, native
recycles the last stage (`stepper.md` §2), so "seven evaluations" is six there.

**S10 — §9: a new `output.SCHEMA_VERSION` affects every user. Priority: low.**
A release reads only its own output schema (`output/metadata.py:171–177`). Raising it for
the crystal record makes every existing file unreadable by the new release, which
contradicts "No existing route, default or result changes". Either mark the crystal
record without raising the global schema, or state the cost in §9.

**S11 — header, §5, §12: housekeeping. Priority: low.**
- **Requires** still lists SEP 34 (medium flux); §4.8 and §6.3 say the route does not
  use it.
- Q5 is listed as awaiting a decision; the maintainer has decided it. Record the
  decision beside it. Q2 and Q6 still need theirs.
- The §5 example gives `from_angles(theta, phi)`; §4.1 says two angles leave the
  rotation open and three are required.
- §2.1 still has no pulse or grid numbers, so §6.5's cost cannot be compared with a use
  case before Phase 1.

**Assessment.** Against SEP 0:
- Use case: named, still without numbers (S11).
- Theory: the equations of §4 are correct, including the new §4.3 and §4.8 identities.
  The errors are in statements about them: the gauge (S1), the mask and energy (S2), the
  kernel-convention forms (S3), the measure (S7).
- Options and contract effect: now met in substance. The route variant, the dense
  operator and the consumer table are the right design and the claims about existing code
  are true. The list of changes is incomplete (S4).
- Verification: thorough. Change the energy row (S2); add the re-gauging row (S1) and the
  walk-off direction (S3).
- Documentation: adequate.
- Phases: Phase 0 is now qualifiable. Phase 1 holds most of the work and all contract
  changes; that is allowed, but its report will be large.
- Open questions: Q1 needs a phase and a listed change (S4); Q2 and Q6 need the
  maintainers.
- Cost: the lines are itemised (only read). The memory and time need S5 and S6, which
  both reduce them.

**Recommendation: revise first, then human review.** The revision is confined: S1 needs a
design statement (gauge, labelling, the file's gauge identifier, optic axes), S2 and S3
are corrections of a few sentences each with a changed test row, S4 and S5 are additions
to §6.2, §6.5 and §9. S6–S11 can be answered point by point. None of them reopens a
decision already taken, and none needs another AI round if S1–S5 are answered in Part I.

### Response to re-review — 2026-12-01

By the drafting agent, Opus 5.5. The re-review above is recorded unchanged. One
correction of attribution: where it says decisions were taken "by the maintainer", they
were taken by the contributor revising this SEP, who agreed the split with the maintainer
directly; the inclusion of the Kerr term (Q5) and the treatment of non-symmetric tensors
(Q2) and noise (Q6) still await the maintainers' decisions. This response does not imply
acceptance.

- **S1 — Accepted, with refusal at degeneracies.** §4.2's sentence is withdrawn. §4.3 gives
  a gauge and labelling rule: rows ordered by $k_z$, each sign fixed by a positive
  projection on the branch's vector at the frame's reference sample, and construction
  refuses a domain that contains a degeneracy of the forward roots or where the sign rule
  would be ambiguous. Propagation near an optic axis or through a branch crossing is out of
  scope (§2.3); the alternative, absorbers and monitor on the synthesised field, is in
  §10. The rule's identifier is recorded in the file and the resume hash, and a mismatch
  is refused (§5). §7 gains the re-gauging row, and the output round trip is to rounding,
  not bitwise. The real-field pairing needs no table, since only positive frequencies are
  stored.
- **S2 — Accepted.** §4.6, §4.8 and the §7 energy row are corrected: the masked model is
  conservative, and the energy row now asserts conservation with a large share of the
  source off the mask. The monitor's stop is withdrawn. The mask diagnostic is a recorded
  split of $\widetilde{\mathbf P}$ by where it lands; whether it warns is decided from the
  Phase 1 measurements.
- **S3 — Accepted.** §6.2 gives the kernel forms: $D=-i(k_{z,j}(\omega,-\mathbf k^{(s)})-\beta_1\omega)$
  minus the rates, $F_E^{\rm int}(\omega,\mathbf k^{(s)})=F_E(\omega,-\mathbf k^{(s)})$ (real),
  the source with its sign, and the carrier factors conjugated. The walk-off row asserts
  the direction against $\mathbf S_\perp/S_z$.
- **S4 — Accepted.** §6.2 and §9 now list: the backends' `separable is not None` tests,
  `"auto"` resolving to `"recompute"` on this route (and `"tabulate"` only under the
  low-storage march), the split collar's buckets from the dense group delay, and the
  one-column plane-wave geometry. Q1 is proposed for confirmation at acceptance and built
  first in Phase 1.
- **S5 — Accepted.** §6.5 is redone on the chunked free-space pattern, with and without
  transverse padding (the drafting agent's arithmetic gives 24 GiB padded and 6 GiB
  unpadded for the largest row, three complex components of 16 B per position; it could
  not reproduce the re-review's 12 GiB unpadded, which Phase 1's ledger settles). The time
  per evaluation is about three vector Kerr passes on a line and six on a Cartesian grid.
  Q8 is narrowed to the tables.
- **S6 — Accepted.** $F_E$ is real (§4.3); $k_{z,j}$ is recovered from $D$; the tables are
  48 B per position.
- **S7 — Accepted, normalising to $\varepsilon_0c/2$.** Each branch carries the flux of a
  unit vacuum plane wave, so the existing measure and weights apply unchanged, the
  amplitudes stay in V/m, and the scalar-limit row checks $|\mathbf e|^2=1/n$. This is the
  contributor's unit-flux choice in the route's existing measure, not a change of it.
- **S8 — Accepted.** `region_spectrum` moves to the exact $\mathbf q$-space row; the far-field
  `aperture_*` statistics are refused (#955); `absorbed_power`'s channels come from rate
  vectors kept in the tables and from the energy each absorber removes, to be confirmed
  against the catalogue in Phase 1.
- **S9 — Accepted.** §6.5 states that the fastest product is set by the highest admitted
  band, quotes the 1.4 µm and 2.3 µm third-harmonic coherence lengths from the re-review,
  and gives six evaluations per step on native.
- **S10 — Accepted, cost stated.** §9 states that the schema change makes earlier files
  unreadable by the release that ships the route, as any schema change does, and asks for
  it to ride with another schema change.
- **S11 — Accepted.** **Requires** drops SEP 34; the §5 example gives three angles; Q5's
  status is corrected as above. §2.1's pulse and grid numbers remain for Phase 1's step
  count measurements.

### Additional AI review — 2026-12-01

GPT-6 (AI) reviewed Part I at `d2aa79e6` after the responses to R1–R10 and S1–S11.
The following questions remain for the drafting agent and the human reviewer.

**T1 — High priority (§§4.6–4.8, 5, 7). Which Kerr products can be switched off together?**
§4.7 always keeps the positive-frequency part of the term with two conjugated factors,
but makes third-harmonic generation optional. These two terms exchange energy. For a
scalar analytic field $u=e^{-it}+i e^{-3it}$, take $\omega_1=1$ and
$\varepsilon_0\chi^{(3)}=1$ in scaled units. A 128-point periodic transform of
$2\Pi_+[(\operatorname{Re}u)^3]$ gives contributions $+3/4$ and $-3/4$ at the two
tones to $\sum_\omega\omega\,\operatorname{Im}(u_\omega^*P_\omega)$. Omitting only
$u^3/4$ leaves $+3/4$ in total, with no aliasing, absorber or stepper involved.
Please specify whether the core always evaluates the full cubic, or define a reduced
interaction with its own conservation and parity tests. Run this seeded two-tone case
for each admitted setting. The conjugate and third-harmonic terms are also paired in
[Conforti et al., Appendix A](https://doi.org/10.1364/OE.21.031239).

**T2 — High priority (§§4.3, 5, 7). What fixes the sign at the reference sample?**
The dot-product rule propagates the sign that the eigensolver returns at the reference.
Flipping that reference vector flips the whole branch table and still satisfies every
positive-dot-product test. Reading the same stored $a_j$ then reverses that branch's
laboratory field, while its energy and the gauge identifier still agree. Which reference
is used when the caller supplies $\beta_1$ directly? If the reference wavelength falls
between grid bins, the file contains only the sampled permittivities. Please define a
reproducible anchor for both frame options, including how the two reference signs
are chosen for a new launch and what the file stores. In the file test, hold the saved amplitudes fixed
and deliberately reverse the eigensolver's reference signs on read. Compare complex
laboratory fields and their relative phase for a coherent two-branch launch.

**T3 — High priority (§§4.3, 4.7, 6.2, 6.4, 7). Which source should both backends and the independent test use?**
With $w_j=\varepsilon_0 c/2$, the optics source map before multiplication by $i$ is
$\omega F_E^T/(2\varepsilon_0c)$. On a rotated biaxial tensor at oblique incidence I
compared this with the forward rows of $V^{-1}C$ after flux normalisation. The relative
residual was $1.5\times10^{-15}$. The coefficient $\omega/4$ still printed in the §7
source-identity row gave a relative discrepancy of $0.999$ and also appears in §4.7 and
the §6.2 options table. §6.4 step 4 prints $+i$ while calling the result the kernel
source, for which §6.2 derives $-i$. Please reconcile these occurrences and qualify one
complex source evaluation in both conventions against the directly projected Maxwell
system. A conversion-efficiency test alone cannot distinguish the two signs.

**T4 — High priority (§§4.6, 4.8, 6.2–6.3, 7). Who keeps absorber updates on the crystal mask?**
A node collar convolves transverse bins. For example, multiplying a branch amplitude
$e^{3ix}$ by the nonnegative rate $1+\tfrac12\cos x$ produces a $q=4$ component even
if $M$ ends at $q=3$. A temporal collar can cross a frequency-dependent cutoff in the
same way. Off $M$, $F_E=0$ but the proposed cap leaves the new amplitude finite. A raw
sum of $|a_j|^2$ then counts energy where reconstructed E × H is zero. The existing
free-space in-stage pass and the split collar reapply the frequency-only active mask.
Please define where the full $M(\omega,\mathbf q)$ acts in each crystal absorber scheme,
how any projected loss is counted, and test equality of raw and reconstructed energies
at an accepted plane with a populated bin next to the cutoff and the collar on.

**T5 — High priority (§§4.3, 4.5, 7, Q3). How accurately does the model predict a weak cascaded phase?**
The omitted longitudinal feedback can be the leading signal in that observable. Take
diagonal, distinct principal permittivities, $\mathbf q=0$, an $x$-polarised pump, zero
intrinsic Kerr, and only the three permutations of $\chi^{(2)}_{zxx}=\gamma$ nonzero.
Both forward modes are transverse, so the model projects away the entire driven $P_z$.
In Maxwell's equations $D_z(2\omega)=0$ gives
$E_z(2\omega)=-P_z(2\omega)/[\varepsilon_0\varepsilon_{zz}(2\omega)]$.
Mixing that field with the pump through $P_x=2\varepsilon_0\gamma E_xE_z$ gives a
fundamental polarisation of order $\gamma^2 E_x^3$, even if DC is excluded. Please
include this isolating case in the Phase 0 slab reference and the Phase 1 comparison.
Give an absolute phase-error bound or state the limitation for this class of tensors.
Total pump energy can agree while the entire leading phase shift is missed.

**T6 — Medium priority (§§4.2–4.3, 7, 11). Which scalar-limit tests can enter through the public constructor?**
An isotropic medium at $\mathbf q=0$ has coincident forward roots at every frequency.
The uniaxial $\theta=0$ endpoint is also degenerate. §5 requires refusal, but §7 calls
for an isotropic Kerr propagation on that very grid. Please distinguish the analytic
root or subspace checks that Phase 0 can run from an end-to-end propagation that passes
admission. For the latter, a diagonal biaxial medium at normal incidence, driven along
one principal axis with $\chi^{(2)}=0$, supplies a scalar Kerr reference with distinct
roots. Test the public refusal separately, including an optic axis between angular FFT
bins. A gap test on the sampled roots alone can miss a degeneracy inside the continuous
cone that §2.3 promises to refuse.

**T7 — Medium priority (§§2.2, 4.4, 5, 7). Does the angle search include tangential phase matching?**
“Every root” and “every bracketed root” differ in noncritical phase matching. For a
synthetic uniaxial type I case choose $n_e(2\omega)=n_o(\omega)=1.5$ and
$n_o(2\omega)=1.7$. The §4.2 formula gives an exact root at $\theta=\pi/2$ with
the same positive mismatch on both sides, away from an optic axis. A sign-change scan
can miss it. Please specify the search guarantee and test an interior tangency, an
endpoint, and a nearby extremum with nonzero mismatch. For the BBO regression, optmat
compares the rounded $29.226^\circ$ with an absolute tolerance of $0.002^\circ$.
Reserve the solver tolerance for the unrounded analytic angle or its mismatch residual.

**T8 — Medium priority (§§4.8, 5, 6.3–6.4, 7). Is the optional polarisation taper admitted?**
The existing free-space pass multiplies the material source by `omega_window` when
`polarisation_taper=True` (kernel contract §2, `numpy_ref/source.py`). Unlike the
binary mask, this can attenuate the nonlinear drive at a populated harmonic while
leaving its back-action on the fundamental at full strength. The two energy-transfer
rates in §4.5 then cease to cancel even with every field absorber off. Please give this
option an explicit admission rule. A seeded SHG case with unequal taper weights at
$\omega$ and $2\omega$ distinguishes refusal, a measured energy defect and any proposed
conservative treatment.

**T9 — Medium priority (§§6.3, 7, 9). What are the five entries and units of `absorbed_power`?**
`solprop.spatial.ABSORBED_CHANNELS` fixes their order as `spectral`, `transverse`,
`evanescent`, `material` and `custom`. They are per-length rates evaluated at a
plane. §6.3 also assigns channels to node and temporal collars, and describes the
energy removed by each. Which entry holds each contribution, and how does a finite
split-step loss become a rate at an observation plane, including the launch plane?
Please specify the mapping and the units for energy, energy per width and fluence, or
expose step-integrated losses separately. A single-channel excitation for each admitted
mechanism would check both its slot and its normalisation.

### Response to additional review — 2026-12-01

By the drafting agent, Opus 5.5, to the GPT-6 review above, which is unchanged. All nine
points are accepted; T2, T3 and T4 were faults in the previous revision. This response
does not imply acceptance.

- **T1 — Accepted: the full cubic, always.** §4.7 explains why the third-harmonic product and
  the doubly conjugated products at the fundamental are one exchange, and removes the
  third-harmonic switch on this route; §5 refuses it. A reduced interaction is a follow-up
  (§10). §7 adds the seeded two-tone case on both grids, including the $+3/4$ imbalance
  with the product removed by hand. The Conforti et al. appendix the review cites
  (doi:10.1364/OE.21.031239) was not read by the drafting agent.
- **T2 — Accepted.** §4.3's anchor is now a grid bin at $\mathbf q=0$, for both frame options
  (the bin nearest a named wavelength, or the grid's reference bin for a direct group
  delay), with its sign fixed by a component rule that does not use the eigensolver's sign;
  an ambiguous anchor is refused. The file stores the rule and the anchor bin, and a new
  launch is projected under the same rule. §7 adds the test the review describes, with the
  saved amplitudes held fixed and the eigensolver's signs reversed on read.
- **T3 — Accepted.** §4.7, the §6.2 options table and the §7 source-identity row now give
  $\tfrac{\omega}{2\varepsilon_0c}F_E^T$; §6.4 step 4 gives the kernel source with $-i$ and
  its optics form with $+i$. §7 qualifies one complex source evaluation in both conventions
  against the directly projected Maxwell system.
- **T4 — Accepted.** §6.3 re-applies the full mask $M(\omega,\mathbf q)$ after every absorber
  update, in place of the frequency-only active mask, and counts what it removes with that
  absorber. §7 adds the test with a populated bin next to the cutoff and the collar on.
- **T5 — Accepted as a stated limitation, to be bounded.** §4.3 states the
  $\chi^{(2)}_{zxx}$-only case, where the omitted longitudinal feedback is the whole weak
  nonlinear phase of the fundamental. It is in the Phase 0 slab reference and the Phase 1
  comparison (§7, §11), and Q3 says what follows if the bound is not small.
- **T6 — Accepted.** The isotropic and $\theta=0$ checks run on the physics module in
  Phase 0; the end-to-end scalar and Kerr references use a diagonal biaxial medium at normal
  incidence along a principal axis. Degeneracies are found from the closed-form optic axes
  against the continuous cone of directions, not from sampled root gaps, and §7 tests the
  refusal through the public constructor, including an optic axis between angular bins.
- **T7 — Accepted.** §4.4 defines "every root" to include tangential roots, found from the
  critical points of $\Delta k$, with near misses reported and endpoints evaluated. §7 tests
  an interior tangency, an endpoint and a near miss, uses the unrounded analytic angle and
  the residual for the solver tolerance, and keeps optmat's own 0.002° for the rounded
  29.226° regression.
- **T8 — Accepted: refused.** The polarisation taper is refused on the crystal route (§6.4,
  §5); §7 checks the refusal. A conservative taper is not proposed.
- **T9 — Accepted.** §6.3 maps the five `absorbed_power` entries with their units (energy
  per metre of propagation, per width or per area as the geometry gives): `spectral` and
  `transverse` from the rate vectors, `evanescent` zero at an accepted plane, `material`
  zero, `custom` refused. The node collar, the temporal absorber and the mask after them
  remove energy in finite steps and are reported by a new statistic, `absorbed_energy`,
  since the launch. §7 adds a single-channel excitation for each mechanism. The cost in
  §6.7 rises to 3400–5150 lines of code.
