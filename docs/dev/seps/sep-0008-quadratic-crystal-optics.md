# SEP 8 — Second-order nonlinearity and birefringent crystal optics

| | |
|---|---|
| **SEP** | 8 |
| **Title** | Second-order nonlinearity and birefringent crystal optics |
| **Author** | John Travers |
| **Drafting agent** | GPT-6 Astra; GPT-6 (2026-10-22 coordination with SEP 31; 2026-10-23 split to SEP 34); Opus 5.5 (2026-12-01 narrowed to the core route) |
| **Status** | Draft |
| **Review status** | In review |
| **Reviewers** | Fable 5.2 (AI) |
| **Type** | Feature |
| **Created** | 2026-09-27 |
| **Resolution** | — |
| **Requires** | SEP 3 (optmat materials and identities); SEP 34 (medium flux) |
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
optional isotropic Kerr term, a labelled approximation, acts on the same field. It runs on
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
  and multiphoton absorption.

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
| `translate.spatial.SeparableOperator` | A frequency-only $k^2$ and a transverse $k_\perp^2$; "every coefficient is shared by" the two polarisation rows | A different $k_z$ for each of two branches at each $(\omega,\mathbf q)$ |
| `LinearOperator` (`kernel-contract.md`) | A diagonal generator $D$ over `(n_modes, n_pol, n_omega)`; `coupled_flow` for coupled channels | Either a diagonal $D$ in the branch basis, or a 2×2 block (§6.2) |
| `spatial.SpatialMedium` | A scalar index (gas, glass, constant, mixture) | A principal-axis permittivity, an orientation and a χ⁽²⁾ tensor |
| `physdata` optmat adapters | Uniaxial crystals one ray at a time (`axis="o"` or `"e"`) | The two or three principal-axis models together |
| `nonlinear.responses.ResponseTraits`, `translate.responses.CompiledResponses` | Scalar, vector-isotropic and tensor (Raman) responses on two transverse components; no quadratic response | A quadratic contraction on three physical components |
| General-modal E/H tables (`Transform.modal_tables`) | Three physical components with `n_pol = 1` | The precedent for three components alongside a two-row state |
| `SpatialFlux` and `translate.flux` (SEP 34) | Scalar TE admittance $\varepsilon_0c^2k_z/\omega$ on each component, "not the full TE/TM Maxwell metric" | The crystal's E × H flux |
| Envelope grids | $\omega=\omega_0+v$; THG frame subtracts only $\beta_1\omega$; carrier $e^{2i\omega_0t}$ when a harmonic is compiled | A carrier-mixing frame for χ⁽²⁾, and a carrier commensurate with the window (§4.5) |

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

Where the two forward roots coincide (an optic axis), individual branch vectors are
not unique but the two-dimensional forward subspace and its propagator are. Any basis
of it is valid, provided the synthesis and projection maps at that sample use the same
basis (§4.3). Bases are never interpolated between samples, so no continuity of the
eigenvector gauge is needed.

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

From $V_+$ follow the maps $F_E(\omega,\mathbf q)$ (3×2) and $F_H$ (3×2) from branch
amplitudes to the full electric and magnetic fields, including $E_z$ and $H_z$ from the
linear relations above, and the source map $S=L_+C$ (2×3). The nonlinear polarisation is
evaluated from the linear reconstruction $\mathbf E=F_E\,a$; feeding the algebraic
$-P_z/(\varepsilon_0\varepsilon_{zz})$ term back into the constitutive evaluation would add
corrections of higher order in $\chi^{(2)}E$, which this model omits, as it omits backward
feedback. The small parameter is $\|\chi^{(2)}E\|/\|\boldsymbol\varepsilon\|$, together with
weak coupling to the backward pair; accumulated conversion need not be small. Near a
backward degeneracy or grazing propagation, a small $d$ alone does not make the
approximation valid (Q3).

In the branch basis the linear propagation over $\Delta z$ is diagonal,
$a_j\to e^{ik_{z,j}\Delta z}a_j$, and local in $(\omega,\mathbf q)$: no coupling between
transverse columns.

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
phase-matching helper returns every bracketed root in the requested interval, with its
branches and its sensitivities, never the minimum of a coarse scan.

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

**Carrier lattice.** The carrier factors $e^{\pm i\omega_0t}$ are exact on the periodic
time window only if $\omega_0$ is an integer multiple of the frequency spacing
$\delta\omega=2\pi/T$. Today's envelope grid puts $\omega_0$ at bin zero of its offset
axis but does not make it commensurate. The proposal requires it for crystal runs:
construction moves $\omega_0$ to the nearest commensurate value and reports the shift
(Q4).

**Frame.** A moving frame that subtracts only $\beta_1\omega$ leaves every resonant
frequency sum unchanged. A constant phase $\beta_0$ does not: it adds
$e^{\pm i\beta_0z}$ factors to the quadratic source, a false mismatch. The THG frame
already subtracts only $\beta_1\omega$; the crystal route uses it on both grids, and the
choice is declared as "this run mixes carriers" rather than borrowed from a flag named for
third harmonics. The frame is common to both branches: their difference is physics.

**Resolution.** A real quadratic product reaches twice the highest frequency present, so
the fine temporal grid must hold that support before cropping. The same holds in
transverse wavevector: two populated wavevectors sum. Temporal padding does not prevent
transverse aliasing; the transverse product is padded, or the populated band is admitted
only with a demonstrated margin, in both axes. A crystal run also refuses any populated
$(\omega,\mathbf q)$ sample beyond a stated fraction of the branch cutoff, and zero
frequency: nothing divides by it or replaces a missing index by vacuum.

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
that the source map $S$ projects. A crystal's third-order response is anisotropic (BBO's
is discussed by Bache et al. [7]); the isotropic form is an approximation, named as such
in the interface and the output, and the anisotropic tensor is a follow-up.

For a linearly polarised wave of index $n$, with $E=\tfrac12(Ae^{i(kz-\omega t)}+{\rm c.c.})$
and $I=n\varepsilon_0c|A|^2/2$, the self-phase index change is $n_2I$ with

$$
n_2=\frac{3\chi^{(3)}}{4\varepsilon_0cn^2},
$$

so a quoted $n_2$ converts with the index of the branch it was measured on, which the
input records. (The drafting agent derived this on 2026-12-01 from the phasor of
$(\mathbf E\cdot\mathbf E)\mathbf E$ at $\omega$, $\tfrac34\varepsilon_0\chi^{(3)}|A|^2A$.)
The coefficient must be the **intrinsic** electronic response. A measured $n_2$ of a
quadratic crystal can include the cascaded χ⁽²⁾ phase of §4.5, which this route computes
from the propagated harmonic; using such a value would count cascading twice [7].

On the envelope grid, $(\mathbf E\cdot\mathbf E)\mathbf E$ expands with
$E=(\mathcal E+\mathcal E^*)/2$ into products at $+3\omega_0$ ($(\mathcal E\cdot\mathcal
E)\mathcal E$), at $+\omega_0$ ($(\mathcal E\cdot\mathcal E)\mathcal E^*$ and
$2(\mathcal E\cdot\mathcal E^*)\mathcal E$), and their conjugates. A product with two
conjugated factors has support $\omega_c-\omega_a-\omega_b$, which is negative for every
triple when the populated band spans less than an octave; beyond an octave it reaches
positive frequencies and is kept under the projection of §4.6, like every other term with
positive support. Whether third-harmonic products are retained is the user's declared
choice, as for the existing envelope Kerr response; the carrier lattice of §4.6 applies to
the $e^{\pm 2i\omega_0t}$ factors as well. A cubic product reaches three times the highest
populated frequency, which sets the fine temporal support and the transverse product
margin when the Kerr term is present.

#### 4.8 Flux and energy

The cycle-averaged axial flux of the analytic fields is

$$
S_z=\tfrac12{\rm Re}\left[\mathcal E_x\mathcal H_y^*-\mathcal E_y\mathcal H_x^*\right],
\qquad U=\int dt\,dA\,S_z .
$$

For a single forward mode with unit amplitude, $w_j=\tfrac12{\rm Re}(\mathbf e_j\times
\mathbf h_j^*)_z>0$. In a transparent medium two forward modes of distinct $k_z$ carry no
cross flux, so the spectral energy is $\sum_jw_j|a_j|^2$; in a degenerate subspace the
basis is chosen flux-orthogonal. For Cartesian fields the existing Parseval weights and
temporal factors apply; a line gives J/m and a plane wave fluence in J/m². Multiplying a
vacuum energy by one carrier index does not give this; nor does SEP 34's scalar
admittance, which the crystal route does not use.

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
| `CrystalMedium` | Principal-axis permittivity models (two or three), the principal frame's handedness, a χ⁽²⁾ tensor in that frame with its form (`"d"` or `"chi2"`), its provenance, and an explicit `symmetrise=False`; optionally an isotropic intrinsic `chi3` (m²/V²) with its provenance and the declared third-harmonic choice; validated once |
| `CrystalOrientation` | A proper 3×3 rotation, or three angles in rad under one documented convention |
| `Simulation.from_crystal` | Medium, orientation, length (m), temporal grid, transverse grid (`FreeGrid`, `LineGrid`, or the plane-wave case), launch and backend, with the existing run and output interface |
| Launch | Laboratory $x$/$y$ fields inside the crystal, projected on the forward branches; energy normalised by the crystal flux (J, J/m or J/m²); branch-aware helpers (`ordinary`, `extraordinary`, `slow`, `fast`) that keep the frequency-dependent eigenpolarisation |
| `crystal_phase_matching` | Roots in an interval of angle, with branches, $\Delta k$, walk-off, group-velocity mismatch and sensitivities |

```text
medium = CrystalMedium(
    permittivity=(eps_o, eps_o, eps_e),          # per-axis models, principal frame
    chi2=d_bbo, form="d", source=bbo_reference,  # 3x6, m/V, cited
)
orientation = CrystalOrientation.from_angles(theta=0.51, phi=0.52)
simulation = Simulation.from_crystal(
    medium=medium, orientation=orientation, length=1e-3,
    grid=field_grid, transverse=line_grid,
    launch=CrystalLaunch.branch("ordinary", pulse, energy_per_width=2e-6),
    backend="native",
)
result = simulation.run()
```

Refused, by name: a rotation that is not proper; a tensor that is not symmetric within
tolerance unless `symmetrise=True`; a populated frequency outside a model's range;
evanescent, grazing or near-degenerate forward and backward branches; insufficient
temporal or transverse product support; an incommensurate carrier; a radial grid; any
response other than the χ⁽²⁾ tensor and the medium's isotropic Kerr term (Q5); and any
noise model (Q6). Saved fields keep
laboratory $x$/$y$ components; the output records the crystal, the orientation, the tensor
and its provenance, the frame and the flux convention, and older processing refuses a
crystal file rather than computing a scalar energy from it.

### 6. Implementation strategies

#### 6.1 Layers

Physics (`solprop.crystal` and `solprop.nonlinear.quadratic`): the medium, orientation,
tensor validation and rotation, the 4×4 system and the forward-mode solver, the analytic
limits and the phase-matching helper. Translation: the per-sample maps, admission
(support, cutoff, conditioning, memory) and the flux plan. Backends: arrays only; they
never evaluate a material model, solve an eigenproblem or find a root. No new dependency:
NumPy and SciPy cover the decompositions and the reference solutions.

#### 6.2 The state and the linear step

Two options for the state:

| Option | Linear step | Nonlinear step | Assessment |
|---|---|---|---|
| Laboratory $(E_x,E_y)$ | A 2×2 block $U{\rm diag}(e^{ik_{z,j}\Delta z})U^{-1}$ per sample, through `coupled_flow`-like tables | $F_E$ on the laboratory state | Keeps the saved meaning inside the kernel, but needs a non-diagonal linear leaf, its exponential in the interaction picture, and a singular-$U$ refusal |
| **Branch amplitudes $a_j$** (recommended) | The existing diagonal $D$, which already varies with mode (transverse column) and polarisation row | $F_E$ and $S$ act on $a$ directly | No new linear machinery; the laboratory field is formed at the launch and output boundaries in translation |

With branch amplitudes the kernel's `(n_modes, n_pol, n_omega)` state is reinterpreted on
this route only: `n_pol = 2` indexes the two forward branches. The interface and saved
files keep laboratory $x$/$y$; the conversion is one map per sample, at translation. The
interaction-picture steppers are unchanged, and the frame is the common $\beta_1\omega$.

#### 6.3 The nonlinear evaluation and the seam

One evaluation:

1. Synthesise the three electric components, $\widetilde{\mathbf E}=F_E\,a$, per sample.
2. Inverse transverse transforms, then inverse temporal transforms, to three real
   components (or three complex envelopes) on the fine grid.
3. Contract the laboratory tensor (rotated once, at translation) with the six products;
   on the envelope grid, form the two carrier terms of §4.6. Add the isotropic Kerr term
   of §4.7 on the same three components, when present, into the same polarisation.
4. Forward transforms of the three components, the projection to positive frequencies,
   the source map $S$ and the route prefactor.

The new typed leaf (a component on `SpatialRoute`, or a new route variant; Q7) carries
$F_E$ (3×2), $S$ (2×3), the laboratory tensor (3×6 real), the Kerr coefficient, and the
per-branch flux weights. Three components instead of two make the transform count 3/2 of
the vector Kerr pass; the Kerr term adds no transforms. The existing Kerr response is not
reused on this route, because it acts on the stored rows, which here are branch
amplitudes; the crystal pass owns the term. The
seam change rewrites the frozen tables of `tests/backends/test_driver.py` and adds a
release-note fragment, in the phase that introduces it. Each backend's
`_refuse_unsupported` refuses the leaf until it prepares it.

#### 6.4 Memory and time

A dense table of $F_E$, $S$ and the branch wavenumbers is 14 complex numbers, 224 B, per
$(\omega,\mathbf q)$ sample; with the flux weights and the output map, about 300 B. At the
state's spectral sizes:

| Grid (columns × frequencies) | One state | Dense maps |
|---|---|---|
| line, 256 × 2049 | 16 MiB | about 150 MiB |
| Cartesian, 64 × 64 × 1025 | 128 MiB | about 1.2 GiB |
| Cartesian, 256 × 256 × 2049 | 4 GiB | about 37 GiB |

Allocation arithmetic, not recommended grids. Line and small Cartesian problems fit;
large Cartesian ones need the maps compressed or recomputed in tiles (Q8). The table is
built in bounded tiles at translation and counted in the memory ledger. The contraction is
$O(M_f)$ on the fine grid; the cost that matters is the transforms (3/2 of the vector
Kerr pass) and the physics: the harmonic or idler band widens the grid, walk-off and
noncollinearity widen the transverse window, and a fast exchange shortens steps. Benchmarks
follow `benchmarks.md`: ten steps, both grids, line and small Cartesian, translation
reported separately.

#### 6.5 Backends

`numpy_ref` first, as the oracle; native CPU after, with the same leaf and the same
order of operations, validated against it within summation bounds (one linear application,
one nonlinear evaluation, one step, eight steps, each statistic, a short run). The
eigenproblems run at translation, in Python, for both backends. GPU qualification follows
the standing policy of `backends.md`, later.

#### 6.6 Cost

An estimate, to be compared with `poe size` at Final: about 2200–3300 lines of code
(physics 850–1300, translation 550–750, `numpy_ref` 230–330, native 550–900, interface and
output 300–400), 1100–1600 lines of docstrings and 2800–4000 lines of tests. The isotropic
Kerr term accounts for about 150–300 lines of code and 300–500 of tests. The main
uncertainty is the native leaf and the envelope projection.

### 7. Verification and validation

Three questions stay separate: whether the discrete code solves its equations (parity,
convergence), whether the forward model is adequate (Maxwell checks), and whether a
material record describes a crystal (data validation, mostly optmat's).

| Test | Reference or invariant | Quantity; what sets the tolerance |
|---|---|---|
| Contraction | Explicit 3×3×3 sum; one- and two-tone expansions | Full $\mathbf P$ with mixed factors; operation-count rounding |
| Rotations | Rotating fields, tensor and geometry together | Laboratory observables invariant; norm and conditioning bound |
| Symmetry | Point-group operations on the user tensor | Forbidden entries; Kleinman check and its tolerance |
| Modes | The 4×4 system against $Q\varepsilon^{-1}Q$ and the Maxwell nullspace; isotropic, uniaxial ($n_o$, $n_e$ limits) and biaxial cases | Roots, E/H residuals, flux sign; backward error times condition number |
| Degeneracy | A rotated basis inside a degenerate subspace | Propagator, source and flux unchanged |
| Walk-off and diffraction | Gaussian centroid against $-\nabla_{\mathbf q}k_zL$; width against the Hessian | Taylor remainder plus window and sampling error |
| Delay | Narrowband arrival against $\partial_\omega k_zL$ | Taylor and window error |
| Scalar limit | Isotropic collinear source prefactor (§4.3) | Exact to rounding |
| Undepleted SHG, SFG | sinc² law and the SFG solution, versus length and mismatch | Complex amplitude; envelope and depletion bounded separately |
| Depletion | High-accuracy coupled-wave ODE [1] | Amplitudes, phases and Manley–Rowe invariants; ODE tolerance below the tested error |
| OPA | Analytic gain with mismatch; phase-sensitive degenerate case | Signal gain, idler phase |
| Cascading | Large-mismatch asymptotic phase, both signs | Phase and its $1/\Delta k$ scaling |
| Isotropic Kerr | With χ⁽²⁾ off in an isotropic medium, the existing scalar Kerr response; self-phase $B$-integral of a narrowband pulse | Phase and spectrum; stepper envelope |
| Kerr with cascading | χ⁽³⁾ alone, χ⁽²⁾ alone at large mismatch, and both: the nonlinear phases add at leading order | Phase versus intensity; the $1/\Delta k$ expansion's remainder |
| Energy | Total E × H energy in a lossless run, with and without the Kerr term | Conservation to the stepper's accuracy envelope |
| Field/envelope | The same physical problem on both grids | Complex spectra and conversion, not harmonic magnitudes alone |
| Geometry | Line against a $y$-invariant Cartesian problem; both transverse axes | Per-width units; parity of axes |
| Noncollinear SFG | Transverse momentum sum and spatial separation | Centroids and mismatch |
| Material-name independence | A generic supplied tensor and permittivity | Same results as a named crystal with the same numbers |
| Backends | `numpy_ref` against native | Summation bounds, `testing.md` |

The forward approximation (Q3) is bounded against a small independent Maxwell
calculation: a resolved, weakly nonlinear one-dimensional slab solved in the frequency
domain without the forward projection, comparing generated fields, longitudinal fields
and backward energy as the angle and intensity vary. Published frequency-domain theory for
anisotropic media [8] is a further consistency check. A stored Luna.jl run of uniaxial,
in-plane SHG is a witness for the line route, not a reference.

Convergence: three levels each in step, temporal band and window, and transverse spacing
and window, on smooth problems. The step controller's global norm can hide error in a weak
generated band behind the pump; Phase 0 measures it against absolute weak-band error, and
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
and to `architecture.md`, `conventions.md` (the branch meaning of `n_pol` on this route)
and `kernel-contract.md`. Differences from Luna.jl's crystal propagation go on
[Differences from Luna](../../guide/workflows/luna.md). Each manual page ends with a link to
this SEP at Final.

### 9. Compatibility and impact

No existing route, default or result changes; the crystal leaf is absent elsewhere and
allocates nothing. The seam gains a typed leaf (frozen tables rewritten, fragment added).
The output schema gains the crystal metadata and flux convention (a new
`output.SCHEMA_VERSION`). SEP 34's scalar flux is unchanged for scalar media. On the
crystal route only, `n_pol` inside the kernel indexes forward branches, while the
interface and files keep laboratory $x$/$y$. Deliberate differences from Luna.jl's crystal
propagation (three-component field and $P_z$, biaxial media, flux normalisation, the
carrier lattice, and a Kerr term on the three-component field rather than on the two
transverse components) are recorded on the differences page.

### 10. Alternatives considered

| Alternative | Assessment |
|---|---|
| A scalar $d_{\rm eff}$ response on today's free-space medium | Fine for teaching; no modes, rotations, flux or noncollinear mixing |
| Laboratory $x$/$y$ as ordinary/extraordinary branches with $E_z=0$ | Valid only with the optic axis in a laboratory plane and small angles; misses $E_z$, $P_z$, biaxial media and out-of-plane directions |
| Laboratory state with a 2×2 linear block | Viable (§6.2), but needs new linear machinery for no physical gain |
| Three electric components as the state | A constrained longitudinal component and redundant integration |
| Separate pump, signal and idler envelopes | Cheapest for isolated narrow bands [9]; misses unforeseen cascades and overlapping bands; kept as an independent reference |
| A full two-frequency convolution | General, $O(N_\perp N_\omega^2)$; small oracle tests only |
| FDTD or bidirectional propagation | Broader validity, different state and cost; outside a forward route |

### 11. Phases

All phases are commits on the one branch `feature/sep-0008-quadratic-crystal-optics`,
in one draft pull request (SEP 0), each with targeted checks locally, a report in Part II
and the full gate on CI.

**Phase 0 — Mathematical qualification.** The physics module's mode solver, tensor
handling and analytic limits, with their tests; the independent Maxwell reference of §7;
the measured forward-approximation bounds (Q3); the carrier and transverse-support
decisions (Q4); the weak-band controller measurement (Q9); the memory model (Q8).
No route yet.

**Phase 1 — `numpy_ref` field-grid route.** Plane wave, line and Cartesian; the seam leaf;
launch and output; flux; the phase-matching helper; native refusal by name. The tensor,
mode, walk-off, SHG, SFG, depletion, OPA, cascading, energy and geometry rows of §7. The
manual page and the SHG tutorial.

**Phase 2 — `numpy_ref` envelope grid and isotropic Kerr.** The envelope products,
projection, carrier lattice and carrier-mixing frame; the isotropic Kerr term on both
grids; field/envelope parity in complex spectra, conversion and back-conversion; the Kerr
rows of §7.

**Phase 3 — native CPU.** The same leaf and passes; the backend parity matrix; memory
ledger; benchmarks on ten steps.

**Phase 4 — Closure.** The gallery worked example, the Luna differences, remaining
manual updates; open questions moved to issues; Final.

### 12. Open questions

1. **Q1 — Plane waves; before Phase 1.** A one-column `LineGrid`/`FreeGrid` at
   $\mathbf q=0$ reporting fluence, or a separate plane-wave grid? Recommend the former,
   with the measure recorded in the output so that no box area becomes a pulse energy.
2. **Q2 — Non-symmetric tensors; before acceptance.** Refuse a tensor that is not fully
   symmetric unless the user asks for its symmetric part (recommended), or admit the
   non-conservative tensor as given? The latter breaks energy conservation in lossless
   runs.
3. **Q3 — Forward accuracy; Phase 0.** What bounds on angle, intensity and branch
   separation make the omitted backward and longitudinal feedback negligible? Recommend
   admission limits measured against the Maxwell reference, not promised in advance.
4. **Q4 — Carrier lattice; Phase 0.** Move $\omega_0$ to the nearest commensurate value
   (recommended), or qualify an exact remapping? And: transverse product padding, or
   admission with a measured margin?
5. **Q5 — Other responses; before acceptance.** The proposal admits one isotropic
   intrinsic Kerr term on the three-component field, as a labelled approximation (§4.7),
   and refuses every other response. To confirm at acceptance: that this approximation is
   wanted in the core, and that anisotropic crystal Kerr remains a follow-up (#277).
6. **Q6 — Noise; before acceptance.** Refuse noise on the crystal route (recommended):
   input shot noise in a crystal is the subject of the OPG follow-up.
7. **Q7 — Seam shape; Phase 1.** A crystal component on `SpatialRoute`, or a new route
   variant? Decide when the leaf's fields are known.
8. **Q8 — Map storage; Phases 1–3.** Dense maps for admitted sizes, then compression or
   tiled recomputation for large Cartesian runs, with errors bounded in $L\,\delta k_z$,
   source and flux, never by relative index error alone.
9. **Q9 — Weak-band error control; Phase 0.** Is the global norm, or the provisional
   weighted norm, adequate for small conversion? A broader controller change needs its
   own agreement.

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
