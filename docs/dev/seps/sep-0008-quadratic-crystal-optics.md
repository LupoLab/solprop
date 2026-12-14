# SEP 8 — Second-order nonlinearity and birefringent crystal optics

| | |
|---|---|
| **SEP** | 8 |
| **Title** | Second-order nonlinearity and birefringent crystal optics |
| **Author** | John Travers |
| **Drafting agent** | GPT-6 Astra; GPT-6 (2026-10-22 coordination with SEP 31; 2026-10-23 split to SEP 34); Opus 5.5 (2026-12-01 narrowed to the core route); Fable 5.2 (2026-12-09 focused-beam verification case); Fable 5.2 (2026-12-10 restructure of Part I for readability); Opus 5.5 (2026-12-11 Phase 0 findings applied to Part I); Opus 5.5 (2026-12-11 decisions for the Phase 1 build recorded in Part I) |
| **Status** | In progress |
| **Review status** | Reviewed |
| **Reviewers** | Fable 5.2 (AI); GPT-6 (AI); Chris Brahms (human) |
| **Type** | Feature |
| **Created** | 2026-09-27 |
| **Resolution** | Accepted by John Travers, 2026-12-13, in pull request [#1015](https://github.com/LupoLab/solprop/pull/1015); Part I is frozen from here |
| **Requires** | SEP 3 (optmat materials and identities) |
| **Supersedes** | — |
| **Superseded-by** | — |
| **Implementation** | Chris Brahms with Opus 5.5 and Fable 5.2 (AI), on `feature/sep-0008-quadratic-crystal-optics`, pull request [#1014](https://github.com/LupoLab/solprop/pull/1014); Phases 0 to 2 and the first part of Phase 3 (the native CPU stage on field grids) reported in Part II; the rest of Phase 3 (absorbers, statistics, the default run, the low-storage march and the device qualification) next |
| **Manual pages** | — |

## Part I — Proposal

### 1. Abstract

This proposal adds forward propagation through a bulk birefringent crystal with a
second-order (χ⁽²⁾) nonlinearity. It covers second-harmonic generation (SHG),
sum-frequency generation (SFG), difference-frequency generation (DFG) and seeded optical
parametric amplification (OPA), with depletion, back-conversion and cascading, in uniaxial
and biaxial crystals at any fixed orientation.

At each frequency and transverse wavevector a transparent crystal supports two
forward-travelling plane waves, called the two forward branches in this proposal. They are
exact solutions of Maxwell's equations. The simulation propagates the complex amplitudes
of these two waves. Birefringence, spatial walk-off, anisotropic diffraction and
group-velocity mismatch are therefore contained in the linear step and need no separate
model. The nonlinear step rebuilds the full three-component electric field, contracts it
with a constant, user-supplied χ⁽²⁾ tensor, and projects the resulting polarisation back
onto the two branches. An optional isotropic Kerr term, a labelled approximation, acts on
the same field.

The amplitudes are in the equal-flux normalisation: a branch with amplitude $a$ carries
the axial flux $\tfrac{\varepsilon_0c}{2}|a|^2$, which is the flux of a vacuum plane wave
of the same amplitude. Their squared norm, with the $\varepsilon_0c/2$ measure, is then
the true axial (E × H) energy, which the route reports.

The route runs on real-field grids and analytic-envelope grids (called field grids and
envelope grids below), in plane-wave, line (one transverse dimension) and Cartesian
geometries, on the reference backend `numpy_ref` and on the native CPU build, and on the
native device builds once qualified on a device (§6.9). In the code it needs a new route
variant. On the line and Cartesian geometries it also needs a linear operator that holds a
separate phase factor for each branch at each grid sample (a dense operator, §6.4), which
they do not carry today. Success is judged against analytic mixing limits, an independent
coupled-wave solution, checks of the branches against Maxwell's equations, conservation
laws, and parity between field and envelope grids and between the two backends. Optical
parametric generation (OPG) from vacuum, interfaces, dispersive χ⁽²⁾, domain reversal and
loss are left to later proposals (§2.4).

### 2. Motivation and scope

#### 2.1 Use cases

The first problems are femtosecond type I and type II frequency conversion in
β-barium borate (BBO), seeded noncollinear parametric amplification in BBO, and
second-harmonic and sum-frequency generation in lithium triborate (LBO). They need more
than two independently supplied refractive indices, for four reasons:

- a focused beam samples a range of directions;
- the eigenpolarisations depend on frequency and direction;
- the electric field is not perpendicular to the wavevector;
- LBO has three principal indices, not an ordinary and extraordinary pair.

A simulation that handles one of these and approximates the rest is easy to build and hard
to trust. This proposal builds the smallest route that is consistent with Maxwell's
equations throughout. It leaves the rest to later proposals that build on it.

#### 2.2 The approach in brief

A run has five parts. The equations are collected in §4.12.

1. Before the run, Maxwell's equations are solved for the two branches at every grid
   sample $(\omega,\mathbf q)$. In a uniaxial crystal they are the ordinary and the
   extraordinary wave. Each has an axial wavenumber $k_z$ and a three-component field.
2. The stored state is the pair of amplitudes $a_0$, $a_1$ of the branches at each sample.
3. A linear step of length $\Delta z$ multiplies each amplitude by $e^{ik_z\Delta z}$.
4. A nonlinear evaluation forms the electric field from the amplitudes, evaluates the
   polarisation in the laboratory frame, and projects it on the branches.
5. The output is the amplitudes, with the data needed to rebuild the field.

#### 2.3 In scope

- Homogeneous, transparent, non-magnetic dielectric crystals with a real symmetric
  dielectric tensor, uniaxial or biaxial, at a fixed orientation given by a proper
  rotation from the crystal's principal frame to the laboratory.
- The two forward branches at every $(\omega,k_x,k_y)$ from the 4×4 Maxwell system,
  with the three-component electric field and the magnetic field of each.
- A constant (instantaneous, dispersionless) χ⁽²⁾ tensor supplied by the user with its
  provenance, in a declared frame. The conservative (fully index-symmetric) form is the
  model. A measured tensor that is not symmetric is symmetrised only on explicit request
  (§4.1; open question Q2, §12).
- An optional isotropic, instantaneous Kerr term with a user-supplied intrinsic χ⁽³⁾,
  acting on the three-component physical field alongside χ⁽²⁾, as an explicitly labelled
  approximation to the crystal's anisotropic third-order response (§4.10).
- Real-field and analytic-envelope grids, with the exact envelope products and
  positive-frequency projection.
- Plane-wave, line and Cartesian geometries, including noncollinear beams.
- A launch already inside the crystal, with its energy measured by the crystal's own
  axial flux.
- True axial E × H energy and fluence, and per-branch diagnostics.
- A phase-matching helper that finds every zero of the phase mismatch in an interval of
  angle and returns the branches, mismatch, walk-off and group-velocity mismatch.
- `numpy_ref` and the native CPU build, with parity; the native device builds (CUDA,
  HIP), supported once that parity has passed on a device (§6.9).

#### 2.4 Not in scope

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
- the longitudinal feedback that the forward model omits (§4.6)
  ([#1008](https://github.com/LupoLab/solprop/issues/1008));
- temperature as a run parameter, beyond what the chosen material models already fix;
- the anisotropic χ⁽³⁾ tensor of a crystal (beyond the isotropic term of §4.10), Raman
  and multiphoton absorption;
- propagation whose band and cone of directions contain an optic axis or a crossing of the
  two forward branches (§4.5), which needs a stored basis without a fixed gauge (§6.3).

Also out of scope: radial geometry (a birefringent crystal breaks cylindrical symmetry),
guided-wave quadratic routes, media that vary along $z$, resonators, bidirectional
propagation, terahertz generation and optical rectification.

### 3. Context

#### 3.1 Terms used in this proposal

The terms below are solprop's own and are needed from here on. Each is defined in the
design pages named in brackets: [architecture.md](../architecture.md),
[kernel-contract.md](../kernel-contract.md), [conventions.md](../conventions.md) and
[decisions.md](../decisions.md). Terms that are first needed in §5 or later are in the
glossary of Appendix B.1. The mathematical symbols are in Appendix D.

| Term | Meaning |
|---|---|
| translation | The layer that turns the user's physics objects into validated arrays, once per problem, before the run (architecture.md §3). "Built at translation" means built once, before propagation starts. The word is not used here in its geometrical sense. |
| backend | The code that executes the run on the arrays. There are two, both in binary64: `numpy_ref`, the readable reference in NumPy that is the standard for numbers (also called the oracle), and `native`, the compiled CPU build (ADR-068, "Native is the primary backend; `numpy_ref` stays the oracle for numbers"; ADR-077, "Two backends, binary64 only"). |
| kernel contract, seam | The kernel contract is the one object that passes from translation to a backend (`PropagationProblem`), documented field by field in kernel-contract.md. The seam is that boundary. It has no version number (ADR-068). A change to its fields rewrites the frozen tables of `tests/backends/test_driver.py`, a test that pins the fields. |
| route, route variant | The route is the part of the kernel contract that says what kind of problem is propagated. It is a closed union of typed variants (kernel-contract.md §1). `SpatialRoute` is the variant for free space on a transverse grid, and "the free-space routes" means its kinds. This proposal adds a variant, `CrystalRoute`. |
| kind | The transverse grid of a spatial route: radial, Cartesian (two transverse axes), planar (a hybrid slab transform), or line (one transverse axis, with quantities per unit width in the other). The plane-wave case is carried by a separate plane-wave grid on the crystal route, not by a line with one transverse column (Q1). |
| optmat | solprop's companion optical-materials package, the source of its material models (SEP 3, "Materials, Raman responses and ionisation rates from optmat"). |
| kernel state, `n_modes`, `n_pol`, `n_omega` | The stored state is a complex array of shape `(n_modes, n_pol, n_omega)` (conventions.md §6). On a free-space route `n_modes` counts transverse wavevector columns, not crystal modes. `n_pol` counts polarisation components (1 or 2), and `n_omega` counts stored frequencies. |
| sample | One grid point $(\omega,\mathbf q)$: one frequency and one transverse wavevector. |
| transverse column | All samples that share one transverse wavevector $\mathbf q$. "Column" alone always means a transverse column. A column of a matrix is called a matrix column. |
| frequency bin | One frequency of the stored grid. |
| coarse grid, fine grid | The state is stored on the coarse frequency grid. Products of fields are formed on a padded, finer time grid (conventions.md §3). |
| active band | The frequencies on which the physics is evaluated: $\omega_{\min}/2<\omega<$ the apodised (tapered) upper edge of the window, where $\omega_{\min}$ is the low-frequency limit of the requested band (`active_mask` in `grid.py`). |
| field grid, envelope grid | A field grid stores the one-sided spectrum of a real field. An envelope grid stores the spectrum of a complex envelope about a carrier frequency $\omega_0$. |
| linear operator $D$ | The kernel's linear operator, in 1/m. A linear step of length $\Delta z$ multiplies the stored state by $e^{D\,\Delta z}$ in the kernel's sign convention. Its imaginary part is a phase per length and its real part an attenuation (kernel-contract.md §3, conventions.md §2). |
| separable operator | The representation of $D$ that the free-space routes use today (`SeparableOperator`): a vector over frequency and a vector over transverse columns, with no array of size `n_modes*n_omega`. |
| dense operator | The representation that stores $D$ itself for every sample, as the array `phi_constant` of shape `(n_modes, n_pol, n_omega)`. Among the spatial kinds, only the radial kind carries it today. |

#### 3.2 What solprop has today

solprop's free-space routes (`SpatialRoute` in `translate.routes`, kinds radial, Cartesian,
planar and line) propagate one scalar medium. Three properties of that medium are built
into them:

- a single refractive index at each frequency;
- a linear operator that separates into a function of frequency and a function of
  transverse wavevector;
- an energy measure built on a scalar admittance.

A crystal breaks all three. It has two branches with different axial wavenumbers at each
sample. Each axial wavenumber depends on frequency and transverse wavevector jointly. Its
energy measure is the crystal's own E × H flux.

Appendix B.2 lists, for maintainers, each existing facility that has to change and what a
crystal needs of it. Sections 5, 6 and 9 say how each need is met.

The kernel contract is extended only by typed route variants or components, never by an
untyped optional field (`kernel-contract.md` §10). Each backend prepares a new piece or
refuses it by name: it raises an error that names the unsupported thing, and nothing falls
back silently.

#### 3.3 optmat

optmat (at its 0.10.0 release) holds BBO's ordinary and extraordinary indices as two
separate per-axis models (Tamošauskas et al. [12]). It holds nothing for LBO, no χ⁽²⁾
quantity, no crystal frame and no combined crystal identity. This proposal therefore takes
the χ⁽²⁾ tensor and the crystal frame from the user. It takes the principal-axis indices
from optmat per-axis models or from user-supplied models. Curated crystal records in
optmat replace the user-supplied parts later, without a change to the route.

#### 3.4 Issues

The tracking issue is [#118](https://github.com/LupoLab/solprop/issues/118). Four other
issues are touched:

- [#194](https://github.com/LupoLab/solprop/issues/194) (scalar free-space flux) is
  answered for the crystal route only.
- [#206](https://github.com/LupoLab/solprop/issues/206) (media constant along $z$) is
  unchanged: a crystal is constant along $z$.
- [#277](https://github.com/LupoLab/solprop/issues/277) (spectral responses left open)
  gains dispersive χ⁽²⁾ as a deferred item.
- [#216](https://github.com/LupoLab/solprop/issues/216) was closed with a reading of the
  risk of aliasing and a test, and no padding scheme. It left the padding of transverse
  products to this SEP. Section 6.7 pads nothing: the band is admitted with a margin, and
  a reading reports the risk.

The deferred items of §2.4 each have their own issue, listed there. The one added after
Phase 0 is:

- [#1008](https://github.com/LupoLab/solprop/issues/1008) (the longitudinal feedback that
  the forward model omits, §4.6) is a follow-up.

### 4. Theory

The theory is built in this order. Section 4.1 states the material law. Sections 4.2 to 4.4
find the two forward branches, project Maxwell's equations onto them and fix the
normalisation, which gives the propagation equation and the energy. Sections 4.5 and 4.6
say on which samples the model is defined and what it leaves out. Sections 4.7 to 4.10
treat walk-off and phase matching, the moving frame, envelope grids and the Kerr term.
Section 4.11 gives the analytic limits used as test references, and §4.12 collects the
model in one place. Appendix A holds the focused-beam reference solutions, Appendix C the
Kerr products and Appendix D the notation.

#### 4.0 Conventions and notation

All equations use the optics convention of [conventions §2](../conventions.md): spectra
are $\widetilde E(\omega)=\int E(t)e^{+i\omega t}\,dt$ and plane waves are
$e^{i(\mathbf k\cdot\mathbf r-\omega t)}$. The kernel uses the opposite sign convention
internally. It is reached through the named boundary conversions of conventions §2, which
nothing here changes, and §6.4 gives the kernel forms of the equations. Units are SI.
The continuous transform above carries the unit of the field times s. A sampled spectrum
carries the unit of the field (§4.4).

Four rules of notation hold throughout Part I.

- A tilde marks the spectrum of a quantity that also appears as a function of time
  ($\widetilde{\mathbf E}$, $\widetilde{\mathbf P}$). Plane-wave amplitudes at one
  frequency carry no tilde: the fields of §4.2, the branch vectors, and the fields in the
  walk-off proof of §4.7.
- Vectors are bold. The bold $\mathbf D$ is the displacement field, with Cartesian
  components $D_x$, $D_y$, $D_z$. The italic $D$ is the kernel's linear operator (§3.1).
  Section 4 calls it "the kernel's linear operator" and does not use the symbol.
- A subscript $j$ on a branch quantity ($a_j$, $k_{z,j}$, $\mathbf e_j$, $\mathbf h_j$,
  $v_j$, $w_j$, $D_j$) is the branch index, $j\in\{0,1\}$. A subscript on $\omega$,
  $k$, $n$, $A$, $I$, $N$ or a power $P$ labels a wave of a mixing process: 1, 2, 3, or
  $s$, $i$, $p$ for signal, idler and pump, or a running label $r$. Where a branch
  quantity needs a wave label, the label is a bracketed superscript: $k_z^{(r)}$,
  $a^{(r)}$ and $\mathbf e^{(r)}$ belong to the branch that wave $r$ travels on.
- $\mathbf q=(k_x,k_y)$ is the physical transverse wavevector in the optics convention: a
  beam travelling towards $+x$ has $k_x>0$. conventions.md calls this vector
  $\boldsymbol\kappa$, and uses the names `k_x`, `k_y` for the stored FFT axis, which is
  $\mathbf k^{(s)}=-\mathbf q$. In this document $k_x$ and $k_y$ always mean the
  components of $\mathbf q$. The sign matters only where tables are handed to the kernel
  (§6.4).

Four words have one sense each. A *branch* is one of the two forward solutions at a
sample. A *root* is a root of the dispersion relation, that is, an axial wavenumber; the
root of branch $j$ is $k_{z,j}$. A zero of the phase mismatch is called a zero, not a
root. *Sample* and *transverse column* are defined in §3.1. The word *mode* is avoided for
a branch, because the kernel's `n_modes` counts transverse columns. It survives in two
names: the *mode solver* (§6.1) and the test name *Modes*
(V-M1, §7).

The symbols that are used in more than one subsection are listed in Appendix D, with
their units and the place where each is defined. A symbol used in one place only is
defined at that place.

Some symbols keep more than one meaning. This table lists them all.

| Symbol | Meanings |
|---|---|
| $n_2$ | The nonlinear index (m²/W) in §4.10. The refractive index of wave 2 in §4.11 and Appendix A. In §4.6, $n_1$ and $n_{2,m}$ are the indices of the pump and of harmonic branch $m$ |
| $w_j$, $w_0$ | The flux of branch $j$. $w_0$ is always the beam waist (§7, Appendix A) |
| $L$, $L_\pm$ | The crystal length. The matrices of left eigenvectors |
| $\mathbf h_j$, $h$ | The magnetic field of a branch. The focusing function $h(\sigma,B,\xi)$ of Appendix A. In §4.9 and §4.10, $h$ and $l$ are the active band's highest and lowest bins |
| $N$, $N_r$ | The Nyquist bin of a field grid (§4.10). The photon flux of wave $r$ (§4.11) |
| $R$ | The rotation (§4.1). A ratio to a reference in §4.6 and Appendix A.5 |
| $M$ | The sample mask (§4.5). The coupling ratio of Appendix A.5 |
| $G$, $G_m$, $D$, $D_z$ | The flux form (§4.2) and the dense linear operator (§6.4). In §4.6, $G_m$ and $D_z$ are components of the driven polarisation $d\,\mathbf e_1\mathbf e_1$ |
| $C$, $C(\mathbf q)$ | The source coupling of the Berreman system (§4.2). The coupling to the harmonic in note 2 of §7 |
| $\mathbf B$, $B$ | The magnetic flux density. The walk-off parameter of Appendix A. In "$B$-integral" (§7), the accumulated nonlinear phase |
| $g$, $\mathbf g$ | The parametric gain (§4.11). The shear vector (§4.8) |
| $V_3$, $V_4$, $V_\pm$ | Energy densities. Eigenvector matrices |
| $\mathbf A$, $A_r$, $dA$ | The envelope. The amplitude of wave $r$, a function of position in Appendix A. An area element |
| $\mathbf P$, $P_1$, $P_2$ | A polarisation. Beam powers (§7, Appendix A) |
| $k_m$, $n_j$, $k_r$, $n_r$ | In §4.2, $k_m$ are the four roots of $K$ and $n_j$ the two wave-normal indices at one sample. Elsewhere $k_r$ and $n_r$ are the wavenumber and index of wave $r$ |
| $a$, $b$, $c$, $l$ | In the frame relations of §4.1 and in $\varepsilon_a$ (§5.3), $a,b,c$ are indices of the principal frame, and $l$ and $c$ label the laboratory and crystal frames. Elsewhere $a$ is the state, $c$ the speed of light, $b$ the confocal parameter (Appendix A) and $l$ a summation index, or the active band's lowest bin (§4.9, §4.10). In Appendix A.5, $a$ and $b$ are also the two axes normal to the optic axis $\mathbf c$. The superscript of $\mathbf e_j^{\rm a}$ marks the anchor (§6.3) |
| $i$, $j$, $k$ | Cartesian indices in a tensor sum. Otherwise the imaginary unit or the idler label, the branch index, and a wavenumber |
| $r$, $s$, $T$ | $r$ is a wave label, and the radius in Appendix A.1. $s$ is the signal label, the integration variable of Appendix A.3, the slope of the coupling in note 2 of §7, and the mark of the stored axis in $\mathbf k^{(s)}$. $T$ is the window length, and the transpose as a superscript |
| $\perp$, $\parallel$ | Transverse to $z$. In Appendix A.2 only, normal to and along the optic axis |

#### 4.1 Material law, frames and the tensor

This subsection fixes the material law, the two coordinate frames, and the form of the
χ⁽²⁾ tensor that the model accepts.

**Material law.** The crystal is described by

$$
\mathbf D=\varepsilon_0\boldsymbol\varepsilon\,\mathbf E+\mathbf P^{(2)},\qquad
\mathbf B=\mu_0\mathbf H ,
$$

where $\boldsymbol\varepsilon(\omega)$ is the relative permittivity tensor. It is real and
symmetric, because the crystal is transparent, and it is dimensionless. Its three
principal values $\varepsilon_1,\varepsilon_2,\varepsilon_3$ are the squares of the
principal refractive indices.

**Frames.** Two frames are used: the crystal's principal frame, in which
$\boldsymbol\varepsilon$ is diagonal, and the laboratory frame, in which the light
propagates along $z$. Let the matrix columns of $R\in SO(3)$ be the crystal's principal
axes expressed in the laboratory frame. Then

$$
\boldsymbol\varepsilon_l=R\,{\rm diag}(\varepsilon_1,\varepsilon_2,\varepsilon_3)R^T,\qquad
\chi^{(2),l}_{ijk}=R_{ia}R_{jb}R_{kc}\,\chi^{(2),c}_{abc}.
$$

Here the subscript or superscript $l$ marks the laboratory frame and $c$ the crystal's
principal frame. Repeated indices are summed. Four points follow.

- The rotation applies to all three indices of the tensor.
- The incident wavevector, the electric polarisation, the Poynting vector and the tensor
  axes are separate quantities. None of them is assumed to coincide with another.
- Two cut angles do not fix the orientation, because they leave the rotation about the cut
  normal open. An orientation is therefore a full rotation matrix, or three angles under
  one documented convention.
- The principal frame in which the user gives the tensor must be the frame of the
  principal indices, with a stated handedness. Reordering the axes by the size of their
  indices does not fix the signs of the tensor elements.

**The quadratic response.** For an instantaneous response

$$
P_i^{(2)}(t)=\varepsilon_0\sum_{jk}\chi^{(2)}_{ijk}E_j(t)E_k(t)
           =2\varepsilon_0\sum_{jk}d_{ijk}E_j(t)E_k(t),
$$

and in contracted notation, with the six products taken in the order $(xx,yy,zz,yz,xz,xy)$,

$$
\mathbf P^{(2)}=2\varepsilon_0\,d
\begin{pmatrix}E_x^2&E_y^2&E_z^2&2E_yE_z&2E_xE_z&2E_xE_y\end{pmatrix}^{T},
$$

so a published $d$ in pm/V is multiplied by $10^{-12}$ to give SI units, and by a
further factor of two to give $\chi^{(2)}$ [5]. The factor of two on the mixed products
$E_yE_z$, $E_xE_z$ and $E_xE_y$ is a separate matter: it counts the two orderings of each
pair. The input states which form it carries, $d$ or $\chi^{(2)}$. The code does not
guess.

**The conservative model.** The model accepts only a tensor for which the nonlinear
interaction conserves energy. The argument has three steps.

1. *A potential exists only for a fully symmetric tensor.* Look for a cubic energy density
   $V_3$ with $P_i=\partial V_3/\partial E_i$. Such a potential exists only if
   $\partial P_i/\partial E_j=\partial P_j/\partial E_i$. Every $\chi^{(2)}$ can be taken
   symmetric in its last two indices (the intrinsic symmetry), so that
   $\partial P_i/\partial E_j=2\varepsilon_0\sum_k\chi^{(2)}_{ijk}E_k$. The condition is then
   $\chi^{(2)}_{ijk}=\chi^{(2)}_{jik}$. Together with the intrinsic symmetry this is
   symmetry in all three indices (Kleinman symmetry). For a real, frequency-independent
   tensor with this symmetry the potential is
   $V_3=\tfrac13\varepsilon_0\chi^{(2)}_{ijk}E_iE_jE_k$.
2. *The work done on the polarisation is a total time derivative.* With the full symmetry,
   $\mathbf E\cdot\partial_t\mathbf P^{(2)}=\varepsilon_0\chi^{(2)}_{ijk}E_i\,\partial_t(E_jE_k)=2\varepsilon_0\chi^{(2)}_{ijk}E_iE_j\,\partial_tE_k$,
   and $\partial_tV_3=\varepsilon_0\chi^{(2)}_{ijk}E_iE_j\,\partial_tE_k$. Hence
   $\mathbf E\cdot\partial_t\mathbf P^{(2)}=2\partial_tV_3$.
3. *Its pulse integral vanishes.* Poynting's theorem for the material law above reads
   $\nabla\cdot\mathbf S=-\varepsilon_0\mathbf E\cdot\partial_t(\boldsymbol\varepsilon\mathbf E)-\mu_0\mathbf H\cdot\partial_t\mathbf H-\mathbf E\cdot\partial_t\mathbf P^{(2)}$,
   with $\mathbf S=\mathbf E\times\mathbf H$ and $\boldsymbol\varepsilon$ acting as the
   linear response in time. In a transparent medium the pulse integrals of the two linear
   terms vanish. The pulse integral of the last term is $-2[V_3]_{-\infty}^{\infty}=0$.
   The time-integrated flux through a plane therefore does not change with $z$: the total
   energy of a lossless run is conserved.

A tensor with only the intrinsic symmetry of its two input indices need not conserve energy
[1]. Measured tensors are not fully symmetric: for BBO, Shoji et al. report $d_{31}$ and
$d_{15}$ that differ [6]. The route's model is the symmetric tensor. An input that is not
symmetric within a stated tolerance (Appendix E) is refused, unless the user asks for its
symmetric part, which is then recorded with the size of the discarded part (open question
Q2, §12).

The material inputs that the route needs for a given crystal (the principal
permittivities, the tensor with its provenance, and the orientation) are listed in §5.3.

*Used later.* Sections 4.2 to 4.4 use $\boldsymbol\varepsilon$ and $\mathbf P$ in the
laboratory frame. Section 4.4 uses the result that
$\mathbf E\cdot\partial_t\mathbf P^{(2)}$ is a total time derivative.

#### 4.2 The two forward branches

This subsection finds the two forward branches at one frequency and one transverse
wavevector: their axial wavenumbers $k_{z,j}$ and their fields $\mathbf e_j$ and
$\mathbf h_j$.

**The 4×4 system.** Fix $\omega>0$ and the transverse wavevector $\mathbf q=(k_x,k_y)$, so
that every field varies as $e^{i(k_xx+k_yy)}$ in the transverse plane. Maxwell's curl
equations are $\nabla\times\mathbf E=i\omega\mu_0\mathbf H$ and
$\nabla\times\mathbf H=-i\omega\mathbf D$. They hold six field components. Their $z$
components contain no derivative in $z$, so they fix the longitudinal components $H_z$ and
$E_z$ algebraically in terms of the other four:

$$
H_z=\frac{k_xE_y-k_yE_x}{\omega\mu_0},\qquad
E_z=-\frac{\varepsilon_{zx}E_x+\varepsilon_{zy}E_y}{\varepsilon_{zz}}
    -\frac{k_xH_y-k_yH_x}{\omega\varepsilon_0\varepsilon_{zz}}
    -\frac{P_z}{\varepsilon_0\varepsilon_{zz}},
$$

and their $x$ and $y$ components give the $z$ derivatives of the four transverse components:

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

all in the laboratory frame. Inserting the expressions for $H_z$ and $E_z$ leaves a
first-order system in $z$ for $\psi=(E_x,E_y,H_x,H_y)^T$. This is the Berreman 4×4 system
[2],

$$
\partial_z\psi=iK\psi+iC\mathbf P .
$$

The matrix $K$ collects the linear terms:

$$
K=\begin{pmatrix}
-\dfrac{\varepsilon_{xz}k_x}{\varepsilon_{zz}} & -\dfrac{\varepsilon_{yz}k_x}{\varepsilon_{zz}} & \dfrac{k_xk_y}{\omega\varepsilon_0\varepsilon_{zz}} & \omega\mu_0-\dfrac{k_x^2}{\omega\varepsilon_0\varepsilon_{zz}}\\[2mm]
-\dfrac{\varepsilon_{xz}k_y}{\varepsilon_{zz}} & -\dfrac{\varepsilon_{yz}k_y}{\varepsilon_{zz}} & -\omega\mu_0+\dfrac{k_y^2}{\omega\varepsilon_0\varepsilon_{zz}} & -\dfrac{k_xk_y}{\omega\varepsilon_0\varepsilon_{zz}}\\[2mm]
-\omega\varepsilon_0\!\left(\varepsilon_{xy}-\dfrac{\varepsilon_{xz}\varepsilon_{yz}}{\varepsilon_{zz}}\right)-\dfrac{k_xk_y}{\omega\mu_0} & -\omega\varepsilon_0\!\left(\varepsilon_{yy}-\dfrac{\varepsilon_{yz}^2}{\varepsilon_{zz}}\right)+\dfrac{k_x^2}{\omega\mu_0} & -\dfrac{\varepsilon_{yz}k_y}{\varepsilon_{zz}} & \dfrac{\varepsilon_{yz}k_x}{\varepsilon_{zz}}\\[2mm]
\omega\varepsilon_0\!\left(\varepsilon_{xx}-\dfrac{\varepsilon_{xz}^2}{\varepsilon_{zz}}\right)-\dfrac{k_y^2}{\omega\mu_0} & \omega\varepsilon_0\!\left(\varepsilon_{xy}-\dfrac{\varepsilon_{xz}\varepsilon_{yz}}{\varepsilon_{zz}}\right)+\dfrac{k_xk_y}{\omega\mu_0} & \dfrac{\varepsilon_{xz}k_y}{\varepsilon_{zz}} & -\dfrac{\varepsilon_{xz}k_x}{\varepsilon_{zz}}
\end{pmatrix},
$$

where the symmetry of $\boldsymbol\varepsilon$ has been used to write each off-diagonal
element once. Every element of $K$ is real. The matrix $C$ collects the terms in the
nonlinear polarisation:

$$
C=
\begin{pmatrix}
0&0&-k_x/(\varepsilon_0\varepsilon_{zz})\\
0&0&-k_y/(\varepsilon_0\varepsilon_{zz})\\
0&-\omega&\omega\varepsilon_{yz}/\varepsilon_{zz}\\
\omega&0&-\omega\varepsilon_{xz}/\varepsilon_{zz}
\end{pmatrix}.
$$

The third matrix column of $C$ is not zero: $P_z$ drives the transverse fields. Dropping
$P_z$ before the projection of §4.3 loses an anisotropic contribution, even in some
collinear problems.

**The flux form.** The cycle-averaged axial Poynting flux of a field $\psi$ is
$S_z=\tfrac12{\rm Re}(E_xH_y^*-E_yH_x^*)$. It is a quadratic form in $\psi$,

$$
\psi^\dagger G\psi=2\,{\rm Re}(E_xH_y^*-E_yH_x^*)=4S_z,\qquad
G=\begin{pmatrix}0&0&0&1\\0&0&-1&0\\0&-1&0&0\\1&0&0&0\end{pmatrix},
$$

with $\mathbf H$ in A/m (not scaled by the vacuum impedance). For a real symmetric
$\boldsymbol\varepsilon$ and real $\mathbf q$ the product $GK$ is real and symmetric, hence
Hermitian. Two properties of the eigenvectors of $K$ follow. Write $Kv_m=k_mv_m$ for the
four eigenvectors, $m=1,\dots,4$.

- *Orthogonality.* On one hand $v_l^\dagger GKv_m=k_m\,v_l^\dagger Gv_m$. On the other,
  because $GK$ is Hermitian, $v_l^\dagger GKv_m=(GKv_l)^\dagger v_m=k_l^*\,v_l^\dagger Gv_m$.
  Hence $(k_m-k_l^*)\,v_l^\dagger Gv_m=0$. Two eigenvectors with different real eigenvalues
  carry no cross flux: $v_l^\dagger Gv_m=0$. They are called $G$-orthogonal.
- *Evanescent waves carry no flux.* Setting $l=m$ in the same relation gives
  $(k_m-k_m^*)\,v_m^\dagger Gv_m=0$. An eigenvector with a complex eigenvalue has zero axial
  flux.

**Forward and backward roots.** The eigenvalues of $K$ are the four axial wavenumbers. Write
an eigenvector as $v=(e_x,e_y,h_x,h_y)^T$ and its axial flux at unit amplitude as
$w=\tfrac14v^\dagger Gv$. When the four roots are real and distinct, the orthogonality
property makes the matrix of all the products $v_l^\dagger Gv_m$ diagonal, with entries
$4w_m$. The matrix $G$ has the eigenvalues $+1,+1,-1,-1$, and a change of basis of a
quadratic form keeps the numbers of positive and negative terms (Sylvester's law of
inertia). Exactly two roots therefore have $w>0$ and two have $w<0$.

In a transparent crystal, away from cutoff, the two roots with positive axial flux are the
two *forward branches*. Cutoff is where a forward root ceases to be real. The branches
are labelled $j=0,1$, and their axial wavenumbers are
$k_{z,j}(\omega,\mathbf q)$. The branches are identified by the sign of the flux. The sign
of $k_z$ alone is not a safe test. For example, in a uniaxial crystal whose optic axis is
tilted in the plane of $\mathbf q$, there is a narrow range of $|\mathbf q|$ just below
cutoff in which both extraordinary roots have the same sign of $k_z$, while one carries
its flux forwards and the other backwards. A sample at which a forward root is evanescent,
or at which the forward and backward pairs are not well separated, is excluded from the
model by the sample mask of §4.5. The mode solver's numerical rules are in §6.1.

**The fields of a branch.** For branch $j$ the eigenvector $v_j=(e_x,e_y,h_x,h_y)^T$ gives
the transverse fields. The longitudinal electric component $e_z$ follows from the $E_z$
relation above with $\mathbf P=0$, and $h_z$ from the $H_z$ relation. The three-component
vectors are $\mathbf e_j$ and $\mathbf h_j$. The flux of the branch at unit amplitude is

$$
w_j=\tfrac14v_j^\dagger Gv_j=\tfrac12{\rm Re}(\mathbf e_j\times\mathbf h_j^*)_z .
$$

Until §4.4 fixes it, the overall scale of each $v_j$ is free.

**An independent check.** The branches can be found a second way, which the tests use. For
a given wave-normal direction $\hat{\mathbf k}$, eliminating $\mathbf H$ from the
plane-wave equations gives
$\mathbf D=\varepsilon_0n^2[\mathbf E-\hat{\mathbf k}(\hat{\mathbf k}\cdot\mathbf E)]=\varepsilon_0n^2Q\mathbf E$,
with $n$ the refractive index of the wave and
$Q=\mathbf 1-\hat{\mathbf k}\hat{\mathbf k}^T$ the projector onto the plane normal to
$\hat{\mathbf k}$. With $\mathbf E=\boldsymbol\varepsilon^{-1}\mathbf D/\varepsilon_0$ and
$Q\mathbf D=\mathbf D$ this becomes an eigenvalue problem for the unit displacement vector
$\hat{\mathbf D}_j$ and the wave-normal index $n_j$ of the two solutions:

$$
Q\boldsymbol\varepsilon^{-1}Q\,\hat{\mathbf D}_j=n_j^{-2}\,\hat{\mathbf D}_j,\qquad
\hat{\mathbf D}_j\perp\hat{\mathbf k}.
$$

The electric field of solution $j$ is parallel to
$\boldsymbol\varepsilon^{-1}\hat{\mathbf D}_j$. The displacement $\mathbf D$ is transverse
to $\hat{\mathbf k}$. The electric field $\mathbf E$ in general is not.

For a uniaxial crystal with ordinary and extraordinary principal indices $n_o$ and $n_e$,
let $\theta$ be the angle between $\hat{\mathbf k}$ and the optic axis. The extraordinary
solution has $\hat{\mathbf D}$ in the plane of $\hat{\mathbf k}$ and the axis, and
$\hat{\mathbf D}\cdot\boldsymbol\varepsilon^{-1}\hat{\mathbf D}$ gives
$1/n(\theta)^2=\cos^2\theta/n_o^2+\sin^2\theta/n_e^2$. Hence $n(0)=n_o$ and
$n(\pi/2)=n_e$: two mandatory tests (test row *Modes*, V-M1, §7). A biaxial crystal
uses all three principal values. An effective uniaxial index is not the model.

#### 4.3 Projection onto the forward branches

This subsection turns the 4×4 system into an equation for the amplitudes of the two
forward branches. It defines the state $a$, the field map $F_E$, the source term and the
linear step.

**The state and the field map.** Let $V_+=[v_0\ v_1]$ be the 4×2 matrix of the two
forward eigenvectors of $K$, and $V_-$ that of the two backward ones. Any field at a
sample can be written $\psi=V_+a+V_-a_-$, with $a_-$ the pair of backward amplitudes. The
two numbers $a=(a_0,a_1)^T$ are the amplitudes of the forward branches at that sample.
They are the state that the route stores and propagates.

The field map $F_E(\omega,\mathbf q)$ is the 3×2 matrix whose two matrix columns are the
branch fields, $F_E=[\mathbf e_0\ \mathbf e_1]$. It takes the amplitudes to the full
electric field of the forward waves,

$$
\widetilde{\mathbf E}=F_E\,a=\sum_j\mathbf e_j\,a_j ,
$$

including $E_z$ from the linear relation of §4.2. The magnetic field needs no table. For a
plane wave in a non-magnetic medium, $\nabla\times\mathbf E=i\omega\mu_0\mathbf H$ gives
$\mathbf h_j=\mathbf k_j\times\mathbf e_j/(\omega\mu_0)$ with
$\mathbf k_j=(k_x,k_y,k_{z,j})$. It is formed where it is needed (§6.5).

**Projection.** Let $L_+$ be the 2×4 matrix of the left eigenvectors that match the
forward branches, so that $L_+V_+=\mathbf 1$ and $L_+V_-=0$. It is the part of the
inverse of the full 4×4 eigenvector matrix that belongs to the forward branches. Let $L_-$
be the same for the backward pair. Applying $L_+$ and $L_-$ to the Berreman system gives
two exact equations, one for $a$ with the source $L_+C\widetilde{\mathbf P}$ and one for
$a_-$ with the source $L_-C\widetilde{\mathbf P}$, in which $\widetilde{\mathbf P}$
depends on both $a$ and $a_-$. The *forward (unidirectional) approximation* sets $a_-=0$ in
$\widetilde{\mathbf P}$ and discards the second equation: the nonlinear driving of the
backward pair is dropped [3]. What remains is, for the branch amplitudes $a_j$,

$$
\partial_z a_j=ik_{z,j}\,a_j+i\,(L_+C\,\widetilde{\mathbf P})_j .
$$

The second term is the *source term*. Section 4.4 simplifies it and gives the equation
that the route solves.

The equation is not paraxial. The linear term uses the exact $k_{z,j}(\omega,\mathbf q)$,
and the projection is exact algebra at each $\mathbf q$. No expansion in $\mathbf q$ is
made. The range of validity of the forward approximation is discussed in §4.6.

**How the polarisation is evaluated.** The nonlinear polarisation $\mathbf P$ is evaluated
in time and space from the linear reconstruction $\mathbf E=F_E\,a$, transformed to the
grid (§6.7). What this leaves out is the subject of §4.6.

**The linear step.** Without a source, the equation is solved exactly over any distance
$\Delta z$ by

$$
a_j\to e^{ik_{z,j}\Delta z}\,a_j .
$$

In the branch basis the linear propagation is therefore diagonal. It is also local in
$(\omega,\mathbf q)$: there is no coupling between transverse columns. It is not
separable: $k_{z,j}$ depends on $\omega$ and $\mathbf q$ jointly and differs between the
branches (§6.2).

**The scalar limit.** In the isotropic, collinear, scalar limit the projected equation must
reduce to

$$
\partial_z\widetilde E=i\frac{n\omega}{c}\widetilde E
       +i\frac{\omega}{2\varepsilon_0cn}\widetilde P ,
$$

which fixes the sign, the factor of two and the units independently. The reduction is
short. At $\mathbf q=0$ in an isotropic medium of index $n$, the $(E_x,H_y)$ pair obeys
$\partial_zE_x=i\omega\mu_0H_y$ and
$\partial_zH_y=i\omega\varepsilon_0n^2E_x+i\omega P_x$. The forward eigenvector is
$(E_x,H_y)=(1,\,n/Z_0)$ with $k_z=n\omega/c$, where $Z_0=1/(\varepsilon_0c)$ is the vacuum
impedance. Its left eigenvector is $\tfrac12(1,\,Z_0/n)$. Applied to the source
$(0,\,\omega P_x)$ it gives $\tfrac12(Z_0/n)\,\omega P_x=\omega P_x/(2\varepsilon_0cn)$,
which is the second term of the display.

#### 4.4 Normalisation and energy

This subsection writes the source term with the branch's own electric field, fixes the
scale of the branch vectors, and derives the energy and its rate of change.

**Left eigenvectors from the flux form.** The left eigenvectors need no matrix inverse.
For a real root $k_{z,j}$, the Hermitian property of $GK$ (§4.2) gives
$(v_j^\dagger G)K=(GKv_j)^\dagger=k_{z,j}\,v_j^\dagger G$. So $v_j^\dagger G$ is a left
eigenvector of $K$ with eigenvalue $k_{z,j}$. By $G$-orthogonality it gives zero on every
other eigenvector, and on $v_j$ itself it gives $v_j^\dagger Gv_j=4w_j$. The normalised
left eigenvector of branch $j$ is therefore $v_j^\dagger G/(4w_j)$.

**The source term in terms of the branch field.** The aim is to write the source
$(L_+C\,\widetilde{\mathbf P})_j$ using only the electric field of branch $j$, so that no
separate source table is needed. Multiplying out,

$$
GC=\begin{pmatrix}
\omega&0&-\omega\varepsilon_{xz}/\varepsilon_{zz}\\
0&\omega&-\omega\varepsilon_{yz}/\varepsilon_{zz}\\
0&0&k_y/(\varepsilon_0\varepsilon_{zz})\\
0&0&-k_x/(\varepsilon_0\varepsilon_{zz})
\end{pmatrix}.
$$

For $v_j=(e_x,e_y,h_x,h_y)^T$ the three components of $v_j^\dagger GC$ are

$$
\omega e_x^*,\qquad \omega e_y^*,\qquad
\omega\left[-\frac{\varepsilon_{xz}e_x^*+\varepsilon_{yz}e_y^*}{\varepsilon_{zz}}
-\frac{k_xh_y^*-k_yh_x^*}{\omega\varepsilon_0\varepsilon_{zz}}\right].
$$

The bracket is the complex conjugate of the linear $E_z$ relation of §4.2 (the one with
$\mathbf P=0$), because $\boldsymbol\varepsilon$ is real and symmetric and $\mathbf q$ is
real. The third component is therefore $\omega e_z^*$, where $e_z$ is the linear
longitudinal field of the branch. Hence $v_j^\dagger GC=\omega\,\mathbf e_j^\dagger$, and
dividing by $4w_j$,

$$
(L_+C)_j=\frac{\omega}{4w_j}\,\mathbf e_j^{\dagger},\qquad
\partial_z a_j=ik_{z,j}\,a_j+\frac{i\omega}{4w_j}\,\mathbf e_j^*\!\cdot\widetilde{\mathbf P},
$$

with $\mathbf e_j$ the three-component electric field of branch $j$. In words: each branch
is driven by the polarisation projected on its own electric field, divided by its flux.
The source map is the conjugate transpose of the field map, up to the flux factor. The
test row *Source identity* (V-M5, §7) checks this identity for a rotated biaxial tensor at
oblique $\mathbf q$.

**Equal-flux normalisation.** Each forward eigenvector is now scaled so that every branch
carries the flux of a unit-amplitude plane wave in vacuum, $w_j=\varepsilon_0c/2$:

$$
\tfrac12{\rm Re}(\mathbf e_j\times\mathbf h_j^*)_z=\frac{\varepsilon_0c}{2} .
$$

In other words, at every sample a branch with amplitude $a_j$ carries the axial flux
$\tfrac{\varepsilon_0c}{2}|a_j|^2$, as a vacuum plane wave of field amplitude $a_j$ would.
This is the *equal-flux normalisation*. It is unit flux in the measure the free-space
routes already use: their spectral weights are built for a common $\varepsilon_0c/2$
energy measure on amplitudes in V/m (`kernel-contract.md` §4, `spectral_weights`). The
propagation equation becomes

$$
\partial_za_j=ik_{z,j}a_j+\frac{i\omega}{2\varepsilon_0c}\,\mathbf e_j^*\cdot\widetilde{\mathbf P},
$$

which is the equation the route solves, in the optics convention. Four things follow from
the normalisation.

1. The amplitudes stay in V/m, and the existing spectral weights apply unchanged. A stored
   amplitude is a coefficient of the grid's discrete transforms and carries the unit of
   the field, V/m, as the Cartesian and line states of the free-space routes do. The
   measure is in the grid's weights: the temporal weights of `conventions.md` §4 and the
   transverse `spectral_weights` (in m² on a Cartesian grid and in m on a line). The unit
   "V/m times s" belongs to the continuous transform of §4.0. The vectors $\mathbf e_j$
   are dimensionless.
2. The energy per sample, also called the spectral energy, is
   $\tfrac{\varepsilon_0c}2\sum_j|a_j|^2$, with no per-branch weights (derived below).
3. The step controller's error norm is a power norm.
4. The amplitudes are true-power amplitudes in the sense of ADR-030 ("Amplitudes are
   true-power amplitudes on every route"), with a conversion factor of one. Under that
   decision the interface amplitude is converted from an internal, vacuum-normalised
   amplitude (conventions §4). Here the stored amplitude is already the interface
   amplitude. Section 9 records this as a change to `conventions.md`.

In the isotropic limit of §4.3 the flux of a wave of field $\mathbf e$ is
$\tfrac12n\varepsilon_0c|\mathbf e|^2$, so the normalisation gives $|\mathbf e|^2=1/n$,
and $E=ea$ obeys the scalar equation of §4.3 with its prefactor
$i\omega/(2\varepsilon_0cn)$. The test row *Scalar limit* (V-M3, §7) checks
$|\mathbf e|^2=1/n$ and the prefactor together. In such a medium the amplitude $a$ is
$\sqrt n$ times the field amplitude, and in vacuum it equals the field.

**The maps are real.** For a real symmetric $\boldsymbol\varepsilon$ and real $\mathbf q$,
$K$ is real and the forward roots are real. A real matrix has a real eigenvector, up to
one overall phase, for each real eigenvalue that is not repeated, and the domain admits no
repeated forward root (§4.5). Taking each eigenvector real, $e_z$ and $\mathbf h_j$ are
real too, $F_E$ is a real 3×2 matrix, and the source term of the equation above is

$$
\frac{i\omega}{2\varepsilon_0c}\,F_E^{T}\,\widetilde{\mathbf P}.
$$

The matrix $\tfrac{\omega}{2\varepsilon_0c}F_E^T$ is called the *source map*. It is not
stored, because it follows from $F_E$ (test row *Real maps*, V-M4, §7). Each branch vector is
then fixed up to one sign. The rule that fixes the sign and the order of the branches is
in §6.3.

**Energy.** Let $\boldsymbol{\mathcal E}$ and $\boldsymbol{\mathcal H}$ be the analytic
fields, that is, twice the positive-frequency parts of the real fields (§4.9). Their
cycle-averaged axial flux and the pulse energy are

$$
S_z=\tfrac12{\rm Re}\left[\mathcal E_x\mathcal H_y^*-\mathcal E_y\mathcal H_x^*\right],
\qquad U=\int dt\,dA\,S_z .
$$

At one sample the field is $\psi=\sum_ja_jv_j$, so

$$
S_z=\tfrac14\psi^\dagger G\psi=\tfrac14\sum_{l,j}a_l^*a_j\,v_l^\dagger Gv_j=\sum_j|a_j|^2w_j
=\frac{\varepsilon_0c}{2}\sum_j|a_j|^2 .
$$

The cross terms vanish because, in a transparent medium, two forward branches of distinct
$k_z$ carry no cross flux ($G$-orthogonality, §4.2), and the domain admits no degeneracy
(§4.5). By Parseval's theorem in time and in the transverse plane, the integral
$U=\int dt\,dA\,S_z$ is the sum of this quantity over all samples, and products between
different samples integrate to zero. The energy per sample is therefore
$\tfrac{\varepsilon_0c}2\sum_j|a_j|^2$ at every $(\omega,\mathbf q)$, and the energy $U$
is its sum with the existing Parseval weights and temporal factors. A line gives J/m and a
plane wave a fluence in J/m². Multiplying a vacuum energy by one carrier index does not
give this. Nor does the scalar admittance of SEP 34, which the crystal route does not use.

**The energy identity.** The rate of change of the energy follows from the propagation
equation, sample by sample. Since $\partial_z|a_j|^2=2{\rm Re}(a_j^*\partial_za_j)$ and
$k_{z,j}$ is real, the linear term contributes nothing. The source term gives
$2{\rm Re}\big[\tfrac{i\omega}{2\varepsilon_0c}a_j^*\,\mathbf e_j^*\cdot\widetilde{\mathbf P}\big]=-\tfrac{\omega}{\varepsilon_0c}{\rm Im}\big[(\mathbf e_ja_j)^*\cdot\widetilde{\mathbf P}\big]$.
Summing over $j$ and multiplying by $\varepsilon_0c/2$,

$$
\partial_z\,\frac{\varepsilon_0c}{2}\sum_j|a_j|^2=-\frac{\omega}{2}\,{\rm Im}\!\left(\widetilde{\mathbf E}^*\cdot\widetilde{\mathbf P}\right),
\qquad \widetilde{\mathbf E}=F_E\,a .
$$

Now sum over all samples. By Parseval's theorem, for real fields,
$\int dt\,\mathbf E\cdot\partial_t\mathbf P=\tfrac{1}{2\pi}\int_{\omega>0}d\omega\,2\omega\,{\rm Im}\big(\widetilde{\mathbf E}^*\cdot\widetilde{\mathbf P}\big)$
at each transverse point, and likewise over the transverse plane. The summed right side of
the identity is therefore proportional to the pulse integral of
$\mathbf E\cdot\partial_t\mathbf P$. Only samples on the mask contribute, since
$\widetilde{\mathbf E}$ vanishes elsewhere (§4.5). That integral vanishes for a
Kleinman-symmetric χ⁽²⁾ (§4.1) and for the isotropic Kerr term (§4.10). The argument needs
$\mathbf P$ to be evaluated on the same field $\mathbf E=F_Ea$ that appears in the
identity.

Energy conservation is therefore exact for the forward model with $\mathbf P$ evaluated on
$F_Ea$, with the mask, up to two named departures: aliasing of the products (§6.7,
resolution) and the absorbers (§6.5). The identity is a test row in §7 (*Energy
identity*, V-M6), per sample and in total.

#### 4.5 The sample mask, the domain and degeneracy

This subsection says on which samples the model is defined, and which runs it refuses. It
uses two sets: the mask, a set of grid samples, and the domain, a continuous range of
frequency and direction.

**The sample mask.** The field map and the source map are defined on a fixed mask
$M(\omega,\mathbf q)$, built at translation. A sample is on the mask if all three
conditions hold:

1. its frequency is in the active band (§3.1);
2. both forward roots are real, with $k_{z,j}$ above a stated fraction of the branch's
   cutoff;
3. the forward and backward pairs are separated by a stated margin. The separation is
   signed: the smallest forward-flux root minus the largest backward-flux root, in units
   of $\omega/c$.

The fraction of condition 2 and the margin of condition 3 are thresholds that have no
value yet (Appendix E). Condition 2 also refuses a forward root that is evanescent
(§6.1).

The separation of condition 3 is signed because in a biaxial crystal a forward-flux root
can lie below a backward-flux root. Such a sample has a negative separation and is
refused. This refuses some strongly tilted biaxial samples that a pairwise definition (the
least distance between a forward and a backward root) would admit. For example, with
principal indices 1.3, 1.9 and 2.5, an optic axis 0.2 rad past laboratory $x$ and
$k_x=1.8811\,\omega/c$, the roots are 0.2673, −0.2673, −0.4227 and −1.6421 (units of
$\omega/c$) with flux signs +, −, +, −: the forward root −0.4227 lies below the backward
root −0.2673.

The mask excludes zero
frequency. No expression is therefore divided by a zero frequency, and no missing
refractive index is replaced by the vacuum value.

Off $M$, $F_E=0$: no field is synthesised there and no source is projected there. The
kernel's linear operator there is the evanescent attenuation cap, the finite decay rate
that the separable operator of the free-space routes gives to samples without a
propagating wave (`evanescent_rate`). Anything that reaches those samples therefore
decays, and nothing drives them.

Generated light that would populate samples outside $M$ is therefore not generated.
Examples are an idler beyond the band, a sum frequency above it, and a harmonic beyond the
cutoff fraction. In particular, intrapulse difference-frequency generation drives every
frequency bin from zero up to the bandwidth, and its source below the active band
($\omega\le\omega_{\min}/2$) is dropped. That is the intended model here, since optical
rectification is out of scope.

**The mask does not break energy conservation.** The back-action of a source on the field
needs a field at the same sample (the energy identity of §4.4). Off $M$ there is none, so
those samples contribute nothing to the identity, and the masked model is conservative.
The test row *Energy* (V-E5, §7) runs a lossless case with a large share of the source off
the mask.

What the mask changes is the physics that is modelled. It is therefore reported, not
policed, by the mask diagnostic of §5.6.

**The domain.** The *domain* is the active band and every direction of the window up to
the mask's limit in $\mathbf q$, taken as a continuous set. The mask is a set of grid
samples, and the domain is the continuous range of frequency and wave-normal direction
that those samples span. The difference matters for the next point, because an optic axis
can lie between two samples.

The domain's cone of wave normals is set by the lowest active frequency. With
$\hat q=\sqrt{\max k_x^2+\max k_y^2}$ the corner of the stored grid, $n_{\rm lo}$ and
$n_{\rm hi}$ the least and greatest principal index over the band's samples,
$\omega_{\rm lo}$ the lowest active frequency and $f_c$ the cutoff fraction of condition 2,
its half-angle is
$\theta_c=\min(\arcsin\min(1,\hat qc/(n_{\rm lo}\omega_{\rm lo})),\ \arccos(f_c/n_{\rm hi}))$;
$\theta_c\ge\pi/2$ is refused, and the plane wave's cone is 0. Where the transverse grid
reaches evanescence at the lowest active frequency, the cutoff fraction is a maximum
wave-normal angle, $f_c=n_{\rm hi}\cos\theta_{\max}$, chosen with the orientation; on a
coarser grid the grid's corner sets the cone. The active band, not the requested one, sets
the cone, and the gauge's sign rule needs $f_c\gtrsim n_{\rm hi}\,\text{sign bound}$, a
sufficient bound in principal-plane geometry.

**Degeneracy.** The two forward roots coincide along an optic axis, and at any frequency
where the birefringence vanishes. There the individual branch vectors are not unique: any
combination of them is also an eigenvector. The propagator, the source and every statistic
that synthesises $F_Ea$ are not affected, because they depend only on the two-dimensional
space that the two branches span. The stored amplitudes are affected. The absorbers, the
boundary monitor and the output act on $a_0$ and $a_1$ as two separate functions across
samples (§6.5). That needs a consistent label and sign for each branch from one sample to
the next. A branch label ordered by $k_z$ changes meaning where the roots cross. Around an
optic axis no smooth choice of eigenvectors exists at all.

This route therefore admits no degeneracy in its domain. A crystal run whose band and cone
of directions contain one is refused, and propagation near an optic axis is a follow-up.
The check is made on the continuous domain, not on the samples. The rule that detects a
degeneracy, orders the branches and fixes their signs is the gauge and labelling rule of
§6.3.

One part of that check is conservative. In a biaxial crystal, two principal indices
equal at one frequency make only the wave normal along the third principal axis
degenerate there: along it the two roots are those two indices. The check refuses the
whole band in that case. Relaxing it is left for later.

#### 4.6 What the forward model omits

This subsection states the two approximations of the model and where they fail.

**Backward waves.** The forward approximation of §4.3 drops the nonlinear driving of the
backward pair.

**Longitudinal feedback.** The nonlinear polarisation is evaluated on the linear field
$\mathbf E=F_E\,a$. By the $E_z$ relation of §4.2, the polarisation itself changes the
longitudinal field by the algebraic term $-P_z/(\varepsilon_0\varepsilon_{zz})$. Feeding
that term back into the constitutive evaluation would add corrections of higher order in
$\chi^{(2)}E$. The model omits them, as it omits backward feedback.

**Range of validity.** The small parameter is
$\|\chi^{(2)}E\|/\|\boldsymbol\varepsilon\|$, together with weak coupling to the backward
pair. Accumulated conversion need not be small. Near a backward degeneracy or grazing
propagation, a small $\chi^{(2)}$ tensor alone does not make the approximation valid (open
question Q3, §12).

**A case where the omitted feedback is the leading effect.** "Higher order" is relative to
the first-order conversion, not to every observable. One example isolates the omitted
term. Take distinct diagonal principal permittivities, $\mathbf q=0$, an $x$-polarised pump,
and a tensor whose only nonzero entries are $\chi^{(2)}_{zxx}=\gamma$ and its permutations.

- *What the model gives.* Both forward branches are transverse, so $\mathbf E=F_Ea$ has
  $E_z=0$, and the pump drives only $P_z=\varepsilon_0\gamma E_x^2$. The projection
  discards the whole driven $P_z(2\omega)$, because $\mathbf e_j\cdot\hat{\mathbf z}=0$.
  The model predicts no cascaded phase at all.
- *What Maxwell's equations give.* The $z$ component of $\mathbf D$ vanishes at
  $\mathbf q=0$, so
  $E_z(2\omega)=-P_z(2\omega)/[\varepsilon_0\varepsilon_{zz}(2\omega)]$. This field mixes
  with the pump through $P_x=2\varepsilon_0\gamma E_xE_z$ into a fundamental polarisation
  of order $\gamma^2E_x^3$. That is a nonlinear phase, which the model misses entirely,
  while the pump energy agrees.

More generally the omitted term is estimated to be a local, Kerr-like phase of strength of
order $\gamma^2/\varepsilon_{zz}$. This is an order-of-magnitude estimate, not a
derivation. It is of the same order in $\gamma$ as the cascaded phase but without its
$1/\Delta k$, so it matters when the cascade is weak or absent. The zero-frequency
(rectified) part of $P_z$ drives a field that the model omits in the same way, and its
size has not been assessed in this proposal.

**How the limitation is handled.** This is a limitation of the model, stated in the manual
and the output. The weak cascaded phase is predicted only to an absolute error. Phase 0,
the mathematical qualification that precedes any route (§11), measured that error with
the slab reference, the independent one-dimensional Maxwell slab solution of §7. The
omitted phase is a local rate proportional to $\gamma^2IL$, with $\gamma$ the tensor's
scale (the largest $|\chi^{(2)}_{ijk}|$ in the principal frame), $I$ the pump's axial
flux inside the crystal and $L$ the length. At $\chi^{(2)}=1$ pm/V and 10 GW/cm² inside
the crystal it was:

- 1.9–2.5e-5 rad/mm for the $\chi^{(2)}_{zxx}$-only example above;
- a median of 5.4e-6 rad/mm, and at most 3.0e-5 rad/mm, over 300 random Kleinman tensors
  in one uniaxial geometry.

No real crystal tensor was used. Since $\chi^{(2)}=2d$, these rates are four times larger
at $d=1$ pm/V. The manual quotes the absolute rate, not a fraction of the cascaded phase.
From Phase 1, construction reports a closed-form estimate of the omitted term at normal
incidence for the actual tensor and orientation, as an equivalent nonlinear index
(§5.6): the sum of the longitudinal part,
$-2D_z^2/(\varepsilon_0c\,\varepsilon_{zz}(2\omega))$ in m²/W, with $D_z$ the $z$
component of $d\,\mathbf e_1\mathbf e_1$ for the pump's equal-flux field $\mathbf e_1$,
and the backward-harmonic cascade below.

The omitted driving of the backward waves (the first omission) adds a phase of the same
order. At $\mathbf q=0$, with $A$ the fundamental's equal-flux amplitude
($\lvert A\rvert^2=2I/(\varepsilon_0c)$ at intensity $I$), $\mathbf e_1$ its equal-flux
field, $\mathbf e_m$ those of the harmonic branches $m$ (the backward branch has the
forward one's $\mathbf e$ at $\mathbf q=0$), $n_1$ and $n_{2,m}$ their indices,
$G_m=\mathbf e_m\cdot d\,\mathbf e_1\mathbf e_1$ and Kleinman symmetry: the harmonic
polarisation drives each backward branch with mismatch $(2\omega/c)(n_1+n_{2,m})$, so to
leading order in its inverse the driven backward field is
$\mathbf E_{b}=-\sum_m\mathbf e_mG_mA^2e^{2ik_1z}/(2(n_1+n_{2,m}))$; its mixing with the
fundamental back into the fundamental changes the index by
$\Delta n=-\sum_mG_m^2\lvert A\rvert^2/(2(n_1+n_{2,m}))$, that is, a nonlinear index of
$-\sum_mG_m^2/(\varepsilon_0c\,(n_1+n_{2,m}))$ in m²/W. The longitudinal part alone
understates the omitted phase wherever $G_m\neq0$: by a factor 4.15 in one checked case
(optmat's BBO indices, type I at 800 nm, $\theta=29.2256°$, $\phi=75°$, $\mathbf q=0$, a
3m-form model tensor with $d_{31}/d_{22}=0.1$), and by a factor that varies with the
orientation and the tensor: on the 3m form at the measured type I and type II
orientations the cascade term is 0.8 to 56 times the longitudinal part. With the cascade
added, the estimate agrees with the slab to a ratio $R=0.9985$ to $1.0000001$ over 22
model tensors at $\mathbf q=0$, 800 nm.

Phase 1 compares the route with the slab reference (test row *Longitudinal feedback*,
V-N9, §7). Including the longitudinal feedback is a follow-up
([#1008](https://github.com/LupoLab/solprop/issues/1008)).

#### 4.7 Walk-off, dispersion and phase matching

This subsection shows that the function $k_z(\omega,\mathbf q)$ of each branch already
contains spatial walk-off, anisotropic diffraction, group delay and dispersion, and it
defines the phase mismatch. The sign of the walk-off derived here is the one that §6.4
must reproduce in the kernel and that §7 tests (V-L1).

**Linear transport.** The axial wavenumber surface $k_z(\omega,\mathbf q)$ of each branch
carries all the linear transport:

$$
\frac{d\mathbf r_\perp}{dz}=-\nabla_{\mathbf q}k_z,\qquad
\frac{dt}{dz}=\left.\frac{\partial k_z}{\partial\omega}\right|_{\mathbf q},
$$

and both follow by stationary phase. A wave packet is a superposition of plane waves with the
phase $\phi=\mathbf q\cdot\mathbf r_\perp+k_z(\omega,\mathbf q)\,z-\omega t$. Its centre is
where the phase is stationary. Setting $\nabla_{\mathbf q}\phi=0$ gives
$\mathbf r_\perp=-z\,\nabla_{\mathbf q}k_z$, and setting $\partial_\omega\phi=0$ gives
$t=z\,\partial_\omega k_z$.

**Walk-off is the direction of the Poynting vector.** In a transparent medium the
walk-off slope equals $\mathbf S_\perp/S_z$. The proof is short. At fixed $\omega$ a plane
wave obeys $\mathbf k\times\mathbf E=\omega\mu_0\mathbf H$ and
$\mathbf k\times\mathbf H=-\omega\varepsilon_0\boldsymbol\varepsilon\mathbf E$. Change
$\mathbf k$ by a real $\delta\mathbf k$ that keeps $\omega$ fixed, with the fields changing
by $\delta\mathbf E$ and $\delta\mathbf H$. Take the scalar product of the varied first
equation with $\mathbf H^*$, and of the varied second equation with $\mathbf E^*$. Using
the unvaried equations and the fact that $\boldsymbol\varepsilon$ is real and symmetric,
the two results are

$$
\delta\mathbf k\cdot(\mathbf E\times\mathbf H^*)
=\omega\mu_0\,\delta\mathbf H\cdot\mathbf H^*-\omega\varepsilon_0\,\mathbf E^*\cdot\boldsymbol\varepsilon\,\delta\mathbf E
=-\delta\mathbf k\cdot(\mathbf E^*\times\mathbf H).
$$

Hence $\delta\mathbf k\cdot{\rm Re}(\mathbf E\times\mathbf H^*)=0$: the Poynting vector
$\mathbf S$ is normal to the surface of constant $\omega$ in $\mathbf k$ space. On that
surface $\delta k_z=\nabla_{\mathbf q}k_z\cdot\delta\mathbf q$, so
$\mathbf S_\perp\cdot\delta\mathbf q+S_z\,\nabla_{\mathbf q}k_z\cdot\delta\mathbf q=0$ for
every $\delta\mathbf q$. That is,

$$
-\nabla_{\mathbf q}k_z=\frac{\mathbf S_\perp}{S_z}.
$$

The angle between $\mathbf S$ and $\mathbf k$ is the walk-off angle $\rho$.

**Diffraction and dispersion.** The Hessian of $k_z$ in $\mathbf q$ gives anisotropic
diffraction. Its frequency derivatives give group delay and dispersion. Exact
angular-spectrum propagation therefore contains walk-off already. A separate walk-off
shift would count it twice.

**Phase matching.** Consider three waves with $\omega_3=\omega_1+\omega_2$. The crystal is
uniform in the transverse plane, so a product of two fields in real space is a convolution
in $\mathbf q$, and the polarisation driven by waves 1 and 2 appears at
$\mathbf q_3=\mathbf q_1+\mathbf q_2$. The mismatch is

$$
\Delta k=k_z^{(3)}-k_z^{(1)}-k_z^{(2)},
$$

where $k_z^{(r)}$ is the axial wavenumber of the branch that wave $r$ travels on (the
bracket keeps the wave label apart from the branch index). DFG and OPA use the
negative-frequency conjugate of one input. Type I and type II name the branches involved,
not the laboratory $x$ and $y$ axes.

The phase-matching helper of §5.4 finds every zero of $\Delta k$ in an interval of angle,
including a zero at which $\Delta k$ touches zero without changing sign.

#### 4.8 The moving frame

This subsection says which moving frame the run uses and why only one kind of frame is
allowed. Section 6.4 puts the frame into the kernel's linear operator, and §5.2 defines
the `CrystalFrame` object.

**What is subtracted.** The run uses a moving frame that subtracts $\beta_1\omega$ from
every $k_z$, with one $\beta_1$ for both branches and all frequencies. Here $\beta_1$ is a
group delay per length, in s/m. A frame of this form leaves every resonant frequency sum
unchanged: for $\omega_3=\omega_1+\omega_2$ the change in $\Delta k$ is
$-\beta_1(\omega_3-\omega_1-\omega_2)=0$. A constant wavenumber $\beta_0$ does not have this
property. Subtracting it from every $k_z$ changes $\Delta k$ by $+\beta_0$, which adds
factors $e^{\pm i\beta_0z}$ to the quadratic source. That is a false mismatch.

The crystal route's operator subtracts $\beta_1\omega$ from every $k_z$, with no
$\beta_0$, at each sample's absolute frequency, on field grids and on envelope grids alike
(§6.4). It does not use the frame object of the other routes.

**One frame for everything.** The frame is common to both branches and all frequencies.
The difference between their group delays is physics, and the frame must not remove it.

**The reference.** The reference for $\beta_1$ is explicit. It is either
$\beta_1=\partial_\omega k_{z,j}$ of a named branch $j$ at a named frequency, at
$\mathbf q=0$, or a group delay per length given directly (§5.2). The choice matters. The
group-velocity mismatch between the bands of a crystal run is of order 100 fs/mm, so the
reference decides where each band sits in the time window. It is therefore recorded in
the output.

**A frame that is not adopted.** A transverse shear frame, which subtracts
$\mathbf g\cdot\mathbf q$ as well, is exact for the same reasons. It is not part of this
proposal (§10, [#959](https://github.com/LupoLab/solprop/issues/959)).

#### 4.9 Envelope grids: products and the carrier lattice

On an envelope grid the field is stored as a complex envelope about a carrier $\omega_0$,
and the grid does not resolve the carrier. This subsection defines the nonlinear
polarisation on such a grid: an exact definition, a formula for evaluating it, and a
condition on $\omega_0$. It applies to envelope grids only.

**Definitions.** Let $\Pi_+$ be the projector that keeps strictly positive frequencies.
The analytic field is $\boldsymbol{\mathcal E}=2\Pi_+\mathbf E$, so that
$\mathbf E={\rm Re}\,\boldsymbol{\mathcal E}=(\boldsymbol{\mathcal E}+\boldsymbol{\mathcal E}^*)/2$.
The envelope $\mathbf A$ is defined by
$\boldsymbol{\mathcal E}=\mathbf Ae^{-i\omega_0t}$. The analytic magnetic field
$\boldsymbol{\mathcal H}$ is defined in the same way. On an envelope grid the frequency
axis is $\omega=\omega_0+\Omega$, with $\Omega$ the offset from the carrier. The stored
state is still the pair of branch amplitudes at each sample, and $F_Ea$ at the sample
$(\omega_0+\Omega,\mathbf q)$ gives the spectrum of the three envelope components (§6.7).

**The envelope response, exactly.** The envelope polarisation is the analytic part of the
real-field response, shifted by the carrier:

$$
\mathbf P_A=e^{i\omega_0t}\,2\Pi_+\big[\mathbf P({\rm Re}\,\boldsymbol{\mathcal E})\big].
$$

This is the definition. It holds for χ⁽²⁾ and for the Kerr term of §4.10. The envelope fine
grid does not resolve the carrier, so it cannot form ${\rm Re}\,\boldsymbol{\mathcal E}$
itself. The definition is therefore evaluated through the term expansions that follow.
Every term with positive support is kept.

**The quadratic expansion.** Insert
$E_jE_k=\tfrac14(\mathcal E_j\mathcal E_k+\mathcal E_j\mathcal E_k^*+\mathcal E_j^*\mathcal E_k+\mathcal E_j^*\mathcal E_k^*)$
into the symmetric instantaneous response of §4.1. The analytic polarisation
$\boldsymbol{\mathcal P}=2\Pi_+\mathbf P$ supplies a factor of two, which leaves the
prefactor $\varepsilon_0/2$. The doubly conjugated product has only negative frequencies
and is removed by $\Pi_+$. The result is

$$
\mathcal P_i^{(2)}=\frac{\varepsilon_0}{2}\,\Pi_+\sum_{jk}\chi^{(2)}_{ijk}
 \left(\mathcal E_j\mathcal E_k+\mathcal E_j\mathcal E_k^*+\mathcal E_j^*\mathcal E_k\right),
$$

where the mixed products $\mathcal E_j\mathcal E_k^*$ are not purely positive-frequency, which
is why $\Pi_+$ stays outside the bracket. In envelope variables,
$\mathbf P_A=\boldsymbol{\mathcal P}e^{+i\omega_0t}$ gives, before projection,

$$
P_{A,i}^{(2)}=\frac{\varepsilon_0}{2}\sum_{jk}\chi^{(2)}_{ijk}
\left[A_jA_ke^{-i\omega_0t}+(A_jA_k^*+A_j^*A_k)e^{+i\omega_0t}\right],
$$

and the projection keeps $\omega_0+\Omega>0$ [4].

All three ingredients are essential: both carrier terms, the factor ½, and the projection.
The real-field square of a complex envelope is not the envelope response. Nor is the
sum-frequency term alone. The window must contain the harmonic. Otherwise the generated
band is truncated, which is a choice of model, not a prediction.

**The carrier lattice.** The carrier factors $e^{\pm i\omega_0t}$ are periodic on the time
window only if $\omega_0$ is an integer multiple of the frequency spacing
$\delta\omega=2\pi/T$, with $T$ the length of the window. Today's envelope grid puts
$\omega_0$ at bin zero of its offset axis but does not make it commensurate. An
incommensurate carrier puts a phase jump at the window's wrap: between $t=0$ and $t=T$
the factor $e^{-i\omega_0t}$ changes by $e^{-i\omega_0T}\ne1$, so the periodic extension
of a term such as $A_jA_ke^{-i\omega_0t}$ jumps by $|A_jA_k|\,|1-e^{-i\omega_0T}|$ there.
The jump is in a product, so its size depends on the term. Let $r$ be the field at the
window edge relative to its peak. The jump is then of order $r^2$ of the peak product for
a quadratic term, and $r^3$ for the third-harmonic carrier term of the Kerr expansion.
These sizes are derived. Phase 0 could not resolve the $r^3$ case; Phase 2 measured the
$r^2$ case (Part II, *Envelope grids*, *Measurements*); the $r^3$ case is not measured.
The jump is negligible for a pulse that vanishes at the edges, and today's third-harmonic
envelope runs live with it.

Moving $\omega_0$ to the nearest commensurate value removes the jump, but it is not free:
it puts the pulse's carrier between frequency samples. Phase 0 measured this on the
existing envelope route, for one weakly nonlinear pulse. Without a collar (the margin the
temporal grid adds beyond the requested window) or an absorber, the run erred by an
amount of order $r$. With the grid's default collar and the route's default absorber, the
part of the error that depends on the carrier fell below 4e-8 of the band's peak. The
envelope route therefore requires a grid with a collar. Construction moves $\omega_0$ to
the nearest lattice bin, by at most half a bin (a tie to the even bin), and builds the run
on the moved grid; the report prints the requested and used carrier and the shift, and
the file stores them. The default frame and the launch stay at the requested carrier. An
envelope grid needs a temporal collar of at least 0.1 of the realised window,
$n_{to}\,dt_{\rm fine}$ (the fine grid's $n_{to}$ samples of spacing $dt_{\rm fine}$), on
each side, the Phase 0 case's, and a temporal absorber; a periodic window
(`collar_fraction=0`), which has no temporal collar, is refused by name (§5.5).

**The temporal rules.** The fine envelope grid holds absolute bins modulo $n_{to}$. With
$l$ and $h$ the active band's lowest and highest bins in units of $\delta\omega$, the
products stay off the band if and only if $n_{to}>2h-l$ (χ⁽²⁾) and, with the Kerr term's
carrier groups formed, $n_{to}>3h-l$. The quadratic rule applies whatever the tensor. Off
the lattice the band's ends are not bins and the rules are necessary, not sufficient.

#### 4.10 The isotropic Kerr term

This subsection adds an optional third-order term to the polarisation and says why the
full cubic must always be evaluated. Section 5.2 exposes the term as one coefficient of
the medium, and Appendix C expands the cubic on an envelope grid.

**The response.** An isotropic, instantaneous third-order response with a scalar
$\chi^{(3)}$ (m²/V²) is

$$
\mathbf P^{(3)}=\varepsilon_0\chi^{(3)}(\mathbf E\cdot\mathbf E)\,\mathbf E ,
$$

evaluated on the three-component physical field $\mathbf E=F_E\,a$, never on the
branch amplitudes or on the two transverse components alone. It is conservative: its
energy density is $V_4=\tfrac14\varepsilon_0\chi^{(3)}(\mathbf E\cdot\mathbf E)^2$, with
$\mathbf P^{(3)}=\partial V_4/\partial\mathbf E$ and
$\mathbf E\cdot\partial_t\mathbf P^{(3)}=3\,\partial_tV_4$. It therefore leaves the
lossless energy budget of §4.1 and §4.4 intact. It adds into the same polarisation that
the source term $\tfrac{i\omega}{2\varepsilon_0c}F_E^T\widetilde{\mathbf P}$ projects
(optics convention, §4.4).

A crystal's third-order response is anisotropic (BBO's is discussed by Bache et al. [7]).
The isotropic form is an approximation, named as such in the interface and the output. The
anisotropic tensor is a follow-up.

**The nonlinear index.** In this subsection $n_2$ is the nonlinear index. For a linearly
polarised wave of index $n$, with $E=\tfrac12(A_1e^{i(kz-\omega t)}+{\rm c.c.})$ and
intensity $I=n\varepsilon_0c|A_1|^2/2$, the self-phase index change is $n_2I$ with

$$
n_2=\frac{3\chi^{(3)}}{4\varepsilon_0cn^2},
$$

as the following two steps show. The part of $(\mathbf E\cdot\mathbf E)\mathbf E$ at $\omega$
has the phasor $\tfrac34|A_1|^2A_1$, so the polarisation phasor is
$\tfrac34\varepsilon_0\chi^{(3)}|A_1|^2A_1$. The scalar equation of §4.3 then gives
$\partial_zA_1=i\tfrac{\omega}{c}\tfrac{3\chi^{(3)}}{8n}|A_1|^2A_1$, an index change
$3\chi^{(3)}|A_1|^2/(8n)$, which is $n_2I$ with $|A_1|^2=2I/(n\varepsilon_0c)$.

The intensity relation assumes $\mathbf E\perp\mathbf k$. On an extraordinary branch that
does not hold: $\mathbf E$ is tilted by the walk-off angle $\rho$ (§4.7). The model's
self-phase index on a branch of equal-flux field $\mathbf e$ is
$3\chi^{(3)}\lvert\mathbf e\rvert^4/(4\varepsilon_0c)$: $n_2$ for a transverse field, and
$n_2(n)/\cos^4\rho$ on a branch whose field is tilted by $\rho$. The input is χ⁽³⁾; there
is no conversion from $n_2$. The manual gives the relation, and the construction report
prints the index of each forward branch at the reference wavelength and $\mathbf q=0$,
beside the feedback index.

The coefficient must be the **intrinsic** electronic response. A measured $n_2$ of a
quadratic crystal can include the cascaded χ⁽²⁾ phase of §4.11, which this route computes
from the propagated harmonic. Using such a value would count cascading twice [7].

**On an envelope grid.** The definition of §4.9 applies,
$\mathbf P_A=e^{i\omega_0t}\,2\Pi_+[\mathbf P({\rm Re}\,\boldsymbol{\mathcal E})]$. The
cubic expands into products at $+3\omega_0$, at $+\omega_0$, and their conjugates
(Appendix C.1). A product with two conjugated factors has the support
$\omega_c-\omega_a-\omega_b$, where $\omega_a$, $\omega_b$ and $\omega_c$ are any three
frequencies present in the field. On this route the populated band always spans an octave
(a fundamental and its harmonic), so this support reaches positive frequencies. These
products are therefore kept under the projection, like every other term with positive
support.

**The full cubic, always.** The terms of the expansion are not independent. The
third-harmonic product $(\boldsymbol{\mathcal E}\cdot\boldsymbol{\mathcal E})\boldsymbol{\mathcal E}$
and the doubly conjugated products, where they land on the fundamental, are the two halves
of one exchange, $\omega+\omega+\omega\leftrightarrow3\omega$. The energy identity of §4.4
holds only for the pair. Two tones at $\omega$ and $3\omega$ show it (Appendix C.2, the
*two-tone case*). With the full cubic the sum
$\sum\omega\,{\rm Im}(\widetilde{\mathbf E}^*\cdot\widetilde{\mathbf P})$ over the two
tones is zero. With the third-harmonic product alone dropped, the sum is out of balance by
$+3/4$ in scaled units, with no aliasing, absorber or stepper involved. The test row *Kerr
pairing* (V-K2, §7) uses this case.

Unlike the existing envelope Kerr response, the crystal route therefore has no
third-harmonic switch. It evaluates the positive-frequency part of the full real cubic, on
field grids and on envelope grids. On an envelope grid whose band spans less than a factor
of 3 ($3l>h$ in absolute bins), the third-harmonic group and the doubly conjugated group
lie wholly off the band and are skipped together; the construction report names each,
and says that the mask diagnostic's share above the band then lacks the third harmonic.
The carrier lattice of §4.9 applies to the $e^{\pm 2i\omega_0t}$ factors as well. A
reduced interaction, with its own conservation and parity tests, is a follow-up.

**Resolution.** A cubic product of the band reaches three times its highest active
frequency (bin $h$). On a real field grid, whose Nyquist bin is $N$, a product at bin
$3h$ is stored at $2N-3h$, which lies above the band if and only if $N>2h$. With the Kerr
term, a field grid's Nyquist bin must therefore lie strictly above twice the highest
active bin, compared as integers, where χ⁽²⁾ alone needs $N\ge2h$. A field grid's default
`ffac = 6` satisfies it; a field grid from `ffac` 4.4 or below can fail it. On an
envelope grid the rules are those of §4.9 ($n_{to}>2h-l$, and $n_{to}>3h-l$ with the
Kerr term's carrier groups); the default envelope `ffac` (4, or 6 with `thg=True`) does
not guarantee either. Transversely the product margin must lie strictly below one half
(§6.7). Content beyond the mask is not generated and costs no energy (§4.5).

#### 4.11 Analytic limits

The formulas of this subsection are not part of the model. They are the plane-wave
references against which §7 checks the signs and constants of the model. The focused-beam
references are in Appendix A.

**Notation of this subsection.** Subscripts label waves, not branches. Waves 1 and 2 are
the inputs and wave 3 is their sum, $\omega_3=\omega_1+\omega_2$. For SHG, wave 1 is the
fundamental and wave 2 the harmonic, $\omega_2=2\omega_1$. For OPA the labels are $s$, $i$
and $p$ for signal, idler and pump, $\omega_p=\omega_s+\omega_i$. For wave $r$, $n_r$ is
the refractive index, $k_r=n_r\omega_r/c$ the wavenumber, $A_r$ the peak field amplitude
(V/m), $I_r$ the intensity and $N_r=I_r/(\hbar\omega_r)$ the photon flux. A prime is a
derivative in $z$. $L$ is the length of the crystal, and $g$ the field gain coefficient of
the parametric amplifier (1/m). In this subsection and in Appendix A $n_2$ is the
refractive index of wave 2, and the nonlinear index of §4.10 is referred to in words.

**Coupled-wave equations.** Write the field along one polarisation direction as
$E(t)=\tfrac12\sum_r[A_re^{i(k_rz-\omega_rt)}+{\rm c.c.}]$, with a scalar response
$P=2\varepsilon_0d_{\rm eff}E^2$. The collinear, transparent, lossless coupled-wave
equations [1], with real $d_{\rm eff}$ and $\Delta k=k_3-k_1-k_2$, are

$$
A_3'=i\frac{\omega_3d_{\rm eff}}{n_3c}A_1A_2e^{-i\Delta kz},\quad
A_1'=i\frac{\omega_1d_{\rm eff}}{n_1c}A_3A_2^*e^{+i\Delta kz},\quad
A_2'=i\frac{\omega_2d_{\rm eff}}{n_2c}A_3A_1^*e^{+i\Delta kz},
$$

with $I_r=n_r\varepsilon_0c|A_r|^2/2$. They follow from the scalar equation of §4.3. The
phasor of $P$ at $\omega_3$ is $2\varepsilon_0d_{\rm eff}A_1A_2$, because the product
$A_1A_2$ occurs in two orderings, and the prefactor $i\omega/(2\varepsilon_0cn)$ gives the
first equation. The other two follow in the same way. The equations obey the Manley–Rowe
relations $I_1'/\omega_1=I_2'/\omega_2=-I_3'/\omega_3$, and $\sum_rI_r$ is conserved.

**Second-harmonic generation.** For SHG the phasor of $P$ at $2\omega_1$ is
$\varepsilon_0d_{\rm eff}A_1^2$, with one ordering only. The harmonic equation is therefore
$A_2'=i\omega_2d_{\rm eff}A_1^2e^{-i\Delta kz}/(2n_2c)$, and the fundamental obeys
$A_1'=i\omega_1d_{\rm eff}A_2A_1^*e^{+i\Delta kz}/(n_1c)$, with $\Delta k=k_2-2k_1$. Both
$I_1+I_2$ and $N_1+2N_2$ are conserved. With an undepleted fundamental and no injected
harmonic, integrating the harmonic equation over the length $L$ gives
$A_2(L)=\tfrac{i\omega_2d_{\rm eff}}{2n_2c}A_1^2\,L\,e^{-i\Delta kL/2}\,{\rm sinc}(\Delta kL/2)$,
and so

$$
I_2(L)=\frac{2\omega_1^2d_{\rm eff}^2}{n_1^2n_2\varepsilon_0c^3}\,I_1^2L^2\,
{\rm sinc}^2(\Delta kL/2),\qquad {\rm sinc}\,x=\frac{\sin x}{x}.
$$

**Parametric amplification.** For nondegenerate OPA with a constant pump, the signal and
idler equations are the first-order pair above with wave 3 as the pump. Removing the
factor $e^{i\Delta kz/2}$ from both amplitudes leaves a linear system with constant
coefficients, whose solutions grow as $e^{\pm gz}$ with

$$
g^2=\frac{\omega_s\omega_id_{\rm eff}^2|A_p|^2}{n_sn_ic^2}-\frac{\Delta k^2}{4},
$$

and the seeded signal gains $\cosh^2(gL)$ at $\Delta k=0$ with no initial idler.

**Cascading.** Strongly mismatched SHG gives a Kerr-like phase on the fundamental
proportional to $-d_{\rm eff}^2/\Delta k$. For large $\Delta k$ the harmonic follows the
fundamental,
$A_2\approx-\tfrac{\omega_2d_{\rm eff}}{2n_2c\,\Delta k}A_1^2e^{-i\Delta kz}$, and inserting
this in the fundamental's equation gives
$A_1'=-i\tfrac{\omega_1\omega_2d_{\rm eff}^2}{2n_1n_2c^2\,\Delta k}|A_1|^2A_1$. In the
model this phase emerges from the propagated harmonic and is never added as a fitted
nonlinear index.

**The role of these limits.** These limits qualify signs and constants. The general
anisotropic coupling is the projection of §4.4, not the scalar coefficient $d_{\rm eff}$.
For three plane waves on given branches, inserting their fields into the propagation
equation of §4.4 gives the coupling
$\partial_za^{(3)}=i\tfrac{\omega_3}{c}\big(\sum_{ijk}d_{ijk}\,e^{(3)}_i\,e^{(1)}_j\,e^{(2)}_k\big)a^{(1)}a^{(2)}e^{-i\Delta kz}$.
Here $\mathbf e^{(r)}$ is the equal-flux branch vector of wave $r$, and $a^{(r)}$ is its
branch amplitude with the linear phase $e^{ik_z^{(r)}z}$ removed. For SHG, where waves 1
and 2 are the same wave, the coefficient is halved, as in the scalar equations above. In
the isotropic limit, where $|\mathbf e^{(r)}|^2=1/n_r$ and $a^{(r)}=\sqrt{n_r}A_r$, this
is the first coupled-wave equation with $d_{\rm eff}$ the contraction of $d$ with the
three unit polarisation vectors.

**Focused beams.** The limits above are plane waves. Appendix A gives two further
references for a focused Gaussian fundamental: the focused second-harmonic integral $J$,
in the form of Boyd [5], and the function $h(\sigma,B,\xi)$ of Boyd and Kleinman [18] for
a harmonic that walks off.

#### 4.12 The model in one place

This subsection collects the equations that §5 to §7 rely on. It adds nothing new.
"Energy" below is the time-integrated axial Poynting flux $U$ of §4.4.

1. **State.** At each sample $(\omega,\mathbf q)$, two complex amplitudes
   $a_j$, $j=0,1$, in V/m, one per forward branch (§4.3). The branch vectors are in the
   equal-flux normalisation, $\tfrac12{\rm Re}(\mathbf e_j\times\mathbf h_j^*)_z=\varepsilon_0c/2$
   (§4.4).
2. **Field.** $\widetilde{\mathbf E}=F_E\,a$, with $F_E=[\mathbf e_0\ \mathbf e_1]$ a real
   3×2 matrix per sample, zero off the mask (§4.3 to §4.5). The magnetic field uses
   $\mathbf h_j=\mathbf k_j\times\mathbf e_j/(\omega\mu_0)$.
3. **Propagation equation** (optics convention, §4.4):

   $$
   \partial_za_j=ik_{z,j}a_j+\frac{i\omega}{2\varepsilon_0c}\,\mathbf e_j^*\cdot\widetilde{\mathbf P},
   \qquad\text{that is,}\qquad
   \partial_za=i\,{\rm diag}(k_{z,0},k_{z,1})\,a+\frac{i\omega}{2\varepsilon_0c}\,F_E^{T}\,\widetilde{\mathbf P}.
   $$

4. **Linear step.** $a_j\to e^{ik_{z,j}\Delta z}a_j$, exact, diagonal, and local in
   $(\omega,\mathbf q)$ (§4.3).
5. **Polarisation.** $\mathbf P=\mathbf P^{(2)}+\mathbf P^{(3)}$, evaluated in time and
   space on $\mathbf E=F_Ea$, with
   $P^{(2)}_i=\varepsilon_0\sum_{jk}\chi^{(2)}_{ijk}E_jE_k$ for a fully symmetric tensor
   (§4.1) and the optional
   $\mathbf P^{(3)}=\varepsilon_0\chi^{(3)}(\mathbf E\cdot\mathbf E)\mathbf E$ (§4.10). On
   an envelope grid,
   $\mathbf P_A=e^{i\omega_0t}\,2\Pi_+[\mathbf P({\rm Re}\,\boldsymbol{\mathcal E})]$, with
   $\omega_0$ on the carrier lattice (§4.9).
6. **Energy.** $\tfrac{\varepsilon_0c}{2}\sum_j|a_j|^2$ per sample, summed with the
   existing Parseval weights (§4.4). Its rate of change per sample is
   $-\tfrac{\omega}{2}{\rm Im}(\widetilde{\mathbf E}^*\cdot\widetilde{\mathbf P})$, and the
   total is conserved up to aliasing and the absorbers.
7. **Mask and domain.** The mask $M(\omega,\mathbf q)$ selects the samples that the
   nonlinear source drives; content off the mask is not driven and decays. The domain is the continuous range they span. A run whose domain contains a
   degeneracy of the two forward roots is refused (§4.5).
8. **Frame.** $\beta_1\omega$ is subtracted from every $k_{z,j}$, with one explicit
   reference. No constant $\beta_0$ is subtracted (§4.8).
9. **Omissions.** The nonlinear driving of backward waves, and the feedback of $P_z$ on
   the longitudinal field (§4.6).
10. **Kernel form.** The same equations in the kernel's sign convention and on its stored
    transverse axis $\mathbf k^{(s)}=-\mathbf q$ are in §6.4.

### 5. Proposed interface

This section is what a user sees: the objects and their fields, the material inputs, the
phase-matching helper, what construction adjusts or refuses, and what the output holds.
Names are provisional. The implementation follows the existing frozen-dataclass and
`Simulation` patterns, and acceptance settles the names.

#### 5.1 Objects

The interface has five objects, one constructor (`Simulation.from_crystal`) and one
helper function.

| Object | Purpose |
|---|---|
| `CrystalMedium` | The crystal: principal permittivities, χ⁽²⁾ tensor and optional Kerr coefficient |
| `CrystalOrientation` | The rotation from the crystal's principal frame to the laboratory (§4.1) |
| `CrystalFrame` | The reference of the moving frame (§4.8) |
| `CrystalLaunch` | The launch: laboratory fields inside the crystal, projected onto the forward branches |
| `CrystalThresholds` | The thresholds of Appendix E that the route uses (the mask's cutoff fraction and separation margin, those of the degeneracy check and of the gauge, and the transverse product margin), each required, with no default (§5.5) |
| `Simulation.from_crystal` | Builds the simulation from the medium, the orientation, the temporal grid (which gives the length, m), the transverse grid (`FreeGrid`, `LineGrid`, or the plane-wave grid, Q1), the launch, the thresholds, the frame and the settings (which give the backend), with the existing run and output interface, except the methods that replace the input (`with_input`, `input_port`, `with_mixture`, `runner`), refused on the crystal route until a later phase |
| `crystal_phase_matching` | The phase-matching helper: zeros of $\Delta k$ in an interval of angle, with their branches, $\Delta k$, walk-off, each wave's group delay $\partial k_z/\partial\omega$ (from which any group-velocity mismatch follows) and the angular sensitivity $\partial\Delta k/\partial\theta$ (§5.4) |

```text
medium = CrystalMedium(
    permittivity=(n_o, n_o, n_e),                # per-axis index models, principal frame
    chi2=d_bbo, form="d", source=bbo_reference,  # 3x6, m/V, cited
    symmetry_tolerance=...,                      # Appendix E, no default
)
orientation = CrystalOrientation.from_wave_normal(theta=0.51, phi=0.52, psi=0.0)
thresholds = CrystalThresholds(
    cutoff_fraction=..., separation_margin=..., angular_margin=...,
    birefringence_tolerance=..., n_band_samples=..., anchor_tolerance=...,
    sign_bound=..., product_margin=...,
)  # every field required, no default (Appendix E)
field_grid = FieldGrid.from_limits(1e-3, 800e-9, (350e-9, 1.2e-6), 600e-15)  # m, m, m, s
line_grid = LineGrid(1e-3, 128)  # the window, m, and the samples
launch = CrystalLaunch.ordinary(
    SpatialPulse(GaussianPulse(wavelength=800e-9, fwhm=100e-15, energy=2e-6), 100e-6)
)  # J/m on a line; the waist, m
simulation = Simulation.from_crystal(
    field_grid, line_grid, medium, orientation, launch,
    thresholds=thresholds,
    settings=SimulationSettings(
        backend="numpy_ref", controller=PIController(rtol=..., atol=...)
    ),
    mask_warning=...,
    frame=CrystalFrame.branch("extraordinary", wavelength=400e-9),
)  # launch_budget=... is optional, 0.0 by default (§5.5)
result = simulation.run()
```

#### 5.2 Fields

The fields of the first four objects are as follows; `CrystalThresholds` holds the
thresholds named in its row of §5.1. `CrystalMedium` holds:

- exactly three principal-axis permittivity models. A uniaxial crystal passes its
  ordinary model twice; Phase 1 adds a `CrystalMedium.uniaxial(n_o, n_e, ...)`
  constructor that states the uniaxial case explicitly (§6.3, part 1);
- the handedness of the principal frame;
- a χ⁽²⁾ tensor in that frame, with its form (`"d"` or `"chi2"`) and its provenance;
- an explicit flag, `symmetrise=False` (§4.1);
- optionally, an isotropic intrinsic `chi3` (m²/V²), with its provenance, `chi3_source`.
  `chi3` is a finite real number (a `numbers.Real` other than a bool; a `Decimal` is
  refused), either sign, held as a float, and is given with `chi3_source`. `None` and 0.0
  run the same fields but are different stated inputs, with different configuration
  hashes. The Kerr term is always the full cubic (§4.10).

The medium is validated once.

`CrystalOrientation` holds a proper 3×3 rotation, given directly or built by
`CrystalOrientation.from_wave_normal(theta, phi, psi=0)`, with the angles in rad. In the
principal frame (axes 1, 2, 3) the laboratory $z$ axis has polar angle `theta` from
axis 3 and azimuth `phi` from axis 1 towards axis 2:
$\hat z_l=(\sin\theta\cos\phi,\sin\theta\sin\phi,\cos\theta)$. At `psi` $=0$,
$\hat x_l=(\cos\theta\cos\phi,\cos\theta\sin\phi,-\sin\theta)$, in the plane of
$\hat z_l$ and axis 3, along increasing $\theta$, and
$\hat y_l=\hat z_l\times\hat x_l=(-\sin\phi,\cos\phi,0)$. `psi` turns $\hat x_l$ and
$\hat y_l$ about $\hat z_l$ by the right-hand rule. These vectors are the rows of the
rotation, whose columns are the principal axes in the laboratory frame (§4.1). A rotation
is refused if $\max|RR^T-1|>10^{-12}$ or $\det R<0$.

This follows the usual convention of the nonlinear-crystal literature: $\theta$ from
axis 3 towards the 12 plane and $\phi$ from axis 1 towards axis 2 ([19], summary item 7).
At `psi` $=0$ the laboratory $x$ and $y$ axes are the unit polarisation vectors of the
extraordinary and ordinary waves of Dmitriev, Gurzadyan and Nikogosyan ([20], eq. (2.61)),
so the effective coupling carries the sign of that handbook's Table 2.3. The user gives
the permittivity models and the tensor in the same principal frame, and is responsible for
which principal axis is 3.

`CrystalFrame` holds the reference of the moving frame (§4.8), in one of two forms:

- a branch and a wavelength, at $\mathbf q=0$;
- a group delay per length (s/m).

The frame defaults only for a launch of one labelled member, to that member's branch at
the grid's reference wavelength as given (on an envelope grid, the requested carrier,
§4.9); it is required for two or more members or a laboratory-field member, and a
missing frame is refused by name.

`CrystalLaunch` does the following:

- It takes laboratory $x$/$y$ fields inside the crystal.
- It projects them on the forward branches, at each sample, by the 2×2 inverse of the $x$
  and $y$ rows of $F_E$.
- It normalises the energy by $\tfrac{\varepsilon_0c}2\sum|a|^2$ (J, J/m or J/m²).
- It offers branch-aware helpers (`ordinary`, `extraordinary`, `slow`, `fast`; §6.3,
  part 2) that keep the frequency-dependent eigenpolarisation.

Each member requests an energy in the grid's measure (J, J/m or J/m²); a peak-power or
average-power request is refused until a later phase. A beam's tilt and displacement act
at the launch plane, after `propz`, as for `SpatialPulse`; `propz` propagates each branch
under its own operator; the tilt is the internal wave-normal angle. The launch is inside
the crystal: no Fresnel factor.

#### 5.3 Material inputs

The route needs, for the chosen crystal:

- three principal permittivities $\varepsilon_a(\omega)$ in one principal frame
  with stated handedness, covering every populated frequency, from optmat per-axis models
  or user models;
- a χ⁽²⁾ (or $d$) tensor in that frame, in SI units, with its form named, and its
  source: citation, reference wavelengths, and whether each sign was measured or set by
  convention;
- the orientation $R$;
- optionally, the isotropic intrinsic `chi3` with its source (§4.10, §5.2).

Group index, walk-off, phase-matching angles and $d_{\rm eff}$ are derived, never
supplied. Measured values of them are validation data.

The curated BBO and LBO records that will replace the user-supplied tensor and frame
belong in optmat (a crystal record with point group, signed frame, per-axis models, tensor
and one identity). This proposal does not depend on them, and transcribes no BBO or LBO
tensor coefficients. Examples and tutorials take their tensors from cited sources, with
the citation in the example.

As background, the published BBO coefficients illustrate the data's limits. Shoji et
al. measured $|d_{22}|$ absolutely at several second-harmonic wavelengths, and $d_{33}$,
$d_{31}$ and $d_{15}$ only relative to it, at 1.064 µm [6]. LBO's tensor needs the same
tracing to its primary measurements [10, 11]. Signs, and the frame they refer to, must be
traced to primary sources before a default is written (Bache et al. discuss the BBO sign
trail [7]).

#### 5.4 The phase-matching helper

The helper `crystal_phase_matching` returns every zero of $\Delta k$ (§4.7) in the
requested interval of angle, with its branches and its sensitivities. It never returns the
minimum of a coarse scan.

"Every zero" includes tangential ones. In noncritical phase matching $\Delta k$ can touch
zero without changing sign, and a scan for sign changes misses such a zero. For example, a
synthetic uniaxial case with $n_e(2\omega)=n_o(\omega)=1.5$ and $n_o(2\omega)=1.7$ has an
exact zero at $\theta=\pi/2$ with positive mismatch on both sides. The helper therefore
does four things:

1. It brackets the zeros of $\Delta k$. The sign of $\Delta k$ is decided against a
   computed rounding bound,
   $\sigma=64\,\epsilon_{\rm mach}\sum_r\max(1,\varepsilon_{\max}(\omega_r))\,\omega_r/c$,
   not against the tolerance of item 3. Here $\epsilon_{\rm mach}=2.2\times10^{-16}$ is
   the binary64 machine epsilon and $\varepsilon_{\max}(\omega_r)$ the largest principal
   permittivity at wave $r$. A value within $\sigma$ of zero has no sign. Every sign
   change resolved above $\sigma$ is a crossing, whatever the tolerance. For BBO at
   800 nm, $\sigma$ is 1.26e-6 rad/m, seven to nine orders of magnitude below $\pi/L$ for
   crystals 1 mm to 10 cm long.
2. It finds the critical points of $\Delta k$ (the zeros of $\partial_\theta\Delta k$)
   and refines each. A critical point at an interval end counts and is classified like
   any other.
3. It reports a critical point on the near side of zero as a tangential zero when
   $|\Delta k|$ there is at most a stated tolerance (Appendix E), and as a near miss with
   its residual otherwise. The tolerance classifies critical points and decides endpoints
   (item 4); it never decides a sign. A tolerance at or below $\sigma$ is refused. From
   Phase 1 the helper takes the crystal length $L$ and derives the tolerance from the
   scale $\pi/L$; the fraction is not yet set.
4. It evaluates the interval's endpoints as candidates too. An interval end with
   $|\Delta k|$ at most the tolerance is an endpoint zero (a zero just beyond it, reported
   with its residual), unless a crossing or tangential zero lies between it and the
   nearest sample beyond the tolerance on its side, or the far end if no sample lies
   beyond the tolerance; extrema beyond zero count as samples. A monotonic or constant
   $\Delta k$ inside the tolerance band therefore gives an endpoint at each end. When the
   tolerance is comparable with the range of $\Delta k$, an endpoint can lie far from any
   zero; its residual says how far.

The endpoint rule has one consequence that is accepted behaviour. The stretch of an end
is closed by a scan sample, so whether an endpoint is reported can depend on the scan
density when the tolerance lies within a few per cent of a neighbouring extremum of
$|\Delta k|$.

**What the helper returns.** For each zero it returns the branches, the residual of
$\Delta k$, each wave's walk-off angle, each wave's group delay $\partial k_z/\partial\omega$
(s/m), from which any pairwise group-velocity mismatch follows, and the angular
sensitivity $\partial\Delta k/\partial\theta$ (rad/m per rad). Phase 1 adds
$\partial^2\Delta k/\partial\theta^2$ at each zero. It sets the angular acceptance at a
tangential (noncritical) zero, where the slope vanishes.

**Labels.** The helper's branch labels are root order, slow first (§6.3, part 2). In a
principal plane of a biaxial crystal they swap polarisation at an optic axis, so one
branch triple names different processes on either side, and $\Delta k$ has a kink there.
Phase 1 adds labels that follow the polarisation: ordinary and extraordinary in a
uniaxial crystal, and in-plane and out-of-plane in a principal plane of a biaxial
crystal. Off a principal plane of a biaxial crystal they are refused. Each zero then
reports the label and the root index.

#### 5.5 What construction adjusts and what it refuses

**Carrier lattice.** On an envelope grid, construction moves $\omega_0$ to the nearest
lattice bin, by at most half a bin (§4.9), and reports the shift. An envelope grid needs
a temporal collar of at least 0.1 of the realised window on each side and a temporal
absorber; a periodic window (`collar_fraction=0`) is refused by name (§4.9; open
question Q4, §12). When construction moves $\omega_0$, the frame's reference frequency
stays the physical carrier. The explicit reference of §4.8 already ensures this on the
crystal route, since it names its frequency rather than taking the grid's $\omega_0$.
Taken at the moved $\omega_0$, the frame would delay every output by
$\beta_2\,\delta\omega_0\,L$, with $\delta\omega_0$ the shift and $\beta_2$ the
frequency derivative of the reference group delay per length (s²/m).

**Refusals.** The constructor refuses each of the following, with an error that names it.

*Inputs*

- a rotation that is not proper;
- a tensor that is not symmetric within tolerance, unless `symmetrise=True`;
- a frequency in the active band outside a model's range;
- a missing frame reference for a launch of two or more members or a laboratory-field
  member.

*Grid and launch*

- a radial grid;
- an envelope grid with a temporal collar of less than 0.1 of the realised window on
  either side, or without a temporal absorber; a periodic window (`collar_fraction=0`)
  is refused by name (§4.9);
- a launch whose share of its in-band norm off the sample mask or outside the product box
  exceeds the launch budget in force, the larger of the stated budget and the rounding
  share ($8\,n_{\rm columns}n_\omega\epsilon_{\rm mach}$, the share of its norm that the
  forming transforms may leave there in rounding); content within it, and spectrum
  outside the active band, is zeroed, each member is then rescaled to its requested
  energy, and the share is reported (§4.5, §6.7);
- insufficient temporal product support (§6.7);
- a problem whose itemised lower bound on held memory exceeds the machine's memory
  limit, checked before the launch is realised and skipped when the limit is unknown
  (§6.8).

*Model limits*

- a degeneracy of the forward roots in the domain, or a sign rule that would be ambiguous
  (§4.5, §6.3);
- any response other than the χ⁽²⁾ tensor and the medium's isotropic Kerr term (Q5);
- the polarisation taper (§6.7);
- any noise model (Q6);
- the statistics, absorbers and options that §6.5 and §6.6 list as refused, and on an
  envelope grid the statistics and boundary checks that §6.5 lists for it.

*Settings, statistics and readers of other routes*

- each setting the route does not take, unless left at its default: `stretch`,
  `interval_cap`, `interpolate_planes`, `step_planes`, `density`, `shock`,
  `prefactor_index`, `quadrature`, `components`, `ionisation_field_range`,
  `polarisation_taper`, `evanescent_rate`, `adiabatic_accuracy`, `tdse_execution`,
  `nonlinear_aperture` and `index_planes`; and a boundary check that sets
  `transverse_budget` (§6.5);
- besides those of §6.5, the statistics of modes, guides and gases: `omega0`, `fwhm_t`,
  `fwhm_t_outer`, `physical_energy`, `edge_energy`, `zdw`, `density`, `pressure`,
  `core_radius`, `quadrature_error`, and the species and ionisation statistics;
- not at construction but on reading: a crystal file, refused by every processing and
  plotting reader but the file's own readers and those of its layout (§5.6), which the
  manual's page on output names (`docs/guide/results/output.md`, *A crystal run's
  record*).

The route has no third-harmonic switch to refuse (§4.10). On an envelope grid the Kerr
term's carrier groups are formed or skipped by the band's span, and `thg=True` on the grid
is accepted and sets only the grid's sampling (its default `ffac` of 6).

**Thresholds.** Several rules of this proposal compare a quantity with a "stated"
tolerance, margin or bound. None has a value yet. Phase 0's physics functions take each
as a required argument with no default. Phase 1's public constructor takes every
threshold, the mask diagnostic's warning level and the settings, with a stated step
controller, as required arguments with no default; the launch budget defaults to 0.0,
which leaves the rounding share in force. Phase 1 records readings and the ranges tested;
defaults are set when the maintainers choose values. Appendix E lists them, with the
phase or open question that settles each where there is one.

#### 5.6 Output

The file stores:

- the state, which is the raw output: the branch amplitudes on the grid, in the equal-flux
  normalisation. Energy and spectra are recovered from a file without any map;
- what rebuilds the field map: the principal permittivities sampled at the grid's
  frequencies (tables, since a user callable is not reconstructible), the orientation, the
  grid, the mask's parameters, the frame, and the identifier of the gauge and labelling
  rule of §6.3 with its anchor;
- the tensor and its provenance, and the flux convention;
- from Phase 1, the estimate of the omitted feedback that construction reports (§4.6),
  the total of the longitudinal part and the backward-harmonic cascade: a closed form at
  normal incidence for the actual tensor and orientation, given as an equivalent
  nonlinear index (m²/W);
- for an envelope run, the group `carrier`: the requested and used reference
  wavelengths, the shift (rad/s, used less requested) and the bin. It is not part of the
  configuration hash, which holds the moved grid and the frame as requested. Its
  synthesis recipe sums the envelope with the carrier, `carrier_sign` = +1. A run rebuilt
  from its file states its frame.

Four rules govern reading:

- The results interface returns laboratory fields $(E_x,E_y,E_z)$ through $F_E$. The
  field map is rebuilt on the host (the Python side) by the same `solprop.crystal`
  function that translation used.
- The backend never forms laboratory fields.
- The resume hash, the digest that identifies a run for a resume, includes the identifier
  of the gauge and labelling rule. A resume or read under another rule is refused. A
  crystal run resumes at the warning level its file records; a crystal run does not
  start from a saved plane.
- Older processing refuses a crystal file rather than computing a scalar energy from it.
  The file's simulation kind for this route is `"crystal"`, so that older readers refuse
  the file by name; today a file of an unknown kind would be read as a modal one. This was
  taken forward on 2026-12-11 by Chris Brahms, the contributor revising this SEP, as
  decided for this build, to be re-worked if required; the maintainers' confirmation is
  still to come.

**Mask diagnostic.** What the mask changes is reported, not policed (§4.5). The run
records a diagnostic of $\widetilde{\mathbf P}$ alone, split by where it lands (below the
active band, above it, beyond the cutoff in $\mathbf q$), relative to the part on $M$.
Whether the diagnostic warns, and at what level, is decided from the Phase 1 measurements
on the use cases of §2.1. Nothing stops a run on it.

**Construction report.** `Simulation.crystal_report` gives, when called, the feedback
estimate (the total and its longitudinal and cascade parts) with its limits, the admitted
cone with the cutoff fraction and spacing that would clear the nearest optic axis, the
gauge's tilt limit, the least birefringence, the admitted share, the launch's removed
share and the budget in force, the lower bound on held memory with the machine's limit,
with a Kerr term the Kerr index of each branch, and on an envelope grid the carrier, the
temporal rules and any term not evaluated; the phase-matching helper on request.

### 6. Implementation strategies

This section is for maintainers. The changes to the kernel contract are listed once, in
§9 (items C1 to C10).

#### 6.1 Layers

The work falls into four layers.

- **Physics** (`solprop.crystal` and `solprop.nonlinear.quadratic`): the medium, the
  orientation, tensor validation and rotation, the Berreman system and the mode solver
  that finds the forward branches, the analytic limits and the phase-matching helper.
- **Translation**: `CrystalRoute` and its tables, the mask, the dense operator, and
  admission (support, cutoff, conditioning, memory).
- **Output**: the laboratory conversion and the file record.
- **Backends**: arrays only. They never evaluate a material model, solve an eigenproblem
  or find a root.

There is no new dependency: NumPy and SciPy cover the decompositions and the reference
solutions.

**The mode solver's numerical rules.** The solver follows four rules.

1. It selects the forward branches by the sign of their flux, not of $k_z$ alone. It
   refuses a sample where a forward root is evanescent or the forward and backward pairs
   are not separated by the margin (§4.5). The separation is signed: the smallest
   forward-flux root minus the largest backward-flux root, in units of $\omega/c$, so a
   sample whose forward root lies below a backward root is refused. The refusal of an
   evanescent forward root is covered by the mask's cutoff fraction (§4.5, condition 2).
   The tolerance on ${\rm Im}\,k_z$ that decides whether a root is real is an internal
   rounding constant (Phase 0: 1e-9 ω/c). Near cutoff the computed roots are accurate
   only to about 1e-10 ω/c, so the cutoff fraction must lie well above that.
2. It rescales the magnetic rows of the Berreman system by the vacuum impedance $Z_0$
   before solving, and transforms $C$ with them.
3. It takes the left vectors as $v_j^\dagger G/(4w_j)$ (§4.4) rather than as rows of an
   inverted 4×4 eigenvector matrix.
4. Its computed forward pair is flux-orthonormal by construction, at every gap between
   the two forward roots, zero included. This is a required property, not a choice of
   algorithm. Phase 0 obtains it with a Rayleigh–Ritz step in the forward invariant
   subspace.

Rule 4 is needed because a general eigensolver does not give it. Near a degeneracy the
forward pair from such a solver loses flux orthogonality as
$\epsilon_{\rm mach}\lVert K\rVert/{\rm gap}$, where $\epsilon_{\rm mach}$ is the binary64
machine epsilon and gap the distance between the two forward roots, while the condition
number of its eigenvector matrix stays near one. The product of backward error and
condition number therefore does not bound the source identity for such a solver. A
branch's own fields remain sensitive near a degeneracy however they are computed: the
rotation of an eigenvector within the forward pair is bounded by the relative
perturbation of $K$ times $\lVert K\rVert/{\rm gap}$ (the Davis–Kahan theorem). Tests of a single branch's fields carry that factor (V-A2, §7).

The solver requires an exactly symmetric, positive-definite permittivity in the
laboratory frame, as the medium returns it. It applies no tolerance to the symmetry, which
would be another threshold without a value.

#### 6.2 The state: two options

This subsection compares two choices of stored state and recommends one. They are compared
on what the line and Cartesian kinds carry today: a separable operator only, with no array
of size `n_modes*n_omega` (§3.2). Neither option reuses an existing linear leaf on those
kinds. A leaf is a frozen dataclass of arrays nested inside the kernel contract. Below,
$F_\perp$ is the 2×2 matrix formed by the $x$ and $y$ rows of $F_E$, which takes the two
branch amplitudes to $(E_x,E_y)$.

**Option A: the laboratory components $(E_x,E_y)$.**

- *Linear step.* A 2×2 block $F_\perp{\rm diag}(e^{ik_{z,j}\Delta z})F_\perp^{-1}$ per
  sample. This is a new non-diagonal leaf on the spatial kinds, with its exponential
  inside the interaction picture, and a refusal where $F_\perp$ is singular.
- *Nonlinear step.* $F_E$ acts on the laboratory state, through $F_\perp^{-1}$.
- *Assessment.* "Saved meaning kept inside the kernel." Four complex numbers per sample
  for the block, plus $F_\perp^{-1}$ for the source. A new kind of linear step in both
  backends.

**Option B: the branch amplitudes $a_j$ (recommended).**

- *Linear step.* A dense constant diagonal $D$ over `(n_modes, n_pol, n_omega)`, the form
  that the radial kind already carries (`phi_constant`).
- *Nonlinear step.* $F_E$ and $\tfrac{\omega}{2\varepsilon_0c}F_E^T$ act on $a$ directly.
- *Assessment.* It admits on the line and Cartesian kinds a representation that the
  backends already execute for the radial kind. Two complex numbers per sample. The
  laboratory field is formed only at the launch and output boundaries, on the host.

Branch amplitudes are recommended. They need the dense representation admitted on two more
kinds, where the laboratory option needs a non-diagonal step that nothing executes today.

One consequence is recorded. The kernel's state keeps the shape
`(n_modes, n_pol, n_omega)` and the meaning of `n_modes` and `n_omega` (§3.1). On this
route only, `n_pol = 2` indexes the two forward branches, not two polarisation components.
The interaction-picture steppers are unchanged.

#### 6.3 The gauge and labelling rule

This subsection fixes which branch has which index and which sign each branch vector
takes. After the equal-flux normalisation each branch vector is fixed up to one sign per
branch and sample (§4.4). The assignment of the two branches to the indices $j=0,1$ is
also open. Both are fixed by rule, because the absorbers, the boundary monitor and the
output act on $a_j$ across samples (§6.5). The rule has four parts. Part 1 must pass
before parts 2 to 4 are applied: at a coincident forward pair the basis is arbitrary, and
the rule would fix the signs of an arbitrary pair.

1. **No degeneracy in the domain.** The check covers the domain of §4.5 as a continuous
   set, not its samples. A test on the gap between sampled roots misses an optic axis that
   falls between samples, so the check is made in closed form:
   - At each frequency of the band the optic axes are computed from the principal
     permittivities (one for a uniaxial crystal, two for a biaxial one). The run is
     refused if any lies within a stated angular margin (Appendix E) of the cone of wave-normal
     directions that the domain spans.
   - A frequency in the band where the birefringence vanishes (two principal indices
     equal) is refused the same way. Every such zero counts. A comparison of the signs of
     the principal-index differences at the band edges finds an odd number of crossings
     and misses a pair of crossings and a tangency, where the difference touches zero
     without changing sign. Each difference is therefore searched over the band as the
     phase-matching helper searches $\Delta k$ (§5.4). Every sampling interval is
     searched for a critical point, the first and the last included. Every sign change
     across the samples and the refined critical points is a zero, so a critical value
     of the opposite sign from both neighbouring samples is two zeros. A critical point
     where the difference is below the tolerance counts as a zero too. The search starts
     from a sampling of the band, so it is not a proof for an arbitrary supplied index
     model; the sampling density and the tolerance are not yet set.
   - The identically equal pair of a uniaxial crystal (its two ordinary permittivities)
     is exempt from this refusal. Its degeneracy is the optic axis, which the angular
     check above covers. Phase 0 recognises the pair by equality at every band sample
     and every interval midpoint. From Phase 1 the constructor
     `CrystalMedium.uniaxial(...)` states it explicitly (§5.2).
   - In a biaxial crystal this refusal is conservative. Two principal indices equal at
     one frequency make only the wave normal along the third principal axis degenerate,
     yet the whole band is refused (§4.5). Relaxing it is left for later.

   The refusal names the direction and the frequency. An isotropic medium, and a uniaxial
   crystal at $\theta=0$, are therefore refused at the public constructor. The checks that
   need them run on the physics module (§7).
2. **Order.** The branches are ordered by $k_z$: $j=0$ is the slow branch, with the larger
   $k_z$. The order is then continuous over the domain. These labels are root order: in
   a principal plane of a biaxial crystal they swap polarisation at an optic axis, which
   the domain excludes but the phase-matching helper's interval may contain (§5.4). The
   `ordinary`/`extraordinary` names of the launch and the frame map to the indices at the
   anchor below and are recorded. From Phase 1 they use the same polarisation-following
   labels as the phase-matching helper (§5.4).
3. **The anchor** is a grid sample at $\mathbf q=0$, never an interpolated frequency.
   - When the frame names a branch and a wavelength, the anchor is the frequency bin of
     the active band nearest the frame's reference frequency.
   - When the caller gives the group delay directly, it is the grid's reference frequency
     bin (§5.2).

   The anchor's vectors $\mathbf e_j^{\rm a}$ are fixed in sign without the eigensolver's
   help. Take the laboratory components in the order $x$, $y$, $z$. The first whose
   magnitude exceeds half the vector's largest component is made positive. A vector is
   refused by name, rather than resolved by rounding, if a component up to and including
   the deciding one lies within a stated tolerance (Appendix E) of that threshold. A later
   component cannot change the sign. Phase 0 implements an earlier wording, which refused
   a vector with any component near the threshold; Phase 1 changes the code.
4. **Every other sample** takes the sign with $\mathbf e_j\cdot\mathbf e_j^{\rm a}>0$.
   Construction refuses the run if
   $|\hat{\mathbf e}_j\cdot\hat{\mathbf e}_j^{\rm a}|$ falls below a stated bound (Appendix E)
   anywhere in the domain, where the rule would be ambiguous. A hat marks a unit vector.

Only positive frequencies are stored, so the real-field pairing needs no table.

The rule has three consequences.

- $F_E$ is a deterministic function of the material tables, the orientation and the grid.
  It is independent of the eigensolver's own sign choices, including at the anchor.
  Propagating the eigensolver's own sign at the anchor to the other samples would not
  achieve this: reversing that one vector reverses the whole branch table and still
  satisfies every positive-dot-product test.
- The output records the rule's identifier and the anchor's frequency bin, whose
  permittivities the stored tables contain. A resume refuses a mismatch (§5.6).
- A new launch is projected with the same rule. The relative sign of the two branches of a
  coherent launch is therefore part of the recorded state.

#### 6.4 The kernel's convention and the dense operator

This subsection gives the linear operator and the tables in the form in which the kernel
takes them, and says what the kernel contract must admit for them.

**The operator.** On this route the kernel's linear operator $D$ (§3.1) is in the dense
representation. The array `phi_constant` holds one value $D_j$ for each transverse column,
branch and frequency, in the shape `(n_modes, n_pol, n_omega)`. This is one more
state-sized complex volume (two complex numbers per sample). The existing constructor of
the dense constant operator also stores its coefficient arrays beside it, two further
state volumes (§6.8).

**The kernel's convention.** Section 4 uses the optics convention,
$e^{i(\mathbf k\cdot\mathbf r-\omega t)}$. Behind the seam the kernel uses the other one
(`conventions.md` §2). It differs in three ways:

- plane waves are $e^{i(\omega t-\beta z)}$, where $\beta$ is the axial wavenumber, called
  $k_z$ in this proposal;
- the spectrum in time is the conjugate one, $\int E(t)e^{-i\omega t}\,dt$;
- the stored transverse axis is $\mathbf k^{(s)}=-\mathbf q$, where $\mathbf q$ is the
  physical transverse wavevector (called $\boldsymbol\kappa$ in `conventions.md` §2).

No free-space route has had to care about the last of these, because the $k_z$ of a scalar
medium is even in $\mathbf q$. A crystal's is not. The difference
$k_z(\mathbf q)-k_z(-\mathbf q)$ is the walk-off, of order $10^{-2}k_0$ in one computed
case. A table evaluated at $\mathbf k^{(s)}$
instead of $-\mathbf k^{(s)}$ sends every beam the wrong way. The tables that the seam
carries are therefore, at the stored transverse column $\mathbf k^{(s)}$ and frequency
$\omega>0$:

$$
D_j=-i\left(k_{z,j}(\omega,-\mathbf k^{(s)})-\beta_1\omega\right)-(\text{rates})/2,\qquad
F_E^{\rm int}(\omega,\mathbf k^{(s)})=F_E(\omega,-\mathbf k^{(s)}),
$$

with the source $-\tfrac{i\omega}{2\varepsilon_0c}F_E^{{\rm int}\,T}\widetilde{\mathbf P}$
on the internal spectrum. In these expressions:

- the superscript "int" marks a table in the kernel's internal convention;
- $\beta_1$ is the frame's reference (§4.8);
- "rates" is the sum of two absorber rates, each a power rate in 1/m: the transverse
  safety ramp's `kperp_rate` of the transverse column and the spectral collar's
  `spectral_rate` of the frequency (Appendix B). The amplitude is attenuated at half the
  power rate, `kperp_rate/2` and `spectral_rate/2`. Both are folded in at translation
  exactly as the radial kind folds them in.
  The two rate vectors are kept in the tables for `absorbed_power` (§6.6).

Off the mask $D$ is the evanescent attenuation cap (§4.5).

$F_E$ is real (§4.4), so the conjugation of the internal convention acts on the amplitudes
only. The carrier factors of §4.9 are conjugated. On a field grid the frame term is
$\beta_1\omega$ through the origin and no $\beta_0$ is removed, as `conventions.md` §2
already states for field grids. The test row *Walk-off and diffraction* (V-L1, §7) asserts
the direction of the walk-off in laboratory coordinates.

**What the contract must admit.** A dense operator on the line and Cartesian kinds needs
eight changes to `kernel-contract.md` §1 and §3. They are items C2 to C9 of the list in
§9. "The free-space kinds" below are the kinds of the existing free-space routes.

1. *Validation (C2).* In `PropagationProblem.validate` the crystal route variant carries
   `phi_representation="constant"` with `phi_constant` on its line and Cartesian kinds.
   The rule "propagation requires a constant separable operator" stays for the free-space
   kinds.
2. *The exponent budget (C3).* The kernel contract refuses a step that the run cannot
   shrink when the real part of $D\,\Delta z$ would overflow the exponential
   (`kernel-contract.md` §3). This limit is the exponent budget. On this route its bounds
   are read off the dense table. They are the constant-table extremes of `Re D` that
   `translate.radial.radial_rate_bounds` already computes, generalised to the crystal
   kinds. The refusal names the crystal operator.
3. *The propagator mode (C4).* The setting `propagator_mode` says whether a backend keeps
   a table of the exponential (`"tabulate"`) or forms it again when it is needed
   (`"recompute"`). With `"auto"` the backend chooses. On this route `"auto"` resolves to
   `"recompute"`, which forms $\exp(D\,\Delta z)$ from `phi_constant` per stage. Today the
   reference backend resolves `"auto"` to `"tabulate"` for any dense operator under the
   Runge–Kutta march (`numpy_ref/backend.py`), which would hold six exponent volumes. That
   rule changes for this route. `"tabulate"` is admitted only under the low-storage march
   (the integrator `LowStorageRungeKutta`, `stepper.md` §2), as on the existing line and
   Cartesian kinds (the "free" kinds, `translate/problem.py`).
4. *The transverse ramp (C5).* There is no `kperp_rate` field on the crystal route. The
   ramp is in $D$.
5. *Free geometry without a separable operator (C6).* Both backends use the condition
   `linear.separable is not None` to mean "free geometry" (in `backends/memory.py`,
   `backends/ledger.py`, `backends/records.py`, `numpy_ref/source.py`,
   `numpy_ref/statistics.py`, and about 36 lines of the native Python layer). Each such
   condition becomes a test of the route variant, so that a crystal route takes the
   node-chunked free-space paths with a dense operator.
6. *The split temporal collar (C7).* The split temporal collar is the default on
   free-space routes. Its contract field `split_crossing` (`kernel-contract.md` §1)
   assigns each bin a "walk-off bucket" by a rate against the frame. On this route each
   bin's bucket is formed from the magnitude of the dense operator's
   $\partial_\omega{\rm Im}\,D$. It takes the fastest of the two branches and of the
   transverse columns, as a coupled flow's channels are today. Two
   points of bookkeeping apply. The walk-off here is temporal, a group-delay rate against
   the frame in s/m, not the spatial walk-off of §4.7. With the $D$ above,
   $\partial_\omega{\rm Im}\,D_j=-(\partial_\omega k_{z,j}-\beta_1)$ on the mask, which is
   minus the group delay per length relative to the frame. The buckets take nonnegative
   rates (`boundaries.split_rate_buckets`), so the sign drops out.
7. *The plane-wave case (C8, Q1).* Today `LineGrid`, `FreeGrid` and `SpatialGeometry`
   refuse fewer than two points on a transverse axis. The plane-wave case is carried by a
   separate, small plane-wave grid class at $\mathbf q=0$, not by a one-column line
   geometry. It reports fluence (J/m²), with the measure recorded in the output, is
   admitted on the crystal route only, and has no transverse ramp, node collar or edge
   monitor. The free-space kinds keep the minimum. The reason is that a one-column line
   grid is refused in four places in the code, its single coordinate is not zero, the
   transverse ramp divides zero by zero on it, and about ten diagnostics take the spacing
   of the first two columns. A separate grid keeps these special cases out of the shared
   line-grid code. The choice is taken forward for this build, to be re-worked if
   required, with the maintainers' confirmation still to come (Q1, §12).
8. *The backends' admission (C9).* In both backends `_refuse_unsupported` admits
   `phi_constant` beside a crystal route on a line or Cartesian geometry. The indexing of
   the dense operator is checked for the order of the transverse columns ($x$ fastest).

#### 6.5 The route, its measure and the consumers of the stored amplitudes

This subsection defines the route variant and says what every reader of the stored state
does on the crystal route.

**The route.** The crystal problem is a new route variant, `CrystalRoute`, in the route
union. It is not a component on `SpatialRoute` (this settles open question Q7, §12).
`SpatialRoute` requires a `FluxPlan` whose base is a separable operator, and every
consumer on a free-space route reads its admittance. A crystal has neither. `CrystalRoute`
carries:

- the transform with its spatial geometry (kind line or Cartesian), or the plane-wave
  grid (§6.4, item 7);
- the transverse absorber design;
- a leaf, `CrystalTables`.

`CrystalTables` is defined here, and §6.7 and §9 refer to this list. The list groups the
seventeen fields of `CrystalTables` in `kernel-contract.md` into seven items, each naming
the fields it covers:

1. the field table, that is, the field map $F_E$ as a stored array (real, 3×2 per sample,
   §4.4): `field_map`;
2. the mask $M$ and the transverse columns it is defined on: `admitted`, with each
   column's wavevector, weight and place in the product box, `q`, `column_weight` and
   `product_box`;
3. the frame's $\beta_1$, with the frame as requested: `beta1`, `frame`;
4. the spectral collar's and the ramp's rate vectors, with the rate of the samples off
   the mask: `spectral_rate`, `transverse_rate`, `evanescent_rate`;
5. the identifier of the gauge and labelling rule, its anchor, and the thresholds the
   tables were built with: `gauge_rule`, `anchor_bin`, `thresholds`;
6. the laboratory tensor (3×6, real): `d_lab`;
7. the Kerr term and the envelope grid's carrier: `chi3`, the Kerr coefficient in m²/V²,
   a float, 0.0 for none (a medium's `None` is carried as 0.0); `carrier`, the carrier
   factor of an envelope grid's products (`None` on a field grid); and `kerr_harmonics`,
   whether the Kerr term's carrier-harmonic groups are formed on an envelope grid.

The two $k_{z,j}$ are not stored: they are $-{\rm Im}\,D+\beta_1\omega$.

**The measure.** With the equal-flux normalisation the plane measure is the common
$\varepsilon_0c/2$ measure on branch amplitudes with the existing Parseval weights. No
admittance table therefore replaces `FluxPlan`. On the plane-wave grid the same sum is a
fluence (J/m²), and the output records the measure (§6.4, item 7).

**Why every consumer changes.** Branch amplitudes transformed to $(t,x,y)$ are not a
field, because the branch vectors depend on $\mathbf q$. Every consumer of the stored
amplitudes is therefore either redefined or refused. The absorbers and the boundary
monitor act on $a_j$ across samples, so they depend on the gauge and labelling rule of
§6.3. Under that rule $a_j(x)$ of a smooth beam is localised where the beam is.

**Statistics.**

| Statistic | On the crystal route | Status |
|---|---|---|
| `energy`, `spectral_flux`, `beam_spectrum`, `region_spectrum` (boxes of transverse wavevector); new per-branch energy and spectrum | $\tfrac{\varepsilon_0c}2\sum\lvert a_j\rvert^2$ with Parseval weights, per sample | Exact (equal flux) |
| `energy_window`, `peak_power`, `peak_power_window`, `peak_power_total`, `analytic_flux` | Time-domain synthesis per transverse column (note 1) | Exact for the analytic fields |
| `aperture_spectrum`, `aperture_on_axis_spectrum` | Refused by name (note 2) | Refused |
| `peak_intensity`, `on_axis_intensity`, `on_axis_spectrum`, `fwhm_r`, `beam_radius` | Real-space synthesis (note 3) | Exact for the analytic fields |
| `absorbed_power`; new `absorbed_energy` | §6.6 | Exact (equal flux) |
| Plasma and ionisation statistics | Refused by name | Refused |

Notes to the table:

1. Per transverse column, synthesise $\boldsymbol{\mathcal E}=F_Ea$ and
   $\boldsymbol{\mathcal H}$ from $\mathbf k_j\times\mathbf e_j/(\omega\mu_0)$, and apply
   the inverse temporal transform. $S_z(t)$ is summed over transverse columns (transverse
   Parseval). No transverse transform is needed.
2. Far-field apertures describe propagation outside the crystal, which needs the exit face
   (#955).
3. Synthesise $\boldsymbol{\mathcal E}$ and $\boldsymbol{\mathcal H}$ in real space. The
   intensity is the local $S_z$, not $\varepsilon_0cn|E|^2/2$. "Axis" is the laboratory
   $z$ axis through the window centre.

$F_H$ is the map from the amplitudes to the magnetic field, with matrix columns
$\mathbf h_j$ (§4.3). It is never tabulated: it is formed from $F_E$ and $k_{z,j}$ where a
statistic needs it. The real-space intensity convention of the free-space routes
($\varepsilon_0cn|E|^2/2$) is never used.

**Absorbers and the mask.** One rule holds for every absorber: after an absorber acts, the
mask $M$ is applied again. The reason is as follows. An absorber multiplies the amplitudes
in $x$ or $t$. That is a convolution in $\mathbf q$ or $\omega$, which can move amplitude
off $M$. There $F_E=0$, and the raw sum $\tfrac{\varepsilon_0c}2\sum|a_j|^2$ would count
energy that E × H does not contain. The amplitude that $M$ removes is counted with that
absorber in `absorbed_energy` (§6.6). The raw sum then equals the reconstructed E × H
energy at every accepted plane, that is, after every accepted step.

The absorbers (defined in Appendix B) are treated in three groups.

1. *Spectral collar and transverse safety ramp.* Both are folded into $D$ (§6.4). They
   are passive by construction.
2. *Node collar* (`absorber_rate`, SEP 40). It is applied to each branch's amplitude after
   the inverse transverse transform, as $-\tfrac12\,{\rm rate}\,a_j$, inside the nonlinear
   evaluation. The result is transformed back, and the full mask $M(\omega,\mathbf q)$ is
   applied before it enters the stage. It is passive in the energy norm by Parseval. It is
   not a local field absorber, since $a_j(x)$ is not the field. Its reflection is
   qualified as SEP 40's is.
3. *Temporal absorber, either scheme.* It is applied to each branch's amplitude in time,
   at each node of the transverse grid: after the inverse transverse transform and before
   the forward one, as the node collar is. It is not applied to the stored transverse
   columns one by one. A real factor in time couples a column at $(\omega,\mathbf q)$ to
   the real signal's negative frequencies, which belong to the column at $-\mathbf q$, so
   the two operations differ unless the amplitudes are symmetric in $\mathbf q$. On a
   plane wave there is one column and the two are the same. The full mask $M$ is then
   applied, in place of the frequency-only active mask that the free-space routes
   re-apply. It is passive in the
   energy norm by Parseval, with the same caveat. On an envelope grid the temporal rate
   multiplies each branch's envelope on the fine time grid. The real field's term would
   also couple, through the rate's content near $2\omega_0$, the field's negative
   frequencies into the band; the envelope term leaves that out, and both are passive.

**Monitors, diagnostics and output.**

| Consumer | On the crystal route | Status |
|---|---|---|
| Boundary monitor, on a field grid: the time window's edges | Reads $\tfrac{\varepsilon_0c}2\lvert a_j\rvert^2$ in the time window's edge cells, summed over the transverse columns with their weights, against the boundary check's `budget`. It watches no transverse edge, since that sum over transverse wavevectors has none in node space: a check that sets `transverse_budget` is refused by name. On an envelope grid no boundary monitor runs (below) | A guard, not a statistic |
| Mask diagnostic (§5.6) | Recorded share of $\widetilde{\mathbf P}$ landing below the band, above it, and beyond the cutoff in $\mathbf q$ | A diagnostic; no stop |
| Noise, dense observation | Noise refused (Q6). Dense observation admitted with the conversion of the next row | — |
| `Observation` and saved fields | Branch amplitudes are the raw output. Laboratory fields are formed on the host by the output layer through $F_E$ (§5.6) | Exact |

**On an envelope grid.** The route forms nine statistics (`energy`, `branch_energy`,
`energy_window`, `spectral_flux`, `beam_spectrum`, `branch_spectrum`, `region_spectrum`,
`mask_shares`, `product_margin_share`) and refuses by name the other eleven that a field
grid admits; its default statistics are the first two and the last two; no boundary
monitor runs, the default boundary check is dropped, and any other than the default or
`None` is refused.

#### 6.6 `absorbed_power` and `absorbed_energy`

This subsection maps the statistic `absorbed_power` onto the crystal route and adds one
statistic for the absorbers that it cannot hold.

`absorbed_power` keeps its five entries (`spatial.ABSORBED_CHANNELS`), with their meaning
and units. Each entry is the energy per metre of propagation that one channel removes at
the plane. Its unit is J/m for a Cartesian beam, J/m² on a line (per metre of propagation
and per metre of width) and J/m³ for a plane wave (per metre of propagation and per square
metre). Each is formed from per-sample power rates in 1/m.

- `spectral` uses the spectral collar's rate vector:
  $\tfrac{\varepsilon_0c}2\sum{\rm rate}\,|a_j|^2$ with the Parseval weights.
- `transverse` is the same sum with the ramp's rate vector.
- `evanescent` comes from the cap off the mask. It is zero at an accepted plane, because
  the mask is re-applied (§6.5).
- `material` is zero, because the crystal is transparent.
- `custom` is refused, because loss is out of scope (#957).

The node collar and the temporal absorber remove energy in finite steps, not at a rate at
a plane. They are not folded into any entry. A new statistic, `absorbed_energy`, reports
the energy that each has removed since the launch, in J, J/m or J/m² as the geometry
gives. The new statistic was confirmed for the build on 2026-12-11 by Chris Brahms, the
contributor revising this SEP: taken forward as decided for this build, to be re-worked if
required; the maintainers' confirmation is still to come.

Both statistics are exact with equal flux. One single-channel excitation per mechanism
checks its slot and its normalisation (test V-E3, §7).

#### 6.7 The nonlinear evaluation and the seam

One evaluation of the nonlinear term has four steps.

1. Synthesise the three electric components, $\widetilde{\mathbf E}=F_E\,a$, per sample.
2. Apply the inverse transverse transforms, then the inverse temporal transforms, to
   obtain three real components (or three complex envelopes) on the fine grid.
3. Contract the laboratory tensor (rotated once, at translation) with the six products. On
   the envelope grid, form the two carrier terms of §4.9. Add the isotropic Kerr term of
   §4.10 on the same three components, when present, into the same polarisation.
4. Apply the forward transforms of the three components and the projection to positive
   frequencies. On the mask, apply the kernel source
   $-\tfrac{i\omega}{2\varepsilon_0c}F_E^{{\rm int}\,T}\widetilde{\mathbf P}$ of §6.4. Its
   optics form is $+\tfrac{i\omega}{2\varepsilon_0c}F_E^T\widetilde{\mathbf P}$ (§4.4).
   The share of $\widetilde{\mathbf P}$ off the mask is accumulated for the diagnostic
   when it is requested.

**Resolution of the products.** A real quadratic product reaches twice the highest
frequency present, so the fine temporal grid must hold that support before cropping. The
same holds in transverse wavevector: two populated wavevectors sum. Temporal padding does
not prevent transverse aliasing. The cubic product of the Kerr term reaches three times
the highest frequency (§4.10). On an envelope grid the fine grid holds absolute bins
modulo $n_{to}$, and the products stay off the band if and only if $n_{to}>2h-l$, and
$n_{to}>3h-l$ with the Kerr term's carrier groups formed, on the lattice (§4.9).

The transverse products are not padded. The populated band is admitted with a margin, and
a reading reports the risk. On one transverse axis, with $k_{\max}$ the axis's largest
wavenumber, a quadratic product of a band $|k|\le K$ reaches $2K$, which the grid stores
at $2K-2k_{\max}$. It folds back into the band when $2K-2k_{\max}\ge-K$, so the products
stay out of the band when $K<2k_{\max}/3$ on each axis: the two-thirds rule. For the cubic
Kerr product (Phase 2) the corresponding limit is $k_{\max}/2$, the one-half rule that
the Cartesian chapter of the manual already states
([Reading the risk of aliasing](../../guide/free-space/cartesian.md#reading-the-risk-of-aliasing)).
The limit is strict: the box includes its edge, and at exactly one half an even axis's
edge column folds onto the opposite edge, inside the box. The rule applies on every kind,
the plane wave included, where the margin is a stated threshold. It bounds the launch and
the product-margin reading, not the run: light generated during the run, by
self-focusing in particular, can leave the box, and only the reading reports it.
Construction refuses a launch with content beyond the margin (§5.5). Light generated
during the run that leaves the margin cannot be refused in advance. A reading reports it:
the share of the branch energy outside the margin box (the transverse wavevectors within
the margin on each axis), the crystal route's counterpart of the aliasing reading of the
free-space manual. The margin's exact value is a threshold of Appendix E, set from the
Phase 1 measurements; 2/3 (quadratic) and 1/2 (cubic) are the limits of exact
dealiasing. Issue #216 was closed with that reading and a test, and no
padding scheme, and left padding to this SEP. This answers the Phase 1 part of Q4 (§12),
taken forward on 2026-12-11 by Chris Brahms, the contributor revising this SEP, as
decided for this build, to be re-worked if required; the maintainers' confirmation is
still to come.

**The polarisation taper is refused.** The existing taper of the nonlinear polarisation in
the spectral collar (`omega_window`, `assemble(..., polarisation_taper=True)`) is refused
on this route. The taper reduces the polarisation that drives a populated harmonic, but
not the polarisation through which the harmonic acts back on the fundamental. The two
energy-transfer rates of §4.11 then no longer cancel, even with every absorber off.

**The seam.** The seam carries `CrystalRoute` with its `CrystalTables` leaf (§6.5), beside
the dense `phi_constant`.

**The pass.** One sweep of the evaluation over the grid is called a pass. It follows the
existing free-space pattern (`numpy_ref/source.py`, SEP 22). The transverse inverse
transforms are done first, on the coarse frequency grid, into a work array (scratch). The
nodes are then taken in chunks: for each chunk the pass applies the temporal transforms
and forms the response. The products are not padded transversely (above), as in the
free-space pass. The Kerr term adds no transforms. The existing Kerr response is not
reused on this route, because it acts on the stored state, which here is branch
amplitudes. The crystal pass computes the term itself.

**Process.** The seam change rewrites the frozen tables of `tests/backends/test_driver.py`
and adds a release-note fragment, in the phase that introduces it. Each backend's
`_refuse_unsupported` refuses the route until it prepares it.

#### 6.8 Memory and time

**Memory.** Per sample, the real $F_E$ is six real numbers, so the tables are 48 B
($k_{z,j}$ is not stored, §6.5). The state is 32 B. The dense $D$ is 96 B, three state
volumes: 32 B for the operator itself and 64 B for the coefficient arrays that the
existing constructor of the dense constant operator stores beside it, as the radial route
already does. This is accepted for Phase 1, taken forward on 2026-12-11 by Chris Brahms,
the contributor revising this SEP, as decided for this build, to be re-worked if required;
the maintainers' confirmation is still to come. A representation without the coefficients
would be a contract change that touches the radial route, and is left. The default
Runge–Kutta march (a seven-stage 5(4) pair) holds, beside the state, eleven state volumes
on `numpy_ref` (seven stages, two accumulators and two propagators; read from the memory
ledger in Phase 0) and thirteen on native (seven stages, and the advanced state, the
solution, the error, the residual, the recycled stage and the whole step's propagator;
read from the allocations of the native workspace). An earlier estimate of about nine,
made before either was read, is superseded.

The pass of the nonlinear evaluation follows the free-space pattern of §6.7. It never
holds a fine-grid volume. It holds only the three electric components on the coarse
grid, overwritten in place by the polarisation one node chunk at a time, plus a bounded
chunk. The transverse products are not padded (§6.7), so that is one and a half state
volumes on a line and on a Cartesian grid. A node collar, or a temporal absorber in the
in-stage scheme, adds one state volume to this: the two branch amplitudes on the coarse
grid, held while the absorber acts on them at the nodes (row `crystal_absorber` of the
memory ledger, 32 B per sample). The table's last column is for a run without them; with
them it is two and a half state volumes.

| Grid (transverse columns × frequencies) | State | Tables | $D$ (3 states) | Stepper (11 states, `numpy_ref`) | Nonlinear scratch (1.5 states) |
|---|---|---|---|---|---|
| line, 256 × 2049 | 16 MiB | 24 MiB | 48 MiB | 176 MiB | 24 MiB |
| Cartesian, 64 × 64 × 1025 | 128 MiB | 192 MiB | 384 MiB | 1.4 GiB | 192 MiB |
| Cartesian, 256 × 256 × 2049 | 4 GiB | 6 GiB | 12 GiB | 44 GiB | 6 GiB |

The table is allocation arithmetic on that pattern, not a set of recommended grids. On
native the stepper's column is thirteen state volumes: 208 MiB, 1.6 GiB and 52 GiB. Line
and small Cartesian problems fit a workstation. The stepper's registers dominate large
Cartesian ones, then $D$ with its coefficient arrays, then the tables and the scratch,
which are equal in size. Large Cartesian runs are
admitted or refused by the memory ledger. Q8 is about the tables alone; for Phase 3 the
tables stay dense, and a run that does not fit is refused by the memory check at
construction (§12). The tables are built in bounded tiles at translation and counted in
the ledger.

Before the launch is realised, construction refuses a problem whose itemised lower bound
on held memory exceeds the machine's memory limit, naming the bound, the limit and the
sample count. It never refuses a problem that would fit. When the limit is unknown (the
query fails, or reports zero or less) the check is skipped and the report says so. On an
envelope grid every fine signal of the pass is complex: 36 $n_{to}$ reals per node. The
construction check adds one node and the carrier.

**Translation time.** Translation solves one 4×4 eigenproblem per sample in the domain:
from about $5\times10^5$ (line) to $1.3\times10^8$ (large Cartesian). They are solved
batched with NumPy in tiles. The degeneracy and sign checks of §4.5 and §6.3 are added.
Phase 0 measures the rate. Until then the cost of the largest case is not known.

**Steps.** On a carrier-resolved grid (a field grid, §3.1) every product is present, not
only the phase-matched one. In the interaction picture (the form of the equation that the
steppers integrate, with the linear operator removed by its exponential) each oscillates
at its own $\Delta k$. For BBO at 800 nm the non-phase-matched o + o → o harmonic has
$\Delta k=2\omega[n_o(2\omega)-n_o(\omega)]/c\approx5.1\times10^5$ m⁻¹. The fastest product
is set by the highest band that the mask admits. The table gives coherence lengths
$\pi/\Delta k$ in BBO, computed from optmat's BBO model (Tamošauskas et al. [12]).

| Product | Fundamental | Coherence length |
|---|---|---|
| o + o → o, second harmonic | 800 nm | 6.2 µm |
| o + o → o, second harmonic | 1030 nm | 12.4 µm |
| o + e → o, ω + 2ω → 3ω at the type I angle | 800 nm | 1.4 µm |
| o + e → e, ω + 2ω → 3ω at the type I angle | 800 nm | 2.3 µm |

The last two rows are the cascaded products that are present when the grid holds the third
harmonic. The cascaded phase that §4.11 says "emerges from the propagated harmonic"
requires these products to be resolved. Steps are therefore of the order of a micrometre
or less, $10^3$ or more per millimetre. Each step has seven evaluations of the pass.
Native reuses the last stage as the next step's first (`stepper.md` §2) and so has six,
except under the split-step temporal absorber, where the state changes after the step and
the stage is evaluated again: seven.

This is independent of how the controller's norm is chosen (Q9). A norm that does not see
the weak mismatched bands takes longer steps and gets their phase wrong, which the
mixed-process test V-N7 of §7 detects. Phase 1 measures the step count for the use cases
of §2.1.

**Time per evaluation.** The contraction is $O(N_{\rm fine})$, where $N_{\rm fine}$ is the
number of points of the fine grid. The cost that matters is the transforms. Three
components instead of two make the pass about one and a half vector Kerr passes, on a line
and on a Cartesian grid; the products are not padded transversely (§6.7). The physics
adds to it in three ways: the harmonic or idler band widens the grid, walk-off and
noncollinearity widen the transverse window, and the mismatched products shorten steps.
Benchmarks follow `benchmarks.md`: ten steps, field and envelope grids, line and small
Cartesian, with translation reported separately.

#### 6.9 Backends

`numpy_ref` comes first, as the oracle. Native CPU comes after, with the same route and
the same order of operations. It is validated against `numpy_ref` within summation bounds,
the tolerances that `testing.md` derives from the rounding of sums. The comparisons are
one linear application, one nonlinear evaluation, one step, eight steps, each statistic,
and a short run. The eigenproblems run at translation, in Python, for both backends.

Phase 3 also builds the route for the native device builds on a graphics processing unit
(GPU), CUDA and HIP. Its kernels are written to the native device rules from the start
and compile-checked in CI. A device path is supported once its tests pass on that device
(`native/AGENTS.md`): until the parity matrix (V-P2) has passed on a device, a device
build refuses the crystal route by name. That qualification run is made on a cluster and
recorded in Part II. The condition for `Final` is unchanged: parity on `numpy_ref` and
the native CPU build, on the grids native builds, which are field grids (§11). This was
taken forward on 2026-12-13 by Chris Brahms, the
contributor revising this SEP, as decided for this build, to be re-worked if required;
the maintainers' confirmation is still to come.

#### 6.10 Cost

This estimate is to be compared with `poe size`, the project's size report, when the
proposal reaches the status Final. It is about 3400–5150 lines of code, by part:

| Part | Lines of code |
|---|---|
| Physics: medium, tensor, mode solver, field maps, gauge and labelling rule and optic axes, analytic limits, phase matching with tangential zeros | 900–1400 |
| Translation: `CrystalRoute`, tables, mask, dense operator admission and exponent budget | 800–1100 |
| Statistics, absorbers and monitor on the crystal route, `absorbed_energy` (§6.5, §6.6) | 350–550 |
| Interface, output and processing (launch, laboratory conversion, file record) | 400–600 |
| `numpy_ref` | 300–450 |
| native | 650–1050 |

To this are added 1600–2400 lines of docstrings and 4000–6000 lines of tests. The
isotropic Kerr term accounts for about 150–300 lines of code and 300–500 of tests. The
main uncertainties are the native route and the statistics.

### 7. Verification and validation

Three questions stay separate: whether the discrete code solves its equations (parity,
convergence), whether the forward model is adequate (Maxwell checks), and whether a
material record describes a crystal (data validation, mostly optmat's).

The tests are listed in eight tables by subject. Each test, also called a test row, has
an identifier and a name. Longer set-ups are in the notes under each table. The column
"Tolerance set by" names the source of each test's error budget; the values are set in
qualification. The column "Phase" is a reading of §11: a dash means that no phase names
the test, and an asterisk that the assignment rests on a reading of a group word.
Section 11 lists every test whose phase is to be confirmed. The tolerance "Stepper
envelope" is the stepper's accuracy envelope of `testing.md`.

**Tensor and medium.**

| ID | Test | Reference or invariant | Quantity compared | Tolerance set by | Phase |
|---|---|---|---|---|---|
| V-A1 | Contraction | Explicit 3×3×3 sum; one- and two-tone expansions | Full $\mathbf P$ with mixed factors | Operation-count rounding | 0, 1* |
| V-A2 | Rotations | Rotating fields, tensor and geometry together | Laboratory observables, which must be invariant | Norm and conditioning bound; each branch's own $\mathbf e$ and $\mathbf h$ with the further factor $\max(1,\lVert K\rVert/{\rm gap})$ (§6.1) | 0, 1* |
| V-A3 | Symmetry | Point-group operations on the user tensor | Forbidden entries; the Kleinman check | The Kleinman check's tolerance | 0, 1* |
| V-A4 | Non-Kleinman tensor | A tensor with $d_{31}\ne d_{15}$ | Refused by name; with `symmetrise=True`, the symmetric part and the recorded size of the discarded part | Exact refusal; operation-count rounding for the symmetric part and the size of the discarded part | 0, 1* |
| V-A5 | Material-name independence | A generic supplied tensor and permittivity | Same results as a named crystal with the same numbers | Exact for the tables, which are equal bit for bit. The run on them repeats the same arithmetic: it is compared exactly on `numpy_ref`, and within the parity bound of V-P2 on a backend whose transform plans can differ between runs | — |

**Branches, maps and identities.**

| ID | Test | Reference or invariant | Quantity compared | Tolerance set by | Phase |
|---|---|---|---|---|---|
| V-M1 | Modes | The Berreman system against $Q\varepsilon^{-1}Q$ and the Maxwell nullspace (note 1) | Roots, E/H residuals, flux sign, and the forward subspace where roots coincide | Rounding times condition number, for the flux-orthonormal forward pair of §6.1 (rule 4) | 0, 1 |
| V-M2 | Near degeneracy | Samples just inside the degeneracy margin of the gauge and labelling rule (§6.3) | Left vectors from the flux form $G$ against the inverted eigenvector matrix | Rounding times condition number, for the flux-orthonormal forward pair of §6.1 (rule 4) | — |
| V-M3 | Scalar limit | The scalar equation of §4.3, in two set-ups (note 3) | The source prefactor $i\omega/(2\varepsilon_0cn)$ and $\lvert\mathbf e\rvert^2=1/n$, together | Exact to rounding | — |
| V-M4 | Real maps | Random rotated biaxial samples at oblique $\mathbf q$ | The imaginary part of $F_E$, which must be zero | Rounding | — |
| V-M5 | Source identity | $\tfrac{\omega}{2\varepsilon_0c}F_E^T$ for a random rotated biaxial $\boldsymbol\varepsilon$ at oblique $\mathbf q$ (§4.4); the directly projected Maxwell system | The forward rows of $L_+C$ after the equal-flux normalisation; one complex source evaluation in both conventions (note 2) | Rounding times condition number, for the flux-orthonormal forward pair of §6.1 (rule 4); backward error times condition number does not bound it for a general eigensolver | 0, 1 |
| V-M6 | Energy identity | $-\tfrac\omega2{\rm Im}(\widetilde{\mathbf E}^*\cdot\widetilde{\mathbf P})$ per sample, for one evaluation (§4.4) | $\partial_z\tfrac{\varepsilon_0c}2\sum\lvert a_j\rvert^2$, per sample and in total | Rounding | 0, 1, 2 |

Notes:

1. V-M1 covers isotropic, uniaxial ($n_o$, $n_e$ limits) and biaxial cases, on the physics
   module. The degenerate ones cannot pass the public constructor (§6.3). The two uniaxial
   limits of §4.2 are mandatory.
2. In V-M5 the two conventions are the optics $+i$ and the kernel $-i$ at
   $-\mathbf k^{(s)}$ (§6.4). A conversion test alone cannot tell the two signs apart.
3. V-M3 has two set-ups. On the physics module it uses the isotropic collinear case at
   equal flux (§4.4). End to end it uses a diagonal biaxial medium at normal incidence
   driven along one principal axis, whose roots are distinct.

**Linear propagation.**

| ID | Test | Reference or invariant | Quantity compared | Tolerance set by | Phase |
|---|---|---|---|---|---|
| V-L1 | Walk-off and diffraction | $-\nabla_{\mathbf q}k_zL$ for the centroid; $\mathbf S_\perp/S_z$ from the eigenvectors for its direction (§6.4, kernel convention); the Hessian for the width | Centroid of a Gaussian beam, its direction in laboratory coordinates, and its width | Taylor remainder plus window and sampling error | 1 |
| V-L2 | Delay | $\partial_\omega k_zL$ | Arrival of a narrowband pulse | Taylor and window error | — |
| V-L3 | Frame | A narrowband pulse on the reference branch stays centred; changing the reference shifts every band by the group-delay difference | Position of the pulse and of every band in time | Taylor and window error | 1 |
| V-L4 | Geometry | Line against a $y$-invariant Cartesian problem; both transverse axes | Per-width units; parity of axes | Rounding of the transforms, by a count of transforms | 1 |

**Nonlinear limits.**

| ID | Test | Reference or invariant | Quantity compared | Tolerance set by | Phase |
|---|---|---|---|---|---|
| V-N1 | Undepleted SHG, SFG | sinc² law and the SFG solution, versus length and mismatch | Complex amplitude | Envelope and depletion, bounded separately | 1 |
| V-N2 | Focused SHG | The Gaussian-beam integral $J$ of Appendix A [5], by quadrature over the crystal's own length (note 1) | Harmonic energy, and the complex on-axis amplitude with its Gouy phase | The terms listed in note 1 | 1 |
| V-N3 | Focused SHG with walk-off | Boyd and Kleinman's $h(\sigma,B,\xi)$ of Appendix A [18], by quadrature (note 2) | Harmonic energy; at $B=0$ equal to V-N2 | The terms listed in note 2 | 1 |
| V-N4 | Depletion | High-accuracy coupled-wave ordinary differential equation (ODE) [1] | Amplitudes, phases and Manley–Rowe invariants | ODE tolerance below the tested error | 1 |
| V-N5 | OPA | Analytic gain with mismatch; phase-sensitive degenerate case | Signal gain, idler phase | The departure of a finite pulse from the continuous-wave reference, of the order of the squared ratio of bandwidth to carrier frequency, with the group-delay mismatch where $\Delta k\ne0$ | 1 |
| V-N6 | Cascading | Large-mismatch asymptotic phase, both signs | Phase and its $1/\Delta k$ scaling | The walk-off of the free harmonic and the conversion term, of the order of the squared ratio of coupling rate to mismatch; the sign is exact | 1 |
| V-N7 | Mixed processes | A phase-matched and a strongly mismatched process in one carrier-resolved run (type I SHG with the o + o → o product present) | Conversion of the matched process, and the mismatched phase against its $1/\Delta k$ value (note 3) | Estimates of what the undepleted reference omits (group-delay dispersion, and the change of the coupling across the band); estimates, not derived bounds | 1 |
| V-N8 | Noncollinear SFG | Transverse momentum sum and spatial separation | Centroids and mismatch | Rounding for the other branch; the truncation of the launch for the input wavevectors; $(\max\lvert\Delta k\rvert L)^2$ and depletion for the momentum sum; overlap and order estimates for the centroids; the ordering is exact | — |
| V-N9 | Longitudinal feedback | The $\chi^{(2)}_{zxx}$-only case of §4.6 at $\mathbf q=0$, against the Phase 0 slab reference | The route's fundamental phase | The stated absolute phase-error bound (Appendix E), or the stated limitation (Q3) | 1* |

Notes:

1. V-N2 set-up: o + o → e at $\theta=90°$ in a synthetic, weakly birefringent uniaxial
   medium, undepleted, with a pulse long enough that the harmonic power follows
   $P_1(t)^2$. The geometries are line, with the transverse axis normal to the optic axis,
   and Cartesian. The mismatch takes both signs, and $L/b$ runs from the plane-wave limit
   through 2.84, the optimum on the Cartesian geometry (the line has none at a finite
   $L/b$, Appendix A.1). The asymmetry in the sign of $\Delta k$ fixes the sign of
   diffraction against that of the mismatch in the kernel convention (§6.4). The test
   evaluates $J$ over the crystal's own length and does not use the deep-focus limit
   (Appendix A.1). The tolerance is set by the paraxial terms $(\lambda/\pi w_0)^2$ and
   $\Delta k/k_1$, the pulse's bandwidth and group-delay mismatch, and on Cartesian the
   harmonic's diffraction anisotropy $n_e^2/n_o^2-1$. As $\xi\to0$, for a Gaussian launch
   in equal-flux amplitudes and a tensor driving the polarisation along the optic axis,
   the leading non-paraxial correction to the harmonic energy is $-\tfrac94/(k_1w_0)^2$
   on the line and $-1/(k_1w_0)^2$ on Cartesian, derived in Appendix A.5; at larger
   $\xi$ a remainder ($-2.575/(k_1w_0)^2$ at $\xi=1$ on the line) is measured, not
   derived. Depletion is bounded in the tests by $4\eta_p\max(1,h(-\sigma)/h(\sigma))$,
   with $\eta_p$ the peak conversion, an order-of-magnitude bound.
2. V-N3 set-up: critically phase-matched o + o → e in a synthetic, weakly birefringent
   uniaxial medium with indices constant within each band and different between the
   bands, so that $\sigma$ and $B$ can be set independently (with constant indices
   $\sigma/B=k_1w_0\tan\theta/\sqrt\xi$), undepleted, quasi-continuous as in V-N2. The
   geometries are Cartesian, and line with the transverse axis in the walk-off plane. $B$
   runs from 0 to about 4 at fixed $\xi$, with both signs of $\sigma$ and of $\rho$, and
   the large-$B$ form is checked: $\sqrt\pi\,\tan^{-1}\xi/(2B\sqrt\xi)$ on the Cartesian
   geometry and $\sqrt\pi\,\sinh^{-1}\xi/(2B\sqrt\xi)$ on the line (Appendix A.3). The
   test covers the walk-off of the generated wave inside a nonlinear run, where V-L1
   tests only linear propagation. The tolerance is set by the paraxial terms, $\rho^2$,
   the pulse's bandwidth and group-delay mismatch, and the harmonic's diffraction
   anisotropy, of the order of the birefringence, and the coupling's angular dependence:
   for an ordinary pair driving the polarisation along the optic axis ($d_{31}=d_{32}$),
   the coupling to the extraordinary harmonic is $C(\mathbf q)=C(0)(1+s\,q_x)$ with
   $s=(\cot\theta-\tan\rho)/k_2$, $q_x$ in the walk-off plane, first order in the
   divergence with walk-off; another tensor element gives another slope. The leading
   non-paraxial correction is that of note 1, derived in Appendix A.5 in the limit
   $\xi\to0$ for V-N2's set-up; the remainder that depends on $\xi$ is measured, not
   derived, and depletion is bounded as in note 1.
3. V-N7 detects a step controller that does not resolve the weak band (§6.8).

**Kerr term.**

| ID | Test | Reference or invariant | Quantity compared | Tolerance set by | Phase |
|---|---|---|---|---|---|
| V-K1 | Isotropic Kerr | With χ⁽²⁾ off, the existing scalar Kerr response at $\mathbf q=0$; the self-phase $B$-integral of a narrowband pulse (note 1) | Phase and spectrum | Stepper envelope | 2 |
| V-K2 | Kerr pairing | The seeded two-tone case of §4.10 and Appendix C.2 ($\omega$ and $3\omega$, the full cubic), on field and envelope grids; then the same with the third-harmonic product removed by hand | $\sum\omega\,{\rm Im}(\widetilde{\mathbf E}^*\cdot\widetilde{\mathbf P})$: zero in the first case, and the $+3/4$ imbalance reproduced in the second | Rounding; in a run, note 3 | 0, 2 |
| V-K3 | Octave-spanning Kerr | Field against envelope grid with a fundamental and its harmonic populated, Kerr on | Complex spectra (note 2) | A count of roundings per step times the growth over the propagation, with the measured difference of the two grids' windows | 2 |
| V-K4 | Kerr with cascading | χ⁽³⁾ alone, χ⁽²⁾ alone at large mismatch, and both: the nonlinear phases add at first order in the intensity; the residual is second order, with the leading term $-\varphi_c(\delta/\Delta k)(2+\cos\Delta kL)$ (the Kerr shift of the mismatch acting on the cascade, the harmonic's cross-phase on the fundamental and the self-phase lost to depletion; note 4) | Phase versus intensity | The third order in the intensity and the walk-off | 2* |

Notes:

1. V-K1 uses a diagonal biaxial medium at normal incidence driven along one principal
   axis, and the existing scalar Kerr response with that axis's index. The medium has
   distinct roots, so it passes admission. The existing route has no $E_z$ and uses the
   scalar admittance. Off-axis departures of order $q^2/k^2$ are not a failure. The
   $B$-integral is the accumulated nonlinear phase. V-K1's case has $E_z=0$ and cannot
   tell the three-component field from the transverse one. A further test drives an
   extraordinary branch with walk-off and compares its self-phase with
   $3\chi^{(3)}\lvert\mathbf e\rvert^4/(4\varepsilon_0c)$, which differs from the
   transverse value by $1/\cos^4\rho$.
2. V-K3 exercises the doubly conjugated terms (§4.10).
3. V-K2 in a run: on a field grid the pulses must vanish where the fine temporal window
   is below one, which continuous tones cannot. The zero is then held to rounding. The
   $+3/4$ is held to rounding when the bandwidth term of the removed product is written
   out, and otherwise to that term's bound. The test also asserts the pass's own halves,
   $\pm3/4$ on the $\omega$ and $3\omega$ bands.
4. In V-K4, with $\varphi_c$ the cascade's phase at the mismatch $\Delta k$, $\delta$ the
   Kerr shift of the mismatch and $x=\Delta kL$, the residual's second-order term is
   $R_2=-\varphi_c(\delta/\Delta k)\,(2+\cos x-3\sin x/x)/(1-\sin x/x)$. The $\cos$ term
   comes from the derivative of the cascade's finite-length law, and is not suppressed by
   $1/(\Delta kL)$.

**Energy, mask, absorbers and statistics.**

| ID | Test | Reference or invariant | Quantity compared | Tolerance set by | Phase |
|---|---|---|---|---|---|
| V-E1 | Mask | Content placed off the mask is not driven and decays; the diagnostic's shares against a direct sum | The off-mask content; the diagnostic's shares | Exact; rounding | 1 |
| V-E2 | Absorbers and mask | A populated sample next to the cutoff with the node collar and the temporal absorber on | Raw $\tfrac{\varepsilon_0c}2\sum\lvert a_j\rvert^2$ against reconstructed E × H energy at an accepted plane; the energy removed by the mask counted in `absorbed_energy` | Rounding | 1 |
| V-E3 | Absorbed power | One single-channel excitation per mechanism (spectral collar, ramp, node collar, temporal absorber) | Its slot in `absorbed_power` or `absorbed_energy`, its normalisation in J/m, J/m² or J/m³, and zero in the others | Rounding; quadrature | 1 |
| V-E4 | Polarisation taper | A seeded SHG case with `polarisation_taper=True` | Refused by name | Exact refusal | — |
| V-E5 | Energy | A lossless run, with and without the Kerr term, absorbers off, mask on with a large share of the source off it (note 1) | Total E × H energy | Conservation to the stepper's accuracy envelope | 1, 2 |
| V-E6 | Statistics | Each statistic of §6.5: whole-plane ones against $\tfrac{\varepsilon_0c}2\sum\lvert a\rvert^2$, real-space ones against a direct E × H synthesis on a small grid; each refused one refused by name | Each statistic, or its refusal | Rounding; Parseval | 1 |

Note:

1. In V-E5 the source off the mask includes the intrapulse difference-frequency source
   below the active band. The mask is not a departure from conservation (§4.4).

**Gauge, interface and output.**

| ID | Test | Reference or invariant | Quantity compared | Tolerance set by | Phase |
|---|---|---|---|---|---|
| V-G1 | Gauge and labelling | Tables re-signed per sample at random; the rule's tables rebuilt from the file | Laboratory output with absorbers off, which must be unchanged; the rebuilt tables, which must equal the run's | Exact (the rule is sign-symmetric bit for bit) | 0, 1 |
| V-G2 | Anchor | Saved amplitudes held fixed and the eigensolver's signs reversed on read, at the anchor included; both frame options (note 1) | Complex laboratory fields and the relative phase of a coherent two-branch launch, which must be unchanged | Rounding | 0* |
| V-G3 | Degeneracy refusal | Four cases through the public constructor (note 2) | The refusal, naming direction and frequency | Exact refusal | — |
| V-G4 | Launch round trip | Laboratory fields → branches → laboratory fields; requested energy against $\tfrac{\varepsilon_0c}2\sum\lvert a\rvert^2$ and against $\int S_z$ from synthesised E and H | The fields after the round trip; the energy | Rounding; the transverse 2×2 inverse's condition number | 1 |
| V-G5 | Output round trip | Saved branch amplitudes and permittivity tables → rebuilt $F_E$ under the recorded gauge and labelling rule → laboratory fields, against the run's own conversion; a file with another rule's identifier refused | The laboratory fields; the refusal | Rounding (the rule makes the rebuild independent of the eigensolver's signs) | 1 |
| V-G6 | Phase-matching helper | The closed-form uniaxial type I angle (unrounded); three special cases (note 3); BBO type I SHG at 800 nm against optmat's pinned value | The returned angle and the mismatch residual at the returned zero; how each special case is reported | Note 4 | 0* |

Notes:

1. The two frame options of V-G2 are a named branch and wavelength between grid frequency
   bins, and a direct group delay.
2. The four cases of V-G3 are an isotropic medium; a uniaxial crystal at $\theta=0$; an
   optic axis inside the cone but between the directions that the fast Fourier transform
   (FFT) grid samples; and BBO's zero-birefringence wavelength inside the band.
3. The three special cases of V-G6 are an interior tangency (the synthetic case of §5.4),
   a zero at an interval endpoint, and a nearby extremum with nonzero mismatch, which is
   reported as a near miss.
4. The tolerance of V-G6 is the root-finding tolerance on the unrounded angle and the
   residual. The BBO regression is held to optmat's own 0.002° on its rounded 29.226°
   (`tests/solid/test_crystals.py` in optmat).

**Parity.**

| ID | Test | Reference or invariant | Quantity compared | Tolerance set by | Phase |
|---|---|---|---|---|---|
| V-P1 | Field/envelope | The same physical problem on a field grid and on an envelope grid, in two forms (note 1) | Complex spectra and conversion, not harmonic magnitudes alone | A count of roundings; a sum of measured terms (note 1) | 2 |
| V-P2 | Backends | `numpy_ref` against native, on CPU and on a device (note 2) | The comparisons of §6.9 | Summation bounds, `testing.md` | 3 |

Notes:

1. V-P1 is in two forms. The first: a field grid and an envelope grid on one window and
   lattice, the same launch realised on each, fixed steps, held to a count of roundings;
   without the temporal absorber, whose envelope form departs from the field's. The
   second: through the driver, with each grid's own window and lattice and the default
   absorbers, under both absorber schemes on the plane wave and the line and the default
   scheme on the Cartesian grid, compared through regridding and held to a sum of
   measured terms, among them the transverse ramp's difference between time lattices.
   Neither tests the temporal absorber.
2. V-P2 runs on the native CPU build in CI. On a device build (CUDA, HIP) it runs in a
   qualification run on a cluster, recorded in Part II; until it has passed there, a
   device build refuses the crystal route by name (§6.9). `Final` needs V-P2 on
   `numpy_ref` and the native CPU build only, on field grids: native does not build
   envelope grids on this route (§11).

**The slab reference.** The forward approximation (Q3) is bounded against a small
independent Maxwell calculation, built in Phase 0. It is a resolved, weakly nonlinear
one-dimensional slab, solved in the frequency domain without the forward projection. The
route is compared with it in the generated fields, the longitudinal fields and the
backward energy, as the angle and the intensity vary. The comparison includes the
$\chi^{(2)}_{zxx}$-only case of §4.6, where the omitted longitudinal feedback is the whole
nonlinear phase of the fundamental. Its scope is:

- two harmonics, $\omega$ and $2\omega$;
- forward and backward waves at each, with the full longitudinal feedback;
- the same linear crystal on both sides of the nonlinear slab, so there is no linear
  reflection;
- the field driven by the rectified (zero-frequency) part of $P_z$ (§4.6) only on
  request, and only at $\mathbf q=0$.

Published frequency-domain theory for anisotropic media [8] is a further consistency
check. A stored Luna.jl run of uniaxial, in-plane SHG is a witness for the line route, not
a reference: a witness is a stored run of another code, compared as a consistency check
and not treated as the truth.

**Convergence.** Convergence is tested at three levels each in step, temporal band and
window, and transverse spacing and window, on smooth problems. The step controller's
global norm can hide error in a weak generated band behind the pump. Phase 1 measures it
against absolute weak-band error. The provisional weighted norm (`stepper.md`) is assessed
before anything route-specific is proposed (Q9).

No test runs a full-length crystal. Full problems run only in the galleries, the worked
examples of the manual.

### 8. Documentation

- **Manual page.** `docs/guide/media/crystals.md` (or under free space, as the guide's
  structure suggests at implementation). It covers the Maxwell construction, frames and
  tensor conventions, the conservative model, envelopes and the carrier lattice, flux,
  phase matching and what is refused.
- **How-to.** Setting up a crystal from optmat models and a cited tensor is covered by
  the manual page's *Stating a run*.
- **Tutorial.** Type I SHG in BBO on a line grid, showing walk-off.
- **Gallery.** A worked example of noncollinear OPA. LBO examples follow when optmat has
  its record.
- **Pages updated.** The free-space, polarisation, nonlinear, materials, grids and output
  pages; `architecture.md`; `conventions.md` (the branch meaning of `n_pol` and the
  equal-flux internal amplitude on this route); and `kernel-contract.md` (§9).
- **Luna.** Differences from Luna.jl's crystal propagation go on
  [Differences from Luna](../../guide/workflows/luna.md).

Each manual page ends with a link to this SEP when the SEP is Final.

### 9. Compatibility and impact

No existing route, default or result changes behaviour. The crystal route is absent
elsewhere and allocates nothing. SEP 34's scalar flux is unchanged for scalar media. The
output schema change below is the one cost every user sees.

**Changes to the kernel contract.** They are made in Phase 1, with the frozen tables of
`tests/backends/test_driver.py` rewritten and a release-note fragment added. This is the
single list. Each item is explained in the section named.

- **C1, the route variant.** A new route variant, `CrystalRoute`, in the route union, with
  its `CrystalTables` leaf and no `FluxPlan` (§6.5).
- **C2, the dense operator.** The dense constant representation (`phi_constant`) is
  admitted beside the crystal route on the line and Cartesian kinds, in the kernel's sign
  convention and on its stored transverse axis (§6.4, item 1).
- **C3, the exponent budget.** Its bounds are read off the dense table (§6.4, item 2).
- **C4, the propagator mode.** `"auto"` resolves to `"recompute"` on this route (§6.4,
  item 3).
- **C5, the transverse ramp.** It is folded into $D$, and the route has no `kperp_rate`
  field (§6.4, item 4).
- **C6, free geometry without a separable operator.** Every backend test of
  `linear.separable is not None` as "free geometry" is replaced by a test of the route
  variant (§6.4, item 5).
- **C7, the split temporal collar.** Its crossing buckets are formed from the magnitude of
  the dense operator's $\partial_\omega{\rm Im}\,D$ (§6.4, item 6).
- **C8, the plane-wave case** (Q1). A separate plane-wave grid at $\mathbf q=0$, not a
  one-column line geometry, admitted on the crystal route only, with no transverse ramp,
  node collar or edge monitor (§6.4, item 7). Taken forward on 2026-12-11 by Chris
  Brahms, the contributor revising this SEP, as decided for this build, to be re-worked
  if required; the maintainers' confirmation is still to come.
- **C9, the backends' admission.** `_refuse_unsupported` admits `phi_constant` beside a
  crystal route (§6.4, item 8).
- **C10, the meaning of the state and its consumers.** On this route only, `n_pol = 2`
  indexes forward branches (§6.2). The statistics, absorbers and monitor act as §6.5 and
  §6.6 say: the full mask is re-applied after every absorber update, the polarisation
  taper is refused (§6.7), and a new statistic, `absorbed_energy`, reports the energy
  removed by the node collar, the temporal absorber and the mask after them (confirmed for
  the build, §6.6).

**Changes to `conventions.md`.** On this route the internal amplitude is in the equal-flux
normalisation: each branch carries the flux of a unit vacuum plane wave. This is a
departure from the rule that internal amplitudes are vacuum-normalised (ADR-030,
conventions §4). Under that rule the internal amplitude is converted to the true-power
amplitude at the interface. On this route the interface's true-power amplitude is the
internal one, with a conversion factor of one, as on the route of the generalised
nonlinear Schrödinger equation (GNLSE). The common $\varepsilon_0c/2$ measure and the
Parseval weights are unchanged. The two branch entries of the state follow the gauge and
labelling rule of §6.3. The equal-flux normalisation was taken forward on 2026-12-11 by
Chris Brahms, the contributor revising this SEP, as decided for this build, to be
re-worked if required; the maintainers' confirmation is still to come.

**The output schema.** The output schema gains the crystal record of §5.6, with the
simulation kind `"crystal"`, which raises `output.SCHEMA_VERSION`. A release reads only its
own schema (`output/metadata.py`, ADR-058). The release that ships the crystal route
therefore cannot read files written by earlier releases, as with any schema change. No
other schema change is planned, so the change rides with the crystal route alone, and the
release notes say so. This was taken forward on 2026-12-11 by Chris Brahms, the
contributor revising this SEP, as decided for this build, to be re-worked if required;
the maintainers' confirmation is still to come. The branch amplitudes are the
raw field, and the interface returns laboratory fields through $F_E$.

**Differences from Luna.jl.** The deliberate differences from Luna.jl's crystal
propagation are recorded on the differences page. They are the three-component field and
$P_z$, biaxial media, the equal-flux normalisation, the carrier lattice, and a Kerr term
on the three-component field rather than on the two transverse components.

### 10. Alternatives considered

The alternatives fall into three groups.

**Other models.**

| Alternative | Assessment |
|---|---|
| A scalar $d_{\rm eff}$ response on today's free-space medium | Fine for teaching; no branches, rotations, flux or noncollinear mixing |
| Laboratory $x$/$y$ as ordinary/extraordinary branches with $E_z=0$ | Valid only with the optic axis in a laboratory plane and small angles; misses $E_z$, $P_z$, biaxial media and out-of-plane directions |
| Separate pump, signal and idler envelopes | Cheapest for isolated narrow bands [9]; misses unforeseen cascades and overlapping bands; kept as an independent reference |
| A full two-frequency convolution | General, $O(N_\perp N_\omega^2)$ for $N_\perp$ transverse columns and $N_\omega$ frequency bins; small oracle tests only |
| Finite-difference time-domain (FDTD) or bidirectional propagation | Broader validity, different state and cost; outside a forward route |

**Other choices of state and output.**

| Alternative | Assessment |
|---|---|
| Laboratory state with a 2×2 linear block | Viable (§6.2); a non-diagonal linear step that no backend executes today, against a dense diagonal one the backends already execute radially, for no physical gain |
| Branch amplitudes normalised to unit electric field | Keeps the scalar-limit test's form, but needs a flux-weight table, a weighted controller norm and a conversion at the interface; equal flux removes all three (§4.4) |
| Three electric components as the state | A constrained longitudinal component and redundant integration |
| Laboratory fields as the saved raw output | Needs the maps to recover energy, and an inverse map to resume; branch amplitudes with the permittivity tables are exact and smaller (§5.6) |

**Other numerical choices.**

| Alternative | Assessment |
|---|---|
| A switch for the third-harmonic Kerr products, as on the existing envelope Kerr response | Not conservative on its own: the third-harmonic product and the doubly conjugated products at the fundamental are one exchange (§4.10). A reduced interaction that drops both halves of each such exchange, with its own conservation and parity tests, is a follow-up |
| Absorbers and monitor on the synthesised field instead of on $a_j$ | Gauge-free, but a node absorber on $\mathbf E$ must be projected back through the source map each stage, and the monitor needs a synthesis; deferred with propagation near optic axes, where no gauge exists (§2.4) |
| A transverse shear frame, subtracting $\mathbf g\cdot\mathbf q$ with one constant $\mathbf g$ from every $k_z$ | Exact, but left out of the core (note below) |

Note on the shear frame: it is exact in a transversely uniform crystal, because transverse
momentum is conserved, so $\Delta k$ is unchanged. It is one more term in $D$. It keeps a
chosen walking beam centred but does not shrink the window that two diverging beams need.
It is left out of the core and tracked as
[#959](https://github.com/LupoLab/solprop/issues/959). A frame shift that depends on
frequency or branch is rejected: it adds a false mismatch, as $\beta_0$ does.

### 11. Phases

All phases are commits on the one git branch `feature/sep-0008-quadratic-crystal-optics`,
in one draft pull request (SEP 0, the process document), each with targeted checks
locally, a report in Part II and the full gate on CI.

The phases name their tests by group words, which are quoted below. The identifiers are
a reading of those words, and the list at the end of this section says which assignments
are to be confirmed.

**Phase 0 — Mathematical qualification.** Everything here is qualifiable without a crystal
route. Phase 0 has been implemented; its report is Part II.

- *Builds, with their tests:* the physics module's mode solver (including the isotropic
  and degenerate cases that the public constructor refuses), tensor handling, the gauge
  and labelling rule and its anchor, the closed-form optic axes, the source and energy
  identities, the Kerr pairing and the analytic limits. Among their tests are V-A1 to
  V-A4, V-M1, V-M5, V-M6, V-K2, V-G1 and V-G2.
- *Also builds:* the independent frequency-domain Maxwell slab reference of §7,
  standalone; the phase-matching helper with tangential zeros (V-G6); the memory model.
- *Measures:* the bound for the $\chi^{(2)}_{zxx}$-only case of §4.6, from the slab
  reference; the batched eigenproblem rate (§6.8); the error of an incommensurate carrier,
  on the existing envelope route (Q4).

**Phase 1 — `numpy_ref` field-grid route.**

- *Builds:* the contract changes of §9, which are `CrystalRoute`, its tables, the mask and
  the gauge and labelling rule, the dense operator on the line and Cartesian kinds in the
  kernel's convention, the backends' conditions that identify a free geometry (C6) and the
  plane-wave grid (C8); the plane-wave, line and Cartesian geometries; launch,
  frame and output; the statistics, absorbers and monitor of §6.5 and §6.6; the
  phase-matching helper; refusal by name on native, including `backend="auto"`, which
  resolves to it.
- *Also builds, from the Phase 0 findings:* the estimate of the omitted feedback, the
  longitudinal part and the backward-harmonic cascade, as an equivalent nonlinear index
  (§4.6, §5.6); in the phase-matching helper,
  $\partial^2\Delta k/\partial\theta^2$ at each zero, polarisation-following labels with
  the same naming for the launch and the frame, and the crystal length as an argument
  from which the tangential tolerance is derived (§5.4, §6.3); the constructor
  `CrystalMedium.uniaxial` (§5.2); and the anchor's refusal restricted to the components
  up to the deciding one (§6.3, part 3).
- *Measures:* the forward-approximation bounds (Q3), the weak-band controller measurement
  (Q9) and the step counts (§6.8). All three need the propagator.
- *Tests:* "the tensor, mode, identity, mask, walk-off, SHG, SFG, focused-SHG, depletion,
  OPA, cascading, mixed-process, energy, gauge, geometry, round-trip, frame and statistics
  rows of §7". In the order of §7 these are read as V-A1 to V-A4, V-M1, V-M5, V-M6, V-L1,
  V-L3, V-L4, V-N1 to V-N7, V-E1, V-E5, V-E6, V-G1, V-G4 and V-G5. V-N9 (longitudinal
  feedback) is added, because §4.6 has Phase 1 compare the route with the Phase 0 bound.
  V-E2 and V-E3 are added, because they are the only tests of `absorbed_energy` (§6.6).
  This was taken forward on 2026-12-11 by Chris Brahms, the contributor revising this
  SEP, as decided for this build, to be re-worked if required; the maintainers'
  confirmation is still to come.
- *Documents:* the manual page and the SHG tutorial.

**Phase 2 — `numpy_ref` envelope grid and isotropic Kerr.**

- *Builds:* Phase 2 is built in two parts. The first builds the isotropic Kerr term on
  field grids, with V-K1, V-K2 on a field grid, V-K4, and V-E5 and V-M6 with the Kerr
  term. The second builds the envelope products, the projection, the carrier lattice and
  the carrier-mixing frame, and the Kerr term on envelope grids, with V-K3, V-P1 and V-K2
  on an envelope grid.
- *Tests:* field/envelope parity in complex spectra, conversion and back-conversion
  (V-P1); the Kerr tests V-K1 to V-K4, including the octave-spanning one.

**Phase 3 — native, CPU and device builds.**

- *Builds:* the same route and passes on native, for CPU and for the device builds (CUDA,
  HIP), with kernels written to the native device rules from the start and
  compile-checked in CI (§6.9); the memory ledger, with the memory check at construction
  extended to native and to device memory. Native builds the route on field grids only:
  envelope grids on native are deferred beyond this proposal and tracked in an issue,
  and native refuses an envelope grid on the crystal route by name. A device build
  refuses the crystal route by name until V-P2 has passed on a device.
- *Measures:* benchmarks on ten steps; where the memory limit falls for large Cartesian
  runs, and the tables' share of held memory (Q8).
- *Tests:* the backend parity matrix (V-P2) on CPU; on a device, in a qualification run
  made on a cluster and recorded in Part II.
- These were taken forward on 2026-12-13 by Chris Brahms, the contributor revising this
  SEP, as decided for this build, to be re-worked if required; the maintainers'
  confirmation is still to come.

**Phase 4 — Closure.**

- *Documents:* the gallery worked example, the Luna differences and the remaining manual
  updates.
- *Closes:* open questions are moved to issues, and the status becomes Final.

**Tests whose phase is to be confirmed.** The proposal does not yet settle the following.

1. *No phase.* Eight tests match no group word: V-A5, V-M2, V-M3, V-M4, V-L2, V-N8, V-E4
   and V-G3. V-M2, V-M4 and the first part of V-M3 run on the physics module
   and may fall under Phase 0's "with their tests". A plural group word of Phase 1 could
   cover V-M2 ("mode") and V-N8 ("SFG"). V-E2 and V-E3, formerly in this list, are
   adopted in Phase 1 (2026-12-11, above).
2. *A reading of a group word* (asterisk in §7). V-A1 to V-A4 are read as the "tensor"
   rows of Phase 1 and the tests of "tensor handling" in Phase 0. V-G2 and V-G6 are read
   as Phase 0 only. V-N9 is placed in Phase 1 from §4.6, not from a group word. V-K4 is
   read as a Kerr row of Phase 2, though "cascading" in Phase 1 could cover it.
3. *More than one phase.* V-A1 to V-A4, V-M1, V-M5 and V-G1 are named in Phases 0 and 1;
   V-M6 in Phases 0, 1 and 2; V-E5 in Phases 1 and 2; and V-K2 in Phases 0 and 2. The
   proposal does not say whether such a test runs more than once or which phase owns it,
   except for three. Phase 0 owns V-K2's identities; Phase 2 owns V-K2 in a run, on field
   grids in its first part and on envelope grids in its second. V-E5 and V-M6 without
   the Kerr term are Phase 1's (V-M6 also Phase 0's), and with it Phase 2's, in its
   first part.
4. *Order.* V-G1 and V-G2 are in Phase 0 but read saved files or laboratory output, which
   Phase 1 builds. The phase-matching helper is built in Phase 0 and listed again in
   Phase 1.

### 12. Open questions

Q1, Q2, Q5 and Q6 are for the maintainers, at or before acceptance. For Q3, Q4, Q8 and Q9
the proposal names a phase and does not say who decides.

**Q1 — Plane waves; at acceptance.** Which grid carries the plane-wave case? The proposal
is a separate, small plane-wave grid class at $\mathbf q=0$, admitted on the crystal route
only, not a one-column line geometry. It reports fluence (J/m²), with the measure recorded
in the output, so that no box area becomes a pulse energy. It has no transverse ramp,
node collar or edge monitor. It is a grid and contract change listed in §9 and built
first in Phase 1. To confirm at acceptance.

Superseded recommendation of Chris Brahms, the contributor revising this SEP
(2026-12-10): the one-column grid.

Decision of Chris Brahms (2026-12-11), taken forward as decided for this build, to be
re-worked if required: the separate plane-wave grid, which reverses the recommendation of
2026-12-10. An examination of the code for Phase 1 found that a one-column line grid is
refused in four places, that its single coordinate is not zero, that the transverse ramp
divides zero by zero on it, and that about ten diagnostics take the spacing of the first
two columns. A separate grid keeps these special cases out of the shared line-grid code
(§6.4, item 7). The maintainers' confirmation is still to come.

**Q2 — Non-symmetric tensors; before acceptance, maintainers' decision.** Is a tensor that
is not fully symmetric refused unless the user asks for its symmetric part (recommended),
or is the non-conservative tensor admitted as given? The latter breaks energy conservation
in lossless runs and the energy identity of §4.4.

Recommendation of Chris Brahms, the contributor revising this SEP (2026-12-10):
keep the refusal. The maintainers' decision is still to come.

On 2026-12-11 Chris Brahms took this recommendation forward as decided for this build, to
be re-worked if required. The maintainers' confirmation is still to come.

**Q3 — Forward accuracy; Phase 1.** What bounds on angle, intensity and branch separation
make the omitted backward and longitudinal feedback negligible? The proposal is admission
limits (the mask's margins, §4.5) measured against the Maxwell slab reference of Phase 0,
not promised in advance. For tensors whose driven $P_z$ projects away (§4.6), the
longitudinal feedback can be the whole weak nonlinear phase.

Answered in part (2026-12-11), for the longitudinal feedback: it stays a stated
limitation. Phase 0 measured it as a local rate proportional to $\gamma^2IL$:
1.9–2.5e-5 rad/mm for the $\chi^{(2)}_{zxx}$-only case, and a median of 5.4e-6 and at
most 3.0e-5 rad/mm over 300 random Kleinman tensors in one uniaxial geometry, at
$\chi^{(2)}=1$ pm/V and 10 GW/cm² inside the crystal, with no real crystal tensor
(§4.6). The manual quotes the absolute rate. From Phase 1, construction reports a
closed-form estimate of the omitted term for the actual tensor and orientation (§5.6).
Including the feedback is the follow-up
[#1008](https://github.com/LupoLab/solprop/issues/1008). The slab reference includes the
field driven by the rectified (zero-frequency) part of $P_z$ only on request, and only at
$\mathbf q=0$ (§7). Still open, for Phase 1: the admission limits for the backward
feedback, that is, the mask's margins.

**Q4 — Carrier lattice and transverse support.** There are two parts.

- Phase 0: what is the error of an incommensurate carrier on the existing envelope route?
  Answered (2026-12-11). Moving $\omega_0$ onto the lattice costs an error of order $r$,
  the relative edge field, without a collar or absorber; with the default collar and
  absorber the part that depends on the carrier fell below 4e-8 of the band's peak, for
  one weakly nonlinear pulse. The envelope route therefore requires a grid with a collar:
  construction moves $\omega_0$ there and refuses an envelope grid without one, and the
  frame's reference stays the physical carrier (§4.9, §5.5). The jump at the wrap is of
  order $r^2$ for a quadratic term and $r^3$ for the third-harmonic carrier term; this
  is derived. Phase 2 measured the $r^2$ case for χ⁽²⁾, in one case (Part II, *Envelope
  grids*, *Measurements*): off the lattice, without collar or absorber, the carrier's
  jump adds about $(0.024\text{–}0.043)\,|1-e^{2\pi i\delta}|\,r^2$ of the state's norm,
  with $\delta$ the carrier's offset from the lattice in bins; with the collar and
  absorber its part is not resolved. The Kerr term's $r^3$ case is not measured; Phase 0
  could not resolve it either.
- Phase 1: transverse product padding, or admission with a measured margin (§6.7)?
  Taken forward on 2026-12-11 by Chris Brahms, the contributor revising this SEP, as
  decided for this build, to be re-worked if required: no transverse padding. The
  populated band is admitted with a margin, a launch with content beyond it is refused,
  and a reading reports the share of the branch energy that leaves it during the run. The
  margin's value is set from the Phase 1 measurements (Appendix E), with $2k_{\max}/3$
  (quadratic) and $k_{\max}/2$ (cubic) as the limits of exact dealiasing (§6.7); the
  cubic limit is strict and applies on every kind, the plane wave included, and it
  bounds the launch and the reading, not the run (§6.7). The maintainers' confirmation
  is still to come.

**Q5 — Other responses; before acceptance, maintainers' confirmation.** The proposal
admits one isotropic intrinsic Kerr term on the three-component field, as a labelled
approximation (§4.10), and refuses every other response. The maintainers have still to
confirm that it is wanted in the core, and that anisotropic crystal Kerr remains a
follow-up (#277).

Recommendation of Chris Brahms, the contributor revising this SEP (2026-12-10):
keep the isotropic Kerr term. The maintainers' confirmation is still to come.

On 2026-12-11 Chris Brahms took this recommendation forward as decided for this build, to
be re-worked if required. The maintainers' confirmation is still to come.

**Q6 — Noise; before acceptance, maintainers' decision.** Is noise refused on the crystal
route? The proposal is to refuse it (recommended). Input shot noise in a crystal is the
subject of the OPG follow-up (#954).

Recommendation of Chris Brahms, the contributor revising this SEP (2026-12-10):
refuse noise. The maintainers' decision is still to come.

On 2026-12-11 Chris Brahms took this recommendation forward as decided for this build, to
be re-worked if required. The maintainers' confirmation is still to come.

**Q7 — Seam shape. Resolved.** A new route variant, `CrystalRoute`, not a component on
`SpatialRoute`, because the latter's mandatory `FluxPlan` and separable operator do not
describe a crystal (§6.5, §9).

**Q8 — Table storage; Phase 3.** How are the tables stored for large Cartesian runs? The
proposal is dense real tables for the sizes that the memory ledger admits. Phases 1 and 2
use them as they are. In Phase 3 there are three options for large Cartesian runs:

- compression of the tables;
- tiled recomputation of the tables;
- a refusal by the ledger.

For the first two, the proposal requires "errors bounded in $L\,\delta k_z$, source and
flux, never by relative index error alone", where $\delta k_z$ is the error in a root. The
products are already chunked by the free-space pattern (§6.8).

Decision for Phase 3, taken forward on 2026-12-13 by Chris Brahms, the contributor
revising this SEP, as decided for this build, to be re-worked if required: dense tables,
with a run that does not fit refused by the memory check at construction, extended to
native and to device memory. Compression and tiled recomputation are not built, and go to
an issue if a use case needs them. Phase 3 measures where the limit falls and the tables'
share of held memory. The reason is in the table of §6.8: the tables are about a tenth of
held memory, behind the stepper's registers and the dense operator, so compressing them
would not move the limit much. The maintainers' confirmation is still to come.

**Q9 — Weak-band error control; Phase 1.** Is the global norm, or the provisional weighted
norm, adequate for small conversion and for the mismatched products (§6.8)? Phase 1
measures the weak-band error (§7). A broader controller change needs its own agreement.

Answered for Phase 2 without a controller change: `band_weights` gives per-band weights
for the norm. A weight $w$ on a band whose share of the squared error estimate is $f$ acts
as a tolerance of rtol$/\sqrt{1-f+f/w^2}$: rtol × $w$ when the band carries nearly all of
the estimate. There is one step size for all bins, so weights state the tolerance on a
band but save no steps against the equivalent rtol, and cannot separate two branches at
one frequency.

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
19. D. A. Roberts, "Simplified characterization of uniaxial and biaxial nonlinear optical
    crystals: a plea for standardization of nomenclature and conventions," *IEEE J.
    Quantum Electron.* **28**, 2057 (1992).
    [doi:10.1109/3.159516](https://doi.org/10.1109/3.159516).
20. V. G. Dmitriev, G. G. Gurzadyan and D. N. Nikogosyan, *Handbook of Nonlinear Optical
    Crystals* (Springer, 1999).
    [doi:10.1007/978-3-540-46793-9](https://doi.org/10.1007/978-3-540-46793-9).

References 13–17 are validation and data sources for later material records and
examples; this proposal transcribes none of their numbers.

### Appendix A — Focused-beam reference solutions

This appendix gives two closed-form references for second-harmonic generation by a
focused Gaussian beam: one without walk-off (A.1 and A.2) and one with walk-off (A.3). They
are not part of the model. They serve the two test rows *Focused SHG* and *Focused SHG
with walk-off* of §7. Sections A.2 and A.4 say how far a crystal meets their assumptions.
Section A.5 derives the leading non-paraxial correction to the harmonic energy in the
plane-wave limit.

The notation is that of §4.11: wave 1 is the fundamental and wave 2 the harmonic,
$\omega_2=2\omega_1$, $k_r=n_r\omega_r/c$, and $\Delta k=k_2-2k_1$. In this appendix
$P_1$ and $P_2$ are beam powers, not polarisations, and $J$ is the focusing integral
defined below. The symbols of this appendix are:

| Symbol | Meaning | Units |
|---|---|---|
| $w_0$, $b$, $\zeta$ | Beam waist ($1/e$ radius of the field), confocal parameter $k_1w_0^2$, and $2z/b$ | m, m, dimensionless |
| $\mathcal A_1$, $\mathcal A_2(z)$ | On-axis amplitudes of the fundamental and the harmonic with the focusing factor removed | V/m |
| $J(z)$ | The focused second-harmonic integral | m |
| $P_1$, $P_2$, $P_1'$, $P_2'$ | Beam powers, and powers per width on a line | W, W/m |
| $h(\sigma,B,\xi)$ | Boyd and Kleinman's focusing function, with $\xi=L/b$, $B=\rho\sqrt{Lk_1}/2$ and $\sigma=-b\,\Delta k/2$ | dimensionless |
| $\delta_0$ | Beam divergence $2/(w_0k_1)$ | rad |

#### A.1 A focused Gaussian fundamental without walk-off

**The fundamental.** Take a Gaussian fundamental with its waist at $z=0$. Let $w_0$ be the
waist (the $1/e$ radius of the field), $b=k_1w_0^2$ the confocal parameter, and
$\zeta=2z/b$. With $r$ the transverse radius and $\mathcal A_1$ the on-axis amplitude at
the waist, the paraxial beam is

$$
A_1(r,z)=\frac{\mathcal A_1}{1+i\zeta}\,e^{-r^2/[w_0^2(1+i\zeta)]},
$$

**The harmonic.** In a medium where both waves diffract isotropically and without
walk-off, the undepleted paraxial harmonic is a Gaussian beam of the same $b$
[5, §2.10.3, eqs 2.10.10–2.10.11]:

$$
A_2(r,z)=\frac{\mathcal A_2(z)}{1+i\zeta}\,e^{-2r^2/[w_0^2(1+i\zeta)]},\qquad
\mathcal A_2(z)=i\frac{\omega_2d_{\rm eff}}{2n_2c}\,\mathcal A_1^2\,J(z),\qquad
J(z)=\int_{z_0}^{z}\frac{e^{-i\Delta kz'}}{1+2iz'/b}\,dz',
$$

with $z_0$ the entrance plane. This is Boyd's result converted to the amplitude convention
of §4.11 and to its sign of the mismatch, $\Delta k=k_2-2k_1$. Boyd's is $2k_1-k_2$.

The result can be derived in four steps.

1. The paraxial equation for the harmonic, with the SHG source of §4.11, is
   $\partial_zA_2-\tfrac{i}{2k_2}\nabla_\perp^2A_2=\tfrac{i\omega_2d_{\rm eff}}{2n_2c}A_1^2e^{-i\Delta kz}$.
2. The square of the fundamental is
   $A_1^2=\tfrac{\mathcal A_1^2}{(1+i\zeta)^2}e^{-2r^2/[w_0^2(1+i\zeta)]}$.
3. Try $A_2=\mathcal A_2(z)\,u(r,z)$ with
   $u=\tfrac{1}{1+i\zeta}e^{-2r^2/[w_0^2(1+i\zeta)]}$. The function $u$ is a freely
   diffracting Gaussian beam of waist $w_0/\sqrt2$ at the wavenumber $2k_1$. Its confocal
   parameter is $2k_1(w_0/\sqrt2)^2=b$. The solution takes $k_2=2k_1$ in the harmonic's
   diffraction, so that $u$ solves the free equation
   $\partial_zu=\tfrac{i}{2k_2}\nabla_\perp^2u$. This is an error of order $\Delta k/k_1$.
   The left side of step 1 then reduces to $\mathcal A_2'(z)\,u$.
4. By step 2 the right side is
   $\tfrac{i\omega_2d_{\rm eff}}{2n_2c}\mathcal A_1^2\,\tfrac{e^{-i\Delta kz}}{1+i\zeta}\,u$.
   Hence
   $\mathcal A_2'=\tfrac{i\omega_2d_{\rm eff}}{2n_2c}\mathcal A_1^2\,\tfrac{e^{-i\Delta kz}}{1+2iz/b}$,
   which integrates from $z_0$ to the expression above.

**Powers.** The powers of the two beams are
$P_1=\tfrac12n_1\varepsilon_0c|\mathcal A_1|^2\cdot\tfrac{\pi w_0^2}{2}$ and
$P_2=\tfrac12n_2\varepsilon_0c|\mathcal A_2|^2\cdot\tfrac{\pi w_0^2}{4}$, where the two
areas are the integrals of $e^{-2r^2/w_0^2}$ and $e^{-4r^2/w_0^2}$ over the plane.
Eliminating the amplitudes with $\omega_2=2\omega_1$ gives

$$
P_2=\frac{2\omega_1^2d_{\rm eff}^2}{\pi w_0^2\,n_1^2n_2\varepsilon_0c^3}\,P_1^2\,|J|^2 .
$$

**The line geometry.** On the line geometry, with one transverse coordinate $x$, the free
beam is $(1+i\zeta)^{-1/2}e^{-x^2/[w_0^2(1+i\zeta)]}$. The beam factors of the fundamental
and of the harmonic are therefore $(1+i\zeta)^{-1/2}$, the square of the fundamental
carries $(1+i\zeta)^{-1}$, and the same four steps give the integrand of $J$ as
$e^{-i\Delta kz'}(1+2iz'/b)^{-1/2}$. The beam widths are
$\int e^{-2x^2/w_0^2}dx=w_0\sqrt{\pi/2}$ and $\int e^{-4x^2/w_0^2}dx=w_0\sqrt\pi/2$. With
powers per width $P_1'$ and $P_2'$,
$P_2'=2\omega_1^2d_{\rm eff}^2P_1'^2|J|^2/(\sqrt\pi\,w_0n_1^2n_2\varepsilon_0c^3)$. Boyd
does not give this case. It is derived here by the same substitution.

**Why $J$ is a sharper check than the sinc² law.** Three properties make it so.

- *Plane-wave limit.* For $b\gg L$ it reduces to $|J|^2=L^2{\rm sinc}^2(\Delta kL/2)$
  [5, eq. 2.10.12], and $P_2$ to the plane-wave law integrated over the beam.
- *Asymmetry in the sign of the mismatch.* $J$ is not even in $\Delta k$. On the
  Cartesian geometry the driving polarisation carries the factor $(1+i\zeta)^{-2}$,
  whose phase is $-2\tan^{-1}\zeta$,
  while a free harmonic beam carries $-\tan^{-1}\zeta$. The Gouy phase of the driving
  polarisation is thus twice that of a free harmonic. The surplus, a total of $-\pi$
  through the focus, acts as an extra mismatch that only a negative $\Delta k$ (in the
  sign used here) can compensate, so conversion favours $\Delta k<0$. For a focus deep
  inside the medium, $J\to\pi b\,e^{b\Delta k/2}$ for $\Delta k<0$ and $J\to0$ for
  $\Delta k>0$ [5, eq. 2.10.13b, with Boyd's harmonic order set to 2]. These limits follow
  from a contour integral. The integrand factor
  $\tfrac{1}{1+2iz/b}=\tfrac{b/2i}{z-ib/2}$ has one pole, in the upper half plane. For
  $\Delta k<0$ the factor $e^{-i\Delta kz}$ decays there, and closing the contour gives
  $2\pi i\cdot\tfrac{b}{2i}\,e^{-i\Delta k(ib/2)}=\pi b\,e^{b\Delta k/2}$. For
  $\Delta k>0$ the contour closes in the lower half plane and encloses nothing. A sign
  error between the diffraction phase and the mismatch phase, which sinc² cannot show,
  reverses this asymmetry.
- *An optimum, on the Cartesian geometry.* With the waist at the centre of a crystal of
  length $L$, $|J|^2/(bL)$ has its maximum $h=1.0677$ at $\xi=L/b=2.838$, $\sigma=0.574$,
  that is $\Delta kL=-3.26$, the optimum of Boyd and Kleinman [18, eq. 2.32] as quoted in
  [5, eq. 2.10.14]. In the sign used here the optimum is at negative mismatch.
- *The line geometry.* The plane-wave limit is the same. The asymmetry holds in kind, and
  the optimum does not exist; the factors, limits and numbers of the two items above are
  for the Cartesian integrand and do not carry over. On the line the driving polarisation
  carries $(1+i\zeta)^{-1}$ and a free harmonic $(1+i\zeta)^{-1/2}$, so the surplus of
  Gouy phase is $-\pi/2$ through the focus, half the Cartesian one, and conversion again
  favours $\Delta k<0$. For a focus deep inside the medium,
  $J\to b\sqrt\pi\,e^{b\Delta k/2}/\sqrt{-b\Delta k/2}$ for $\Delta k<0$ and $J\to0$ for
  $\Delta k>0$: this is the Fourier transform of $(1+2iz/b)^{-1/2}$, whose singularity at
  $z=ib/2$ is a branch point in place of the pole. At zero mismatch, with the waist at
  the centre, $J=2b\,\operatorname{Im}\sqrt{1+iL/b}$, so
  $|J|^2/(bL)=2\,[\sqrt{1+(L/b)^2}-1]/(L/b)$: 1.416 at $L/b=2.84$, already above the
  Cartesian maximum, and rising towards 2. The maximum over $\Delta k$ also rises with
  $L/b$ without reaching a largest value: 1.70 at $L/b=2.84$ (at $\Delta kL=-1.59$),
  2.95 at $L/b=100$, and 3.01 in the limit (at $\Delta kL=-2.61$). Boyd and Kleinman do
  not give this case. The closed forms are derived here; the numbers are by quadrature.

**Two cautions for a test.** Both are stated for the Cartesian integrand; on the line
the integrand falls only as $1/\sqrt{z'}$ and at $\Delta k=0$ $J$ grows without bound
with $L/b$ (the item above), so the same conclusion holds more strongly. The
second-harmonic integrand falls only as $1/z'$, so a
finite crystal approaches the deep-focus limit slowly: $|J|$ is still 7% from it at
$L/b=10$ and $b\Delta k=-2$. And at $\Delta k=0$ the deep-focus value is $J\to\pi b/2$,
not zero, because the symmetric integral of $1/(1+4z^2/b^2)$ is $\pi b/2$. A test therefore
evaluates $J$ over the crystal's own length by quadrature (§7).

#### A.2 How far a crystal meets these assumptions

A crystal meets Boyd's assumptions only in part. In a uniaxial crystal with propagation
normal to the optic axis ($\theta=90°$), the process o + o → e has no walk-off. The
extraordinary wave's surface of wave normals is
$k_\parallel^2/n_o^2+k_\perp^2/n_e^2=\omega^2/c^2$, with $k_\parallel$ the component of
$\mathbf k$ along the optic axis and $k_\perp$ the component normal to it. (In this
subsection only, $\perp$ and $\parallel$ refer to the optic axis, not to $z$.) With the axis
in the transverse plane, write $q_\parallel$ for the transverse wavevector along the optic
axis and $q_\perp$ for the transverse wavevector normal to it. Then
$k_\parallel=q_\parallel$ and $k_\perp^2=q_\perp^2+k_z^2$, and the extraordinary wave obeys
$k_z^2=n_e^2\omega^2/c^2-q_\perp^2-(n_e^2/n_o^2)q_\parallel^2$. Its diffraction is
isotropic in the plane normal to the axis and scaled by $n_e^2/n_o^2$ along it.

Two consequences follow. The line geometry with its transverse axis normal to the optic
axis reproduces the line integral up to paraxial terms. The Cartesian geometry reproduces
$J$ up to a departure of order $n_e^2/n_o^2-1$ at the harmonic, which is small only for a
weakly birefringent medium.

#### A.3 Focused beams with walk-off

**The setting.** Under critical phase matching the extraordinary harmonic walks off at
the angle $\rho$ in the plane holding the optic axis. Boyd and Kleinman [18] treat this
case for o + o → e with the same Gaussian fundamental. In their treatment the harmonic
radiated from each slab travels along its ray as a Gaussian beam of the same $b$.

**The result.** In the notation used here their result [18, eqs 2.22–2.24] replaces
$|J|^2$ in the power formulas of A.1 by its average over a spread of mismatch set by the
walk-off,

$$
\langle|J|^2\rangle=\frac{2}{\sqrt\pi}\int_{-\infty}^{\infty}ds\,e^{-4s^2}\,
\bigl|J(\Delta k+4\rho s/w_0)\bigr|^2 ,
$$

with $J$ taken over the whole crystal.

**Why walk-off becomes a spread of mismatch.** The average can be derived in the
transverse wavevector domain, with $x$ the walk-off axis.

1. The transverse Fourier transform of the source $A_1^2$ of A.1, step 2, is proportional
   to $\tfrac{1}{1+i\zeta}\,e^{-q^2w_0^2(1+i\zeta)/8}$, with $q=|\mathbf q|$. The factor
   $e^{-iq^2w_0^2\zeta/8}$ equals $e^{-iq^2z/(2k_2)}$ when $k_2=2k_1$. It is the free
   diffraction phase of a harmonic component at $\mathbf q$.
2. Without walk-off, a harmonic component at $\mathbf q$ propagates freely with the same
   phase $e^{-iq^2z/(2k_2)}$. In the frame of free harmonic propagation the source at
   $\mathbf q$ is therefore proportional to $e^{-q^2w_0^2/8}\,e^{-i\Delta kz}/(1+2iz/b)$,
   and its integral over the crystal is $e^{-q^2w_0^2/8}J(\Delta k)$.
3. Walk-off at the angle $\rho$ adds a term linear in $q_x$ to the harmonic's axial
   wavenumber, $k_z^{(2)}\to k_z^{(2)}-\rho q_x$ (§4.7). The mismatch seen by the component at
   $\mathbf q$ becomes $\Delta k-\rho q_x$, and the harmonic amplitude at $\mathbf q$ is
   proportional to $e^{-q^2w_0^2/8}J(\Delta k-\rho q_x)$. This step assumes that the
   harmonic's diffraction is otherwise that of the isotropic medium.
4. The harmonic power is the integral over $\mathbf q$ of the squared modulus, that is, of
   $e^{-q^2w_0^2/4}\,|J(\Delta k-\rho q_x)|^2$. The integral over $q_y$ is a common factor.
5. Substituting $q_x=-4s/w_0$ gives the weight $e^{-4s^2}$ and the argument
   $\Delta k+4\rho s/w_0$. The factor $2/\sqrt\pi$ normalises the weight, since
   $\int e^{-4s^2}ds=\sqrt\pi/2$. The sign of $\rho$ drops out because the weight is even.

**The function $h$.** For a waist at the centre of the crystal the average is
$\langle|J|^2\rangle=bL\,h(\sigma,B,\xi)$, with their function [18, eqs 2.23, 2.25, 2.28]

$$
h(\sigma,B,\xi)=\frac1{4\xi}\int_{-\xi}^{\xi}\!\!\int_{-\xi}^{\xi}d\tau\,d\tau'\,
\frac{e^{i\sigma(\tau-\tau')-(B^2/\xi)(\tau-\tau')^2}}{(1+i\tau)(1-i\tau')},\qquad
\xi=\frac Lb,\quad B=\frac{\rho\sqrt{Lk_1}}2,\quad \sigma=-\frac{b\,\Delta k}2 ,
$$

so that $P_2=2\omega_1^2d_{\rm eff}^2k_1L\,h\,P_1^2/(\pi n_1^2n_2\varepsilon_0c^3)$. This
follows from the average in three steps. With $\tau=2z/b$,
$J(\Delta k')=\tfrac b2\int_{-\xi}^{\xi}\tfrac{e^{-i\Delta k'b\tau/2}}{1+i\tau}\,d\tau$.
Writing $|J|^2$ as a double integral over $\tau$ and $\tau'$ and inserting
$\Delta k'=\Delta k+4\rho s/w_0$, the dependence on $s$ is
$e^{-i(2\rho b/w_0)(\tau-\tau')s}$. The Gaussian integral
$\tfrac{2}{\sqrt\pi}\int e^{-4s^2}e^{-i\eta s}\,ds=e^{-\eta^2/16}$ then gives the factor
$\exp[-\rho^2b^2(\tau-\tau')^2/(4w_0^2)]$. With $b=k_1w_0^2$ the exponent is
$-\tfrac14\rho^2k_1b\,(\tau-\tau')^2=-(B^2/\xi)(\tau-\tau')^2$. The prefactor is
$b^2/4=bL/(4\xi)$, and in $P_2$ the ratio $bL/w_0^2$ equals $k_1L$.

Their mismatch is $2k_1-k_2$, hence the sign in $\sigma$. Their prefactor [18, eq. 2.20]
is in Gaussian units and is converted here to SI. The result is even in $\rho$ and holds
for positive uniaxial crystals too [18, Appendix 1].

**Properties that a test can use.**

- At $B=0$, $h=|J|^2/(bL)$, with the maximum $h=1.0677$ at $\xi=2.838$, $\sigma=0.574$,
  that is $\Delta kL=-3.26$ [18, eq. 2.32].
- For large walk-off, $h$ optimised over $\sigma$ tends to
  $\sqrt\pi\,\tan^{-1}\xi/(2B\sqrt\xi)$ for $4B^2>\xi>6/B^2$ [18, eq. 2.61]. The maximum
  of this form is $0.712/B$ at $\xi=1.392$. Reference [18] prints $0.714/B$
  [18, eq. 2.62]. At $\sigma=0$ the form holds with a remainder
  $-\lvert f(\xi)\rvert^2/(4B^2)+O(B^{-3})$, with $f$ the focusing factor of the
  integrand (next item): $\lvert f(\xi)\rvert^2=(1+\xi^2)^{-1}$ here, and
  $(1+\xi^2)^{-1/2}$ for the line's form.
- On the line geometry with its transverse axis in the walk-off plane, the same average
  applies to the line integrand of A.1. Boyd and Kleinman do not give this case. It is
  derived here by the five steps above, which hold unchanged with $(1+2iz/b)^{-1/2}$ in
  $J$. The numbers of the two items above are for the Cartesian integrand and do not
  carry over. For large walk-off the line average tends to
  $\sqrt\pi\,\sinh^{-1}\xi/(2B\sqrt\xi)$, which is 30% above the Cartesian form at
  $\xi=2$ and has its maximum $0.931/B$ at $\xi=3.32$. The reason is that the
  large-walk-off limit is $\sqrt\pi/(4B\sqrt\xi)$ times
  $\int_{-\xi}^{\xi}|f(\tau)|^2d\tau$, where $f$ is the focusing factor of the integrand:
  $2\tan^{-1}\xi$ for $|1+i\tau|^{-2}$ and $2\sinh^{-1}\xi$ for $|1+i\tau|^{-1}$.
- The maximum of $h$ over $\sigma$ is flat, so the optimum $\sigma$ that
  [18, Appendix 4] quotes at $B=2$, $\xi=1.7$ does not matter to a test of $h$ at a
  stated $\sigma$.

#### A.4 How far a crystal meets the walk-off assumptions

Like Boyd's, this result takes the harmonic's diffraction as isotropic with the
fundamental's $b$, and the walk-off as a constant small angle. A crystal's extraordinary
wave diffracts anisotropically in the walk-off plane by an amount of the order of its
birefringence. The comparison therefore again needs a weakly birefringent medium. A value
of $B$ of order one is still reached there. The reason is that
$B=(\rho/\delta_0)\sqrt\xi$, with $\delta_0=2/(w_0k_1)$ the beam's divergence, which
follows from $\sqrt\xi=\sqrt{L/b}=\sqrt{L/k_1}/w_0$. A wide waist makes $\delta_0$ as small
as $\rho$.

#### A.5 The leading non-paraxial correction in the plane-wave limit

The references of A.1 and A.3 are paraxial. For the set-up of V-N2 the first correction
to the harmonic energy can be derived in the limit $\xi=L/b\to0$, where every phase
factor of the integrand is one. In this subsection $\mathbf q$ is the fundamental's
transverse wavevector and $\mathbf Q$ the harmonic's, $R$ is the ratio of step 1 and $M$
the coupling ratio defined there, not the rotation and the mask of §4.

**Assumptions.** Propagation along $z$; the optic axis $\mathbf c$ along $y$; an ordinary
pair driving an extraordinary harmonic; a tensor that drives the polarisation along the
optic axis only, $P_c=2\varepsilon_0d_{31}(E_a^2+E_b^2)$ with $a$ and $b$ the two axes
normal to $\mathbf c$ ($d_{31}=d_{32}$); a Gaussian launch in equal-flux amplitudes,
$a(\mathbf q)\propto e^{-|\mathbf q|^2w_0^2/4}$; $k_2=2k_1$; weak birefringence, so that
the harmonic's polarisation and flux at $\mathbf Q\ne0$ are those of an isotropic medium,
with an error of relative order $(n_e-n_o)/n$ in the correction.

**Step 1, the energy.** Every plane wave is normalised to the same flux along $z$, so
the energy is $\sum|A|^2$, and a wave's amplitude grows as
$dA_2(\mathbf Q)/dz\propto\mathbf e_2(\mathbf Q)^*\!\cdot\mathbf P(\mathbf Q)$ with no
further factor that depends on $\mathbf Q$ (§4.4, *Equal-flux normalisation*). With
$\mathbf q'=\mathbf Q-\mathbf q$, the ratio of the harmonic energy to its paraxial value
is

$$
R=\frac{\sum_{\mathbf Q}\bigl|\int d\mathbf q\,a(\mathbf q)a(\mathbf q')M\bigr|^2}
{\sum_{\mathbf Q}\bigl|\int d\mathbf q\,a(\mathbf q)a(\mathbf q')\bigr|^2},\qquad
M=\frac{\mathbf e_2(\mathbf Q)^*\!\cdot d:{\mathbf e_1(\mathbf q)\mathbf e_1(\mathbf q')}}
{\mathbf e_2(0)^*\!\cdot d:{\mathbf e_1(0)\mathbf e_1(0)}}.
$$

**Step 2, the fields to second order.** The ordinary field is normal to $\mathbf k$ and
to $\mathbf c$, so it lies in the $x$–$z$ plane, along
$(1-q_x^2/2k_1^2,\,0,\,-q_x/k_1)$. Its flux along $z$ is
$\tfrac12n\varepsilon_0c|\mathbf E|^2k_z/k$, so equal flux gives
$|\mathbf e_1|^2=k/k_z=1+|\mathbf q|^2/2k_1^2$. The extraordinary field lies in the plane
of $\mathbf k$ and $\mathbf c$, normal to $\mathbf k$: its component along $\mathbf c$ is
$1-Q_y^2/2k_2^2$, times the flux factor $1+|\mathbf Q|^2/4k_2^2$.

**Step 3, the coupling.** Only $E_x$ and $E_z$ of the fundamental drive $P_c$, and only
the harmonic's component along $\mathbf c$ receives it. In units of $1/k_1^2$, with
$\mathbf p=(\mathbf q-\mathbf q')/2$:

| Source | Term of $M-1$ |
|---|---|
| The rotation of the two fundamental fields, $\mathbf e_1\!\cdot\mathbf e_1'$ | $-(q_x-q_x')^2/2=-2p_x^2$ |
| The fundamental's flux normalisation | $(\lvert\mathbf q\rvert^2+\lvert\mathbf q'\rvert^2)/4=\lvert\mathbf Q\rvert^2/8+\lvert\mathbf p\rvert^2/2$ |
| The harmonic's flux normalisation | $\lvert\mathbf Q\rvert^2/16$ |
| The harmonic field's tilt away from $\mathbf c$ | $-Q_y^2/8$ |

so $M-1=\bigl(\tfrac3{16}Q_x^2-\tfrac32p_x^2\bigr)+\bigl(\tfrac1{16}Q_y^2+\tfrac12p_y^2\bigr)$.

**Step 4, the averages.**
$a(\mathbf q)a(\mathbf q')=e^{-|\mathbf Q|^2w_0^2/8}e^{-|\mathbf p|^2w_0^2/2}$, so
$\langle p_i^2\rangle=1/w_0^2$ in the inner integral and $\langle Q_i^2\rangle=2/w_0^2$ in
the outer sum, and $R-1=2\langle M-1\rangle$:

- on the line, with $x$ alone, $R-1=2(\tfrac38-\tfrac32)/(k_1w_0)^2=-\tfrac94/(k_1w_0)^2$;
- on Cartesian, the $y$ terms add $2(\tfrac18+\tfrac12)=\tfrac54$, and
  $R-1=-1/(k_1w_0)^2$.

The last row of the table exists only for $Q_y\ne0$ and so never appears on the line.

**Check.** The exact sums, without the expansion, give $-2.2518$, $-2.2504$ and $-2.2501$
on the line at $k_1w_0=40$, 80 and 160, and $-1.003$ and $-1.0007$ on Cartesian at 40 and
80, in units of $1/(k_1w_0)^2$. The overlap with the solver's own branch fields
($n_o=1.5$, $n_e=1.5005$) gives $-2.252$, $-2.251$, $-1.003$ and $-1.001$ (Part II,
*Findings*, focused SHG).

**Limit of validity.** The derivation holds for $\xi\to0$. The remainder that depends on
$\xi$ ($-2.575/(k_1w_0)^2$ at $\xi=1$ on the line) is measured, not derived.

### Appendix B — Code terms and existing facilities

#### B.1 Glossary

These are solprop's terms that are first needed in §5 or later. The terms needed from the
start are in §3.1. The design pages named are those of §3.1, with
[backends.md](../backends.md) and [stepper.md](../stepper.md).

*Layers and the contract*

| Term | Meaning |
|---|---|
| host | The Python side: translation, the run driver and the output layer, as opposed to a backend's kernels. |
| leaf | A frozen dataclass of arrays nested inside the kernel contract, for example the separable operator or this proposal's `CrystalTables`. |
| admission, refused by name | Admission is the validation at construction that accepts a problem or refuses it. A refusal "by name" raises an error that names the unsupported thing. Nothing falls back silently. |
| memory ledger | A backend's account of every buffer in bytes (backends.md §8), used to admit or refuse a run by its size. |
| node | One transverse grid point in real space. A node chunk is a block of nodes processed together. |
| `FluxPlan`, admittance | The energy measure of a spatial route (SEP 34, "Medium flux for free-space propagation"). It weights each sample by a scalar admittance built from the separable operator. |
| true-power amplitude | An amplitude whose squared modulus, with the common $\varepsilon_0c/2$ measure, is the true power or energy (ADR-030, "Amplitudes are true-power amplitudes on every route"). |

*Absorbers, guards and stepping*

| Term | Meaning |
|---|---|
| spectral collar | An absorbing rate at the edges of the frequency band, a power rate in 1/m per frequency bin (`spectral_rate`). |
| transverse safety ramp | An absorbing rate at large transverse wavevector, a power rate in 1/m per transverse column (`kperp_rate`). |
| node collar | An absorbing layer at the edge of the transverse window, applied in real space as a power rate per node (`absorber_rate`; SEP 40, "Transverse absorbing boundaries for free-space propagation"). |
| temporal absorber | An absorber at the edges of the time window. It has two schemes, one applied inside each stage and one applied as a split step (the split temporal collar, `split_crossing`). |
| evanescent attenuation cap | The finite decay rate given to samples that have no propagating wave (`evanescent_rate`). |
| boundary monitor | The guard that reads the energy in the edge cells of the time and transverse windows and warns when light reaches them. |
| march, step, stage | The march is the stepping loop of a run. A step advances the state by $\Delta z$. A Runge–Kutta step has several stages, each with one evaluation of the nonlinear term (stepper.md). |
| interaction picture | The form of the equation that the steppers integrate, with the linear operator removed by its exponential (stepper.md §1). |
| accepted plane | The state after an accepted adaptive step. |
| dense observation | The observation of a save plane that the march steps across, by interpolation within the accepted step and not by landing on the plane (ADR-036, "Dense observation for the low-call Adams march", superseded by ADR-039). |

*Process*

| Term | Meaning |
|---|---|
| SEP, ADR | A solprop enhancement proposal (this document is SEP 8), and an architecture decision record in decisions.md. |
| Phase 0 to Phase 4 | The implementation phases of this proposal (§11). Phase 0 is the mathematical qualification that needs no crystal route. |
| slab reference | The independent one-dimensional Maxwell slab solution of §7, built in Phase 0, against which the forward model is bounded. |
| test row | A row of one of the verification tables of §7, cited by its name in italics or by its identifier (for example V-M1). |
| witness | A stored run of another code, compared with solprop as a consistency check and not treated as the truth (`AGENTS.md`, testing standards). |
| gallery | The worked examples of the manual, the only place where full-length problems run. |

#### B.2 Existing facilities that change

The table lists each existing facility that has to change (§3.2), as it stood at commit
`750ab2ff`.

| Existing facility | Today | What a crystal needs |
|---|---|---|
| `grid.FreeGrid`, `grid.LineGrid` | One or two transverse FFT axes; a line is per unit width | Admission of a crystal; a plane-wave case (§5, Q1) |
| `translate.spatial.SeparableOperator` | A frequency-only $k^2$ and a transverse $\lvert\mathbf q\rvert^2$, with every coefficient shared by the two polarisation components of the state. No array of size `n_modes*n_omega` | A different $k_z$ for each of two branches at each sample $(\omega,\mathbf q)$ |
| `LinearOperator` (`kernel-contract.md` §3) | The free and slab geometries **require** the separable representation (`translate/problem.py`, "propagation requires a constant separable operator"). On a spatial route only the radial kind carries a dense constant $D$ (`phi_constant`), with its own exponent bounds (`radial_rate_bounds`) and the transverse safety ramp (Appendix B.1) folded into it | A dense constant $D$ in the branch basis on the line and Cartesian kinds (§6.2, §6.4) |
| `SpatialRoute.flux` (`translate/routes.py`) | A mandatory `FluxPlan` whose `base` is a `SeparableOperator`. Every spatial statistic weights transverse columns by its scalar admittance or synthesises fields with it | A crystal measure; each statistic, absorber and monitor redefined or refused (§6.5) |
| `spatial.SpatialMedium` | A scalar index (gas, glass, constant, mixture) | A principal-axis permittivity, an orientation and a χ⁽²⁾ tensor |
| `physdata` optmat adapters | Uniaxial crystals one ray at a time (`axis="o"` or `"e"`) | The two or three principal-axis models together |
| `nonlinear.responses.ResponseTraits`, `translate.responses.CompiledResponses` | Scalar, vector-isotropic and tensor (Raman) responses on two transverse components; no quadratic response | A quadratic contraction on three physical components |
| General-modal E/H tables (`Transform.modal_tables`) | Three physical components with `n_pol = 1` | The precedent for three components alongside a state with two entries per sample |
| `SpatialFlux` and `translate.flux` (SEP 34) | The scalar transverse-electric (TE) admittance $\varepsilon_0c^2k_z/\omega$ on each component, "not the full TE/TM Maxwell metric" (TM: transverse-magnetic) | The crystal's E × H flux |
| Envelope grids | The frequency axis is $\omega=\omega_0+\Omega$, with $\omega_0$ the carrier and $\Omega$ the offset. The frame used with third-harmonic generation (THG) subtracts only $\beta_1\omega$ from the axial wavenumber, with $\beta_1$ a group delay per length. A carrier factor $e^{2i\omega_0t}$ is present when a harmonic is compiled | A carrier-mixing frame for χ⁽²⁾ (§4.8), and a carrier commensurate with the window (§4.9) |
| Active band (`grid.py`, `active_mask`) | $\omega>\omega_{\min}/2$ and below the window's apodised edge | The low-frequency difference-frequency source below it is not generated; energy is still conserved (§4.5) |

### Appendix C — Kerr products on an envelope grid

This appendix gives the detail behind two statements of §4.10: which products the cubic
contains on an envelope grid, and why the third-harmonic product cannot be dropped alone.

#### C.1 The six products

With $\mathbf E=(\boldsymbol{\mathcal E}+\boldsymbol{\mathcal E}^*)/2$ the cubic expands
into six products:

$$
(\mathbf E\cdot\mathbf E)\mathbf E=\tfrac18\big[
(\boldsymbol{\mathcal E}\cdot\boldsymbol{\mathcal E})\boldsymbol{\mathcal E}
+(\boldsymbol{\mathcal E}\cdot\boldsymbol{\mathcal E})\boldsymbol{\mathcal E}^*
+2(\boldsymbol{\mathcal E}\cdot\boldsymbol{\mathcal E}^*)\boldsymbol{\mathcal E}
+(\boldsymbol{\mathcal E}^*\cdot\boldsymbol{\mathcal E}^*)\boldsymbol{\mathcal E}
+2(\boldsymbol{\mathcal E}\cdot\boldsymbol{\mathcal E}^*)\boldsymbol{\mathcal E}^*
+(\boldsymbol{\mathcal E}^*\cdot\boldsymbol{\mathcal E}^*)\boldsymbol{\mathcal E}^*\big].
$$

They fall into four groups by their carrier:

- at $+3\omega_0$: $(\boldsymbol{\mathcal E}\cdot\boldsymbol{\mathcal E})\boldsymbol{\mathcal E}$,
  the third-harmonic product;
- at $+\omega_0$: $(\boldsymbol{\mathcal E}\cdot\boldsymbol{\mathcal E})\boldsymbol{\mathcal E}^*$
  and $2(\boldsymbol{\mathcal E}\cdot\boldsymbol{\mathcal E}^*)\boldsymbol{\mathcal E}$;
- at $-\omega_0$: $(\boldsymbol{\mathcal E}^*\cdot\boldsymbol{\mathcal E}^*)\boldsymbol{\mathcal E}$
  and $2(\boldsymbol{\mathcal E}\cdot\boldsymbol{\mathcal E}^*)\boldsymbol{\mathcal E}^*$,
  the conjugates of the second group, each with two conjugated factors;
- at $-3\omega_0$: $(\boldsymbol{\mathcal E}^*\cdot\boldsymbol{\mathcal E}^*)\boldsymbol{\mathcal E}^*$,
  the conjugate of the first.

A product with two conjugated factors contains the frequencies
$\omega_c-\omega_a-\omega_b$ (§4.10). For a narrow band these are all negative. On this
route they reach positive frequencies, so the products of the third group are kept under
the projection. The last product has only negative frequencies and is dropped. In envelope
variables, with $\boldsymbol{\mathcal P}^{(3)}=2\Pi_+\mathbf P^{(3)}$,

$$
\mathbf P_A^{(3)}=\tfrac14\varepsilon_0\chi^{(3)}\Big[(\mathbf A\cdot\mathbf A)\mathbf A\,e^{-2i\omega_0t}
+(\mathbf A\cdot\mathbf A)\mathbf A^*+2(\mathbf A\cdot\mathbf A^*)\mathbf A
+\big((\mathbf A^*\cdot\mathbf A^*)\mathbf A+2(\mathbf A\cdot\mathbf A^*)\mathbf A^*\big)e^{+2i\omega_0t}\Big],
$$

under the projection that keeps $\omega_0+\Omega>0$.

#### C.2 The two-tone case

Take a scalar field
$E=\tfrac12(A_1e^{-i\omega t}+A_3e^{-3i\omega t}+{\rm c.c.})$ and the cubic $E^3$, in
scaled units in which $\varepsilon_0\chi^{(3)}=1$ and the fundamental frequency is
$\omega=1$. The phasors of the cubic at $\omega$ and $3\omega$ are

$$
p_1=\tfrac34|A_1|^2A_1+\tfrac32|A_3|^2A_1+\tfrac34A_3A_1^{*2},\qquad
p_3=\tfrac14A_1^3+\tfrac32|A_1|^2A_3+\tfrac34|A_3|^2A_3 .
$$

By the energy identity of §4.4, the rate of change of the energy is proportional to the
sum $\omega\,{\rm Im}(A_1^*p_1)+3\omega\,{\rm Im}(A_3^*p_3)$. The self-phase and cross-phase
terms are real and drop out. What remains is
$\tfrac34\omega\,{\rm Im}(A_3A_1^{*3})$ from the doubly conjugated term of $p_1$, and
$\tfrac34\omega\,{\rm Im}(A_3^*A_1^3)=-\tfrac34\omega\,{\rm Im}(A_3A_1^{*3})$ from the
third-harmonic product in $p_3$. They cancel, and the sum is zero. Dropping the
third-harmonic product alone leaves the first uncancelled. For $A_1=1$ and $A_3=i$, that
is, for the analytic field $e^{-it}+ie^{-3it}$, the sum is then $+3/4$. This is the
imbalance that the test row *Kerr pairing* (V-K2, §7) reproduces. It is the value of the
sum, not of the energy rate itself.

### Appendix D — Notation

The table lists the symbols that are used in more than one subsection of §4. The symbols
of §4.11 and of Appendix A are listed there. Symbols with more than one meaning are in
§4.0.

| Symbol | Meaning | Units | Defined in |
|---|---|---|---|
| $\omega$ | Angular frequency. Only $\omega>0$ is stored | rad/s | §4.0 |
| $\widetilde X(\omega)$ | Spectrum of $X(t)$ in the optics convention | as $X$, times s, for the continuous transform; a sampled spectrum carries the unit of $X$ (§4.4) | §4.0 |
| $\mathbf q=(k_x,k_y)$ | Physical transverse wavevector | rad/m | §4.0 |
| $\mathbf k^{(s)}$ | Stored transverse axis of the kernel, $-\mathbf q$ | rad/m | §4.0, §6.4 |
| $k_0$ | Vacuum wavenumber $\omega/c$ | rad/m | this table |
| $\mathbf E,\mathbf H,\mathbf D,\mathbf B$ | Electric field, magnetic field, displacement, magnetic flux density, in the laboratory frame | V/m, A/m, C/m², T | §4.1 |
| $\mathbf P$ | Nonlinear polarisation, $\mathbf P^{(2)}$ plus the optional $\mathbf P^{(3)}$ | C/m² | §4.1, §4.10 |
| $\boldsymbol\varepsilon$, $\varepsilon_{1,2,3}$ | Relative permittivity tensor and its principal values (squares of the principal indices) | dimensionless | §4.1 |
| $R$ | Proper rotation from the crystal's principal frame to the laboratory | dimensionless | §4.1 |
| $\chi^{(2)}_{ijk}$, $d_{ijk}$, $d$ | Quadratic susceptibility, $\chi^{(2)}=2d$, and the contracted 3×6 matrix | m/V | §4.1 |
| $V_3$, $V_4$ | Cubic and quartic energy densities of the conservative model | J/m³ | §4.1, §4.10 |
| $\psi$ | $(E_x,E_y,H_x,H_y)^T$ at one sample | V/m, A/m | §4.2 |
| $K$, $C$ | The 4×4 Berreman matrix and the 4×3 source coupling, $\partial_z\psi=iK\psi+iC\mathbf P$ | mixed | §4.2 |
| $G$ | The 4×4 matrix of the axial flux form, $\psi^\dagger G\psi=4S_z$ | dimensionless | §4.2 |
| $S_z$, $\mathbf S_\perp$ | Cycle-averaged axial and transverse Poynting flux | W/m² | §4.2, §4.7 |
| $k_{z,j}$ | Axial wavenumber (root) of forward branch $j$ | rad/m | §4.2 |
| $v_j$ | Eigenvector of $K$ for branch $j$, $(e_x,e_y,h_x,h_y)^T$ | dimensionless, S | §4.2 |
| $\mathbf e_j$, $\mathbf h_j$, $\mathbf k_j$ | Electric and magnetic field of branch $j$ at unit amplitude, and its wavevector $(k_x,k_y,k_{z,j})$ | dimensionless, S, rad/m | §4.2, §4.3 |
| $w_j$ | Axial flux of branch $j$ at unit amplitude. Set to $\varepsilon_0c/2$ | S | §4.2, §4.4 |
| $\theta$, $n_o$, $n_e$ | In a uniaxial crystal: the angle between the wave normal and the optic axis, and the ordinary and extraordinary principal indices | rad, dimensionless | §4.2 |
| $V_\pm$, $L_\pm$ | The 4×2 matrices of the forward ($+$) and backward ($-$) eigenvectors and the 2×4 matrices of their left eigenvectors, $L_+V_+=\mathbf 1$ | mixed | §4.3 |
| $a_j$, $a$ | Amplitude of forward branch $j$ at a sample, and the pair $(a_0,a_1)^T$. The stored state | V/m (§4.4) | §4.3, §4.4 |
| $F_E$ | The field map: the real 3×2 matrix $[\mathbf e_0\ \mathbf e_1]$, with $\widetilde{\mathbf E}=F_Ea$. Zero off the mask | dimensionless | §4.3, §4.5 |
| $\Delta z$ | Length of a propagation step | m | §4.3 |
| $U$ | Pulse energy (J for a Cartesian beam, J/m on a line, J/m² for a plane wave) | see left | §4.4 |
| $M(\omega,\mathbf q)$ | The sample mask, 1 on the samples the model propagates and 0 elsewhere | dimensionless | §4.5 |
| $\omega_{\min}$ | Low-frequency limit of the requested band. The active band starts at $\omega_{\min}/2$ | rad/s | §3.1 |
| $\rho$ | Walk-off angle, the angle between $\mathbf S$ and $\mathbf k$ | rad | §4.7 |
| $\Delta k$ | Phase mismatch, $k_z^{(3)}-k_z^{(1)}-k_z^{(2)}$. For SHG, $k_2-2k_1$ (opposite in sign to [5] and [18]) | rad/m | §4.7, §4.11 |
| $\beta_1$, $\beta_0$ | The frame's reference group delay per length, and a constant wavenumber that the frame never subtracts | s/m, rad/m | §4.8 |
| $\mathbf g$ | The vector of a transverse shear frame (not adopted) | dimensionless | §4.8 |
| $\boldsymbol{\mathcal E}$, $\boldsymbol{\mathcal H}$, $\Pi_+$ | Analytic fields, $\boldsymbol{\mathcal E}=2\Pi_+\mathbf E$, and the projector onto strictly positive frequencies | V/m, A/m | §4.9 |
| $\mathbf A$, $\omega_0$, $\Omega$ | Envelope, $\boldsymbol{\mathcal E}=\mathbf Ae^{-i\omega_0t}$, the carrier frequency, and the offset frequency of an envelope grid, $\omega=\omega_0+\Omega$ | V/m, rad/s | §4.9 |
| $\boldsymbol{\mathcal P}$, $\mathbf P_A$ | Analytic polarisation $2\Pi_+\mathbf P$ and envelope polarisation $\boldsymbol{\mathcal P}e^{+i\omega_0t}$ | C/m² | §4.9 |
| $n_{to}$, $l$, $h$ | Number of samples of the fine temporal grid, and the active band's lowest and highest bins in units of the frequency spacing | dimensionless | §4.9, §4.10 |
| $\chi^{(3)}$ | Isotropic instantaneous cubic susceptibility | m²/V² | §4.10 |
| $d_{\rm eff}$ | Real scalar coupling coefficient of one three-wave process | m/V | §4.11 |
| $L$ | Length of the crystal | m | §4.11 |

### Appendix E — Thresholds that are not yet set

Each row is a tolerance, margin or bound that a rule of this proposal uses without
giving its value; most are called "stated" in the text. None has a value yet. The last column says when one is set, where the proposal
says so.

Phase 0's physics functions take every threshold as a required argument with no default.
Phase 1's public interface does the same: the eight fields of `CrystalThresholds`, the
medium's `symmetry_tolerance`, the phase-matching helper's `tangential_fraction` and
`Simulation.from_crystal`'s `mask_warning` (a level, or `None` for no warning) are each
required, with no default, as are the settings with a stated step controller. The launch
budget alone has a default, 0.0, which leaves the rounding share in force. The
longitudinal feedback's bound is not an argument. Phase 1 records readings and the
ranges tested; no reading sets a value, and defaults are set when the maintainers choose
values. Tolerances that are rounding detail, such as the tolerance on ${\rm Im}\,k_z$ that
decides whether a root is real, are internal constants and are not listed here.

| Threshold | What it decides | Used in | When it is set |
|---|---|---|---|
| Symmetry tolerance of the tensor | Whether an input χ⁽²⁾ counts as fully symmetric | §4.1, the refusal of §5.5, V-A3 | Not yet set |
| Cutoff fraction of the mask | Condition 2 of the mask, which also covers the refusal of an evanescent forward root (§6.1, rule 1). Where the transverse grid reaches evanescence at the lowest active frequency it is a maximum wave-normal angle, $f_c=n_{\rm hi}\cos\theta_{\max}$, chosen with the orientation; the active band sets the cone, and the gauge's sign rule needs $f_c\gtrsim n_{\rm hi}\,\text{sign bound}$ (§4.5) | §4.5, §6.1 | Not yet set. Q3 proposes that the mask's margins are measured against the slab reference. It must lie well above the accuracy of the computed roots near cutoff, about 1e-10 ω/c; the tolerance on ${\rm Im}\,k_z$ is an internal rounding constant (Phase 0: 1e-9 ω/c) |
| Separation margin of the mask | Condition 3 of the mask: the least admitted signed separation, the smallest forward-flux root minus the largest backward-flux root, in units of $\omega/c$ | §4.5, §6.1 | As the row above |
| Angular margin of the degeneracy check | How close an optic axis may lie to the cone of directions of the domain | §6.3 part 1, V-M2 | Not yet set |
| Anchor sign tolerance | When the sign rule at the anchor is refused as too close to its threshold | §6.3 part 3 | Not yet set |
| Sign ambiguity bound | The least $\lvert\hat{\mathbf e}_j\cdot\hat{\mathbf e}_j^{\rm a}\rvert$ admitted in the domain | §6.3 part 4 | Not yet set |
| Tangential tolerance | Whether a critical point of $\Delta k$ is a tangential zero or a near miss, and whether an interval end is an endpoint zero. It does not decide the sign of $\Delta k$, which is decided against the rounding bound $\sigma$; a tolerance at or below $\sigma$ is refused | §5.4 | From Phase 1 derived from the scale $\pi/L$, with $L$ the crystal length given to the helper; the fraction is not yet set |
| Birefringence tolerance and sampling density | When a critical point of a principal-index difference counts as a zero of the birefringence, and how finely the band is sampled to bracket the zeros | §6.3 part 1 | Not yet set |
| Phase-error bound of the longitudinal feedback | The absolute error of the weak cascaded phase | §4.6, V-N9 | Phase 0 measured the omitted rate (§4.6); it is stated as a limitation, with the absolute rate, rather than set as a bound (Q3) |
| Transverse product margin | The margin with which a populated band is admitted; the transverse products are not padded | §5.5, §6.7 | Not yet set; a required argument, `product_margin`, with readings from Phase 1 (Q4). The limits of exact dealiasing are $2k_{\max}/3$ on each axis for the quadratic product and $k_{\max}/2$ for the cubic Kerr product (Phase 2), the latter strict, on every kind (§6.7) |
| Warning level of the mask diagnostic | Whether, and when, the diagnostic warns | §5.6 | Not yet set; a required argument, `mask_warning`, a level or `None` for no warning |

## Part II — Implementation record

### Phase 0 report — mathematical qualification

This report was drafted by Opus 5.5 (AI) from the phase's commits, its tests, the
reviews of each part and the measurement records. It is for the author and the
maintainers to check before the next phase is planned. Section numbers (§) and test
identifiers are those of Part I.

#### Scope

- Phase 0 of §11, 2026-12-10, implemented by Opus 5.5 (AI) for Chris Brahms, the
  contributor revising this SEP. Each part was reviewed against Part I by a separate AI
  agent before it was accepted. Fable 5.2 (AI) reviewed the tensor and the quadratic
  polarisation, the forward branches, the degeneracy check, the gauge, the analytic
  limits, the phase-matching helper, the slab reference and the measurements, and
  re-reviewed the corrections to the degeneracy check, the phase-matching helper and the
  measurements, and the first correction of the forward branches. Opus 5.5 (AI), the
  implementer's model, reviewed the package scaffold, the medium and orientation, the
  Berreman matrices and the energy identities, and re-reviewed the corrections to the
  gauge and the analytic limits. Sonnet 5.5 (AI) reviewed the memory model and the
  hardening of the slab reference, and re-reviewed the second correction of the forward
  branches, which restored the per-branch comparison of V-A2. Several parts were corrected
  after review; the corrections that changed a decision are listed under *Decisions*.
- Branch `feature/sep-0008-quadratic-crystal-optics`, stacked on the draft of this
  proposal at commit 8e6ae23e. The phase's commits start at e91f8c38 ("Add the
  solprop.crystal package and CrystalError (SEP 8 Phase 0)"). The branch check, the
  verification table and the measurements describe the branch at commit c25a7ac7;
  Delivered, the endpoint rule, Limitations and Cost describe it at 3384c45b, after the
  corrections. A whole-branch review followed; what
  it checked and the corrections made after it are under *Corrections after the final
  review*, at the end of this report, and the checks repeated after them under
  *Verification*.
- **The proposal is not accepted.** Its Status is Draft and its review is in progress.
  SEP 0 §6 starts implementation from an accepted proposal; Phase 0 was implemented
  before acceptance at the contributor's request, so the header's Status and
  Implementation fields were left unchanged (Q12).
- Phase 0 adds no route and changes no kernel, backend, translation, output or driver
  code. Nothing in it is reachable from `Simulation`.

#### Delivered

- `solprop.exceptions.CrystalError`, raised for every malformed value the package
  refuses, complex arrays included. An argument of another type altogether (an object
  that is not a medium, an orientation or a branch table) may raise `TypeError` or
  `AttributeError`.
- Shared validation helpers in `solprop._validation` (`real_array`, `first_non_finite`,
  `real_finite`), which refuse complex and non-finite arrays by name, tested in
  `tests/test_validation.py`.
- `solprop.crystal` (layer P; NumPy, SciPy and other layer-P modules only):
  - `tensor.py`: `expand_contracted`, `contract`, `rotate_tensor`, `symmetric_part`,
    `kleinman_defect`.
  - `medium.py`: `CrystalOrientation` (with `from_wave_normal`) and `CrystalMedium`
    (`principal_permittivity`, `permittivity_lab`, `d_lab`).
  - `branches.py`: `berreman_matrices`, `FLUX_FORM`, `ForwardBranches`,
    `forward_branches`, `source_map`.
  - `gauge.py`: `optic_axes`, `check_no_degeneracy`, `GAUGE_RULE`, `anchor_signs`,
    `apply_gauge`.
  - `limits.py`: `coupled_wave_derivative`, `shg_derivative`,
    `shg_undepleted_intensity`, `opa_gain_coefficient`, `cascading_phase_rate`,
    `branch_coupling`.
  - `phase_matching.py`: `crystal_phase_matching`, `PhaseMatch`.
  - `memory.py`: `crystal_memory`, `CrystalMemory`.
- `solprop.nonlinear.quadratic`: `quadratic_polarisation` and `kerr_polarisation` of a
  real three-component field.
- The slab reference of §7, as a test oracle that imports nothing from
  `solprop.crystal` or `solprop.nonlinear.quadratic`: `tests/oracles/crystal_slab.py`
  (`solve_slab`, `SlabResult`).
- Tests, by the identifiers of §7:
  - `tests/nonlinear/test_quadratic.py`: V-A1.
  - `tests/crystal/test_crystal_tensor.py`: V-A3, and the rotation of the polarisation
    with the tensor and the field (part of V-A2).
  - `tests/crystal/test_crystal_medium.py`: V-A4 and every refusal of the medium and
    the orientation.
  - `tests/crystal/test_crystal_berreman.py`: the Berreman system against the curl
    equations, the flux form, and the isotropic limit (part of V-M1).
  - `tests/crystal/test_crystal_branches.py`: V-M1, V-M2 (physics part), V-M3 (physics
    set-up), V-M4, V-M5 (without note 2) and V-A2.
  - `tests/crystal/test_crystal_identities.py`: V-M6 and the field-grid half of V-K2.
  - `tests/crystal/test_crystal_degeneracy.py`: the closed-form optic axes and V-G3,
    on the physics module.
  - `tests/crystal/test_crystal_gauge.py`: the physics parts of V-G1 and V-G2.
  - `tests/crystal/test_crystal_limits.py`: the plane-wave limits of §4.11 against
    ordinary differential equation (ODE) solutions and against the projected equation
    of §4.4.
  - `tests/crystal/test_crystal_phase_matching.py`: V-G6.
  - `tests/crystal/test_crystal_slab_oracle.py`: the slab reference.
  - `tests/crystal/test_crystal_memory.py`: the table of §6.8.
  - `tests/crystal/test_crystal_package.py`: the package and its error class.
- Test builders in `tests/builders.py`: `constant_index`, `one_pole_index`,
  `polynomial_index`, `uniaxial_medium`, `biaxial_medium`, `random_rotation`,
  `random_kleinman_tensor`, `scaled_berreman`.
- The three measurements of §11, one script each, in `benchmarks/sep0008_phase0/`:
  `longitudinal_feedback.py`, `eigen_rate.py`, `carrier_lattice.py`, with `record.py`,
  which writes each file's provenance.
- Documentation: the `solprop.crystal` row of the API reference, the package's row in
  `docs/dev/architecture.md` §4, the layers figure, and changelog fragments for the new
  public names. There is no manual page (see *Limitations*).

#### Deviations from the proposal

Each deviation is listed with its reason and with what it costs if it is wrong.

- **`CrystalOrientation.from_wave_normal(theta, phi, psi)` in place of `from_angles`.**
  §5.2 leaves the angle convention undefined, so `from_angles` was not written. The
  convention chosen is under *Decisions*. If the author prefers another, it is a new
  constructor beside this one.
- **`CrystalMedium` takes exactly three principal permittivity models.** §5.2 and §5.3
  allow two or three. A uniaxial crystal passes its ordinary model twice. If two must be
  accepted, it is a change at the constructor's boundary only.
- **No field for the branch on which a quoted $n_2$ was measured** (§5.2). The Kerr
  coefficient is stored as `chi3` with its source. The branch is needed only when a
  quoted $n_2$ is converted, which no Phase 0 code does.
- **The forward branches are computed as Ritz pairs in the forward subspace, not as
  eigenvectors of $K$.** (A Ritz pair is the best approximation to an eigenpair within a
  given subspace, from the eigenproblem projected onto it.) §6.1 prescribes the selection
  by flux, the $Z_0$ scaling and the left vectors from the flux form, and leaves the
  eigensolver open. The roots and their flux signs come from one batched eigenvalue solve;
  the two forward vectors come from a Rayleigh–Ritz step in the forward invariant subspace
  (the range of $(K-b_0)(K-b_1)$, $b_{0,1}$ the backward roots), made flux-orthonormal by
  construction. The reason is finding F3 below: eigenvectors from a general eigensolver
  lose flux orthogonality as $\epsilon_{\rm mach}\lVert K\rVert/{\rm gap}$ near a
  degeneracy, where $\epsilon_{\rm mach}=2.2\times10^{-16}$ is the binary64 machine
  epsilon and gap the distance between the two forward roots; this breaks V-M5 and V-M2 at
  the tolerance §7 states. The reviewer's prototype of the Ritz step kept the cross flux
  at or below 2e-16 and the Maxwell residual at or below 2.4e-15 at every forward gap from
  0 to 1e-2 ω/c; its re-review of the implemented step found at most 6e-17 and 1e-15 at
  every gap it tested. No coincidence threshold is needed. If the Ritz step had a failure
  mode the tests miss, the solver core would need rework; the gap sweep and the deliberate
  code errors of *Verification* guard it.
- **V-A2 compares each branch's field with a bound that carries the gap.** §7 sets V-A2 by
  a "norm and conditioning bound". For one branch's own field near a degeneracy the
  condition number is $\lVert K\rVert/{\rm gap}$ (the Davis–Kahan theorem, which bounds
  the rotation of an eigenvector by the perturbation over the gap to the nearest other
  eigenvalue), however the vectors are computed. The test therefore checks the roots and
  the plane of the two branch fields at rounding times the conditioning, and each branch's
  electric and magnetic field at rounding times the conditioning times $\max(1,\lVert
  K\rVert/{\rm gap})$, with samples closer than about 6e-4 ω/c to a degeneracy excluded (a
  factor capped at 1e4). Without the gap factor the per-branch comparison reached 1.19 of
  its bound at a gap of 3.3e-3 ω/c. The cost, if the cap is wrong, is a test that sees
  less near a degeneracy, where the public constructor refuses runs anyway.
- **V-M2 is run on a weakly birefringent sample, not "just inside the degeneracy
  margin".** The margin has no value (Appendix E). The test uses a uniaxial crystal with
  $n_e-n_o=10^{-6}$ at $\theta=\pi/4$, a forward gap between 1e-7 and 1e-6 ω/c.
- **V-M5 note 2 (one complex source evaluation in the optics $+i$ and the kernel $-i$
  conventions) is not tested.** It needs the kernel's complex source path, which Phase 1
  builds.
- **V-G1 and V-G2 are tested on the physics module only.** Their parts that read
  laboratory output, rebuilt tables or saved files, and V-G2's two frame options, need
  Phase 1's output (§11's list of tests whose phase is to be confirmed, item 4).
- **V-G3 is run on `check_no_degeneracy`, not on a public constructor,** which does not
  exist yet. Its fourth case, BBO's zero-birefringence wavelength, is replaced by
  synthetic index models whose difference crosses zero once, twice, or touches it; no
  BBO model with that zero was used.
- **The birefringence check of §6.3 part 1 exempts the identically equal pair of a
  uniaxial crystal.** Read literally, the rule refuses every uniaxial crystal (finding
  F4). A pair whose permittivities agree to a relative 1e-14 at every band sample and at
  every interval midpoint is skipped; its degeneracy is the optic axis, which the angular
  check covers. A pair equal only at the samples is not skipped (tested). If the
  exemption is wrong, a uniaxial crystal whose two ordinary models differ only between
  midpoints is admitted.
- **The searches of §6.3 part 1 and §5.4 search every interval instead of bracketing
  the zeros of a derivative.** Both sections bracket the zeros of a derivative from
  samples. That misses a critical point beside a band or interval end, and a pair of
  zeros inside one interval (findings F5, F6, F8). Both searches instead search every
  sampling interval with a bounded minimiser for the extremum that moves the quantity
  towards zero. The phase-matching scan is also extended by one sample beyond each end,
  so that an extremum at or just inside an end is found. The cost is about 31 solver
  calls per scan sample in the helper (494 at 16 samples, 1959 at 64; 0.11 s and 0.42 s
  in the implementer's runs on a loaded machine), against about one,
  and 85 to 110 model evaluations per band sample in the degeneracy check (0.06–0.31 s
  for 16–64 samples with inexpensive models).
- **The phase-matching helper decides signs against a rounding bound, not against the
  tolerance.** §5.4 uses the tangential tolerance to decide whether a critical point is a
  zero, and says nothing of how the sign of $\Delta k$ is decided. Phase 0 gives a value
  of $\Delta k$ a sign only where it exceeds a computed rounding bound
  $\sigma=64\,\epsilon_{\rm mach}\sum_r\max(1,\varepsilon_{\max}(\omega_r))\,\omega_r/c$,
  with $\epsilon_{\rm mach}=2.2\times10^{-16}$ the binary64 machine epsilon and
  $\varepsilon_{\max}$ the largest principal permittivity at wave $r$. For BBO at 800 nm
  $\sigma$ is 1.26e-6 rad/m, seven to nine orders of magnitude below $\pi/L$ for
  crystals 1 mm to 10 cm long. The phase-matching reviewer measured the rounding noise of
  a constant $\Delta k$ there as 3.4e-8 rad/m peak to peak over 4001 angles (standard
  deviation 5e-9 rad/m), so $\sigma$ is about 37 times it; a second, independent
  measurement by the reviewer of this report gave 3.0–3.1e-8 rad/m over 401 angles (the
  type I mismatch with a cubic trend removed, in windows of ±1e-9 and ±1e-7 rad), 40–42
  times less than $\sigma$. The rules are:
  - every sign change resolved above $\sigma$ is a crossing, whatever the tolerance;
  - the tolerance classifies critical points only: one on the near side of zero is a
    tangential zero if $|\Delta k|$ is at most the tolerance and a near miss otherwise;
  - a critical point beyond zero whose two flanking crossings are resolved is not
    reported in addition, and one within $\sigma$ of zero, whose zeros are not
    resolved, is one tangential zero;
  - an extremum is accepted only where $\Delta k$ differs from both ends of its bracket by
    more than $2\sigma$, so a $\Delta k$ independent of $\theta$ has none;
  - an interval end with $|\Delta k|$ at most the tolerance is an endpoint zero (a zero
    just beyond it, reported with its residual) unless a crossing or tangential zero
    lies between it and the nearest sample beyond the tolerance on its side, or the far
    end if no sample lies beyond the tolerance; extrema beyond zero count as samples. A
    monotonic or constant $\Delta k$ inside the tolerance band therefore gives an
    endpoint at each end. Raising the tolerance until no sample lies beyond it can remove
    an endpoint beside a crossing, because the end's stretch then reaches the crossing.
    When the tolerance is comparable with the range of $\Delta k$, an endpoint can lie
    far from any zero; its residual says how far.

  Through a merger of two crossings the reports therefore run: two crossings while the
  depth of the dip beyond zero exceeds $\sigma$, then one tangential zero, then a near
  miss once the closest approach lies beyond the tolerance. The phase-matching reviewer
  measured this sequence on two synthetic extrema, at 25 depths from $-3\sigma$ to
  $+3\sigma$: on a steep one (curvature 4e6 rad/m per rad², 5 to 150 scan samples), two
  crossings down to a depth of 1.01 $\sigma$ and a tangential zero from 0.95 $\sigma$; on
  a shallow one (16 to 200 samples), crossings down to 1.05 $\sigma$ and a tangential zero
  from 0.60 $\sigma$; at 1.3 $\sigma$ the two crossings are 1.5e-6 rad apart and within
  1.3e-9 and 0.4e-9 rad of the closed form; no gap or duplicate report in either sweep.
  The implementer's tests, on a medium with $\sigma$ = 9.18e-7 rad/m, find two crossings
  at 1.4 $\sigma$ and one tangential zero at 0.96 $\sigma$, the same at 5, 7, 12 and 64
  scan samples. An ordinary crossing is located to 1e-14 rad and a tangency to 3.3–4.7e-8
  rad, the minimiser's limit. If this is wrong, the cost is reports finer than the
  tolerance asks for; the alternative loses real zeros (finding F18).
- **The phase-matching helper refuses what §5.4 does not mention:** a tolerance at or
  below $\sigma$, and an interval over which $\Delta k$ lies within $\sigma$ of zero
  throughout.

#### Decisions

Choices that the proposal leaves open. None was recorded as an architecture decision
record (ADR).

- **`from_wave_normal` and its convention.** In the principal frame (axes 1, 2, 3) the
  laboratory $z$ axis has polar angle `theta` from axis 3 and azimuth `phi` from axis 1
  towards axis 2: $\hat z_l=(\sin\theta\cos\phi,\sin\theta\sin\phi,\cos\theta)$. At
  `psi` $=0$, $\hat x_l=(\cos\theta\cos\phi,\cos\theta\sin\phi,-\sin\theta)$, in the
  plane of $\hat z_l$ and axis 3, along increasing $\theta$, and
  $\hat y_l=\hat z_l\times\hat x_l=(-\sin\phi,\cos\phi,0)$. `psi` turns $\hat x_l$ and
  $\hat y_l$ about $\hat z_l$ by the right-hand rule. These vectors are the rows of
  `CrystalOrientation.rotation`, whose columns are the principal axes in the laboratory
  frame. A rotation is refused if $\max|RR^T-1|>10^{-12}$ or $\det R<0$.
- **Thresholds are required keyword-only arguments with no default.** Every threshold of
  Appendix E that Phase 0 uses is an argument the caller must give:
  `symmetry_tolerance`, `separation_margin`, `cone_half_angle` with `angular_margin`,
  `birefringence_tolerance` with `n_band_samples`, `tolerance` and `anchor_tolerance`,
  `sign_bound`, `tangential_tolerance` with `n_scan`. The values used in the tests are
  test values (Q10). Tolerances that are rounding detail are module constants with a
  comment on what sets them.
- **"Sensitivities" (§5.1, §5.4) is read as `mismatch_slope`,** the derivative
  $\partial_\theta\Delta k$ in rad/m per rad, by a centred difference. "Group-velocity
  mismatch" (§5.1) is given as each wave's group delay $\partial_\omega k_z$ in s/m, from
  which any mismatch follows (finding F10).
- **The slab reference.** Two harmonics, $\omega$ and $2\omega$, harmonic $n$ at
  transverse wavevector $n\mathbf q$, by harmonic balance with products truncated at the
  second harmonic. All four roots are kept at each harmonic; forward and backward modes
  are told apart by the sign of their flux. The nonlinear slab lies between half-spaces of
  the same linear crystal, so there is no linear reflection. Boundary conditions: the
  incident forward fundamental and a zero forward harmonic at $z=0$, zero backward
  amplitudes at $z=L$. The full field enters the polarisation, including the longitudinal
  feedback $-P_z/(\varepsilon_0\varepsilon_{zz})$, solved by fixed-point iteration at
  every $z$. The system is solved as a boundary-value problem in real and imaginary
  parts, because its right-hand side contains $\mathbf E^*$. **The rectified field** is
  not included by default. With a static $\varepsilon_{zz}(0)$ given and $\mathbf q=0$
  it adds $E_z(0)=-P_z(0)/(\varepsilon_0\varepsilon_{zz}(0))$ and its mixing into every
  harmonic, under three assumptions: open circuit ($D_z(0)=0$, a plane wave, no
  electrodes), no static $E_x$ or $E_y$, and the optical tensor used at zero frequency,
  which ignores the ionic part of a real crystal's static response. At $\mathbf q\ne0$
  the rectified option is refused. The reference refuses a degenerate forward pair and
  uses the tabulated $\mu_0$ (see *Handoff*).
- **V-M2, V-M3 and V-M4 run in Phase 0,** on the physics module, although §11 names no
  phase for them: they test the solver that Phase 0 builds.
- **`handedness` accepts only `"right"`.** A left-handed principal frame is refused by
  name ("left-handed principal frames are not supported yet").
- **The separation of forward and backward roots is signed:** the smallest forward-flux
  root minus the largest backward-flux root, in units of $\omega/c$. A sample whose
  forward root lies below a backward root is refused (finding F1). If the author prefers
  a pairwise separation, some strongly tilted biaxial samples at large $|\mathbf q|$
  become admissible.
- **One offending sample refuses the whole call of `forward_branches`,** naming the
  first offending sample's $\omega$, $k_x$ and $k_y$. The mask of §4.5 needs a
  non-raising form (*Handoff*).
- **`forward_branches` requires an exactly symmetric, positive-definite permittivity,**
  as `CrystalMedium.permittivity_lab` returns. A tolerance would be another threshold
  without a value. `berreman_matrices` itself does not check symmetry.
- **Constants.** The crystal code uses only `EPS0` and `C` from `solprop.constants` and
  derives $\mu_0=1/(\varepsilon_0c^2)$ and $Z_0=1/(\varepsilon_0c)$. The tabulated values
  give $\mu_0\varepsilon_0c^2-1=1.2\times10^{-12}$, which a rounding-level identity sees:
  with the tabulated $\mu_0$, the isotropic test $K^2=k_z^2$ fails by 336 times its
  bound (Q14).
- **`CrystalMedium` requires a transparent crystal.** A permittivity that is not real
  and positive is refused; loss is out of scope (#957). The model's wavelength range is
  checked directly on every call. A gap between optmat's qualified intervals and an
  absorption that a transparent optmat model drops are refused only through optmat's
  range warning (*Limitations*, Q15).
- **`CrystalError` subclasses `SolpropError` and `ValueError`,** as the other refusal
  errors of solprop do.
- **The order and sign rule** (Part I's gauge and labelling rule, §6.3). `GAUGE_RULE` is
  `"sep8-slow-first-anchor-xyz-1"`. `anchor_signs` follows §6.3 part 3 as written,
  refusing a column with any component within the tolerance of the half-largest threshold
  (finding F12). `apply_gauge` multiplies $\mathbf e_j$ and $\mathbf h_j$ by one sign per
  branch and sample. Beyond §6.3 it refuses, by name: an anchor whose $h_z$ is not exactly
  zero (a necessary, not sufficient, test that the anchor is at $\mathbf q=0$); a table
  that is not slow first; a column whose axial flux $e_xh_y-e_yh_x$ is not positive (an
  inconsistent sign of $\mathbf e$ and $\mathbf h$); a vanishing column; and complex or
  non-finite entries.
- **`branch_coupling(d_lab, *, e_3, e_1, e_2)` is keyword-only.** `e_3` takes the
  polarisation index. The same contraction serves waves 1 and 2 only because the
  model's tensor is Kleinman-symmetric.
- **The phase-matching helper.** $\Delta k(\theta)=k_z^{(3)}-k_z^{(1)}-k_z^{(2)}$ is
  formed from the roots only, in slow-first order, so it stays continuous where the
  branches cross at an optic axis, and an interval across an optic axis is not refused.
  The walk-off is the unsigned angle between $\mathbf S$ and $\mathbf k$ of each wave, in
  $[0,\pi/2)$; its direction is not returned. The group delay is a centred difference in
  $\omega$ with relative step 1e-5. The solver's separation margin inside the helper is
  an internal 1e-3 ω/c, which binds at $\mathbf q=0$ only for a principal index below
  about 5e-4, which the helper refuses. Labels are root order: in a
  biaxial principal plane they swap polarisation at an optic axis (finding F11).
- **The memory model** counts the five allocations of §6.8 only, in exact bytes: state
  $32N$, tables $48N$, operator $32N$, stepper $32N$ times the number of registers
  (nine by default), nonlinear scratch $3\cdot16\cdot2^{t}N$ padded on $t$ transverse
  axes and $48N$ unpadded, for $N$ samples. (As first built; the operator has counted
  $96N$ since *Kerr on field grids* (Phase 2).)
- **Measurement conventions.** In the measurements, $\gamma=\chi^{(2)}=2d$, and a generic
  tensor is normalised to $\max|\chi_{ijk}|=\gamma$ in the principal frame. The intensity
  is the pumped branch's axial flux inside the crystal, $\tfrac12\varepsilon_0c|a|^2$,
  with no Fresnel factor. The phase the forward model omits is split into the driven
  $E_z(2\omega)$ and the backward cascade by local formulas, checked by closure against
  the slab (residual below 4e-4 of the omitted part), because the slab has no switch for
  the longitudinal feedback alone.

**Decisions revised during the phase.** These are recorded because the first form was
reasonable and was replaced on evidence.

- The first solver took the eigensolver's vectors and, where the two forward roots
  coincided within 1e-9 ω/c, replaced them by a flux-orthogonalised basis of the null
  space. Just outside that threshold the pair was flux-orthogonal only to about 1e-7, and
  inside it each vector's residual was up to the gap. The Ritz pairs above replaced it,
  with no threshold. The same change first replaced V-A2's per-branch comparison by a
  comparison of the plane of the fields; the per-branch comparison was then restored with
  the gap factor, because a plane comparison is blind to mixing and scaling within the
  plane.
- The phase-matching helper first refined extrema found by sign changes of a centred
  difference of $\Delta k$. That missed extrema at and beside the interval's ends, and
  reported rounding noise as near misses when $\Delta k$ does not depend on $\theta$; it
  was replaced by the search of every bracket.
- A second form of the helper decided signs against the tangential tolerance: a sample
  within the tolerance carried no sign. It was implemented, reviewed and withdrawn. It
  replaced a real crossing by a tangential report up to tens of milliradians away, lost
  a crossing beside an end within the tolerance, and, for a tolerance comparable with
  the range of $\Delta k$, left the type I angle unreported (finding F18). Signs are now
  decided against $\sigma$ and the tolerance only classifies critical points, as above.
- The degeneracy check first searched only intervals flagged by slope changes. It
  admitted a pair of zeros inside one interval, a tangency beside a band edge, and an
  optic axis dipping into the cone between samples away from a sampled minimum. It now
  searches every interval.

#### Findings against Part I

These are proposals for the author, not edits: Part I is unchanged. Each gives the
section, what is wrong or missing, the evidence and a proposed change. Where the text was
drafted by Claude, as traced through this file's history, the finding says so; the
others were not traced.

The findings are kept below as they were written, when Part I was unchanged. They have
since been decided and Part I revised (*Resolution after the report*, at the end of *Open
questions*).

- **F1 — §4.5 condition 3, §6.1 rule 1, Appendix E (separation margin).** "The forward
  and backward pairs are separated by a stated margin" is undefined when a forward-flux
  root lies below a backward-flux root, which happens in biaxial crystals. Evidence:
  principal indices (1.3, 1.9, 2.5), optic axis 0.2 rad past laboratory $x$,
  $k_x=1.8811\,\omega/c$: roots 0.2673, −0.2673, −0.4227, −1.6421 (units of $\omega/c$)
  with flux signs +, −, +, −, from an independent quartic of the 3×3 plane-wave equation;
  the forward root −0.4227 lies below the backward root −0.2673. Proposal: define the
  separation; Phase 0 uses the signed form (smallest forward minus largest backward
  root). Drafted by Claude (Opus 5.5) in the revision of 2026-12-01.
- **F2 — §6.1 rule 1, Appendix E.** Refusing "a forward root that is evanescent" needs a
  tolerance on ${\rm Im}\,k_z$, which no row owns. Phase 0 uses an internal 1e-9 ω/c.
  Near cutoff the computed roots are accurate only to about 1e-10 ω/c (seen at 1e-13
  below cutoff), so the separation margin, or the cutoff fraction of §4.5 condition 2,
  must lie well above it. Proposal: add a row, or state that the cutoff fraction
  subsumes it.
- **F3 — §6.1, §7 (V-M1, V-M5, V-M2, V-A2).** "Backward error times condition number" does
  not bound the source identity for a general eigensolver: the eigenvector matrix's
  condition number stays near 1.5 at a degeneracy, while the computed forward pair loses
  flux orthogonality as $\epsilon_{\rm mach}\lVert K\rVert/{\rm gap}$ (measured 9e-13,
  7e-10, 2e-7 and 0.14 at $\Delta n$ = 1e-3, 1e-6, 1e-9 and 0; the V-M5 error reached 458
  $\epsilon_{\rm mach}\,{\rm cond}$ where $\lVert K\rVert/{\rm gap}=588$). Proposal: §6.1
  prescribes a solver whose forward pair is flux-orthonormal by construction (Phase 0's
  Ritz pairs: V-M5 within 3.3 $\epsilon_{\rm mach}\,{\rm cond}$ over 19,000 random
  samples), and V-A2's per-branch tolerance names the factor $\max(1,\lVert K\rVert/{\rm
  gap})$.
- **F4 — §6.3 part 1.** "A frequency in the band where the birefringence vanishes (two
  principal indices equal) is refused" refuses every uniaxial crystal, whose ordinary
  pair is identically equal. Proposal: exempt that pair, whose degeneracy is the optic
  axis, and say how it is recognised (Phase 0: equality at every sample and every
  interval midpoint). The rule was drafted by Claude (Opus 5.5) on 2026-12-01, and the
  search that applies it by Claude (Fable 5.2) on 2026-12-10.
- **F5 — §6.3 part 1.** "A critical point where the difference is below the tolerance
  counts as a zero" does not say that a critical value of the opposite sign from both
  neighbouring samples means two zeros. The first implementation dropped such a point and
  admitted a pair of zeros inside one interval. Proposal: every sign change across the
  samples and the refined critical points is a zero. Drafted by Claude (Fable 5.2) on
  2026-12-10.
- **F6 — §6.3 part 1.** "The zeros of its frequency derivative are bracketed" from a
  sampling misses a critical point in the first or last interval: tangencies 0.3 sample
  spacings inside either edge were admitted by the first implementation. Proposal: search
  every interval, as Phase 0 does. Drafted by Claude (Fable 5.2) on 2026-12-10.
- **F7 — §4.5, §6.3 part 1.** In a biaxial crystal, $n_a=n_b$ at one frequency makes the
  wave normal along the third principal axis degenerate, and no other direction (along
  it the two roots are exactly $n_a$ and $n_b$). Refusing the whole band for it is
  conservative. Proposal: refuse only when the third axis lies within the angular margin
  of the cone, or state that the rule is conservative.
- **F8 — §5.4.** It does not say whether a critical point at an interval end (for example
  $\theta=\pi/2$ of the natural uniaxial interval $(0,\pi/2)$) is a zero or a near miss;
  the first implementation missed it. Proposal: such a point counts and is classified like
  any other, as Phase 0 does. Drafted by Claude (Opus 5.5) on 2026-12-01. Further
  evidence, on the endpoints themselves, which §5.4 also leaves undefined: under Phase 0's
  endpoint rule (*Deviations*) an endpoint's presence depends on the number of scan
  samples and on the tolerance when the tolerance lies within the top few per cent of a
  neighbouring extremum of $|\Delta k|$, because the end's stretch is closed by a scan
  sample. In one case (an end at $\Delta k=140.6$ rad/m beside a peak of 1257 rad/m, 3 to
  33 scan samples) there was an endpoint at all twelve densities for tolerances 141 to
  1150 rad/m, at eleven of twelve for 1200 and 1240, at two of twelve for 1256, and none
  at 1568 and above. This is a property of the rule, open for the author; the helper's
  docstring states the rule but not this consequence.
- **F9 — §5.4, Appendix E (tangential tolerance).** In practice the tolerance had three
  roles: whether a critical point counts as a zero, whether an endpoint counts as a
  zero, and a dead band within which a sample carries no sign. The third lost zeros
  (F18). Proposal: name its roles, and decide signs against rounding; Phase 0 keeps the
  first two and decides signs against a computed rounding bound. Drafted by Claude (Opus
  5.5) on 2026-12-01.
- **F10 — §5.1.** "Sensitivities" is not defined, and "group-velocity mismatch" is
  named where the helper's natural output is each wave's group delay. Proposal: define
  sensitivities as $\partial_\theta\Delta k$ (and any others wanted) and say which
  mismatch is meant. Text from the original draft, kept in the revision of 2026-12-01.
- **F11 — §5.4, §6.3 part 2.** In a biaxial principal plane the slow/fast labels swap
  polarisation at an optic axis, so one branch triple names different physical processes
  on either side, with a kink in $\Delta k$ (the reported slope there is the mean of the
  one-sided slopes). Proposal: state that the helper's labels are root order, or offer
  labels that follow the polarisation.
- **F12 — §6.3 part 3.** "A vector with a component within a stated tolerance of that
  threshold is refused": only components up to and including the deciding one can change
  the decision. As written, $(1,0.5,0.5)$ is refused although $x$ decides. Phase 0
  implements the text as written. Proposal: restrict the refusal to the components up to
  the decider. Drafted by Claude (Opus 5.5) on 2026-12-01.
- **F13 — §6.3.** Nothing but the degeneracy check (part 1) stops a degenerate anchor:
  the separation margin is between forward and backward pairs only, and at a coincident
  forward pair the basis is arbitrary, so the rule would fix the signs of an arbitrary
  pair. Proposal: §6.3 requires part 1 to pass before parts 2 to 4 are applied. Drafted
  by Claude (Opus 5.5) on 2026-12-01.
- **F14 — §7, V-G1.** The tolerance "Rounding" can be "exact": the rule is
  sign-symmetric in binary64, $(\sigma\mathbf e)\,{\rm sign}(\sigma d)=\mathbf e\,{\rm
  sign}(d)$ bit for bit, signed zeros included, and Phase 0 tests byte identity.
- **F15 — §4.9.** "The error is of the size of the field at the window edge" is loose.
  The jump at the wrap is in a product: of order $r^2$ relative to the peak product for
  a quadratic term, and $r^3$ for the third-harmonic carrier term, with $r$ the edge
  field relative to the peak. Proposal: state the size per term. The paragraph was
  drafted by Claude (Opus 5.5) on 2026-12-01, and this sentence's wording by Claude
  (Fable 5.2) on 2026-12-10.
- **F16 — §4.9, §5.5.** "Moving $\omega_0$ to the nearest commensurate value is harmless"
  was not borne out without a collar. Moving $\omega_0$ puts the pulse's carrier between
  frequency samples, and on the existing envelope route without collar or absorber the run
  then errs by an amount of order $r$ (measurement 3). With the grid's default collar and
  the route's default absorber the carrier-dependent part fell below 4e-8 of the band's
  peak for the one pulse tested (1.0e-7 with the collar alone). Proposal: §5.5 moves
  $\omega_0$ only where the grid has a collar, or states the cost; Q4. Drafted by Claude
  (Opus 5.5) on 2026-12-01.
- **F17 — §5.5, §4.8.** When construction moves $\omega_0$, the frame's reference
  frequency must stay the physical carrier. The existing default frame takes $\beta_1$
  at the grid's $\omega_0$ (read in the code, not measured), so the move would delay
  every output by $\beta_2\,\delta\omega_0\,L$. §4.8's explicit reference already avoids
  this for the crystal route. Proposal: §5.5 says so.
- **F18 — §5.4.** It does not say what a tolerance larger than the depth of a dip does
  to the two crossings beside it: merge them into one tangential zero, or keep both. In
  one tested case (tolerance 5e5 rad/m, comparable with the range of $\Delta k$), merging
  reported one tangential zero at $\theta=0$ with $\Delta k=3.77\times10^5$ rad/m and lost
  the crossing at 0.49994 rad. Proposal: every sign change resolved above rounding is a
  crossing, as "every zero" implies, and the tolerance classifies critical points only;
  Phase 0 does this. Drafted by Claude (Opus 5.5) on 2026-12-01.

#### Verification

**Branch check.** Run once at commit c25a7ac7 by Claude (AI) on a loaded laptop:

- `ruff check .`, `ruff format --check .`, `poe docstrings`, `codespell`, `poe reuse`
  and `poe size-check`: each exited 0.
- `basedpyright`: 0 errors and 2 warnings, both in `src/solprop/calibration/child.py`
  (lines 220 and 314: `solprop_native._core`, a compiled module, could not be resolved
  from source). This branch does not change that file. The native package was installed
  and its tests ran in the full suite below.
- The documentation build from clean (`sphinx-build -E -W -n --keep-going`): 0 warnings,
  after 34 warnings in the crystal docstrings were fixed (an indentation error in one
  module docstring, and cross-references that did not name the objects' home modules).
  It was run by the agent that fixed the last two warnings and not re-run afterwards.
- `pytest -n auto tests/crystal tests/nonlinear/test_quadratic.py tests/test_seps.py
  tests/test_layers.py tests/test_structure_figures.py tests/test_api_reference.py
  --cov --cov-branch` (plain `--cov`, since the per-module `--cov=` form fails at test
  collection in this environment): 1425 passed, 3 skipped, and 4 expected failures
  (tests marked as known failures). Each new module is covered to 100 % of statements and
  branches: `crystal/__init__.py` 8 statements, `branches.py` 148, `gauge.py` 247,
  `limits.py` 108, `medium.py` 136, `memory.py` 38, `phase_matching.py` 191,
  `tensor.py` 44, `nonlinear/quadratic.py` 30.
- `tests/crystal` with hypothesis seeds 1, 2 and 3 (the property-based tests draw their
  random examples from the seed, so each seed runs different examples): 449 passed each
  time.
- The full suite, once, as `pytest -n auto -q` with the repository's default options,
  which deselect the slow, GPU and benchmark lanes (`-m 'not slow and not gpu and not
  benchmark'`): 21689 passed, 58 skipped, 5 expected failures and **2 failed**:
  - `tests/test_sol.py::test_nothing_public_in_a_home_module_is_forgotten[nonlinear]`:
    `kerr_polarisation` and `quadratic_polarisation` are public in `solprop.nonlinear` but
    are neither in the session namespace `solprop.sol` nor in that test's table of
    deliberate exclusions. Resolved after the final review (*Corrections after the final
    review*). -
    `tests/backends/test_native_march_rows.py::test_rows_every_third_step_are_the_reference_s`:
    the native and reference row positions differed by 2.5e-14 m against a tolerance of
    2e-14 m (1e-10 of the run's length). It is intermittent: it failed once in the full
    run and once in 15 runs on its own. This branch changes nothing under `native/`,
    `src/solprop/backends` or `tests/backends`; it is reported, not changed, and an issue
    is owed for it (*Handoff*).

`uv run poe check`, the gate that continuous integration runs, was not run locally, as
`AGENTS.md` prescribes. The slow lane and a GPU were not run: Phase 0 adds no route.
The axis-name strings of the annotations were not checked against the table of
`docs/dev/conventions.md` §6 in full; one name, `n_axes`, was not in it, and has since
been renamed `n_optic_axes` and added to the table.

**At commit 3384c45b, after the corrections.** Run once by the agent that made the
corrections:

- `ruff check .`, `ruff format --check .`, `poe docstrings`, `codespell`, `poe reuse`,
  `poe size-check` and `poe changelog-check`: each exited 0. `basedpyright`: 0 errors
  and the same 2 warnings in `src/solprop/calibration/child.py`.
- The same test selection with `tests/test_validation.py` added, with coverage: 1499
  passed, 3 skipped, 4 expected failures. Each new module and the shared validation
  module `solprop._validation` are covered to 100 % of statements and branches
  (`_validation.py` 48 statements, `crystal/__init__.py` 8, `branches.py` 146, `gauge.py`
  228, `limits.py` 93, `medium.py` 133, `memory.py` 38, `phase_matching.py` 187,
  `tensor.py` 37, `nonlinear/quadratic.py` 23).
- `tests/crystal` with hypothesis seeds 1, 2 and 3: 480 passed each time.
- The doctests of the changed modules: 32 passed.
- The documentation build from clean: no Sphinx warnings.
- The full suite, once, by Claude (AI) on a loaded laptop, as `pytest -n auto -q` with
  the repository's default options (the slow, GPU and benchmark lanes deselected): 21733
  passed, 58 skipped, 5 expected failures, none failed, in 10 min 51 s. The intermittent
  native row test passed in this run; it remains intermittent and an issue is owed. A
  commit changing only this document was made during that run.

**During development.** Each part was written test first: its tests failed before the
module existed and passed after, except the energy identities (V-M6, V-K2), which test
existing code and passed at once by design. Each part's module reached 100 % of
statements and branches with its own tests. Each test group was checked against at least
one deliberate error in the code (a mutant), and its tests failed on it. Six mutants of
the phase-matching helper survived its tests and were argued equivalent by the
implementer. The reviewer found a case that kills one of them, which is therefore not
equivalent (a dip with $n_e(2\omega)=1.4999$, interval $(\pi/2-0.024,\pi/2+0.224)$, 3 scan
samples, tolerance 100 rad/m, which gives an endpoint at 1.546796 rad and a crossing at
1.59533 rad); a test of that case was added after the final review and fails on the
mutant. One hypothesis
example of the degeneracy tests failed once, and one run of `tests/crystal` had two
unidentified failures; neither recurred in later runs (including the three seeded runs
above) or was reproduced. Both happened while other parts of the package were being
rewritten in the same working tree, which is the likely but unconfirmed cause.

**Tests, their references and measured errors.** "Worst" is the largest departure seen as
a fraction of the test's bound; an entry "$x$ against $y$" gives instead the measured
departure and its bound in the test's own measure. Property tests were also run at 1000
examples where stated. "Reviewer" marks a value that the reviewing agent reproduced with
its own calculation; the others were run by the implementer and reviewed as code.

| Row | Reference | Worst / bound | Reviewer |
|---|---|---|---|
| V-A1 | Explicit 3×3×3 sum (2000 random draws); two-tone phasors at $\omega_1+\omega_2$ and $2\omega_1$ by fast Fourier transform (FFT) | 0.30; 4.4e-4 and 3.5e-4 | Reviewed |
| V-A2 | Common rotation about $z$: roots, plane of the fields, each branch's $\mathbf e$ and $\mathbf h$ (1000 examples; 19,002 samples for the fields) | 0.015; 0.0089; 0.0035 (0.0044 over 19,002 samples). Mixing the two fields by 0.1 rad, or scaling them, fails on every sample | Reviewed |
| V-A3 | 3m form from the joint null space of the group's operations (dimension 4); invariance under the threefold axis and the mirror | ≤ 0.016; a forbidden $d_{11}$ departs from invariance by 0.17 (threefold axis) and 0.23 (mirror), over 1e6 times the bound | Rotation identity reproduced |
| V-A4 | $d_{31}\ne d_{15}$ refused by name; `symmetrise=True` gives the symmetric part and records its defect | Exact | Reviewed |
| V-M1 | $n^{-2}$ an eigenvalue of $Q\varepsilon^{-1}Q$ with $\varepsilon\mathbf e$ its eigenvector; plane-wave Maxwell equations; unit flux; uniaxial $n_o$, $n_e$ and $n(\theta)$; isotropic pair; flux selection where both extraordinary roots share a sign; forward gaps 0 to 1e-3 ω/c at $\mathbf q=0$ and oblique | eigenvalue 0.042, eigenvector 0.032; Maxwell 0.019; unit flux 0.10; uniaxial 0.004; isotropic pair ≤ 0.023; flux selection 0.043; gap sweep ≤ 0.010 | An independent 3×3 wave-equation construction agreed to 1e-15; $K$, $C$ and $G$ re-derived entry by entry |
| V-M1, Berreman | Curl equations written out per component (256 samples, propagating and evanescent); $GK$ symmetric; $\psi^\dagger G\psi=4S_z$; isotropic $K^2=k_z^2$ | curl 0.056; symmetry 0.082; flux 0.010; isotropic 0.063 | As above |
| V-M2 | Left vectors $v_j^\dagger G/(4w_j)$ against the inverted eigenvector matrix, $n_e-n_o=10^{-6}$ | 0.027 | Reviewed |
| V-M3 | $\lvert\mathbf e\rvert^2=1/n$ and the drive $\omega\widetilde P/(2\varepsilon_0cn)$, isotropic, $\mathbf q=0$ | Exact; 0.031 | Reviewed |
| V-M4 | Imaginary part of the recomputed eigenvectors after one phase is removed | Exactly zero. The second half of the test checks the eigensolver library, not this solver | Reviewed |
| V-M5 | Forward rows of $L_+C$ from the inverted eigenvector matrix against `source_map` | 0.050 (≤ 3.3 $\epsilon_{\rm mach}\,{\rm cond}$ over 19,000 samples, bound 128) | Ritz pairs prototyped and checked by the reviewer |
| V-M6 | Per sample: $\varepsilon_0c\,{\rm Re}(a^\dagger\partial_za)=-\tfrac\omega2{\rm Im}(\widetilde{\mathbf E}^*\cdot\widetilde{\mathbf P})$; total over 12 populated bins of a 512-point grid, dispersive biaxial, $\chi^{(2)}$ and Kerr | 0.023; total 2.4e-16 relative against a bound of 7.9e-11. A non-Kleinman tensor gives 9.6e-3 | Identities re-derived |
| V-K2 | Two-tone $\omega$ and $3\omega$ phasors against Appendix C.2; the sum, zero, and $+3/4$ without the third-harmonic product | 6.1e-4, 7.2e-4; 3.9e-4; 3.9e-4 | Identities re-derived |
| V-G1 | Random signs per sample and branch on a 5 × 7 grid (700–900 nm, $\lvert k_x\rvert\le0.2\,\omega/c$), tilted dispersive uniaxial crystal | Byte-identical tables; the solver's signs differed from the rule's on 50 % of entries; least $\lvert\hat{\mathbf e}_j\cdot\hat{\mathbf e}_j^{\rm a}\rvert$ 0.988 | Byte identity and the sign bound along a walk reproduced |
| V-G2 | The anchor's own signs reversed (three sign sets); $F_Ea$ and $F_Ha$ for fixed amplitudes | Byte-identical | As above |
| V-G3 | Isotropic medium; uniaxial at $\theta=0$; axis 3 mrad from $z$ with a 10 mrad cone; synthetic crossing, pair and tangency of $n_e-n_o$; a dispersive biaxial axis sweeping through the cone between samples | Each refused, naming direction and frequency; admitted at 13 mrad and refused at 11 mrad (cone 10, margin 2) | The residual limit below confirmed by the reviewer's probes |
| V-G6 | Closed-form type I angle; a sum-frequency angle; interior tangency; endpoint; near miss; pair of crossings; BBO type I at 800 nm against optmat's 29.226° | 3.1e-14 rad against 2.2e-12; tangency located to 3.3–4.7e-8 rad against 8.9e-7; a pair of crossings at a depth of 1.3 $\sigma$ within 1.3e-9 rad; BBO 29.2256° (±0.002°) | Angle to 1e-14 rad, walk-off to 1e-15 rad, group delay to 3e-11, slope to 3e-10; BBO 29.22561° and walk-off 67.8 mrad |
| §4.11 limits | Manley–Rowe and intensity under strong depletion; sinc² against the ODE at $\Delta kL\in\{0,\pm3.2,\pm10\}$; $\cosh^2(gL)$; cascaded phase at $\Delta kL=\pm200$; coupled-wave coefficients against the projected equation (`quadratic_polarisation`, FFT, `source_map`); the value test of `shg_undepleted_intensity` repeats its formula | ≤ 0.012; 0.20–0.82; 0.066; 0.082 (relative error 5.7e-4); 1.9e-3 and 8.3e-4 | Every formula re-derived; $d_{\rm eff}$ of class 3m (ooe, eoe) to 15 digits; projection ratios 1 to 1e-15 |
| Slab | Linear phase against an independent root; sinc² with the leading depletion term; net flux, rotated biaxial at oblique $\mathbf q$, 1.13 % conversion; backward flux against $I^2$; first-order harmonic against $K$ and $C$ typed from §4.2; the $\chi^{(2)}_{zxx}$ phase of §4.6 at 1e-4 rad, with and without the rectified field | 7e-15 and 5e-14 against 1.1e-11; ≤ 0.17; 6.4e-16 relative against 2e-7; 1.8e-5 against 4e-3; 6.4e-9 to 2.7e-8 relative against 1.2e-6; 3.1e-6 and 6.9e-6 relative against 1e-3 | Closed forms re-derived; first-order match to 1e-8; depletion coefficients −2/3 and −2.09526 reproduced. The flux test runs the boundary-value solver at a tolerance of 1e-8, not its default 1e-10 (the same fluxes to 1e-15, 2 s against 30 s) |
| §6.8 | The memory table | 2.4 % against the table's two-figure rounding (5 %) | Table recomputed |

The energy identity (V-M6) cannot see an error that keeps $\mathbf P$ the gradient of
some potential, such as a Kerr term evaluated on the transverse field only or a tensor
left unrotated; the Kerr case was tried and passes V-M6. Those errors should be caught
by V-A1 to V-A3 and the projected-equation test of §4.11, and in Phase 2 by V-K1; this
was not confirmed by a failing test in Phase 0.

**Measurement 1 — the omitted longitudinal feedback (§4.6, Q3).** Slab reference
against the forward model (the plane-wave coupled equations of the two forward branches
at $\omega$ and $2\omega$, with depletion), $\gamma=\chi^{(2)}=2d$, intensity the pumped
branch's axial flux inside the crystal. Cases: the $\chi^{(2)}_{zxx}$-only tensor of §4.6
(principal permittivities 2.25, 2.10, 2.40 at 1 µm and 2.30, 2.15, 2.50 at 0.5 µm,
$x$-polarised pump, internal angle 0–20° in the $xz$ and $yz$ planes); and a negative
uniaxial crystal with BBO-like birefringence ($n_o$, $n_e$ = 1.6606, 1.5444 at 800 nm and
1.6932, 1.5675 at 400 nm, quoted from memory and not checked; not BBO), optic axis 50°
from the slab normal, ordinary pump, wave normal 50–70° from the axis, with one seeded
random Kleinman tensor and with 300 random tensors (local formulas only, at 0°).

The phase that the forward model omits is a local rate proportional to $\gamma^2I$ and to
length: checked over $I$ = 28–2829 GW/cm², $\gamma$ = 1–16 pm/V at $\mathbf q=0$, and $L$
= 5–42 µm in three cases, constant to 1e-3. At $\mathbf q=0$ the slab reproduces the
closed forms of §4.6 to a relative 6.7e-7 (the $2\omega$ route) and 1.5e-6 (with the
rectified field), at phases of 4.4e-5 and 1.0e-4 rad; the forward model gives zero there.
The driven $E_z(2\omega)$ is 93–100 % of the omitted phase and the backward cascade the
rest. The table gives rates per unit: they are scaled from runs at $\gamma=4$ pm/V and
126–544 GW/cm², not run at 10 GW/cm².

| Case, $\chi^{(2)}=1$ pm/V, 10 GW/cm² | Omitted phase (rad/mm) | The same at $d=1$ pm/V |
|---|---|---|
| $\chi^{(2)}_{zxx}$ only, 0–20°, $xz$ and $yz$ planes | 1.9–2.5e-5 | 7.7e-5 to 9.8e-5 |
| $\chi^{(2)}_{zxx}$ only, $\mathbf q=0$, with the rectified field ($\varepsilon_{zz}(0)=4$, illustrative) | 4.7e-5 | 1.9e-4 |
| BBO-like, the seeded tensor, 0–20° | 1.06–1.16e-6 | 4.2–4.6e-6 |
| BBO-like, 300 random tensors at 0°: median, largest | 5.4e-6, 3.0e-5 | 2.2e-5, 1.2e-4 |

At 100 GW/cm² every figure is ten times larger. As a fraction of the long-crystal forward
cascade it is a few per cent for a typical tensor (median 3.4 %, above 100 % in 6 % of
the 300 draws), so the manual should state the absolute rate. No real crystal tensor and
no checked dispersion data were used, and geometries near phase matching, degeneracy or
grazing incidence were not tested. The slab was solved at a length of 10.5 µm for the
angle tables, with a solver check (tolerances 1e-9 and 1e-10 give the same phase).

**Measurement 2 — the batched eigenproblem rate (§6.8).** `forward_branches` on per-sample
inputs: a rotated biaxial crystal (principal permittivities 2.20, 2.40, 2.70 at 800 nm,
each times $1+0.02(\omega/\omega_0)^2$), $\omega$ uniform over 0.6–1.6 of the 800 nm
value, $\mathbf q$ uniform over $|\mathbf q|\le0.4\,\omega/c$. Machine: Apple M5 Max, 18
logical CPUs (6 performance and 12 efficiency cores), 64 GiB, macOS, Python 3.14, NumPy
2.5.2 with Apple Accelerate; one thread (process CPU time equal to wall time in every
call). **The machine was shared with other jobs** (one-minute load average 3.3–4.1 in the
quoted run).

| Samples | Samples per call | Best of 3 (s) | Rate (samples/s) | Worst / best |
|---|---|---|---|---|
| 1e4 | 1e4 | 0.077 | 1.29e5 | 1.01 |
| 1e5 | 1e5 | 0.769 | 1.30e5 | 1.01 |
| 1e6 | 1e6 | 7.699 | 1.30e5 | 1.01 |
| 1e6 | 2.5e5 | 7.686 | 1.30e5 | 1.01 |

`forward_branches` solves 1.3e5 samples/s on one thread, flat from 1e4 to 1e6 samples per
call and unchanged when 1e6 samples are split into calls of 2.5e5. Three runs at loads of
3–12 gave this rate; one at a load of 13–15 gave 1.0e5. By arithmetic, 5e5 samples take
4 s and 1.3e8 about 17 min single-threaded, in tiles of at most a few 1e6 samples (1.3 kB
per sample at peak). Threads, the degeneracy check and the gauge were not timed.

**Measurement 3 — an incommensurate carrier on the existing envelope route (§4.9, Q4).** A
mode-averaged argon capillary (75 µm radius, 1 bar, 5 cm), a Gaussian pulse at 800 nm (30
fs, 50 µJ, B-integral, the accumulated nonlinear phase, about 0.7), band 150 nm to 3 µm,
third-harmonic Kerr term on; fixed steps (200 without a collar, 2500 with the collar,
which the route refuses to take in 200 explicit steps). Requested windows of 133.9, 189.4
and 267.9 fs put the input's edge field $r$ at 1e-3, 1e-6 and 1e-12 of the peak. Three
carriers per window: the pulse's own (`given`), the nearest multiple of $2\pi/T$ (`on`)
and a quarter step off (`quarter`); each repeated with the Kerr term off. Each run is
compared with a run on a window twice as long with the same $\omega_0$, inside the
requested window. No code was changed: the grid takes an explicit $\omega_0$, time step
and collar.

| Configuration, $r=10^{-3}$, fundamental band, $z=L$ | given | on | quarter | given − on |
|---|---|---|---|---|
| No collar, no absorber | 1.55e-4 | 6.09e-4 | 2.29e-4 | 6.7e-4 |
| Collar grid, no absorber | 2.3e-8 | 8.9e-8 | 1.15e-7 | 1.0e-7 |
| Collar and absorber, 2500 steps | 4.46e-5 | 4.46e-5 | 4.46e-5 | 3.95e-8 |
| Collar and absorber, 5000 steps | 4.46e-5 | 4.46e-5 | 4.46e-5 | 3.95e-8 |

(Errors relative to the pulse's peak in the band. All four rows are the reviewer's own
runs; the data files hold the implementer's runs without a collar and with collar and
absorber at 2500 steps.) Without collar or absorber every run errs, against the window
twice as long, by an amount of the order of $r$ at the window's edge, and the grid's
$\omega_0$ changes that error: at $r=10^{-3}$ the third-harmonic band errs by 1.7e-4 of
its peak with $\omega_0$ at the pulse's carrier, 2.2e-3 with $\omega_0$ on the lattice and
5.4e-4 a quarter step off (fundamental: 1.5e-4, 6.1e-4, 2.3e-4), scaling with $r$ down to
1e-6. This is linear: it is present at the input and unchanged with the Kerr term off, and
is consistent with moving $\omega_0$ putting the pulse's carrier between frequency
samples. The given run's own residual is not a carrier-phase wrap but the error any
periodic window has at its edge, of order 0.1–0.2 $r$. With the grid's default collar and
the route's default absorber the carrier-dependent part falls below 4e-8 of either band's
peak inside the requested window (below 1e-10 at the smaller edge fields; 1.0e-7 with the
collar alone), consistent with the wrap then sitting where the field is 2e-5 of the peak
instead of 1e-3 (the period grows from 133.9 to 167.4 fs); what remains, 4.5e-5 at
$r=10^{-3}$ and 1e-8 at $r=10^{-6}$, is the absorber's own carrier-independent error at
the window edge (about 4.5 % of the edge field at the 1e-3 window and 1 % at 1e-6). The
effect §4.9 describes, the jump of the nonlinear carrier term, is predicted at $r^3$
(about 2e-9) and was not resolved, so §4.9's formula is neither confirmed nor refuted.
Moving $\omega_0$ onto the lattice is harmless with the default collar and absorber for
the one weakly nonlinear pulse tested, and costs an error of order $r$ without it. Not
tested: plasma, multimode or spatial routes, field grids, strongly broadened pulses, and
the $\chi^{(2)}$ envelope products of §4.9, which do not exist yet.

**Data.** The raw numbers are HDF5 files kept outside the repository, each recording the
script, the commit, the state of the working tree, the command and the parameters, with
the meaning and unit of every dataset: `longitudinal_feedback-20261210T173839Z.h5`,
`eigen_rate-20261210T174123Z.h5` and `carrier_lattice-20261210T174123Z.h5`, all written at
commit d70f8f41 with a clean tree. They are reproduced by `python -m
benchmarks.sep0008_phase0.<script> <directory>` (measurement 1 also needs `tests` on the
Python path, for the slab reference); the runs took 114 s, 50 s and 8 s. Files from
earlier runs of the same scripts at 17655054 and 7cdc5f25 are superseded. In
`carrier_lattice-20261210T174123Z.h5` the `predicted_wrap` column of the collar rows uses
the field at the requested window's edge, not at the grid's edge, and is wrong; it is not
quoted here. The script now writes the column as not applicable for collar rows, but the
recorded file keeps the wrong values. In `longitudinal_feedback-20261210T173839Z.h5` some
per-branch rows hold `nan` and values of order 1e-37 where the quantity is zero or
undefined; they are residue, not results.

#### Sources checked

- The 3m tensor form was derived as the joint null space of the class's operations and
  checked by the invariance test. The comment cites Boyd, *Nonlinear Optics*, 4th ed.
  (Elsevier, 2020), §1.5, doi:10.1016/c2015-0-05510-1, which was not checked against
  the book's figure itself. The axis choice (mirror normal to $x$, $d_{11}=0$) agrees
  with Banks et al., J. Opt. Soc. Am. B 19, 102 (2002), doi:10.1364/josab.19.000102.
- The BBO type I angle at 800 nm, 29.226°, is held to optmat's own tolerance of 0.002° in
  optmat's `tests/solid/test_crystals.py`, read there; 29.22561° was reproduced with
  optmat 0.10.0's BBO models. No BBO or LBO tensor coefficient was transcribed.
- The uniaxial walk-off closed form was derived from the index ellipsoid; the citation to
  Boyd (3rd ed., §2.3) is from memory and was not re-read.
- The BBO-like indices of measurement 1 were quoted from memory and not checked.
- Issue #957 (no linear loss on the crystal route) was checked to exist and be open.
- Every other formula (§4.2 to §4.4, §4.6, §4.11, Appendix C.2, the slab's closed forms)
  was re-derived by the implementer and again by the reviewer; none was transcribed. The
  closed-form optic axes were derived by the implementer and checked as correct by the
  reviewer.

#### Limitations

- **No route.** `CrystalFrame`, `CrystalLaunch`, `Simulation.from_crystal`, the mask and
  `CrystalRoute` are Phase 1's. No kernel, backend or output change was made.
- **No manual page or tutorial.** `AGENTS.md` asks that new functionality be described in
  the manual; §11 puts the manual page and the second-harmonic generation (SHG) tutorial
  in Phase 1. Phase 0's public names are documented in their docstrings and the API
  reference only.
- **`from_angles`** with three Euler angles is not provided; the proposal names no
  convention.
- **No value for any Appendix E threshold** (Q10).
- **The degeneracy check is not a proof** for an arbitrary index model. Every interval
  is searched, but the bounded minimiser returns one local minimum per interval. An
  excursion is missed when another local minimum of the same quantity captures the
  search (an end towards which the quantity falls, a deeper or wider dip, or a flat
  stretch on which the minimiser settles where its first steps land). In practice it sees
  features wider than about a quarter of a sample spacing; narrower ones need more band
  samples. The uniaxial exemption compares the samples and the interval midpoints only.
- **The phase-matching helper's search has the same kind of limit,** as its docstring
  states: a zero at which $|\Delta k|$ stays within $\sigma$ over the scan is not resolved
  (a pair of them is one tangential zero); brentq, SciPy's bracketing root finder,
  returns one zero of a bracket holding
  three or more; an excursion beyond zero inside a bracket whose ends have opposite signs
  is not searched; a bounded search returns one local minimum per bracket, so an
  excursion is missed when another local minimum, an end of the bracket or a flat
  stretch (one over which $\Delta k$ changes by no more than $2\sigma$) captures the
  search; and of two extrema of one sign within half a step only the lower is kept.
  `n_scan` is to be chosen against the structure of $\Delta k$.
- **A known limit of the endpoint rule** (*Deviations*): an endpoint can lie far from any
  zero when the tolerance is comparable with the range of $\Delta k$, and raising the
  tolerance can remove an endpoint beside a crossing. When the tolerance lies within the
  top few per cent of a neighbouring extremum of $|\Delta k|$, an endpoint's presence
  depends on the number of scan samples (finding F8).
- **A flat stretch of $\Delta k$ within $\sigma$ of zero** with samples of one sign on
  both sides returns nothing: neither a tangential zero nor a refusal. This needs a
  dispersionless principal index, so it is artificial; the helper's docstring states it.
- **optmat models.** The wavelength range is checked directly, but a gap between optmat's
  qualified intervals, and an absorption that a transparent optmat model drops, are
  refused only through optmat's range warning, which optmat raises once per model outside
  a run and once per evaluation context inside one. A model that has warned before is
  then accepted silently (pinned by a test; Q15). The filter that turns the warning into
  a refusal is process-wide and not thread-safe.
- **The measurements:** the rate was timed on a shared machine; measurement 1 used no
  real crystal tensor and indices quoted from memory; measurement 3 used one weakly
  nonlinear pulse.
- **Checks not done:** V-M5 note 2; the output parts of V-G1 and V-G2; BBO's
  zero-birefringence wavelength (V-G3 case 4); V-A5.
- **Weaker tests than they read:** the second half of V-M4 checks the eigensolver
  library, not this solver; the value test of `shg_undepleted_intensity` repeats its
  formula.
- **Behaviour left as it is:** a complex $\chi^{(3)}$ given as a NumPy complex scalar is
  truncated to its real part with only a warning in `kerr_polarisation` and
  `CrystalMedium`, and a Python complex or a 0-d complex array raises `TypeError`, not
  `CrystalError`; `source_map` does not validate a hand-built branch table; `symmetrise`
  given as a NumPy boolean is refused; an argument of the wrong object type (in
  `d_lab`, `source_map` or `apply_gauge`, for example) can raise `TypeError` or
  `AttributeError`; the memory model refuses NumPy integers for `transverse_axes`; a
  NumPy RuntimeWarning precedes the refusal of `omega_min` = 1e-300; the walk-off at a
  zero on a biaxial optic axis is undefined; `CrystalMedium`, `CrystalOrientation` and
  `ForwardBranches` compare by identity, not by value; the range refusal names the
  wavelength, not $\omega$; refusal messages print whole arrays.
- **Not run on Windows:** the Windows branch of `eigen_rate.py`, which reads the
  machine's memory, was not executed.
- **The medium test tier** gains 13 cases, about 21 s locally, against a budget that may
  only go down; whether the lane stays under it is measurable only on continuous
  integration.
- **The measurement data** carry the two faults named under *Verification*.
- **`source_map` takes $\omega$ again,** and a branch table does not carry the $\omega$
  and $\mathbf q$ it was solved at, so a different $\omega$ rescales the map silently (for
  Phase 1).

#### Open questions

- **Q3 — Forward accuracy.** Phase 0 gives measured rates for the cases tested, not a
  bound (measurement 1): 1.9–2.5e-5 rad/mm for the $\chi^{(2)}_{zxx}$-only case at 10
  GW/cm² and $\chi^{(2)}=1$ pm/V, a median of 5.4e-6 and at most 3.0e-5 rad/mm for random
  Kleinman tensors in one BBO-like geometry, scaling as $\gamma^2IL$. Whether this is
  small enough, and so whether the manual states the limitation or the local feedback
  becomes a follow-up, is the author's decision, before Phase 1's V-N9. Proposed: the
  manual quotes the absolute rate per (pm/V)² and per GW/cm², not a fraction of the
  cascade. The slab reference does not include the rectified field unless asked, and
  refuses it off $\mathbf q=0$.
- **Q4 — Carrier lattice (Phase 0 part).** Answered as far as measured (measurement 3):
  moving $\omega_0$ costs an error of order $r$ without a collar and nothing resolved with
  the default collar and absorber, for one pulse; §4.9's own formula was not resolved.
  Open for the author: whether §5.5 keeps "construction moves $\omega_0$" (findings F15 to
  F17). Phase 2 owns the envelope products.
- **Q10 — Threshold values (Appendix E).** Owner: the author and the maintainers; the
  mask's from the Phase 1 measurements (Q3). Phase 0 used these test values:

  | Threshold | Argument | Test values |
  |---|---|---|
  | Symmetry tolerance of the tensor | `CrystalMedium(symmetry_tolerance=)` | 1e-12; 1e-3 in V-A4, whose tensor has a defect of 0.13 |
  | Cutoff fraction of the mask | none (no mask) | — |
  | Separation margin of the mask | `forward_branches(separation_margin=)`, units of $\omega/c$ | 1e-3; 0.1 in a refusal test; the helper's internal 1e-3 |
  | Angular margin | `check_no_degeneracy(angular_margin=)`, with `cone_half_angle` | 2 mrad, with a 10 mrad cone |
  | Anchor sign tolerance | `anchor_signs(tolerance=)`, `apply_gauge(anchor_tolerance=)`, in (0, 1/2) | 1e-3 (the test anchor's nearest component is 0.297 from the threshold) |
  | Sign ambiguity bound | `apply_gauge(sign_bound=)`, in (0, 1) | 0.5 (least value on the test grid 0.988) |
  | Tangential tolerance | `crystal_phase_matching(tangential_tolerance=)`, rad/m, above $\sigma$ | 1; 1.2e3, 2e3 and 3e3 in tests of the tolerance band, 5e5 and 2e6 in tests of a tolerance comparable with the range of $\Delta k$ ($\sigma$ = 1.26e-6 rad/m for BBO at 800 nm) |
  | Birefringence tolerance and sampling density | `check_no_degeneracy(birefringence_tolerance=, n_band_samples=)` | 1e-6; 2, 4 and 16 samples |
  | Phase-error bound of the longitudinal feedback | none | measured instead (Q3) |
  | Transverse product margin | none | Phase 1 |
  | Warning level of the mask diagnostic | none | Phase 1 |

  Two tolerances outside Appendix E are internal constants: the real-root tolerance,
  1e-9 ω/c (F2), and the root finders' stopping rules.
- **Q11 — Findings F1 to F18.** Owner: the author, at the next revision of Part I, which
  is still a draft. Each proposes a change; F1, F3 to F9, F12, F13, F16 and F18 change a
  rule or what is admitted or reported, the others its wording.
- **Q12 — Implementation before acceptance.** Owner: the maintainers, at acceptance.
  Phase 0 was implemented while the proposal was a draft. At acceptance the header's
  Status and Implementation are set; if Part I changes first, Phase 0's code follows it
  in Phase 1.
- **Q13 — Phase 0 decisions to confirm.** Owner: the author, before Phase 1. The
  convention of `from_wave_normal`; thresholds as required arguments without defaults;
  the slab reference's scope (two harmonics, matched linear half-spaces, the rectified
  field optional and at $\mathbf q=0$ only); V-M2, V-M3 and V-M4 in Phase 0; the signed
  separation (F1); the uniaxial exemption (F4); the Ritz solver (F3); signs of $\Delta k$
  decided against $\sigma$ (F18); exactly three permittivity models; the requirement of
  an exactly symmetric permittivity; the endpoint rule.
- **Q14 — Inconsistent constants.** `solprop.constants` gives
  $\mu_0\varepsilon_0c^2-1=1.2\times10^{-12}$ (rounded tabulated values), visible to any
  rounding-level comparison that mixes $\omega/c$ with $\omega\sqrt{\mu_0\varepsilon_0}$.
  Destination: an issue, for the maintainers. Minimal example:
  `from solprop.constants import C, EPS0, MU0; print(MU0 * EPS0 * C**2 - 1)`.
- **Q15 — Range and absorption of optmat models.** Destination: a Phase 1 issue. A
  side-effect-free query on `GlassIndex` and `OptmatGlass` (the qualified intervals, and
  the absorption a transparent adapter drops) would let `CrystalMedium` refuse both cases
  directly; then the pinning test becomes a refusal test.

**Resolution after the report (2026-12-11).** Chris Brahms, the contributor revising this
SEP, decided the findings and the questions above, and Part I was revised to match (Part
III, entry of 2026-12-11). This paragraph was drafted by Claude (Fable 5.2), an AI. The
author's and the maintainers' confirmation is still to come.

- *Adopted as proposed:* F2 (the mask's cutoff fraction covers the evanescent root), F3
  (stated as a property of the solver, not as an algorithm), F4, F5, F6, F9, F13, F14,
  F15, F17 and F18.
- *F1:* the signed separation stays. *F7:* the refusal stays and is stated as
  conservative. *F8:* the endpoint rule and its dependence on scan density are accepted
  as documented behaviour.
- *F10:* §5.1 names each wave's group delay and the angular sensitivity; Phase 1 adds
  $\partial^2\Delta k/\partial\theta^2$ at each zero. *F11:* the labels are root order;
  Phase 1 adds polarisation-following labels, shared with the naming of the launch and
  the frame. *F12:* the refusal is restricted to the components up to the deciding one;
  Phase 1 changes the code.
- *F16:* the envelope route requires a grid with a collar, and an envelope grid without
  one is refused.
- *Q3:* the omitted longitudinal feedback stays a stated limitation, with the absolute
  rate in the manual; from Phase 1 construction reports a closed-form estimate of it as
  an equivalent nonlinear index; including it is the follow-up
  [#1008](https://github.com/LupoLab/solprop/issues/1008).
- *Q13:* the decisions listed there are confirmed. The convention of `from_wave_normal`
  was checked against references 19 and 20 of §13. Phase 1 adds
  `CrystalMedium.uniaxial`, defaults for the public constructor's thresholds, and the
  crystal length as an argument of the phase-matching helper.
- *Q14* is [#1009](https://github.com/LupoLab/solprop/issues/1009) and *Q15* is
  [#1010](https://github.com/LupoLab/solprop/issues/1010).
- *Still open:* Q10 (the threshold values) and Q12 (acceptance).

#### Cost

Lines at commit 3384c45b, after the corrections, counted with the rules of `poe size`
(code, docstrings, comments), excluding blank lines:

| Part | Code | Docstrings (public, private) | Comments |
|---|---|---|---|
| `solprop.crystal` (8 modules) | 1578 | 1813, 138 | 99 |
| `solprop.nonlinear.quadratic` | 29 | 87, 5 | 3 |
| Total, new modules | 1607 | 1900, 143 | 102 |

The shared validation module `solprop._validation` gains 59 lines and loses 4; the
corrections moved the crystal modules' own input checks into it. Tests add 6817 lines and
remove 2 (the slab reference 396, builders 178, the rest test files), and the
measurement scripts add 1899; these figures include blank lines (without them, 5909 and
1706). `solprop.exceptions`, the package registrations, the layers figure and the
documentation rows add a few tens of lines. Against §6.10 (physics: 900–1400 lines of
code), the physics alone is about 1610, above the estimate. Most of the excess is in the
degeneracy check and the phase-matching helper, whose searches grew when their gaps were
found (370 and 357 lines of code). The docstrings, 2043 lines, are already within the
whole proposal's 1600–2400; the tests, 6817 lines with blank lines (5909 without), are
above the upper end of its 4000–6000, in Phase 0 alone.

#### Handoff to Phase 1

- **`forward_branches` must gain a non-raising form** that returns a mask of admitted
  samples with the roots and fields where admitted, and the reason elsewhere; one
  offending sample now refuses the whole call, which a mask builder cannot use.
- **Units, normalisation and conventions that a later phase could get wrong:**
  - $\mathbf P^{(2)}=2\varepsilon_0\,d\,(E_x^2,E_y^2,E_z^2,2E_yE_z,2E_xE_z,2E_xE_y)^T$
    with the 3×6 $d$ in m/V, Kleinman-symmetric; `form="chi2"` halves the input.
    The six products are in Voigt order (xx, yy, zz, yz, xz, xy). The Kerr term is
    $\mathbf P^{(3)}=\varepsilon_0\chi^{(3)}(\mathbf E\cdot\mathbf E)\mathbf E$ on the
    full three-component field, $\chi^{(3)}$ in m²/V².
    The measurement tables use $\gamma=\chi^{(2)}=2d$: every rate quoted per
    (pm/V)² of $\chi^{(2)}$ is four times smaller than per (pm/V)² of $d$.
  - Intensity is the axial flux inside the crystal, $\tfrac12\varepsilon_0c|a|^2$ per
    branch at equal-flux normalisation, with no Fresnel factor; at an angle it is the
    flux through $z={\rm const}$, not the intensity along the ray.
  - The crystal code derives $\mu_0$ and $Z_0$ from `EPS0` and `C`; the slab reference
    uses the tabulated `MU0`, so a comparison between them is valid only to about
    1e-12 relative, far below the model's error.
  - Branch 0 is the slow branch (larger $k_z$); `GAUGE_RULE` is
    `"sep8-slow-first-anchor-xyz-1"`; `apply_gauge` needs the anchor at $\mathbf q=0$
    and a slow-first table with positive axial flux in every column. The order is
    continuous only where `check_no_degeneracy` has passed, which must run first (F13).
  - `branch_coupling` is keyword-only, `e_3` first in the contraction.
  - The Berreman state is $\psi=(E_x,E_y,H_x,H_y)$ with $\mathbf E$ in V/m and $\mathbf H$
    in A/m, for fields varying as $\exp(i(k_xx+k_yy-\omega t))$ (the optics sign
    convention); $\psi^\dagger G\psi=4S_z$.
  - `ForwardBranches.electric` is dimensionless with $\tfrac12(\mathbf e_j\times\mathbf
    h_j)_z=\varepsilon_0c/2$, and `magnetic` is in siemens; `source_map` is
    $\tfrac{\omega}{2\varepsilon_0c}F_E^T$ in 1/F.
- **The frame's reference frequency stays the physical carrier** if construction moves
  $\omega_0$ (F17), and the move needs the collar (F16).
- **The per-call finiteness check of `quadratic_polarisation`** should move to the
  route's boundary if the function is called inside the reference backend's stage loop.
- **Translation cost:** the eigenproblem rate above; the degeneracy check costs about
  85–110 model evaluations per band sample; the phase-matching helper about 31 solver
  calls per scan sample (494 calls at 16 samples, 1959 at 64; 0.11 s and 0.42 s in the
  implementer's runs on a loaded machine).
- **The memory model** counts only the allocations of §6.8; grid vectors, output buffers
  and the fine grid are for the memory ledger.
- **The slab reference** refuses a degenerate forward pair, so it cannot run an
  isotropic medium or $\varepsilon_{xx}=\varepsilon_{yy}$ at $\mathbf q=0$. Its length
  matters: when $4k_1L$ is a multiple of $2\pi$ the backward harmonic, whose mismatch is
  $4k_1$, cancels over the slab (5 µm at $n=1.5$, $\lambda=1$ µm). The tests use 5.25 µm,
  where it is largest; 20 µm was tried first and needed too many mesh nodes.
- **Phase 1 still owes:** V-M5 note 2; the output parts of V-G1 and V-G2; V-N9 against
  measurement 1; an issue for each of Q14 and Q15; a decision on `source_map` and the
  branch table's $\omega$ and $\mathbf q$ (*Limitations*); and the items the final review
  assigned to Phase 1: the behaviour listed under *Limitations*, the second half of
  V-M4, the slab reference's refusal of a degenerate forward pair and the weak first
  assertions of its linear test, an untested claim at $\mathbf q\ne0$ in the degeneracy
  check, a loose bound in its on-axis test, and the phase-matching helper's search of
  each interval twice.
- **For the maintainers:** whether `benchmarks/sep0008_phase0/` stays in the tree, since
  the benchmarks README keeps campaign harnesses outside the repository; the scripts
  import the slab reference from `tests`.
- **Issues owed now:** the intermittent native row test (*Verification*). The native
  build in the environment used needed a workaround for its Fortran toolchain, for which
  issue #999 is open.

#### Corrections after the final review

A whole-branch review by a separate AI agent, Fable 5.2 (AI), read every module of the
package and the slab reference at commit 4a437b82; it sampled the tests and did not read
them in full. It checked
the branch end to end by an independent calculation. For a crystal of class 3m with type I
(ooe) mixing at $\theta=0.5$, $\phi=0.3$, $\psi=0.4$, it coded $d_{\rm eff}$, the walk-off
and the phase-matching angle by hand and compared them with the chain medium, branches,
gauge and coupling: the coupling agreed to 1.3e-14 relative, its sign included, the
walk-off to 1e-16 rad and the angle to 2.7e-15 rad. The first-order projected
second-harmonic generation agreed with the slab reference at normal and oblique
incidence to 2.3–4.6e-5 relative, which is the depletion at a conversion of 5.7e-5. The
order and sign rule, applied to tables of 41 × 21 × 21 samples from 1.6 µm to 350 nm in a
uniaxial and a biaxial crystal, gave bit-identical tables under random sign flips, with no
jump between neighbouring samples. Every convention it traced (the tensor and its Voigt
order, the permittivity, the branch table and its normalisation, $\omega$ and the angles,
the sign of $\Delta k$, $\mu_0$ and $Z_0$) was consistent across modules, and it found no
pair of compensating errors. It did not test whether a transverse-only Kerr term or an
unrotated tensor fails a named test, so that sentence under *Verification* stands.

It found no error of physics. The corrections made after it, at commits a1e49826 to
3384c45b:

- Complex array input is refused by name in every module; in four it had been truncated to
  its real part with only a NumPy warning. The checks are shared helpers in
  `solprop._validation`.
- Some arguments of the wrong type are now validated (`symmetrise`, `source`,
  `chi3_source`, `symmetry_tolerance`, and the two angles of `check_no_degeneracy`), and
  the statement of what `CrystalError` covers was reworded to say that an argument of
  another type altogether may raise `TypeError` or `AttributeError`.
- A branch table compares and hashes by identity, as the medium and orientation do; a
  failed Cholesky step in `forward_branches` is refused as `CrystalError`, naming the
  sample.
- The phase-matching helper's endpoint class follows one rule, stated under *Deviations*.
  Measured by the agent that made the correction: a monotonic or constant $\Delta k$
  inside the tolerance band gives an endpoint at each end (for a constant $\Delta k$, at
  every scan density tried, 8 to 100 samples); raising the tolerance until no sample lies
  beyond it can remove an endpoint beside a crossing; an endpoint can lie far from any
  zero when the tolerance is comparable with the range of $\Delta k$, and carries its
  residual.
- The test that kills the non-equivalent surviving mutant was added.
- Three refusal tests of the gauge now pin which refusal fired.
- `kerr_polarisation` and `quadratic_polarisation` are deliberately left out of the
  session namespace `solprop.sol`, as array-level functions that a route calls, and are
  recorded in that test's table of exclusions; the first full-suite failure under
  *Verification* is resolved.
- The phase-matching tests were brought inside the fast tier: the file's serial time fell
  from 95.9 s to 57.0 s, with 13 dense cases moved to the medium tier.
- References to the development process were removed from the tests and the measurement
  scripts.
- The measurement scripts no longer write a fixed statement that the machine was shared
  (it is a command-line option), and `eigen_rate.py` no longer depends on a macOS-only
  query; it was run on macOS only.
- The collar rows' predicted-wrap column is corrected in the script; the data file
  already recorded keeps its wrong column (*Verification*).
- `crystal_phase_matching(omegas=)` was renamed `omega_pair=`, so that `omegas` keeps one
  meaning, the three frequencies of `coupled_wave_derivative`.
- Smaller corrections: shared test builders, the axis name `n_optic_axes`, two wrong
  comments of the degeneracy check, an underived claim in a slab test reworded as a
  measurement, and ordinal and column fixes in the scripts' printouts.

The corrections were re-reviewed by the same AI reviewer, which found no remaining error
beyond the open items listed under *Limitations*. It probed 31 array arguments of the
package and of the quadratic polarisation with complex, NaN and infinite input, with
warnings turned into errors: each was refused as `CrystalError` naming the argument. It
ran 112 phase-matching cases through the helper before and after the change of the
endpoint rule: the results were identical in every field, apart from the intended
changes for a constant or monotonic $\Delta k$ inside the tolerance band.

### Phase 1 report

This report is written in parts, as Phase 1 is built. Each part says what it covers.
The last, *The entry point and the closing record*, also gives the record of the whole
phase: its departures from Part I, its findings, the validation record and the
corrections proposed to Part I.

#### Physics follow-ups

This part was drafted by Opus 5.5 (AI) from the commits, the tests and the measurements
recorded while the work was done. It is for the author and the maintainers to check.
Section numbers (§) and test identifiers are those of Part I as revised on 2026-12-11.

##### Scope

- What Phase 1 needs from the kernel-independent physics of Phase 0 (§11, Phase 1, *Also
  builds*, and the Phase 0 *Handoff*): a sample mask that does not raise, branch tables
  that record where they were solved, the stated uniaxial case, the revised anchor rule,
  polarisation-following labels, the phase-matching helper's length, curvature and
  labels, and the estimate of the omitted longitudinal feedback. Implemented on
  2026-12-11 by Opus 5.5 (AI) for Chris Brahms, the contributor revising this SEP.
- Branch `feature/sep-0008-quadratic-crystal-optics`, after the Part I revision merged at
  1ec722d6. The commits of this part run from 938f8eec to 837a28d4, followed by the
  final revision of this record. Commits interleaved with them that add the plane-wave
  grid, the thresholds container, the moving frame, the route's tables and its operator
  (f361c09e, 76342de5, 01f62c36, 3bf65f89, 596e3e00, 9a132752, f4638358, 222e750e,
  5313d0e3, 0da8040a) belong to later parts of this report.
- Files changed: `solprop.crystal`, its tests, `solprop.exceptions`
  (`SignAmbiguityError`), the slab reference (`tests/oracles/crystal_slab.py`), the test
  builders, the package's registrations, the `crystal/` row of
  `docs/dev/architecture.md` and changelog fragments. No kernel, backend, translation,
  output or driver code changed in this part, and no frozen seam table.
- **The proposal is still not accepted** (Q12).

##### Delivered

- `branches.py`:
  - `ForwardBranches` gains `omega` (rad/s), `k_x` and `k_y` (rad/m): read-only float64
    copies of the inputs, broadcast to the batch shape.
  - `source_map(branches)` loses its `omega` argument and takes $\omega$ from the table.
    It refuses an $\omega$ that is complex, not finite, not positive or of the wrong
    shape, naming the sample.
  - `masked_branches(permittivity, omega, k_x, k_y, *, separation_margin,
    cutoff_fraction)` returns `MaskedBranches(admitted, reason, branches)`. It is the
    non-raising form of `forward_branches` that the Phase 0 *Handoff* asked for. Each
    sample gets one reason, the first it fails in the order evanescent, below cutoff,
    crowded: `BRANCH_ADMITTED` (0), `BRANCH_EVANESCENT` (1), `BRANCH_BELOW_CUTOFF` (2),
    `BRANCH_CROWDED` (3). Off the mask `k_z`, `electric` and `magnetic` are exactly zero,
    while $\omega$ and $\mathbf q$ are recorded everywhere. Only malformed arguments
    refuse the whole call. On the mask the result equals `forward_branches` bit for bit.
  - `forward_branches` is unchanged in behaviour, order of checks and messages.
- `medium.py`: `CrystalMedium.optic_class` (`"biaxial"`, `"uniaxial"` or `"isotropic"`,
  by the identity of the principal models) and `CrystalMedium.uniaxial(*, ordinary,
  extraordinary, chi2, form, source, symmetry_tolerance, symmetrise=False, chi3=None,
  chi3_source=None)`, which passes one model object for principal axes 1 and 2.
- `gauge.py`:
  - `anchor_signs` follows §6.3 part 3 as revised: the sign is set by the first
    component clearly above half the largest, and the column is refused only when a
    component before that one lies within the tolerance of the threshold.
  - `apply_gauge(branches, anchor, *, anchor_tolerance, sign_bound, admitted=None)`
    gauges a masked table. Off the mask a sample is returned unchanged and is not judged
    by the per-sample checks (positive $\omega$, slow first, a non-vanishing column,
    positive axial flux, the sign bound). Shape, real type and finiteness are still
    checked over the whole table, so no NaN passes through.
  - The anchor is checked to lie at $\mathbf q=0$ on its recorded coordinates, exactly.
    The arrays returned are read-only, and `k_z`, `omega`, `k_x` and `k_y` are copies.
  - An admitted sample whose field is too near orthogonal to the anchor's for the sign
    bound is refused with `SignAmbiguityError`, a `CrystalError` that carries the
    sample's index in the batch, the branch and the cosine, with the message unchanged.
  - In `check_no_degeneracy` the pair of principal axes 1 and 2 is exempt from the
    birefringence search exactly when `optic_class` is `"uniaxial"`. A pair found
    equal at every band sample is refused with a hint to state the uniaxial case.
  - `GAUGE_RULE` is unchanged, `"sep8-slow-first-anchor-xyz-1"`: the revised rule gives
    the same signs wherever the earlier one admitted a column (*Findings*).
- `labels.py` (new): `BranchLabel` (`"ordinary"`, `"extraordinary"`, `"in_plane"`,
  `"out_of_plane"`), `LabelRule(family, direction, labels)`, `label_rule(medium,
  orientation, *, plane_normal_axis=None)` and `root_of_label(rule, electric, label)`.
  The rule's direction is the optic axis of a uniaxial crystal, or the normal of the
  principal plane of a biaxial one, in the laboratory frame. The ordinary branch is the
  one with the smaller $|\hat{\mathbf e}\cdot\hat{\mathbf c}|$, and the out-of-plane
  branch the one with the larger $|\hat{\mathbf e}\cdot\hat{\mathbf n}|$. Where a column
  vanishes (off the mask) or the two projections tie, branch 0 takes the first label.
- `phase_matching.py`:
  - `crystal_phase_matching(medium, *, omega_pair, branches, interval, phi=0.0, length,
    tangential_fraction, n_scan)`. `tangential_tolerance` is removed. The tolerance is
    `tangential_fraction` $\cdot\pi/L$ in rad/m, refused unless it lies in
    $(\sigma,\infty)$, and the refusal names the length and the fraction.
  - `branches` takes three root indices, as before, or three labels.
  - `PhaseMatch(theta, kind, mismatch, branches, labels, walk_off, group_delay,
    mismatch_slope, mismatch_curvature)`. `branches` is each wave's root index at the
    zero. `labels` holds the labels asked for, or `None`.
  - `mismatch_curvature` is $\partial^2\Delta k/\partial\theta^2$, a centred second
    difference with a step of 1e-3 rad.
  - With labels, every quantity (the scan, the root finding, the slope, the curvature,
    the walk-off and the group delay at $\omega(1\pm h)$) selects each label's root at
    its own angle and frequency.
- `feedback.py` (new): `longitudinal_feedback_index(medium, orientation, *, omega,
  separation_margin)` returns, per forward branch at $\mathbf q=0$ in slow-first order,
  $n_{2,j}=-2D_{z,j}^2/(\varepsilon_0c\,\varepsilon_{zz}(2\omega))$ in m²/W, with
  $D_{z,j}=\sum_{kl}d_{zkl}e_{j,k}e_{j,l}$ from the laboratory tensor and the equal-flux
  field. The phase rate is $(\omega/c)\,n_{2,j}I$ at the axial flux $I$. A second
  harmonic outside a model's range is refused by name before anything is evaluated.
  (As first built; since 2026-12-12 it returns this longitudinal part, the
  backward-harmonic cascade and their total, *Amendments after the closing record* in the fifth part.)
- The slab reference derives $\mu_0=1/(\varepsilon_0c^2)$ instead of importing the
  tabulated `MU0`, as the crystal code already did.
- Tests:
  - new files `tests/crystal/test_crystal_labels.py` and
    `tests/crystal/test_crystal_feedback.py`;
  - additions to the tests of the branches, gauge, degeneracy check, medium and
    phase-matching helper;
  - the three tests that Phase 0 listed as weaker than they read, rewritten (*Verification*).
- Registration and records: `labels` and `feedback` in the package, its `__all__`, the
  layers figure and the API reference's row. Four changelog fragments, each
  `sep-0008-` followed by: `masked-branches.added`, `uniaxial-medium.added`,
  `branch-labels.added` and `longitudinal-feedback-index.added`. As `solprop.crystal`
  has not been released, the interface changes of this part are written into Phase 0's
  pending fragments `sep-0008-crystal-branches.added`, `sep-0008-crystal-gauge.added`
  and `sep-0008-crystal-phase-matching.added`, which describe the interface as it is.

##### Choices where Part I is silent or needs changing

Six choices were made for this part where Part I leaves the point open or says
something else. Each is listed with the wording Part I would need. Part I is unchanged.

1. **The cutoff fraction (§4.5 condition 2, Appendix E).** Part I says the fraction "has
   no exact definition yet". A sample now fails condition 2 when either forward root has
   $k_{z,j}\le f\,\omega/c$, with $f\ge0$ the `cutoff_fraction`. Its units are those of
   the separation margin, $\omega/c$, not a fraction of each branch's own cutoff. A
   forward-flux root with $k_z\le0$ is therefore off the mask for every $f$, while
   `forward_branches`, which has no cutoff, still admits such a root. The comparison
   uses the eigensolver's roots, the same ones the separation uses, not the returned
   Ritz values (*Findings*). Wording Part I would need, in §4.5 condition 2: "both
   forward roots are real and exceed $f\,\omega/c$, with $f\ge0$ the cutoff fraction in
   units of $\omega/c$; a forward-flux root at or below zero is off the mask for every
   $f$". The clause "and the fraction has no exact definition yet" would go, and
   Appendix E's row would give the same definition.
2. **The uniaxial case is stated by object identity (§5.2, §6.3 part 1).** A medium is
   uniaxial exactly when the models of principal axes 1 and 2 are the same object, which
   `CrystalMedium.uniaxial` guarantees. Phase 0's recognition by equality at the band
   samples and interval midpoints is removed, and with it its blind spot between
   samples. A medium with two equal but distinct models is biaxial. If the pair is equal
   at every band sample, the birefringence check refuses it with a hint naming
   `CrystalMedium.uniaxial` and principal axis 3 as the optic axis. If the equal pair is
   not (1, 2), the hint adds that the principal axes must be relabelled. Wording Part I
   would need:
   - §5.2: "A uniaxial crystal passes one model object for principal axes 1 and 2, as
     the constructor `CrystalMedium.uniaxial(ordinary=..., extraordinary=..., ...)`
     does; its optic axis is principal axis 3. Two models equal in value but distinct as
     objects make a biaxial medium." This replaces "passes its ordinary model twice"
     and "Phase 1 adds ... `CrystalMedium.uniaxial(n_o, n_e, ...)`".
   - §6.3 part 1, third bullet: "The pair is exempt exactly when the medium is stated
     uniaxial (§5.2). It is never recognised by value." This replaces the two sentences
     on Phase 0's recognition and Phase 1's constructor.
3. **`source_map` takes its frequency from the branch table.** The table records the
   $\omega$ and $\mathbf q$ it was solved at, and `source_map(branches)` reads $\omega$
   from it, so a table can no longer be mapped at another frequency. Part I does not
   name `source_map`'s arguments and needs no change. This settles the last item of
   Phase 0's *Limitations* and the decision its *Handoff* left open.
4. **The label names and the plane rule (§5.4 *Labels*, §6.3 part 2).** The labels are
   `"ordinary"` and `"extraordinary"` in a uniaxial crystal, and `"in_plane"` and
   `"out_of_plane"` in a principal plane of a biaxial crystal. Each is decided by the
   projection of the branch's $\mathbf e$ on one direction: the optic axis, or the
   normal of the plane. In the helper a biaxial wave normal is in a principal plane when
   $|\sin\phi|\le10^{-12}$ (the plane of axes 1 and 3, normal axis 2) or
   $|\cos\phi|\le10^{-12}$ (the plane of axes 2 and 3, normal axis 1). Any other $\phi$
   is refused, and so is a label of the other family. `label_rule` takes
   `plane_normal_axis` where the plane is ambiguous, as for a wave normal along axis 3.
   Wording Part I would need, in §5.4 *Labels*: "...in-plane and out-of-plane
   (`in_plane`, `out_of_plane`) in a principal plane of a biaxial crystal, decided by
   the projection of $\mathbf e$ on the optic axis or on the plane's normal; the helper
   takes $\phi$ within $10^{-12}$ of a multiple of $\pi/2$ as a principal plane". §5.2's
   branch-aware helpers of the launch (`ordinary`, `extraordinary`, `slow`, `fast`)
   would need the two in-plane names too, if the launch is to use the same naming
   (§6.3 part 2).
5. **No defaults for the thresholds yet (§5.5, Appendix E, §11).** §11 has Phase 1
   build the defaults of the public constructor's thresholds. They are set from Phase
   1's measurements, which need the propagator, so this part gives none. Every
   threshold, the new `cutoff_fraction` and `tangential_fraction` included, is a
   required keyword argument. Part I needs no change; the item stays open.
6. **The helper still searches each interval twice.** Making it search once (a Phase 0
   deferred minor, *Handoff*) would halve a cost of 0.1 to 0.4 s and puts the search's
   tuned behaviour at risk. It is not done. Part I needs no change.

**Now delivered.** $\partial^2\Delta k/\partial\theta^2$ at each zero, the
polarisation-following labels and the crystal length as an argument of the helper are
delivered. So are `CrystalMedium.uniaxial` and the restricted anchor refusal. Where §5.4,
§6.3 parts 1 to 3 and §11 say "Phase 1 adds" or "Phase 1 changes the code" for these,
the present tense would now be right.

##### Findings

- **The revised anchor rule (F12, §6.3 part 3).**
  - *What changed.* Only components up to and including the deciding one can refuse a
    column. Each is compared with the threshold, half the largest magnitude, within the
    tolerance.
  - *Same signs.* Wherever the earlier rule admitted a column, no component was within
    the tolerance of the threshold. So the first component above half is also the first
    clearly above it, and the sign is the same. A property test checks this against an
    independent copy of the earlier rule (*Verification*). The identifier `GAUGE_RULE`
    is therefore unchanged.
  - *Observation from one probe, not a proof.* At $\mathbf q=0$ the transverse parts of
    the two anchor columns are orthogonal. If one column has $|e_x|/|e_y|$ near 1/2,
    with $x$ before its decider $y$, the other has $|e_y|/|e_x|$ near 1/2, with $y$
    after its decider $x$. The revised rule admits the second column, but both rules
    refuse the first, so the anchor is refused either way. The revision therefore
    admits essentially no physical anchor that the earlier rule refused; it matters for
    hand-built columns such as $(1,0.5,0.5)$. Anchors whose eigen-polarisation azimuth
    lies near $\arctan(1/2)$ or $\arctan 2$ from laboratory $x$ stay refused. The remedy
    for a user is the roll angle `psi` of `from_wave_normal`.
  - *The probe.* A uniaxial crystal ($n_o=1.7$, $n_e=1.5$, one-pole models), 800 nm,
    `from_wave_normal(0.5, 0.3, psi)`, tolerance 1e-3.
    - At `psi` $=\arctan(1/2)$ the normalised columns are $(-0.5,-1,0)$ and
      $(1,-0.5,-0.037)$. The first is refused by both rules, naming its $x$ component.
    - At `psi` $=\arctan(1/2)+0.01$ and at 0.2 both rules give the same signs.
- **The old anchor test on $h_z$ refused every solved table at $\mathbf q\neq0$.** A
  solved table at $\mathbf q\ne0$ always has one branch whose transverse $\mathbf e$ is
  normal to $\mathbf q$, and so a nonzero $h_z$. Example: the ordinary column of a
  uniaxial cut at $k_x=0.1\,\omega/c$ has $h_z=2.07\times10^{-4}$ S, while the
  extraordinary column has $h_z=0$ exactly. Phase 0 called the test "necessary, not
  sufficient"; only a hand-built table could pass it off $\mathbf q=0$. The anchor is
  now checked on its recorded $k_x$ and $k_y$, exactly.
- **The mask compares the eigensolver's roots (§4.5).** The cutoff and the separation
  are decided on the roots of the batched general eigensolver, before the Ritz step, not
  on the returned `k_z`. The two differ by rounding times the conditioning, measured at
  about 4e-16 relative, so an admitted sample can return a `k_z` at or just below
  $f\,\omega/c$; the docstrings say so.
  - A forward-flux root with negative $k_z$ is off the mask for every $f$, but
    `forward_branches` admits it.
  - Example: Phase 0's flux-selection crystal ($n_o=2$, $n_e=1.5$, optic axis at 45° in
    the $xz$ plane). Beyond $k_x\approx1.69\,\omega/c$ both extraordinary roots are
    negative, the forward one included. At $k_x=1.75\,\omega/c$ they are $-0.25$ and
    $-0.73$ (units of $\omega/c$) in closed form.
  - `forward_branches` admits that sample, with the roots to 4.0e-16 relative against a
    bound of 5.1e-13. `masked_branches` puts it below the cutoff at $f=0$ and $f=0.5$.
  - §4.5's own example ($k_x=1.8811\,\omega/c$, forward roots $+0.2673$ and $-0.4227$)
    is put below the cutoff by the mask, at the same two fractions, and refused by
    `forward_branches` for its separation.
- **The masked gauge refuses an ambiguous admitted sample (§6.3 part 4).**
  - The sign bound applies to every admitted sample.
  - Near an optic axis the branch fields turn quickly with $\mathbf q$, and an admitted
    sample can lie far from its anchor's direction. On a scan in $k_x$ of a tilted
    dispersive uniaxial crystal at 750 nm (`from_wave_normal(0.5, 0.3, 0.2)`, anchor at
    800 nm), the sample at $k_x=-0.9$ (units of $\omega/c$ at 800 nm) is admitted, and
    its two branches have cosines of magnitude 0.257 and 0.164 to their anchor vectors. The
    gauge refused it at a sign bound of 0.5. The scan of the test was moved to start at
    $-0.6\,\omega/c$.
  - This is §6.3 part 4 as written: a run whose domain contains such a sample is
    refused. How far the degeneracy check's angular margin keeps such samples out of an
    admitted domain was not measured.
- **Labels (§5.4, §6.3 part 2).**
  - *The rule.* A branch's label is decided by the projection of its unit $\mathbf e$
    on the rule's direction (above).
  - *Out of the plane.* In a biaxial principal plane, a transverse wave vector out of
    the plane turns the two polarisations away from in-plane and out-of-plane. Near an
    optic axis they turn by about $\tfrac12\arctan(|q_{\rm out}|/(k|\delta|))$, with
    $\delta$ the in-plane angle from the axis and $k$ the branch's wavenumber. This is
    the bisector rule of the two planes through $\mathbf k$ and the optic axes.
  - *Measured.* Principal indices 1.5, 1.6, 1.7, $\phi=0$, the optic axis at 0.83228
    rad:

    | $\theta$ | $k_y/k_0$ | $\lvert\hat{\mathbf e}\cdot\hat{\mathbf n}\rvert$ | $\cos(\alpha/2)$ |
    |---|---|---|---|
    | 0.80 | ±0.05 | 0.9267 | 0.9270 |
    | 0.83 | ±0.05 | 0.7311 | 0.7324 |
    | on the axis | ±0.01 | 0.7047 | 0.7071 |

    Here $\hat{\mathbf n}$ is the normal axis, $k_0=\omega/c$ and $\alpha$ is the angle
    of the estimate. The largest departure from the estimate is 0.0024, on the axis.
    Away from the axis ($\theta=0.5$ and 1.2, $|k_y|\le0.05\,k_0$) the root index is that
    of $\mathbf q=0$ and $|\hat{\mathbf e}\cdot\hat{\mathbf n}|\ge0.99878$.
  - *Consequence.* Over a grid of $\mathbf q$ the labels are meaningful only away from
    the optic axes; no continuous label exists around a conical point. For a run this is
    guaranteed by the degeneracy check of §6.3 part 1, which keeps the optic axes out of
    the domain's cone of directions (§4.5).
  - *Root order named the wrong process.* In the synthetic biaxial case of the helper's
    tests, the process is in_plane + out_of_plane → in_plane for second-harmonic
    generation (SHG), with principal indices (1.50, 1.602, 1.70) at $\omega$ and (1.55,
    1.60, 1.65) at $2\omega$. The optic axes are at 0.8088 rad ($2\omega$) and 0.8422
    rad ($\omega$), and the labelled zeros at 0.38150 and 1.24031 rad.
    - The root-order triple that matches the labels below the axes, (1, 0, 1), reports
      crossings at 0.38150 rad and at 0.82231 rad. The second lies between the two optic
      axes and is a zero of a different process.
    - The labels report 0.38150 and 1.24031 rad, within 1.3e-13 rad of the closed form.
      This is the hazard of finding F11 that the labels remove.
- **The estimate of the omitted feedback leaves out the rectified field (§4.6, §5.6).**
  The zero-frequency part of $P_z$ drives $E_z(0)=-P_z(0)/(\varepsilon_0\varepsilon_{zz}(0))$
  (open circuit, $\mathbf q=0$), which mixes back at $\omega$ with both orderings.
  - Its contribution has the same sign as the reported one and is
    $2\varepsilon_{zz}(2\omega)/\varepsilon_{zz}(0)$ times it. So the reported value can
    understate the whole omitted phase by more than a factor of two. (As first built
    the reported value was the longitudinal part alone; since 2026-12-12 it also holds
    the backward-harmonic cascade, and the factor multiplies its longitudinal part:
    *Amendments after the closing record*.)
  - It is excluded because $\varepsilon_{zz}(0)$, lattice response included, is not
    given by the optical index models.
  - This agrees with the slab reference's closed form ($1/\varepsilon_{zz}(2\omega)+2/\varepsilon_{zz}(0)$)
    and with measurement 1 of Phase 0: $1+2\cdot2.5/4=2.25$ against $4.7/2.1=2.24$.
  - The reported value reproduces the slab reference for the $\chi^{(2)}_{zxx}$-only
    case of §4.6 to 3.1e-6 relative.
  - Wording Part I would need, in §4.6, in place of "its size has not been assessed in
    this proposal": "it adds $2\varepsilon_{zz}(2\omega)/\varepsilon_{zz}(0)$ times the
    $2\omega$ part, with the same sign; the estimate of §5.6 excludes it, since
    $\varepsilon_{zz}(0)$ is not given by the optical models".
  - The estimate also assumes Kleinman symmetry: a residual defect within
    `symmetry_tolerance` changes the back-mixing by about that relative amount. Its
    docstring says so.
- **The degeneracy check's gap at $\mathbf q\ne0$ (§6.3 part 1).**
  - *The claim.* The Notes of `check_no_degeneracy` said that away from $\mathbf q=0$
    the gap has corrections "of the order of the squared cone angle".
  - *First order, not second.* The two branches at one $\mathbf q$ have different wave
    normals. The resulting correction, relative to the gap, is first order in the cone
    angle $t$, at most about $(n_{\max}-n_{\min})\,t/(2n_{\min})$. The obliquity adds a
    factor of at most $1/\cos t$.
  - *Measured, relative correction against $t^2$.*

    | Crystal (indices) | $t$ | Largest relative correction | Ratio to $t^2$ |
    |---|---|---|---|
    | biaxial 1.5, 1.9, 2.3 | 0.01 | 2.1e-3 | 21 |
    | biaxial 1.5, 1.6, 1.7 | 0.05 | 4.2e-3 | 1.7 |
    | uniaxial 1.6, 1.7, axis 0.5 rad from $z$ | 0.01 | 2.8e-4 | 2.8 |

    Halving $t$ from 0.01 to 0.005 halves the correction (ratio 1.956). Over 3000 random
    draws the correction reached at most 0.96 of the leading-order estimate.
  - *The guarantee is unaffected.* The check refuses on geometry only: an optic axis
    near the cone. Both corrections are relative to the gap, so at $\mathbf q\neq0$ the
    gap vanishes only where a wave normal lies on an optic axis, which the check
    excludes. A separate calculation by an independent quartic solver found the least
    gap over $\mathbf q$ at least the least $\mathbf q=0$ gap over the cone, by a factor
    of 1.0013 to 2.49, in every worst case it constructed.
  - *Also corrected.* The Notes' opening sentence, "the forward pair is flux-orthogonal
    only to about $\epsilon_{\rm mach}\lVert K\rVert/{\rm gap}$", contradicted the Ritz
    solver, whose pair is flux-orthonormal at every gap. It now says that each branch's
    own field is determined only to that accuracy.
- **The slab reference's $\mu_0$.** The slab reference used the tabulated `MU0`, which
  is inconsistent with `EPS0` and `C` at $\mu_0\varepsilon_0c^2-1=1.2\times10^{-12}$
  (#1009). It shifted the slab's roots by 6.0e-13 relative, which a phase test at
  $k_zL\approx51$ rad sees as 3.05e-11 rad (3.08e-11 measured). The reference now
  derives $\mu_0$, and its tests do the same. No tolerance was changed. Margins (departure over bound), before and after:

  | Test | Before | After |
  |---|---|---|
  | linear slab, Poynting flux at each $z$ | 0.00496 | 0.00148 |
  | linear slab, phase of branch 0 / branch 1 | 0.00062 / 0.00448 | 0.0025 / 0.0089 |
  | net flux, Kleinman tensor | 0.00673 | 0.00187 |
  | $\chi^{(2)}_{zxx}$ local phase | 0.00116 | 0.00117 |
  | first-order harmonic, oblique | 0.0218 | 0.0218 |

  This supersedes the Phase 0 statements (*Decisions*, *Handoff*) that the slab
  reference uses the tabulated $\mu_0$.
- **The Phase 0 measurement scripts are no longer in the tree.** The scripts were taken out at 749df8b3: `benchmarks/sep0008_phase0/`
  (`longitudinal_feedback.py`, `eigen_rate.py`, `carrier_lattice.py`, `record.py`). The
  reason is that the benchmarks README keeps campaign harnesses with the project's
  development records, not in the repository, and the scripts imported the slab
  reference from `tests`. The paths that the Phase 0 report gives for them (*Delivered*,
  *Data*, *Handoff*) and its command `python -m benchmarks.sep0008_phase0.<script>` no
  longer exist in the tree. The recorded data files are unaffected.

**Superseded text of the Phase 0 report.** The Phase 0 report is left as written. The
following parts of it no longer describe the code:

- in *Decisions*, the order and sign rule: `anchor_signs` "refusing a column with any
  component within the tolerance" and the anchor test on $h_z$;
- in *Decisions*, the threshold argument `tangential_tolerance`;
- in the table of Q10, the rows of the tangential tolerance
  (`crystal_phase_matching(tangential_tolerance=)`) and of the cutoff fraction ("none
  (no mask)");
- in *Limitations*, "`source_map` takes $\omega$ again";
- in the *Handoff*, the non-raising form of `forward_branches`.

What replaces each is under *Delivered* and *Choices* above. Appendix E's row of the
tangential tolerance still holds: the fraction has no value, and the tests pass
`length` and `tangential_fraction` as test values.

##### Verification

**Tests, their references and measured errors.** "Worst / bound" is the largest
departure seen as a fraction of the test's bound; "$x$ against $y$" gives the departure
and the bound in the test's own measure. Every test of this part is in the fast tier.

| Unit | Test and reference | Worst / bound |
|---|---|---|
| Branch table | $\omega$, $\mathbf q$ recorded as given, read-only, not shared with the caller; `source_map` against $\omega/(2\varepsilon_0c)F_E^T$ per sample | Exact |
| Mask | Equal to `forward_branches` where admitted; each reason in order; no field and no NaN off the mask; zero-dimensional input and no admitted sample; the negative forward root against its closed form; the cutoff inclusive at the computed root (1.4999999999999998 for $n=1.5$); a property test over wide, near-index and tilted uniaxial samples near the extraordinary turning point, with five fixed examples for the rare reasons | Exact; 4.0e-16 against 5.1e-13 relative |
| Anchor rule | Components after the decider ignored; refusal before the decider; agreement with an independent copy of the earlier rule (property test, tolerances 1e-3 to 0.4) | Exact |
| Masked gauge | A masked table of 2 frequencies by a $k_x$ scan equals the gauge of its admitted samples alone; each per-sample check skipped off the mask; a non-finite entry refused anywhere | Byte-identical |
| Uniaxial case | `CrystalMedium.uniaxial` against the $(o,o,e)$ medium; seven identity patterns of `optic_class`; equal but distinct models refused with the hint; a pair equal at every sample and midpoint but 1e-3 apart between them refused | Exact |
| Labels | Root of each label against closed-form indices: uniaxial at $\mathbf q=0$ and oblique, principal planes on both sides of an optic axis, 13 roll angles, wave normal along axis 3; $q$ out of the plane against $\cos(\alpha/2)$ | Roots 0.0019–0.0055; out of plane 0.0024 against 0.005 |
| Length and curvature | Curvature against a closed form at the noncritical zero and against a five-point difference of the closed-form $\Delta k$ at a type I crossing; evenness under reflection about $\pi/2$; tangential against near miss at $f\pi/L$ ± a margin; the documented example against an mpmath second derivative | 1.65e-7 and 1.99e-7 against 1e-5 relative; 0.011 against 13.4 rad/m; −1653123.1 against −1653123.6 rad/m per rad² |
| Labelled helper | Labels against root order in negative and positive uniaxial crystals; crossings and the labelled slope across an optic axis in both principal planes; group delay where a label's root index changes between $\omega(1\pm h)$ | Exact; 2.3e-14 to 1.1e-13 rad against 2.7e-11; slope 2.3e-4 against 0.15 rad/m per rad (root order jumps by 1.26e6); group delay 2.0e-11 against 3.7e-9 relative |
| Feedback estimate | Closed form of the $\chi^{(2)}_{zxx}$-only case; the slab reference; scaling with the tensor; independence of the roll angle; never positive (property test); a time-domain construction (`quadratic_polarisation` on 16 time samples, FFT phasors, $E_z(2\omega)$ from §4.2, projection by `source_map`) | 3.2e-4; 3.1e-6 against 1e-3 relative; 0.022; ≤ 9.8e-4; —; 3.1e-4 |
| V-M4 | Each returned branch is an eigenvector of the impedance-scaled $K$: $\lVert K\psi_j-k_{z,j}\psi_j\rVert\le\gamma_{64}\lVert K\rVert\lvert\psi_j\rvert$, on random biaxial samples and on 8 samples whose wave vector lies on an optic axis at $\mathbf q\ne0$ | 0.05; on the axis 0.049 (200 seeds) |
| On-axis roots | Coincident roots on an optic axis, now bounded by $\gamma_{64}\lVert K\rVert$ without the eigenvector conditioning | 0.036 (400 crystals) |
| Gap at $\mathbf q\ne0$ | The forward gap against the Fresnel gap at the mean wave normal, with the first-order correction (property test, 3000 draws), and the halving of the correction with $t$ | 0.64 (median 0.21); ratio 1.956 against 2 ± 0.25 |
| Slab, linear | The Poynting flux of the returned fields at every $z$, with two forward modes present, against $\tfrac12\varepsilon_0c\sum|a|^2$ | 0.0015 |
| §4.11, SHG | `shg_undepleted_intensity` against the integrated SHG equations at a conversion of 1e-8, $\Delta kL\in\{0,2,\pm3.2,\pm10\}$, with the depletion coefficient computed in the test | 0.66, 0.70, 0.80, 0.80, 0.19, 0.19 |

The three tests that Phase 0 listed as weaker than they read are replaced.

- The second half of V-M4, which checked the eigensolver library, now checks the
  solver's own vectors.
- The linear slab test now checks the flux of the fields. Its three earlier assertions
  held by construction whatever the solver did.
- The value test of `shg_undepleted_intensity`, which repeated its formula, now
  integrates the equations. It replaces the earlier sinc² test with a bound 100 times
  tighter.

Each test group was checked against at least one deliberate error in the code (a
mutant), and its tests failed on it. Mutants that survived and were argued equivalent:

- in the helper, one rule direction for all angles: the direction does not change with
  $\theta$ at `psi` $=0$;
- in V-M4, the real part of a complex eigenvector with a random phase: still an
  eigenvector of its real root;
- in the on-axis root test, the general eigensolver's roots and a forward subspace
  turned by 1e-10 rad: second order in the subspace error.

Not distinguished by any test: `<` against `<=` at the cutoff, an equality that rounding
decides. Coverage: each module of the package is at 100 % of statements and branches
(`branches.py` 194 statements, `gauge.py` 266, `labels.py` 87, `medium.py` 145,
`phase_matching.py` 252, `feedback.py` 31). Run: `tests/crystal` and
`tests/nonlinear/test_quadratic.py`, 729 passed, at commit 9a132752.

**Branch check.** Run once at commit 9a132752 by Claude (AI) on a laptop shared with
other jobs:

- The full suite, `pytest -n auto -q` with the repository's default options (the slow,
  GPU and benchmark lanes deselected): 22061 passed, 58 skipped, 5 expected failures and
  **1 failed**, in 11 min 52 s. The failure was the doctest of `masked_branches`. Its
  example passed `k_x` as a NumPy scalar (`np.float64`), not a zero-dimensional array,
  and the run-time type check refused it: "parameter k_x=np.float64(...) violates type
  hint Float[ndarray, '...']". That check is installed by `tests/conftest.py`, so it is
  active whenever any module under `tests/` is in the session; a run of the doctests
  alone does not load it and so does not exercise the check. The example is fixed: it
  passes `np.asarray(...)` (commit 79716b9a), and the doctests of the package pass in
  one session with `tests/crystal/test_crystal_package.py`. The function was right.
- The medium tier of `tests/crystal`, `pytest -n auto -m medium`: 15 passed in 20.1 s.
  All 15 are Phase 0's; this part adds no medium test, and its tests of
  `tests/crystal` take 18.5 s with `-n auto` (714 passed).
- `tests/test_seps.py`, `tests/test_api_reference.py` and the package test: passed.
  `codespell` on this document, `poe docstrings` and `poe changelog-check`: each exited
  0.
- After the corrections of this part (the example above, the refusal wording and units,
  `SignAmbiguityError`, the fragments), the full suite again at commit 837a28d4 with
  this record's final text, same options and machine: 22092 passed, 58 skipped and 5
  expected failures, none failed, in 11 min 21 s. `tests/crystal` with the package's
  doctests: every module of `solprop.crystal` at 100 % of statements and branches.

##### Not done

- **Threshold defaults** (choice 5): they wait for Phase 1's measurements (Q10).
- **The helper's double search** (choice 6).
- **The behaviour items of Phase 0's *Limitations*** remain as listed there, except
  that `source_map` now checks the table's $\omega$ and names a sample in its refusal,
  and a table records its $\omega$ and $\mathbf q$.
- **V-M4 near a degeneracy at $\mathbf q\ne0$** other than on an optic axis is not
  sampled: the random samples have an eigenvector condition number of at most 2.6. The
  on-axis samples cover the exact double root.

#### The seam

This part was drafted by Opus 5.5 (AI) from the commits, the tests and the measurements
recorded while the work was done, with the numbers marked below rechecked by a probe or a
test run when this record was written. It is for the author and the maintainers to check.
Section numbers (§) and test identifiers are those of Part I as revised on 2026-12-11.

##### Scope

- The translation layer's crystal route (§6.4, §6.5, the seam of §6.7, and the
  translation side of C1 to C9 in §9): the thresholds of a run and the moving frame,
  the plane-wave grid, the route variant and its leaf, the branch tables solved in
  tiles, the dense operator and the constant prefactor, the contract checks, the entry
  point `assemble_crystal`, and a shared builder of crystal test problems. Both
  backends refuse the route by name: no pass executes it in this part. This states the
  seam as this part left it: from the next part of this report on, the reference
  backend executes the route, and the native backend still refuses it by name.
  Implemented on 2026-12-11 by Opus 5.5 (AI) for Chris Brahms, the contributor revising
  this SEP.
- Commits: f361c09e, 76342de5, 01f62c36, 3bf65f89, 596e3e00, 9a132752, f4638358,
  222e750e, 5313d0e3, 0da8040a, df54ee7d, 977c678b, f4faf35d, 1faa4c90, 5a54b131,
  5c8f034e, 9c3702f4, a2e1cb5b, 0cc082cc and e8909d4b, then 045a5d87 to 74ea108b and
  this record. Commits interleaved with them that extract the quadratic contraction
  core and add the reference backend's crystal pass (0c9aec45, 5a1faf73, 60ed8019,
  c2a6678c, 8d8a9e5f, 544afcb3, a05396c6) belong to a later part of this report.
- Files changed: `solprop.crystal` (`thresholds.py` and `frame.py`, new; `labels.py`,
  whose plane-normal refusal is `PlaneNormalRequiredError`, and `__init__.py`'s
  exports), `solprop.grid` (`PlaneWaveGrid`), `solprop.exceptions`
  (`PlaneNormalRequiredError`), `solprop.translate` (`crystal_tables.py`,
  `crystal.py` and `crystal_assembly.py`, new; `routes.py`, `problem.py`, and
  `linop.walk_off_buckets`), the reference backend's `_refuse_unsupported` (one
  case), the frozen seam tables of
  `tests/backends/test_driver.py`, the design pages `kernel-contract.md`, `backends.md`
  and `architecture.md`, the layers figure and changelog fragments. Nothing in `driver/`,
  `output/` or `native/` changed.
- Size: the five new modules hold 2589 lines (`thresholds.py` 290, `frame.py` 392,
  `crystal_tables.py` 377, `crystal.py` 948, `crystal_assembly.py` 582); `routes.py`,
  `problem.py`, `linop.py`, `grid.py` and the backend gained about 700 lines net. The
  new test files and helpers hold about 4000 lines.
- **The proposal is still not accepted** (Q12).

##### Delivered

- `crystal/thresholds.py`: `CrystalThresholds(*, cutoff_fraction, separation_margin,
  angular_margin, birefringence_tolerance, n_band_samples, anchor_tolerance,
  sign_bound, product_margin)`, every field required, each range checked by name
  (`product_margin` in $(0,2/3]$); typed keyword views `masked_keywords()`,
  `gauge_keywords()` and `degeneracy_keywords()` for the Phase 0 functions.
- `crystal/frame.py`: `CrystalFrame.branch(label, *, wavelength, plane_normal_axis=None)`
  and `CrystalFrame.direct(group_delay)`; `frame_group_delay(frame, medium, orientation,
  *, separation_margin)` in s/m (its `plane_normal_axis` keyword was removed after this
  part was first recorded: the frame's field names the plane).
- `grid.PlaneWaveGrid`: no fields; one column at $\mathbf q=+0$, `spectral_weights`
  `[1.0]`, measure `"per_unit_area"` (`PlaneWaveMeasure`); not a `FreeGrid`.
- `exceptions.PlaneNormalRequiredError(CrystalError)`, carrying the candidate `axes`,
  raised by `label_rule` and kept by the frame.
- `translate/crystal_tables.py`: `CrystalTables` (14 fields, validated on construction)
  and `plane_wave_transform(grid, *, z_max, margin)`.
- `translate/routes.py`: `CrystalKind`, `CRYSTAL_KINDS`, `CrystalRoute(kind, transform,
  tables, transverse=None)` in the route union, `crystal_tables_of`; `route_name` gives
  "plane-wave crystal", "line crystal" or "Cartesian crystal"; `transverse_of` reads the
  crystal route's design.
- `translate/crystal.py`: `crystal_columns(space)`, `product_box(space,
  product_margin)`, `degeneracy_cone(medium, orientation, space, *, omega_low,
  omega_high, thresholds)`, `anchor_bin(frame, grid)`, `branch_tiles(medium,
  orientation, grid, space, *, frame, thresholds)` returning `BranchTables(field_map,
  admitted, k_z, anchor_bin)`, `crystal_operator(k_z, admitted, *, omega, active,
  beta1, spectral_rate, transverse_rate, evanescent_rate, z_max, margin)`,
  `crystal_prefactor_values(omega, active, crop_scale)` and `crystal_prefactor(grid,
  n_modes, *, z_max, margin)`; `TILE_SAMPLES = 2**18`.
- `translate/linop.py`: `walk_off_buckets(table, omega, active, *, admitted=None)`.
  (2026-12-13: superseded by the per-channel `active` band of SEP 55, which `main`
  brought in: `walk_off_buckets(table, omega, active)` takes `active` of shape
  `(n_modes, n_omega)`, and the crystal assembly passes the active band within
  `M`, `active_mask[None, :] & admitted`. The `admitted` keyword no longer exists.)
- `translate/problem.py`: the crystal case of the route check, the contract checks of a
  crystal problem, and the public static `PropagationProblem.check_propagator_mode(name,
  stepper)`.
- `translate/crystal_assembly.py`: `assemble_crystal(grid, space, medium, orientation,
  launch, *, frame, thresholds, controller, save_planes, dz_max, dz_init, dz_min=None,
  schedule=None, integrator=None, tableau=DOPRI5, propagator_mode="auto",
  absorber=None, absorber_scheme=..., spatial_absorber=None, stats_spec=None,
  margin=DEFAULT_MARGIN) -> Translation`.
- The reference backend refuses the route with "numpy_ref does not execute the {name}
  route yet"; the native backend, unchanged, refuses it by its type name. (As this part
  left it; see *Scope*.)
- Tests: `tests/backends/crystal_cases.py` builds a validated problem of each kind
  (`make_crystal_problem(kind, *, steps=8, spatial_absorber=None, absorber=None,
  off_mask=False)`), with a launch of known energy on both branches and, for the line
  and Cartesian kinds, a second configuration with in-band samples off the mask.

##### Choices where Part I is silent or needs changing

Each is listed with what Part I says, what the build does and the wording Part I would
need. Part I is unchanged.

1. **A separate entry point (§6.5, §11).** Part I does not say how translation reaches
   the route. `assemble` is built around scalar media (`SpatialMedium`, the scalar frame,
   compiled declared responses, the power-normalised launch and the `FluxPlan`), each
   wrong for a crystal or refused on it. `assemble_crystal` reuses its pieces (the
   masks, `compile_responses` with no declared response, the step limits, the split
   crossing and the validation) rather than the function. Wording for §6.5: "The crystal
   route is assembled by its own entry point, which reuses the shared translation
   pieces; `assemble` is not extended."
2. **The thresholds travel as one record, with no defaults (§5.5, Appendix E).** Part I
   says Phase 1's public constructor carries defaults. The build gives none: every
   threshold of Appendix E that translation uses is a required field of one frozen
   `CrystalThresholds`, which the tables hold so that output can record them. Wording:
   as the *Physics follow-ups* choice 5; the item stays open until the measurements.
3. **The frame (§4.8, §6.3 part 3).** For a branch frame $\beta_1$ is the centred
   difference of the branch's $k_z$ at $\mathbf q=0$ and $\omega_f(1\pm10^{-5})$, the
   branch followed by label or by root order ("slow" is root 0, "fast" root 1). The
   anchor is the active bin nearest $\omega_f$, the lower on a tie, or nearest the
   grid's $\omega_0$ for a direct frame. A frame frequency outside the active band is
   refused. A label frame of a biaxial crystal cut along a principal axis names its
   plane by `plane_normal_axis` on the frame (*Findings*). Wording for §4.8: the step,
   the tie rule and "the frame names the principal plane of an in-plane or out-of-plane
   label where the wave normal lies along a principal axis".
4. **How the plane wave crosses the seam (§6.4 item 7, C8, Q1).** Part I gives the
   separate grid class; it does not say how it crosses. It crosses as a one-node
   transform of kind `"modal"` with no geometry: synthesis the pad scale, identity
   projections, an effective area of 1 m² and a node weight of 1, which exist to satisfy
   the transform's contract and which the route's executor does not read. The crystal
   route carries no power weight on any kind; a spatial absorber on the plane wave is
   refused. Wording for §6.4 item 7: "It crosses the seam as a one-node modal transform
   that the executor does not read; the route's tables carry its one column."
5. **The kinds (§6.5).** `CrystalKind` is `"plane_wave"`, `"line"` or `"cartesian"`,
   derived from the transform: no geometry, a free geometry one sample wide in y, any
   other free geometry. A radial or slab geometry, and a geometry-free transform other
   than the one-node modal one, are refused. Part I needs no change.
6. **What `CrystalTables` holds (§6.5).** Part I lists seven items, the seventh the Kerr
   coefficient. The build stores the field map, the mask, the solved $\mathbf q$ per
   column, the column weights, the product box, the laboratory tensor, the spectral and
   transverse rates, the evanescent cap, $\beta_1$, the anchor bin, the gauge rule, the
   frame and the thresholds. It stores no Kerr coefficient: a medium with χ⁽³⁾ is
   refused by name until Phase 2 (as first built; since *Kerr on field grids* (Phase 2)
   the tables hold `chi3`, a fifteenth field). Neither $k_z$ nor the mask's reason codes
   are stored.
   Wording: replace §6.5's list by the fourteen fields of the `CrystalTables` table of
   `kernel-contract.md`, and item 7 by "(Phase 2) the Kerr coefficient".
7. **The product box and the launch (§5.5, §6.7).** The box is per column and per axis,
   $|k^{(s)}_x|\le f\max|k_x|$ and $|k^{(s)}_y|\le f\max|k_y|$, with $f$ the product
   margin in $(0,2/3]$ (2/3 admitted, the next float refused); on the plane wave it is
   its one column. It is not part of $M$. The launch must be exactly zero off $M$ and
   outside the box; the refusal names the count of such samples and their share of
   $\sum|a|^2$, formed on the launch scaled by its largest magnitude so that a launch of
   1e-300 still states a share of 1.000. The box half is checked before the branch
   tables are built, where the count covers the samples outside the box alone. Wording
   for §5.5: "a launch with any nonzero sample off the mask or outside the product box,
   exactly; the refusal names their count and share".
8. **The degeneracy check's cone (§4.5, §6.3 part 1).** The domain is every direction
   the stored grid can admit, not the product box, because generated light reaches
   admitted samples outside the box. With $\hat q=\sqrt{\max k_x^2+\max k_y^2}$,
   $n_{\rm lo}$ and $n_{\rm hi}$ the least and greatest principal index over the band's
   samples and $f_c$ the cutoff fraction,
   $\theta_c=\min(\arcsin\min(1,\hat qc/(n_{\rm lo}\omega_{\rm lo})),\ \arccos(f_c/n_{\rm hi}))$,
   with $\omega_{\rm lo}$ the lowest active frequency; $\theta_c\ge\pi/2$ is refused;
   the plane wave's cone is 0. One cone serves the band (*Findings* for its cost).
   Wording for §4.5: the formula, and "the domain's cone is set by the lowest active
   frequency".
9. **Tiles (§6.8).** The tables are built in tiles of whole columns, at most
   `TILE_SAMPLES` $=2^{18}$ samples, and are bit-identical for any tile size. Part I
   needs no change.
10. **The operator off the mask (§6.4).** Part I says the rates are folded in "exactly
    as the radial kind folds them in" and that off the mask $D$ is the cap. The radial
    kind has no off-mask sample inside the active band. The build: on $M$,
    $D=-i(k_z-\beta_1\omega)-\tfrac12(\alpha_T+\alpha_S)$; in the band off $M$,
    $D=-\alpha_E-\tfrac12(\alpha_T+\alpha_S)$, real, with no frame term, for both
    branches; outside the band $-\tfrac12\alpha_S$, as the separable operator gives an
    inactive bin. The separable route keeps the frame term on its evanescent samples;
    the crystal state is zero off $M$, so nothing reads the difference. Wording for
    §6.4: the three cases.
11. **The evanescent cap is fixed (§4.5, §6.4).** The crystal route uses
    `solprop.spatial.EVANESCENT_RATE`, 200 1/m, a field rate; `assemble_crystal` takes no
    argument for it. The free routes let a run set `SimulationSettings.evanescent_rate`.
    Part I does not say which holds here. Wording: "the cap is the package's evanescent
    rate; a run setting of it does not reach this route", or the opposite, decided with
    the driver.
12. **The prefactor (§6.4, §6.8).** It is $-i\omega\,{\rm crop}/(2\varepsilon_0c)$ on
    the active band and 0 outside it, per frequency, broadcast over columns and
    branches, with no mask folded in (the field map is zero off $M$). Every seam array
    must be C-contiguous, so it is held as a full complex volume, and `compile_responses`
    keeps a second, `prefactor_constant`: 64 B per column and bin that §6.8 does not
    count (*Findings*). Wording for §6.8: add the prefactor's two volumes, or a per-bin
    prefactor leaf as a contract change.
13. **C2 and C4 on every kind (§6.4 items 1 and 3, §9).** Part I admits the dense
    constant operator "on its line and Cartesian kinds". The build gives every crystal
    kind, the plane wave included, the dense constant operator with no separable record,
    and refuses `propagator_mode="tabulate"` on every kind except under the low-storage
    march. The resolution of `"auto"` is the backend's and is not part of this part.
    Wording for C2 and §6.4 item 1: "on every crystal kind".
14. **C3 (§6.4 item 2).** The exponent budget of a crystal route reads the table's exact
    extremes through `translate.radial.radial_rate_bounds`, and the refusal names "the
    crystal operator's attenuation". As Part I says.
15. **C7 (§6.4 item 6).** `walk_off_buckets` takes the mask: a sample off it is
    unreadable and takes the slowest bucket, as an inactive bin does, and its neighbours
    read one-sided differences. Each column and bin keeps its own bucket, the faster of
    the two branches, as on the free-space kinds; the launch's limit reads the
    occupancy. Part I says the bucket "takes the fastest of the two branches and of the
    transverse columns". Wording: "the faster of the two branches, per column, read on
    the mask". (2026-12-13: the mask now reaches `walk_off_buckets` as SEP 55's
    per-channel `active` band, `active_mask[None, :] & admitted`, with the same
    reading; the `admitted` keyword and its refusals were removed.)
16. **Refusals until a later part (§5.5, §6.5).** Refused by name: any statistic, until
    the route defines them (since *The statistics and output*, those of §6.5 are
    admitted and the rest refused by name); every envelope grid, not only one without a collar, until
    Phase 2; a medium with χ⁽³⁾ (as first built; admitted on field grids since *Kerr on
    field grids* (Phase 2)); any declared response; noise; the polarisation taper;
    a radial or other non-free grid; a spatial absorber on the plane wave; a product
    margin above 2/3; a frame frequency outside the active band; insufficient temporal
    product support (*Findings*). Part I's "missing frame reference for a two-branch
    launch" cannot arise: the frame is a required argument. Wording for §5.5: the
    envelope refusal as "an envelope grid (Phase 2)".
17. **The transverse design (§6.5, SEP 40).** The ramp and the collar reuse SEP 40's
    `resolve_transverse` and `checked_design` with a reference scalar medium: the
    principal index model with the least index at the frame's frequency (for a direct
    frame, the grid's $\omega_0$), which gives the widest propagating cone. A test
    confirms that the design reads only the grid and the medium's `index`. The design is
    qualified for SEP 40's scalar reflection; a birefringent crystal's reflection off
    the ramp is not qualified. Wording for §6.5: say so.
18. **The backends' refusal (§6.7, C9).** Both refuse before `validate_run` and before
    allocating, as this part left them (see *Scope*). Part I needs no change.
19. **C6 (§6.4 item 5).** Part I names five backend modules and the native Python layer.
    A survey of every `separable` and `geometry` predicate in `translate/` and
    `backends/` found more, by module: in `translate/`, `routes.py`, `problem.py`
    (changed: the route check, the power weight, the free-separable rule, the
    tabulated propagator, the exponent budget and the collar crossing), `linop.py`
    (`delta_phi`, `phi_rate` and `unitary_phase` take their constant branch;
    `walk_off_buckets` changed), `responses.py`, `flux.py`, `assembly.py`, `modal.py`,
    `coupling.py` (the plane metric), `spatial.py` and `stage.py`; in `backends/`,
    `numpy_ref/backend.py` (`_propagator_mode`, `_refuse_unsupported`), `memory.py`,
    `ledger.py` (which would read a crystal problem as a linear modal run), `records.py`,
    `session.py`, `spatial.py`, `exponential.py`, `node_chunk.py`, `populations.py`, and
    in `numpy_ref/`, `workspace.py`, `session_parts.py`, `statistics.py` and `source.py`.
    The plane wave meets every predicate written as `geometry is None` on the modal
    branch. One predicate needs care beyond C6: the reference's free-space source treats
    a single response stage as "no nonlinearity", and a crystal problem has exactly one
    stage. The native Python layer was not surveyed. Wording for C6: name the modules,
    and add "a predicate on `geometry is None` meets the plane wave".
20. **The seam's tables (§6.7 *Process*).** `ROUTE_VARIANT_FIELDS`, a new
    `CRYSTAL_TABLES_FIELDS` and `CRYSTAL_KINDS` are frozen in
    `tests/backends/test_driver.py`, and `tests/translate/test_problem.py` checks the
    `CrystalTables` table of `kernel-contract.md` against the dataclass both ways.

##### Findings

- **The cutoff fraction acts as a maximum wave-normal angle (§4.5, Appendix E, Q10).**
  The cone of choice 8 is set by the lowest active frequency, and the active band
  reaches below the requested one: for a requested 0.4 to 2 µm it is 0.366 to 3.84 µm.
  - *The case.* Uniaxial, $n_o=1.66$, $n_e=1.55$, constant indices, optic axis 29° from
    $z$, sample spacing 2 µm, angular margin 0.05 rad, cutoff fraction 0.05. The cone is
    38.3° on a line grid and 61.2° on a square Cartesian grid, so the run is refused.
  - *What clears it.* By the cone and the margin alone: a spacing above 2.81 µm (line)
    or 3.98 µm (Cartesian), or a cutoff fraction above 1.490; at 1.50 the cone is 25.4°.
    These numbers were rechecked with `degeneracy_cone` for this record (the cone at
    spacings 2.80/2.82 µm and 3.97/3.99 µm, and at fractions 1.49/1.4905).
  - *Why.* Once the grid reaches evanescence at $\omega_{\rm lo}$ the grid term
    saturates and $\cos\theta_c=f_c/n_{\rm hi}$: the cutoff fraction is then the
    maximum wave-normal angle, chosen with the orientation, not the small fraction
    independent of orientation that Appendix E describes. A cone per frequency does not
    help a uniaxial crystal, whose optic axis does not move with frequency, so the
    lowest frequency binds anyway.
  - *Proposal for the authors.* State the threshold in Appendix E and §4.5 as a maximum
    wave-normal angle or a limit on $|\mathbf q|$, and say that the active band, not the
    requested one, sets the cone.
- **The sign rule limits the tilt (§6.3 part 4).** The rule compares each branch's
  electric field with the anchor's by a dot product. Tilt alone turns the in-plane
  polarisation, so an admitted sample that is far from any optic axis is refused once
  its wave normal passes about $\arccos(\text{sign bound})$, 60° at 0.5.
  - *Measured.* Uniaxial $n_o=1.5$, $n_e=1.49$, optic axis along laboratory $y$, normal
    to the plane of $\mathbf q$: the ordinary branch's cosine equals $\cos\theta$,
    0.9226, 0.8156 and 0.6356 at $\theta=$ 0.396, 0.617 and 0.882 rad. With sign bound
    0.5 on a field grid about 1.03 µm (0.5 to 2 µm requested), line grids of the given
    columns and spacing switch from refused to built between these cutoff fractions:
    512 columns at 0.5 µm, 0.725 and 0.730; 128 columns at 1 µm, refused at 0.70 and
    0.72, built at 0.73; 64 columns at 1 µm, 0.665 and 0.670. With the positive
    uniaxial $n_o=1.49$, $n_e=1.50$ in the same geometry, 512 columns at 0.5 µm, 0.740
    and 0.744. Re-run for this record on the code after the corrections below.
  - *The coupling.* The rule refuses some admitted sample when $f_c<f^*$, with
    $f^*=\sqrt{n_{\rm lo}^2-n_t^2(1-b^2)}$, $n_t$ the index of the branch whose field
    turns with the tilt and $b$ the sign bound. Both forward roots must exceed
    $f_c\,\omega/c$, so an admitted sample has $|\mathbf q|^2c^2/\omega^2<n_{\rm
    lo}^2-f_c^2$, and the turning branch's cosine with the anchor's is
    $\sqrt{1-|\mathbf q|^2c^2/(n_t^2\omega^2)}$ (each branch taken as isotropic, a
    sketch for principal-plane geometry). In the first probe the turning ordinary
    branch is the slow one, $n_t=n_{\rm hi}$: $f^*=0.7298$, which the 512-column grid
    resolves. In the second it is the fast one, $n_t=n_{\rm lo}$: $f^*=n_{\rm lo}b=
    0.745$; the grid builds from 0.744, a sample short of it. A grid with no
    $(\mathbf q,\omega)$ sample between $f^*$ and its next sample builds below $f^*$,
    as the 64-column grid does from 0.670. As $n_t\ge n_{\rm lo}$, $n_{\rm hi}b$, the
    value the refusal's remedy advises, is a sufficient bound in principal-plane
    geometry.
  - *Observation from principal-plane probes only, not a proven result.* The cosine of
    the transverse parts of $\mathbf E$ stays ±1.0000 at every tilt probed, for both
    branches. A sign rule on the transverse field would remove the tilt limit and leave
    the sign bound measuring true polarisation rotation.
  - *What the build does.* The gauge's refusal is `SignAmbiguityError`; the translation
    restates it as a `SignAmbiguityError` too, whose `sample` is the grid's (column,
    bin) and whose branch and cosine are the gauge's, its message naming the grid
    column, the frequency bin, $\mathbf q$, $\omega$, the wave normal's angle and a
    remedy that depends on the thresholds. The field documentation of
    `CrystalThresholds.cutoff_fraction` states the cone and this coupling.
  - *Proposal for the authors.* State the coupling in §6.3 part 4 and Appendix E, or
    change the rule to the transverse field.
- **Memory and time (§6.8).** Per sample, that is per column and bin of the stored grid:
  - a tile of the branch tables peaks at about 1112 B per active sample (275 B retained
    while it is built), measured at three sizes, so a full tile of $2^{18}$ samples is
    about 290 MB;
  - the tables hold 49 B (field map 48, mask 1) and 65 B while they are built ($k_z$,
    16 B, is released before the prefactor is built);
  - the operator holds 96 B, as §6.8 says, and peaks at 160 B while it is built: the
    remaining 64 B are the shared constructor's (`constant_phi`) two halves, which
    building its stack in place would remove;
  - the prefactor holds 64 B (its table 32 and the compiled copy 32), which §6.8 does
    not count;
  - the launch holds 32 B.

  A built Cartesian problem of the test builder (128 columns × 129 bins) holds 241 B
  per sample, and one assembly of it peaks at 809 B per sample (`tracemalloc`; both
  rechecked for this record; 817 B on the line, as reported). That peak is the small
  grid's, set by the tile: one tile of $2^{18}$ samples peaks at about 290 MB whatever
  the grid. On grids of many tiles the full-volume terms set it instead. Measured after
  the corrections below with `tracemalloc`, on Cartesian grids of the builder's spacing
  and crystal with 129 bins and an empty launch, counting the launch: 841 B per sample
  on 16 × 8 columns (809 B beside the launch, as above), 677 B on 64 × 64, and 322 B on
  128 × 128, 256 × 128 and 512 × 256 ($2.1\times10^6$ to $1.7\times10^7$ samples, 0.68
  to 5.4 GB, or 0.63 to 5.1 GiB). Step by step at
  128 × 128, not counting the caller's launch but counting the problem's 32 B copy of
  it: the tables' tiles reach 234 B, the operator's construction 257 B, the compilation
  of the responses 274 B, and the validation 290 B, the problem's 242 B held plus the
  48 B transient of the check of the prefactor's constant table. *Estimate*, on that
  basis: an assembly of a grid above about $10^6$ samples peaks at about 290 B per
  sample beside the caller's launch (322 B counting it). Removing the field map's copy
  from the tables' own check took that check's transient from 49 B to 6 B per sample
  (measured on the check alone); as the tables are checked beside the same 242 B, the
  peak before it was about 291 B, so this changed it by about 1 B (an estimate from
  the two measurements, not measured before and after). Building the tables takes
  5.0 µs per sample (a 64 × 64 Cartesian grid with 129 bins in 2.64 s, rechecked for
  this record on a laptop shared with other jobs; 5.5 µs and 2.88 s as first measured).
  Scaled to 256 × 256 columns and 4096 bins ($2.68\times10^8$ samples): 22 to 25
  minutes of translation, 13 GB of tables (17 GB while built), 26 GB of operator (43 GB
  while built), 17 GB of prefactor and 8.6 GB of launch, before the stepper's nine or
  so state volumes (77 GB). Such a grid does not fit a workstation; the dense operator
  and the doubled prefactor alone are 43 GB of it. Proposal for the authors: add the
  prefactor and the construction peaks to §6.8's table, and the translation time
  measured here in place of "Phase 0 measures the rate".
- **The temporal product support (§6.7, §5.5).** The refusal requires the fine grid's
  Nyquist frequency to reach twice the highest active frequency, though aliasing back
  into the band alone needs 1.5 times. The build keeps the rule as Part I has it.
- **Walk-off must be read on the mask (C7).** On the test case (uniaxial 1.66/1.55,
  optic axis 1.2 rad from $z$, cutoff fraction 1.4, `LineGrid(8e-6, 16)`: half-width
  8 µm, spacing 1 µm), the
  split collar's limit read on the mask is 1.158e-5 m against the analytic 1.18e-5 m
  (within one bucket); read without the mask it is 1.95e-6 m, 5.9 times shorter, from
  a spurious rate of 5.4e-9 s/m at the mask's edges (as measured when the test was
  written; the test asserts both sides).
- **The Cartesian collar path is untested.** The two-dimensional design with the
  reference index, the collar rate on a Cartesian geometry and the two-dimensional
  crossing clamp need about 32 samples per axis for a collar (SEP 40's Planck profile
  needs $\kappa_pw\ge22.3$), more than the fast tests' 16 × 8. A later, larger test must
  cover them; the line collar and the Cartesian ramp are tested.
- **A linear sign test needs the other branch.** With constant indices and the frame on
  the ordinary branch, the ordinary branch's phase at $\mathbf q=0$ is exactly zero, so
  a plane-wave test of the operator's sign rests on the extraordinary branch or on
  columns with $\mathbf q\ne0$.
- **The native refusal does not name the kind.** It reads "solprop-native does not
  execute the CrystalRoute route", where the reference names "line crystal" and so on.
- **Two error classes do not pickle.** `SignAmbiguityError` and
  `PlaneNormalRequiredError` take keyword-only arguments, as the existing
  `ResponseBudgetError` does, so they do not survive pickling: unpickling either raises
  `TypeError` (the keyword-only arguments are missing). Nothing pickles them today; a
  run across processes that raised one would fail to report it.
- **The launch's share is unweighted.** The refusal's share of $\sum|a|^2$ takes no
  column weight or temporal measure. On the three kinds the column weight is uniform, so
  it is the energy share; a non-uniform weight would need it folded in.
- **The reference index of a direct frame** is taken at the grid's $\omega_0$, as the
  anchor is; whether the least principal index is the same axis across the band is not
  checked.
- **The existing `quadratic_polarisation`** now runs through the extracted contraction
  core of a later part of this report; against the previous implementation its results
  differ by at most 1.5 eps on very small inputs, are bit-identical on larger C-ordered
  inputs, and differ by up to 3e-14 relative for Fortran-ordered input, on which the old
  result depended. Recorded here once; the later part's record owns it.
- **A pre-existing oddity, not caused by this work.** `tests/backends/test_low_storage.py`
  imports `backends.conftest` as a module and was once seen to report missing fixtures
  when run in one session with test files from other directories; later mixed runs did
  not reproduce it.

##### Part I against the code

These statements of Part I could not be built as written. Three are resolved by Part I's
revision of 2026-12-11, and the build agrees with it; the others are choices above.

1. §6.8 counted $D$ as one volume; the shared constructor stores two coefficient volumes
   beside it. Resolved: §6.8 now says three volumes, 96 B.
2. §3.1, Q1 and C8 called the plane wave a one-column line geometry, which `FreeGrid`,
   `LineGrid` and `SpatialGeometry` refuse and on which the transverse ramp divides zero
   by zero. Resolved: a separate class.
3. §6.4's "exactly as the radial kind does" has no case for an off-mask sample in the
   band: choice 10.
4. §6.5 places a SEP 40 transverse design on the route, but that design takes a scalar
   medium: choice 17.
5. §6.5 item 7 (a Kerr coefficient in the tables) against the refusal of χ⁽³⁾ until
   Phase 2 (as first built; admitted on field grids since *Kerr on field grids*
   (Phase 2)): choice 6.
6. §6.7, §6.8 and Q4 spoke of transverse padding. Resolved: no padding, a product margin.
7. C6's list of predicates is incomplete: choice 19.
8. The prefactor must have the problem's full shape and be C-contiguous, so it is two
   complex volumes that §6.8 does not count: choice 12.

##### Verification

**Tests, their references and measured errors.** "Worst / bound" as in *Physics
follow-ups*. Every test of this part is in the fast tier.

| Unit | Test and reference | Worst / bound |
|---|---|---|
| Thresholds | Every field required, with no default; each range end admitted or refused; the keyword views call the Phase 0 functions bit-identically | Exact |
| Frame | $\beta_1=n/c$ of a dispersionless branch; a one-pole dispersive closed form; root order against the eigenvalues of the transverse block of $\varepsilon^{-1}$; the plane normal named on the frame, $n_2$ and $n_3$ within 1e-9 of $n/c$; the refusal keeps its class and axes | −1.4e-13 and 1.7e-11 against 1e-9 relative; −3.3e-12 against 1e-8 |
| Plane-wave grid | One column at $+0$, fresh read-only arrays, the fluence measure | Exact |
| Route and leaf | The column-to-$\mathbf q$ map with sign bits on 16 × 8, the Nyquist column included; each field refused by name; the product box against `product_box` and a count of 45; weights, rates and a direct frame's $\beta_1$ against grid, design and frame; the leaf's validation peak, 1024 × 128 samples | Exact; 6.0 against 8 B per sample |
| Branch tables | Five columns of a tilted biaxial crystal at all 83 active bins against each sample solved and gauged alone at $-\mathbf k^{(s)}$, within its eigensolver rounding ($\gamma_{64}$ × cond(V) $\|K\|/(\omega/c)$ × $\|K\|$/gap), and differing from $+\mathbf k^{(s)}$ by 6.8e-3 to 5.9e-2; tiles of 3 and 128 columns bit-identical on the grid with samples off $M$ (observed on macOS arm64); zero off $M$; degeneracy refused before any solve; the sign refusal a `SignAmbiguityError` with the grid's sample | 0 against 2.3e-12 to 2.4e-12 relative; tiles exact |
| Cone | The largest admitted wave-normal angle against the cone, grid term and mask term; where the grid term saturates, the cone is $\arccos(f_c/n_{\rm hi})$ | 0.03745 against 0.03856 rad; 0.673 against 0.896 rad (tolerance 1e-12 rad); 0.8957 rad within 1e-15 |
| Tile memory | The peak of two tiles against one tile plus the further tables, both measured in the test (the degeneracy check skipped, as it does not set the peak) | 6.99 against 6.44 + 0.54 MB, slack 2 % |
| Operator | The three cases exactly; $-{\rm Im}\,D$ against $1.6\omega/c-\beta_1\omega$ on the plane wave; volumes 32 + 64 B; construction peak | 0.025 of the bound (6.2e-16 relative); 160 against 176 B per column and bin |
| Prefactor | prefactor × $F_E$ against $-i\,{\rm crop}$ × `source_map`, five columns, both branches; storage and the compiled copy | 1.50 eps against 4 eps |
| Walk-off | `admitted=None` bit-identical to the stored buckets; unadmitted samples in the slowest bucket (2026-12-13: now through the per-channel `active` band of SEP 55, tested in `test_crystal_assembly.py`; the `admitted` keyword's own tests were removed with it) | Exact |
| Contract | Thirteen refusals on each kind, by message; the operator against its tables' rates and $\beta_1$ (each rate changed, one ulp in each of the four regions, a varying or missing $\beta_1$ table), naming the sample; `tabulate` admitted under the low-storage march; a 1e-300 launch off the mask refused, count 1, share 1.000e+00; the budget at 1.02 times its floor; the collar crossing on a 64-sample line with a designed collar | Exact |
| Assembly | A valid problem of each kind; $\beta_1$ from the frame; the operator rebuilt in the test; the table spans at a margin of 0.3; the design reads only the grid and the index, its reference index read at a branch frame's wavelength (a one-pole index whose order against $n_e$ changes between 1 and 1.6 µm); the split crossing on the mask, its width the narrower edge of an asymmetric collar | 1.158e-5 against 1.18e-5 m, within one bucket (× 1.176) |
| Builder | The launch's energy from the synthesised $\mathbf E\times\mathbf H$ flux in time and space, against $\tfrac12\varepsilon_0c\sum|a|^2$ × column weight × temporal weight (§4.4), five cases | 2.2e-16 to 6.7e-16 against 9.7e-13 to 1.79e-12 relative |
| Remedy | The advised value shown on its own side of the current cutoff at one part in 1e9, and at equality | Exact |

Each test group was checked against at least one deliberate error in the code (a
mutant), and its tests failed on it. Mutants that survived and were argued equivalent:
the `bool` refusal of `n_band_samples` (refused by its lower bound anyway); the plane
wave's column weight `ones(n_columns)` (one column); a column weight dropped from the
plane wave's energy (weight 1); a quadrature branch phase in the energy test (an
orthogonal pair's energy does not depend on it); the off-mask case's cutoff fraction
0.85 for 0.9 (still a valid off-mask case; its counts are not pinned); `crop_scale`
against `1 / pad_scale` (equal by definition). Not distinguishable on the plane wave by
construction: a transposed index in the prefactor check (one column); the line and
Cartesian kinds carry it. Three mutants that had survived now fail: the cone's mask
term taken with $n_{\rm lo}$, the reference index taken at the grid's $\omega_0$ for a
branch frame, and the split collar's width taken as the wider edge. Coverage:
`thresholds.py`, `frame.py`, `crystal_tables.py`, `crystal.py` and `crystal_assembly.py`
at 100 % of statements and branches; every line added to `routes.py`, `problem.py` and
`linop.py` is covered. Run: the seam's test files with these modules' doctests, 425
passed.

**Branch check.** Run once at commit a05396c6 by Claude (AI) on a laptop shared with
other jobs, after the later part's first pass of the reference backend had landed: the
full suite, `pytest -n auto -q` with the repository's default options (the slow, GPU and
benchmark lanes deselected): 22317 passed, 58 skipped and 5 expected failures, none
failed, in 10 min 59 s.

##### Corrections after this part was first recorded

A second reading of the whole part, its source, documents and tests, found no error of
physics. The corrections, at commits cdaf11e6 to 5781dae6, 71ccca7e and bfe4aa0c
(interleaved with commits of the backend part), each test-first where it changes
behaviour:

- The translation's restated sign refusal had been a plain `CrystalError`, the
  structured `SignAmbiguityError` kept only as its cause; it is now a
  `SignAmbiguityError` whose `sample` is the grid's (column, bin).
- Nothing tied a crystal problem's operator to its tables' rates and group delay: a
  problem with its tables' evanescent cap a thousand times larger, or 5 1/m added to
  the spectral rate, validated. `validate` now checks, exactly, what the tables fix
  (choice 10's values off $M$ and outside the band, the real part on $M$, which
  `crystal_operator` forms exactly because the frame's difference is real) and that
  `linear.beta1` is a constant table of `tables.beta1`; the test that leaves a sample
  off the mask by hand now writes the cap there too.
- The tables' own check of the field map's zeros off $M$ made a float copy of the
  field map (49 B per sample) at each of its four validations in an assembly; it now
  reads one component and branch at a time (6 B per sample, set by the finiteness
  check).
- Removed, as nothing used them: `frame_group_delay`'s `plane_normal_axis` keyword (the
  frame's field names the plane), `PlaneWaveGrid.shape` (whose $(n_y,n_x)$ order was
  the opposite of `SpatialGeometry.shape`'s) and an unused parameter of a private check.
  `product_box` takes its two-thirds limit from the thresholds' constant.
- Documentation: the cutoff fraction's field states the cone and the sign-rule
  coupling of *Findings*; the prefactor's 64 B is "not counted in §6.8"; the tile's
  290 MB follows from its 1.1 kB peak per sample, which no test pins;
  `kernel-contract.md` places the prefactor in its §5 and states the operator check;
  the envelope-grid refusal reads alike in the assembly and the contract; the release
  notes say that the reference backend runs the route.
- Tests: the cone's mask term is pinned where the grid term saturates; the batched
  table is compared with each sample solved alone within its eigensolver rounding
  rather than bit for bit, and the tile test, exact, runs on the grid with samples off
  the mask; the reference index is tested at a branch frame away from the grid's
  reference; the split crossing's width on an asymmetric collar; the off-mask launch
  refusal shows the tables were built; the collar crossing on a line with room for a
  collar; the product box against the translation's own; a duplicate test removed.
  The three slowest tests of the part went from 4.4, 1.8 and 1.2 s to 0.18, 0.58 and
  0.77 s (one run each, on a laptop shared with other jobs).

Each change of behaviour was first shown failing, and each test added was shown to fail
on a copy of the code with the fault it targets put back. Run after them: the seam's
test files with the structure tests and the touched modules' doctests, 2473 passed, 3
skipped and 1 expected failure; `thresholds.py`, `frame.py`, `crystal_tables.py`,
`crystal.py` and `crystal_assembly.py` at 100 % of statements and branches, and every
line changed in `problem.py` covered.

**Branch check after the corrections.** Run once at commit 607bc34b by Claude (AI) on a
laptop shared with other jobs, with the backend part's work continuing beside it (two of
its test files were edited but not committed when the run began): the full suite,
`pytest -n auto -q` with the repository's default options: 22396 passed, 58 skipped and
5 expected failures, none failed, in 11 min 12 s.

##### Not done

- **The backends' pass, statistics, output, `Simulation.from_crystal` and the launch
  builder:** later parts of Phase 1 (the pass in *The reference pass*, statistics and
  output in *The statistics and output*).
- **Threshold defaults** (choice 2): they wait for Phase 1's measurements.
- **The Cartesian collar path** (*Findings*).
- **The coupling of the cutoff fraction and the sign bound** is recorded, not acted on:
  no up-front check from the thresholds is made, because the coupling depends on the
  grid's samples.
- **The native refusal's wording** and **the pickling of the two error classes** are
  recorded, not changed.
- **The memory ledger.** The extension procedure of `kernel-contract.md` §10 asks a
  route addition to update the memory ledger (`backends.md` §8, `backends/memory.py`);
  that belongs to the backend part of this report.

#### The reference pass

This part was drafted by Opus 5.5 (AI) from the commits, the tests and the measurements
recorded while the work was done, with the numbers marked "re-measured" below rechecked
by a probe or a test run when this record was written; every other number is as
reported when its test was written or last changed. It is for the author and the
maintainers to check. Section numbers (§) and test identifiers are those of Part I as
revised on 2026-12-11.

##### Scope

- The reference backend's execution of the crystal route, which *The seam* left refused:
  the quadratic source pass (§6.7), its dispatch and integrators (§6.4 items 3 and 5,
  C4, C6), the sample mask $M$ and the absorbers on the branch amplitudes (§4.5, §6.5),
  the memory ledger and the node chunk (§6.8), the off-mask diagnostic (§5.6) and the
  energy functions (§4.4, §6.6), with the validation rows of §7 that need no statistic.
  Implemented on 2026-12-11 and 2026-12-12 by Opus 5.5 (AI) for Chris Brahms, the
  contributor revising this SEP. The native backend still refuses the route by name;
  statistics, output and the public entry point are later parts.
- Commits: 0c9aec45, 5a1faf73, 60ed8019, c2a6678c, 8d8a9e5f, 544afcb3, a05396c6,
  9dc22223, b3ab45fe, 9b266442, 607bc34b, f25f4e67, 9ec7f29c (the pass, the mask and
  absorbers, the ledger and the diagnostic); 975d4c40, 4acb8e73, ea11e2b4, 8c4551d0,
  96ebdfd4, 54c12f1b, 14e204da, 22e04221 and cb2e8e66 (the validation tests and their
  helpers); 6f368378, e07a98b0 and 89e72ea0 (small corrections and the design pages);
  then this record; then 2f8cae60 (the boundary monitor refused), 517d5b04, e16c6031
  and f6beb115 (corrections to the pass's docstrings, its diagnostic sharing the
  stage's steps, and the tests' helpers and comments), with this record's corrections.
  They interleave with commits of *The seam* and of the statistics.
- Files changed: `nonlinear/quadratic.py` (`contract_quadratic`) and its package's
  exports; in the reference backend `crystal_pass.py` (new), `source.py`,
  `workspace.py`, `backend.py`, `statistics.py`, `session_parts.py` and
  `passes/stepping.py` (`apply_sample_mask`); in the shared backend modules
  `ledger.py` (`source_absent`), `records.py` (`collar_rests`), `node_chunk.py`
  (`crystal_node_bytes`) and `memory.py` (the generic pass rows); one docstring of
  `translate/crystal.py`; the design pages `backends.md`, `architecture.md` and
  `kernel-contract.md`; the layers and stage figures; changelog fragments. Nothing in
  `crystal/`, `driver/`, `output/` or `native/` changed, and no frozen seam table.
- Size: `crystal_pass.py` holds 945 lines; the other source modules gained about 300
  lines net. The new and extended test files and helpers hold about 5600 lines
  (`tests/backends/test_crystal_*.py`, `crystal_runs.py`, and additions to
  `tests/nonlinear/test_quadratic.py`).
- **The proposal is still not accepted** (Q12).

##### Delivered

- `nonlinear.quadratic.contract_quadratic(d, field)`: the unchecked contraction core,
  components on axis −2 and time last, so a node chunk contracts without a transpose
  copy; it holds the six products and the output, 9 `n_t` reals above its input.
  `quadratic_polarisation` is now "check, move the axis, call the core".
- `backends.numpy_ref.crystal_pass`:
  - `CrystalPass(problem, *, node_chunk)`, built once per run by the workspace, with
    `polarisation`, `project`, `evaluate`, `absorber_term`, `mask_shares` and the
    property `absorbing`;
  - `MaskShares(below, above, off_mask, on_mask)` and its `total`;
  - `crystal_energy(state, tables, weights)` and `off_mask_energy(state, tables,
    weights)`, in J, J/m or J/m², which refuse a state or weights of another shape than
    the tables' samples (since *The statistics and output*, these three are defined in
    `backends/crystal_statistics.py` and re-exported here);
  - `CRYSTAL_LEDGER_ROWS` and `crystal_ledger(problem, *, node_chunk, absorbing)`.
- `passes.stepping.apply_sample_mask(state, admitted)`, the two-dimensional mask;
  `apply_hard_mask` keeps its one-dimensional annotation.
- `node_chunk.crystal_node_bytes(n_to)` = `96 n_to + 48 (n_to // 2 + 1)` B, which both
  the ledger and the node-chunk planner use.
- The reference backend executes the route on the plane wave, a line and a Cartesian
  grid: the dispatch to the pass comes first in `StageSource.evaluate`; the mask is
  applied at load, after every accepted step and on every branch of the split absorber
  through `NumpyWorkspace._crystal_mask`; DOPRI5 and the other Runge–Kutta tableaux and
  `LowStorageRungeKutta` run; `Multistep` is refused by name ("numpy_ref does not run
  the {kind} crystal route with a multistep integrator"), and so is a boundary monitor
  where a run is prepared (choice 16); `source_absent` and
  `collar_rests` are false on the route; the statistics buffer is empty and a non-empty
  statistics request is refused; the export makes no power conversion.
- Test helpers, `tests/backends/crystal_runs.py`: `crystal_case`, `with_method`,
  `quasi_cw_launch`, `sum_launches`, `both_branch_pulses`, `d22_medium`,
  `extraordinary_index`, `nonlinear_grid`, `run_final`, `band`, `branch_signal`,
  `peak_amplitude`, `peak_ratio`, `centroid`, `second_moment` and `energy`. The readers
  reconstruct fields with NumPy alone, independently of the pass.

##### Choices where Part I is silent or needs changing

Each is listed with what Part I says, what the build does and the wording Part I would
need. Part I is unchanged.

1. **The pass's home and its dispatch (§6.1, §6.7, C6).** Part I places the pass in the
   backend and names the predicates of C6. The pass is one module of the reference
   backend, `crystal_pass.py`, which owns no physics: it reads the tables, the prefactor
   and the contraction core. Its dispatch precedes every other branch of the stage
   source, because the general path and the free-space path both read a single response
   stage as "no nonlinearity", and a crystal problem has exactly one; without it the
   source would be silently zero (the plane-wave SHG test fails on that mutant). Wording
   for C6: "a backend's check for a single response stage, read as no nonlinearity,
   must come after the crystal dispatch".
2. **The contraction core is public and unchecked (§4.1, §6.1).** `contract_quadratic`
   sits beside `quadratic_polarisation` in layer P and validates nothing, so no check
   runs in a stage. `quadratic_polarisation` now goes through it: against the previous
   implementation its results differ by at most 1.5 eps on very small inputs, are
   bit-identical on larger C-ordered ones, and differ by up to 3e-14 relative for
   Fortran-ordered input, on which the old result depended (as *The seam* noted). Part I
   needs no change.
3. **The scratch (§6.8).** One component-major complex array `(3, n_modes, n_omega)`,
   48 B per (column, bin), as §6.8's 1.5 state volumes. Its transverse transforms run in
   place (`out=`); an assigned `ifft2` holds two component volumes (32 B per sample)
   while it computes, so §6.8's figure holds only with the in-place form. The projection
   adds a 32 B result beside it, which §6.8 does not count. Wording for §6.8: "1.5 state
   volumes of scratch, transformed in place, and one state volume of projection".
4. **The mask (§4.5, §6.5).** $M$ is `tables.admitted` over both branches, applied by a
   new pass function wherever the free routes apply the active band: at load, after
   every accepted step, on every branch of the split absorber and on the in-stage
   absorber term. The existing one-dimensional `apply_hard_mask` is not widened, which
   would weaken its check on every other route. Part I needs no change.
5. **Absorbers on the branch amplitudes (§6.5).** The node collar is an in-stage term
   under both absorber schemes, as on the free routes; the temporal collar is in-stage
   under the `"nonlinear"` scheme and on the coarse grid once per accepted step under
   `"split_step"`; the plane wave, which has no node collar, takes the split's modal
   branch and then $M$. The temporal product is per laboratory node, not per transverse
   column (*Findings*).
6. **The temporal collar never rests (§6.5, SEP 21 D15).** `collar_rests` is false on
   every crystal kind, so the temporal collar term stays in every stage, as SEP 21
   requires for the Cartesian, line and planar routes; the plane wave would otherwise
   qualify through `geometry is None`. Part I is silent. Wording for §6.5: "the temporal
   collar is evaluated in every stage on every crystal kind".
7. **The multistep integrator is refused (§6.8, §11).** Part I measures the Runge–Kutta
   march and does not say whether the multistep integrator runs. The reference refuses
   `Multistep` on this route by name: its delivered set of carrier frames and the test
   for an absent source were written for scalar routes, and admitting it needs parity
   tests that this part does not have. `LowStorageRungeKutta` runs, with one parity test
   against DOPRI5. Wording for §11: "Phase 1 runs the Runge–Kutta tableaux and the
   low-storage march; the multistep integrator is refused by name until its own tests".
8. **`"auto"` under the low-storage march (§6.4 item 3, C4).** A departure (*Findings*).
9. **Statistics stay refused (§6.5, V-E6).** This part builds no statistic, so the
   translation's refusal of every statistic stands. The backend gets only what a run
   with none needs: the statistics' power-weight buffer is empty on every crystal kind
   (it would otherwise be allocated on the plane wave, which has no geometry) and
   `ReferenceStatistics.collect` refuses a non-empty request. Tests read planes through
   an export and compute energies with `crystal_energy`. Superseded by *The statistics
   and output*, which admits the statistics of §6.5 (its choices 4 to 11).
10. **Export (§5.6).** A crystal state exports with factor 1 (the amplitudes are
    equal-flux already) and, under `optics=True`, the usual `(−1)^k` conjugate; on the
    plane wave the export would otherwise ask for a power weight and refuse. Part I needs
    no change.
11. **The diagnostic is computed on request (§5.6, §6.5).** `CrystalPass.mask_shares`
    reruns the pass on one state and returns four sums of
    $\nu_m w|\widetilde P_k|^2$ over the un-cropped fine spectrum, with $\nu_m$ 1 at the
    zero and Nyquist bins and 2 elsewhere, and $w$ the node weight out of band, the column
    weight in band; they add to $n_{to}\sum_{\rm nodes}w\sum_t\sum_kP_k(t)^2$. Unit:
    (C/m²)² times the transverse measure, meant as ratios. No stage calls it, and it is
    not in the ledger. Its output, threshold and warning are a later part's; Appendix E
    gives the threshold no value. See *Findings* for what the shares measure.
12. **The `absorbed_energy` hook (§6.6).** `crystal_energy`, `off_mask_energy` and
    `CrystalPass.absorber_term` are public. $M$ removes content in two places, where a
    later part adds the accounting: the workspace's private method that masks the state
    (at load, at each accepted step's finish and after the split collar), and
    `CrystalPass.absorber_term`, which zeroes the in-stage absorber term off $M$ itself
    and whose removal §6.5 also counts in `absorbed_energy`. No accounting is done in
    this part; *The statistics and output* adds it (its choice 2).
13. **The ledger (§6.8).** Seven rows named on every route and zero off a crystal route:
    the stage's buffers `crystal_scratch` (48 B per sample), `crystal_node_buffers`
    (`min(node_chunk, n_modes)` times `crystal_node_bytes`), `crystal_projection` (32 B)
    and `crystal_absorber` (32 B when an absorber acts in-stage), then the held
    `crystal_tables` (the field map 48 B, the mask 1 B and the small vectors),
    `crystal_operator` (96 B) and `crystal_prefactor` (64 B). The generic pass's rows are
    zero on the route, since the crystal pass allocates none of them; they were 318 B per
    sample of phantom rows before. Every counted array is held and C-contiguous, so its
    `nbytes` is resident (asserted). No row is needed for a component transient: the
    transforms run in place. The operator row assumes the constant representation,
    the only one translation admits on this route. This also satisfies the memory-ledger
    clause of the extension procedure of `kernel-contract.md` §10, which *The seam* left
    to this part.
14. **The node chunk (§6.8).** The planner sizes a crystal column at
    `crystal_node_bytes(n_to)`, 15 `n_to` reals: the source pass's three field
    components, six products and three polarisation components, and three fine spectra
    that the measurement shows are not live at the peak. The free route's inventory
    assumes two components; a crystal column is 120 `n_to` B against its 640 `n_to` B, so
    an explicit budget admits about 5.3 times the chunk. The absorber term's node buffers
    are smaller and never live beside the source pass's. Part I needs no change.
15. **V-L1's width on its own grid (§7).** On the builder's 16-column grid the Rayleigh
    range dwarfs the crystal, so the width is tested on a 64-sample line with a 40 µm
    waist over 1 mm. A 15 µm waist is cut by the product box (the grid's window is
    600 µm, spacing 9.4 µm) and misses the variance law by 7.2 %; the miss scales as the
    inverse window (3.7 % at 1200 µm, 1.9 % at 2400 µm), a periodic-window effect of the
    hard spectral edge.
16. **The boundary monitor is refused (§6.5).** Part I lists the monitor among the
    consumers of the stored amplitudes to be redefined on the branch amplitudes. This
    part does not define it, and the generic monitor would read each stored column as a
    real signal, which on the line and Cartesian kinds pairs $\omega$ at $\mathbf q$
    with $-\omega$ at $\mathbf q$ (the temporal absorber's finding). The reference
    refuses a run that binds one, by name ("numpy_ref does not watch the {kind} crystal
    route with a boundary monitor ..."), in `NumpyRefBackend.prepare`, where the run's
    request, which carries the monitor, meets the backend; one test covers the three
    kinds. The part that defines the monitor lifts the refusal. Part I needs no change.
    *The statistics and output* lifts it for a monitor on the column weights with time
    edges (its choice 12).

##### Findings

- **The temporal absorber acts per laboratory node, not per transverse column (§6.5
  item 3).**
  - *Part I.* "It is applied to each branch's amplitude in time, per transverse column."
  - *The build found.* The two are not equivalent on a field grid. A node's one-sided
    spectrum is that of a real signal, so $\alpha(t)$ couples its positive and negative
    frequencies correctly; a stored column's signal, completed as if it were real, pairs
    $\omega$ at $\mathbf q$ with $-\omega$ at $\mathbf q$, where the correct partner is
    $-\omega$ at $-\mathbf q$. On random states over every bin the per-column term departs
    from the per-node one by 8.1e-4 (line) and 9.1e-4 (Cartesian) relative; with content
    in the lowest 8 active bins, by 1.40e-3 and 1.47e-3; on a 1030 nm launch by 1.6e-14.
    The departure sits where $\alpha$'s bandwidth reaches across zero frequency.
  - *What the build does.* Per node, with the transverse transforms taken even without a
    node collar (about 9 % of a stage with a temporal absorber only). A test holds the
    per-node term to 2.1e-16 against a bound of 5.9e-12 and asserts that the per-column
    form departs by more than 1e6 times the bound.
  - *Proposal for the authors.* In §6.5 item 3, "per laboratory node (after the inverse
    transverse transform), never per stored column".
- **`"auto"` under the low-storage march tabulates one volume (§6.4 item 3, C4).**
  - *Part I.* "On this route `"auto"` resolves to `"recompute"`", with no exception.
  - *The build.* Under the Runge–Kutta tableaux `"auto"` resolves to `"recompute"`, as
    Part I says (before, the reference would have resolved it to `"tabulate"`, six
    exponent volumes, and nothing refused its own resolution). Under
    `LowStorageRungeKutta` `"auto"` keeps its existing rule, `"tabulate"` for a constant
    operator: one held volume of $\exp(hD/2)$, 32 B per sample, which
    `low_storage_flows` (the ledger rule that native's admission shares) already assumes
    for every constant operator.
  - *Cost of Part I's rule.* Either `_propagator_mode` and `low_storage_flows` change
    together for this route (one more exponential per stage under the low-storage
    march), or the low-storage march is refused on the route.
  - *The test that states it.* `test_crystal_low_storage_auto_tabulates_one_flow_volume`:
    the ledger's `propagators` row is one state volume under the low-storage march with
    `"auto"`, two under DOPRI5. The low-storage march agrees with DOPRI5 to 2.2e-13
    (second-harmonic band, 64 steps), and its tabulated and recomputed forms to 1.4e-23.
  - *Proposal for the authors.* In §6.4 item 3 and C4: "`"auto"` resolves to
    `"recompute"` under the Runge–Kutta tableaux and to `"tabulate"`, one volume of
    $\exp(hD/2)$, under the low-storage march", or decide the other rule.
- **Content off $M$ is exactly zero (V-E1, §4.5).** V-E1 asks that content placed off
  the mask "decays". In a run it never exists: translation refuses a launch off $M$, and
  $M$ is applied at load, after every accepted step, after the split collar and on the
  in-stage absorber term, so the operator's cap off $M$ is never exercised by a run. The
  tests place content off $M$ by handing a state to the workspace and find it exactly zero
  after each of these, and the source and the absorber term exactly zero off $M$.
  Proposal: V-E1's reference reads "is not driven and is removed exactly at load and at
  each accepted step".
- **The mask diagnostic's shares (§5.6, §6.5).**
  - *Part I.* The diagnostic records $\widetilde{\mathbf P}$ below the band, above it and
    beyond the cutoff in $\mathbf q$, relative to the part on $M$; whether it warns is
    decided from Phase 1's measurements.
  - *The build found.* Shares of $\sum|\widetilde P|^2$ are dominated by optical
    rectification. For one narrowband carrier, below : on-mask = 2.0 (2/3 of the total
    below the band, 1/3 at $2\omega$); on random states on $M$, 1.8 to 3.5. So a warning
    on the below-band share, or on below, above and off-mask together, would fire on
    every run. Only the in-band off-mask share relative to the on-mask one is
    informative: 0.082 (line) and 0.113 (Cartesian) of the total on the builder's
    off-mask configurations, 0.31 of the in-band source in the V-E5 off-mask case.
  - *A weighting that would make the others informative.* The source is
    $-i\omega\widetilde P/(2\varepsilon_0c)$, so shares of $\omega^2|\widetilde P|^2$
    measure what drives the field: for one 1030 nm carrier, below : on-mask = 1.8e-5; for
    1030 and 515 nm together, below : on 3.7e-5 and above : on 6.5 (one probe each).
  - *Also.* χ⁽²⁾ of a single carrier has content only at zero frequency and $2\omega$ at
    first order, so a test expecting content above the band from one pulse cannot be
    met; the test of the diagnostic adds a 515 nm pulse, which puts $3\omega$ and
    $4\omega$ above the band (shares 4/9, 5/18, 0, 5/18, met to about 1e-16).
  - *What the build does.* The diagnostic is unweighted, as §5.6 defines it.
  - *Proposal for the authors.* Define the shares with the weight $\omega^2$, or state
    that only the off-mask share is read.
- **Memory (§6.8).** Per sample, that is per column and bin, as built and measured on
  the builder's grids (`tracemalloc` and the ledger's `nbytes`):

  | Item | §6.8 | Built |
  |---|---|---|
  | State | 32 B | 32 B |
  | Tables | 48 B | 49 B (the mask 1 B), plus small vectors |
  | $D$ | 96 B | 96 B; 160 B while built |
  | Prefactor | — | 64 B (two held copies) |
  | Launch (`problem.initial`) | — | 32 B, held for the run, in no route's ledger |
  | Stepper, DOPRI5 recompute | about 9 state volumes | 11 rows beside the state (7 stages, 2 accumulators, 2 propagators), 352 B |
  | Nonlinear scratch | 48 B | 48 B, transforms in place |
  | Projection | — | 32 B |
  | In-stage absorber term | — | 32 B when one acts |
  | Node buffers | — | per node, 96 `n_to` B measured, 120 `n_to` B counted |

  - The design-time model `crystal.crystal_memory` omits 129 B per sample of held
    arrays (the operator's coefficients 64 B, the prefactor 64 B, the small tables about
    1 B; as first built: since *Kerr on field grids* (Phase 2) it counts the operator's
    coefficients, and omits 65 B) and the pass's projection and absorber rows, and
    refuses the plane wave
    (`transverse_axes` must be 1 or 2), so §6.8's plane-wave row has no model. Where the
    two count the same allocation (state, stepper, scratch) they agree exactly.
  - *Scaled to 256 × 256 columns and 4096 bins* ($2.68\times10^8$ samples): the problem's
    arrays, launch included, are 241 B per sample, 64.7 GB, against the model's 80 B
    (tables and operator; 144 B since *Kerr on field grids* (Phase 2)), 21.5 GB; the
    ledger's rows for DOPRI5 with an in-stage absorber
    are 705 B per sample, 189 GB; under an 8 GB node budget the planner takes 3856 nodes
    per pass (17 passes), 7.6 GB of node buffers. The ledger's rows and the node buffers
    come to about 197 GB; the launch, in no ledger row (above), adds 8.6 GB, and the
    engine's held trial (below, eight state volumes) about 69 GB more. (Arithmetic on
    the ledger's formulas, rechecked for this record; the chunk from
    `crystal_node_bytes(16380)` = 1965648 B per node.)
  - On the builder's grids one stage's absorber term and evaluation peak at 0.77 (plane
    wave), 0.67 (line) and 0.81 (Cartesian) of the ledger's stage rows plus the returned
    derivative.
  - *Proposal for the authors.* Add the prefactor, the projection, the absorber term,
    the launch and the operator's construction peak to §6.8's table, give the stepper as
    eleven volumes beside the state, and replace the model's operator figure (or retire
    the model for the ledger, as its docstring anticipates). The model itself was not
    changed.
- **The transverse Nyquist row and column (§4.5, §6.7).** They lie outside the product
  box, so a launch never populates them, but a nonlinear run does: in a probe (8 × 8
  columns, half-width 300 µm, $d_{22}=2$ pm/V with $d_{32}=d_{24}=1$ pm/V, a random
  launch at 1e7 V/m per sample on $M$ and in the box, one 100 µm step) 9.8e-11 of the
  energy reached them. The tables solve one alias there ($+\pi/\Delta x$), so the physics
  on those samples is not invariant under a 90° turn of crystal and beam: the turned run
  departs by 1.4e-2 on those columns (laboratory spectrum) against about 1e-11 on every
  other column. A probe result, not a committed test; we judge, without a derivation,
  that it matters little to a user: the content there is second order and small.
  Proposal: say in
  §6.7 that the Nyquist samples carry one alias, or exclude them from $M$.
- **The branch frame's group delay limits a delay comparison.** $\beta_1$ of a branch
  frame is a centred difference with a relative step of 1e-5 (*The seam*, choice 3), so
  its rounding is about 2e-11 relative (2.06e-11 measured on the ordinary branch). A
  relative delay $\Delta n/n$ amplifies it by $n/|\Delta n|$: V-L2 in the ordinary frame
  ($n/\Delta n=91$) measures 1.9e-9 against the closed form, and 3.6e-13 with a direct
  frame. A test of a delay to better than about 2e-11 $n/|\Delta n|$ needs a direct
  frame. Part I needs no change; §4.8 could state the frame's precision.
- **Quasi-continuous references at the pulse peak (§4.11, V-N1, V-N4).** The source
  carries each bin's own frequency, so the second-harmonic amplitude at the peak of a
  Gaussian pulse carries a bandwidth term $4\ln2/(\tau^2(2\omega)^2)$ (9.2e-6 at 150 fs
  and 1030 nm in fluence), and with mismatch and walk-off a first-order cross term up to
  1e-4. Manley–Rowe at the peak time slice holds only to that order (−4.3e-5 measured at
  $\Gamma L=1$), while the pulse energy is conserved to the stepper's error (4.4e-13). A
  tolerance tighter than about 1e-5 at the peak needs the pulse factor or a
  pulse-integrated statement; the tests derive the factor and hold the residual to 1e-5
  or better.
- **Energy drift of the fixed-step fifth-order scheme (V-E5).** In both V-E5 cases the
  drift falls by about $2^7$ per halving of the step over the tested range, where the
  phase rates times the step are 0.3 to 2 (below-band case: 4.3e-7, 3.7e-9, 2.8e-11,
  1.9e-13 at 16, 32, 64, 128 steps). That this is pre-asymptotic behaviour of the scheme
  on the interaction picture's oscillating coefficients, not its asymptotic order, is an
  inference from a coupled-wave model. A conservation defect would leave a
  step-independent floor; none is seen down to 2.4e-14.
- **The temporal window and exact conservation.** The pass multiplies $\mathbf P$ by the
  fine temporal window, as the free-space pass does. A windowed $\mathbf P$ is not the
  gradient of a cubic, so the source conserves energy exactly (V-M6 in total, V-E5) only
  for a field that vanishes where the window is below one. The tests assert the launch's
  support there first: below 1.6e-7 of the peak in V-E5 and 3.0e-16 in the V-M6 run (the
  transform's floor). Part I needs no change; §4.4 could say so.
- **Results depend on the node chunk at rounding level.** `scipy.fft` transforms batched
  rows in pairs and an odd row by another path, whose last bits differ, so a source
  computed with another node chunk agrees to within a transform pair's bound (1.4e-16 to
  2.2e-16 relative measured, against 1e-12), not bit for bit. Equal chunks give
  identical bits; a resume under another memory budget is not bit-identical. This is
  consistent with SEP 25; the free route has no chunk-invariance test either.
- **Grid constructors take half-widths.** `LineGrid(300e-6, ...)` and
  `FreeGrid(300e-6, ...)` are 600 µm windows. A note for whoever writes the examples; the
  test grids' docstrings now say so.
- **The time grids of the nonlinear tests.** With the second harmonic of 1030 nm in band
  and pulses of 150 to 400 fs, `n_t` ≤ 2048 is not reachable: the tests use `n_t` = 2560
  (1 ps window, `n_to` = 5120) and 5120 (2 ps, 10240); the active band runs from 409 nm to
  5908 nm and 5953 nm respectively (re-measured). A run with $d=0$ still pays the full
  pass per stage, so the linear tests take one step.

**A defect in shared code, found and not changed.** The reference backend's Runge–Kutta
engine (`backends/numpy_ref/engines.py`, its `_trial` attribute) keeps the previous
trial's end state and stages referenced while the next trial is computed, eight state
volumes for DOPRI5. A free-space Cartesian run with the adaptive fifth-order scheme peaks
at 33.6 state volumes against a memory-ledger total of 18.0 (25.6 with the held trial
cleared at the start of a trial, in a probe). The crystal route inherits it: a whole
Cartesian crystal run on the builder's grid, with a node chunk of 4, peaked at 27.5 state
volumes against 15.0 in its rows. Measured on the code as it was before this work too;
it is reported for an issue, not patched here.

##### Part I and *The seam* against the code

1. The model `crystal_memory` counts the operator as one volume (32 B; as first built:
   96 B since *Kerr on field grids* (Phase 2)), where §6.8 counts 96 B (the operator and
   its coefficient arrays); neither counts the prefactor
   (64 B, two held copies). The build holds 160 B per sample beyond the state and
   tables: *Findings*, memory.
2. `crystal_memory` cannot model the plane wave, so §6.8's plane-wave case has no model:
   *Findings*, memory.
3. The reference's general path and its free-space shortcut both read a single response
   stage as no nonlinearity, which on this route is false: choice 1.
4. `apply_hard_mask` and the free route's absorber term take a one-dimensional mask;
   $M$ is two-dimensional: choice 4.
5. `source_absent` (backends' ledger) would call a crystal problem source-free, which
   feeds the multistep engine and the memory rows: it is false on the route.
6. The statistics' power-weight buffer is allocated whenever there is no geometry, the
   plane wave included, and the export asked the plane wave for a power weight it does
   not have: choices 9 and 10.
7. The node-chunk planner sized Cartesian columns for two components; the pass has three
   and six products: choice 14.
8. V-N7's note 3 wants a step controller that resolves the weak band. The run summary
   already reports an adaptive crystal run's step counts: with `PIController(rtol=1e-6,
   atol=1e-10)`, no schedule, a first step of $L/50$ and a largest step of $L$, the
   builder's problems at 30 times their launch ran $L$ = 100 µm in 41 (plane wave), 39
   (line) and 36 (Cartesian) accepted steps, none
   rejected, and met their tolerance (re-measured, one run each). What is checked is
   that an adaptive crystal run completes and reports its steps; whether the controller
   resolves the weak band is not checked in this part, which tests V-N7 on a fixed
   schedule (*Verification*, V-N7).
9. *The seam*'s degeneracy cone covers the whole stored grid, so generated light outside
   the product box meets valid branch labels; this part relies on that only through the
   mask and the field map (and see the Nyquist finding).
10. The temporal window makes $\mathbf P$ not the gradient of a cubic: *Findings*.
11. `n_t` ≤ 2048 cannot hold with the second harmonic in band and these pulses:
    *Findings*.

##### Verification

**Tests, their references and measured errors.** "Measured / tolerance" gives the
departure and the bound in the test's own measure, as reported when the test was written
or last changed; every test passed again in the branch check below. Grids: the builder's
(129 bins, `n_to` = 512; plane wave, 16-column line, 16 × 8 Cartesian, half-width 300 µm,
and their off-mask configurations on a 2.5 µm half-width) unless a row says otherwise;
the nonlinear rows on the plane wave with `n_t` = 2560 (`n_to` = 5120) or 5120
(`n_to` = 10240), except V-M6 (run), Cartesian 8 × 4 at `n_to` = 10240 (a 2 ps
window), and V-E5, Cartesian 8 × 4 in its below-band case and 16 × 8 on a 0.4 ps
window (`n_t` = 1024) in its off-mask case. Media are synthetic
uniaxial crystals with constant or one-pole indices and tensor elements of 2 pm/V (test
values); the thresholds are test values (Appendix E sets none). Times are one test's call
on a laptop shared with other jobs, under `-n 4`.

| Row | Case and regime | Reference | Measured / tolerance | Time, tier | Not covered |
|---|---|---|---|---|---|
| V-A1 (core) | `contract_quadratic` on a random Kleinman tensor, field (4, 3, 16); one mixed Voigt element | The triple sum in exact rational arithmetic; $P_x=4\varepsilon_0E_xE_z$ | 0.169 of 8 eps elementwise; within 6u | < 0.01 s, fast | — |
| Pass | One evaluation on each kind, random state on $M$, and on the off-mask configurations (27 to 31 % of $\lVert\widetilde P\rVert$ in band on samples off $M$) | A brute-force evaluation on the whole fine grid (inverse transverse, then temporal) | 3.2e-16 to 3.9e-16 normwise against 4(fft bound($n_{to}$) + fft bound($n_{\rm modes}$)), 5.4e-5 to 7.7e-5 of it | ≤ 0.6 s, fast | — |
| Node chunk | Chunks of 1, 2, 3 and all nodes | All nodes; the same chunk twice | 1.4e-16 to 2.2e-16 against fft bound($n_{to}$) ≈ 1e-12; identical bits for equal chunks | ≤ 0.6 s, fast | Other platforms' SIMD pairing |
| V-M5 (pass) | Each kind | $-i\,{\rm crop}$ × `source_map` (§6.4) | 0.21 / 0.23 / 0.31 of 8 eps elementwise; exactly 0 off $M$ | fast | — |
| V-M6 (pass) | Each kind, random state on $M$ | $\varepsilon_0c\sum_j{\rm Re}(a_j^*S_j)=(\omega\,{\rm crop}/2){\rm Im}(\widetilde{\mathbf E}^*\cdot\widetilde{\mathbf P})$ per sample; its total zero for a Kleinman tensor | Per sample 0.09 / 0.13 / 0.18 of 16 eps of the six summands; total 2.6e-18 to 7.3e-18 of the magnitudes against 1.02e-12 | fast | A windowed $\mathbf P$ (see *Findings*) |
| V-M6 (run) | Through `NumpyWorkspace.nonlinear`, Cartesian 8 × 4, 1030 nm pulses on both branches and a 515 nm extraordinary seed; the tensor $d_{22}$ with $d_{12}=d_{26}$, nothing else | As above | Per sample 0.18 of the bound; total 9.1e-18 of the magnitudes against 1.6e-12. In a probe, a non-Kleinman change of 1e-9 of the largest element at one of nine laboratory Voigt elements (of the contracted `d_lab`, not the medium's principal-frame $d$) gives a total above the bound: by 3.2 to 349 times on seven, by 1.6 times on [0, 3] and [2, 5] | 0.7 s, fast | Kerr; the line; absorbers; elements the populated fields barely reach; diagonal elements (their own Kleinman partners); an error below about 6e-10 of the largest element at [0, 3] or [2, 5] |
| V-M3 (run) | Diagonal biaxial 1.60/1.70/1.80, $d_{11}$, plane wave at $\mathbf q=0$, 150 fs, 20 µm, undepleted ($x$ = 1.2e-4), 2 ps window | The scalar undepleted SHG law with $n=1.6$, $d_{\rm eff}=d_{11}$ in physical form, times the exact depletion factor | 3.3e-13 in intensity, 6.8e-14 rad in phase, against 1e-10 | 0.4 s, fast | $\mathbf q\ne0$ |
| Dispatch | Plane wave, $d_{22}$, 1030 nm 150 fs | Undepleted SHG energy with the derived bandwidth (+9.2e-6) and depletion (−1.77e-7) factors and an independent coupling | −1.25e-11 against 1e-9 | fast | — |
| Linear run | Each kind, $d=0$, both branches | $\exp(DL)$ of the launch | About 1e-2 of the elementwise bound (8 steps × 7 × 4 eps + 4 eps max$\lvert{\rm Im}\,\phi L\rvert$), as first reported | ≤ 0.4 s, fast | — |
| Integrators | DOPRI5 and `LowStorageRungeKutta` (auto, tabulate, recompute) on the plane-wave SHG case, 64 steps; `Multistep` | Each other | 2.2e-13 against 2.2e-11, an empirical bound (100 times the measured value; the difference is the low-storage scheme's own fourth-order truncation error, falling 16 times per halving in a probe); 1.4e-23 against 5.7e-14; the refusal by name | ≤ 0.7 s, fast | The adaptive controller under the low-storage march |
| V-L1 | Uniaxial 1.66/1.55 at $\theta=0.4$, extraordinary 150 fs at 1030 nm, waist 60 µm, Cartesian 16 × 8, 100 µm, $d=0$ | $-\nabla_{\mathbf q}k_zL$ by centred differences; $\mathbf S_\perp/S_z$ from the branch fields; $\tan\rho$ in closed form ($+0.0515663$, away from the optic axis) | Centroid 1.0e-12 and $S_\perp/S_z$ 1.0e-12 against 2e-11; direction 1.3e-16 against 1e-13; shift against $\tan\rho\,L$ 3.1e-14 against 2e-11 | 0.8 s, fast | Dispersive or biaxial media, where the mean gradient is not the gradient at $\mathbf q=0$; walk-off along $y$; walk-off in a nonlinear run (V-N3) |
| V-L1 width | 64-sample line, waist 40 µm, 1 mm (walk-off 51.6 µm, 8.6 % of the window) | $L^2$ times the spectral variance of $\partial k_z/\partial q_x$ | 1.02e-8 against 1e-7 (the centred difference's $h^2$ term) | 0.5 s, fast | Waists the product box truncates (choice 15) |
| V-L2 | Plane wave, ordinary frame, extraordinary 150 fs pulse, 300 µm | $(n(\theta)-n_o)L/c$ = −18.208 fs | Branch frame 1.87e-9 against 8.1e-9; direct frame 3.6e-13 against 1e-11 | ≤ 0.3 s, fast | Dispersive group index off the frame's branch; transverse kinds |
| V-L3 | Plane wave: a one-pole ordinary pulse in its own frame, 300 µm; constant indices, 1030 nm o and 515 nm e under both frames | $L(\langle k'\rangle-\beta_1)$ = 0.72 as (third-order dispersion); the group-delay difference +18.208 fs | 1.27e-23 s against 1.5e-22 s; 3.9e-9 against 1.6e-8 | ≤ 0.5 s, fast | Frames at another wavelength than the pulse; transverse kinds |
| V-L4 | Line 16 against $y$-invariant Cartesian 16 × 8, $d_{22}$, 1e8 V/m, 8 steps | The Cartesian $k_y=0$ row equals $n_y$ times the line; other rows zero; energy per width | Exact (bound 3.2e-12); energy 2.8e-16 | 3.4 s, medium | — |
| V-L4 parity | Cartesian 8 × 8, $d=0$, a quarter turn of crystal and beam, direct frame | The turned run, columns mapped | 2.4e-13 against 2.7e-12 | 0.6 s, fast | $d\ne0$; non-square grids; the Nyquist samples (*Findings*) |
| V-N1 | o + o → e SHG, 150 fs, $\theta$ 0.3 and 0.4, $L$ 5 to 20 µm, $\lvert\Delta k\rvert L$ 0.64 to 4.4; e + e → o with $\Delta k>0$ ($\Delta kL=2.2$); o + o → o SFG at $\Delta k=0$; type II o + e → e SFG ($d_{14}$, $\Delta k=-1.11\times10^5$ 1/m) | `limits.py` in equal-flux form, with $\lvert C\rvert$ derived from the indices and only its sign taken from the tables' gauge (the tabulated magnitude is asserted against the derived one), times a derived pulse factor | Sinc law ≤ 9.4e-7 and phase ≤ 7.2e-7 rad against 1e-5; $\Delta k>0$ 1.2e-7 and 1.2e-7 rad; SFG −4.5e-7 and 1.1e-10 rad; type II 4.6e-8 and 3.7e-8 rad | 0.3 s each, fast | Group-velocity dispersion; SFG against length or mismatch; transverse kinds ($\mathbf q=0$ only); type II at one angle and length |
| V-N4 | $d_{22}$, $\Delta k=0$, 150 fs, $\Gamma L=1$ (58 % conversion), 64 steps | Coupled-wave ODE (DOP853, 1e-12) | $A_1$ 1.43e-5, $A_2$ 2.71e-5 against 1e-4; Manley–Rowe at the peak −4.3e-5 against 1e-4; pulse energy 4.4e-13 against 1e-11 | 0.5 s, fast | Depletion with mismatch or group-velocity mismatch; $\Gamma L>1$ |
| V-N5 | Pump 515 nm, seed 800 nm, 400 fs, 5 µm, $\Gamma L=1.5$; one-pole index with $\Delta k=+4.05\times10^5$ 1/m; degenerate at $\Gamma L=1$ | $\cosh^2\Gamma L$ = 5.5338; $1+(\Gamma/g)^2\sinh^2gL$ = 4.2620; the idler phase; the seeded ODE (gains 7.389, 0.1353) | −1.3e-5 against 1e-4; −3.4e-5 against 5e-4; idler phase 4.3e-6 rad against 1e-4; −5.0e-5 and −1.4e-4 against 1e-3 | 0.5 to 0.7 s, fast | Idler amplitude and photon balance; below threshold; pump depletion |
| V-N6 | o + o → e, 150 fs, 3e8 V/m, 300 µm, $\Delta kL$ −66.6, −38.6, +55.9 | The ODE; `cascading_phase_rate` × $L$ × the finite-length factor; the $1/\Delta k$ scaling | ODE −3.0e-4, +2.9e-4, −2.8e-4 against 6e-4, the walk-off envelope alone (the ODE holds the conversion term, which therefore does not enter this comparison), at 0.46 to 0.50 of it, serial and under `-n 4`; law −3.9e-4, −8.8e-4, −1.0e-3 and scaling 4.9e-4, each against 2e-3, the derived envelope (walk-off 6e-4 plus the conversion's second-order term, at most 1.76e-3) rounded up; the law also per case against the ODE's own conversion term plus 6e-4 (6.9e-4, 1.76e-3, 1.35e-3), at 0.56, 0.50 and 0.76 of it | 0.6 s each, fast; scaling 1.1 s, medium | Intensity dependence; a wider $\Delta k$ range |
| V-N7 | One-pole uniaxial, $d_{22}$ with $d_{12}=d_{26}$, plane wave, 300 fs, matched e harmonic ($\theta$ = 0.818 rad) beside the o + o → o harmonic at $\lvert\Delta k\rvert L=15\pi$ ($L$ = 107 µm, a maximum of the sinc law), 64 fixed steps | The undepleted integral with each wave's group delay and the bin-frequency term; $\Delta k$, the couplings and the group delays from `forward_branches`, the solver that builds the tables, so the row checks the pass and the stepper, not the branch solver | e magnitude 9.5e-6 against 1e-4, its phase 2.5e-4 rad against 1e-3; o complex ratio 2.25e-4 against 1e-3, unchanged at 128 and 256 steps (the reference's omitted dispersion); at 4 steps the o ratio is off by 10.3 (asserted > 2) | 1.0 s, medium | The step controller (note 3): open; depletion; transverse kinds |
| V-E1 | $M$ at load, `finish`, both branches of the split, both schemes; the source and the absorber term | Exact zero off $M$ | Exact | fast | — |
| V-E1 shares | Each kind and the off-mask configurations; a white $\mathbf P$ for the zero and Nyquist bins; 1030 nm and 1030 + 515 nm pulses | A direct sum from the two-sided spectrum; the real-space total; the analytic shares 2/3, 1/3 and 4/9, 5/18, 5/18 | ≤ 3.0e-16 of the total (direct sum) and 8.3e-16 (white $\mathbf P$, re-measured) against 8(fft bounds) ≈ 1e-11; about 1e-16 | ≤ 0.6 s, fast | Weighted shares (*Findings*) |
| §6.5 absorbers | Node collar on a 32-sample line and on Cartesian 20 × 22; temporal collar in both schemes; $d=0$ | Brute force with the collar in time; the node rate's energy rate; the split replayed in NumPy; the in-stage generator's exact exponential; the derived second-order deficit | 2.1e-16 to 3.1e-16 against 4.1e-12 to 8.2e-12; about 1e-16 to 2e-16 against 1e-12 (rounding; 2.2e-16 as reported, 1.25e-16 re-measured); 8.1e-16 against 7.3e-12; 3.4e-16 against 1.3e-10; deficit within 0.05 and 0.10 of its prediction | ≤ 1.1 s; Cartesian collar medium | The two-dimensional collar design and a march on it; a populated sample next to the cutoff (V-E2) |
| V-E5 | Below-band case: Cartesian 8 × 4, uniaxial 1.66/1.55, $d_{22}$ with $d_{12}=d_{26}$, 150 fs, 1e9 V/m, 100 µm, $\Gamma L=0.57$ (2/3 of the source below the band); off-mask case: 2.5 µm half-width, 650 and 900 nm 20 fs pulses (31 % of the in-band source off $M$, 1.6e-3 of the energy moved between bands) | Equal-flux energy at launch | 2.8e-11 and 3.1e-12 at 64 steps; drift falling about $2^7$ per halving, against empirical bounds on 32 steps (1e-7, 1e-8) and a halving check | 6.1 s and 9.3 s, medium | Kerr; absorbers; the line; dispersive media; the controller |
| §6.8 memory | Ledger rows on each kind; a stage's traced peak; the node formula per node at chunks 1 and 16; the node phase against a fine volume | `nbytes` of the held arrays; `tracemalloc` | Peaks 0.77 / 0.67 / 0.81 of the rows; the node phase 0.13 of a fine volume (allowance 0.20; re-measured) | ≤ 0.6 s, fast | Grids beyond the builder's |
| §6.8 absorber term | Each kind at chunks 1 to 128, temporal in-stage | `tracemalloc` | At most 5.94 `n_to` reals per node (plane wave, chunk 1) against 6.0 with 15 % slack; node collar alone 63.4 B per sample (re-measured) | ≤ 0.3 s, fast | — |

Each test group was checked against at least one deliberate error (a mutant), run on a
copy or restored before the next step, and its tests failed on it: among them the
dispatch removed, the prefactor conjugated or its sign flipped, the source conjugated,
$d$ scaled by 1 + 1e-4 or by 2, the cross products not doubled, the operator's sign on
either branch, the branches swapped, $\mathbf q$ mirrored in the column map, $x$ and $y$
exchanged in the column map or the node layout, the mask removed from each place it is
applied, the temporal product taken per column, the zero and Nyquist weights doubled,
and a pass taking all nodes at once. Survivors, argued equivalent or out of the test's
reach: a conjugated prefactor and a uniform source scale in the energy rows (both keep
$\sum{\rm Re}(a^*S)=0$); a uniform scale of 1e-5 in V-N7 (below its 1e-4); the operator
sign in the parity test (it acts alike in both orientations). Coverage: `crystal_pass.py`
at 100 % of statements and branches; every line added to the other backend modules and
to `quadratic.py` covered.

**Rows of Part I and where they stand.** Two lists, by where a row stands.

- *Validated by an earlier part, at unit level:* V-A1 to V-A4, V-M1, V-M2 (its physics
  part), V-M3 to V-M6, V-K2 (its identities), V-G1 and V-G2 (without their output
  parts), V-G3, V-G6 and the slab reference, by Phase 0 and *Physics follow-ups*; V-E4's
  refusal at translation, by *The seam*'s contract tests (the taper refused by name, not
  through a public entry point). This part adds V-M3, V-M5 and V-M6 through the pass and
  a run (*Verification* above).
- *Validated nowhere yet:* V-A5 (material-name independence, which Phase 0 lists as not
  done); V-N2 and V-N3 (focused SHG, the launch builder's part); V-N8; V-N9 in a run
  (Phase 0 measured the slab reference, not a run) (V-A5, V-N2, V-N3, V-N8 and V-N9 in
  a run since validated by *The entry point and the closing record*, through
  `from_crystal`); V-E2, V-E3 and
  V-E6 (they need statistics and `absorbed_energy`; validated since by *The statistics
  and output*); the output parts of V-G1 and V-G2, and V-G4 and V-G5 in a run (V-G5 and
  the output parts of V-G1 and V-G2 since validated there; V-G4 since validated at the
  launch builder by *The entry point and the closing record*); the Kerr rows V-K1, V-K3, V-K4 and V-K2 in a run (Phase 2); the parity
  rows (V-P1 in Phase 2, V-P2 with the native backend).

Of §7's convergence studies (three levels in step, band and window, and transverse
spacing and window) none is run: the two-level checks of V-E5 guard against a
conservation floor and are not convergence studies. V-N7's step-controller clause (note
3) **is not done in this part**: the test checks resolution on a fixed schedule. An
adaptive crystal run already completes and reports its step counts (*Part I and The
seam against the code*, item 8); a test that the controller resolves the weak band is a
later part's. (Both since done by *The entry point and the closing record*: the
convergence ladders, on V-N4's depleted case, and the controller clause.)

**Branch check.** At commit 89e72ea0, with this record's text in the working tree (no code
differs), on macOS arm64 under `pytest -n auto`, the fast suite gave 22443 passed, 58
skipped and 5 expected failures in 637 s (10 min 37 s wall). The crystal medium tier
(`pytest -m medium tests/backends -k crystal`, serial) gave 7 passed in 24.5 s, its test
calls summing to 21.9 s, against the medium tier's budget of 3500 s in all. The SEP
checks, the structure tests, the figures (no change), the docstring lint and the
changelog check passed. After the later corrections (commits 2f8cae60 to f6beb115), the
part's targeted tests (`pytest -n auto tests/backends -k crystal tests/nonlinear
tests/translate tests/test_seps.py`) gave 504 passed, and the structure tests, the
docstring lint and the changelog check passed; the full suite was not run again. The
pass's `polarisation` output was bit-identical before and after its steps were shared
with `mask_shares` (three cases, and the shares too), and every residual the part's
tests compare was unchanged by the move of the tests' helpers.

##### Not done

- **Statistics and output**, `absorbed_energy`'s accounting at the two places $M$
  removes content (choice 12), the mask diagnostic's output and warning (its threshold
  has no value, Appendix E), the boundary monitor on the branch amplitudes, which is
  refused by name until then (choice 16), and any reading of the energy outside the
  product box: the next part, *The statistics and output*, which builds them.
- **The public entry point `Simulation.from_crystal`, the launch builder and the driver**,
  which should refuse `Multistep` before translation with the backend's wording: later.
- **The native backend** still refuses the route by name; **the Kerr term** is Phase 2.
- **The Cartesian two-dimensional absorber design** is exercised only at translation
  level and by one node-rate test on a 20 × 22 grid, with no march on it.
- **Bit-exact independence** of the branch tables from the tile size, and the pass's
  identical bits for equal chunks, were observed on macOS arm64 only.
- **The model `crystal_memory`** is unchanged (*Findings*, memory), and **the engine's
  held trial** is not patched.
- **Validation rows** as listed under *Verification*.

#### The statistics and output

This part was drafted by Opus 5.5 (AI) from the commits, the tests and the measurements
recorded while the work was done; every number is as reported when its test was written
or last changed, and none was re-measured for this record except the branch check at
its end. It is for the author and the maintainers to check. Section numbers (§) and test
identifiers are those of Part I as revised on 2026-12-11.

##### Scope

- What a crystal run reports and writes, which *The reference pass* left refused: the
  statistics of §6.5 and their refusals, `absorbed_power` and the new `absorbed_energy`
  (§6.6), the mask diagnostic as a reading with its warning (§5.6), the share of branch
  energy outside the product box (§6.7), the boundary monitor on the branch amplitudes
  (§6.5), the run record and the file (§5.6, §9 C10), and the reader of a crystal file,
  with every other reader refusing one (§5.6). Implemented on 2026-12-12 by Opus 5.5
  (AI) for Chris Brahms, the contributor revising this SEP. The native backend still
  refuses the route by name; the public entry point `Simulation.from_crystal` and the
  launch builder are a later part.
- Commits: 11bf30ae and aedc7c30 (the magnetic map); e4683eeb, cbb3f0df, a1b592ae and
  c1cd2f19 (admission and refusals); 112c3218, b2039ade, f52b155d, 31052302,
  b0632eec, db9a462a and 44ffb565 (the whole-plane, time-domain and real-space
  statistics); f218d62d and 40060162 (the absorbers' account); 40c7c85e, 1e80d31f,
  3c63851a and 4627b913 (the readings, the warning and the monitor); 774609e2,
  2577ec01, 202524ce, c74352ba, 3c16bd64 and fba73699 (the record and schema 4);
  571ac062, 6dec9d3a, af5808bf and ce8a27c6 (the reader and the refusing readers);
  then 1f54e9d6, 66a5d497, 887b7d59, 4d4f971d, 08688922, a971adac, f29d97f0 and
  dfee9194 (corrections, the pages) and this record; 4823ae2c to 7f851b68 (*Corrections
  after this part was first recorded*). They interleave with the last commits of *The
  reference pass* and the first of the launch.
- New modules: `crystal/poynting.py` (P), `backends/crystal_statistics.py` (B),
  `driver/crystal_record.py` (D), `processing/crystal.py` and
  `processing/_examples.py` (X); the one new layer edge, X → T, is from
  `processing/crystal.py` to `translate/crystal.py` (a file's map is rebuilt by the
  code that built it). Changed: `stats/catalogue.py`, `stats/evaluation.py`
  (`default_spec("crystal")`), `output/{capability,records,metadata,hdf5}.py`,
  `backends/session.py`, `backends/numpy_ref/{statistics,workspace,backend,session,
  dense,crystal_pass}.py`, `translate/{problem,crystal_assembly,crystal}.py`,
  `crystal/medium.py` (`laboratory_permittivity`), `driver/{run,metadata,estimate}.py`,
  `capabilities.py`, and one refusing line in each of 44 processing and plotting
  readers; the design pages, the results manual, the layers figure and changelog
  fragments.
- Size: summed over the part's commits to f2dbbb4c, each commit counted on its own,
  5482 lines of source added and 899 removed; as one difference from before the first
  to the last (`git diff --shortstat 11bf30ae^..f2dbbb4c -- src`), 5038 added and 417
  removed, a count that also holds the interleaved commits of *The reference pass*
  (100 added, 62 removed). The corrections add 134 and remove 21. The four new source
  modules hold about 2700 lines; about 8000 lines of tests were added, in eleven new
  test files.
- **The proposal is still not accepted** (Q12).

##### Delivered

- `solprop.crystal.magnetic_map(electric, k_z, omega, q_x, q_y)`, the branches'
  $\mathbf h_j=\mathbf k_j\times\mathbf e_j/(\omega\mu_0)$ with $\mu_0=1/(\varepsilon_0
  c^2)$ written out, and `axial_flux_density(electric, magnetic)`,
  $\tfrac12{\rm Re}(E_xH_y^*-E_yH_x^*)$. $F_H$ is formed where a statistic needs it and
  never tabulated (§6.5); `backends.crystal_statistics.magnetic_field_map` forms it from
  the tables, with $k_z=-{\rm Im}\,D+\beta_1\omega$ on $M$.
  `solprop.crystal.laboratory_permittivity(principal, rotation)`, which
  `CrystalMedium.permittivity_lab` now calls.
- The admission (`stats/catalogue.py`): five new statistics, `branch_energy` `(2,)`,
  `branch_spectrum` `(2, n_omega)`, `absorbed_energy` `(2,)`, `mask_shares` `(4,)` and
  `product_margin_share` `(2,)`; `CRYSTAL_STATISTICS` (the eighteen names of §6.5's table
  and the two readings), `CRYSTAL_PLANE_WAVE_REFUSED` (`fwhm_r`, `beam_radius`),
  `CRYSTAL_REFUSALS` (25 names in seven groups, each with its reason),
  `CRYSTAL_SHAPES`, `ABSORBED_ENERGY_CHANNELS` and `crystal_refusal(names, kind)`;
  `default_spec("crystal")`. The capability `"crystal"`, its statistics whitelist and
  the separate reader set `CRYSTAL_READERS` (`output/capability.py`). Every door refuses
  a name the route does not admit, by name: translation, `statistics_unavailable`, the
  backend's own and the collector; a crystal-only name is refused on every other route.
- `backends.crystal_statistics.collect_crystal(spec, state, z, *, grid, problem, tables,
  node_chunk, mask_warning, readings=None)`, to which `ReferenceStatistics.collect`
  hands a crystal problem, with `CrystalReadings`, `check_mask_warning`,
  `mask_share_ratios` and `warn_mask_share`; the monitor's `crystal_monitor_power`,
  `crystal_boundary_energies`, `crystal_split_sums` and `crystal_monitor_refusal`.
  `MaskShares`, `crystal_energy` and `off_mask_energy` are now defined here, in a module
  that imports no backend, and re-exported by `crystal_pass.py` (*The reference pass*,
  *Delivered*, lists them there).
- The reference backend: `NumpyWorkspace.bind_crystal_statistics(*, mask_warning)`,
  `absorbed_energy()`, `absorbed_ledger`, `hold_interpolated`,
  `forget_crystal_statistics` and `drop_pending`; `CrystalPass.absorber_term(lab, *,
  channel=None)`, one absorber's term alone; `NumpyRefBackend.bind_crystal_statistics`;
  `run_problem(..., mask_warning=...)`.
- `driver.crystal_record.crystal_record(problem, tables, *, medium, orientation, space,
  feedback_omega, mask_warning)`, `metadata_for(..., crystal=)`, the hashed field
  `RunMetadata.crystal`, `SCHEMA_VERSION = 4`, the kind `"crystal"` and the file's
  `/crystal` and `/crystal/synthesis` groups.
- `solprop.processing.crystal`: `crystal_field_map`, `rebuilt_field_map`,
  `laboratory_field`, `branch_amplitudes` and `crystal_statistic`, not re-exported from
  `solprop.processing`; `translate.crystal.branch_tiles_from_permittivity`, the step of
  `branch_tiles` that reads only the laboratory permittivity, which the rebuild calls.

##### Choices where Part I is silent or needs changing

Each is listed with what Part I says, what the build does and, where Part I needs it,
the wording. Part I is unchanged.

1. **A custom rate is refused at translation (§6.6).** Part I: `custom` "is refused".
   `assemble_crystal` refuses a nonzero `Absorber.user_rate`, the one way the entry is
   filled, so the tables' spectral rate is the collar's alone and `absorbed_power`
   reports `custom` as 0.0. Wording: "a custom spectral rate is refused at
   construction; the entry is 0".
2. **`absorbed_energy` has two entries, `node_collar` and `temporal` (§6.6).** An
   in-stage absorber is integrated by the trapezoid rule over accepted steps, from its
   power at the step's start to its power at the end before the split; the split
   temporal absorber exactly, as the energy before the split less the energy after the
   split and the mask, so the mask's removal after it is counted with it (§6.5). The
   spectral collar's and the ramp's removal are rates in `absorbed_power`, not
   integrated, so the launch energy equals the final energy plus the sum of
   `absorbed_energy` only when those two are off. Wording for §6.6: "integrates the
   node collar and the temporal absorber; launch = final + absorbed holds with the
   spectral collar and the ramp off".
3. **The mask after an in-stage term removes nothing.** The state is on $M$ at every
   accepted plane, so $\langle a,Mg\rangle=\langle a,g\rangle$ for any stage term $g$:
   the in-stage absorbers' power is the full sum, and the mask at a step's finish
   removes exactly 0.0 under the in-stage scheme (asserted, V-E2). Part I needs no
   change.
4. **Per-branch statistics are new names (§6.5).** `branch_energy` and `branch_spectrum`;
   `energy` stays the total, shape `()`. `energy_window` is `(n_windows, 2)` and
   `peak_power` `(2,)`, `peak_power_window` `(n_windows, 2)`, each branch summed over
   the columns: the modal shapes would be per column, which nobody reads. The catalogue
   states these shapes and the memory estimate charges them (`CRYSTAL_SHAPES`). Wording
   for §6.5's table: the names and shapes.
5. **The time-domain statistics are cycle-averaged (§6.5 note 1).** Part I names no
   averaging. `peak_power_total` is the peak over $t$ of
   $\sum_cw_c\tfrac12{\rm Re}(E_xH_y^*-E_yH_x^*)$ of the per-column analytic signals,
   `peak_power` the same for one branch's field, `analytic_flux` the branch-diagonal
   peak $\max_t\sum_cw_c\tfrac{\varepsilon_0c}2\sum_j|a_j(t)|^2$; the difference is the
   cross-frequency flux (within a branch, $\mathbf e_j(\omega)\times\mathbf
   h_j(\omega')\ne\varepsilon_0c$ at $\mathbf q\ne0$, and between branches), which the
   equal-flux bookkeeping omits. The existing spatial routes report cycle-averaged
   intensities, so a reader comparing routes gets the same kind of number. Wording for
   note 1: "the cycle-averaged flux of the analytic signals".
6. **The plane wave's statistics (§6.5).** Its one column is the axis: it admits
   `peak_intensity` (equal to `peak_power_total`), `on_axis_intensity` and
   `on_axis_spectrum`, and refuses `fwhm_r` and `beam_radius` by name.
7. **Every other name is refused by name, in groups (§6.5).** The modal centroid and
   widths (`omega0`, `fwhm_t`, `fwhm_t_outer`, pointing to `branch_spectrum` and
   `peak_power`), the general-modal metric, `zdw` ("a crystal has no modes"), the gas
   profiles, the plasma and species names, the apertures (#955) and the quadrature error;
   a general modal reader name gets its own reason.
8. **Periodic statistics are refused (§6.5).** Nothing routes the between-planes channel
   to the crystal collector; translation refuses a periodic request by name. Wording:
   "periodic statistics on the crystal route: a later phase".
9. **A windowed statistic without a window is refused at translation.** The other
   routes refuse it as they collect it; the crystal collector is its own, so the
   refusal sits in the route's statistics check, which assembly and `validate_run` both
   call.
10. **The mask diagnostic is a statistic and a warning (§5.6).** `mask_shares` is
    `(below/on, above/on, off/on, on/total)` of the diagnostic of the state at the
    plane: the first three relative to the part on $M$, as §5.6 says, the fourth the
    part on $M$ as a share of the total, so the shares of the total are $r_ir_3$. When
    the part on $M$ is zero the first three are `inf` where their part is not zero and
    0.0 where it is, and the fourth 0.0; a finiteness check admits that `inf` and no
    other. The warning compares the off-mask ratio with a level that is a required
    keyword with no default (Appendix E gives none), `None` meaning no warning; it is
    logged once per run. The level is not a field of `StatsSpec`, whose record enters
    every route's hash; it travels through `run_problem` to the backend and is recorded
    in the crystal record, outside the resume key. Wording for §5.6: "relative to the
    part on $M$, with that part's share of the total".
11. **The product-box reading is `product_margin_share` (§6.7).** Per branch, the energy
    in columns where `tables.product_box` is false over the branch's energy: the box's
    closed rule is decided per column once (*The seam*), and no edge is tested again. It
    is exactly 0 on a plane wave. No temporal aliasing reading: translation already
    refuses a fine grid whose Nyquist lies below twice the highest active bin.
12. **The boundary monitor reads the cycle-averaged branch power (§6.5).** See
    *Findings*. Only a monitor built on the column weights with time edges is admitted;
    a transverse edge is refused by name, a reduction of §6.5's "temporal and transverse
    edges". The check runs where a session is prepared and where the monitor is bound,
    so a session built directly cannot bypass it.
13. **The record is a new hashed field, and `spatial` is `None` (§5.6, §9 C10).** The
    spatial record requires a flux model, which a crystal run lacks, and every spatial
    reader keys on it. A non-crystal record omits the field, so its text and hash
    change only by the schema number.
14. **The plane wave's measure is `"per_unit_area"`,** accepted on a crystal record
    only.
15. **The file stores the field map, and the rebuild is a check (§5.6).** Part I: "The
    field map is rebuilt on the host by the same `solprop.crystal` function that
    translation used." The record holds $F_E$ (`field_map`, float64, 48 B per
    transverse-spectral sample, held once in a file when it exceeds the inline limit of
    the record, and twice, in the record's text and as a dataset, for a plane wave), the
    mask and $k_z$, so that raw output is read without the solver; the reader uses the
    stored map. `rebuilt_field_map` rebuilds it from the recorded principal
    permittivity at the active bins, the rotation, the thresholds, the transverse grid
    and the anchor through `branch_tiles_from_permittivity`, and refuses a file whose
    gauge rule is not the one it knows, naming both; the stored map is still read.
    Wording for §5.6: "the stored map is read; the rebuild by the same function is a
    check, exact on the writing machine and library build".
16. **Schema 4.** The crystal kind is the only change of the file format; a schema-3
    file is refused, naming the releases that wrote it: 0.3.0 and 0.4.0 both write
    schema 3, so the remedy names "0.3 or 0.4".
17. **Readers (§5.6).** Of 67 public processing and plotting readers that take an output
    handler, 59 refuse a crystal file by name and point to `solprop.processing.crystal`;
    8 read it: `grid_of`, `nearest_plane`, `layout` and the five crystal readers. An
    introspection test enumerates them, so a new reader without a decision fails. A
    statistic is read with `crystal_statistic(output, name)`, which returns `z` and the
    values. The statistics names and the reader names are separate sets: one set would
    admit the readers `energy` and `peak_power`, which read columns as modes.
18. **`absorbed_energy` on a resumed run is refused.** The account is kept from the
    launch and a resumed start does not carry it yet (*Not done*); a low number would
    be worse than a refusal.
19. **NaN widths.** `fwhm_r` and `beam_radius` are NaN where they are undefined, as the
    catalogue defines them and the free route returns them (a dark plane, a $1/e^2$
    ring outside the inscribed circle); any other non-finite value is refused by name.

##### Findings

- **The temporal absorber acts per laboratory node (§6.5 item 3).** *The reference
  pass* found it; this part derives the account for it. Under the split scheme the
  account adds the energy before less the energy after on the states the run holds, so
  it telescopes exactly, whatever transforms the per-node product takes: measured
  1.0e-15, 4.4e-16 and 2.0e-16 of the launch energy $U_0$ (plane wave, line, Cartesian)
  with 4.9e-2 of $U_0$ removed. The in-stage terms have no closed-form step integral
  once the source acts, hence the trapezoid (*Verification*, V-E3).
- **The file stores the field in the optics convention.** The stored `/field` is
  $(-1)^k$ times the conjugate of the kernel's samples, not the kernel's samples; the
  file says so (`field_convention`), and since $F_E$ is real, $E=F_EA$ holds in either
  convention. `/crystal/synthesis` holds the full frequency axis, `n_t`, `dt`, the
  kernel's phase origin `t_first` and the stored one `t_origin` (the window centre),
  the node axes and a recipe in words that forms $E(\mathbf r,t)$ from a saved plane
  with NumPy alone; an independent reconstruction that follows the recipe with h5py and
  NumPy agrees with the library to 0.8, 1.6 and 1.8 eps of the peak. Every dataset of
  `/crystal` carries `units` and `description`; an undescribed entry is refused when
  written.
- **The resume key holds what the caller asked for and the exact inputs.** The kind and
  grid, the permittivity at the active bins, the orientation, the medium and its
  laboratory tensor, the frame as requested, the thresholds, the gauge rule and its
  anchor, the label names and the rates. Beside the key: what the solver derives (the
  map, the mask, $k_z$, $\beta_1$, the label direction, the feedback index), the texts
  of refusals, the warning level (it changes what a run reports, not what it computes)
  and `synthesis`, which follows from the keyed grid. A rounding difference between
  builds or a reworded error then does not refuse a resume; the cost is that a change
  in a derived number, as from another frame solver, does not change the hash. Tests
  change keyed and unkeyed entries one at a time and check the hash.
- **What the medium check cannot distinguish (§5.6).** `crystal_record` refuses a medium
  and orientation that are not the run's: the laboratory tensor exactly, and at every
  admitted active bin of $\mathbf q=0$ and of the column of largest $|q_x|$ admitted at
  the anchor, the axial wavenumbers (on the scale $|k_z|+|\beta_1\omega|$, within 64
  eps) and the sign-free products $e_ue_v$ of each branch's field (within 64 eps over
  the separation of the branch's root from its nearest other root, the smaller of the
  separation margin and the forward split). At one frequency $\mathbf q=0$ sees the
  transverse block of $\eta=\varepsilon^{-1}$ and $\eta_{xz}$, $\eta_{yz}$; the
  off-axis column adds $\eta_{zz}$. It cannot tell apart: on the plane wave, $\eta_{zz}$
  at every bin (nothing a plane-wave run computes depends on it; a map rebuilt off the
  axis and the feedback estimate would); on a line or Cartesian grid, $\eta_{zz}$ where
  the off-axis column is not admitted; and a rotation with the run's laboratory
  permittivity and tensor, such as a uniaxial crystal turned by π about its optic axis.
  A mirror ($\psi=\pi$, or $\theta\to-\theta$) keeps $k_z$ at $\mathbf q=0$ and is
  refused by the products ($E_z$ against $E_x$) on every kind. The wavenumbers are held
  about a thousand times tighter than the products: indices scaled by $1+5\times
  10^{-13}$ are refused by the wavenumbers alone (excess 17.6 over their bound, 0.035
  for the products), on every kind. The check costs 0.87 to 1.48 ms against about 150 ms
  of assembly.
- **V-E2's configuration cannot be built as written (§7).** Part I: "a populated sample
  next to the cutoff with the node collar and the temporal absorber on". Light next to
  the transverse cutoff lies in a node collar's unprotected band: on the cutoff medium,
  grids of 32 to 96 samples at a 2.5 µm half-width with collar fractions 1.5 to 8 and
  rates 3e5 to 3e6 are either refused ("collar too narrow for its band") or fail the
  collar's design check, at 1e-4 to 1.8e-2 of the launch energy against its 4e-8
  budget; a wider window at the same spacing is refused because the protected band
  reaches beyond 0.9 $k$, and a collar rate of 2e6 fails the check at 4.09e-2. The row
  is tested in substance by two configurations: the node collar with the split temporal
  absorber, light within six bins of the active band's long edge, and the split
  temporal absorber alone next to the cutoff (*Verification*). Proposal: split the row
  into these two.
- **The account at an interpolated plane, and on resume.** At a plane that dense
  observation interpolates, the account is that at the step's start plus a trapezoid to
  the plane with the interpolated state's in-stage power (without it, the end of the
  crossing step's account was read: −2.6e-2 $U_0$ at 0.37 $L$); dense observation beside
  the split absorber is refused at translation, so no split channel reaches it. A
  resumed start refuses the statistic.
- **The monitor's definition (§6.5).** Part I: the monitor "reads
  $\tfrac{\varepsilon_0c}2|a_j|^2$ in the edge cells". The build reads $P(t)=\tfrac12
  \sum_cw_c\sum_j|z_{jc}(t)|^2$, $z$ the per-column analytic signal, which is that
  cycle-averaged form. A column's real signal pairs $\omega$ at $\mathbf q$ with
  $-\omega$ at $\mathbf q$, where the field pairs it with $-\omega$ at $-\mathbf q$, so
  the instantaneous per-column power is not translation-invariant: for a beam displaced
  by 150 µm it moved the guard shares by 8.6e-4 (low) and 1.65e-3 (high) of the total;
  the cycle-averaged power moves them by 6e-17. Its total equals the energy at every
  bin, end bins included; it equals the laboratory flux at every node to 4.6e-15 of the
  total on a line and 1.4e-8 on a Cartesian grid, where out-of-plane columns carry a
  cross-frequency flux the equal-flux power omits. The monitor's removal under the split
  scheme equals the account's to a residual of 2.2e-16 $U$ once the end bins' share and
  the cycle-oscillating term are counted. Only time edges are watched: the per-column
  power has no node-space edge. Proposal for §6.5: "the cycle-averaged power of the
  per-column analytic signals; the transverse edge waits for a node-space reading".
- **The warning level has no default, and stating one costs a source pass.** Appendix E
  gives no level. A run that states one takes the diagnostic at every saved plane,
  whether or not `mask_shares` is asked, so that the warning it promises can fire: 2.6
  ms against 0.09 ms per plane for the other statistics on 16 × 8 columns with
  `n_t` = 256 (26 ms against 0.8 ms at `n_t` = 2560). `None` costs nothing.
- **The off-mask ratio is identically 0 on the plane wave.** Its one column, $\mathbf
  q=0$, is never off $M$, so a warning level there never fires. Measured inputs to
  Appendix E's level (no value chosen): 0.414 (line) and 0.789 (Cartesian) for a random
  state on $M$ of the cutoff grids; 2.7e-13 for the cutoff line's launch; and, from *The
  reference pass*, 0.31 of the in-band source in V-E5's off-mask case. The off-mask
  ratio of V-E2's case and the product-margin shares of the V-N cases were not measured
  in this part; every V-N case runs on the plane wave, where the product-margin share
  is exactly 0, so none of them informs the product margin.
- **Widths are taken about the fluence centroid (§6.5 note 3).** So that walk-off moves
  a beam without widening it, as the free route does; the on-axis statistics stay at
  the window centre. On a resolved equal-flux Gaussian on the ordinary branch, the
  second-moment radius is $w(1-1/(2(kw)^4))$: $E\propto(k_z/k)^{-1/2}$ and the closure
  $\propto(k_z/k)^{1/2}$ at fixed flux, so the fluence's second moment gains
  $-q^2/(4k_z^4)$; measured −3.686e-12 at $w$ = 60 µm on a 64-sample line against −3.67e-12
  predicted, 1.6e-14 after the term against a rounding bound of 2.5e-12, which the test
  fails without the term. On a 64 × 64 Cartesian grid (400 µm half-window, at the
  launch) the second-moment radius exceeds $w$ by 1.5e-5 at 60 µm, about $5/(kw)^2$:
  with the field map frozen at its $q=0$ value 1.4e-6 remains, and with $k_z$ frozen as
  well 3.9e-13 (rounding), so the excess is the $q$-dependence of $F_E$ (nine tenths:
  the polarisation turning and renormalising with the wavevector) and of $k_z$ through
  $F_H$ (one tenth); the statistic itself is exact. A probe, not a committed test. The
  $1/e^2$
  radius and the FWHM carry the shared helper's interpolation between nodes, 0.5 to 2
  %.
- **The peak is read at the grid's time samples.** A Gaussian of intensity FWHM $\tau$
  peaking $\delta\le dt/2$ from a sample is underestimated by $1-\exp(-4\ln2\,\delta^2/
  \tau^2)\le4\ln2\,\delta^2/\tau^2$ (6.8e-4 measured against 7.0e-4 predicted in a probe);
  `peak_intensity` and `on_axis_intensity` are sampled the same way.
- **Fixtures on 16 × 8 grids are not resolved beams.** On the shared 16 × 8 Cartesian
  grid with a 75 µm waist the launch carries 4.1 % less energy than the continuous
  Gaussian ($dy$ = 75 µm, the waist); the 16-sample line loses 2.9e-4 per axis to the
  product box. A 60 µm waist gives second-moment radii of 64.6 µm (line) and 96.2 µm
  (Cartesian) and FWHMs of 80.4 and 84.0 µm, against 60 µm and 70.6 µm analytic, with
  99.6 % and 84.4 % of the launch kept: the box clips a spectrum still at 0.20 and 0.67
  of its peak, and the clipped Gaussian rings. Width tests run on a 64-sample line;
  the coarse grids test the statistic against a synthesis of the same state.
- **Memory of the sampled statistics (§6.8).** The time-domain statistics hold 140 to
  184 B per column and coarse time sample of a node chunk of 16 (one product of
  components and one branch at a time); the real-space ones four state volumes plus the
  chunk's signals: measured 5.0 at a chunk of 1 or 16 on a 32 × 32 grid (5.6 at 16 on
  16 × 8, where the chunk is an eighth of the plane) and 14.4 with every node in one
  chunk; the on-axis ones 2.0 to 2.7, and 5.8 with every node; `energy` 1.38 state
  volumes, the
  other whole-plane statistics 0.26 at a chunk of 16. Keeping the account raises
  `finish`'s peak to 7.0 state volumes against 1.1 in-stage, and 5.8 against 5.0 under
  the split scheme, on a 32-node line. None is in the memory ledger.
- **Readers take the record and check the group mirrors it.** The reader reads the
  record (`meta/json`), so it works on an in-memory output and a file alike; on a file
  it compares the `/crystal` group's gauge rule and anchor with the record, and the
  plane wave's two copies of the map bit for bit, and refuses a file whose group was
  edited. Every entry of the group mirrors the record, dtype included.
- **The capability statement names the readers a crystal file admits.**
  `capabilities.output()` on a crystal file reports the basis `"crystal"`, the general
  accessors and compression refused, the 15 column readers refused, and, in
  `admitted_readers`, the crystal readers, the only ones that read it; the other 44
  refusing readers are not listed one by one. `admits()` answers for `OPERATIONS` only
  and refuses any other name.

##### Part I and earlier parts against the code

1. §6.6 says `custom` "is refused": choice 1. §6.6 does not say which absorbers
   `absorbed_energy` integrates, nor that the balance needs the others off: choice 2.
2. §6.5's monitor row names the transverse edge: refused, choice 12.
3. §5.6's rebuild "by the same function": the stored map is read, choice 15.
4. §6.5's table: "Dense observation admitted with the conversion of the next row" is not
   done; translation still refuses dense observation beside the split absorber.
5. §6.5 note 1 names no averaging: choice 5.
6. The memory estimate charged the modal shapes on the crystal route, undercounting
   `peak_power` and `peak_power_window` on the plane wave (8 B and 8 `n_windows` B per
   plane) and overcounting a line or Cartesian grid: corrected, and a test runs every
   admitted statistic on each kind and finds the charge equal to the bytes stored; every
   other route's figure is unchanged over the whole catalogue.
7. *The reference pass*, choices 9, 12 and 16, *Delivered* and *Not done*: statistics,
   the account and the monitor are now built, and the energy functions are defined in
   `backends/crystal_statistics.py` (notes added there). *The seam*, choice 16: the
   statistics of §6.5 are admitted, periodic ones refused.

##### Verification

**Tests, their references and measured errors.** "Measured / tolerance" gives the
departure and the bound in the test's own measure, as reported when the test was written
or last changed; every test passed again in the branch check below. Grids: the builder's
(plane wave, 16-column line, 16 × 8 Cartesian, half-width 300 µm, 129 bins, `n_t` = 256)
unless a row says otherwise; media are synthetic uniaxial (1.66/1.55 at 0.4 rad) or a
tilted biaxial (1.5/1.6/1.7) crystal with test thresholds and test warning levels
(Appendix E sets none). The bounds are `tests/bounds.py`'s: $\gamma(n)$, and `fft_bound`,
a ladder constant 1000 to 10000 times the residuals.

| Row | Case | Reference | Measured / tolerance | Validated to; not covered |
|---|---|---|---|---|
| V-E1 (remainder) | `mask_shares` through `run_problem`, 1030 + 515 nm pulses, plane wave; random states with content off $M$ on the cutoff grids | The diagnostic of the state (bit-equal); the test's unmasked synthesis; the analytic 4/9, 5/18; a laboratory synthesis of the off-mask ratio from $F_E$, the Voigt products and the window | Bit-equal; 5.6e-17 against `fft_bound`(5120) = 1.48e-12; the recovered shares sum to 1 within 8 eps; off-mask ratio 0.414 and 0.789 to 4.0e-16 and 1.4e-16; content off $M$ exactly 0 after a step | Validated to rounding and exactly; not covered: weighted shares (*The reference pass*) |
| V-E2 | Node collar (32-sample line, collar fraction 1.5) with the split temporal absorber, light within six bins of the band's long edge, both branches; the split temporal absorber alone next to the cutoff (2.5 µm line, 32 steps); both absorbers in-stage | Raw energy against E × H with the solver's own $\mathbf h$ at accepted planes; the mask's removal per step; the balance launch = final + absorbed | (a) 2.2e-16 and 4.4e-16 against 1.9e-12 and 1.0e-12; (b) the removal grows at every step, 2.0e-4 and 1.8e-4 of the temporal channel; (c) −5.3e-9 and −1.6e-16 $U_0$ against the trapezoid's 7.6e-9 $U_0$ plus the ramp and rounding; in-stage: the mask removes exactly 0.0 at load and every finish | Validated to rounding, and the balance to the trapezoid's bound; not covered: both absorbers next to the cutoff (*Findings*); the node collar's in-band masking in a run (its power identity is exact) |
| V-E3 | Each absorber alone on each kind it applies to: spectral collar, ramp, evanescent cap, node collar, temporal in-stage and split | The test's own sums with the design's rates; $(U(0)-U(h))/h$; the trapezoid per node; `expm` of the in-stage generator; $U_0-U_N$ | Slots within $\gamma(n)$, the others exactly 0.0 (material and custom always); units: a line's column 0 against the plane wave × its weight −3.1e-14 against 7.3e-12; node collar 6.10e-9 $U_0$ against the trapezoid's 6.26e-9 $U_0$; at $\alpha\,dz$ = 0.22 the excess 3.974e-3 lies in its bracket [3.14e-3, 4.15e-3], 1.3e-4 from the per-node model; temporal in-stage 2.24e-9 against 4.48e-9 $U_0$; split exact to 1.1e-15 $U$ against 1.4e-14 $U$ (8 steps); interpolated plane 3.57e-8 against 3.75e-8 (node collar) and 2.14e-7 against 4.35e-7 $U_0$ (temporal), one step 3.21e-7 against 3.29e-7 | Validated to rounding and the trapezoid's bound; not covered: the node collar's trapezoid on a Cartesian grid (its power identity only, medium tier); the in-stage temporal absorber off the plane wave; the ramp's removal, bounded by $L$ times the largest plane rate, its growth asserted at every step |
| V-E6 whole-plane | Random two-branch states on $M$ at 1e6 V/m, chunk 5 | $\tfrac{\varepsilon_0c}2\sum w_cw_b\lvert a\rvert^2$ written out; `crystal_energy`; masks built from `tables.q` | `energy` bit-identical to `crystal_energy`, 0.0 eps against the sum; branches sum to it within 1.33 eps against $2\gamma(n)$; spectral density 1.4 to 4.4 eps against $\gamma$; windows and regions half-open, the Nyquist column at $+\pi/dx$; against a Gaussian's closed form 0.0, −1.6e-15 and −3.6e-15 at 64 points | Validated to rounding; not covered: — |
| V-E6 time-domain | Two pulses, chirped and delayed; uniaxial line and tilted biaxial Cartesian | A direct synthesis with `np.fft.ifft` and the solver's own $\mathbf h$; temporal Parseval against `energy` | 5.3e-16 and 1.9e-16 against 9.7e-13 (an independent synthesis: ≤ 3.8e-16 on five cases); cross-branch flux 1.96e-8 of the peak on the biaxial grid, 0 on the uniaxial line by symmetry; Parseval 1.9e-16 and 2.0e-16; units on the plane wave 1.9e-15 against 3.4e-12 | Validated to rounding; not covered: the peak between time samples (*Findings*) |
| V-E6 real-space | 8 × 8 and 16 × 8, broadband, displaced and tilted; a resolved Gaussian on a 64-sample line | The test's $\mathbf E\times\mathbf H$ at every node; the centroid's second moment; the closed form with its $1/(kw)^4$ term | `peak_intensity` 1.4e-16 and 1.2e-16 against about 1.7e-12 (an independent synthesis: 1.3e-16 to 3.7e-16); on-axis intensity 1.9e-16, spectrum 3.8e-16 to 8.6e-16; the beam found at +112.5 µm for a +3 $dx$ launch; widths 2.1e-16 and 1.4e-16; the resolved radius −3.686e-12, 1.6e-14 after the term against 2.5e-12 | Validated to rounding and the derived term; not covered: a resolved Cartesian beam (the fast tier has no 64 × 64 grid); a walked-off beam's widths in a nonlinear run |
| V-E6 refusals | Every name on each kind and through every door, and the plane wave's widths | The 20 admitted names and 25 refused ones written out | Each refused by name with its group's reason; 61 existing names unchanged on 8 other routes | Validated exactly |
| V-G1 (output) | Tables re-signed at random per sample and branch, three kinds | The run's map and laboratory field | The rebuilt map and the laboratory field bit-identical | Validated exactly, on the writing machine |
| V-G2 | All signs reversed on read, the anchor included; a branch frame between bins and a direct frame, on a line | The run's map | Map bit-identical, so every field and relative phase formed from it is the stored map's | Validated exactly; not covered: another machine's eigensolver |
| V-G5 | Saved amplitudes and the recorded permittivity → rebuilt $F_E$ → laboratory fields, three kinds; a file with another rule's identifier | The run's map and conversion; an h5py and NumPy reconstruction by the file's recipe | Map bit-identical; laboratory field exact; reconstruction exact (kernel recipe) and within 47 to 48 eps of the peak (optics recipe, against 1608 eps); beam at +112.5 µm, branch delay at $10^{-12}\tau$; another rule refused naming both, the stored map still read | Validated to rounding; not covered: a rebuild on another machine or library build (exact only where written); $\eta_{zz}$ on the plane wave |

Each test group was checked against deliberate errors (mutants) on a copy, and its
tests failed on each but these, argued equivalent or out of reach: the
helper's $k_z$ kept off $M$ (there $F_E=0$, so $F_H=0$ whatever $k_z$); $\mathbf E$ and
$\mathbf H$ both mirrored in $x$ (a mirror about node 0 is one about $x=0$ on an even
grid, which no scalar statistic sees); and the separation used for the field products
taken as the separation margin alone (it differs only near an optic axis, where no test
grid admits a sample). Coverage: the four new source modules at 100 % of statements and
branches; every line added to the other modules covered.

**Branch check.** At commit dfee9194, with this record in the working tree (no code
differs), on macOS arm64, the part's targeted tests (`pytest -n auto tests/backends
tests/crystal tests/output tests/processing tests/translate
tests/driver/test_crystal_estimate.py tests/test_seps.py -k "crystal or seps"`) gave
2038 passed, 3 skipped and 3 expected failures in 45 s; the structure tests, the
figures (no change), the docstring lint and the native statistics tests passed. At commit
46c8e8ec the fast suite (`pytest -n auto`) gave 22862 passed, 58 skipped, 5 expected
failures and 1 failure in 629 s (10 min 29 s), the failure the tolerance lint refusing
a default `np.allclose` in a crystal record test; with that line corrected (53d2601e)
the lint and the record tests passed, and the full suite was not run again.

##### Corrections after this part was first recorded

A reading of the whole part, in two halves (its source and documentation; its tests),
found defects of state handling, of checks, of test strength and of text, listed below.
It re-ran the part's tests serially, in random order and under four workers; 39 of 40
deliberate errors put into the source were caught; coverage measured 100, 100, 100 and
99 % on the part's modules. It did not set out to re-derive the physics. The
corrections, at commits 4823ae2c to 7f851b68, each with its test where it changes
behaviour:

- A run refused before its session left the stated warning level bound to the
  workspace, so a later run on the same backend warned at it. The level is now bound
  once the session exists, and the session's close forgets it; a test runs a refused
  and a raising run and checks the next one warns at nothing.
- `run_problem` bound any stated level beside a crystal record. It now refuses, by
  name and before the session, a level that is not the record's, and an unstated level
  beside a record that states one.
- A non-finite state turned the mask diagnostic's NaN parts into 0.0, so a stated
  warning could never fire; `mask_share_ratios` and `warn_mask_share` refuse it.
- `capabilities.output()` now names the admitted crystal readers (*Findings*), and
  `admits()` refuses a name that is not an operation instead of answering True, as it
  did before (it then answered True on any name it did not know).
- The monitor's split sums say they are cycle-averaged and differ from the account by
  the twice-carrier term and the zero and Nyquist bins; a comment says where the
  monitor's power equals the analytic signal's.
- Tests: the monitor's sums after the split are checked against the factor
  $e^{-\alpha\,dz/2}$ (a full factor moved them by 3e-4 to 3e-2 and passed every
  earlier test); the Cartesian guard's bound is a calibrated estimate, not a
  derivation: four times the energy-weighted share of $\sin^2$ of the
  eigenpolarisation's turn in the band (measured 11 to 22 times below it on 5, 10 and
  20 fs pulses); the monitor's other bounds are from $\gamma(n)$ and `fft_bound`, and the
  record's reconstruction bound is $(\lceil\log_2 n_{\rm columns}\rceil+\lceil\log_2
  n_t\rceil)$ machine epsilons of the peak; the account
  tests' halving runs, which changed the result by rounding only (bit-identical at 16
  and 32 steps, the stepper's error about 1e-17 at 16), are replaced by the stepper's
  bound $\lvert z\rvert^6/1000$ per step; new tests check every statistic at a chunk of
  one node and of every node, on odd node counts too, and every family of statistics at
  an interpolated plane against the interpolated state, bit for bit.
- The catalogue page had three escapes turned into control characters, and now states
  the Cartesian radius's excess over $w$. It attributes the whole excess to the
  polarisation's turn, which is not right: about nine tenths of it is the field map's
  dependence on $\mathbf q$ and about one tenth is $k_z$ through $F_H$, as *Findings*
  above says. The page's sentence is still to be corrected (*The entry point and the
  closing record*, *Not done*).

##### Not done

- **The driver entry point's half.** `Simulation.from_crystal` binding the statistics,
  the warning level and the column-weight monitor; the resume of the absorbed-energy
  account (carried out in the run outcome and back through the start's ledgers) and of
  a plane-wave crystal file, which today fails loudly with a misleading message; the
  temporal absorber's record in the run's configuration (its time-domain rates are not
  in the crystal key, so a resume under another temporal collar would be accepted);
  stating the record's warning level and the run's together (`run_problem` refuses
  them unequal); the run summary's crystal line. (Done since by *The entry point and the
  closing record*.)
- **The front end's plane and spectrogram views** reach readers that refuse a crystal
  file, so a user sees the refusal; `processing.axes` has no `PlaneWaveGrid` space, so the reader
  rebuilds a plane wave's space itself.
- **Generic scan and aggregation code** does not yet know the crystal shapes;
  `plot_stats` stays refused on a crystal file.
- **Periodic statistics, native statistics, dense observation's conversion** (§6.5)
  and **V-N7's step-controller clause**: later.
- **The weighted mask shares** (*The reference pass*) and **values for Appendix E's
  warning level and product margin**: no value is chosen.

#### The entry point and the closing record

This part was drafted by Opus 5.5 (AI) from the commits, the tests and the notes kept
while the work was done, and from a few light checks run against the code at commit
20cf4398 for this record, each named where it is used; every other number is as reported
when its test was written or last changed. It is for the author and the maintainers to
check. Section numbers (§) and test identifiers are those of Part I as revised on
2026-12-11.

##### Scope

- The public face of the crystal route, which the earlier parts left to this one: the
  launch (§5.2), `Simulation.from_crystal` (§5.1, §5.5), the crystal row of the route
  defaults, the refusal of the plane-wave grid on every other route, the run summary,
  the boundary monitor's binding, resume and the material manifest, the construction
  report (§4.6, §5.4, §5.6), the session namespace, and the validation rows the earlier
  parts left open: V-A5, V-E4 and V-G3 through the public constructor, V-G4 at the
  launch builder, V-N2, V-N3, V-N7's controller clause, V-N8 and V-N9 in a run, with
  the convergence ladders of §7.
  Then the manual page and the tutorial (§8). Implemented on 2026-12-12 by Opus 5.5 (AI)
  for Chris Brahms, the contributor revising this SEP.
- The closing record of Phase 1: what was built across the four earlier parts and this
  one, every departure from Part I, the findings, the validation record, the corrections
  proposed to Part I, and what later phases inherit.
- The measurements (*Measurements*): readings for Appendix E's thresholds, for Q3, Q4
  (its Phase 1 part) and Q9, for the Phase 0 report's Q10, and §6.8's step counts and
  costs, taken on seven use cases inside the crystal with model tensors. No threshold
  has a default: the SEP's author group decided for this build that Phase 1 sets none.
  (The launch budget, as first built required, has had a default since 2026-12-12:
  *Amendments after the closing record*.)
  The record gives readings and the ranges tested, and labels the outputs of the
  measurements' rule as such; no value is proposed.
- Commits, from f2dbbb4c (the end of *The statistics and output*) to 20cf4398:
  - the defaults row and the plane-wave refusal elsewhere: 60687075, 6a055374;
  - the launch: 4834739a, 8b81a868, f679cfc1, then 0616958c (alignment at the launch
    plane), 4a43424f (the caller's launch budget), b58e0872 (the principal plane of a
    labelled launch), f827b406, 33234305 and b07256ba (out-of-band content);
  - the entry point: 58bc4578, 3d69189f, c6ffd296, c5d71669, 5ed35457, 38bb551f,
    5e6217cc, de4d7188;
  - the summary, monitor, resume and manifest: 58117d41, d1e91e46, 66f84aa8, a60b68f3,
    63965ba1, 107261df, b19e575e, 183b6e66;
  - the construction report: 96fa696c, 0e722b50, 850240e7, 1c0b929e, f55d8f58,
    a5d58ae4, 93996a50, 13c9f801, 4ea32d4c, a2fad6cc, b1c538ab, 98cec0cc, 7589b7ad,
    1c5886c5, with the public seams 13d3f590, 5462f899, 7b3e33e6, 126d3426 and the
    medium-tier trim db98931a;
  - the rows: 5a9551d2, 958e62b4;
  - focused SHG and the ladders: 8651418d, 77636288, 272bff9d, 1cddd5c9;
  - the exports: 14eb6a3e, e053f6bd, a0a796be, 4d6d17f4, 675daeef, c602fe5e, 6017e171,
    78260f59, f2e1865b;
  - the manual and tutorial: b680c1a4, afc3490e, b1bf5814, 57b8043c, fb353c7a,
    20cf4398;
  - interleaved, the corrections to *The statistics and output* (4823ae2c to 7f851b68,
    c03153f6, 9f8d8847), recorded in that part;
  - after 20cf4398, corrections to the code, the tests and these pages; the branch's
    history lists them, and this record states their effect where each lands (for
    example *Findings* and *Not done*).
- New modules: `crystal/launch.py` (P), `translate/crystal_launch.py` (T),
  `driver/routes/crystal.py` (D); in the tests, the focused-SHG oracle
  `tests/oracles/focused_shg.py`. Changed across f2dbbb4c..20cf4398, including the
  corrections to the fourth part: 40 source files (+4476, −188 lines), 27 test files
  (+8800, −224) and 31 documentation files (+4116, −233) (`git diff --shortstat`).

##### Delivered

**Across Phase 1, one line per unit of work.** The earlier parts give each in full.

- *Physics follow-ups:* the sample mask with `cutoff_fraction` and
  `separation_margin`; branch tables that record $\omega$ and $\mathbf q$;
  `CrystalMedium.uniaxial(*, ordinary, extraordinary, chi2, form, source, ...)`; the
  restricted anchor refusal; polarisation-following labels (`label_rule`,
  `root_of_label`); `crystal_phase_matching` with the crystal length, curvature and
  labels; `longitudinal_feedback_index`.
- *The seam:* `CrystalThresholds` (eight required fields), `CrystalFrame(label,
  wavelength, group_delay, plane_normal_axis)` with `CrystalFrame.branch(label, *,
  wavelength, plane_normal_axis=None)`, `frame_group_delay`; `PlaneWaveGrid()`;
  `CrystalRoute` and `CrystalTables` in the kernel contract; `branch_tiles`,
  `degeneracy_cone`, `product_box`; `assemble_crystal`.
- *The reference pass:* `CrystalPass(problem, *, node_chunk)` in the reference backend;
  `contract_quadratic` in layer P; the mask on the state; absorbers on the branch
  amplitudes; the integrators; the memory rows and node chunk; the off-mask diagnostic;
  `crystal_energy` and `off_mask_energy`.
- *The statistics and output:* the crystal statistics and their refusals,
  `absorbed_energy`, the mask and product-box readings with the warning, the boundary
  monitor on the column weights, `crystal_record(...)` and output schema 4, and the
  readers of `solprop.processing.crystal` (`crystal_field_map`, `rebuilt_field_map`,
  `branch_amplitudes`, `laboratory_field`, `crystal_statistic`).
- *This part:*
  - the launch: `CrystalLaunch(members)` with `CrystalLaunch.branch(label, beam)`,
    `.ordinary(beam)`, `.extraordinary(beam)`, `.slow(beam)`, `.fast(beam)` and
    `.fields(beam, *, jones=None)`; `LaunchMember(beam, label, jones=None)`;
    `crystal_launch_state(launch, grid, space, medium, orientation, *, frame,
    thresholds, launch_budget=0.0, plane_normal_axis=None) -> LaunchState(state,
    removed_share, condition, budget)` (as first built, `launch_budget` had no
    default and `LaunchState` no `budget`; *Amendments after the closing record*;
    since *Kerr on field grids* (Phase 2) it returns the branch tables beside the
    `LaunchState`);
  - the entry point: `Simulation.from_crystal(grid, space, medium, orientation, launch,
    *, thresholds, settings, mask_warning, launch_budget=0.0, frame=None, absorber=None,
    absorber_scheme=None, spatial_absorber=None, boundary_check=DEFAULT_BOUNDARY_CHECK)`,
    its body in `driver.routes.crystal` (`CrystalSpec`, `refuse_settings`,
    `resolved_settings`, `adopted_settings`, `crystal_translation`,
    `crystal_kind_name`);
  - the route row `ROUTE_DEFAULTS["crystal"]` (Runge–Kutta, no tolerance, noise
    `"unmeasured"`, `"split_step"`); `default_controller("crystal")` raises
    `DriverError`;
  - the plane-wave grid refused by name in `Simulation`, `from_free`, `prop_free`,
    `from_planar` and `prop_planar`;
  - the summary and `repr` of a crystal run (kind, frame, transverse boundary, mask
    level), the monitor bound on the column weights, resume of every kind with the
    absorbed-energy account restored (`NumpyWorkspace.restore_absorbed_ledger`,
    `AbsorbedLedger`), an optmat crystal in the material manifest, the temporal
    absorber in the configuration hash;
  - the construction report: `Simulation.crystal_report(*, phase_matching=None,
    static_permittivity_zz=None) -> CrystalReport`, with `ConeReport`,
    `cone_report(medium, orientation, grid, space, *, thresholds)` and
    `cutoff_fraction_for_angle(medium, grid, max_angle, *, n_band_samples,
    orientation=None) -> float` in `driver.routes.crystal`;
  - public seams: `pulses.beam_is_moved(beam, grid, space, medium, at)` (first named
    `beam_alignment_checked`), `translate.crystal_launch.launch_budget_refusal(budget)`,
    `pulses.reaches_window_edge(fluence, space)`,
    `stats.catalogue.crystal_only_refusal(names)`,
    `processing.axes.refuse_crystal(output, name, reason="columns")` and
    `crystal.thresholds.PRODUCT_LIMIT` ($2/3$);
  - `solprop.sol` gains `CrystalFrame`, `CrystalLaunch`, `CrystalMedium`,
    `CrystalOrientation`, `CrystalThresholds`, `PIController`, `PlaneWaveGrid`,
    `branch_amplitudes`, `crystal_field_map`, `crystal_phase_matching`,
    `crystal_statistic`, `cutoff_fraction_for_angle`, `cone_report`, `ConeReport`,
    `laboratory_field` and `rebuilt_field_map`;
  - the manual page `docs/guide/free-space/crystals.md`, the tutorial
    `plot_13_crystal_shg.py` (type I SHG in BBO on a line grid, with walk-off), and
    updates to the grids, polarisation, materials, nonlinear, output, resuming,
    statistics-catalogue, stepper, interactive and Luna pages, `architecture.md`,
    `backends.md` and `conventions.md`.

##### Choices and departures from Part I

The earlier parts list their own departures, with the wording Part I would need: *Physics
follow-ups*, choices 1 to 6; *The seam*, choices 1 to 20; *The reference pass*, choices
1 to 16; *The statistics and output*, choices 1 to 19. They are not repeated here; their
wording stays in their own lists. A reader revising Part I finds them under each part's
heading *Choices where Part I is silent or needs changing*. The corrections below give
this part's wording and the findings that bear on Part I. This part's departures follow.
Part I is unchanged.

1. **The plane-wave grid is a separate class (§3.1, §6.4 item 7, Q1).** As Part I now
   records (Q1, the decision of 2026-12-11): `PlaneWaveGrid()`, with no argument,
   admitted on the crystal route only and refused by name on every other route
   (`tests/driver/test_plane_wave_refused_elsewhere.py`). It crosses the seam as a one-node modal
   transform (*The seam*, choice 4). Part I needs no change beyond the present tense.
2. **No transverse padding; a margin with a reading (§5.5, §6.7, Q4).** As Part I
   records: the products are admitted in the product box of margin $f\le2/3$
   (`PRODUCT_LIMIT`), and the share of branch energy outside the box is a reading
   (`product_margin_share`, *The statistics and output*). Part I needs no change.
3. **No threshold, tolerance or level has a default (§5.5, Appendix E, §11).** Part I
   says "Phase 1's public constructor carries defaults, set from the Phase 1
   measurements" (§5.5 *Thresholds*; Appendix E's preamble) and lists among Phase 1's
   builds "the defaults of the public constructor's thresholds" (§11). The SEP's author
   group decided for this build that Phase 1 sets none. `from_crystal` therefore requires
   `thresholds` (every field of `CrystalThresholds`), `mask_warning` (a finite positive
   share, or `None` for no warning) and a stated step controller in `settings`. As
   first built it also required `launch_budget` (below), which has had a default since
   2026-12-12 (*Amendments after the closing record*). The route row carries no tolerance; `default_controller`
   refuses the route by name, and `describe_default("crystal", "rtol")` says "no
   default" (`test_crystal_route_has_no_default_controller`). A controller that settings
   inherited as another route's default is refused (`controller_defaulted`). Wording:
   item 1 of *Proposed corrections to Part I*.
4. **§5.1's sketch against the built signature.** The sketch passes `length=1e-3`,
   `grid=field_grid`, `transverse=line_grid`,
   `launch=CrystalLaunch.branch("ordinary", pulse, energy_per_width=2e-6)` and
   `backend="native"`. The build follows `from_free`: physics positional, settings by
   keyword. The length is the field grid's (`FieldGrid.from_limits(length, ...)`); the
   transverse grid is the positional `space`; the requested energy is the pulse's own
   (`GaussianPulse(..., energy=...)`), read in the grid's transverse measure (J on a
   Cartesian grid, J/m on a line, J/m² on the plane wave), so `CrystalLaunch.branch`
   takes no energy keyword; the backend is `settings.backend`, and native is refused
   (item 5). Wording: item 2 below.
5. **Native and `"auto"` are refused by name (§11, C9).** `SimulationSettings` resolves
   `backend="auto"`, the default, to `"native"` when it is built, so the entry point only
   ever sees `"native"` or `"numpy_ref"`. It refuses `"native"` before any table is
   built, naming `"auto"`: "the crystal route runs on numpy_ref only in SEP 8 Phase 1
   (backend='auto', the default, resolves to native): give
   SimulationSettings(backend='numpy_ref')" (`test_from_crystal_refuses_auto_resolved_to_native`).
   Mapping `"auto"` to numpy_ref was not done: the package's backend resolution has no
   fallback. Part I's rule needs no change; its wording in §11 and §5.1's sketch do
   (items 15 and 2 below). As first built; superseded in Phase 3 (*The native
   statistics, monitor and account on field grids (CPU)*): the settings now record
   whether the backend was named, the entry point refuses one left at `"auto"` as
   unnamed and admits `"native"` for the runs that part lists, and the refusal quoted
   here and its test are gone
   (`test_an_unnamed_backend_is_refused_on_the_crystal_route` and the
   `test_native_refuses_…` tests of `tests/driver/test_crystal_simulation.py` hold the
   present ones).
6. **The launch's content off the mask or outside the box is zeroed up to a stated
   budget (§4.5, §5.5).** As first built; superseded on 2026-12-12 by the launch that
   matches the free route (*Amendments after the closing record*), so the description of the budget, the
   rescaling and the out-of-band spectrum below no longer holds of the code. Part I refuses "a launch with content outside the sample mask"
   and "a launch with transverse content beyond the product margin". A Gaussian beam has
   content beyond any box; refused at a rounding-level budget, no physical Gaussian
   launches below about 31 to 35 samples per axis at product margin 0.5 (the launch
   tests' grids were raised from 16 to 64 points on a line and 40 × 40 Cartesian for
   this reason). The build takes a required `launch_budget` in $[0,1)$: each member's
   share of its weighted squared field norm off $M$ or outside the box, the spectrum
   outside the active band included, is zeroed without rescaling when it is at most
   $\max(\text{launch\_budget},\ 8\,n_{\rm columns}n_\omega\epsilon)$ and refused above,
   naming the share, the reason and the remedies. The launched energy is the request
   times $(1-\text{share})$, to 2.2e-16 (`test_launch_budget_zeroes_a_stated_share_without_rescaling`;
   `test_launch_counts_content_outside_the_band_as_off_the_mask`). The free route instead
   rescales an in-band tail to the requested energy (*Shared code*, below). Wording:
   item 3 below.
7. **The launch is an energy, and only an energy (§5.2).** A temporal pulse requested by
   `peak_power` (a `ShapedPulse`) or an average power (a `CWPulse`) is refused by name:
   a peak normalisation needs the time-domain flux, which only the statistics compute.
   Part I says nothing; wording: item 4 below.
8. **Tilt, displacement and `propz` (§5.2).** As for `SpatialPulse` on the free route,
   `tilt` and `displacement` act at the launch plane, after `propz`; `propz` carries the
   centred, untilted waist to the launch plane under each branch's own linear operator,
   so a negative `propz` puts the waist at $z=-$`propz` inside the crystal. `tilt` is the
   internal wave-normal angle, applied with each branch's own $k_{z,j}(\omega,0)$. An
   extraordinary beam's waist therefore lies displaced by the walk-off over
   $\lvert$`propz`$\rvert$. A laboratory-field member takes no tilt. The launch is inside
   the crystal: no Fresnel factor. Part I says nothing; wording: item 4 below.
9. **A label is resolved per frequency at $\mathbf q=0$ (§6.3 part 2).** A labelled
   member's label is turned into a root at each frequency bin at $\mathbf q=0$ and used
   for every column; with no degeneracy in the domain the root order is constant across
   a frequency's cone. `"ordinary"` is root 0 in a negative uniaxial crystal and root 1
   in a positive one (`test_launch_label_populates_only_its_root`). A labelled launch
   along a biaxial principal axis names its plane by the frame's `plane_normal_axis`,
   stated once per simulation (`test_launch_label_along_a_biaxial_principal_axis`).
10. **The frame (§5.2).** As Part I says, the frame defaults to the branch of a launch
    of one labelled member at the grid's reference wavelength. It is required, and
    refused by name when missing, for two or more members **or a laboratory-field
    member** (`test_from_crystal_frame_default_and_requirement`). Part I's "two-branch
    launch" covers only the first case; wording: item 5 below.
11. **No noise argument (§5.5, Q6).** `from_crystal` has no `noise` or `seed`; the route
    row's noise policy `"unmeasured"` refuses an explicit model on any generic path,
    naming optical parametric generation from vacuum (#954). As Part I says.
12. **The multistep integrator is refused by name** (*The reference pass*, choice 7),
    now at construction. **`absorber=False` inside `SimulationSettings` is refused** by
    name, with the keyword `absorber=False` of `from_crystal` as the remedy, because the
    other routes fail on it (*Shared code*). A transverse budget in the boundary check is
    refused: the crystal monitor watches the time window's edges only (*The statistics
    and output*, choice 12). The other settings the route does not take are refused away
    from their defaults (`test_every_setting_is_classified`). Part I needs no change.
13. **The session methods that change the input are refused (§5.1).** `with_input`,
    `input_port`, `with_mixture` and `runner` raise `DriverError` "Simulation.X is not
    offered on the crystal route in SEP 8 Phase 1: build a new simulation with
    Simulation.from_crystal". `runner` is refused for two reasons: its run reaches
    `with_input`, and its call of `run_problem` passes no `mask_warning`, so a crystal
    run through it would warn at no level. A scan over launch energy rebuilds the
    simulation. Part I says the
    route uses "the existing run and output interface"; wording: item 6 below.
14. **Resume (§5.6, §9 C10).** A crystal run resumes on every kind; the absorbed-energy
    account is restored from the file (*The statistics and output* left it). A run
    resumes only at the warning level its file records: another level is refused by name
    (`test_crystal_resume_refuses_another_warning_level`), so one file carries one level
    true of the whole run. The alternative, accepting a new level and recording it, is
    the maintainers' choice. A crystal run cannot start from a saved plane: the route
    has no interior launch. Part I is silent; wording: item 7 below.
15. **The construction report (§4.6, §5.4, §5.6).** `Simulation.crystal_report` is
    computed when called and summarised once at construction. It holds the feedback
    estimate at the reference wavelength with its note (below), the admitted cone and
    its remedies (`ConeReport`: the cone, its grid and mask terms, per optic axis its
    least angle and clearance, the cutoff fraction and the spacing that would clear the
    nearest axis, the gauge's tilt limit and the cutoff fraction that keeps the cone
    inside it, each branch's reach), the least principal-index difference over the band
    samples, the admitted share, the launch's removed share and the largest condition
    number of its 2 × 2 projection, and the phase-matching helper's result only when
    asked (`phase_matching=`, the helper's own keywords; `tangential_fraction` has no
    default). It costs one translation the first time, which the run then reuses
    (`test_report_reuses_the_translation`). Part I's §5.6 asks the output for the
    feedback estimate, which the record holds; the report is in addition. Wording: item
    8 below.
16. **A cone refusal is re-raised with its remedies (§4.5, §6.3 part 1).** When the
    degeneracy check refuses a grid because an optic axis lies inside the cone, the
    entry point re-raises a `DriverError` keeping the original text and adding the cone,
    its two terms, the clearance and the cutoff fraction or spacing that clears it
    (`test_cone_refusal_names_the_cone_and_its_remedies`). An isotropic medium, a zero of
    birefringence and a gauge refusal pass unchanged.
17. **`cutoff_fraction_for_angle` (§4.5, Appendix E).** A helper, in the driver layer,
    returns $n_{\rm hi}\cos(\text{max\_angle})$, with $n_{\rm hi}$ the greatest principal
    index over the band samples, so that the cone it gives is at most `max_angle`. It
    sets nothing: the caller puts the number into `CrystalThresholds`. It refuses a
    fraction above a branch's own reach when given the orientation
    (`test_cutoff_fraction_for_angle_refuses_a_fraction_above_a_branch`). It is a
    convenience the maintainers may drop.
18. **The branch tables are built twice (§6.5, §6.8).** The launch is realised on its own
    `branch_tiles` call, and `assemble_crystal` builds the tables again: passing tables
    into assembly would add a path on which the tables and the inputs could disagree.
    Translation time is doubled; whether both sets of tables are held at once is not
    measured (*Findings*). (As first built; since *Kerr on field grids* (Phase 2) the
    launch's tables are handed to the assembly once, checked by identity against their
    inputs.)
19. **No keyword interface and no recipe route.** There is no `prop_crystal` and no
    recipe or service route to the crystal; a crystal run is built only through
    `Simulation.from_crystal`. §8 and §11 do not ask for one.
20. **The session namespace.** `solprop.sol` gains the fourteen names of *Delivered*,
    including `PIController`, because the route requires a stated controller. The
    pointwise physics (`quadratic_polarisation`, `kerr_polarisation`) stays out of it.

##### Findings

Findings of the earlier parts are recorded there; the list below gives those that bear on
Part I or on later phases, with where each is recorded, and then this part's.

*Carried from the earlier parts.*

- **The feedback estimate leaves out the rectified field** (*Physics follow-ups*,
  *Findings*). The construction report now states it in numbers: the omitted rectified
  part has the same sign as the reported longitudinal part and is
  $2\varepsilon_{zz}(2\omega)/\varepsilon_{zz}(0)$ times it
  (`test_report_feedback_note_states_the_rectified_factor`).
- **Labels lose their meaning near a biaxial optic axis**: no continuous label exists
  around a conical point (*Physics follow-ups*, *Findings*).
- **The anchor near $\arctan(1/2)$ and $\arctan 2$**: an anchor whose column lies there
  is refused; the remedy is the third Euler angle $\psi$ (*Physics follow-ups*).
- **The temporal product support** requires the fine grid's Nyquist frequency at twice
  the highest active frequency where 1.5 times would do (*The seam*, *Findings*).
- **The evanescent cap is fixed** at the package's 200 1/m; a run setting of it does not
  reach this route (*The seam*, choice 11).
- **One degeneracy cone serves the whole grid and band**, set by the lowest active
  frequency (*The seam*, choice 8 and *Findings*).
- **The Notes of `check_no_degeneracy` understate the error** of the gap estimate, which
  is first order in the cone, not second (*Physics follow-ups*, *Findings*).
- **Part II's account of the anchor rule in the Phase 0 report** (the bullet "The order
  and sign rule" under its *Decisions*) describes Phase 0's rule, which *Physics
  follow-ups* revised; that bullet is now historical.
- **optmat's BBO has zero birefringence at 4.6255 µm**: $n_o=n_e$ at 4.625464 µm in
  optmat's Tamošauskas models (a light check for this record by root finding on the
  two models). A band reaching it is refused by the birefringence check. V-G3's case 4
  is built on it: the band is requested as 1 to 2.5 µm so that the active band (0.91 to
  4.92 µm) holds the crossing inside the models' range (to 5.2 µm).
- **Phase 0's measurement scripts record the commit as "unknown"** when run where they
  are now kept, outside the repository (*Physics follow-ups*, their removal): they read
  the commit from the directory they run in, and fall back to "unknown" when it is not a
  checkout. Files written by them since carry no commit. The data recorded before their
  removal is unaffected.
- **Phase 0's BBO-like indices were quoted from memory and not checked** (its
  *Verification* and *Sources checked*). Every crystal of this part's tests and tutorial that is named BBO
  takes optmat's models; every tensor is a model tensor stated as such.

*This part's.*

- **The longitudinal feedback estimate omits a backward-harmonic cascade of the same
  order (§4.6, V-N9).** §4.6's estimate is $n_{2,j}=-2D_z^2/(\varepsilon_0c\,
  \varepsilon_{zz}(2\omega))$, $D_z=\sum d_{zkl}e_ke_l$. The forward model also drops the
  nonlinear driving of the backward harmonic (§4.6's first omission), which gives the
  fundamental a phase of the same order in $d^2/\varepsilon$ (item 9 of the corrections
  below gives the symbols and the derivation):
  $\Delta n_{\rm back}=-\sum_mG_m^2\lvert A\rvert^2/(2(n_1+n_{2,m}))$ with
  $G_m=\mathbf e_m\cdot d\,\mathbf e_1\mathbf e_1$ over the harmonic branches $m$. The
  slab's omitted phase rate is therefore the closed form times
  $1+\sum_mG_m^2\varepsilon_{zz}(2\omega)/(2(n_1+n_{2,m})D_z^2)$.
  - *Checked for this record* against the slab reference, on a 3m model tensor
    ($d_{22}=1$, $d_{31}=d_{15}=0.1$ pm/V) with optmat's BBO at type I 800 nm
    ($\theta=29.2256°$, $\phi=75°$), $\mathbf q=0$, 10 GW/cm², a 10.5 µm slab (slab
    tolerance 1e-9, 4001 points): $D_z=-1.553\times10^{-13}$ m/V, $n_2$ from the closed
    form $-7.109\times10^{-24}$ m²/W, the cascade $-2.243\times10^{-23}$ m²/W; the slab's
    phase rate less the forward model's is $-2.318\times10^{-2}$ rad/m against the
    closed form's $-5.584\times10^{-3}$, a ratio of 4.1517, where closed form plus
    cascade predicts 4.1550 (relative difference $+8.1\times10^{-4}$). The term was
    re-derived independently, with the same sign and coefficient. The integrated ratio
    depends on the solvers' tolerances at the level of its agreement: 4.1526 with the
    forward integration's absolute tolerance raised from 1e-14 to 1e-8 of the launch
    amplitude, 4.1539 with the slab tolerance 1e-6 (light checks for this record).
  - V-N9's tensor ($\chi^{(2)}_{zxx}$ only) has $G_m=0$ and cannot see the term.
  - *Consequence.* The longitudinal part alone (the reported index as first built)
    understates the omitted phase wherever $G_m\neq0$:
    by a factor 4.15 in the one case checked here, and by a factor that varies with the
    orientation and the tensor; it grows without bound as $D_z\to0$. Measured
    (*Measurements*): at $\mathbf q=0$ and 800 nm, $R=$ slab / (closed form + cascade)
    $=$ 0.9985 to 1.0000001 over 22 model tensors, and on the 3m form at the U1 to U4
    orientations the cascade term is 0.8 to 56 times the longitudinal part. As first
    built, the formula was unchanged in the code, as §4.6 defines it, and the pages
    and the printed report called the index a lower bound in magnitude. Since
    2026-12-12 the index includes the cascade (*Amendments after the closing record*). §4.6 does not yet
    state it. Wording: item 9 below.
- **The cutoff fraction acts as a maximum wave-normal angle, set by the lowest active
  bin (§4.5, Appendix E; the Phase 0 report's Q10).** The cone is
  $\theta_c=\min(\arcsin(\min(1,\hat qc/(n_{\rm lo}\omega_{\rm lo}))),\ \arccos(f_c/n_{\rm hi}))$
  with $\omega_{\rm lo}$ the lowest active bin, which lies well below a requested band
  (3.84 µm for a 0.4 to 2 µm request). In the type I case of *The seam* (uniaxial 1.66
  and 1.55, optic axis 29°, angular margin 0.05 rad) a 2 µm spacing is refused; it
  clears above 2.81 µm on a line, 3.98 µm on a square Cartesian grid, or with
  $f_c>1.490$ (*The seam*, *Findings*). In practice $f_c=n_{\rm hi}\cos\theta_{\max}$ is
  chosen with the orientation. Appendix E and §4.5 describe the fraction only as
  condition 2 of the mask ("above a stated fraction of the branch's cutoff"), which does
  not suggest that it depends on the orientation. The construction report and the cone refusal now state the cone
  and both remedies.
- **`cutoff_fraction_for_angle` cannot express a narrow cone.** Its mask term uses the
  band-wide $n_{\rm hi}$, while a forward root at $\mathbf q=0$ must exceed
  $f_c\,\omega/c$: angles below $\arccos(n_{f}/n_{\rm hi})$, with $n_f$ the least forward
  index at $\mathbf q=0$, cannot be used. Given the orientation the helper refuses them;
  without it, it returns a fraction the build then cannot use. On the manual's model
  (1.66 and 1.55, axis 29°, `FieldGrid.from_limits(1e-3, 800e-9, (4e-7, 2e-6),
  200e-15)`), $n_e(29°)=1.63205$, so the narrowest cone is 0.1838 rad (10.53°). With
  `orientation=`, `max_angle` 0.1 and 0.18 rad are refused, 0.19 rad returns 1.63013
  and 0.3 rad 1.58586; without it, 0.1 rad returns 1.65171, above the fast branch's
  index (light checks for this record). Measured windows
  $[\arccos(n_{s,\min}/n_{\rm hi}),\ \text{axis}-\text{angular margin}]$: U1 21.0–29.2°,
  U2 19.5–23.4°, U3 22.8–42.2°, U4 30.0–44.1°, U5 22.4–27.2°, U7 28.86–29.17°, none on
  U6 (*Measurements*). Those builds used a launch budget opened to 0.999 and test beams
  of 2.5 grid spacings, which a 1e-6 budget refuses; inside a window the build can still
  be refused (one sign-rule refusal in 221 builds).
- **The gauge's tilt limit (§6.3 part 4).** The sign rule compares each branch's full
  field with the anchor's, and tilt alone turns the in-plane polarisation, so an
  admitted sample is refused once its wave normal passes about
  $\arccos(\text{sign\_bound})$; hence $f_c\gtrsim n_{\rm hi}\,\text{sign\_bound}$, a
  sufficient bound in principal-plane geometry. *The seam*'s probes (its *Findings*,
  re-run after its corrections; sign bound 0.5, $n_o=1.5$, $n_e=1.49$, optic axis
  normal to the plane of $\mathbf q$): line grids switch from refused to built between
  cutoff fractions 0.725 and 0.730 (512 columns at 0.5 µm), 0.72 and 0.73 (128 columns
  at 1 µm) and 0.665 and 0.670 (64 columns at 1 µm); with the positive $n_o=1.49$,
  $n_e=1.50$, between 0.740 and 0.744 (512 columns). The threshold is
  $f^*=\sqrt{n_{\rm lo}^2-n_t^2(1-b^2)}$, with $n_t$ the index of the branch whose
  field turns and $b$ the sign bound. An observation from
  principal-plane probes only, **not proven**: a sign rule on the transverse field
  $\mathbf E_t$ would remove the limit. It is recorded for Phase 2 and not acted on.
- **The edge monitor and walk-off.** A transverse edge reading on the crystal route used
  a lower bound $n_{\min}\omega/c$ on $\lvert\mathbf k\rvert$ for its reach, and its
  reach estimate had no walk-off term: an extraordinary beam at $\mathbf q=0$ moves at
  $\tan\rho$ and was watched only by the backstop spacing. The build refuses a
  transverse budget on the crystal route instead; the monitor watches the time window's
  edges. The refusal states the reason: the monitor reads each column's cycle-averaged
  power, summed over the transverse wavevectors, which has no edge in node space (its
  first wording named the walk-off).
- **The branch tables are built twice** (choice 18; as first built: since *Kerr on
  field grids* (Phase 2) they are built once, and memory is checked before the
  launch). Extrapolated linearly from the
  measured cost, a 256 × 256 × 4096 grid takes about 25 min per build and about 17 GB
  of tables; the launch's realisation peaks at about 775 B per sample in traced
  allocations (`tracemalloc`; 160 MB at about 40 × 40 × 130), about 200 GB at that size by the same extrapolation. Not measured at
  that size. The measured times (*Measurements*, §6.8) agree: the build, which builds
  the tables for the launch, took 5.4 to 8.4 µs per sample and the translation, which
  builds them again, 5.3 to 7.3 µs, from 221 440 to 1 773 568 samples under load; at
  that size's 2.7e8 samples, 24 to 38 min for each if linear. Construction realises the
  launch with no memory check (`crystal_memory` is called nowhere on the route): at
  32 × 32 columns and 433 bins it took 2.7 s and 0.54 GB of resident growth, about
  1.2 kB per column and bin (a different measure from the traced 775 B), before any estimate can be asked for; translation then rebuilt the tables (5.6 s,
  peak 1.16 GB) against a ledger of 0.51 GB. The constructor's docstring and the manual
  page say so. Keeping the launch's tables for `translate()` would remove the doubled
  build; not done.
- **The identity key holds the requested launch, not its realisation.** A file written
  before the out-of-band launch correction resumed after it, though the realised launch
  had moved by 9.6e-10 relative, under the same hash. The resuming page says a commit
  that moves a recorded number is refused.
- **No route resumes an adaptive run bit for bit.** Fixed-step resume is bit-identical
  on every crystal kind, both absorber schemes, after stops at planes 1 to 3, a stop
  flag, a step-hook exception, a second interrupt and a process killed mid-step. An
  adaptive crystal resume differs from the unbroken run by 1.4e-5 (field, split scheme)
  and 6.9e-8 (in-stage), because the controller restarts. The test asserts, on the
  plane wave under the split scheme, that the difference is at most the unbroken run's
  difference from a run at a hundredth of the tolerance: 1.42e-5 against 3.83e-5
  (`test_crystal_resume_continues_the_account_adaptively`). In-stage the two are
  6.9e-8 and 3.7e-8: within the factor 2 the triangle inequality allows, not below 1,
  and not asserted. The free-space radial route with Kerr differs by 9.3e-7 alike.
- **The memory estimate's operator entry under-counts by 64 B per sample** (as first
  built; corrected in *Kerr on field grids* (Phase 2)).
  `crystal_memory` counts the dense operator at 32 B per sample (`_OPERATOR_BYTES`,
  "two complex128"), $D$ alone, so its total is 448 B per sample. A run holds
  `phi_constant` (32 B) and `phi_coefficients` (64 B), 96 B, as the backend's operator
  row and §6.8 say (checked by reading the code for this record). The backend's
  estimate counts the 96 B; `crystal_memory` does not (the manual page says so).
  Nothing admits or refuses a crystal run on either.
- **Peak memory is about four times §6.8's arithmetic and twice the backend's
  estimate.** Fitted over sizes, one build per process with a baseline process's 134 MB
  subtracted (*Measurements*, §6.8): 2360 B per sample plus 8 MB on lines of 32 to 512
  columns, 1878 B per sample plus 141 MB on Cartesian grids of 16² to 88² columns
  (a sample is one column and one frequency bin). §6.8's table counts 512 B per sample;
  the backend's estimate, 913 to 1153 B, is 1.7 to 2.3 times below the peak. The
  focused-SHG work's earlier figure was a two-point fit on two Cartesian runs of 513
  bins without a baseline subtracted, 0.956 GB at 576 columns and 1.477 GB at 1024:
  2.27 kB per sample plus 0.29 GB, consistent with the fit once the baseline is added.
  The V-N2 Cartesian run at $\xi=2.84$ (4624 × 513) peaks at 4.9 to 5.3 GB per
  worker.
- **The controller holds the whole state, not each band** (*Measurements*, Q9). The PI
  controller scores one norm of the whole state over the active bins
  (`PIController.region="active"`, the default; `"band"` scores the requested band
  only; `build_masks` sets the norm's mask from it). The error over the in-band bins is
  at most 0.28 × rtol‖y‖ over U1 to U7 (the 800 nm type I case at 0.27 to
  100 GW/cm² and rtol 1e-3 to 1e-9; the other six at rtol 1e-9, 0.067 to
  1.08 GW/cm²); that reading was taken over the in-band subset, not over the norm's own
  bins. A band holding a share $r$ of ‖y‖ is held only to about rtol/$r$ relative to
  itself: U1's weak o + o → o band, 2.7e-4 of ‖y‖, has an own error 35 to 75 × rtol at
  rtol ≤ 1e-6. The active bins beyond the requested band are scored alike, so only
  relative to the whole state: on U7 they carried 3.1e-6 of ‖y‖ with an error of
  4.27 × rtol‖y‖ (1.4e-3 relative to themselves). A per-bin weight $w$ is exactly
  equivalent to rtol × $w$ (rtol 1e-3 with $w=10^{-2}$ takes the 84 steps of rtol 1e-5
  unweighted). (As first measured; see *Per-band weights on a weak band* in *Kerr on
  field grids* (Phase 2): the equivalence holds when the weighted band carries nearly
  all of the error estimate, and in general a weight acts as a tolerance of
  rtol$/\sqrt{1-f+f/w^2}$, $f$ the band's share of the squared estimate. There the whole
  state's error over the active bins, relative to its norm, reached 0.84 to 0.96 × rtol
  at 0.11 GW/cm² and rtol 1e-4; that is a different metric from the 0.28 above, which is
  over the requested band.) How to weight such bins is a design question for the
  maintainers.
- **The degeneracy check is slow with optmat media**: about 18 ms per band sample (0.3 s
  at 16 samples, 0.6 s at 32). Its message for an isotropic crossing names "principal
  axis 1 is an optic axis", which reads wrongly for a crossing.
- **`admits("energy")` is True on a crystal file** while `processing.energy` refuses it:
  in `capabilities`, `energy`, `peak_power` and `peak_intensity` name statistics, as on
  every spatial file, and the crystal file records the statistic. Kept for consistency
  with the spatial files; a possible confusion for the maintainers.
- **Two error classes did not pickle**: `PlaneNormalRequiredError` and
  `SignAmbiguityError`, both new on this branch, raised `TypeError` on unpickling
  (keyword-only fields). Each now reduces with its fields, and a test round-trips every
  `CrystalError` subclass. `ResponseBudgetError`, which predates this branch, has the
  same defect and is not changed here.
- **The plane-wave crystal's summary printed "1 mode"**; it now names the plane wave.
- **The plane-view and spectrogram readers** refuse a crystal file only when called; an
  observer bound to a crystal run is detached with a warning.
- **A tilted beam's waist** lands displaced by the walk-off over $\lvert$`propz`$\rvert$
  (choice 8; documented on the manual page).
- **Statistic datasets carry no units or channel-name attributes**, on every route; the
  restored account in the outcome has key names but no units.
- **The public seams.** To stay within the project's cap of 75 private imports across
  packages (the count had reached 84; main's is 74), ten private seams were made public
  (*Delivered*); two are new names in `pulses` for the maintainers to accept or rename.
  The first, named `beam_alignment_checked`, returned True for a moved beam, which its
  name did not say; it is now `beam_is_moved`. About 20 plumbing names are public in
  `driver.routes.crystal.__all__` for the same reason (`record`, `describe`,
  `representation` and others), beside the user-facing ones.
- **`cone_report` recomputes the grid and mask terms** that `degeneracy_cone` forms in
  `translate/crystal.py`: equal today, and free to drift apart.
- **Inputs accepted without a check**: a centred beam wider than the window (only a
  displaced or tilted beam meets the edge test); angles in degrees
  (`CrystalOrientation.from_wave_normal(29, 0)`, a phase-matching `interval=(20, 40)`)
  pass as radians. `SpatialAbsorber`, which the manual page recommends, is not in
  `solprop.sol` (this predates the branch).
- **Not checked:** the thread safety of the workspace's bound warning level; the mask
  warning firing in a run (the ratio was exactly 0 on the coarse grids tried).

*Focused SHG (V-N2, V-N3).*

- **The Boyd–Kleinman optimum (Appendix A.1, A.3).** By quadrature of Appendix A's
  integral: $h=1.067725$ at $\xi=2.8375$, $\sigma=0.5736$, so $\Delta kL=-3.26$
  ($-3.255$): negative mismatch is favoured. Appendix A says "$\lvert\Delta k\rvert
  L=3.2$" and "$\Delta kL=-3.2$". The line geometry has no interior optimum. Large-$B$
  maxima: $0.7120/B$ at $\xi=1.3917$ (Cartesian), $0.9314/B$ at $\xi=3.3198$ (line).
  The oracle reproduces $J$ to 8e-16 and $h$ to 6e-13 against an independent quadrature
  (`tests/oracles/test_focused_shg.py`).
- **A term §7 note 2 does not list: the coupling's angular dependence.** For an
  ordinary pair driving the polarisation along the optic axis ($d_{31}=d_{32}$), the
  coupling to the extraordinary harmonic is $C(\mathbf q)=C(0)(1+s\,q_x)$ with
  $s=(\cot\theta-\tan\rho)/k_2$ and $q_x$ in the walk-off plane; another tensor
  element gives another slope. It is first order in the beam's divergence when there is
  walk-off. At $\theta=45°$, $\xi=2.84$, $B=1$, $w_0=30$ µm the term predicts
  +4.084e-3 of the harmonic energy, where the run's residual against $h$ is +4.0665e-3;
  the residual scales exactly as $1/w_0$ (15, 30, 60 µm). Over the line cases the
  residuals against $h$ run from −1.37e-3 to +4.07e-3, dominated by this term (the
  listed terms of note 2 give at most 1.4e-4).
- **§7 note 2's medium cannot be dispersionless.** With indices constant in frequency,
  $\sigma/B=k_1w_0\tan\theta/\sqrt\xi\approx163$, so $\sigma$ and $B$ cannot be set
  independently. The tests use indices constant within each band and different between
  the bands (a synthetic step), so V-N3 is not a dispersive crystal.
- **The leading non-paraxial correction.** As $\xi\to0$, for a Gaussian launch in
  equal-flux amplitudes and a tensor driving the polarisation along the optic axis, the
  harmonic energy ratio is $1-\tfrac94/(k_1w_0)^2$ on the line and $1-1/(k_1w_0)^2$ on
  Cartesian, from the fields' rotation and the flux normalisation (weak birefringence,
  $k_2\approx2k_1$, a Gaussian beam). The line's $-\tfrac94$ was derived in one
  independent check and is confirmed numerically; the derivation is not reproduced in
  this record, and a second check could not reproduce it from the conventions as
  stated. The Cartesian $-1$ is checked, not derived for this record: the terms once
  listed for it do not sum to it. The zero-length overlap with the solver's own branch
  fields ($n_o=1.5$, $n_e=1.5005$, optic axis along $y$) gives $-1.003$ and $-1.001$
  (Cartesian) and $-2.252$ and $-2.251$ (line) at $k_1w_0=40$ and 80. The runs
  give −2.246, −2.230, −2.253, −2.206 (line, $\xi=0.01$) and −0.98, −1.17 (Cartesian,
  $\xi=0.1$) in units of $1/(k_1w_0)^2$. The $\xi$-dependent remainder, to −2.575 at
  $\xi=1$, is not derived; the tests bound it by $4/(k_1w_0)^2$. (2026-12-13: Appendix
  A.5 of Part I now derives both coefficients, $-\tfrac94$ on the line and $-1$ on
  Cartesian, from the stated conventions; the remainder stays measured, not derived.)
- **Appendix A.3's large-$B$ form has a remainder of order $B^{-2}$**: at $\sigma=0$,
  $h=\sqrt\pi F(\xi)/(2B\sqrt\xi)-\lvert f(\xi)\rvert^2/(4B^2)+O(B^{-3})$, with $F$
  $\tan^{-1}$ (Cartesian) or $\sinh^{-1}$ (line) and $\lvert f\rvert^2=(1+\xi^2)^{-p}$,
  $p=1$ on Cartesian and $p=1/2$ on the line (the exponent of the focusing factor
  $(1+i\tau)^{-p}$).
  At $B=4$ on the line the run departs from the leading form by −2.90 %, against $h$'s
  own −2.95 %.
- **The depletion term** in the tests is $4\eta_pR$: $\eta_p$ the peak conversion and
  $R=\max(1,h(-\sigma)/h(\sigma))$ the references' sign asymmetry, an order-of-magnitude
  bound.
- **Unexplained:** the Cartesian V-N3 case ($\xi=1$, $B=2$) leaves −5.7e-5 against the
  pulsed reference, −4.3 units of $1/(k_1w_0)^2$, above the bound's coefficient 4; it
  passes only through the $\rho^2$ term (margin 4.6). The V-N8 centroid's
  unequal-diffraction term is an order estimate (8.8e-12 m), where a derivation gives
  $\theta L^3/8\,(1/z_{R2}^2-1/z_{R1}^2)\approx6\times10^{-13}$ m and leaves 4.8e-12 m
  unexplained (an angle-dependent mismatch is suspected). The test keeps the estimate,
  the larger, and its comment says so.

*Shared code, observed and unchanged.* Observed while building this part in code this
part did not write, and not changed here; each is to be reported separately. The first
two were checked on main for this record; the fourth was seen at this branch's commits
and not shown on main.

- A settings object re-routed to another route keeps the old route's default tolerance
  while still flagged as defaulted (a capillary settings object re-routed to free space
  keeps rtol 1e-6, where free space's default is 1e-4; checked on main at 029ea8e5 for
  this record).
- `SimulationSettings(absorber=False)` given to `from_free` builds, and translation then
  raises `AttributeError` ("'bool' object has no attribute 'spectral_rate'"; checked on
  main at 029ea8e5 for this record).
- Unseeded runs differ between processes at the 1e-3 level (`example_general_run()` by
  1.6e-3 relative), and an unseeded modal run is not reproducible against itself.
- Under eight workers with grouped distribution, eight tests of `tests/driver` fail
  (a record digest in a worker against a fresh process); they pass alone.
- The reference Runge–Kutta engine keeps the previous trial state: free-space Cartesian
  DOPRI5 peaks at 33.6 state volumes against the memory estimate's 18.0 (*The reference
  pass*, *Findings*).
- A test-collection oddity in the low-storage stepper's backend tests.
- A pulse mostly outside the active band is scaled to its full requested energy from its
  in-band tail on the free route (a 400 nm pulse, 2.3e-9 of it in band, launched at
  1 J/m² at the 459 nm band edge); a 200 nm pulse beyond the Nyquist frequency aliases
  to 0.99 µm in `GaussianPulse.build`. The crystal route now refuses a launch member
  whose carrier lies outside the field grid's frequency axis; the shared builder is
  unchanged.

##### Verification and the validation record

Each row with its case, reference, result against its tolerance and what it does not
cover. Results are as the tests assert them at 20cf4398; none is rounded towards
passing.

| Row | Case | Reference | Result | Not covered |
|---|---|---|---|---|
| V-G3 through `from_crystal` (`test_v_g3_refusals_through_from_crystal`) | Four cases: an isotropic medium; a uniaxial crystal cut along its optic axis (plane wave); an optic axis inside the cone of a 16 × 8 Cartesian grid, between the sampled directions; optmat BBO's zero of birefringence in the band (requested 1 to 2.5 µm) | The degeneracy check's exact wording, frequency (the lowest active bin) and direction; for case 4 an independent root (`brentq`) | Cases 1 to 3 by wording, frequency and direction (case 2 re-raised with the cone's numbers); case 3: $\theta$ 5.84e-3 rad, cone 3.73e-2 rad, axis 3.6e-4 rad from every sampled direction; case 4: the crossing within $8\epsilon\omega+2\times10^{-3}$ rad/s of the root. With the check disabled every case is still refused, by `SignAmbiguityError` | Degeneracies away from the lowest band sample (except case 4); biaxial axes that are not isotropic points |
| V-A5 (`test_v_a5_material_name_independence`) | optmat's BBO (both rays) against plain tables of those models' index and slope at the frequencies the run reads; the same tensor and orientation | Bit identity | Every table field, the launch state and an 8-step plane-wave run bit-identical; the record differs only in `model_names`, `model_sources`, `model_citations`, the manifest and `created` | Frequencies off the tabulation's nodes; the Cartesian grid; branch frames |
| V-E4 (`test_v_e4_polarisation_taper_refused`) | A seeded case through `from_crystal` | Refusal by name | Refused, naming `polarisation_taper = True` | Anything else about the taper (Part I refuses it) |
| V-N7 controller clause (`test_v_n7_controller_resolves_the_weak_band`) | The fixed-step row's mixed run under the PI controller: type I o + o → e ($d_{12}$), matched, beside o + o → o ($d_{22}$) at $\lvert\Delta k\rvert L=15\pi$; 300 fs, 1e7 V/m at 1030 nm; rtol 1e-8, atol 0, the two ends saved; 100 accepted steps | The fixed-step row's reference, which shares the branch tables and the coupling with the code | e harmonic within 1e-4 relative and 1e-3 rad (measured 9.5e-6 and 2.52e-4 rad); o complex ratio within 1e-3 (measured 2.25e-4, as the fixed-step row; this run is 8.0e-8 from the 64-step fixed run). The tolerances are stated estimates, not derived bounds. A loose run (rtol 1e-2) misses by 5.7e-3 > 1e-3, as asserted: a controller that resolved the weak band at that tolerance would fail this by design | atol > 0; the Cartesian grid. At rtol ≥ 1e-4 the norm never limits the step; the default saved planes cap it at $L/200$ |
| V-N8 (`test_v_n8_noncollinear_sfg`) | Two ordinary beams on a 64-column line, 1030 nm at +0.01 rad and 1550 nm at −0.01 rad, 100 fs, 1e-7 J/m each, $d_{22}$ (o + o → o, constant indices 1.66 and 1.55); sum frequency at 619 nm | $n\omega\sin(\text{tilt})/c$; the transverse momentum sum; $(L/2)\langle k_x/k_z\rangle$ of the run's own exit spectrum | Input mean $k_x$ off by 7e-10 and 2e-9 relative; SFG mean $k_x$ minus the sum 0.62 rad/m against a derived 9.1e2 rad/m (1500 times the residual: the covariance bound ignores a near-even mismatch); centroid 8.2e-12 m against a bound of 3.3e-11 m, two of whose four terms are order estimates; SFG energy 1.3e-6 of the inputs | The centroid's reference is the run's own spectrum (a reversed $\mathbf q$ passes it; the sum rule catches that); an extraordinary output with walk-off; the Cartesian grid |
| V-N9 in a run (`test_v_n9_longitudinal_feedback_against_slab`) | $\chi^{(2)}_{zxx}$ only, $\mathbf q=0$ | The route at $\gamma=0$; the slab reference; the closed form and `longitudinal_feedback_index` | The route's phase equals the $\gamma=0$ run within $\gamma(8)$ (1.9e-17; bit-identical); slab phase −1.0000031e-4 rad; slab against the closed form and the index 3.06e-6 relative against a derived 4.0e-6 ($1.5\,dn/n+(dn/n)^2+10^{-10}/\lvert\text{slab}\rvert$) | $\mathbf q\neq0$; the rectified field; tensors with $G_m\neq0$ in a run (the cascade, *Findings*; the index's cascade part is checked against the slab outside a run, *Amendments after the closing record*) |
| V-G4 (`test_launch_fields_round_trip`, `test_launch_fields_member_round_trips_on_the_plane_wave`, `test_launch_energy_against_sum_and_poynting`, `test_launch_tilt_moves_the_beam_towards_plus_x`) | At the launch builder (`crystal_launch_state`), not through `from_crystal`: a 64-point line, a 40 × 40 Cartesian grid and the plane wave; labelled and laboratory-field members | The laboratory fields back from $F_E$; $\tfrac{\varepsilon_0c}2\sum\lvert a\rvert^2$; $\int S_z$ of independently synthesised fields; the tilted centroid's shift | The Poynting-flux comparison is the independent leg: the round trip multiplies by the code's own field map, and the energy sum uses the source's `_equal_flux_energy`. Re-measured at 20cf4398 for this record: fields round trip 3.0e-16 (line) and 1.6e-16 (plane wave) against 7.1e-15; equal-flux energy sums 0 to 4.3e-16 against 2.9e-14 to 4.6e-11; $\int S_z$ 1.8e-16 to 6.5e-16 against 9.7e-13 to 2.2e-12; tilt 1.23e-7 relative against 1e-6 | Grids below about 31 samples per axis (the launch budget) |
| V-N2 (`test_focused_shg_against_the_focusing_integral`) | o + o → e at $\theta=90°$, synthetic weakly birefringent medium, 90 fs at 1030 nm, $w_0=30$ µm, both signs of $\Delta k$; $\xi$ 0.1 to 6 on the line, 0.1 to 2.84 Cartesian | An independent pulsed paraxial overlap; Appendix A's $J$ by quadrature over the crystal's length | Within 3.4e-5 of the pulsed reference against an asserted allowance $4/(k_1w_0)^2=5.3\times10^{-5}$, calibrated on the measured coefficients (−0.15 to −2.6 in those units on the line, −1.0 to −1.7 on the Cartesian grid, as the test's `PARAXIAL` states; margin 1.55), not derived; raw ≤ 3.4e-4 against Appendix A, bandwidth-limited, with the signed terms | Cartesian $\xi=6$; off-centre focus in a run; dispersion within a band; a regression smaller than the allowance's margin |
| V-N3 (`test_focused_shg_with_walk_off_on_the_line`, `..._reverses_with_its_sign`, `..._against_h`, `test_focused_shg_large_walk_off_form`, `test_focused_shg_at_no_walk_off_is_v_n2_turned`) | Line: $\xi=2.84$, $B$ 0 to 4, $\sigma=\pm0.57$, both signs of walk-off; Cartesian: one case $\xi=1$, $B=2$ | The pulsed paraxial reference with the coupling term; Boyd and Kleinman's $h$ | Line 2.3e-6 to 3.9e-6 against the pulsed reference (4e-6 in all), where the asserted bounds are 7.2e-5 ($B=1$) to 3.5e-4 ($B=4$, dominated by the $\rho^2$ order estimate), so the test would pass a 20 to 100 times regression; Cartesian −5.7e-5 against a bound of 2.65e-4 (unexplained part, *Findings*); residuals against $h$ from −1.37e-3 to +4.07e-3 over the line cases, dominated by the coupling term (it predicts +4.084e-3 where the residual is +4.0665e-3, *Findings*); the $B=0$ Cartesian turned case 1.22e-12 against 2.3e-10; the line large-$B$ case −2.90 % against $h$'s −2.95 % | A regression of up to 20 to 100 times on the line (above); Cartesian $\xi=2.84$; Cartesian negative $\sigma$ and $\rho$; walk-off along $y$; off-centre focus; a large-$B$ Cartesian run; a real dispersive crystal (the indices are a synthetic step); a Voigt swap that keeps $d_{31}=d_{32}$ |
| Convergence ladders (`test_crystal_ladder_in_the_step`, `..._in_the_temporal_band`, `..._in_the_temporal_window`, `..._in_the_transverse_spacing`, `..._in_the_transverse_window`) | V-N4's depleted case: o + o → o, $d_{22}$, $\theta=0.4$ rad, 150 fs at 1030 nm, $\Gamma L=1$ over 100 µm (58 % of the peak converted), fixed DOPRI5 schedule; step, band and temporal window on the plane wave; transverse spacing and window on a line with a 30 µm waist. Built with the assembly helper (`assemble_crystal`), not `from_crystal` | Ratios of the differences between successive levels of the harmonic's complex spectrum | Step: 38 and 40 against a derived bracket $[2^{4.5},2^8]$ (order 5); band: 599 against $[274,4387]$; temporal window: about 2e5 (at least 10 asserted); transverse spacing: 78 and 589; transverse window: 364 | The Cartesian grid; walk-off. Three of the five (temporal window, transverse spacing and window) assert only a ratio of at least 10 (measured 78 to 2e5); no convergence record is kept under `tests/data/convergence/`. The band ladder moves the hard edge of the active band (the route has no spectral collar, since it refuses the polarisation taper); two deliberate errors survive it (one dropping a collar term from the stage's output, one comparing all bins): it characterises convergence rather than guarding |

The slow focused-SHG and ladder tests ran once, outside the default lane: 29 passed in
3 min 6 s under eight workers, peak resident memory of the whole process tree 13.96 GB.

**Row coverage of §7 at the end of Phase 1.**

| Row | Where validated | Not covered, or the limit |
|---|---|---|
| V-A1 | Phase 0; *The reference pass* end to end | — |
| V-A2, V-A3, V-A4 | Phase 0 (physics rows) | No route form |
| V-A5 | This part | Off-node frequencies; Cartesian |
| V-M1 | Phase 0; *Physics follow-ups* | — |
| V-M2 | Phase 0 (its physics part) | No end-to-end form; it would compare the same matrices |
| V-M3 | Phase 0; *The reference pass* | — |
| V-M4 | *Physics follow-ups* | — |
| V-M5 | Phase 0; *The seam* (kernel sign) | — |
| V-M6 | Phase 0; *The reference pass* | — |
| V-L1 to V-L4 | *The reference pass* | As recorded there (V-L1's width on its own grid; V-L4 parity with $d=0$) |
| V-N1, V-N4, V-N5, V-N6 | *The reference pass* | As recorded there |
| V-N2, V-N3 | This part | Above |
| V-N7 | *The reference pass* (fixed schedule); this part (the controller clause) | atol > 0; Cartesian |
| V-N8 | This part | Above |
| V-N9 | Phase 0 (the slab); this part (in a run); the index's cascade part against the slab (*Amendments after the closing record*) | The cascade in a run; $\mathbf q\neq0$; the rectified field |
| V-K1, V-K3, V-K4 | Not run (at the end of Phase 1; V-K1 and V-K4 since *Kerr on field grids* (Phase 2)) | Phase 2 |
| V-K2 | Phase 0 (its identities) | In a run: Phase 2 (on field grids since *Kerr on field grids* (Phase 2)) |
| V-E1 | *The reference pass*; *The statistics and output* | — |
| V-E2, V-E3, V-E6 | *The statistics and output* | V-E2 on a configuration other than Part I's, which cannot be built (recorded there); V-E2 on Cartesian or with $d\neq0$; biaxial and single-branch statistics cases; $n_t$ not a power of two |
| V-E4 | *The seam* (at translation); this part (through `from_crystal`) | Only the refusal |
| V-E5 | *The reference pass* (two-level checks) | Not a convergence study |
| V-G1, V-G2 | Phase 0 (physics); *The statistics and output* (output) | — |
| V-G3 | Phase 0, *Physics follow-ups*; this part (public constructor) | Above |
| V-G4 | This part | Above |
| V-G5 | *The statistics and output* | — |
| V-G6 | *Physics follow-ups* | — |
| V-P1 | Not run | Phase 2 (envelope grids) |
| V-P2 | Not run | Phase 3 (native) |

**Medium tier.** This part's medium-tier additions took 60.5 s against the 60 s the
part allowed itself, and two tests were then moved to the slow tier. The project's rule
puts a test in the slow tier for its cost only above 60 s, so both are back in the
medium tier (the Cartesian `spatial_absorber=False` case 5.1 s, the BBO report test
4.7 s), with the settings test added later (2.3 s). The medium tier of the crystal
driver, backend-row, focused, launch and oracle test files then took 86 s serially
(38 tests, the longest 9.4 s), each within its 30 s budget.

**End to end, not covered by a test.** Probes passed, but no test holds: the adaptive
controller through `from_crystal` on a line or Cartesian grid with a dispersive crystal
(optmat's BBO at $\theta=29.2256°$, 32 × 32 Cartesian, rtol 1e-5, 48 % conversion,
energy closure −2.9e-8); `fields="none"` and `"planes"` on a crystal run; the hash tests
do not vary the tensor or index models, the waist, tilt, `propz`, wavelength, duration
or grid; `propagator_mode="exponential"`; and the settings the route takes, the
integrator and its tableau, the absorber and `n_save`, are not checked end to end (a
mutant replacing the stated Runge–Kutta tableau survives the tests). One test now
writes a file through `from_crystal` and reads it with every reader of
`solprop.processing.crystal` (the plane wave and a line).

**Loose values in the test fixtures**, test values only: `TEST_THRESHOLDS` (cutoff
fraction 0.05, separation margin 1e-3, angular margin 0.05 rad, birefringence tolerance
1e-4, 16 band samples, anchor tolerance 1e-3, sign bound 0.5, product margin 0.5);
launch budgets from 1e-9 to 1e-2 (the records' 16 × 8 Cartesian case removes 8.7e-4);
`mask_warning=None` in the rows and the focused tests; the focused tests' birefringence
tolerance 1e-7 with the absorbers off.

**Test record.** The default lane (the fast and medium tiers) on commit 20cf4398, macOS
arm64, six workers (`-n 6`): 23222 passed, 58 skipped, 5 expected failures (each for a
reason that predates this part), in 18 min 6 s. Not run: the slow lane as a whole (only
the focused-SHG and ladder files, above), `poe check`, the native backend, Linux and
Windows. The documentation build gave 0 warnings in 1 min 9 s after this part corrected
33 warnings from its own docstrings (main's build: 0 warnings, 56 s).

(sep-0008-measurements)=
##### Measurements

Readings for Appendix E's thresholds, for Part I's Q3, Q4 and Q9 and the Phase 0 report's
Q10, and for §6.8's step counts and costs. **None is a default and none is proposed.**
Where a value is given as a rule's output, the rule is the one these measurements
applied to Appendix E's rows, which state none themselves: a protective limit P (where
the quantity the threshold guards reaches a chosen error level) and a safe limit S
(beyond which a use case is refused or loses energy), with the output taken a factor 2
from P towards S. The factor 2 and every error level are choices made for these
measurements, for the maintainers to accept or change; an output is a reading on the
tested cases only.

*Use cases.* Inside the crystal, on optmat's BBO indices (§3.3, [12]; optmat 0.10.0,
valid 0.188 to 5.2 µm) or on a model biaxial medium whose principal models
are BBO's extraordinary model, the mean of BBO's two models and BBO's ordinary model.
Every tensor is a model, not a crystal's measured coefficients: the 3m form with
$d_{22}=1$, $d_{31}=d_{15}=0.1$ pm/V unless stated. Each orientation is the first
crossing that `crystal_phase_matching` finds for the process. The BBO type I cases take
$\phi=75°$, where the 3m form keeps the weak o + o → o product (which goes as
$\cos3\phi$ and vanishes at the usual 90°).

| Case | Process | Medium | Pulses | Length | Peak intensity |
|---|---|---|---|---|---|
| U1 | type I SHG, o + o → e | BBO | 800 nm, 30 fs (also 100 fs) | 200 µm | 0.27 GW/cm²; also 10, 30, 100 |
| U2 | type I SHG, o + o → e | BBO | 1030 nm, 100 fs | 200 µm | 0.45 GW/cm² |
| U3 | type II SHG, o + e → e ($\phi=0$) | BBO | 800 nm, 50 fs on each branch | 200 µm | 0.27 GW/cm² |
| U4 | type I SFG, 800 + 400 → 267 nm, o + o → e | BBO | 50 fs each | 200 µm | 0.27 GW/cm² |
| U5 | collinear OPA: pump 400 nm (e), seed 1.3 µm (o, 1 % of the peak intensity), idler about 578 nm (o) | BBO | 100 fs each | 200 µm | 0.067 GW/cm² |
| U6 | type I SHG, in-plane + in-plane → out-of-plane ($\phi=0$) | model biaxial | 1030 nm, 100 fs | 200 µm | 0.45 GW/cm² |
| U7 | few-cycle type I SHG, o + o → e | BBO | 800 nm, 8 fs | 100 µm | 1.08 GW/cm² |

The base intensities give an undepleted continuous-wave conversion $(\Gamma L)^2=5\times
10^{-3}$; the launch's realised peak intensity, read back by the `peak_intensity`
statistic, is 1.0000 of the intended on the plane wave and the line and 0.9984 to
0.99998 on Cartesian grids. Most runs are plane waves; the window scan, the product
margin and the costs use line and Cartesian grids, stated where used. Thresholds not
under test take baseline test values, not proposals: cutoff fraction 0.01, separation
margin 1e-3, angular margin 1e-3 rad, birefringence tolerance 1e-6, 32 band samples,
anchor tolerance 1e-3, sign bound 0.5, product margin 0.5. Every run uses
`PIController(rtol, atol=0)` on the reference backend unless a fixed schedule is
stated. A further case is
the constant-index model of the cone example above (1.66 and 1.55, optic axis at 29°).

*Data.* Raw HDF5 files, one per script run and named by script and UTC time, and the
scripts that wrote them are kept outside the repository; each file records its commit,
whether the working tree was clean, the machine's load and its wall time. The files
cited were taken at commits f2e1865b to 30968676, over which the source changes only in
docstrings and `__all__` declarations; four (m1_mask_margins-20261212T094155Z,
m3_weak_band_steps-20261212T094832Z, m4_product_margin-20261212T110318Z,
m7_tangential-20261212T100100Z) record a working tree that differed from their commit.
The processed file is process-20261212T114536Z. The measurements took two passes: four
first-pass conclusions were found wrong (a cone rule with no solution, a controller norm
blind to the weak band, no finite bound on the feedback ratio, and an angular margin of
2e-7 rad) and were remeasured; the readings below are the second pass's.

**Appendix E's thresholds.**

- **Cutoff fraction** (m1_mask_margins-20261212T094155Z, …T105843Z). Inside the window
  $[\arccos(n_{s,\min}/n_{\rm hi}),\ \text{axis angle}-\text{angular margin}]$, with
  $n_{s,\min}$ the least forward index at normal incidence over the band and $n_{\rm hi}$
  the band-wide highest index, the cone check passes and the route builds. Windows, the
  upper end the axis less the baseline's 1e-3 rad: U1 21.0–29.2°, U2 19.5–23.4°, U3
  22.8–42.2°, U4 30.0–44.1°, U5 22.4–27.2°, U7 28.86–29.17° (0.31° wide; clearance at
  most 0.006 rad); U6 has none (the floor, 22.1°, lies above its axis at 8.6°); the
  constant-index model 10.53–28.94° (with *The seam*'s 0.05 rad it is 26.1°, as the
  manual page gives it). The scripts' upper ends were the axis angle itself (U7 29.23°,
  the model 29.00°); the others move by 0.06° and keep their rounded values. Eight angles
  in each scanned range on line and 12 × 12 Cartesian grids at 1 and 4 µm spacing built
  32 of 32 for U1 to U5, 30 of 32 for U7 (the two refusals, at 29.18° on the 1 µm grids,
  lie outside the window as corrected) and 31 of 32 for the model (26.95° Cartesian at
  1 µm: `SignAmbiguityError`, inside the window): the window is necessary, not
  sufficient. Every build used a launch budget opened to 0.999 and test
  beams with a waist of 2.5 spacings: the removed share was at least 4.6e-6 (line) and
  1.4e-6 (Cartesian) at all 221 built points, so a 1e-6 budget would refuse every one
  with these beams. The forward model's fundamental phase error against the slab
  (U1 at 800 nm, 10.5 µm, 10 GW/cm²) grows smoothly and monotonically from −2.6e-7 rad to
  −1.2e-5 rad as the smaller root falls from 1.6 to 0.05 in units of $\omega/c$. The
  census of the mask never reached fractions below 1.59, so S was withdrawn. *Narrowed;
  P not settled.* Settled by a census on grids that reach low fractions, and by stating
  the threshold as a maximum wave-normal angle (*Findings*).
- **Separation margin** (same files). The census never reached separations below 3.20
  $\omega/c$. *Open*, as the cutoff fraction.
- **Angular margin** (m2_degeneracy_gauge-20261212T104037Z). Under an additive symmetric
  perturbation of size $\eta\lVert\varepsilon\rVert$, $\eta=10^{-12}$, the branch fields
  change by 0.353, 2.44e-2 and 2.59e-6 at 1e-7, 1e-5 and 1e-3 rad from BBO's optic axis
  at 800 nm, and by 2.47e-5, 2.47e-7 and 2.47e-9 on the model biaxial: the change goes
  as $\eta/\text{gap}$, the gap as $\delta^2$ near a uniaxial axis and as $\delta$ near a
  biaxial one. It reaches 1e-6 at 1.55–1.67e-3 rad (BBO, $\eta=10^{-12}$), 0.049–0.053
  rad (BBO, $\eta=10^{-9}$) and 2.3–2.7e-6 rad (biaxial). V-M2's left-vector check cannot
  see this: its error stays at most 7.9e-16 against a bound of 2.4–2.7e-14 throughout.
  *Open:* the size of the perturbation to guard against is the question.
- **Anchor sign tolerance** (m2_degeneracy_gauge-20261212T100657Z, 4320 orientations, two
  media). The rule's output, 7.1e-12, is twice a computed rounding scale, not a
  measurement. *Open.*
- **Sign ambiguity bound.** Not measured. Settled by the least overlap at which the sign
  rule still agrees with a reference that follows the fields continuously from the
  anchor's direction over the admitted cones.
- **Birefringence tolerance and sampling density** (same file). P 4.7e-6 and S 0.041 for
  the tolerance (rule output 9.4e-6). On U1 to U7 the least $\lvert\Delta n\rvert$ lies
  at the band's low-frequency end, so its location is trivial; a synthetic smooth dip is
  found at any density by the per-interval refinement, while the sampled minima alone
  miss it below 128 samples. The rule's output for the density, 8, rests on that one
  dip. *Rule output on the tested cases for both; the density's is trivial on U1 to U7
  and not settled.*
- **Tangential tolerance** (m7_tangential-20261212T100100Z). U1 and U6 are clean crossings
  at every fraction from 1e-3 to 1 and both lengths. The one reading: a near miss of
  $\delta=2.5\times10^{-5}$ at 1 mm (loss 0.82 %) switches from near miss to tangential
  between fractions 0.056 and 0.1, where $1-{\rm sinc}^2(f\pi/2)$ passes 0.82 % at 0.1,
  as that loss predicts. Rule output 0.1, from a 1 % loss. *Narrowed.*
- **Phase-error bound of the longitudinal feedback** (m6_feedback-20261212T095503Z, at
  $\mathbf q=0$, 800 nm). The slab's omitted phase equals the closed form plus the
  backward-harmonic cascade (*Findings*) to $R=$ slab / (closed form + cascade) $=$
  0.9985 to 1.0000001, median 0.99962, over 22 model tensors (the $\chi^{(2)}_{zxx}$-only
  one, the 3m form and 20 random Kleinman tensors). The cascade term is 0.8 to 56 times
  the longitudinal part (the reported index as first built; since 2026-12-12 the index
  holds both) on the 3m form at the U1 to U4 orientations (U1 3.2 and 1.1 on its
  two branches, U2 6.0 and 1.5, U3 43 and 56, U4 1.1 and 0.81). The largest omitted rate,
  1.09e-5 rad/mm per GW/cm² per (pm/V)², is a maximum over 21 tensors at one orientation,
  not a bound. *Narrowed:* the omitted phase is predicted, not bounded, by closed form
  plus cascade at $\mathbf q=0$.
- **Transverse product margin** (m4_product_margin-20261212T110318Z; U2 on a 64-node line
  over 200 µm, $L=50$ µm, 100 fixed steps, against 128 nodes at margin 2/3; one case,
  one length). The on-axis error is 1.5 to 2 times the harmonic's share outside the box
  in eight of nine rows (4.8 in one), monotone in $f$. An on-axis error of 1e-6 is
  crossed at $f\,q_{\max}w_0$ between 5.7 and 7.0 with the waist fixed, and between 4.9
  and 9.8 with $f=0.5$. The rows at $f\,q_{\max}w_0=4.4$ and 3.5 remove 3.7e-6 and
  3.0e-4 of the launch, which a 1e-6 budget refuses. One row ($w_0=27.9$ µm: 3.4e-8 on
  axis at a share of 8e-16) is unexplained. *Narrowed* (Q4's Phase 1 part); settled by
  more cases and lengths.
- **Warning level of the mask diagnostic** (m5_mask_warning-20261212T105210Z; U1 on a fine
  line, $L=20$ µm, 0.2 µm spacing, waists 0.8 and 1.2 µm, angles 21.5–28° in its window,
  launch budget 0.1). No level can be read: the launch's truncation dominated the change
  of the result, a 1e-6 launch budget would refuse every run, and the off-mask share in
  flight stayed at most 5e-6. On the plane wave (U1, U3, U4, U5, U7) the share is 0.
  *Open;* settled by a launch within a 1e-6 budget whose generated product spreads off
  the mask in flight.
- **Symmetry tolerance of the tensor.** Not measured.

Outputs of the rule on the tested cases, not proposals: birefringence tolerance 9.4e-6,
band samples 8, anchor tolerance 7.1e-12, tangential fraction 0.1. Not settled: the
cutoff fraction, the separation margin, the angular margin, the sign bound, the product
margin, the mask warning level and the symmetry tolerance.

**The open questions.**

- *Q3 (forward accuracy).* Narrowed: at $\mathbf q=0$ the omitted feedback is the closed
  form plus the backward-harmonic cascade, to 1.5e-3 over 22 tensors; away from
  $\mathbf q=0$ the phase error is measured along one path to cutoff (to −1.2e-5 rad at
  root 0.05 on U1). The bounds on angle and band that Q3 asks for are not set.
- *Q4 (transverse support, Phase 1 part).* Narrowed: one case relates the product margin
  to the on-axis error (above); no margin is set.
- *Q9 (weak-band error control)* (m3_weak_band_steps-20261212T094832Z, …T100243Z,
  m3b_q9_norm-20261212T104726Z). Answered as to what the controller does, open as to
  whether it should do more. It scores one norm of the whole state over the active bins
  (`PIController.region="active"`, the default), and keeps that promise: the error over
  the in-band bins is at most 0.28 × rtol‖y‖, on U1 at rtol 1e-3 to 1e-9 and 0.27 to
  100 GW/cm² and on the other six at rtol 1e-9 (0.067 to 1.08 GW/cm²); that reading
  was taken over the in-band subset, not over the norm's own bins. A band holding a share $r$ of ‖y‖ is held
  only to about rtol/$r$ relative to itself: on U1 ($\phi=75°$) the weak o + o → o band
  is 2.7e-4 of ‖y‖ and its own error is 35 to 75 × rtol at rtol ≤ 1e-6. A per-bin
  weight $w$ on a band is exactly equivalent to running at rtol × $w$, in step counts
  and errors (U1 30 fs, rtol 1e-3 to 1e-7, $w$ 1e-2 and 1e-3). (As first measured; see
  *Per-band weights on a weak band* in *Kerr on field grids* (Phase 2): the equivalence
  holds when the weighted band carries nearly all of the error estimate, and in general
  a weight acts as a tolerance of rtol$/\sqrt{1-f+f/w^2}$. There the whole state's error
  over the active bins reached 0.84 to 0.96 × rtol at 0.11 GW/cm² and rtol 1e-4, a
  different metric from the 0.28 here, which is over the requested band.) The active
  bins beyond
  the requested band are scored alike, so only relative to the whole state: on U7 they
  carried 3.1e-6 of ‖y‖ with an error of 4.27 × rtol‖y‖ (1.4e-3 relative to themselves,
  against a reference error of 2.0e-10‖y‖ there), where in band the error is
  0.006 × rtol‖y‖. How to weight such bins is a design question for the maintainers. U5's idler (branch 0) is
  within 0.05 × rtol at rtol 1e-9.
- *Q10 of the Phase 0 report (threshold values).* Narrowed as listed above; no value is
  set.

**§6.8: steps, time and memory** (m3 files above; m8_cost-20261212T111118Z, …T111603Z,
…T114236Z).

- *Step counts* (U1 30 fs, plane wave, 200 µm, $\phi=75°$): 74, 76, 84, 98, 124, 168 and
  240 steps at rtol 1e-3 to 1e-9; at 1e-9 the cases take 114 to 577. The counts at rtol
  1e-3 and 1e-4, and at every rtol at $\phi=90°$ (74), are set by the start-up ramp, not
  by the tolerance or the physics: the crystal route has no start-up rule (it refuses
  `auto_init=True` beside a stated `dz_init`, and otherwise adoption clears it), so the first step is $L/10^4$ (`STEP_FRACTIONS` in
  `driver/defaults.py`) and `PIController` grows a step by at most `max_factor` = 1.1,
  which needs 73 steps to cover $L$. A stated `dz_init` shortens the ramp. Counts free
  of the ramp were not measured.
- *Step time.* About 1.35 µs per sample per step on a 256-column line and 32² and 64²
  Cartesian grids (1.31–1.47 µs over the three), all measured under a machine load of
  2.4 to 3.0; an earlier timing at load 2.2 to 6.4 gave 1.37 to 1.65. No timing free of
  load exists. Per sample, the build (`Simulation.from_crystal`, which realises the
  launch on its own branch tables) took 5.4 to 8.4 µs and the translation (which builds
  the tables again and assembles, as first built; it builds none since *Kerr on field
  grids* (Phase 2)) 5.3 to 7.3 µs, re-timed (5.4 to 7.6 µs in the loaded
  timing), from 221 440 to 1 773 568 samples. §6.8 left the rate to be measured.
- *Memory.* Peak resident memory, one build per child process with the baseline child
  (imports only, 134 MB) subtracted: on the line, 2360 B per sample plus 8 MB (five
  sizes, residuals at most 15 MB; 0.5 ps window, 865 bins); on Cartesian grids, 1878 B
  per sample plus 141 MB (eight sizes from 16² to 88², residuals at most 96 MB; 0.25 ps
  window, 433 bins). The backend's memory estimate, 913 to 1153 B per sample, is
  reported by `simulation.estimate().memory`; nothing refuses a run on it. Peak resident
  memory is 1.7 to 2.3 times it (one size at 1.69). §6.8's table counts 512 B per sample (state 32, tables 48, $D$ 96, stepper
  288, scratch 48); `crystal_memory` counts 448 B (below; 512 B since *Kerr on field
  grids* (Phase 2)). The estimate is 1.8 to 2.3
  times §6.8's arithmetic, and the fitted slopes of peak resident memory 3.7 to 4.6
  times it (3.7 to 5.1 per size, with the offsets).
- *Node buffers.* min(node chunk, columns) × 120 × $n_{to}$ bytes, to 1.0002 at all
  thirteen sizes, bounded by the 1 GiB default node budget: a sawtooth, the chunk halving
  past 5184 columns (850 MB at 4096 columns, 538 MB at 5184).
- *The operator.* `phi_constant` (32 B) and `phi_coefficients` (64 B) are resident: 96 B
  per sample, as §6.8 and the backend's estimate say. As first built (96 B since
  *Kerr on field grids* (Phase 2)), `crystal_memory` counts 32 B per
  sample, the dense operator $D$ alone (its `_OPERATOR_BYTES`, "two complex128", in
  `crystal/memory.py`), so its total is 448 B per sample against §6.8's 512 B: an
  under-count of 64 B per sample, in that function only; the backend's estimate counts
  96 B.

##### Proposed corrections to Part I

Each gives the section, the present text, the proposed text and the evidence. The
wording of the earlier parts' choices is collected here only where Phase 1 is now
complete; the rest stays in those lists. On 2026-12-13 these items were applied to
Part I, with the wording amended where a re-check against the code with `main` merged
required it (items 1, 2, 3, 8, 9, 10, 13 and 14); the items below are kept as first
recorded.

1. **§5.5 *Thresholds*, Appendix E's preamble, §11 Phase 1 *Also builds*.**
   *Present:* "Phase 1's public constructor carries defaults, set from the Phase 1
   measurements" (§5.5, Appendix E); "and the defaults of the public constructor's
   thresholds (§5.5, Appendix E)" (§11). *Proposed:* "Phase 1's public constructor takes
   every threshold, the mask diagnostic's warning level, the launch budget and the step
   controller as required arguments with no default. Phase 1 records readings and the
   ranges tested; defaults are set when the maintainers choose values." In §11, drop the
   clause. *Evidence:* the decision of 2026-12-11 for this build; `from_crystal`'s
   signature; `test_thresholds_are_required`,
   `test_crystal_route_has_no_default_controller`. (As first built. Since 2026-12-12
   the launch budget has a default, 0.0, which leaves the rounding share in force, and
   `test_thresholds_are_required` asserts that default: "the launch budget" leaves the
   proposed list; *Amendments after the closing record*.)
2. **§5.1's sketch.** *Present:* `Simulation.from_crystal(medium=medium,
   orientation=orientation, length=1e-3, grid=field_grid, transverse=line_grid,
   launch=CrystalLaunch.branch("ordinary", pulse, energy_per_width=2e-6), frame=...,
   backend="native")`. *Proposed:* `Simulation.from_crystal(field_grid, line_grid,
   medium, orientation, CrystalLaunch.ordinary(SpatialPulse(GaussianPulse(...,
   energy=2e-6), w0)), thresholds=thresholds,
   settings=SimulationSettings(backend="numpy_ref", controller=PIController(rtol=...,
   atol=...)), mask_warning=..., launch_budget=..., frame=CrystalFrame.branch(
   "extraordinary", wavelength=400e-9))`, with the length in
   `FieldGrid.from_limits(1e-3, ...)` and the energy per width in the temporal pulse
   (`energy=2e-6`, J/m on a line), whose `SpatialPulse` gives the waist; this form was
   built (not run) on a 128-point line with optmat's BBO for this record; and in the
   table, "the length (m)" read from the field
   grid and "the backend" from the settings. *Evidence:* the built signature
   (*Delivered*); choices 4 and 5.
3. **§5.5 *Grid and launch*.** *Present:* "a launch with content outside the sample mask
   (§4.5)"; "a launch with transverse content beyond the product margin (§6.7)".
   *Proposed:* "a launch whose share of content off the sample mask or outside the
   product box, its spectrum outside the active band included, exceeds the stated launch
   budget; content within it is zeroed, not made up, and the share is reported".
   *Evidence:* choice 6; `test_launch_refuses_content_off_the_mask_or_box`. (As first
   built; superseded on 2026-12-12 with choice 6. The wording that holds of the code
   now: "a launch whose share of its in-band norm off the sample mask or outside the
   product box exceeds the launch budget in force, the larger of the stated budget and
   the rounding share; content within it, and spectrum outside the active band, is
   zeroed, each member is then rescaled to its requested energy, and the share is
   reported". *Amendments after the closing record*.)
4. **§5.2, `CrystalLaunch`.** *Proposed additions:* "Each member requests an energy in
   the grid's measure (J, J/m or J/m²); a peak-power or average-power request is refused
   until a later phase. A beam's tilt and displacement act at the launch plane, after
   `propz`, as for `SpatialPulse`; `propz` propagates each branch under its own operator;
   the tilt is the internal wave-normal angle. The launch is inside the crystal: no
   Fresnel factor." *Evidence:* choices 7 and 8; `test_launch_propz_places_the_waist`,
   `test_launch_enters_at_its_displacement_and_finds_its_waist`.
5. **§5.2, the frame; §5.5.** *Present:* "When the launch has two branches, the frame is
   required"; "a missing frame reference for a two-branch launch". *Proposed:* "The
   frame defaults only for a launch of one labelled member; it is required for two or
   more members or a laboratory-field member." *Evidence:* choice 10.
6. **§5.1, the table's `Simulation.from_crystal` row.** *Present:* "with the existing
   run and output interface". *Proposed:* add "except the methods that replace the input
   (`with_input`, `input_port`, `with_mixture`, `runner`), refused on the crystal route
   until a later phase". *Evidence:* choice 13.
7. **§5.6, resume.** *Proposed addition:* "A crystal run resumes at the warning level its
   file records; a crystal run does not start from a saved plane." *Evidence:* choice
   14; `test_crystal_resume_refuses_another_warning_level`.
8. **§5.6, the construction report.** *Proposed addition:* "`Simulation.crystal_report`
   gives, when called, the feedback estimate with its limits, the admitted cone with the
   cutoff fraction and spacing that would clear the nearest optic axis, the gauge's tilt
   limit, the least birefringence, the admitted share and the launch's removed share;
   the phase-matching helper on request." *Evidence:* choice 15.
9. **§4.6, the omitted feedback.** *Present:* "From Phase 1, construction reports a
   closed-form estimate of the omitted term at normal incidence for the actual tensor and
   orientation, as an equivalent nonlinear index (§5.6)." *Proposed addition:* "The
   omitted driving of the backward waves (the first omission) adds a phase of the same
   order. At $\mathbf q=0$, with $A$ the fundamental's equal-flux amplitude
   ($\lvert A\rvert^2=2I/(\varepsilon_0c)$ at intensity $I$), $\mathbf e_1$ its
   equal-flux field, $\mathbf e_m$ those of the harmonic branches $m$ (the backward
   branch has the forward one's $\mathbf e$ at $\mathbf q=0$), $n_1$ and $n_{2,m}$ their
   indices, $G_m=\mathbf e_m\cdot d\,\mathbf e_1\mathbf e_1$ and Kleinman symmetry: the
   harmonic polarisation drives each backward branch with mismatch
   $(2\omega/c)(n_1+n_{2,m})$, so to leading order in its inverse the driven backward
   field is $\mathbf E_{b}=-\sum_m\mathbf e_mG_mA^2e^{2ik_1z}/(2(n_1+n_{2,m}))$; its
   mixing with the fundamental back into the fundamental changes the index by
   $\Delta n=-\sum_mG_m^2\lvert A\rvert^2/(2(n_1+n_{2,m}))$. The estimate from $D_z$
   alone understates the omitted phase wherever $G_m\neq0$: by a factor 4.15 in one
   checked case (optmat's BBO indices, type I at 800 nm, $\theta=29.2256°$,
   $\phi=75°$, $\mathbf q=0$, a 3m-form model tensor with $d_{31}/d_{22}=0.1$), and by a
   factor that varies with the orientation and the tensor: on the 3m form at the
   measured type I and type II orientations the cascade term is 0.8 to 56 times the
   estimate. With the cascade added, the estimate agrees with the slab to
   $R=0.9985$ to $1.0000001$ over 22 model tensors at $\mathbf q=0$, 800 nm."
   *Evidence:* *Findings*, the cascade; the two-line derivation above, made
   independently for this record, gives the coefficient that the slab check confirms to
   8e-4; *Measurements*, the feedback bound.
10. **Appendix A.1 and A.3, the optimum.** *Present:* "maximum 1.068 at $L/b=2.84$ and
    $\lvert\Delta k\rvert L=3.2$" (A.1); "$\Delta kL=-3.2$"; "At $B=0$, $h$ … maximum
    1.068 at $\xi=2.84$" (A.3). *Proposed:* "maximum $h=1.0677$ at $\xi=2.838$,
    $\sigma=0.574$, that is $\Delta kL=-3.26$". *Evidence:* the oracle's quadrature
    (*Findings*, focused SHG).
11. **Appendix A.3, the large-$B$ form.** *Proposed addition:* "with a remainder
    $-\lvert f(\xi)\rvert^2/(4B^2)+O(B^{-3})$ at $\sigma=0$". *Evidence:* as item 10.
12. **§7 note 2 (V-N3).** *Present:* "The tolerance is set by the paraxial terms,
    $\rho^2$, the pulse's bandwidth and group-delay mismatch, and the harmonic's
    diffraction anisotropy". *Proposed:* add "and the coupling's angular dependence: for
    an ordinary pair driving the polarisation along the optic axis ($d_{31}=d_{32}$), the
    coupling to the extraordinary harmonic is $C(\mathbf q)=C(0)(1+s\,q_x)$ with
    $s=(\cot\theta-\tan\rho)/k_2$, $q_x$ in the walk-off plane, first order in the
    divergence with walk-off; another tensor element gives another slope"; and for the medium, "indices constant within each band and
    different between the bands, so that $\sigma$ and $B$ can be set independently (with
    constant indices $\sigma/B=k_1w_0\tan\theta/\sqrt\xi$)". *Evidence:* *Findings*,
    focused SHG.
13. **§7 notes 1 and 2, the paraxial term.** *Proposed addition:* "As $\xi\to0$, for a
    Gaussian launch in equal-flux amplitudes and a tensor driving the polarisation along
    the optic axis, the leading non-paraxial correction to the harmonic energy is
    $-\tfrac94/(k_1w_0)^2$ on the line and $-1/(k_1w_0)^2$ on Cartesian; at larger
    $\xi$ a remainder ($-2.575/(k_1w_0)^2$ at $\xi=1$ on the line) is measured, not
    derived. Depletion is bounded in the tests by $4\eta_pR$." *Evidence:* as item 12.
    The Cartesian $-1$ is checked, not derived for this record: the zero-length overlap
    with the solver's own branch fields gives $-1.003$ and $-1.001$ at $k_1w_0=40$ and
    80, and the runs give $-0.98$ and $-1.17$ at $\xi=0.1$. The line's $-\tfrac94$ was
    derived in one independent check and is confirmed numerically ($-2.252$, $-2.251$);
    the derivation is not reproduced in this record. Before the wording is adopted, the
    coefficients need a derivation written out from the stated conventions.
    (2026-12-13: Appendix A.5 of Part I now derives both coefficients from the stated
    conventions, and the addition was applied saying so.)
14. **§4.5 and Appendix E, the cutoff fraction.** *Present:* §4.5 condition 2, "both
    forward roots are real, with $k_{z,j}$ above a stated fraction of the branch's
    cutoff"; Appendix E's row, "Condition 2 of the mask, which also covers the refusal of
    an evanescent forward root". *Proposed:* "In practice the
    cutoff fraction is a maximum wave-normal angle, $f_c=n_{\rm hi}\cos\theta_{\max}$,
    chosen with the orientation; the active band, not the requested one, sets the cone,
    and the gauge's sign rule needs $f_c\gtrsim n_{\rm hi}\,\text{sign bound}$, a
    sufficient bound in principal-plane geometry." With
    *The seam*'s choice 8 wording for the cone's formula. *Evidence:* *Findings*, the
    cone and the tilt limit.
15. **§11, Phase 1's *Builds*.** *Present:* "refusal by name on native". *Proposed:* "refusal
    by name on native, including `backend="auto"`, which resolves to it". *Evidence:*
    choice 5.
16. **§8, the how-to.** *Present:* "A short how-to for setting up a crystal from optmat
    models and a cited tensor." *Proposed:* "covered by the manual page's *Stating a
    run*", or keep it as a separate page for a later phase. *Evidence:* *Not done*.

##### What later phases inherit

*Phase 2.*

- Kerr on the crystal route: V-K1, V-K3, V-K4, and V-K2 in a run; a medium with χ⁽³⁾ is
  refused by name until then. (Done on field grids in *Kerr on field grids* (Phase 2);
  V-K3 and the envelope half of V-K2 remain.)
- Envelope grids (V-P1) and the carrier lattice; every envelope grid is refused today.
- The thresholds (*Measurements*). Open: the cutoff fraction, the separation margin,
  the angular margin, the sign ambiguity bound, the product margin beyond one case, the
  mask warning level, the tensor's symmetry tolerance, a launch budget above the
  default's rounding share and the route's controller tolerance. With a rule output on the tested cases only, awaiting the
  maintainers: the birefringence tolerance and band samples, the anchor tolerance and
  the tangential fraction. How the controller should weight bands that hold a small
  share of the norm, the active bins beyond the requested band included (Q9).
- A keyword interface (`prop_crystal`) and a recipe route, if wanted.
- Launches requested by peak power or average power.
- `with_input` and the other input-replacing session methods on the crystal route.
- The doubled translation: one build of the branch tables shared by the launch and the
  assembly (done in *Kerr on field grids* (Phase 2)).
- A degeneracy cone per frequency (one cone serves the band today; it does not help a
  uniaxial crystal).
- A run setting of the evanescent rate reaching the crystal route.
- A transverse edge reading for the crystal monitor that knows walk-off (the transverse
  budget is refused today).
- An identity key that holds the realised launch, not only the requested one.
- An interior launch: a crystal run started from a saved plane.
- From *Findings*: a sign rule
  on the transverse field; the operator's memory entry and a memory check before the
  launch is realised (both done in *Kerr on field grids* (Phase 2)); the public
  plumbing names; one source for the cone's terms;
  `ResponseBudgetError`'s pickling.

*Phase 3.* The native backend on the crystal route, and V-P2.

##### Not done

- **§8, the how-to** "a crystal from optmat models and a cited tensor": no separate page.
  The manual page's *Stating a run* covers it: it builds the medium with
  `OptmatGlass.from_model(default_model("BBO", axis=...))` and tells the user to take the
  tensor from its cited source.
- **§8, the gallery's noncollinear OPA**: not done; §11 places the gallery in Phase 4.
- **§8, done:** the manual page (under free space,
  `docs/guide/free-space/crystals.md`); the tutorial, type I SHG in BBO
  (`plot_13_crystal_shg.py`); the Luna page's section "χ⁽²⁾ crystals" (that Luna.jl
  propagates crystals rests on this SEP's statement, not checked against Luna.jl);
  `architecture.md` (the `crystal/` rows, the launch, `translate/crystal_launch.py`,
  `driver/routes/crystal.py`); `conventions.md` (the branch meaning of `n_pol` and the
  equal-flux amplitude); `kernel-contract.md`, updated by *The seam* and *The reference
  pass* (`CrystalRoute`, `CrystalTables`, the crystal operator) and not changed for the
  launch.
- **Open corrections to the code and the pages**, found after this part's commits and not
  yet made:
  - the statistics-catalogue page attributes the Cartesian radius's whole excess over $w$
    to the polarisation's turn, where nine tenths is the field map's dependence on
    $\mathbf q$ and one tenth $k_z$ through $F_H$ (*The statistics and output*,
    *Findings*);
  - §4.6 does not state the backward-harmonic cascade (item 9 of the corrections);
  - computing the signed field term, $-\tfrac94$ (line) and $-1$ (Cartesian) times
    $1/(k_1w_0)^2$, in the focused-SHG tests and bounding only the remainder, once the
    coefficients are derived in writing (*Findings*); until then the allowance stays
    calibrated;
  - `crystal_memory`'s operator entry (*Findings*), and a memory check before
    construction realises the launch (both done in *Kerr on field grids* (Phase 2));
  - statistic datasets carry neither units nor channel-name attributes (every route);
  - the items recorded under *Findings* for the maintainers: the public plumbing names,
    the cone's terms computed in two places, the unchecked wide centred beam and angles
    in degrees, `SpatialAbsorber` outside `solprop.sol`, `ResponseBudgetError`'s
    pickling.
- **Not run:** the slow lane as a whole; `poe check`; the native backends; Linux and
  Windows.

##### Amendments after the closing record

*2026-12-12.* The SEP's author group decided on 2026-12-12 to amend two parts of the
build after this record was closed: the launch now matches the free-space route, and the
reported feedback index includes the backward-harmonic cascade. This subsection records
the decisions, the changes to the code and the tests, and what they supersede. Part I is
unchanged; the sentences above that the amendments made false about the code are marked
"as first built" where they stand. The measurement remarks above about a launch budget
of 1e-6 stay as measured: they were taken under the earlier semantics, when the share
also counted spectrum outside the band.

**The launch matches the free-space route (§4.5, §5.2, §5.5).**

- *Decision.* Each member is rescaled to its requested energy after zeroing, in the
  free route's order (`SpatialPulse.build`: the field is formed, the columns that do not
  propagate are zeroed, then the whole is scaled to the request): J/m² on the plane wave,
  J/m on a line, J on a Cartesian grid. Spectrum outside the active band is not counted
  against the budget: it is zeroed and rescaled away. A member with nothing on the mask
  in the box is refused ("puts no light on the sample mask"), and the refusal of a
  carrier outside the field grid's frequency axis stays. `launch_budget` is optional.
- *The budget in force.* The share judged is a member's transverse content off the mask
  or outside the product box, as a share of its weighted squared field norm in the
  active band. It is refused above the budget in force, $\max(\text{launch\_budget},\
  8\,n_{\rm columns}n_\omega\epsilon)$; the message names the share, the budget in force
  and the remedies (the transverse sampling or the margin for the box, the cutoff
  fraction for the mask, or a larger `launch_budget`). The second term is the free
  route's own allowance for its nonpropagating columns, now one shared function,
  `solprop.pulses.rounding_share(n_columns, n_omega)`; the free route's builds are
  bit-identical (the SHA-256 of three `SpatialPulse.build` fields, a displaced and tilted
  Cartesian beam, a line beam with `propz` and a radial sum, unchanged). The default is
  `launch_budget=0.0`, which leaves the rounding share in force; `None` is not accepted
  (refused by `launch_budget_refusal` as before, being no real number).
- *What the run reports and keys.* `LaunchState` gains `budget`, the budget in force;
  `CrystalSpec.launch_budget`, the report's `launch_budget` and the configuration hold
  it. The report's launch row prints the removed share of the band's norm, the budget
  in force and that each member was rescaled to its requested energy; the run summary
  says the same. Because the configuration hash holds the budget in force, the keyword
  omitted, 0.0, 1e-20 and the rounding share are one run and a larger budget another
  (`test_crystal_budget_in_force_is_the_run_identity`). A file written before this
  amendment holds the stated budget instead: it resumes only under that same stated
  budget, and only if it was at least the rounding share, so one written under 0.0
  resumes neither under 0.0 nor under the default; the changelog says so.
- *Signatures.* `crystal_launch_state(..., launch_budget=0.0, ...) -> LaunchState(state,
  removed_share, condition, budget)` (before: `launch_budget` required, no `budget`);
  `Simulation.from_crystal(..., launch_budget=0.0, ...)` (before: required).
- *Tests rewritten to the new semantics.* The launched energy equals the request on all
  three kinds, against the energy statistic of a run (`test_from_crystal_runs_each_kind`)
  and against $\tfrac{\varepsilon_0c}2\sum w\lvert a\rvert^2$ and an independent $\int
  S_z$ (`test_launch_energy_against_sum_and_poynting`). A plane-wave or line pulse at the
  band's top edge, 0.28 of it outside the band, launches its request with a removed share
  at rounding and zero outside the band
  (`test_launch_cuts_a_spectrum_outside_the_band_and_launches_the_request`, which
  replaces `test_launch_counts_content_outside_the_band_as_off_the_mask`). On the
  16-point line a 120 µm waist leaves 2.5e-7 outside the box: the default refuses it,
  naming the rounding share and "state a larger launch_budget", 1e-9 refuses it, 1e-6
  admits it and the launched energy is the request
  (`test_launch_budget_zeroes_a_stated_share_and_rescales_to_the_request`, which
  replaces `..._without_rescaling`). A well-sampled beam (the tests' 64-point line)
  builds under the default, and the budget in force is the rounding share at 0.0 and
  below it and a stated budget above it
  (`test_launch_default_budget_is_the_free_routes_rounding_share`); the tutorial and
  the manual's examples build under the default. The report, record,
  summary and resume tests read the new text and the budget in force; a resume under the
  default of a file written under 1e-6 is refused by name.
- *Supersedes.* Choice 6 and its wording, item 3 of the corrections (the budget now
  judges transverse content of the in-band norm, and the launch is made up to its
  request), and the launch budget in choice 3's and item 1's lists of what has no
  default. The out-of-band finding (spectrum outside the band counted as off the mask
  and not made up, choice 6 and commits 33234305 and b07256ba): the crystal route now
  does what *Shared code* records of the free route, scaling a member to its request
  from its in-band part, so a pulse mostly outside the band is launched at its full
  request from its tail, on both routes. The manual's 1e-6 budgets are gone from its
  examples and the tutorial; both build under the default.

**The reported feedback index includes the backward-harmonic cascade (§4.6, §5.6).**

- *Decision.* `longitudinal_feedback_index(medium, orientation, *, omega,
  separation_margin)` returns a `FeedbackIndex(total, longitudinal, cascade)`, each per
  forward branch, slow first, in m²/W (before: one array, the longitudinal part). The
  report holds `feedback_index` (the total) and the new `feedback_parts`
  (`(longitudinal, cascade)`) and prints all three; the record's
  `longitudinal_feedback_n2` holds the total (its key is kept). The rectified part is
  unchanged and stays conditional on a stated `static_permittivity_zz`; its factor now
  multiplies the longitudinal part. No part is ever positive. Still omitted, and
  listed in the note: the cross terms between the branches, the feedback on the
  harmonic, and $\mathbf q\neq0$. The estimate is not an error bar.
- *Derivation (made independently for this amendment).* At $\mathbf q=0$, with the
  fundamental $a\,\mathbf e_1e^{ik_1z}$ in equal-flux amplitude and $G_i=d_{ikl}e_ke_l$,
  the harmonic polarisation is $\mathbf P(2\omega)=\varepsilon_0\mathbf G a^2e^{2ik_1z}$.
  A backward harmonic branch $m$ of field $\mathbf e_m$ (the forward one's at $\mathbf
  q=0$) and index $n_{2,m}$ obeys $b'=-i(2\omega)/(2\varepsilon_0c)\,\mathbf e_m\cdot
  \mathbf P\,e^{ik_{2,m}z}$; its particular solution is
  $\mathbf E_b=-(\mathbf e_m\cdot\mathbf P)\mathbf e_m/(2\varepsilon_0(n_1+n_{2,m}))$.
  Mixing back into the fundamental, $\mathbf e_1\cdot\mathbf P(\omega)=2\varepsilon_0
  a^*\mathbf G\cdot\mathbf E_b=-\varepsilon_0\lvert a\rvert^2a\,G_m^2/(n_1+n_{2,m})$
  (Kleinman symmetry), so the phase rate is $-\omega\lvert a\rvert^2G_m^2/(2c(n_1+
  n_{2,m}))$ and, with $I=\varepsilon_0c\lvert a\rvert^2/2$,
  $n_{2,\rm cascade}=-\sum_mG_m^2/(\varepsilon_0c(n_1+n_{2,m}))$, the same as item 9's
  $\Delta n$. The longitudinal part is unchanged,
  $-2D_z^2/(\varepsilon_0c\,\varepsilon_{zz}(2\omega))$. The forward harmonic's cascade
  is not in the index: the route keeps it. Where the backward waves start from zero at
  the exit, the slab adds an end transient, $\varphi=-(\omega/c)^2G_m^2\lvert
  a\rvert^2[L-\sin(KL)/K]/K$ with $K=2k_1+k_{2,m}$.
- *Slab check* (`test_feedback_index_with_its_cascade_matches_the_slab_on_a_3m_tensor`,
  medium tier, 1.35 s). The 3m form of *Findings* ($d_{22}=1$, $d_{31}=d_{15}=0.1$ pm/V)
  in optmat's BBO at $\theta=29.2256°$, $\phi=75°$, 800 nm: the two parts equal an
  independent einsum over the tensor and the branch fields to $10^{-12}$ relative; the
  total is their sum exactly; total over longitudinal is 4.1550 on the slow branch (2.1493
  on the fast), as *Findings* predicted. Against the slab (tolerance 1e-8) less the
  forward coupled-wave solution (SciPy's DOP853, rtol 1e-12), on a slab of 5.25 µm at an
  omitted phase of 1e-6 rad and with the end transient written out, the relative
  residual is 3.3e-5 (slow) and 6.9e-5 (fast), linear in the intensity (9.9e-5 and
  2.1e-4 at 3 µrad, 3.3e-4 and 6.9e-4 at 10 µrad), so the next order in the intensity;
  without the transient it is 5.5e-4 to 6.0e-4. The test bounds it by 2e-4. On three
  random symmetric tensors (seeds 11, 12, 13,
  `test_feedback_index_with_its_cascade_matches_the_slab_on_random_tensors`, 0.66 s
  each) the residuals are 8.4e-7, 1.5e-5 and 1.3e-5. V-N9's tensor ($\chi^{(2)}_{zxx}$
  only) has a cascade of zero to the branch fields' rounding squared, and V-N9 is
  unchanged. Doubling $d$ multiplies each part by exactly 4, and the `chi2` form gives
  the same index bit for bit. The report's tests assert key words of every sentence of
  the note in the printed report (`test_report_prints_every_sentence_of_the_feedback_note_whole`).
- *Supersedes.* The cascade finding's consequence (the index a lower bound in
  magnitude) and the inherited item "the backward-harmonic cascade in the feedback
  estimate": both are now in the code. Item 9 of the corrections is adopted in the code;
  Part I's §4.6 (and §4.5's account of the launch, with §5.5's, for the first amendment)
  are still to be worded in the SEP's revision.

**Corrections from a check of the record.**

- `CrystalLaunch.fields` reads a `jones` iterator once: a generator was spent by the
  check and then refused as "…got ()".
- `cone_report` refuses a `medium`, `orientation` or `thresholds` of another type by
  name, as `cutoff_fraction_for_angle` does (`None` raised a bare `AttributeError`);
  `cutoff_fraction_for_angle` takes any integer `n_band_samples` (`numpy.int64(16)` was
  refused), not a bool.
- A tilt that reaches the grid's transverse band leaves `Simulation.from_crystal` as the
  launch's `PulseError`, as on the free route; both docstrings now list it.
- The line case of `test_spatial_absorber_false_in_the_settings_equals_the_keyword`
  (2.0 s) joins the Cartesian one in the medium tier; the report's note prints each
  sentence whole (the display had cut it mid-sentence).
- Not changed, recorded here: `TimeDataPulse` and `DataPulse` members have no carrier,
  so the refusal of a carrier outside the frequency axis does not check them.

**Corrections from a check of the amendments.**

- *Tests that pin what the amendments' tests left open.* Before them, each of these
  reverting changes passed every crystal test: the report's index set back to the
  longitudinal part, the configuration keyed on the stated budget, a refusal at a share
  equal to the budget, and the share's denominator taken over the whole spectrum. Now:
  `test_report_feedback_total_includes_a_nonzero_cascade` (§4.6's crystal with $d_{xxx}$
  and $d_{xyy}=d_{yxy}$ added, so that both pumps drive the $x$ harmonic; the total,
  both parts, the printed rows and the logged line against closed forms written out in
  the test, residuals at most 1.2e-15 relative); `test_crystal_budget_in_force_is_the_run_identity`
  (above); the budget stated as exactly a member's share admits it, with the same state,
  and one ulp below refuses it
  (`test_launch_budget_zeroes_a_stated_share_and_rescales_to_the_request`); the share is
  3/4 of the in-band norm, whatever lies outside the band
  (`test_removed_share_is_of_the_in_band_norm`). Each of the four changes now fails a
  test.
- *A remnant too small to scale.* A member whose energy on the mask is subnormal (a
  pulse of $10^{12}$ one bin below the band and $1.5\times10^{-151}$ in it) made the
  factor to its request overflow, and the state came back with NaN and Inf. It is
  refused as a member with no light, as `SpatialPulse.build`'s flux underflows to zero
  there; at $10^{-140}$ in band the member launches
  (`test_launch_refuses_a_remnant_too_small_to_scale`).
- *Nothing in the band, by kind.* On the plane wave the launch refuses such a member
  (`TranslationError`, "puts no light on the sample mask"); on a line or a Cartesian grid
  the member's waist is built by `SpatialPulse.build` first, which refuses it
  (`PulseError`, "no positive forward flux"). Both classes are kept, as the neighbouring
  routes keep `PulseError`; the *Raises* sections of `crystal_launch_state` and
  `from_crystal` list both, and `test_launch_realisation_refusals` covers each kind.
- *The stored key.* `longitudinal_feedback_n2` holds the total since the amendment,
  under the same name, schema and description: a file written between the first build
  and the amendment holds the longitudinal part under it. No release holds such a file,
  so no schema change was made. The descriptions next to the key (the record's other
  feedback entries, `RunMetadata.crystal`, `crystal_record`, the provenance and output
  pages, the schema's changelog entry) now say it holds the total.
- *The slab bound.* The 2e-4 in the 3m slab test is calibrated, not derived: three
  times the largest residual measured at 1 µrad (6.9e-5), which is the next order in
  the intensity. The slab tolerance of 1e-8 is needed: at 1e-6 the residuals are 5.3e-4
  (random tensors) to 8.1e-4 (the 3m tensor, slow branch), above the bound. The
  time-domain construction takes the backward field from the function's *Notes*, so its
  cascade leg checks the mixing back, not the backward solution; the slab tests are the
  independent check of that. The test comments say so.

### Phase 2 report

Phase 2 builds the envelope grids and the isotropic Kerr term (§11). The SEP's author
group decided on 2026-12-12 to build it in two parts: first the Kerr term on the field
grids, then the envelope grids, the carrier lattice and the rows that need them (V-K3,
V-P1 and the envelope half of V-K2). The first part does not wait for the maintainers'
reading of Phase 1, whose decisions stand. This report holds both parts: *Kerr on field
grids* and *Envelope grids*.

#### Kerr on field grids

This part was drafted by Opus 5.5 (AI) from the commits, the tests and the notes kept
while the work was done, and from the measurements and their independent check
(*Measurements*). Every number is as reported when its test was written or last changed,
unless it says otherwise. It is for the author and the maintainers to check. Section
numbers (§) and test identifiers are those of Part I as revised on 2026-12-11.

##### Scope

- Two items that Phase 1 left to Phase 2 (*What later phases inherit*), done before the
  Kerr term: one build of the branch tables, shared by the launch and the assembly; and a
  memory check before construction realises the launch, with the operator entry of
  `crystal_memory` corrected.
- The isotropic, instantaneous Kerr term of §4.10 on the crystal route's field grids
  (`PlaneWaveGrid`, `LineGrid`, and `FreeGrid` with a `FieldGrid`) on `numpy_ref`. This
  covers the cubic core, the coefficient across the seam, the pass, the admission rules
  for its products, record and resume, and the statement of the term in the construction
  report, the run summary and the output.
- The validation rows that need no envelope grid: V-K1, V-K2 in a run on a field grid,
  V-K4, and V-E5 and V-M6 with the Kerr term. Beside them, a test on an extraordinary
  branch whose field has a longitudinal component, and a self-focusing case on a line.
- For Q9, a helper: `band_weights`, which gives per-band weights for the step
  controller's norm. The controller and its defaults are not changed.
- The measurements (*Measurements*): step counts under the Kerr term, its effect on
  second-harmonic generation in one case, and the mask and product-box readings under
  self-focusing on a line.
- Not in this part:
  - the envelope grids and the carrier lattice, V-K3, V-P1 and the envelope half of V-K2
    (the second part of Phase 2);
  - the native backend (Phase 3);
  - the separate items of Phase 1's *What later phases inherit*: `prop_crystal`,
    peak-power launches, `with_input`, an interior launch, a degeneracy cone per
    frequency and the public plumbing names;
  - any change to the controller's default norm.
- Implemented on 2026-12-12 by Opus 5.5 (AI) for Chris Brahms, the contributor revising
  this SEP.
- Commits after 8a95b9ff (the last commit of Phase 1's record):
  - one build of the tables: 5557e292, d49844a8;
  - the memory check: 6e9f9aaa, de97d654, 638ca8ab;
  - the cubic core, the seam and the pass: f057e404, 73d5c94e, 85203dd8, 5eac0665,
    7150a1db;
  - admission, record and resume: 05d2937d, 5be9c6ff, 5fe3bd06, bbdf7452;
  - the closed forms and the validation tests: 8cd4ed48, fc7c3b47, e80e5e46, 39ac878f,
    4dabcca1, 5db3a56f, 52a46259, ef10cbda, 11a7f781, 65d3b270, eb22d8d8;
  - the report, the summary, the band weights and the manual: a4ed80d9, ccc1adea,
    1791d8a0, 38a36955, 8aca763d, c0503e91, b03296d6, 4d35290c, d25ab7c9, c2e2ebe2,
    45df0ba1, 6f2ca832, 8df89216;
  - the error-control text and the `band_weights` docstring: eb7c7d31;
  - then this record, and corrections to it and to the code it describes.
- Changed across 8a95b9ff..8df89216 (`git diff --shortstat`, so without eb7c7d31 and
  what follows it):
  - 22 source files, +1514 and −129 lines;
  - 24 test files, +3991 and −87;
  - 21 documentation, changelog and configuration files, +235 and −45.

  No source module is new. The tests gain `tests/backends/test_crystal_kerr.py`.

##### Delivered

- **One build of the branch tables.**
  - `crystal_launch_state(...)` returns `(LaunchState, BranchTables)`; as first built it
    returned the `LaunchState` alone.
  - `assemble_crystal(..., branches=None, branches_inputs=None)` takes the launch's
    tables with the six objects they were built from: medium, orientation, grid, space,
    frame and thresholds. It refuses, naming the input, tables whose inputs are not those
    very objects (compared by identity).
  - The driver keeps the tables in a one-shot holder on `CrystalSpec`. The first
    translation takes them, a failed translation gives them back, and a pickled holder is
    empty. A specification copied with `dataclasses.replace` shares the holder; its
    translation takes the tables only if its six inputs are the very objects they were
    built from, and otherwise builds its own and leaves them to the original. The
    holder and the two memory fields of `CrystalSpec` have defaults (an empty holder, an
    unknown limit), so that the public dataclass can be built without the private one.
- **The memory check.**
  - `solprop.crystal.ConstructionMemory` and `construction_memory(*, n_columns,
    n_omega)`.
  - `crystal_memory` counts the operator at 96 B per sample.
  - `solprop.driver.executors.pool.memory_limit()` is public, with the body of the
    private function it was.
  - `CrystalReport.memory`, `.memory_limit` and `.memory_unknown`.
  - `ConstructionMemory.held` and `.total` read the translated rows, the larger set at
    any size; the construction rows are listed for information.
- **The cubic core.** `solprop.nonlinear.quadratic.contract_cubic(chi3, field,
  out=None)`, unchecked, beside `contract_quadratic`, in the layout `(..., 3, n_t)`. It
  adds into `out` in place.
- **The seam.** `CrystalTables.chi3: float = 0.0` is a fifteenth field, in m²/V², with
  0.0 for none. It is validated as a finite real number, and a nonzero value is refused
  with a product margin of one half or more. `-0.0` is held as `0.0`, in the tables as
  in the medium, so that it is one keyed input with 0.0. With a nonzero `chi3` the
  problem's own validation also applies the strict temporal rule, in the assembly's
  words (one function, `_kerr_temporal_refusal` in `translate/crystal_tables.py`,
  serves both), so that a problem from another assembler cannot carry aliased cubic
  products to a kernel. The quadratic rule $N\ge2h$ stays at assembly only.
- **The pass.** `CrystalPass` adds the cubic into the quadratic polarisation in place. It
  acts on the three-component field after the pad scale and before the temporal window.
  `mask_shares` reads the same source.
- **Admission.**
  - `solprop.crystal.thresholds.CUBIC_PRODUCT_LIMIT = 0.5`.
  - `solprop.translate.crystal_assembly.kerr_support_refusal(grid, chi3,
    product_margin) -> str | None`. `assemble_crystal` calls it and raises
    `TranslationError`; `Simulation.from_crystal` calls it before any table is built and
    raises `DriverError`, naming `grid` as the parameter for the temporal rule and
    `thresholds` for the one-half rule.
  - Where $3h>2N$ the temporal refusal names the bin the product lands on modulo the
    period $2N$, whether that bin is in the active band, and that the grid cannot hold
    the quadratic products either.
  - Phase 1's refusals of a medium with χ⁽³⁾ are lifted.
- **The medium.** `CrystalMedium` checks `chi3` as a finite real number other than a
  bool and holds it as a float, by the same check as `kerr_polarisation`. Its docstring
  names the model.
- **Record and resume.**
  - `chi3` and `chi3_source` were already in the record and the resume key, so there is
    no schema change.
  - A crystal file's description of `medium.chi3` names the model.
  - `crystal_record` refuses a medium whose `chi3` is not the tables' coefficient, with
    `None` counting as 0.0.
- **Closed forms** in `solprop.crystal`: `kerr_index(chi3, *, field)`,
  `kerr_index_transverse(chi3, *, index)`, `kerr_phase_rate(chi3, *, field, intensity,
  omega)` and `kerr_cross_phase_rate(chi3, *, field, pump_field, pump_intensity,
  omega)`.
- **Text.**
  - The construction report gains `kerr_chi3`, `kerr_source` and `kerr_index` (per
    forward branch, slow first), with two printed rows.
  - In `driver.routes.crystal`, the run summary's medium row (`medium_text(...,
    chi3=None, chi3_source=None)`) and responses row (`responses_text(problem)`) name the
    term.
  - The launch's refusal of a member too faint to rescale names the member's in-band
    energy in the unit of the grid's kind.
- **Band weights.** `solprop.stepper.band_weights(grid, bands, weight)`, also in
  `solprop.sol`. It returns a read-only array, and refuses bands given as a generator
  or a string.
- **Documentation.**
  - The manual page: *The Kerr term* replaces *No Kerr term*; the error-control section
    uses `band_weights`; the memory paragraph is updated.
  - Also updated: `nonlinear.md`, `statistics-catalogue.md`, `provenance.md`,
    `backends.md`, `kernel-contract.md` and the API index.

##### Decisions and choices

*Decided by the SEP's author group on 2026-12-12, before the build.* Where Part I says
otherwise, the wording proposed for it is under *Proposed corrections to Part I*.

1. **Two parts**, as above. Cost: a Kerr term on an envelope grid, V-K3, V-P1 and the
   envelope half of V-K2 wait for the second part.
2. **The Kerr coefficient across the seam (§6.5 item 7).** It is the fifteenth field
   `CrystalTables.chi3`, a float defaulting to 0.0 so that existing constructions stand.
   A declared `KerrResponse` on a crystal problem stays refused (§6.7, §5.5). Cost: a
   scalar cannot hold the anisotropic third-order tensor, which will need a field of its
   own; and tables built by hand without the field carry no Kerr term, with no warning.
3. **The temporal rule under the Kerr term (§4.10, *Resolution*).** With the term, the
   fine grid's Nyquist bin index $N$ must be strictly greater than twice the highest
   active bin index $h$, compared as integers. χ⁽²⁾-only runs keep $N\ge2h$.
   - Reason: a cubic of in-band bins reaches $3h$, which a real grid of $2N$ samples
     stores at $2N-3h$. That bin lies above the band if and only if $N>2h$. The discrete
     energy identity of the cubic is exact under the same condition.
   - At $N=2h$ a tone at $h$ has a polarisation one third too large (*Findings*).
   - §4.10's "three times the highest populated frequency", read literally, would refuse
     the default `ffac = 6` grid ($N=2.75h$) and is not needed.
4. **The transverse rule (§6.7, Appendix E).** With a Kerr term the product margin must
   lie below one half; choice 1 below makes the bound strict. χ⁽²⁾-only runs keep two
   thirds. The rule bounds the launch and the product-margin reading, not the run: light
   the run generates, by self-focusing in particular, can leave the box, and only the
   reading reports it. Cost: for the same beam and window a Kerr run needs about 4/3 as
   many transverse samples per axis as a χ⁽²⁾-only run at its two thirds, and light
   leaving the box during the run is reported, not refused.
5. **The core.** An unchecked `contract_cubic` beside `contract_quadratic`, added in place.
   `crystal_node_bytes` is unchanged, so that χ⁽²⁾-only runs keep their node chunk and
   with it their bits.
6. **The input.** `chi3` with `chi3_source`, as before. There is no `n2` input and no
   conversion helper (§4.10: "The conversion states this"). Instead, the manual gives
   the relation with the index that applies, and says that a quoted $n_2$ of a χ⁽²⁾
   crystal may contain the cascade.
7. **V-K1 as two tests.** One compares the pass with the field grid's existing Kerr
   response; the other compares a run with the $B$-integral. A third test has
   $E_z\neq0$, which V-K1's own case cannot see (*Findings*).
8. **The report.**
   - It names the term "isotropic instantaneous Kerr term, an approximation to the
     crystal's anisotropic third-order response", and prints χ⁽³⁾ with its source.
   - It prints the index the model applies to each forward branch at the reference
     wavelength and $\mathbf q=0$, $3\chi^{(3)}\lvert\mathbf e\rvert^4/(4\varepsilon_0c)$
     with $\mathbf e$ the branch's equal-flux field. It prints this beside the feedback
     index, and says the two are different things: one is modelled, the other is the
     size of what the forward model omits.
   - A crystal file's description of `medium.chi3` names the model. A description
     attribute changes; no value or hash does.
9. **V-K2 in a run on a field grid.** It uses two narrowband pulses at $\omega$ and
   $3\omega$ that vanish where the fine temporal window is below one. The product removed
   by hand is one product: the third-harmonic product of the $\omega$ band (Appendix
   C.2's $\tfrac14A_1^3$ term).
10. **V-K4.**
    - Three runs per intensity on the plane wave: χ⁽³⁾ alone, χ⁽²⁾ alone at large
      mismatch, and both.
    - The residual's linear term must be zero, and its quadratic coefficient must match
      a derived term.
    - The third harmonic is kept off the band.
    - The derived term the decision named turned out to be about a third of the leading
      term (*Findings*).
11. **One build of the branch tables**, handed over once and checked by identity (above).
    A resume or a new simulation builds its own.
12. **The memory check.**
    - Before the tables are built, construction refuses a problem whose itemised lower
      bound on the memory held at one time exceeds the machine's memory limit. The limit
      is the executor pool's: the least of the physical memory, the control group's
      limit and SLURM's.
    - There is no tunable fraction and no override.
    - When the query fails, the check is skipped and the report says so.
    - Cost: the bound is a lower bound, so an admitted run can exceed the limit several
      times over (*Findings*); with no override, a run refused against a limit its user
      knows to be wrong can only be admitted by changing the environment that sets it.
13. **Q9.** The controller and its defaults are not changed. `band_weights` returns
    per-bin weights for `PIController(weights=...)`. Cost: weights state the tolerance
    on a band but give it no error control of its own, since there is one step size for
    all bins (*Measurements*, per-band weights). The decision covered Kerr runs; the
    weights were measured without the Kerr term only, so its Kerr case is untested.
14. **The record.** There is no new key and no schema change. `chi3 = 0.0` and
    `chi3 = None` give bit-identical fields and stay distinct keyed inputs, with different
    configuration hashes. Cost: two hashes for one computation, so a resume or a cache
    keyed on the hash treats the two as different runs (question 6).
15. **The value the manual gives for BBO.**
    - χ⁽³⁾ = 5.0e-22 m²/V² (±15 %) at 800 nm, in the convention
      $\mathbf P=\varepsilon_0\chi^{(3)}(\mathbf E\cdot\mathbf E)\mathbf E$ on the real
      field; $n_2=5.1\times10^{-20}$ m²/W at $n_o=1.66$.
    - It is the ordinary wave's self-phase component, electronic only, from a Miller's
      rule fit valid from 532 to 1064 nm, and is not to be used below 400 nm.
    - Source: Bache et al., Opt. Mater. Express 3, 357 (2013),
      doi:[10.1364/ome.3.000357](https://doi.org/10.1364/ome.3.000357). The value and
      its description are as the SEP's author group gave them; this record's author has
      not read the paper.
    - It is the only material value in committed text. The tests use model values,
      labelled as such.

*Choices of the build*, each with its reason and what it costs if wrong.

1. **The one-half rule is strict.** With a Kerr term a product margin of exactly one half
   is refused (margin `>= CUBIC_PRODUCT_LIMIT`), where decision 4's first wording refused
   only a margin above it.
   - Reason: the product box includes its edge. An axis of $n$ samples, $n$ a multiple of
     four, then holds the column $J=n/4$ at the box's edge. Its cube reaches $3J$, which
     the grid stores at $3J-n=-J$: the opposite edge, inside the box. On axes of 8, 16
     and 32 samples the discrete amplitude there is 4/3 of the true one.
   - The temporal rule is strict for the same reason.
   - Cost: a user who states 0.5 with a Kerr term is refused and must state a smaller
     margin. The tests use 0.45.
2. **The one-half rule applies on every kind, the plane wave included.** There the single
   column is always in the box, so the margin changes nothing computed; the refusal says
   that the rule applies on every kind. Reason: the tables, the assembly and the driver
   apply one rule, and the margin is a stated, keyed threshold. Cost: a plane-wave Kerr
   run must state a margin below one half.
3. **The bound counts the launch twice.** It is 273 B per sample after translation, where
   decision 12's rows give 241. The problem's initial field is a copy of the launch state
   the simulation keeps, and both are held for the simulation's life. Reason: both are
   measured and held, so the bound stays a lower bound. Cost: 32 B per sample, which
   sharing one array would save (not done).
4. **A memory limit of zero or less is unknown.** So is a limit whose query fails on a
   malformed CPU-slice variable of a scan instance. In both cases the check is skipped,
   and the report says why.
   - Reason: a limit of zero, which the pool's query returns under `SLURM_MEM_PER_NODE=0`
     or with no CPUs left in a slice, would refuse every run, which a lower bound must
     never do.
   - Cost: no check in such an environment.
   - The pool's own admission is unchanged.
5. **The report prints the limit that construction checked**, stored on the
   specification, rather than querying it a second time. Reason: the report then states
   what the check compared. Cost: a limit that changed after construction is not shown.
6. **The Kerr rules at construction.** The driver checks both before any table is built.
   The χ⁽²⁾ temporal rule stays where Phase 1 put it, at assembly. Reason: the Kerr rules
   are new and cheap to check before the tables are built; Phase 1's placement is kept
   so that χ⁽²⁾-only runs are untouched. Cost: on a grid too short for the quadratic
   products, a χ⁽²⁾-only construction builds its tables and launch before translation
   refuses it, while a Kerr construction is refused at once.
7. **`chi3` takes any real number but a bool** and holds it as a Python float.
   - Accepted: `int`, `float`, NumPy integers and floats, `Fraction`, and, in the medium,
     a 0-d real array.
   - Refused by name: complex values, NaN, ±inf, strings, arrays of one dimension or
     more, `Decimal`, and integers beyond the float range. The medium raises
     `CrystalError`, the tables `TranslationError`.
   - Reason: a `float32` held as given would round the pass's coefficient to single
     precision. With one rule, the medium, the tables and `kerr_polarisation` agree.
   - Cost: a `Decimal`, which the medium's earlier check took through `float()`, is
     refused.
8. **`crystal_record` compares the coefficient exactly** (both sides hold the same Python
   float) and refuses a mismatch, naming both values. Reason: before this part `chi3` was
   always `None`. Now a direct caller could record a Kerr term the run did not have,
   under the wrong configuration hash. `from_crystal` cannot reach the mismatch. Cost: a
   coefficient that differs by one rounding, recomputed from $n_2$ for instance, is
   refused; the caller must pass the run's own value.
9. **Handing the tables over.**
   - Also refused: tables without inputs, inputs without tables, and inputs that are not
     six objects.
   - A failed first translation gives the tables back.
   - At the assembly, tables built for other inputs are refused. In the driver, a
     specification copied with other inputs does not take the tables (it builds its
     own), so that such a copy translates rather than being refused for a mechanism the
     user cannot see.
   - Cost: such a copy builds the tables a second time, as a new simulation would.
10. **`band_weights`.**
    - It compares in wavelength and includes both ends of a band.
    - It takes a band in either order, and lists, tuples or one-dimensional arrays.
    - It refuses a band with no active bin, naming the active span. The controller
      scores only active bins (in either region), so such a band would do nothing.
    - It refuses overlapping bands with different weights.
    - Cost: a band beyond the active band is refused where it could have been taken as
      a no-op.
11. **The mask warning is unchanged.** It reads only the in-band off-mask ratio
    (*Findings*). Cost: above-band light that a Kerr term generates is not warned about
    (question 8).
12. **The run summary** names the Kerr term in its medium and responses rows. With `chi3`
    `None` or 0.0, every printed text is byte-identical to Phase 1's. Cost: none found.
13. **The temporal refusal suggests a grid.** It names the least `ffac` that passes,
    $\max(\lceil10\,\text{ffac}\,(2h+1)/N\rceil/10,\ 4.5)$. A scan of `from_limits` over
    `ffac` from 2.2 to 8.0 in steps of 0.01, on four windows, found every `ffac` above 4.4
    passing. The ratio alone sometimes suggests 4.4, which lands on $N=2h$; hence the
    floor of 4.5. Following the suggestion was then checked on 4715 refused grids (six
    bands, six windows, `ffac` from 2.2 to 8.0 in steps of 0.05, the three transform-size
    rules): every rebuilt grid passes, 1035 of them with a suggestion above the floor.
    Cost: the suggestion is a sufficient value, not always the least one, since
    `from_limits` rounds its transform size up.

##### Findings

- **V-K4's leading term is about 2.8 times the term first derived.** The additivity
  residual of the nonlinear phase, $R=\varphi_{\rm both}-\varphi_K-\varphi_c$, is second
  order in the intensity: its linear terms cancel.
  - The derivation works in equal-flux amplitudes $a_1$ (fundamental, field
    $\mathbf e_1$) and $a_2$ (harmonic, $\mathbf e_2$, orthogonal to $\mathbf e_1$), with
    the linear phases removed, undepleted, per time slice. Its symbols:
    - $\kappa$, the coupling;
    - $s=3\omega\chi^{(3)}\lvert\mathbf e_1\rvert^4/(8c)$, the self-phase rate per
      $\lvert a_1\rvert^2$;
    - $x_1=\omega\chi^{(3)}\lvert\mathbf e_1\rvert^2\lvert\mathbf e_2\rvert^2/(4c)$, the
      cross-phase rate on the fundamental per $\lvert a_2\rvert^2$;
    - $x_2=2x_1$, that on the harmonic;
    - $A$, the fundamental's amplitude;
    - $\delta=A^2(x_2-2s)$, the Kerr shift of the mismatch;
    - $\Phi(D)=-\kappa^2A^2Lf(DL)/D$, the cascade's phase at mismatch $D$, with
      $f(x)=1-\sin x/x$ and $\varphi_c=\Phi(\Delta k)$;
    - $b$, the harmonic's undepleted amplitude.
  - Three terms of order $\chi^{(3)}\kappa^2I^2$ remain in $R$:
    - the shift acting on the cascade, $\delta\,\Phi'(\Delta k)$;
    - the harmonic's cross-phase on the fundamental;
    - the fundamental's self-phase lost to depletion.

    The last two together are $(x_1-s)\int\lvert b\rvert^2dz$. With $x=\Delta kL$,

    $$
    R_2=-\varphi_c\frac{\delta}{\Delta k}\,
    \frac{2+\cos x-3\sin x/x}{1-\sin x/x},
    $$

    whose leading term is $-\varphi_c(\delta/\Delta k)(2+\cos\Delta kL)$. The $\cos$
    term comes from the derivative of the cascade's finite-length law, and is not
    suppressed by $1/(\Delta kL)$.
  - In the test's case, the shift is 0.645 of $R_2$ and the cross-phase with the
    depletion 0.355. $R_2$ is 2.82 times $-\varphi_c\delta/\Delta k$, the term the
    decision named.
  - The derivation was made twice, independently. A continuous-wave solver of the two
    equations gives the quadratic coefficient to 2e-6. A pulse solver with walk-off
    agrees with the run to about 1e-5 of $R$, once the run's measured stepper share is
    taken off.
  - With the cross-phase bracket of parallel fields, the predicted $R$ would be −2.9
    times the true one. V-K4 is the only run test that sees the cross-phase between
    orthogonal branches. Wording: item 9 of the corrections.
- **The mask warning does not see a Kerr run's third harmonic above the band.**
  - The warning reads only the in-band off-mask ratio (`mask_shares[2]`). Content above
    the band goes to the above-band ratio, which it does not read.
  - For one linearly polarised carrier,
    $(\mathbf E\cdot\mathbf E)\mathbf E=\lvert\mathbf e\rvert^2\mathbf e\,{\rm Re}
    [\tfrac34\lvert a\rvert^2a\,e^{-i\omega t}+\tfrac14a^3e^{-3i\omega t}]$. So where the
    cubic dominates the source and $3\omega$ lies above the band, the above-band ratio
    is exactly $(1/4)^2/(3/4)^2=1/9$ of the on-mask part, for any pulse shape, and the
    on-mask share of the total is 0.9. Measured on a line: $\lvert r_1-1/9\rvert\le
    1.2\times10^{-16}$ at every plane.
  - At BBO's value and ordinary intensities the quadratic source still dominates. In one
    plane-wave case at 1 J/m² (θ = 0.5 rad, off phase matching, eight fixed steps), the
    above-band ratio is 1.2e-3 without the term and 8.5e-4 with it; in the manual's
    phase-matched example it is 1.50e-3 and 1.55e-3. The term moves the ratio either
    way, by an amount that depends on the case.
  - So a level read off χ⁽²⁾ runs for the above-band ratio does not carry over to Kerr
    runs; the warning's own level does.
  - No Kerr run has exercised the warning: the beam measured on a line had no in-band
    light off the mask (*Measurements*). Whether the warning should also read the
    above-band share under a Kerr term is a question for the authors (below).
- **The temporal edge occurs on real grids.**
  `FieldGrid.from_limits(1e-3, 1e-6, (5e-7, 2e-6), 1e-13, ffac=4.4)` gives $N=192$ and
  $h=96$ exactly; `ffac=4.42` gives (192, 95). A tone at $h$ is in error by 1/3 at
  $N=2h$ (exactly, to rounding) and within 5e-16 at $N=2h+1$
  (`test_cubic_products_do_not_alias_into_the_active_band`).
- **The Kerr index of an extraordinary branch is larger by exactly $1/\cos^4\rho$.**
  - The model's self-phase index on a branch of equal-flux field $\mathbf e$ is
    $3\chi^{(3)}\lvert\mathbf e\rvert^4/(4\varepsilon_0c)$. A transverse field has
    $\lvert\mathbf e\rvert^2=1/n$, which gives §4.10's $n_2$. A field tilted out of the
    transverse plane by $\rho$ has $\lvert\mathbf e\rvert^2=1/(n\cos^2\rho)$, so its index
    is $n_2(n)/\cos^4\rho$. Checked on 14 branches of uniaxial and biaxial media to
    1.8e-15.
  - §4.10 says that the conversion from $n_2$ "is in error by a relative amount of order
    $\rho^2$". The amount is $1/\cos^4\rho-1\approx2\rho^2$.
  - A Kerr term evaluated on the transverse field alone misses it, and passes V-K1, whose
    case has $E_z=0$. The added test catches it at 2.8e6 times its tolerance.
- **The cross-phase rate.** On a probe of field $\mathbf e$, a pump of field
  $\mathbf e_p$ and intensity $I_p$ gives the rate
  $\omega\chi^{(3)}[\lvert\mathbf e_p\rvert^2\lvert\mathbf e\rvert^2+2(\mathbf e_p\cdot
  \mathbf e)^2]I_p/(2\varepsilon_0c^2)$. That is twice the self-phase rate for parallel
  fields, and a third of that for orthogonal ones (`kerr_cross_phase_rate`).
- **Self-focusing on a line has a non-paraxial correction that the paraxial variance
  identity omits.**
  - For the route's propagator ($\sqrt{k^2-q^2}$, field factor $\sqrt{k/k_z}$) and a
    Gaussian of waist $w$, the Kerr part of $V''(0)$ is the paraxial value times
    $1+31/(4(kw)^2)$: 2.33e-4 at $kw=182$.
  - A term of second order in χ⁽³⁾, even in its sign, is not derived here. It is about
    7.6e-6 of the Kerr term in the test, which reads it from the two signs.
- **V-K1 needs a linear run as its phase reference.** The branch frame's group delay is a
  centred difference. At $B=0.1$ the linear phase it leaves, about 3e-9 rad on the
  biaxial case, is above the test's tolerance, so V-K1 subtracts a run without the term.
  A direct frame would be exact.
- **The memory bound against what is held.**
  - The bound's rows (B per sample, a sample being one column and one frequency bin):
    - after translation, 273: field map 48, mask 1, operator 96, prefactor 64, launch
      state 32, initial field 32;
    - during construction, 97: tables 65, launch state 32.

    Each row equals the size of a distinct live array on every kind.
  - Traced on a 64-column line, in B per sample:

    | Stage | Held | Traced peak |
    |---|---|---|
    | after construction | 101.5 | 782.6 |
    | after translation | 354.6 | 491.4 |
    | after a run | 488.8 | 1592 |

  - So the check never refuses a run that would fit. It says nothing of the peak, which
    Phase 1's fits put at 1.9 to 2.4 kB per sample.
  - A 2048² × 129 problem (bound 138 GiB against a limit of 64 GiB) is refused in about
    1 ms, before any table is built.
- **An admitted construction can exceed the limit several times over.** The check
  compares a lower bound on held memory with the limit, so a problem admitted near its
  limit is not held to it. In the measured case (Cartesian 32², *Measurements*, time and
  memory), admitted with a limit 1 MiB above its bound, construction alone grew the
  process by 4.4 times that limit (2.6 times in traced memory), and the run's peak
  resident memory is 6.7 to 9.2 times the bound on the lines and Cartesian grids
  measured. The manual says
  so. Whether the check should bound the run's peak too is a question for the authors
  (below).
- **One build of the tables.**
  - The case: 32 × 32 Cartesian columns × 433 bins, the constant-index test medium. This
    is Phase 1's size but not its medium (Phase 1 used optmat's BBO), so the times are
    not comparable with Phase 1's 2.7 s + 5.6 s and 1.16 GB.
  - The figures in this item are one case of three processes each, taken while the
    tables' single build was written; *Measurements* (time and memory) supersedes them.
  - Construction plus first translation fell from about 4.4 s to 2.3 s; the translation
    alone from 2.2 s to 0.05 s.
  - Peak resident memory fell from 695 to 666 MB. The peak is the launch's build.
  - On 40 × 40 × 129, the traced peak during translation fell from 808 to 329 B per
    sample.
  - An untranslated simulation now holds its tables: 65 B per sample beside its 32 B
    launch state. $k_z$ (16 B) lives until the assembly returns.
- **The node budget is unchanged with the term.**
  - The cubic's transient is eight $n_{to}$ reals live per node, under the quadratic
    core's. The source pass's per-node peak above its scratch is the same with and
    without the term: 12.0 to 13.5 $n_{to}$ reals, against the constant's 15.09, on the
    plane wave, the line and the Cartesian grid at chunks 1 to 16.
  - χ⁽²⁾-only node chunks and bits are unchanged.
  - The docstrings' "12.0 to 12.6" understates two states, measured at 13.08 and 13.46.
    Both are inside the constant.
- **V-K2's 3/4 tests the pass only through the pass's two halves.** The test forms the
  removed product and its time-domain twin itself. Since the pass's own sum is zero, the
  3/4 then holds for any conservative polarisation, none included. So the test also
  asserts the two halves of the pass's own sum: +3/4 on the $\omega$ band and −3/4 on the
  $3\omega$ band (Appendix C.2, read off the pass).
- **A negative χ⁽³⁾** (self-defocusing) is admitted. The rules, V-K1, the pass test and
  the self-focusing test run both signs, and a pass that took $\lvert\chi^{(3)}\rvert$
  or skipped negative values fails them.
- **Thin cover.** Each of two deliberate errors is caught by one pass-level test only:
  the cubic added after the temporal window, and the cubic left out of the mask
  diagnostic. A run whose pulses vanish where the window is below one cannot see the
  order of the cubic and the window.
- **The report's Kerr index is computed without the feedback estimate's guard.** No case
  that passes construction was found to make it raise.

*Shared code, observed and unchanged.* `copy.deepcopy` of a crystal simulation fails at
translation, as before this part: the deep copy drops the read-only flags the seam checks
(`LineGrid.x`, the tableau's nodes). `pickle` works. It was not checked on the other
routes.

##### Verification and the validation record

Each row gives its case, reference, result against its tolerance and what it does not
cover. Test values of χ⁽³⁾ are model values chosen to make the term large on the test
fields.

| Row | Case | Reference | Result | Not covered |
|---|---|---|---|---|
| V-K1, the pass (`test_pass_polarisation_with_kerr_equals_the_existing_field_kerr_response`) | Plane wave, line, Cartesian, and the off-mask line and Cartesian, both signs (10 cases); χ⁽³⁾ = ±1e-18 | The existing field-grid Kerr response on the same fine grid, from a field built with NumPy alone | 4.4e-5 to 8.4e-5 of a rounding bound, absolute | — |
| V-K1, a run (`test_v_k1_self_phase_against_the_b_integral`) | Diagonal biaxial medium, slow branch, normal incidence ($E_z=0$), 100 fs at 1030 nm; $B$ = 0.1 and −0.1 (8 steps), 1 (16 steps) | The $B$-integral through second order in $1/(\omega_0\tau)$ (self-steepening), against a run without the term | Peak phase 4.4e-12, −4.4e-12 and 4.4e-7 rad against 2.4e-11, 2.4e-11 and 1.3e-6; spectrum 7.6e-9, 7.6e-9 and 9.5e-6 against 2.2e-8, 2.2e-8 and 2.8e-5. The tolerance is twice the step-halving difference plus ten times the squared second-order term over $B$; at $B=0.1$ an independent carrier-resolved solver agrees with the run to 3e-14 rad | $E_z\neq0$ (next row); $\mathbf q\neq0$ |
| $E_z\neq0$ (`test_self_phase_of_an_extraordinary_branch_sees_its_longitudinal_field`) | Uniaxial 1.7/1.5, $\theta=\pi/4$, extraordinary branch, $\rho=0.124$ rad, $B=0.3$ | `kerr_phase_rate` with the branch's field | 1.0e-9 rad against 3.2e-9; a transverse-only term would be short by 9.1e-3 rad | Biaxial branches in a run |
| V-K2, zero (`test_v_k2_pairing_through_the_pass`) | Plane wave; 1500 nm at 1e9 V/m and 500 nm at 5e8 V/m, vanishing where the window is below one; $N=2304$, top active index 844 | $\sum\omega\,{\rm Im}(\widetilde{\mathbf E}^*\cdot\widetilde{\mathbf P})=0$ | −2.3e-17 (launch) and +2.5e-17 (after 100 µm) of the sum's magnitude, against a rounding bound of 1.5e-12 | Envelope grids |
| V-K2, +3/4 (same test) | The same; the third-harmonic product of the $\omega$ band removed | 3/4 with the bandwidth term written out; the pass's halves ±3/4 | With the bandwidth term, the ratio to rounding (1.2e-16 and 8e-17, against 9.9e-12 and 1.7e-11); without it, within 3e-16 and 6.9e-5 of 3/4 against a triangle bound of 4.3e-3 and 7.1e-3; halves ±0.7500000 and ±0.7500399 against the same numbers, which for the halves are an estimate | Part I's tolerance "Rounding" holds for the zero only (*Proposed corrections*) |
| V-K2, energy (`test_v_k2_pair_conserves_energy_while_the_harmonic_takes_it`) | The same, 0.307 of the energy moving to the harmonic | Conservation under step halving | Drift +3.34e-7 (16 steps), −5.10e-9 (32); asserted: a fall by at least 8 and $\lvert$drift(32)$\rvert\le$ 1e-7 | — |
| V-K4 (`test_v_k4_kerr_and_cascade_add_with_a_second_order_residual`) | V-N6's cascading crystal with $\Delta k>0$ ($n_o=1.55$, $n_e=1.66$, $\theta=0.4$, $d_{12}=d_{26}=2$ pm/V), 300 µm, 150 fs at 1030 nm, plane wave, 64 steps, $\Delta kL=55.9$; χ⁽³⁾ = 1.98e-22 cancels the cascade's phase at the lowest field (3.5e8 V/m); intensities 1, 2, 4 and 8 times the lowest | $R_2$ (*Findings*) | $R/R_2$ = 1.0050, 1.0076, 1.0121, 1.0187; log–log slope 2.0065 against $2\pm0.05$; linear coefficient −5.3e-12 rad against the stepper envelope 8.4e-9; quadratic coefficient within 2.2e-3 of $R_2$ against 0.0298 (walk-off bound 0.029 plus the stepper share 2.2e-4 and the fit's spread); cancellation case within 5.0e-3 against 0.0327 | One case; $\Delta k<0$; the third harmonic on the band |
| V-E5 with the Kerr term (`test_v_e5_energy_is_conserved_with_the_kerr_term_off_the_mask`, `test_v_e5_kerr_drift_falls_at_the_stepper_s_order`) | Phase 1's off-mask case (two 20 fs pulses at 650 and 900 nm, 0.5 µm waist, 16 × 8 Cartesian, cutoff fraction 0.9), margin 0.45, χ⁽³⁾ = 1e-21, with and without χ⁽²⁾ | Energy conserved; the drift falls at the stepper's order | Share of the in-band source off the mask 3.42e-3 (χ⁽³⁾ alone) and 0.110 (both), asserted at least 2e-3 and 0.08; field where the window is below one 1.9e-16 of the peak; drift at 16 and 32 steps 4.54e-8 and 1.08e-9 (χ⁽³⁾ alone), 5.94e-8 and 1.24e-9 (both), asserted below 3e-8 at 32 and falling by 16; slow tier, 16 to 128 steps: 1.07e-11 and 8.17e-14 at 64 and 128 (χ⁽³⁾ alone), 1.20e-11 and 9.1e-14 (both), each halving from 32 on dividing by at least 32 | The 3e-8 bound is empirical, as Phase 1's |
| V-M6 with the Kerr term (`test_energy_identity_through_the_workspace_with_kerr`) | Cartesian 8 × 4 at margin 0.45, χ⁽³⁾ = 4e-21, with and without χ⁽²⁾; $N=5120>2h=3754$ | The per-sample identity and its total | Per sample 0.17 and 0.14 of the bound; total 1.7e-5 and 4.9e-3 of the bound; the term changes the stage derivative by 0.052 (with χ⁽²⁾) and 0.999 (alone) of the χ⁽²⁾ derivative | — |
| The temporal rule (`test_cubic_products_do_not_alias_into_the_active_band`) | Plane wave, $d=0$, window removed; $N=2h+1$ and $N=2h$ | The same spectrum cubed on a grid four times finer | $N=2h+1$: in-band error 2.8e-16 (random state) and 5.0e-16 (tone at $h$) against 8.2e-12; $N=2h$: 1/3 for the tone | — |
| Self-focusing (`test_kerr_self_focusing_bends_the_beam_width_by_the_virial_identity`; not a row of §7) | Line of 64 nodes over 200 µm, waist 18 µm, ordinary branch, 100 fs at 1030 nm, 0.4 mm, χ⁽³⁾ = ±1e-20 at 0.2 of the line's critical intensity ($B=0.07$) | The variance identity with the non-paraxial factor $1+31/(4(kw)^2)$ | $V''/K-1$ = 2.2636e-4 (+) and 2.4337e-4 (−) against 2.333e-4: residuals −6.9e-6 and +1.0e-5 against 1.7e-5 and 7.0e-5 (calibrated: they are mostly the even term); the mean of the two signs within 1.59e-6 against 5.8e-6; the product-margin reading at the end 6.8e-10 and 9.0e-10, guarded at 1e-8 | Cartesian grids, where collapse is possible; powers near collapse |

Further tests, by kind:

- *Admission.*
  - Both rules are tested at their edges on every kind, at assembly and at
    construction, with both signs of χ⁽³⁾.
  - Refused with the term: $N=2h$, and a margin of 0.5. Admitted: the next grid up, and
    the float below 0.5.
  - Without the term, $N=2h$ and a margin of 0.5 are admitted.
- *Record and resume.*
  - A Kerr run resumes bit for bit on each kind (split scheme, 8 fixed steps).
  - A resume under another χ⁽³⁾, its negative, the next float, `None`, 0.0 or another
    source is refused, naming the field.
  - `None` and 0.0 give byte-identical fields under two different hashes, on three
    kinds.
  - `crystal_record` refuses a χ⁽³⁾ one ulp from the tables'.
- *The report.* The Kerr index matches a closed form from the indices and the angle to
  2.2e-16 and 3.3e-16, against $\gamma_{64}=7.1\times10^{-15}$. It is read at the
  reference wavelength: a dispersive case tells it from $2\omega$.
- *Band weights.* A weight $w$ on every active bin gives a run whose step history equals
  that of a run at rtol × $w$, bit for bit (22 steps, against 20 unweighted).
- *Memory.* The check's tests are exact integer comparisons:
  - the limit at the bound less one byte is refused, at the bound it is admitted;
  - a limit of zero or less is unknown;
  - no table is built before a refusal.
- *Pass-level tests* of the cubic core against `kerr_polarisation` (bit-identical in a
  probe), the sum of the two terms (1.0e-4 to 1.7e-4 of the bound), and the term skipped
  bit for bit at 0.0.

Every test group was checked against deliberate errors in a scratch copy, each of which
failed at least one test of its group; the thin cover is under *Findings*. The added
medium-tier time is about 27 s (V-K4 9.0 s, V-E5 with the Kerr term 2 × 5.4 s,
self-focusing 2.7 s), and the slow V-E5 order tests take 2 × 24.5 s.

*χ⁽²⁾-only runs.* Results did not change while this part was built. At each stage that
touched the pass or the tables (5557e292, d49844a8, 7150a1db and 5fe3bd06), checked
against 8a95b9ff on the three kinds:
- the configuration hashes, the planned node chunk and every dataset under `/field`,
  `/z` and `/stats` are identical;
- a file differs only in the description attribute of `medium.chi3` (from 5fe3bd06 on),
  and in run-instance items (creation time, provenance, timings).

*Closing checks*, on 2e29a4fb (the source of this part's last commit) on 2026-12-12:

- χ⁽²⁾-only runs against 8a95b9ff, each tree a clean copy of its commit, on the plane
  wave, the line and the Cartesian grid, each with 8 fixed steps and with the default
  adaptive settings (six runs): the six configuration hashes are equal, and every
  dataset under `/field`, `/z` and `/stats` is identical to the bit. The files differ
  only in the description attribute of `medium.chi3` and in run-instance items
  (creation time, the output path in the run summary, the resources used, the steps'
  wall times).
- `poe docstrings`, `poe size-check`, `poe changelog-check`, `poe lint`, `poe spell`,
  `poe reuse` and `poe docs` (no warnings) pass. `ruff format --check .` passes after
  one code block of the manual, unformatted since Phase 1, was formatted.
- `basedpyright` reports 7 errors and 2 warnings, the same as at 8a95b9ff: all 7 are in
  tests from before this part (a `GlassIndex` passed as a tensor, and launch unions
  that include `CrystalLaunch` passed where a coupling launch is typed), and both
  warnings are the native module's missing source. None is in code this part changed.
- The default lane (`pytest -n 8 --dist loadgroup`, one thread per worker):
  "23549 passed, 58 skipped, 5 xfailed in 925.99s (0:15:25)", against
  23267 passed, 58 skipped and 5 expected failures at the start of this part.

**Row coverage of §7 after this part.** The rows this part touches; the others are as at
the end of Phase 1.

| Row | Where validated | Not covered, or the limit |
|---|---|---|
| V-K1 | This part: the pass against the field grid's Kerr response; a run against the $B$-integral; the $E_z\neq0$ test | Envelope grids |
| V-K2 | Phase 0 (its identities); this part, in a run on a field grid | The envelope half (second part of Phase 2) |
| V-K3 | Not run | Second part of Phase 2 (envelope grids) |
| V-K4 | This part | One case |
| V-E5 | Phase 1 (two-level checks); this part, with the Kerr term (two levels, and the order in the slow tier) | Envelope grids |
| V-M6 | Phase 0; *The reference pass*; this part, with the Kerr term | — |
| V-P1 | Not run | Second part of Phase 2 |

##### Measurements

*How they were taken.*

- On frozen copies of the commit named with each measurement (bbdf7452 unless one is
  named), on the reference backend with DOPRI5. The commits after bbdf7452 change
  refusal and report texts and docstrings, and add `band_weights` and a closed form; the
  later ones change validation, the table holder's copies and the `-0.0` normalisation,
  under which χ⁽²⁾-only and Kerr runs are bit-identical. None changes what a run
  computes.
- The raw HDF5 files, one per script run with its commit, script and units, and the
  scripts are kept outside the repository.
- Every number below was recomputed from the raw files by an independent check; each
  correction of a first reading is given where it applies.

*Their assumptions.*

- **All conversions use a model d tensor:** Phase 1's 3m form, $d_{22}=1$,
  $d_{31}=d_{15}=0.1$ pm/V, not BBO's measured coefficients. Conversion figures are
  therefore model numbers; they scale as $d^2I$.
- The Kerr coefficient is decision 15's BBO value, isotropic and instantaneous by
  construction, known to ±15 %.
- The indices are optmat's BBO models (§3.3).
- Intensities are peak values inside the crystal, as the branch's axial flux, with no
  Fresnel loss. The launched energy equals the request to 3e-16.

**Step counts under the Kerr term** (plane wave).

- *Case.* Phase 1's U1: type I o + o → e, 800 nm, 30 fs, $\theta=29.2256°$, $\phi=75°$,
  200 µm, the frame on the ordinary branch. Product margin 0.45; `PIController(rtol,
  atol=0)` at rtol 1e-4, 1e-5, 1e-6 and 1e-8. Peak intensities 1, 3, 10, 30 and
  100 GW/cm², that is $B$ = 8.0e-4 to 0.080 rad. Three configurations: χ⁽²⁾ alone,
  χ⁽³⁾ alone ($d=0$), and both.
- *Two bands.*
  - Phase 1's: the third harmonic above the band; active 0.333 to 2.512 $\omega_0$,
    $N=1728$, $h=633$.
  - One with a 240 nm lower limit: the third harmonic on the band; active 0.336 to
    3.664 $\omega_0$, $N=2560$, $h=938$.
- *Baseline.* Phase 1's thirteen baseline runs are reproduced exactly: equal step counts
  and bit-identical final states.
- *The Kerr term alone, third harmonic above the band, never limits the step.* Every run
  takes 74 steps, which is the start-up ramp: a linear run takes 74 too.
  - Its largest scaled error norm is 5.9e-6 (rtol 1e-8, 100 GW/cm²), 1e4 below the
    0.06 to 0.08 at which the controller holds the χ⁽²⁾ runs.
  - Nothing is shown about a crystal long enough for the ramp to end, or for
    $B>0.08$ rad. (The first reading said "Kerr alone costs no steps"; the check found
    that the count is the ramp's.)
- *With χ⁽²⁾*, the Kerr term multiplies the accepted steps by 1.000 to 1.011 with the
  third harmonic above the band, and by up to 1.022 with it on the band. At rtol 1e-4 and
  1e-5 the χ⁽²⁾ counts on Phase 1's band are themselves near the ramp, so only rtol 1e-6
  and 1e-8 test anything.
- *A third harmonic on the band costs steps.* At rtol 1e-8 and 100 GW/cm²:
  - χ⁽³⁾ alone takes 561 steps, against the 74-step floor;
  - χ⁽²⁾ alone 646 against 266 above the band (2.43×), since $\omega+2\omega$ light
    lands at $3\omega$;
  - both 660 against 267 (2.47×).

  No step was rejected in any run.
- *The third harmonic's energy* (χ⁽³⁾ alone, on the band, rtol 1e-8) agrees with the
  mismatched closed form to 0.03 to 0.27 % over 1 to 100 GW/cm². The fall with
  intensity was not examined.
- *Peak self-phase.* χ⁽³⁾ alone gives 0.9978 of $B$ at 1 GW/cm² and 0.9966 at 100. The
  shortfall is the group-velocity dispersion's, $(L/L_D)^2=2.2\times10^{-3}$: an
  independent model gives 1.0000 without dispersion and the shortfall scales as $L^2$.
- *Energy balance* (end over start, less one), worst per rtol from 1e-4 to 1e-8:
  1.8e-5, 1.1e-6, 5.8e-8 and 1.1e-10. For χ⁽³⁾ alone with the third harmonic above the
  band it is at most 4.8e-14.

**The Kerr term's effect on second-harmonic generation** (one case).

- *Case.* The plane wave and band of the step counts above, exactly phase matched at the
  carrier, fixed steps of $L/4000$ (step-halving error 2e-12).
- *Result.* Adding the Kerr term changes the phase-matched harmonic's energy by
  −2.86e-6, −8.81e-6, −3.21e-5, −1.20e-4 and −6.68e-4 (relative) at 1, 3, 10, 30 and
  100 GW/cm². This change is linear in the intensity, about −2.8e-6 per GW/cm², up to
  about 10 GW/cm².
- *Not the quasi-continuous-wave law.* The change is not the mismatch law
  $-(\Delta k_{NL}L)^2/12$, which is quadratic and, at 1 GW/cm², 170 times smaller. That
  law omits dispersion, the group-velocity mismatch and the frequency dependence of the
  coefficients.
- *Independent model.* A two-envelope coupled-wave model, written independently of the
  package, reproduces the package to 0.2 to 0.6 % at all five intensities. Three further
  package runs, with χ⁽³⁾ of the other sign, a 1 ps pulse and a 100 fs pulse, are
  reproduced to 0.1 to 0.7 %. The remaining 0.2 to 0.6 % is unresolved.
- *Mechanism.* The linear term is the sum of two first-order effects of opposite sign:
  - the Kerr phase acting through group-velocity dispersion, −1.14e-5 per GW/cm²
    ($-(\sqrt{3/2}/3)\,B\,L/L_D$ in the simplest limit);
  - the frequency dependence of the nonlinear coefficients (self-steepening) acting
    through the 38.6 fs group-velocity walk-off, +8.5e-6 per GW/cm².
- *Specific to this pulse and length.* Because the change is a near-cancellation, its
  sign and size belong to this pulse and length. The model gives a positive change at
  100 fs (the package: +9.7e-7 at 1 GW/cm²), and for crystals of 100 µm or less.
- *Kerr alone, the peak self-phase* is 0.9978 of $B$, because of dispersion (above).
- *The cross-phase term is tested by this comparison.* With the contraction of a parallel
  harmonic the model would give −1.78e-3 at 100 GW/cm², and without cross-phase
  −1.10e-3, against the measured −6.68e-4.
- *Corrections to the first reading.* The first reading had left the linear change
  unexplained, and had compared it with the quadratic law. A rotation of the crystal by
  ±1.5 µrad, which the first reading took for a uniform detuning, also changes the
  coupling and the harmonic's group velocity, and is not quoted here.
- *Scale.* The change is at most 0.07 % of the harmonic. It is not a BBO number: the
  tensor is a model and χ⁽³⁾ is ±15 %.

**Mask and product-box readings under self-focusing** (line).

- *Case.* U1 on `LineGrid(64e-6, 128)` (1 µm spacing), waist 10 µm ($L/L_D=0.15$),
  200 µm, 200 fixed DOPRI5 steps. Product margins 0.25, 0.35 and 0.45; cutoff fraction
  1.5424.
- *Powers.* 10 GW/cm² ($B=0.008$) and 360 GW/cm² ($B=0.29$ rad).
- *How close to collapse.* On a line the measure is $N^2/(2\sqrt2)$ with
  $N^2=kw_0^2(\omega_0/c)n_2I$: 1 is where a Gaussian's variance stops growing. Here it
  is 0.67 at the pulse's peak and 0.47 energy-weighted. (The first reading quoted a
  circular beam's critical power, which is not the line's criterion.)
- *Width.* With the Kerr term alone at 360 GW/cm², the fundamental's rms width at the
  exit is 2.05 % below the linear run's. The one-dimensional variance estimate for a
  Gaussian gives 2.050 %; at 10 GW/cm², −0.0568 % against −0.0564 %.
- *Outside the box.*
  - The linear run leaves 7e-30 of the branch energy outside the box: everything outside
    is made in flight.
  - Under the Kerr term alone at 360 GW/cm² and margin 0.25, the ordinary branch's share
    grows monotonically from 7.6e-10 at 20 µm to 5.2e-8 at 200 µm. At 10 GW/cm² it is
    4.4e-12 at the exit.
  - Tightening the margin by 0.1 raises the share by 2.7 decades at the strong power and
    by 4.6 to 5.6 at the weak one. (The first reading's power laws, $z^{1.8}$ and
    $I^{2.6}$, are not supported as laws: the local slope in $z$ falls from 2.0 to 1.0
    along the run.)
- *Mask shares.*
  - The Kerr term alone reads an above-band ratio of exactly 1/9 and an on-mask share of
    0.9 (*Findings*).
  - The in-band off-mask ratio, the only one the warning reads, is at most 4e-20 in every
    run. That value is real (it is reproduced with 400 steps), and negligible. So this
    beam does not test the warning. (The first reading called it rounding.)
- *Harmonic.* With the strong Kerr term the harmonic on the line grows by 0.7 %, from
  2.301e-4 to 2.317e-4 J/m.
- *Energy and steps.* Energy, absorbed energy included, is conserved to 7.2e-10. Halving
  the step changes the shares by at most 3.3e-8 and the energies by at most 1e-9
  (relative).

**Per-band weights on a weak band** (plane wave, χ⁽²⁾ only).

- *Case.* Phase 1's U1 as in the step counts above (800 nm type I, 30 fs, 200 µm,
  $\phi=75°$, the model tensor), without the Kerr term, measured on a frozen copy of
  8df89216; the commits after it change text only. Peak intensities 0.11, 11 and
  3000 GW/cm², at which the harmonic's conversion is 1e-4, 1e-2 and 0.78; the last is
  far above any physical intensity and is used only as numerics. rtol 1e-4 to 1e-9,
  atol 0. Weights from `band_weights` of 0.1 to 0.001, on the harmonic band (320 to
  533 nm) and on the fundamental's. The reference is a run of 2000 fixed steps: halving
  it changes the fields by about 1e-12, a rounding loss of 6e-16 per step.
- *The rule.* A weight $w$ on a band whose share of the squared error estimate is $f$
  multiplies the controller's norm by $\sqrt{1-f+f/w^2}$, so it acts as a global
  tolerance of $\mathrm{rtol}/\sqrt{1-f+f/w^2}$ (exactly, if $f$ is the same on every
  step). Step counts predicted from it agree with those measured within 4 %, and every
  band's error lies on the unweighted runs' error-against-steps curve within 2 to 5 %.
- *Which band carries the estimate.* In this case the harmonic's bins carry 95 to 100 %
  of the estimate at every conversion tested. They do so through the phase-mismatched
  o + o → o wave on the ordinary branch, whose mismatch period is 12.3 µm, not through
  the phase-matched harmonic, whose share is 2e-6 to 1.5e-2. So a weight on the harmonic
  band is the tolerance rtol × $w$, with the same steps and the same errors: the step
  counts are equal in all but one of 20 distinct settings, and that one differs by the
  rule for the last step. A weight on the fundamental does nothing until $w^2$ falls to
  its share (1e-5 to 5e-2).
- *What weights buy.* They saved nothing against lowering rtol in any run. There is one
  step size for all bins, so a band's error is fixed by the step sequence however the
  tolerance is stated; weights are a way to state the tolerance on a chosen band. A
  saving would need the band's error to arise in a different part of the crystal from
  the rest's (not tested), or a weight per branch (not available).
- *A weak band without weights.* The whole state's error over the active bins was
  0.011 to 0.96 × rtol relative to its norm. A weak band of norm share $r$ (the square
  root of its energy share) is held to between about 0.011 × rtol/$r$ and rtol/$r$
  itself. The first is a small-step limit (rtol ≤ 1e-7, default start): 0.0615, the
  controller's steady scaled norm, times 0.18, which is measured and specific to this
  case; it is not a rule. At 0.11 GW/cm² and rtol 1e-4 the bound is reached: the
  o + o → o wave, 1.7e-4 of the norm, was wrong by 49 to 56 % in field, its steps
  having reached 0.93 of its mismatch period, while the whole state's error was 0.84 ×
  rtol (0.96 with `dz_init` = $L/100$) and the matched harmonic and the fundamental
  were good to 3e-7 and 5e-7. In fixed steps the band's error rises 114-fold between
  0.68 and 0.96 of the period: a mismatched band fails abruptly once the step passes
  about two thirds of its period.
- *A remedy, checked once.* A step bound of half the mismatch period (`dz_max` =
  6.155 µm) on the same run takes 84 steps against 76, and the mismatched band's error
  falls from 0.488 to 9.7e-4. One case at one tolerance.
- *Not tested:* the Kerr term; line and Cartesian grids; `region="band"`; atol > 0;
  other crystals and lengths; a case in which the bands' shares of the estimate vary
  strongly along the crystal; a weight per branch.

**Time and memory.**

- *Case.* Phase 1's U1 (the model tensor, as above) at 10 GW/cm², product margin 0.45,
  three fixed DOPRI5 steps of 25 µm, in three media: χ⁽²⁾ alone, χ⁽³⁾ alone ($d=0$) and
  both, χ⁽³⁾ being decision 15's value. Grids: the plane wave (865 bins); lines of 64,
  256 and 512 columns; Cartesian grids of 16², 32², 64² and 104² columns. Each figure is
  compared with the start of this part, 8a95b9ff, which runs χ⁽²⁾ alone. Measured on a
  frozen copy of 8df89216; the later commits change no computation: docstrings, and
  validation, the table holder's copies and the `-0.0` normalisation, under which
  χ⁽²⁾-only and Kerr runs are bit-identical.
- *How.* Each measurement ran in its own fresh process with one thread, on one laptop
  (18 cores, 64 GiB) under load from other work (one-minute load 2.7 to 4.5 for the
  timings, 1.5 to 2.9 for the memory runs). Times are ratios of the medians of five
  processes, interleaved; they are ratios, not benchmarks. Memory was traced in a
  separate process per grid and medium, one each, with a baseline process subtracted
  from the resident figures. The Cartesian memory runs use a 0.25 ps window (433 bins),
  the timings 0.5 ps (865 bins).
- *Time per step.* The Kerr term multiplies the time of a step by 1.07 on the line of 256
  columns and by 1.06 on the Cartesian 32² grid. On the plane wave (2 ms steps) its 1.02
  lies inside the spread (0.98 to 1.11). χ⁽³⁾ alone costs as much as both terms. The
  time of a χ⁽²⁾-only step did not change against 8a95b9ff (0.996 to 1.002).
- *Construction and translation.* Construction plus the first translation take 0.50 to
  0.51 of their former time on the three timed grids. Construction is unchanged;
  translation itself takes 0.4 to 1.5 % of its former time, since it no longer builds
  the tables.
- *Memory with the Kerr term.* It adds no traced memory, held or peak, on lines and
  Cartesian grids (within 0.14 B per sample); on the plane wave's 865 samples it adds a
  fixed 4 kB or so (4 to 5 B per sample). The process's peak resident memory is 15 to
  33 B per sample higher with the term on the lines and on Cartesian 16² (1 to 1.5 %),
  and unchanged on 32²; the traced memory shows none of it, so it lies outside the
  Python heap (not traced further).
- *Memory with one build.* The traced peak during translation falls by 356 to 405 B per
  sample on the lines and on Cartesian grids up to 32². On 64² it does not: there the
  former translation's peak was already low, and the difference is +16 B. The run's peak
  is unchanged (within 0.2 B per sample), and the run sets the process's peak on every
  grid.
- *Against the bound.* The memory traced as held after translation is 1.005 to 1.038
  times the bound's translated set (273 B per sample) on the lines and Cartesian grids
  (2.96 to 2.98 on the plane wave), and the construction report's figure equals the
  bound's total on every grid. The peak resident memory after a run is 6.7 to 9.2 times
  the bound's total on the lines and the Cartesian grids (6.7 at 104², 7.5 to 9.2 on
  the others); on the plane wave's 865 samples the fixed cost dominates (22 times). The
  bound is a lower bound on what construction holds, not on what the run needs.
- *The refusal* (Cartesian 32², both terms, bound 115.44 MiB, the limit set through the
  SLURM allocation, three processes per side). At a limit of 115 MiB, just below the
  bound, construction is refused in about 2 ms, with no table built and at most
  0.2 MB of resident growth. At 116 MiB, just above, it is admitted, and the
  construction then grew the process by 540 MB resident and a 318 MB traced peak: 4.4
  and 2.6 times the limit that admitted it (*Findings*).
- *Largest grid tried.* A Cartesian 104² run (construction, translation and three steps,
  traced) took 50 s and 8.6 GB above the baseline. Larger grids were not tried.
- *Not covered:* other machines, other media, intensities and lengths, adaptive steps,
  more than one thread; timing on Cartesian 64²; repeats of the memory figures; why
  χ⁽³⁾ alone costs as much per step as both terms.

**Not covered by the measurements.**

- Other cases, lengths, durations and tensors; a real BBO d tensor.
- $B$ above 0.08 rad on the plane wave; crystals long enough for the start-up ramp to
  end; step counts with `dz_init` stated.
- Cartesian grids, where collapse is possible; powers between 10 and 360 GW/cm² or above
  on the line.
- A beam whose in-band light reaches off-mask wavevectors (the warning's ratio);
  adaptive steps on the line.
- A memory limit that bounds the run's peak (the check bounds a lower bound only).
- The cause of the remaining 0.2 to 0.6 % in the second-harmonic comparison.

##### Proposed corrections to Part I

Each gives the section, the present text where there is one, the proposed text and the
evidence. On 2026-12-13 these items were applied to Part I, with the wording amended
where a re-check against the code with `main` merged required it (items 2, 4 and 6);
the items below are kept as first recorded.

1. **§11, Phase 2.** *Present:* "*Builds:* the envelope products, the projection, the
   carrier lattice and the carrier-mixing frame; the isotropic Kerr term on field grids
   and envelope grids." *Proposed:* "Phase 2 is built in two parts. The first builds the
   isotropic Kerr term on field grids, with V-K1, V-K2 on a field grid, V-K4, and V-E5
   and V-M6 with the Kerr term. The second builds the envelope products, the projection,
   the carrier lattice and the carrier-mixing frame, and the Kerr term on envelope
   grids, with V-K3, V-P1 and V-K2 on an envelope grid." *Evidence:* decision 1.
2. **§4.10, *Resolution*.** *Present:* "A cubic product reaches three times the highest
   populated frequency. When the Kerr term is present, this sets the fine temporal
   support and the transverse product margin (§6.7)." *Proposed:* "A cubic product of
   the band reaches three times its highest active frequency. On a real field grid,
   whose Nyquist bin is $N$, a product at bin $3h$ is stored at $2N-3h$, which lies above
   the band if and only if $N>2h$. With the Kerr term, the fine grid's Nyquist bin must
   therefore lie strictly above twice the highest active bin, compared as integers,
   where χ⁽²⁾ alone needs $N\ge2h$. The default `ffac = 6` satisfies it; a grid from
   `ffac` 4.4 or below can fail it. Transversely the product margin must lie strictly
   below one half (§6.7)." *Evidence:* decision 3; *Findings*, the temporal edge;
   `test_the_kerr_term_s_temporal_rule_is_strict_at_the_nyquist_edge`.
3. **§6.7, Appendix E's row *Transverse product margin*, Q4.** *Present:* "For the cubic
   Kerr product (Phase 2) the corresponding limit is $k_{\max}/2$"; "$k_{\max}/2$ for the
   cubic Kerr product". *Proposed:* add "The limit is strict: the box includes its edge,
   and at exactly one half an even axis's edge column folds onto the opposite edge,
   inside the box. The rule applies on every kind, the plane wave included, where the
   margin is a stated threshold. It bounds the launch and the product-margin reading,
   not the run: light generated during the run, by self-focusing in particular, can
   leave the box, and only the reading reports it." *Evidence:* decision 4, choices 1
   and 2; `test_the_one_half_rule_is_strict_because_the_edge_column_folds_into_the_box`.
4. **§6.5, item 7.** *Present:* "the Kerr coefficient." *Proposed:* "`chi3`, the Kerr
   coefficient in m²/V², a float, 0.0 for none (a medium's `None` is carried as 0.0); the
   fifteenth field of `CrystalTables` in `kernel-contract.md`." This replaces the
   wording *The seam*'s choice 6 proposed for item 7. *Evidence:* decision 2.
5. **§4.10, the nonlinear index on an extraordinary branch; §5.6.** *Present:* "the
   conversion from $n_2$ is in error by a relative amount of order $\rho^2$. The
   conversion states this." *Proposed:* "The model's self-phase index on a branch of
   equal-flux field $\mathbf e$ is $3\chi^{(3)}\lvert\mathbf e\rvert^4/(4\varepsilon_0c)$:
   $n_2$ for a transverse field, and $n_2(n)/\cos^4\rho$ on a branch whose field is
   tilted by $\rho$. The input is χ⁽³⁾; there is no conversion from $n_2$. The manual
   gives the relation, and the construction report prints the index of each forward
   branch at the reference wavelength and $\mathbf q=0$, beside the feedback index."
   *Evidence:* decisions 6 and 8; *Findings*;
   `test_report_kerr_index_against_the_closed_form_of_each_branch`.
6. **§5.2 and §5.3, the coefficient as an input.** *Proposed addition:* "`chi3` is any
   finite real number other than a bool, either sign, held as a float. `None` and 0.0
   run the same fields but are different stated inputs, with different configuration
   hashes." *Evidence:* decision 14, choice 7;
   `test_no_kerr_term_and_a_zero_one_run_alike_under_two_hashes`.
7. **§7, V-K1 and its note 1.** *Present:* "The existing route has no $E_z$". *Proposed
   addition:* "V-K1's case has $E_z=0$ and cannot tell the three-component field from the
   transverse one. A further test drives an extraordinary branch with walk-off and
   compares its self-phase with $3\chi^{(3)}\lvert\mathbf e\rvert^4/(4\varepsilon_0c)$,
   which differs from the transverse value by $1/\cos^4\rho$." Possibly as its own row.
   *Evidence:* decision 7; *Findings*.
8. **§7, V-K2; §11, *Tests whose phase is to be confirmed*, item 3.** *Proposed:*
   - On ownership: "Phase 0 owns V-K2's identities; Phase 2 owns V-K2 in a run, on field
     grids in its first part and on envelope grids in its second."
   - On the tolerance: "On a field grid the pulses must vanish where the fine temporal
     window is below one, which continuous tones cannot. The zero is then held to
     rounding. The $+3/4$ is held to rounding when the bandwidth term of the removed
     product is written out, and otherwise to that term's bound. The test also asserts
     the pass's own halves, $\pm3/4$ on the $\omega$ and $3\omega$ bands."

   *Evidence:* decision 9; *Findings*; the validation table.
9. **§7, V-K4.** *Present:* "the nonlinear phases add at leading order"; tolerance "The
   $1/\Delta k$ expansion's remainder". *Proposed:* "the nonlinear phases add at first
   order in the intensity; the residual is second order, with the leading term
   $-\varphi_c(\delta/\Delta k)(2+\cos\Delta kL)$ (the Kerr shift of the mismatch acting
   on the cascade, the harmonic's cross-phase on the fundamental and the self-phase lost
   to depletion); tolerance: the third order in the intensity and the walk-off." The
   proposed text carries the formula of *Findings* in full. *Evidence:* *Findings*, V-K4.
10. **§5.5 and §6.8, the memory check.** *Proposed addition:* "Before the launch is
    realised, construction refuses a problem whose itemised lower bound on held memory
    exceeds the machine's memory limit, naming the bound, the limit and the sample
    count. It never refuses a problem that would fit. When the limit is unknown (the
    query fails, or reports zero or less) the check is skipped and the report says so."
    *Evidence:* decision 12, choices 3 to 5.
11. **Q9.** *Proposed addition:* "Answered for Phase 2 without a controller change:
    `band_weights` gives per-band weights for the norm. A weight $w$ on a band whose
    share of the squared error estimate is $f$ acts as a tolerance of
    rtol$/\sqrt{1-f+f/w^2}$: rtol × $w$ when the band carries nearly all of the
    estimate. There is one step size for all bins, so weights state the tolerance on a
    band but save no steps against the equivalent rtol, and cannot separate two branches
    at one frequency." *Evidence:* decision 13; the band-weight run test; *Measurements*,
    per-band weights.
12. **§11, *Tests whose phase is to be confirmed*, item 4.** *Present:* "V-E5 is in Phase
    1 'with and without the Kerr term', which Phase 2 builds." *Proposed:* "V-E5 runs
    without the Kerr term in Phase 1 and with it in Phase 2." *Evidence:* the validation
    table.

##### What later parts inherit

*The second part of Phase 2.*

- The envelope grids, the carrier lattice and the carrier-mixing frame; the Kerr term on
  envelope grids, with Appendix C's products and the carrier lattice for the
  $e^{\pm2i\omega_0t}$ factors.
- V-K3, V-P1 and V-K2 on an envelope grid.
- The temporal rule's form on an envelope grid. `band_weights` already gives values on an
  envelope grid's frequency order.

*Phase 3.*

- The native backend on the crystal route must carry `CrystalTables.chi3`, the
  fifteenth field, and the cubic with both strict rules.
- V-P2.

*For the maintainers*, beside the questions below:

- the anisotropic third-order tensor (#277) and a Raman response;
- whether a Kerr run should warn or stop on the product-margin reading;
- default band weights, or per-band relative norms (Q9);
- one array for the launch state and the initial field (32 B per sample).

*From Phase 1's list, now done:* the doubled translation, the operator's memory entry
and a memory check before the launch is realised.

##### Not done and not covered

- **Not covered by this part:**
  - envelope grids;
  - a Raman response;
  - the anisotropic third-order tensor;
  - any measured validation against an experiment;
  - backends other than the reference backend;
  - self-focusing near collapse, and on Cartesian grids;
  - a real crystal's d tensor: every conversion uses a model tensor.
  - a memory check on the run's peak: the check bounds what construction holds, and an
    admitted run can exceed the limit several times over.
- **Not run:** the slow lane as a whole, `poe check`, the native backends, Linux and
  Windows.

##### Questions for the SEP's authors and the maintainers

The first seven were decided by the SEP's author group for this build (decisions 3, 4,
9, 8, 8, 14 and 12, in order). The maintainers' confirmation is still to come.

1. **The temporal rule under Kerr:** is $N>2h$ accepted in place of §4.10's literal
   "three times", which would refuse the default grid?
2. **The transverse rule:** is the one-half bound on the launch, with the reading, enough
   while self-focusing moves light out of the box during the run? Or should a Kerr run
   warn or stop on the reading?
3. **V-K2:** does a field-grid test in a run, with pulses and a bandwidth tolerance on
   the $+3/4$, satisfy the row, whose stated tolerance is "Rounding"? Which phase owns
   V-K2?
4. **Naming the approximation in the output:** amend the description attribute (done),
   add a key (a schema change), or leave the file as it was?
5. **The report's index on an extraordinary branch:** print the model's exact
   $3\chi^{(3)}\lvert\mathbf e\rvert^4/(4\varepsilon_0c)$ (done), or $n_2$ for
   $\mathbf E\perp\mathbf k$?
6. **`chi3 = 0.0`:** keep it as an input distinct from `None` (done), or normalise it to
   `None`?
7. **The memory check:** refuse (done) or warn; skip when the limit is unknown (done);
   and should a pool's per-worker share count?

Raised by the build:

8. Should the mask warning also read the above-band share when the run has a Kerr term
   (*Findings*)?
9. Should `band_weights` refuse a band with no active bin (done), or accept it as a no-op?
10. Is the strict one-half rule, and its application on the plane wave, accepted (choices
    1 and 2)?
11. Is a malformed scan variable that makes the memory query fail to be treated as an
    unknown limit (done), or raised?
12. Is `Decimal` to be refused for `chi3` (done) while `Fraction` is taken?
13. Per-bin weights cannot give a weak band its own error control: there is one step
    size for all bins (*Measurements*, per-band weights). Is that enough for Q9, or is a
    weight per branch, or a separate control, wanted?
14. Should the route warn, or bound the step, when a phase-mismatched band's period is
    shorter than the step? In the measured case such a band was wrong by 49 to 56 % with
    the whole state within rtol.
15. The docstring of `weighted_norm_scale` says that a whole-field norm leaves a weak
    observable with "no error control at all". It is controlled, relative to the whole
    state (to rtol/$r$ at most). Should the wording be softened?
16. Should the memory check bound the run's peak too? Admitted just above its lower
    bound, one construction grew the process by 4.4 times the limit, and runs peak at 7
    to 9 times the bound (*Findings*).
17. Should the launch refuse, or warn about, a member whose carrier lies outside the
    active band? Each member is rescaled to its requested energy from its in-band part,
    however small, and the out-of-band spectrum is not counted (Phase 1's launch rule).
    A 420 nm, 30 fs pulse on a grid whose active band is 459 to 3879 nm has 4.9e-9 of its
    energy in band; it is launched at the full requested energy, its spectrum peaked at
    the band edge, with no warning. The launch budget cannot see this: it is a share of
    the in-band norm. Possible rules: refuse a member whose carrier lies outside the
    band, or refuse or warn below a stated in-band share of the member's own energy.

#### Envelope grids

This part was drafted by Opus 5.5 (AI) from the commits, the tests and the notes kept
while the work was done, and from the measurement and its independent check
(*Measurements*). Every number is as reported when its test was written or last changed,
unless it says otherwise. It is for the author and the maintainers to check. Section
numbers (§) and test identifiers are those of Part I as revised on 2026-12-11.

##### Scope

- The crystal route on envelope grids (`EnvelopeGrid`, §4.9) on the plane wave, the line
  and the Cartesian grid, on `numpy_ref`, with the χ⁽²⁾ tensor and the isotropic Kerr
  term of §4.10. This covers the carrier lattice and the move of the carrier onto it, the
  envelope products, the temporal rules that keep them off the band, the carrier across
  the seam, the launch, the assembly, the pass with its absorber term and mask
  diagnostic, the statistics, the record, the readers, the driver and its report.
- The validation rows that need an envelope grid: V-K2's envelope half, V-K3 and V-P1;
  and V-E5 on envelope grids through the driver.
- The measurement of Q4's $r^2$ case: the error of an envelope χ⁽²⁾ run whose carrier is
  off the lattice (*Measurements*).
- Two sentences of *Kerr on field grids* corrected (its *How they were taken* and the
  cost measurement's *Case*): which of that part's later commits change validation, the
  table holder's copies and the `-0.0` normalisation. None of them changes what a run
  computes.
- Not in this part:
  - the native backend (Phase 3);
  - the envelope Kerr term of the other routes, whose third-harmonic form leaves out the
    doubly conjugated group and so is not conservative (§4.10, Part I), which this part
    measured but did not change (decision 11, *Findings*);
  - the items of Phase 1's *What later phases inherit* that the first part of Phase 2
    also left: `prop_crystal`, peak-power launches, `with_input`, an interior launch, a
    degeneracy cone per frequency and the public plumbing names.
- Implemented on 2026-12-12 and 2026-12-13 by Opus 5.5 (AI) for Chris Brahms, the
  contributor revising this SEP.
- Commits after 1b866188 (the release that holds the first part):
  - the lattice: 5501617c, a3343a24;
  - the envelope cores: 05004480, e6471715, 8e0b8af3, 84afc477, 1cb35410;
  - the seam and the temporal rules: 145c4550, 0bf0b302, 79de8fd7, c6576d34, 25cd8116,
    635a2f85, b78a7486, 9edb84f1;
  - the launch: ea0ffefd, c5e4edc7, 7100cb09;
  - the assembly: a2525af0, e1bb07fa, 8b04ce66;
  - the pass: bff47e7d, da1c376f, 91e5862e;
  - the statistics, the record and the readers: 24976e45, ffc4e141, 780ff208, 0605abd9,
    e5e79e03, 90b12335;
  - the driver and its report: c0130ff9, 11c1335d, 2edf3758, 1022b63b, 5131d153,
    84a3e2b3, 069ebb44, 2daa1daf, 065d37e6, b9811466;
  - the validation tests: 690d645e, fcddd2fe, 84eb4d09, 9dd062b3, c14969af;
  - a test of the first part made to tell a copy's tables from the original's: 33b62699;
  - the manual, the backend notes, the contract and the release notes: 5165cd36,
    c34eaac7, 36afebad, 5309518a, 870a92c8;
  - then this record: 5178a9dc, acab2861;
  - corrections after it: to the code and tests, 9b7b4a7e, 2053f32b (two driver
    refusals), eb989772 (the carrier's value at the seam), b8c39dc7, 52e11fbc,
    430a0597, f720881b (the shared grid reader's collar edge), 52949304 (the refusal
    names the fields that differ), 22e2277c (the carrier bound pinned), 3f4900e8; to
    this record, the manual and the release notes, 8a5d2ae0, 710c1248, 7788bcae,
    e0d918d7 and the commit that adds this line.
- Changed across 1b866188..3f4900e8 (`git diff --shortstat`):
  - 24 source files, +2819 and −274 lines;
  - 23 test files, +9566 and −68;
  - 14 documentation, changelog and figure files, this record aside, +392 and −39,
    before the documents' commit that adds this line.
- The default lane (the fast and medium tiers) at 3f4900e8: 24021 passed, 58 skipped,
  5 xfailed, 0 failed.

  One source module is new, `solprop.translate.crystal_envelope`. The tests gain
  `tests/envelope_grids.py` (the twin grid, the state map and the parity tolerance), and
  `test_crystal_envelope.py` in `tests/translate` and `tests/driver`,
  `test_crystal_envelope_pass.py`, `test_crystal_envelope_statistics.py`,
  `test_crystal_envelope_kerr.py` and `test_crystal_parity.py` in `tests/backends`.

##### Delivered

- **The lattice** (`solprop.translate.crystal_envelope`).
  - `carrier_lattice(grid) -> CarrierLattice(mu, bin, lowest, highest, on_lattice)`:
    $\mu=\omega_0/\delta\omega$ with $\delta\omega=2\pi/T$ of the realised window, the
    nearest bin (a tie to the even bin), and the active band's ends in the same unit; on
    the lattice when $\mu$ is within `LATTICE_TOLERANCE` = 1e-9 of an integer.
  - `moved_grid(grid)`: the same grid with $\omega_0$ on its nearest bin, the time axes and
    the bin spacing unchanged; a grid already on the lattice is returned as is.
  - `carrier_samples(grid)`: the kernel's carrier $e^{+i\omega_0t}$ on the fine time axis,
    read-only. On the lattice it is built from integers,
    $(-1)^m\exp(2\pi i\,((mn)\bmod n_{to})/n_{to})$, so that it is exactly periodic on
    the window.
  - `collar_qualifies(grid)` and `QUALIFIED_COLLAR_FRACTION` = 0.1 (decision 3, choice
    3).
- **The cores** (`solprop.nonlinear.quadratic`).
  - `contract_quadratic_envelope(d, envelope, carrier, out=None)` returns
    $\tfrac12Q(\mathbf A,\mathbf A)c+Q_s(\mathbf A,\mathbf A^*)c^*$, the sum and the
    difference terms of §4.9 in the kernel's convention, $c=e^{+i\omega_0t}$; it
    overwrites `out`.
  - `contract_cubic_envelope(chi3, envelope, carrier, *, harmonics=True, out=None)` adds
    $\tfrac14\varepsilon_0\chi^{(3)}[(\mathbf A\cdot\mathbf A)\mathbf Ac^2+\mathbf G+
    \mathbf G^*c^{*2}]$ into `out`, with
    $\mathbf G=(\mathbf A\cdot\mathbf A)\mathbf A^*+2(\mathbf A\cdot\mathbf A^*)\mathbf A$;
    `harmonics=False` leaves out the third-harmonic and the doubly conjugated groups.
  - Both refuse an `out` that overlaps their input, which would fill it wrongly. The
    terms at $-2\omega_0$ (χ⁽²⁾) and $-3\omega_0$ (Kerr) are not formed: their support is
    wholly below zero frequency.
- **The temporal rules** (`crystal_envelope`). `envelope_support_refusal(grid, chi3,
  product_margin)` refuses, in this order, a margin of one half or more with a Kerr term,
  then $n_{to}\le2h-l$, then, with a Kerr term whose carrier groups are formed,
  $n_{to}\le3h-l$, with $l$ and $h$ the active band's lowest and highest bins in
  absolute frequency, $\omega/\delta\omega$. Its text names an `ffac` that admits the
  grid when it is built again with no `dt` (choice 16). `kerr_harmonics_on_band`,
  `skipped_terms` and `KERR_HARMONIC_GROUPS` say whether the Kerr term's carrier groups
  are formed and name them.
- **The seam.** `CrystalTables` gains `carrier`, `(n_to,)` complex128 or `None`, and
  `kerr_harmonics`, a bool. The problem's own validation requires the carrier, of
  `grids.n_to` samples, exactly on an envelope grid and refuses it on a field grid; holds
  the products to the envelope rules, in the assembly's words; admits
  `kerr_harmonics=False` only with a Kerr term whose groups lie off the band; and requires
  a coarse axis that is an envelope grid's (`n_omega == n_t`, the offsets in FFT order)
  and a crop index equal to those offsets modulo `n_to`. It also compares the carrier's
  values with $e^{+i\omega_0t_n}$ on the fine axis, built from integers on the lattice
  and in floating point off it, within $8\epsilon(1+\pi|\mu|)$, $\mu$ the carrier in
  lattice bins, so that a conjugated carrier or another bin's is refused. Two correct
  constructions differ by at most half the bound in the derivation's worst case; on
  bins 40, 41, 480 and 512 by 6.3 to 10.6 times less than the bound, and over 6450 real
  grids (6000 of them moved, on bins 2 to 42 790) by at most 0.41 of it, a margin of
  about 2.5. A test pins the bound at rounding: a carrier detuned by 1e-12 relative
  departs by 1.5e-10, about 550 times the bound at bin 48, and is refused.
- **The launch.** `crystal_launch_state` realises a launch on an envelope grid with that
  grid's energy weights, and carries a waist placed by `propz` at each sample's absolute
  frequency.
- **The assembly.** `assemble_crystal` admits an envelope grid whose carrier lies on the
  lattice, with a qualified collar and a temporal absorber, and refuses the others by
  name before the branch tables are built. The operator, the prefactor, the mask and the
  walk-off buckets are formed at each sample's absolute frequency. Its keyword
  `unqualified_envelope=False`, which the driver never sets, lifts the lattice, collar and
  absorber conditions for a measurement (choice 4).
- **The pass.** `CrystalPass` runs on both kinds, with the grid kind's transforms and
  cores and the tables' carrier. On an envelope grid:
  - the temporal absorber's term is the rate times each branch's envelope (choice 14);
  - the mask diagnostic sorts the fine spectrum by absolute frequency (choice 7);
  - `crystal_node_bytes(n_to, kind="field")` sizes a node by kind: 288 `n_to` B on an
    envelope grid (choice 6).
- **The statistics.** `solprop.stats.catalogue.CRYSTAL_ENVELOPE_REFUSED`, the eleven
  statistics refused on an envelope grid; `crystal_refusal(names, kind,
  grid_kind="field")` names the grid kind in its reason and raises `GridError` for a
  kind other than field or envelope, and every door that admits a statistic passes
  it. A file's capability statement follows its grid kind.
- **The record and the readers.**
  - The unkeyed group `carrier` of the crystal record (choice 11), required on an
    envelope grid on the lattice.
  - `ENVELOPE_SYNTHESIS_RECIPE`, with `synthesis/omega0` and `synthesis/carrier_sign`
    (+1); an envelope file's descriptions of `synthesis.n_t`, `synthesis.omega` and the
    carrier entries are its own, and a field file's bytes are unchanged.
  - `solprop.processing.crystal.requested_frame_wavelength(record)`, also in
    `solprop.processing` and `solprop.sol`, returns an envelope record's
    `frame/wavelength`, the frame the run was built with, which a rebuild from the
    file's grid passes; `None` for a field grid's record; it refuses a direct frame,
    naming `CrystalFrame.direct`.
- **The driver.** `Simulation.from_crystal` takes an envelope grid and builds the run on
  the moved grid; `CrystalSpec.requested_grid` keeps the request. Before any table is
  built it refuses, naming the parameter, an envelope grid off the qualified collar, a
  run without a temporal absorber, the temporal rules, a refused statistic and a boundary
  check other than the default. An envelope grid whose temporal collar is too short for
  a temporal absorber (fewer than 4 coarse samples per edge, where the default absorber
  is spectral-only) is refused as `grid`, with a longer time window as the remedy, before
  the absorber refusal, whose remedies would not work there (*Findings*). A
  `CrystalSpec` whose `requested_grid` is not the grid the run's grid was moved from
  (field by field, through `moved_grid`), or that has one on a field grid, is refused as
  `crystal` whenever settings are assigned; the message names both reference
  wavelengths and then each field that differs with its two values ("The requested
  grid, moved, and the run's grid differ in: t_collar, ... against ..."; an array by its
  first differing sample or its two shapes), or says "A field grid is never moved". The
  default statistics are reduced, and no boundary monitor runs (choice 10). The memory check adds one envelope node of the pass and the
  carrier, and its refusal names a smaller `ffac` as a remedy. The default frame is
  resolved at the requested carrier.
- **The report.** `CrystalReport` gains `requested_reference_wavelength`,
  `carrier_shift`, `carrier_bin`, `bin_spacing`, `fine_samples`, `band_bins`,
  `skipped_terms` and `left_out`, `None` or empty on a field grid, with printed rows for
  the carrier, the temporal rules, each skipped group (the doubly conjugated group's
  naming the below-band share it removes from the mask diagnostic) and what the defaults
  leave out, which is listed only when the run takes the defaults. Its repr ends
  "carrier moved S bin from X nm", or "carrier on bin m as requested" for a grid already
  on the lattice; its printed form gives the move in the *carrier* row and ends with the
  memory row. On a field grid every text is unchanged.
- **Documentation.** The manual's crystal page gains *Envelope grids*; `output.md` the
  envelope recipe and the carrier group; `statistics-catalogue.md` the envelope
  statistics; `backends.md` and `kernel-contract.md` the pass and the seam on envelope
  grids; and the release notes. `from_crystal`'s docstring says what an envelope grid
  needs.

##### Decisions and choices

*Decided by the SEP's author group on 2026-12-12, before the build.* Where Part I says
otherwise, the wording proposed for it is under *Proposed corrections to Part I*.

1. **One envelope, one carrier on the lattice.** Every band of the run, the generated
   ones included, lies inside one envelope about one carrier $\omega_0=m\,\delta\omega$,
   $\delta\omega=2\pi/T$ of the realised window. There are no separate envelopes per
   band. Cost: an envelope grid holds every bin between the band's ends, as a field grid
   does above the lowest of them.
2. **The driver builds the moved grid, and everything downstream uses it.** The file
   stores the requested and the used carrier and the shift; the report prints the shift;
   the default frame is resolved at the requested carrier. Cost: a grid read back from a
   file is the moved one, so a rebuild from it does not see the request (choice 13).
3. **"A grid with a collar" (§4.9, §5.5) means a temporal collar and a temporal absorber
   on.** Other envelope grids are refused by name. Cost: with the absorber's form of
   choice 14, every run the driver admits carries a term that a field run does not share
   exactly (*Findings*).
4. **V-P1 in two forms.** The first: rounding-level parity on one shared absolute
   lattice with fixed steps (built without the temporal absorber, choice 19). The second:
   physical parity through regridding with a derived tolerance. The plane wave and the line in the default tiers, the Cartesian grid in the
   slow one.
5. **V-K3's bands** are chosen so that the doubly conjugated Kerr products land on the
   mask, and the test asserts that their share is not zero.
6. **The temporal rules are dealias-only and strict:** $n_{to}>2h-l$ for χ⁽²⁾ and
   $n_{to}>3h-l$ for the Kerr term, in absolute bins. The fine envelope grid holds
   absolute bins modulo $n_{to}$, and these are the largest distances from a product to
   the band. Cost: most default envelope grids are refused (*Findings*).
7. **A carrier term may be skipped only when its whole support is provably off the mask,
   and the report names it.** The Kerr term's two carrier groups are skipped together
   when $3l>h$, and then both lie off the band. This departs in wording from §4.10's
   "always evaluates" (*Proposed corrections*). Cost: where they are skipped, the mask
   diagnostic's share above the band lacks the third harmonic (*Findings*).
8. **The $r^2$ measurement of Q4 is made outside the repository**, on an
   incommensurate grid handed straight to the assembly, with the collar and absorber on
   and off and a reference on twice the window (*Measurements*).
9. **The crystal operator's frame is kept** ($\beta_1\omega$, no $\beta_0$), and nothing is
   added to `linear.Frame`. Cost: §4.8's wording does not describe it (*Proposed
   corrections*, question 1).
10. **In scope on envelope grids:** the launch, the energy and spectral statistics, the
    mask diagnostic, the record with its synthesis recipe, and the readers. **Refused by
    name:** the boundary monitor and the remaining statistics. Cost: the route's own
    default statistics and monitor would be refused; choice 10 reduces the defaults.
11. **The other routes' envelope Kerr response is not patched.** A minimal failing
    example is kept outside the repository, for an issue (*Findings*).

    Established later, in this part: the group the response leaves out is already
    documented (Part I §4.10, the primer's Kerr page); what the example shows and the
    documents do not state is the energy it gains (*Findings*, question 21).

*Carried over from the first part:* the product margin strictly below one half with a
Kerr term, checked first on both kinds; no threshold given a default; no schema change;
`chi3` as before; the memory check, extended to the envelope buffers; one build of the
branch tables; field-grid results, configuration hashes and node chunks bit-identical
(*Verification*); and the medium tier's added time within about 60 s.

*Choices of the build*, each with its reason and what it costs if wrong.

1. **One pass with a kind switch**, not a second pass. `CrystalPass` reads the grid kind
   once. Reason: the node loop, the chunks, the projection, the ledger and the timing do
   not depend on the kind. Cost: a second class later; the cores and the tables would not
   change.
2. **The carrier crosses the seam as one array**, `CrystalTables.carrier`, the kernel's
   $e^{+i\omega_0t}$ on the grid's own fine time axis, which the pass multiplies in time.
   On the lattice it is built from integers: with $t_n=(n-n_{to}/2)T/n_{to}$ and
   $\omega_0=2\pi m/T$, $\omega_0t_n=2\pi mn/n_{to}-\pi m$. On 18 grids ($n_{to}$ from 40
   to 1280, both parities of $m$) it agrees to 1.5e-15 with the exact phase reduced
   independently in integers, and multiplying by it equals $(-1)^m$ times a roll of the
   spectrum by $m$ to 6.6e-16 relative; the tests hold it to
   `exp(1j * omega0 * t_fine)`, whose phase rounds, within 8e-15 $\max(1,m)$ on nine
   grids. The pass forms $c^2$ itself.
   Reason: a backend that built the carrier from $\omega_0$, $n_{to}$ and the time step
   would carry a piece of physics; the multiply also serves the incommensurate grid of
   decision 8. Cost: 16 `n_to` B per run.
3. **Qualification.** Both temporal collars must reach `QUALIFIED_COLLAR_FRACTION`
   $T$ = 0.1 $T$, to a relative 1e-12, $T=n_{to}\,dt_{\rm fine}$; and a temporal absorber
   must be on. The constant is the Phase 0 report's measured case (measurement 3, a
   request of 133.9 fs in 167.4 fs: (167.4 − 133.9)/2/167.4 = 0.1000), held apart from
   the grid's default collar fraction so that a change of that default cannot change the
   qualification. Reason: the default grid qualifies by construction; the realised
   collar is measured, not the requested fraction. Cost: grids with a narrower collar
   that would run well are refused until measured (question 3).
4. **The measurement's bypass is a keyword of the assembly**, `unqualified_envelope=False`.
   With `True` the assembly accepts an envelope grid off the lattice, without the
   collar or without the temporal absorber, and builds the carrier from
   $\omega_0t_{\rm fine}$; the temporal rules still apply. The driver never sets it. Off
   the lattice the rules compare real band edges and are necessary, not sufficient
   (*Measurements*). Cost: a public keyword that only measurements and tests use.
5. **The complex cores are new functions beside the real ones**, which are not touched.
   Their contractions use a matrix product, about 17 times faster than the complex
   `einsum` they first used, equal to rounding.
6. **Node memory by grid kind is measured.** `crystal_node_bytes(n_to, kind)`: on an
   envelope grid 18 `n_to` complex values, 36 `n_to` reals (288 `n_to` B), against a
   largest measured 34.4 (two nodes, `n_to` = 348): the three field components, the six
   products, the three polarisation components, the full fine spectra and the cores'
   temporaries, all complex. The mask diagnostic's node loop holds 32.0 and the
   absorber term 8.3. Cost: a larger node, so a smaller chunk at the same budget.
7. **The mask diagnostic on an envelope grid** forms the same four sums, with each fine
   bin at its absolute frequency $\nu=\mu+j$ in lattice steps and the weights 1/2 for
   $\nu>0$, 1/4 at $\nu=0$ and 0 below: the field grid's one-sided weights on the
   envelope cores' output, which is twice the polarisation's envelope. *Below* is
   $0\le\nu<l$ and *above* $\nu>h$. The in-band sums, which the warning reads, equal the
   field grid's twin always; below and above equal it only when the fine windows of both
   grids hold the products' hull, and otherwise content folds between the two classes,
   never into the band. Cost: below and above are reported with that caveat (question 6).
8. **V-K2's envelope half is two tests**, at the core and through the pass on a twin
   grid, each asserting the total and the two halves read off the code under test
   (+3/4 on the $\omega$ band, −3/4 on the $3\omega$ band, Appendix C.2). Reason: the
   total alone holds for any conservative pass, an empty one included, and
   `harmonics=False` is conservative on its own.
9. **Nine statistics are formed on an envelope grid**: `energy`, `branch_energy`,
   `energy_window`, `spectral_flux`, `beam_spectrum`, `branch_spectrum`,
   `region_spectrum`, `mask_shares` and `product_margin_share`. **Eleven are refused**:
   `peak_power`, `peak_power_window`, `peak_power_total`, `analytic_flux`,
   `peak_intensity`, `on_axis_intensity`, `on_axis_spectrum`, `fwhm_r`, `beam_radius`,
   `absorbed_power` and `absorbed_energy`. Reason: decision 10's scope. Cost: the
   refusal is a choice, not a necessity: the refused ones agree with their field twins
   too (*Findings*); `absorbed_energy` is refused although the absorber is required
   (question 4).
10. **Reduced defaults on an envelope grid**, in the resolution of the settings, so that
    settings assigned later take the same path: with no statistics given, `energy`,
    `branch_energy`, `mask_shares` and `product_margin_share`; a default boundary check
    (compared with `==`) gives no monitor, and any other is refused by name. The report's
    *left out* row names what was dropped. Reason: otherwise a default construction is
    refused (decision 10). Cost: no precedent on the crystal route for a silently reduced
    default; nothing watches the time window's edges in an envelope run (question 5).
11. **The record's `carrier` group**, on envelope grids only and outside the configuration
    hash: `requested_reference_wavelength` (m), `reference_wavelength` (m, used),
    `shift` (rad/s, used less requested) and `bin`. The hash of an envelope run holds the
    moved grid. `requested_reference_wavelength` is the reference wavelength of the grid
    the run was built from: a run built on a grid already on the lattice, such as one
    read back from a file, records that grid's carrier with a shift of 0. The group is
    required on a lattice grid; off the lattice (choice 4 only) it is absent, since the
    carrier was not moved. Cost: none found; field-grid hashes and bytes are
    unchanged.
12. **The first form's twin grid is built by hand** on the field grid's window, and every case's
    band edges lie off the lattice: an edge on a bin falls into one grid's active set
    only, by rounding. The twin's state is the field state mapped by
    $S_e[j]=2(n_{t,e}/n_{t,f})(-1)^mS_f[m+j]$.
13. **No automatic default frame for a rebuild from a file; the reader returns the
    file's frame.** The grid a file records is the moved one, and `from_crystal` sees
    only a grid, so a rebuild with the default frame would frame the run at the moved
    carrier. Instead: the reader `requested_frame_wavelength` returns the record's
    `frame/wavelength`, the manual tells a rebuild to pass
    `CrystalFrame.branch(label, wavelength=requested_frame_wavelength(record),
    plane_normal_axis=axis)` with the record's frame label and axis, and the frame
    request is in the configuration hash, so that a resume with the wrong frame is
    refused, naming `crystal.frame.wavelength`. The reader first returned the carrier
    group's requested wavelength; a run rebuilt on a file's grid records that grid's
    carrier with a shift of 0, so a second rebuild would then have been framed at the
    moved carrier. The frame is stored right in every generation: over three
    generations of rebuilds in a dispersive test crystal, the frame stays at 1030 nm and
    the third run equals the first bit for bit, where a run framed at the moved carrier
    departs by more than 1e-3 of the peak. Cost: a fresh rebuild (not a resume) with the
    default frame runs, framed at the moved carrier; and the reader's meaning is "the
    frame to pass", not "the carrier asked for", which differ for a run with an explicit
    frame at another wavelength. An entry point that takes a record would remove the
    first (question 8).
14. **The envelope absorber term keeps §6.5's form**, $M(-\alpha_t(t)/2)A$, the rate
    times each branch's envelope on the fine time grid. The real field's term also holds
    $-\alpha_t(t)A^*c^{*2}/2$: the rate's content near $2\omega_0$ coupling the field's
    negative frequencies into the band. Reason: the absorber is a numerical device, both
    forms are passive ($\mathrm{Re}(A^*\alpha_tA)=\alpha_t|A|^2\ge0$, also checked on 300
    random states), and restoring the coupling would not make a twin run exact (it folds
    on the envelope's fine grid: 8.7e-10 to 7.2e-7). Cost: once light reaches the collar,
    an envelope run and its field twin differ by 1e-6 to 1e-3 of the peak with the
    in-stage scheme and 1e-5 to 1e-2 with the split scheme, the route's default
    (*Findings*).
15. **The seam checks the axis before the crop index.** An envelope problem's coarse axis
    must have $n_t$ bins whose offsets are exactly $0,\dots,n_t/2-1,-n_t/2,\dots,-1$, and
    the crop index must equal those offsets modulo $n_{to}$. Reason: a field problem
    relabelled as an envelope one, or a sorted or permuted axis, is then refused for its
    root fault. All 430 envelope problems assembled in a scan pass.
16. **The temporal refusal names a sufficient `ffac`.** For a grid built by
    `from_limits` with no `dt`, the fine window is `ffac` times a span that does not
    depend on `ffac`, so the rules are scale-free in it; the named factor bounds the
    rebuilt band from the span and, where the band ends inside the coarse axis, from the
    next bin, with half a bin's slack for the move, and uses the cubic rule where the
    rebuilt band could form the Kerr groups. On 2630 refused grids every one was admitted
    when rebuilt with the factor named, which was at most 1.24 times the least that works
    without a Kerr term and 1.94 times with one. Cost: the number does not apply to a grid
    built with `dt` or by hand, and the text says so.
17. **The quadratic rule applies whatever the tensor**, a Kerr-only run ($d=0$) included.
    Reason: one rule for every crystal; it errs on the safe side. Cost: a Kerr-only run
    whose groups are skipped is refused for $2(h-l)<n_{to}\le2h-l$, where it would be
    exact.
18. **Off the lattice, no margin of one bin is added to the rules.** The measured fold of
    less than a bin past the band's edge is cut 3 to 4.5 times by a margin of one bin,
    but the carrier's leakage remains (*Measurements*, statement 5). Reason: only the
    measurement's bypass reaches such a grid. Cost: none for runs the driver admits.
19. **V-P1's first form and V-K3 run without the temporal absorber, and keep the
    temporal window.** The first form uses the spectral absorber alone, V-K3 no absorber.
    Reason: with the default temporal absorber the twins depart by choice 14's term
    (1.9e-10 after 8 steps in the first form's 800 nm case, against 3.7e-14 without).
    Each keeps the window and asserts, as a premise, that the window's parts of the two
    sources agree within a tenth of themselves, and adds their difference to its
    tolerance. Cost: the first form does not cover the configuration the driver
    requires; the second form does, with both absorber schemes, but with the pulse clear
    of the collars, so neither tests the temporal absorber: the second form's tests also
    pass with the envelope's temporal absorber removed (*Verification*).
20. **A tie goes to the even bin** (`rint`): a carrier half a bin from two lattice bins
    moves to the even one. Cost: none; the shift is half a bin either way.
21. **An envelope file's descriptions are written by kind.** `synthesis.n_t` says
    $n_\omega=n_t$ on an envelope grid, `synthesis.omega` the FFT order and the offsets,
    and the carrier entries use only quantities in `/crystal`. Reason: one text for both
    kinds would change an attribute of every field file. Cost: two tables of
    descriptions.

##### Findings

- **The default envelope grids are mostly refused by the temporal rules.**
  `EnvelopeGrid.from_limits` at its default `ffac` makes `n_to` about $h-l$, below
  $2h-l$. Of 108 default grids scanned (six reference wavelengths, six bands, three
  windows), 87 were refused by the χ⁽²⁾ rule, among them the SEP's own 800 nm, 400 nm to
  1 µm, 100 fs grid (`n_to` 128 against 210). With `thg=True` (oversampling 6) none of
  the 108 was refused without a Kerr term, and 15 were refused with one (the 800 nm grid:
  288 against 295). Every refused grid was admitted at some `ffac` of 7 or less, and none
  was refused again at a larger one. The least admitted: 2.25 to 4.5 for χ⁽²⁾ without
  `thg`, 2.5 to 7.0 with a Kerr term without it, 6.25 to 7.0 with it.

  *Re-measured on 2026-12-13*, after the merge of `main`, which raised the default
  envelope oversampling to `ffac` 4. These counts are for a different set of 24 default
  grids, not the 108 above, so the two sets are not comparable grid by grid: 1 mm long;
  the reference wavelength and band 800 nm with 760 to 840, 700 to 900, 350 to 1000 and
  380 to 1200 nm, 1030 nm with 480 to 1100 and 900 to 1200 nm, 600 nm with 380 to
  900 nm, and 1500 nm with 700 to 1700 nm; windows of 100 fs, 300 fs and 1 ps; each
  carrier moved onto the lattice, and the rules checked at a product margin of 0.45. At
  the default oversampling (4), 3 of the 24 were refused for χ⁽²⁾ alone and 15 with the
  Kerr term; with `thg=True` (6), 0 and 3.
- **The skip of decision 7 is nearly unreachable.** It applies if and only if $3l>h$;
  a band that holds a fundamental and its second harmonic has $h/l\ge4.4$. It is
  reachable only when $\omega_{\max}/\omega_{\min}<30/22\approx1.36$, and then saves at
  most a factor of about 2 in `n_to` ($3h-l$ against $2h-l$, which still applies). A
  700 to 900 nm grid at 800 nm reaches it.
- **Decision 3 with decision 10 refuses the route's own defaults** (`peak_power_total`,
  `absorbed_power`, `absorbed_energy` and the boundary monitor); choice 10 resolves it.
- **A collar wide enough by fraction can be too short for a temporal absorber.** On an
  800 nm, 700 to 900 nm, 60 fs grid with `thg=True` the moved grid has 32 coarse samples
  and 3 on each edge of its collar: the collar qualifies (choice 3), but
  `boundaries.absorber` needs at least 4 samples per edge, so the default absorber is
  spectral-only and the run was refused by the absorber refusal, whose remedies (leave
  `absorber` at its default, or pass `solprop.boundaries.absorber(grid)`) do not work on
  such a grid. The driver now asks the boundaries module's own test first and refuses
  the grid, naming a longer time window: a 90 fs window at the same band holds a
  temporal absorber. A larger `collar_fraction` is not named: it is not monotone (0.12
  and 0.15 fail on the grid's spectral collar, 0.2 and 0.3 are admitted), and neither
  is a window a few per cent longer (63 and 66 fs fail the same way; 70, 80, 90 and
  120 fs are admitted).
- **A grid read back from a file could differ from the grid written by one unit in the
  last place in its temporal collar's edge.** Found while checking the requested-grid
  refusal: the shared reader `grid_from_record` formed the edge as half of `n_t dt`,
  where the builders form half of `n_to dt_fine`; on 458 of 17 536 `from_limits` grids
  swept (324 field, 134 envelope) the two differed by an ulp, so the requested-grid
  refusal refused a run rebuilt from such a file. Fixed in the shared reader for every
  route (f720881b): on 11 567 grids every field of the grid read back equals the grid
  written, and a run rebuilt from the file of a grid where the edge rounds resumes and
  equals the unbroken run bit for bit.
- **The refused statistics agree with their field twins too.** `analytic_flux` agrees to
  5.6e-16 and a line's on-axis spectrum to 2.2e-10, so the eleven refusals of choice 9
  are a choice of scope; the nine admitted agree with their twins to 5.7e-16 and with the
  closed forms of lattice tones to 1.4e-15.
- **Twin parity holds at rounding only while little field reaches the temporal
  collar.** The window multiplies the polarisation on two different fine grids: on a
  state that fills the window, the twins' sources differ by up to 5e-4. In V-P1's first
  form the generated light, cut at the band's edges by the projection, rings into the
  collar at 1.6e-5 to 1.6e-4 of the peak over a run, but the window acts on the
  polarisation, which there is of second or third order in the collar's field: the
  window's whole part of the source is 8e-14 to 6.5e-11 of the state over the length,
  below a rounding-level tolerance. Only the strong case, whose light reaches 7.3e-3 of
  the peak in the collar, puts the window's part (6.3e-8 of the state) above it; the two
  grids' parts agree there to 6e-4 of themselves. The parity tolerance's calibrated
  collar term, four times the collar's relative field, would be about 6e-4, and is not
  used.
- **The absorber's form sets the parity of runs the driver admits.** With the default
  absorber, the part of the real field's term that choice 14 leaves out is 7e-6 to 3.3e-3
  of the term, by the pulse's spectrum and its reach into the collar (1.267e-3 for a
  centred pulse and 1.606e-3 in the collar, the values a test pins). Twin runs with the
  in-stage scheme (plane wave, carrier on bin 49, the 400 nm to 1 µm twins, a 10 fs pulse
  at 1100 nm, χ⁽²⁾ and Kerr, the default absorber, 40 fixed steps) then depart by 2.3e-6
  of the peak for a pulse centred in the window whose band-edge spectrum rings into the
  collar, 1.4e-4 with 1.5e-3 of its energy in the collar and 1.3e-3 with most of it
  there; a 10 fs pulse at 700 nm, well inside the band, departs by 6.0e-11. With the
  split scheme, the route's default, the same four depart by 1.2e-5, 1.0e-3, 1.0e-2 and
  2.7e-6: the split factor's coarse sampling (below) adds to the form's difference, and
  the two were not separated. Restoring the coupling would not make them agree exactly
  (choice 14). Through the driver, with the default absorber and scheme (the split
  scheme), 10 fs pulses, 20 µm of crystal in 40 fixed steps and an explicit 800 nm frame,
  on an 800 nm, 400 nm to 1 µm, 100 fs grid and its twin, the laboratory fields rebuilt
  from the two files agree at the launch to 4.9e-15 to 6.5e-15 of the peak, at the end of
  a linear 700 nm run to 8.4e-13, and with χ⁽²⁾ to 2.8e-7 (700 nm), 1.7e-6 (900 nm) and
  1.2e-5 (1100 nm, 2.1e-6 of its energy in the collar), the last equal in a linear run.
  The difference lies in the collars, outside the window's central half, and scales with
  the absorber: with its temporal rates divided by 20 the 700 nm case falls thirteenfold,
  to 2.2e-8.
- **The split scheme's factor is sampled on each grid's coarse samples.** The split
  temporal collar applies $\exp(-\alpha\,dz/2)$ on the coarse time samples, which a field
  grid and its envelope twin sample differently: against a product on a fine grid the
  departure is 9.9e-6 on the field grid and 3.5e-6 on the envelope grid. It is within the
  scheme, not a defect; V-P1's second form runs under it with the pulse clear of the
  collars. Shared code, unchanged.
- **With the Kerr groups skipped, the mask diagnostic's share above the band lacks the
  third harmonic** that the real cube generates: 0.101 of the field grid's total against
  6.2e-4 of the envelope's, on a 700 to 900 nm pair. With the groups forced on, the two
  agree to 1.4e-15. Where $h\ge2l$ the share below the band also lacks the doubly
  conjugated group's part at bins 0 to $h-2l$ (the group spans $-(2h-l)$ to $h-2l$);
  on the report's test band that is 16 bins. The report names both; the in-band shares
  and the warning are unaffected.
- **The shares below and above the band depend on the fine grid's extent.** As the
  pass's docstring says, each grid counts what its own fine window holds, and products
  beyond it fold: on an envelope grid from above the window to below zero frequency,
  where they are not counted, and on a field grid onto other bins. On a field grid
  (`n_to` 2048) and its envelope twin with the least `n_to` of the quadratic rule (872;
  plane wave, 200 µm of crystal, a 40 fs pulse at 1030 nm, χ⁽²⁾), whose states agree to
  1e-12, `mask_shares[1]` (the part above the band over the part on the mask) reads
  0.4329 against 0.2346: the band ends at bin 375, its sum-frequency products reach bin
  750, and the twin's window ends at bin 594. With the twin's `n_to` at 1744 or more
  both read 0.4329, and the on-mask share of the total 0.3634 on both (0.3916 on the
  least twin). Equal shares on twins are what the pass's tests pin. The in-band ratio,
  which the warning reads, does not depend on the folding.
- **The energy the other routes' envelope Kerr response gains with `thg=True`.** What is
  documented: the response forms $\tfrac c4(3|A|^2+e^{2i\omega_0t}A^2)A$ and nothing at
  $e^{-2i\omega_0t}$, so Appendix C.1's doubly conjugated group is left out; Part I
  (§4.10, and *Other numerical choices*) says that the third-harmonic product without
  that group is not conservative, and the primer's Kerr page says that the form leaves
  out the positive-frequency part of that group and that oversampling does not restore
  it. What was measured: on V-K2's two tones the energy sum is −3/4 where the full cubic
  gives 0 (a carrier-resolved oracle agrees with 0); the term that carries the exchange
  is $\tfrac34|A|^2A^*e^{-2i\omega_0t}$, and adding only
  $\tfrac14A^{*2}Ae^{-2i\omega_0t}$ leaves −1/2. In `prop_capillary` runs with Kerr
  only, no loss and the absorber off (100 µm core radius, 5 cm, 1 bar argon, 800 nm, 30
  fs), the envelope grid's energy rose over the run by 4.6e-4, 1.3e-3, 2.0e-3 and 7.8e-3
  at 50, 100, 200 and 400 µJ, against third-harmonic shares of 4.6e-4, 1.3e-3, 2.1e-3
  and 8.0e-3; in a second case (125 µm core radius, 10 cm, 2 bar neon, 10 fs, 300 µJ) by
  7.8e-3 against a share of 8.0e-3. The gain is thus 0.97 to 1.00 of the share. It is
  the same at step tolerances of 1e-6 to 1e-10, on windows of 400 and 800 fs, on three
  bands and on `numpy_ref` and the default backend. A field grid's energy with
  `thg=True` changes by at most 1.2e-10 in these cases, and an envelope grid's with
  `thg=False` by about 1e-9 (8.5e-10 and 9.7e-10 in two runs of the 200 µJ case). At 200
  µJ the envelope grid's photon number rises by 6.75e-4, about a third of the share,
  where a field grid's falls by 1.36e-3. These figures come from the build's measurement
  and an independent check of it. What is not documented: neither the primer, the
  guide's page for the option nor the `KerrResponse` docstring says that the energy then
  rises by about the third harmonic's share (question 21). The crystal route's own
  envelope cubic forms the group and is conservative (V-K2). Decision 11: not changed
  here.
- **The index at the moved reference.** On a moved grid the launch's waist and alignment
  refusals read the crystal's largest index at the moved reference, up to half a bin
  from the requested one. For BBO this shifts the two thresholds by 1.5e-4 relative,
  against their own approximation of about 2 %; no launched amplitude depends on it
  (3e-16 to 5e-16).
- **The pulse-front-delay refusal of `SpatialPulse` judges twin grids about 1.9 %
  apart**: it divides by the top of the grid's frequency axis, which twins do not share.
  Shared code, unchanged.
- **The launch's energy weights.** Before this part, a launch on an envelope axis used
  the field grid's weights, and its energy was wrong by 0.61 to 0.65 of the request. With
  the envelope grid's weights it is right to 4.4e-16 (6.7e-16 over 36 cases on three
  kinds), and the twin launches agree through the state map to 1.5e-15.
- **The sign $(-1)^m$ of the carrier is 1 at even $m$**, so only an odd carrier bin
  tests it, and no Kerr-only test sees it at any $m$, since the Kerr core uses the carrier
  only squared. The run tests use $m$ = 48 and 49, and the Kerr rows rely on the χ⁽²⁾
  cases at odd $m$ for it.
- **V-K2's halves pin the two Kerr groups one each.** With the third-harmonic product
  removed, the total is +3/4 even for a pass that skips both groups: it then forms the
  self group alone, which is conservative. The $\omega$ half is the doubly conjugated
  group's (0 without it), the $3\omega$ half the third harmonic's.
- **The cores leave content at and below zero frequency**, zero frequency included, of
  order one. The projection removes it: the field map is zero outside the active band,
  which lies above zero.
- **The memory bound is further below the peak than on a field grid.** On the plane
  wave and a 64-column line (`n_t` 128, `n_to` 256, four fixed steps), the bound is
  112 768 B and 2 314 240 B, against a run's traced peak of 1 426 502 B and 13.1 MB:
  0.079 and 0.177 of it.
- **A frame at the moved carrier would make a pulse walk** by 0.2 to 1.0 fs per mm in
  the cases measured; with the default frame at the requested carrier, the walk matches
  $L(\langle\beta_1\rangle-\beta_{1,\rm frame})$ to five digits.
- **`collar_fraction=0` still qualifies on 134 of 384 grids**, since rounding up the
  transform size widens the realised window. Choice 3 measures the realised collar.
- **The move covers every grid tried.** On 1260 grids, 65 were on the lattice and came
  back as the same object; 1195 moved, by at most 0.4992 of a bin, and all validate with
  no requested bin lost.
- **The seam's envelope-axis check is stricter than the field grid's.** An envelope
  problem must carry an envelope grid's coarse axis ($n_t$ bins, offsets in FFT order)
  and a crop index equal to those offsets modulo `n_to`, checked in that order (choice
  15). Before it, a field problem relabelled as an envelope one with its crop index
  rewritten to its axis, and a problem whose carrier sat one bin off its axis, were
  admitted; the offsets must be exactly in FFT order, since a range check admits a sorted
  or permuted axis. All 430 envelope problems assembled in a scan pass.
- **The temporal refusal's named `ffac` is sufficient, not least.** On 2630 refused grids
  built without `dt`, each was admitted when rebuilt with the factor named, which was at
  most 1.24 times the least that works without a Kerr term and 1.94 times with one
  (median 1.02 to 1.11); with a Kerr term the cubic precaution and the span bound add
  up. Consistent with sufficiency over the scanned range, not proven for every grid.
- **The transverse safety ramp's rate depends on the time lattice.** The default ramp
  (the transverse absorber on the outer tenth of the transverse wavenumbers, folded into
  the crystal route's linear operator) takes its strength from the medium's wavenumber
  at the time lattice's lowest in-band bin (`band_wavenumbers` in
  `solprop/translate/transverse.py`, `resolve_transverse` there, and
  `safety_ramp_strength` in `solprop/spatial_absorber.py`), so its rate is about
  inversely proportional to that bin's frequency. Two runs on different time lattices
  therefore attenuate the ramp's columns differently, by about $L|\Delta\alpha|/4$ of what
  they hold for content growing along $z$ (the bound is $L|\Delta\alpha|/2$): in V-P1's
  second form, 1319.17 against 1323.27 1/m (0.3 % apart), predicting 5.1e-5 and measured
  4.90e-5 on a 16-sample line, where the ramp covers the Nyquist column alone, which is
  why it first looked like a Nyquist-column effect. With the ramp off, the two routes
  agree on that column to 1.2e-9 of its content. It is shared code, used by every route
  with the transverse absorber, not a defect of either crystal route, and it was not
  changed; it matters only to comparisons across time grids at tolerances below about
  1e-7 (question 19).
- **The kernel's carrier is the conjugate of §4.9's.** Part I writes
  $\boldsymbol{\mathcal E}=\mathbf Ae^{-i\omega_0t}$ in the optics convention; the
  kernel holds $E={\rm Re}(Ac)$ with $c=e^{+i\omega_0t}$, and every carrier factor flips
  sign between the two. The record's recipe states the kernel's sign as
  `carrier_sign` = +1.

*Shared code, observed and unchanged:* the other routes' envelope Kerr response, the
split scheme's sampling of its factor, the transverse ramp's dependence on the time
lattice, and the pulse-front-delay refusal (above).

##### Verification and the validation record

Each row gives its case, reference, result against its tolerance and what it does not
cover. Test values of χ⁽²⁾ and χ⁽³⁾ are model values. "Twin" means a field grid and an
envelope grid on one window and lattice, the envelope's carrier at bin $m$.

| Row | Case | Reference | Result | Not covered |
|---|---|---|---|---|
| V-K2, envelope half, the core (`test_envelope_cubic_pairing_two_tones`) | Tones at bins 20 and 60, the carrier at bin 40, 20 and 47, `n_to` 161 ($3h-l+1$ for the band [20, 60]) and 256 | Appendix C.2: halves +3/4 and −3/4, total 0, and +3/4 with the $\omega$ band's third-harmonic product removed | Each within 64 eps | — |
| V-K2, envelope half, through the pass (`test_v_k2_pairing_through_the_envelope_pass[launch, end]`, medium) | The field run's states of the field-grid V-K2 case (1500 nm and 500 nm, biaxial crystal, χ⁽³⁾ = 1e-20) at the launch and after 100 µm (0.20 and 0.51 of the energy in the $3\omega$ band), mapped onto the envelope twin of its grid (carrier on bin 205, `n_to` 2560 > $3h-l$ = 2480) and evaluated by the envelope pass; the pass alone, so no absorber and no propagation on the envelope grid; the pulses vanish where the window is below one (asserted at 1e-9) | Appendix C.2, and the field pass's halves on the same state, rescaled by $4n_{t,e}n_{to,e}/(n_{t,f}n_{to,f})$ | $\sum\omega\,{\rm Im}(\tilde E^*\cdot\tilde P)=0$ to 2.8e-17 of its magnitude (rounding bound 1.4e-12); with the $\omega$ band's third-harmonic product removed, 3/4 plus the bandwidth term to 2e-16 (bounds 9.2e-12 and 1.6e-11); each half equals the field pass's to 3e-17 to 1e-16 of the magnitudes against 2.8e-12, which resolves a relative error of about 4e-11 in either group's factor; the halves are ±0.7500000 and ±0.7500399, also held within the ratio's triangle bound (4.3e-3 and 7.1e-3), a physical estimate and not a bound derived for them. The halves are what pin the two carrier groups: a pass without both passes the total and the ratio | The map's factor (the sums are of degree zero in the state); the vector structure of $\mathbf G$; the window; propagation on the envelope grid |
| V-K3 (`test_v_k3_doubly_conjugated_products_on_the_mask`, and its two failure tests) | A 10 fs pulse at lattice bin 66 with its second harmonic at bin 132 (half the field, phase 0.7 rad) on the 410 to 2300 nm band (bins 18 to 211, `n_to` 876 > 615), one polarisation, the Kerr term alone (0.18 rad), plane wave, 8 fixed steps over 100 µm; no absorber; the temporal window kept on both grids, with the premise that the two grids' window parts agree within a tenth (at the end 9.5e-9 of the state over the length, agreeing to 2.0e-8 of itself) | The field grid's run, mapped | The doubly conjugated group carries 3.7e-2 of the admitted polarisation at the launch (asserted ≥ 1e-2). The envelope run equals the mapped field run on every active bin to 1.8e-13 of the state, against a rounding budget of 6.3e-10 (with a growth factor of 2.24; the window's term adds 4e-16); without the group the departure is 9.0e-3, with the $\pm2\omega_0$ groups skipped 9.9e-2. Every Kerr-core error tried departs by 7e6 to 1e9 times the tolerance | Any absorber; the carrier's sign (it enters squared); the vector structure of $\mathbf G$ (one branch, $d=0$; the first form of V-P1 carries it); χ⁽²⁾ with the Kerr term; a transverse grid |
| V-P1, first form (`test_v_p1_shared_lattice_*`, seven medium cases and one slow) | A field grid and its envelope twin on one window, lattice and band (800 nm, 400 nm to 1 µm, 100 fs, `ffac` 4.5; carrier on bin 48, 49 or 47), the same pulse launched on each, χ⁽²⁾ and Kerr (χ⁽³⁾ = 1e-21), the in-stage absorber scheme with the spectral absorber only and no temporal absorber, DOPRI5 on 8 or 16 fixed steps: plane wave at even and odd $m$, a line, second-harmonic generation and return under $\lvert\Delta k\rvert L=2\pi$, the Kerr groups formed (two colours) and skipped (700 to 900 nm), a Cartesian grid (slow), all in a constant-index crystal; and a strong case: a normally dispersive one-pole uniaxial crystal (test values of no real material) at type-I phase matching, 10 fs at 800 nm, 40 J/m², 100 µm, 8 steps, plane wave, $m$ = 49. The window kept, with the premise that the two grids' window parts agree within a tenth (measured 1.9e-5 to 6.2e-3, 6e-4 in the strong case) | The field run, mapped, at every plane | The states agree on every active bin to 2.5e-15 to 2.1e-13 of the state against budgets of 5.7e-13 to 1.7e-12, each built from the twins' operator difference read from the tables, a count of 32 roundings per stage and the source's transform count, times the growth; the smallest margin over the planes is 7.6 to 25. The residual is that of the same pairs run without the nonlinear terms. The strong case converts 2.8 % with a Kerr phase of 0.15 rad and agrees to 1.3e-12 against 1.1e-10; there the window's part of the source is 6.3e-8 of the state and acts alike on the two grids to 6e-4 of itself. A relative error of 1e-10 in the envelope source fails every case (by 1.8 to 4.5), 1e-9 by 18 to 45; one of 1e-11 is at the linear floor and passes. Energies within 4.4e-16 | The temporal absorber; the split scheme; the window other than through the strong case and the premise; anything common to both grids (the operator, the frame, the transverse transforms, the field map); `mask_shares[2]`, which is zero on these grids |
| V-P1, second form (`test_v_p1_physical_plane_wave`, `test_v_p1_physical_line`, `test_v_p1_physical_cartesian`, slow, and `test_v_p1_regrid_matches_a_direct_sum`) | A one-pole type I crystal (test values) at its phase-matching angle, χ⁽²⁾ and Kerr, 30 fs at 1030 nm with a chirp over 50 µm, run through `Simulation.from_crystal` on a field grid ($n_t$ 768) and on a qualified envelope grid of another window and lattice ($n_t$ 1152, `ffac` 6.5, its carrier moved by +0.23 bin to the odd bin 117), one frame object, both with the default temporal absorber and the default transverse ramp, on 50 fixed steps of 1 µm (0.76 of the in-stage collar's stability limit); the plane wave and a 16-sample line under both absorber schemes (`split_step`, the driver's default, and in-stage), an 8 × 8 Cartesian grid under `split_step` | The laboratory fields, compared through `regrid` (itself checked against a direct sum to 2.1e-14) on the envelope's band | Departures of the peak against tolerances: plane wave 6.6e-11 against 8.3e-9 (split) and 5.4e-11 against 1.9e-8 (in-stage); line 7.5e-9 against 3.0e-8 and 3.8e-8, margins of 4.0 and 5.1; Cartesian 3.9e-10 against 9.1e-9. Each tolerance is summed from measured terms: rounding, the light at the windows' and the bands' edges (the latter a calibrated 5 %), each run's own collar absorption (read per scheme), and the transverse ramp, whose rate follows each time grid's lowest in-band bin (0.3 % apart here) and so bounds the ramp columns' difference by $L\lvert\Delta\alpha\rvert/2$ of what they hold; on the line the departure lies wholly in the ramp column and the row tests that term at its own size. Conversion 1.13 %, 1.04 % and 1.17 %. A relative error of 1e-5 in the envelope Kerr coefficient fails every case (by 2.3 to 13.7), one of 1e-6 in χ⁽²⁾ every case (2.0 to 10.9); the carrier's sign and the difference-frequency term fail by 1e5 or more; the line catches the target errors by only 2.0 to 3.0 | The temporal absorbers themselves: the pulse stays clear of both collars, and the row passed with the envelope's absorber removed; the Kerr groups at $\pm2\omega_0$ and the third harmonic (off the band here; the first form covers them); the walk-off buckets (no node crosses a collar) |
| Envelope against field runs (`test_crystal_pass_runs_an_envelope_grid`) | Twins on the plane wave ($m$ = 49) and the line ($m$ = 48), no absorber | The field run, mapped | 1.9e-13 and 3.2e-13 to 4.6e-13 against 3.0e-10 and 2.5e-10 | — |
| The absorber in a run (`test_envelope_run_with_a_temporal_absorber_matches_the_field_run`) | Twins with the default temporal absorber, 8 steps | The field run, mapped, with choice 14's coupling term derived | 1.77e-7 against 2.4e-7 (plane wave) | Light far into the collar |
| V-E5 on envelope grids (`test_from_crystal_runs_on_an_envelope_grid`, `test_kerr_runs_on_an_envelope_grid`) | Through the driver, plane wave, 4 and 8 fixed steps of DOPRI5; χ⁽²⁾, and χ⁽²⁾ with the Kerr term and every group formed | Energy conserved; the drift falls faster than third order; the χ⁽²⁾ state against a 32-step run | χ⁽²⁾: drift 3.37e-7 and 2.75e-9 (a fall of 123); with the Kerr term 6.7e-7 and 4.8e-9 (140); asserted a fall of at least 16. The χ⁽²⁾ state's error is 2.0e-7 and 3.9e-9 of the peak (a fall of 52; the reference's own error 8.9e-11) | Lines and Cartesian grids |

Further tests, by kind:

- *The cores.* Against a carrier-resolved real-field oracle, pointwise to 5e-16
  (quadratic) and 7e-16 (cubic); against exact rationals to 3e-16. The temporal rules at
  equality and one above: at equality the in-band error is order one, one above it is at
  rounding.
- *The rules and the seam.* The rules' verdicts equal a brute-force integer comparison
  on 216 grids with two values of χ⁽³⁾, and the seam's verdicts the assembly's on 15 744
  cases; the skip is exact if and only if $3l>h$ (6.7e-16 at $3l-h$ = 1 and 2, 3e-4 to
  3e-2 at 0 and −1).
- *The pass.* The right-hand side on twin grids, 24 cases, 0.8e-16 to 4.3e-14 against a
  bound of 4.1e-12; an independent evaluation through the real field, on three kinds,
  even and odd $m$, χ⁽²⁾, the Kerr term and both, the groups formed and skipped,
  dispersive uniaxial and biaxial crystals, to 1.2e-14 against 2.6e-13 to 5.9e-13. The
  mask diagnostic's in-band shares equal the field twin's.
- *The assembly.* Per bin against the field twin: the operator's phase per metre within
  7.5e-9 rad/m against a derived 4.6e-8 (4.3e-14 of its largest value, in an independent
  comparison), the prefactor within 4e-16, the masks and the walk-off buckets exactly.
- *The launch.* Energies to the request within 6.7e-16 over 36 cases on three kinds; a
  tilted launch against its twin within 1.9e-13.
- *The record and the readers.* A unit tone at offsets $p$ = +3, +4, −5 and −6 is
  stored as $n_t$, and the recipe forms it within 1.8e-14 to 3.0e-14; an independent
  reader written from the file alone rebuilds the real field of twin files within
  9.8e-15 of its peak. Field files are byte-identical to the release's in every dataset
  and attribute; an envelope file's every description was read and found true.
- *The driver.* A run through the driver equals the backend's run of the same problem,
  bit for bit, on the plane wave and the line; an adaptive run ends within rtol of a
  fixed run; a run stopped after two planes and resumed by a simulation built again from
  the requested grid equals the unbroken run bit for bit; a rebuild from the file's grid
  with the default frame is refused at resume, and with the requested frame resumes bit
  for bit. Each refusal comes before any table is built.

Every test group was checked against deliberate errors in a scratch copy, each of which
failed at least one test of its group, with these exceptions: the sign $(-1)^m$ of the
carrier is invisible to the Kerr-only tests (above); neither form of V-P1 sees the order
of the walk-off buckets, which only a node crossing a collar under the split scheme uses
(the assembly's per-bin twin test and the split crossing's own tests catch it); and a
relative error of 1e-11 in the envelope source lies at the linear floor of the twin runs.
Two of the first form's kills come from validation or a crash rather than parity (the
prefactor at $\omega-\omega_0$, and field transforms in the envelope source); the same
error put past the problem's check fails parity by more than 1e7.

*Field-grid runs.* Results did not change while this part was built. Every commit that
changed a source file was checked against 1b866188 on six cases, each at a fixed node
chunk with one thread (χ⁽²⁾ on the plane wave, the line and the Cartesian grid, the Kerr
term on the plane wave and the line, and a written record): the configuration hashes,
the node chunks, the final states, every statistic, and every dataset and attribute of
the record, run-instance items excepted, are identical. Separately, six runs through the
driver written to file (three kinds, each with χ⁽²⁾ alone and with the Kerr term) are
equal to the release's in every dataset, attribute and description, the measured
resources and the output path aside, and the construction report's text on a field grid
is unchanged. A file written by the release's code and stopped after two planes resumes
under this part's code and equals an unbroken run bit for bit.

**Row coverage of §7 after this part.** The rows this part touches; the others are as at
the end of the first part.

| Row | Where validated | Not covered, or the limit |
|---|---|---|
| V-K1 | The first part, on field grids; this part, the Kerr term through the envelope pass against its field twin and against the real field | The $B$-integral run on an envelope grid |
| V-K2 | Phase 0; the first part, on a field grid; this part, the envelope half at the core and through the pass | — |
| V-K3 | This part | A temporal absorber; the vector structure of $\mathbf G$, which V-P1's first form carries |
| V-E5 | Phase 1; the first part, with the Kerr term; this part, on envelope grids through the driver | Lines and Cartesian grids on envelope grids |
| V-P1 | This part, in two forms | The temporal absorber: in neither form does the light reach the collars |

##### Measurements

**Q4: the error of an envelope χ⁽²⁾ run whose carrier is off the lattice.**

*How it was taken.*

- On the reference backend, from frozen copies of this part's code during the build:
  2440 runs in one process, with the assembly's keyword of choice 4. The code changed by
  a refusal text, a docstring and an argument of a function the measurement does not use
  while the runs were taken; the independent check reran 359 of the stored arrays on the
  code before and after that change, and every one was equal bit for bit.
- Each run on a window $T$ is compared with the same run on $2T$, brought onto $T$ by
  periodisation (the even bins of the $2T$ grid; checked against a time-domain sum to
  7.9e-16). $r$ is the periodic envelope's relative amplitude at the wrap, set through
  the pulse's duration. The carrier's offset from the lattice is $\delta$ = 0, 0.1, 0.25
  and 0.5 of a bin; each $r$ at five pulse positions within ±3 fs; collar and absorber
  off and on.
- The raw HDF5 file, with its script, commit and units, and the scripts are kept outside
  the repository. Every number below was recomputed from the raw file by an independent
  check, which also ran 34 cases of its own: the pulse moved at fixed duration, and a
  train of pulses on a window of $T/\delta$, whose carrier is on its lattice, to separate
  the carrier's jump from the window's periodic images.

*Its assumptions.*

- One case: a model crystal with constant indices 1.66 and 1.55, $d_{31}$ = 20 pm/V in
  the Kleinman 4mm form, cut at 0.4 rad (no dispersion, no phase matching); V-P1's
  first form's window and band at $m$ = 49; the plane wave; 20 µm in 8 fixed steps; no Kerr term.
- A Gaussian at about 890 nm, 6 bins below the carrier, of 24.0 to 32.8 fs, with a
  second-harmonic share of 0.75 to 0.87 %.
- The active band has 86 or 87 bins as $\delta$ changes, and the second-harmonic share
  falls by 13 % from $\delta$ = 0 to 0.5: ratios between offsets are not pure carrier
  effects at that level.

*Statements*, as the independent check gives them:

1. **On the lattice, without collar or absorber**, a plane-wave χ(2) envelope run on a
   window T differs from the same run on 2T by 0.064 r² of the state's norm (6.6e-6,
   6.9e-8, 7.7e-10 at r = 1.0e-2, 1.0e-3, 1.1e-4; exponent 2.000), r being the periodic
   envelope's relative amplitude at the wrap for a pulse centred in the window. This is
   the window's periodicity (the pulse with its periodic neighbours), not the lattice:
   it does not change when the pulse is moved by up to 16 fs in a 128 fs window, and
   against a T-periodic reference the run is exact to rounding (1.4–2.0e-16). One case:
   a 24–33 fs Gaussian at about 890 nm in a 20 µm dispersionless model crystal, 0.75–0.87
   % second-harmonic share, 8 fixed steps.
2. **Off the lattice, same configuration**, the carrier's jump adds an error
   proportional to |1 − e^{2πiδ}| (to 2.4 % at δ = 0.1, 0.25, 0.5) and to r^p with
   p = 1.90–1.96, about (0.024–0.043) |1 − e^{2πiδ}| r² of the state's norm for
   r = 1.1e-4 to 1.4e-2 (fine grid of 348 samples). Q4's conjecture of an r² error is
   supported for this case; an exponent slightly below 2 is not excluded.
3. **The size relative to the lattice run depends on where the pulse sits.** For a pulse
   centred to within 3 fs the off-lattice error is 1.07–1.46 (δ = 0.1), 1.28–2.51
   (δ = 0.25) and 1.46–3.29 (δ = 0.5) times the on-lattice error over r = 1.1e-4 to
   1.1e-2. For a pulse 8 fs off centre it is 3.6–12.8 times, and 16 fs off centre
   57–291 times (r target 1e-3): the jump's error follows the larger of the two tails,
   the lattice run's error does not.
4. **Off the lattice the product rules are necessary, not sufficient.** Grids that all
   pass n_to > 2h − l give different answers: fine grids of 192 and 348 samples differ
   by 7.9e-7, 1.8e-6 and 2.6e-6 of the state at r ≈ 1e-2 (δ = 0.1, 0.25, 0.5), and the
   error still changes by 1.4–1.7 % between 696 and 1392 samples. On the lattice the
   same grids agree to 3e-16.
5. **A fold less than one bin past the band edge** was resolved only in a probe with
   the second harmonic at the band's top (r ≈ 1e-3): 1.3e-4 (δ = 0.25) and 3.9e-4
   (δ = 0.5) of the state. A grid with one more bin of margin departs 3.0 and 4.5 times
   less from a well-oversampled grid; the remainder (5.4e-5, 9.9e-5) is the jump's
   leakage, which a margin does not remove. In the main case no fold was resolved.
6. **With [V-P1's first form's] collar (0.1096 T per side) and the default absorber**, the
   difference from the 2T run is the absorbers' own (1.3e-2 to 5.0e-4 of the state for
   r = 1e-2 to 1e-4, exponent 0.72, equal to the linear control to 1e-4 and the same at
   every offset to 0.04 %). The carrier's part was not resolved: the nonlinear residual
   off the lattice is 0.84–1.00 of that on the lattice, which bounds any offset effect
   by 3e-6 (r ≈ 1e-2) to 3e-8 (r ≈ 1e-4) of the state. That bound is not below the
   error measured without the collar, except by a factor under 2 at r ≈ 1e-2.
7. **[choice 4]**: the refusal of off-lattice grids is supported by 2–5 without collar and
   absorber. With them, no penalty of an off-lattice carrier was measured; the refusal
   there rests on the lattice run's exactness, not on a measured error.
8. Not covered: other pulse shapes, the Kerr term (r³ expected, untested), line and
   Cartesian grids, dispersion, phase matching, r below 1e-4 or above 1.4e-2.

*What the build takes from it.* The move onto the lattice stands (decision 1), and so
does the refusal of grids off it; no margin of one bin is added off the lattice
(choice 18). Below $r\approx10^{-4}$ the errors level at 4.8e-11 to 6.1e-10, in a way
that does not follow $r$; the cause is not established.

**The cost and memory of an envelope grid against a field grid.**

*How it was taken.*

- On the reference backend, from a frozen copy of this part's code during the build
  (84a3e2b3), one thread, SciPy's pocketfft for the temporal transforms: the time of one
  evaluation of the crystal pass's right-hand side, the whole of it (the transforms, the
  cores, the window, the projection and the absorber term; ten temporal transforms per
  node on both kinds), on the same state, with the tables built outside the timed call.
  Each repeat in a fresh process; the kinds interleaved in blocks in a rotated order;
  four repeats; the median CPU over wall time 0.999 to 1.000, and no block below 0.987.
- Memory: the traced peak of one node step of the source pass, in reals of that grid's
  own `n_to`, at chunks of 1 to 16 nodes. The tracer does not see the transform
  library's internal buffers, on either kind.
- Twelve cases: the plane wave and a 16-node line, χ⁽²⁾ alone and with the Kerr term,
  and three band ratios $h/l$ of 2.8, 5.5 and 13, set by requesting 400 to 509, 1000 and
  2364 nm. The field grid is the same 4320-sample grid in all twelve cases; only the
  band's low edge, and with it the envelope grid, changes. The envelope grid is the
  field grid's twin with the least admitted `n_to`; the twins' right-hand sides agree
  to rounding on the active bins.
- The raw HDF5 file, its scripts and the write-up are kept outside the repository. An
  independent check recomputed every number from the raw file, timed two cells with its
  own script (agreeing to within 0.03), and added a narrow band of its own (three
  repeats, raw file kept).

*Statements*, as the independent check gives them:

1. "On the crystal route's reference backend (numpy_ref, one thread, scipy 1.18.1
   pocketfft, one Apple-silicon laptop under shared load), one RHS evaluation on the
   least-n_to envelope twin of a field grid was measured against the field grid with the
   same window and active bins. With λ_min = 400 nm and a 1 ps request the field grid is
   the same 4320-sample grid throughout, and the band ratio h/l of the active band was
   changed by moving its low edge. The envelope cost: with χ(2) alone, 0.96–0.98 of the
   field's at h/l = 2.8, 1.08–1.10 at 5.5 and 1.14–1.15 at 13; with the Kerr term, 1.05,
   1.56–1.65 and 1.79–1.83. Reproducibility is about ±0.03."
2. "The step with the Kerr term between h/l = 2.8 and 5.5 comes from the envelope's ±2ω0
   groups. They are skipped while 3l > h, which keeps the envelope's n_to above 2h − l.
   Above that it must exceed 3h − l, and the cubic core forms the harmonic groups."
3. "The envelope's extra cost is in its contraction cores, not its transforms. At
   h/l = 5.5 with Kerr, the ten complex transforms per node at n_to = 3072 cost about the
   same as the field's ten real transforms at 4320, while the envelope's quadratic and
   cubic cores cost 3.7 and 5.6 times the field's. A transform-count estimate (about
   1.4) therefore under-predicts the measured 1.56–1.65."
4. "The choice among admissible sizes moves the ratio by up to 0.3 on a 16-node line.
   Coarse axes of 1024 bins are slow there because NumPy's transverse transforms over the
   node axes cost 1.4 times more per bin at that size. A ratio quoted without the grid
   sizes is good to about ±15 %."
5. "Both grid kinds' active band runs from ω_min/2 to 1.1 ω_max, so its h/l is at least
   2.2 whatever is requested. For a 760–840 nm request (h/l = 2.42) with a 1 ps window,
   the smallest admissible envelope grid costs 0.6–0.9 per RHS of the least-n_to field
   grid. Against an admitted field grid with a cropped coarse axis it costs 0.88–1.12
   with the carrier at the active band's centre, and 1.19–1.28 with an 800 nm carrier
   (plane wave and 16-node line)."
6. "The traced peak per node of the source pass's node step was 12.0–12.06 n_to reals on
   field grids (bound 15) and 29.6–34.1 on envelope grids (bound 36), at chunks of 1–16
   nodes. In bytes per node, the envelope grids of these cases used 1.1–2.0 times the
   field grid's. On a one-node plane wave the whole envelope RHS peaks at 36.4–38.2 n_to
   reals, because column-sized buffers that the ledger counts in other rows dominate
   there."

Statement 5 is the independent check's own measurement, of a 10 % band at 800 nm, whose
active band, running down to $\omega_{\min}/2$, has $h/l$ = 2.42; there the Kerr term's
carrier groups are skipped, so its envelope grids are the χ⁽²⁾ ones. These hold for this
backend, this machine and these grids only: not for the native backends, other
transform libraries or several threads; not per step or per run, since the step counts
of the two kinds were not measured; and not as a law in $h/l$, of which three values
were run with one field grid.

*What the build takes from it.* On this backend, for the narrow band measured
(statement 5), an envelope grid costs 0.6 to 0.9 per evaluation of the field grid with
the least `n_to`, but against an admitted field grid with a cropped coarse axis it is at
best about 10 % cheaper (0.88 to 1.12) with the carrier at the active band's centre, and
dearer (1.19 to 1.28) with an 800 nm carrier; at the wider bands of statement 1 it is
dearer with the Kerr term (question 20). Nothing was changed for it.

**Not covered by the measurements.** The carrier's error with the collar and the
absorber on; the Kerr term's $r^3$ case; other pulse shapes; dispersion and phase
matching; lines and Cartesian grids. For the cost: step counts, the memory of a whole
run, Cartesian grids, and the narrow band's memory.

##### Proposed corrections to Part I

Each gives the section, the present text where there is one, the proposed text and the
evidence. On 2026-12-13 these items were applied to Part I, with the wording amended
where a re-check against the code with `main` merged required it (items 3, 6 and 9);
the items below are kept as first recorded.

1. **§4.10, the carrier groups.** *Present:* "Unlike the existing envelope Kerr response,
   the crystal route therefore has no third-harmonic switch. It always evaluates the
   positive-frequency part of the full real cubic, on field grids and on envelope grids."
   *Proposed:* "… It evaluates the positive-frequency part of the full real cubic, on
   field grids and on envelope grids. On an envelope grid whose band spans less than a
   factor of 3 ($3l>h$ in absolute bins), the third-harmonic group and the doubly
   conjugated group lie wholly off the band and are skipped together; the construction
   report names each, and says that the mask diagnostic's share above the band then
   lacks the third harmonic." *Evidence:* decision 7; *Findings*, the skip;
   `test_report_names_skipped_terms`.
2. **§4.8, the frame on envelope grids.** *Present:* "The frame that solprop uses with
   third-harmonic generation already subtracts only $\beta_1\omega$. The crystal route
   uses that frame on field grids and on envelope grids. The choice is declared as 'this
   run mixes carriers', and is not borrowed from a flag named for third harmonics."
   *Proposed:* "The crystal route's operator subtracts $\beta_1\omega$ from every
   $k_z$, with no $\beta_0$, at each sample's absolute frequency, on field grids and on
   envelope grids alike (§6.4). It does not use the frame object of the other routes."
   *Evidence:* decision 9; the per-bin assembly test (`8b04ce66`).
3. **§4.9, the carrier lattice.** *Present:* "Construction moves $\omega_0$ to the
   nearest commensurate value there, and refuses an envelope grid without a collar
   (§5.5)." *Proposed:* "Construction moves $\omega_0$ to the nearest lattice bin, by at
   most half a bin (a tie to the even bin), and builds the run on the moved grid; the
   report prints the requested and used carrier and the shift, and the file stores
   them. The default frame and the launch stay at the requested carrier. An envelope
   grid needs a temporal collar of at least 0.1 of the window on each side, the Phase 0
   case's, and a temporal absorber." Also, in the paragraph on the jump: "Phase 2
   measured the $r^2$ case (Part II, *Envelope grids*, *Measurements*); the $r^3$ case
   is not measured." *Evidence:* decisions 2 and 3, choice 3; *Measurements*.
4. **§4.9 and §6.7, the temporal rules on an envelope grid.** *Proposed addition:* "The
   fine envelope grid holds absolute bins modulo $n_{to}$. With $l$ and $h$ the active
   band's lowest and highest bins in units of $\delta\omega$, the products stay off the
   band if and only if $n_{to}>2h-l$ (χ⁽²⁾) and, with the Kerr term's carrier groups
   formed, $n_{to}>3h-l$. The quadratic rule applies whatever the tensor. Off the
   lattice the band's ends are not bins and the rules are necessary, not sufficient."
   *Evidence:* decision 6, choice 17; *Measurements*, statement 4.
5. **§6.5, the absorbers on an envelope grid.** *Proposed addition:* "On an envelope grid
   the temporal rate multiplies each branch's envelope on the fine time grid. The real
   field's term would also couple, through the rate's content near $2\omega_0$, the
   field's negative frequencies into the band; the envelope term leaves that out, and
   both are passive." *Evidence:* choice 14; *Findings*.
6. **§5.5 and §6.5, what an envelope run admits.** *Proposed addition:* "On an envelope
   grid the route forms nine statistics (`energy`, `branch_energy`, `energy_window`,
   `spectral_flux`, `beam_spectrum`, `branch_spectrum`, `region_spectrum`,
   `mask_shares`, `product_margin_share`) and refuses the other eleven by name; its
   default statistics are the first two and the last two; no boundary monitor runs, and
   a boundary check other than the default is refused." *Evidence:* decision 10, choices
   9 and 10.
7. **§5.6, the record.** *Proposed addition:* "An envelope run's record holds the group
   `carrier`: the requested and used reference wavelengths, the shift (rad/s, used less
   requested) and the bin; it is not part of the configuration hash, which holds the
   moved grid and the frame as requested. Its synthesis recipe sums the envelope with the
   carrier, `carrier_sign` = +1. A run rebuilt from its file states its frame."
   *Evidence:* choices 11 and 13.
8. **§6.8, memory.** *Proposed addition:* "On an envelope grid every fine signal of the
   pass is complex: 36 `n_to` reals per node. The construction check adds one node and
   the carrier." *Evidence:* choice 6; *Findings*, the memory bound.
9. **§7, V-P1.** *Proposed addition:* "In two forms. The first: a field grid and an
   envelope grid on one window and lattice, the same launch realised on each, fixed
   steps, held to a count of roundings; without the temporal absorber, whose envelope
   form departs from the field's. The second: through the driver, with each grid's own
   window and lattice and the default absorbers under both absorber schemes, compared
   through regridding and held to a sum of measured terms, among them the transverse
   ramp's difference between time lattices. Neither tests the temporal absorber."
   *Evidence:* decision 4, choice 19; *Verification*.
10. **Q4.** *Proposed addition:* "Measured for χ⁽²⁾ in one case (Part II, *Envelope
    grids*, *Measurements*): off the lattice, without collar or absorber, the carrier's
    jump adds about $(0.024\text{–}0.043)\,|1-e^{2\pi i\delta}|\,r^2$ of the state; with
    the collar and absorber its part is not resolved. The Kerr term's $r^3$ case is not
    measured." *Evidence:* *Measurements*.

##### What later parts inherit

*Phase 3.*

- The native backend on the crystal route on envelope grids: `CrystalTables.carrier` and
  `kerr_harmonics`, the envelope cores, the absorber term and the mask weights by kind,
  and the axis and crop checks of the seam.
- V-P2 on envelope grids.

*For the maintainers*, beside the questions below:

- an issue for the other routes' envelope Kerr response with `thg=True` asking that the
  guide and the `KerrResponse` docstring state its energy gain (*Findings*, question
  21), with its minimal example;
- the eleven statistics refused on envelope grids, the boundary monitor, and
  `absorbed_energy`;
- an entry point that rebuilds a run from its record, with its frame;
- a named way for `EnvelopeGrid.from_limits` to ask for the Kerr term's oversampling;
- the transverse safety ramp's dependence on the time lattice, shared with every route
  that uses the transverse absorber (question 19);
- what the route's envelope path is for, given its measured cost (question 20);
- the carrier's error with the collar and absorber on, and the $r^3$ case of Q4.

##### Not done and not covered

- **Not covered by this part:**
  - the $B$-integral run (V-K1) on an envelope grid;
  - V-E5 on envelope lines and Cartesian grids;
  - an envelope run with light far into the temporal collar, against its field twin,
    in either absorber scheme: in both forms of V-P1 the light stays clear of the
    collars;
  - the split scheme's walk-off buckets against a field twin;
  - the carrier's error with the collar and absorber on, and the Kerr term's $r^3$ case;
  - backends other than the reference backend;
  - a real crystal's d tensor.
- **Not run:** the slow lane as a whole, `poe check`, the native backends, Linux and
  Windows.
- **Not done:** a spectral collar too narrow for its grid reaches the user of
  `from_crystal` as a `GridError` raised in the shared boundary code, naming no
  parameter; that code is shared with every route and was not changed.

##### Questions for the SEP's authors and the maintainers

The first ten were decided for this build by the SEP's author group or by its choices
(each names which). The maintainers' confirmation is still to come.

1. **§4.8's frame wording** against the operator's frame ($\beta_1\omega$, no
   $\beta_0$): the code is kept (decision 9). Should the text change (*Proposed
   corrections*, item 2)?
2. **§4.10's "always evaluates"** against decision 7's skip when $3l>h$, which a band
   holding a fundamental and its second harmonic cannot reach: keep the skip, or drop it?
3. **The qualification threshold** (choice 3): its own constant at Phase 0's measured
   0.1 $T$ (done), follow the grid's default collar fraction, or admit any positive
   collar?
4. **The statistics** (choice 9): is `product_margin_share` an energy statistic in
   decision 10's sense? `absorbed_energy` is refused although the temporal absorber is
   required: accept until it is measured?
5. **The defaults** (choice 10): reduced defaults on envelope grids (done), or refuse a
   default construction? There is no precedent on the crystal route.
6. **The mask diagnostic's below and above** (choice 7): report them with the caveat
   (done), or report only the in-band pair?
7. **Kerr on an envelope grid needs `ffac` up to about 7** for the grids scanned,
   against the oversampling of 6 that `thg=True` gives. Should `EnvelopeGrid.from_limits`
   gain a named way to ask for it?
8. **A rebuild from a file** (choice 13): should the default frame read the record's
   requested carrier, which needs an entry point that takes a record, or should a
   rebuild state its frame (done, enforced by the configuration hash at resume)?
9. **V-P1's back-conversion** (§11): a mismatched cascade over one coherence period
   (done), or a phase-matched run past the second harmonic's maximum? In the first form
   the cascade's harmonic share is 1.7e-4; its strong case, phase-matched, converts
   2.8 %.
10. **The incommensurate grid's rules:** should the SEP state them as necessary but not
    sufficient off the lattice (*Measurements*, statement 4)?

Raised by the build:

11. **The absorber's form on envelope grids** (choice 14). §6.5's form leaves out the
    conjugate coupling; with the default absorber that is 7e-6 to 3.3e-3 of the term,
    and it limits parity with a field twin to 1e-6 to 1e-3 with the in-stage scheme, and
    1e-5 to 1e-2 with the split scheme, the route's default, once light reaches the
    collar. Options: keep §6.5's form (done); add the coupling, which still does not make
    parity exact (8.7e-10 to 7.2e-7); or state parity only for light clear of the
    collar.
12. **The split scheme's factor on coarse samples** (*Findings*). Field and envelope
    grids sample $\exp(-\alpha\,dz/2)$ differently (9.9e-6 and 3.5e-6 against a fine
    product). Options: accept it as the scheme's discretisation (done), or apply the
    factor on the fine grid.
13. **The strict temporal rules refuse most default grids** (*Findings*: 87 of 108
    without `thg`, 15 of 108 with it under the Kerr term; re-measured on 2026-12-13,
    after the merge of `main` raised the default envelope oversampling to 4, on a
    different set of 24 default grids defined in *Findings*: 3 refused for χ⁽²⁾ alone
    and 15 with the Kerr term at the default, 0 and 3 with `thg=True`). Options: keep the rules and
    the named `ffac` (done); raise `from_limits`'s default for crystal runs; or relax the
    rules where a product's alias would land off the mask.
14. **The eleven refused statistics** agree with their field twins (`analytic_flux` to
    5.6e-16, a line's on-axis spectrum to 2.2e-10). Options: keep the refusals until each
    is qualified (done), or admit them now.
15. **Off the lattice the product rules are necessary, not sufficient**: grids that pass
    them differ by 7.9e-7 to 2.6e-6 of the state at $r\approx10^{-2}$. Only the
    measurement's keyword reaches such a grid. Should the keyword stay public?
16. **The pulse-front-delay refusal** of `SpatialPulse` judges twin grids about 1.9 %
    apart, since it divides by the top of the frequency axis. Should it read a quantity
    both grids share?
17. **The launch reads the crystal's index at the moved reference** for its waist and
    alignment refusals, half a bin at most from the requested one (1.5e-4 relative for
    BBO). Options: accept it (done), or read it at the requested carrier.
18. **The memory bound** is 0.079 and 0.177 of the run's traced peak on envelope grids,
    further below it than on field grids. Should the check bound the run's peak too (the
    first part's question 16)?
19. **The transverse safety ramp's rate follows the time lattice** (*Findings*): it is set
    from the wavenumber at the lattice's lowest in-band bin, so runs of one problem on
    different time grids attenuate the ramp's columns differently, by about
    $L|\Delta\alpha|/4$ of their content (5.1e-5 predicted, 4.90e-5 measured in V-P1's
    second form). The code is shared by every route with the transverse absorber and was
    not changed. Options: leave it (done); or set the rate from a wavenumber that does
    not depend on the lattice, such as the requested band's red edge, which would move
    every pinned ramp rate in the transverse absorber's tests and records.
20. **What is the route's envelope path for?** On this backend an envelope grid is at
    best about 10 % cheaper per evaluation than a field grid with a cropped coarse axis,
    and only for a narrow band with a centred carrier (*Measurements*: for a 760 to
    840 nm request, 0.6 to 0.9 of the field grid with the least `n_to`, 0.88 to 1.12 of
    an admitted field grid with a cropped coarse axis with the carrier at the active
    band's centre, and 1.19 to 1.28 with an 800 nm carrier; for wide bands 1.05 to 1.83
    with the Kerr term), and the
    envelope cores cost 2 to 6 times the field's per sample. The envelope grid's
    requirements (the collar, the absorber, the temporal rules) and its refusals are its
    other costs. Step counts, native backends and memory per run were not measured.
21. **The energy consequence of the other routes' envelope Kerr form** (*Findings*,
    decision 11). That the form with `thg=True` leaves out the doubly conjugated group is
    documented (§4.10, the primer's Kerr page); that a run's energy then rises by about
    the third harmonic's share (0.97 to 1.00 of it in the cases measured) is stated
    neither in the guide's page for the option nor in the `KerrResponse` docstring.
    Should it be, and is a change to the form, outside this SEP, wanted?

#### Merge of main (2026-12-13)

`main` was merged into the implementation branch. What it changed for the route:

- The split collar's walk-off reads `M` through SEP 55's per-channel `active` band of
  `walk_off_buckets`, `active_mask[None, :] & admitted`; the `admitted` keyword is gone.
- `collar_fraction=0` now makes an envelope grid's time window periodic, with no temporal
  collar; `collar_qualifies` returns false for it and the refusal names the window
  periodic. Envelope grids oversample by default (`ffac` 4), which can satisfy the
  quadratic rule without `thg=True`.
- The settings `nonlinear_aperture` and `index_planes` (SEP 57) are not taken by the
  route and are refused away from their defaults; the statistic `edge_energy` (SEP 55)
  is refused with its own reason. A crystal medium cannot carry SEP 57's transverse
  index profile.
- `Simulation.from_crystal` is bound from `driver/routes/crystal.py` (`from_crystal`,
  formerly `from_crystal_body`), as `crystal_report` is.

### Phase 3 report

Phase 3 brings the route to `solprop-native`, for the CPU build and the device builds, on
field grids (§11). It is built in parts. Each part leaves the tree passing, refuses by
name what it does not yet build, and is compared with `numpy_ref` through the parity
catalogue. This report holds the first three parts, *The native stage on field grids
(CPU)*, *The native absorbers on field grids (CPU)* and *The native statistics, monitor
and account on field grids (CPU)*.

**Phase 3 is not complete.** Still to come, and refused by name until then:

- the time-domain statistics (`peak_power`, `peak_power_window`, `peak_power_total`),
  the real-space ones (`peak_intensity`, `on_axis_intensity`, `on_axis_spectrum`,
  `fwhm_r`, `beam_radius`), `mask_shares` and with it a mask-share warning level;
- a native run with the route's default statistics, and a backend chosen by default
  (`backend="auto"`), which the entry point refuses as unnamed;
- a resume on native of a run that keeps the absorbed-energy account, and the account
  at an interpolated plane;
- dense output and the phase-plane lattice;
- the low-storage march;
- the weighted error controller (`PIController(weights=...)`), which `numpy_ref` runs;
- the memory check at construction for native and device memory (Q8);
- the device qualification run that lifts a device build's refusal (§6.9).

Envelope grids on native are deferred beyond this proposal (§11).

#### The native stage on field grids (CPU)

This part was drafted by Opus 5.5 (AI) from the commits, the tests, the records of
their runs and their independent checks. Every number is as reported when its
test was written or last changed, unless it says otherwise. Where an independent run
measured a number again, both are given. It is for the author and the maintainers to
check. Section numbers (§) and row identifiers are those of Part I as accepted on
2026-12-13.

##### Scope

- The crystal route's Runge–Kutta stage on the native CPU build, on the plane wave, the
  line and the Cartesian grid, with the χ⁽²⁾ contraction and the isotropic Kerr term.
  This covers the native problem group and its checks, the node pass, the stage, the
  lowering, and the backend's admission of the route with its refusals.
- The four comparisons of §6.9 that need no statistic: one linear application, one
  nonlinear evaluation, one step and eight steps. That is V-P2 on the CPU build, without
  its statistics and its short run.
- Device code written to the native device rules, compiled for CUDA, and run as a parity
  comparison on one device for 20 rows (*Verification*). A device build still refuses
  the route.
- Not in this part: absorbers, statistics, the monitor, dense output, the low-storage
  march, the driver's admission, the memory check, benchmarks and the device
  qualification (above).
- Implemented on 2026-12-13 by Opus 5.5 (AI) for Chris Brahms, the contributor revising
  this SEP.
- Commits after f58c601b (the last commit of Part I's Phase 3 wording before the build):
  - the split of native's free-space predicate: 247d7ced, 62866d94;
  - the parity rows and their reference-side checks: d39da56d, 318ec2c0;
  - the problem group, its lowering and its checks: 9e598293, 7e6b0abb, a8ed2c27,
    4bb340b0, 201d6115;
  - the node pass: eca04a99, 1f782b80, 4bcb5207, 063b92af;
  - the stage and the backend's admission: 391bc89c, 204ae4ea, a8c4a9c1, 59765857,
    70575792, 634dddbd, 32ed955c;
  - the rows in the catalogue and the device test: 7a5d1146, 4636959a, 0aa32b50,
    09e36b47, ad37f7c4;
  - in the same range but not part of this work: two test fixes of earlier code
    (f0351902, d372c9e9), and the SEP's corrections from its acceptance (f39f0ff5,
    a76cd442, 05483b0f, 8ff11b90, 1bc57369, with their merges);
  - then this record.
- Changed by this part across f58c601b..ad37f7c4 (`git diff --stat`, the two test fixes
  left out): 42 files under `native/` and `tests/`, +5908 and −169 lines. Nothing under
  `src/` changed. *Measurements* counts the lines by kind.

##### Delivered

- **The predicate split.** `Problem::separable_geometry()` is replaced by two predicates
  in `native/include/solprop_native/problem/problem.hpp`:
  - `has_transverse_grid()` (`spatial.n_x != 0`): the transverse FFT grid, its chunked
    buffers, scratch and plans;
  - `has_separable_operator()`: a transverse grid with the separable coefficients, read
    from `spatial.k_squared`.

  Each of the old predicate's 69 call sites was assigned to one or both, at host level
  only. On every existing route the two predicates are equal. A crystal problem has the
  grid without the operator (contract item C6).
- **The problem group.** `Problem::Crystal` (`problem.hpp`), bound as
  `_core.Problem.Crystal` with the stubs regenerated. Its fields:
  - `enabled`;
  - `epsilon0` (F/m) and `chi3` (m²/V²);
  - `field_map`, `(n_modes, 3, 2, n_omega)`;
  - `phi`, the dense operator $D$, `(n_modes, 2, n_omega)`, in 1/m;
  - `prefactor`, `(n_omega)`, one row over frequency;
  - `admitted`, `(n_modes, n_omega)`;
  - `d_lab`, `(3, 6)`, in m/V, with columns xx, yy, zz, yz, xz, xy;
  - `column_weight`, `(n_modes)`;
  - `node_rate`, `(n_nodes)`, in 1/m.

  The group declares its extents, and `Problem::validate()` holds each recorded shape to
  them, so a transposed `field_map` or `d_lab` of the right size is refused.
- **The checks.** `require_crystal` and `require_crystal_features`
  (`native/src/general/checks.cpp`) run first in `require_general_problem`. They work as
  an allow-list.
  - Every feature this part does not run is refused by name, with its field and value.
    These are the Kerr, plasma, Raman, dispersive, general, flow and profile groups, the
    flux closure, the modified noise, the weighted controller, the low-storage march, the
    node collar, and the in-stage and split-step absorbers. Any array of a disabled
    group is refused too.
  - They hold the layout: two state slots, one transform slot, `n_modes = n_nodes =
    n_x n_y`, no separable or modal data, one empty fixed term and no z table.
  - They hold every array at its extent and finite, and `omega_window` all ones.
  - They hold the prefactor zero off the active band, `field_map` exactly zero where
    `admitted` is false, and `admitted` false off the band.
- **The node pass.** `CrystalSource`, in `native/include/solprop_native/response/crystal.hpp`
  and `native/src/response/crystal.cpp`, with the named functors `CrystalSynthesis`,
  `CrystalProjection`, `QuadraticContraction`, `CubicContraction` and
  `CrystalContraction<Cubic>`.
  - Per node chunk it packs the coarse spectra into the fine grid at `1/n_t`, applies a
    real inverse transform, and contracts in place. The cubic term runs only in the
    `Cubic` instantiation, chosen at construction when `chi3 != 0.0`. It then applies the
    fine time window, a real forward transform and the crop.
  - Around the chunks runs the transverse pair, skipped for one node.
  - The scratch is three padded component volumes `(n_omega, n_y, n_x)`, with x fastest.
  - The pass applies exactly two scale factors: `1/(n_x n_y)` on the stage input, before
    the unnormalised backward transverse transform, and `1/n_t` at the pack. It applies
    nothing on the way back.
  - `require_crystal_source` refuses what the pass cannot run, among others an odd
    `n_to`, a crop that is not the identity, and a chunk above the node count.
- **The stage.** `native/src/general/trial_crystal.inc`, on `GeneralWorkspace`:
  - `crystal_stage_input` forms $e^{\delta_iD}(u+dz\sum_ja_{ij}k_j)$ for both branches,
    and stores the three components through the field map at `1/(n_x n_y)`. The last
    stage also writes the step's whole propagator $e^{\delta D}$.
  - `CrystalSource::evaluate` runs the pass.
  - `crystal_finish` writes $e^{-\delta_iD}\,P(\omega)\,W(\omega)\sum_kF_{kj}\tilde P_k$
    on the mask, and exactly zero off it.
  - `evaluate_crystal_stage` is dispatched from `evaluate_stage_source`
    (`trial_stage.inc`), after the separable branch and before the modal stage.
  - The exponentials are formed again at each stage from $D$, which is held once.
  - The first-same-as-last stage is recycled, so a DOPRI5 or Tsit5 step evaluates the
    pass six times (§6.8).
  - The state is masked by `admitted` at load and after an accepted step, through
    `column_mask()`.
- **Allocation and ledger** (`native/src/general/setup.cpp`).
  - `allocate_crystal` and `upload_crystal` are new.
  - On the route, these are not allocated: the separable coefficients, the free route's
    transverse plans, the workspace's temporal rows and its statistics rows.
  - The node pass is planned inside the workspace's FFT planning scope and its
    device-growth window.
  - Ledger rows: `crystal_scratch`, `crystal_node_buffers` and `crystal_tables` (the
    pass's), and `crystal_operator` and `crystal_prefactor` (the workspace's). Each is
    zero on every other route.
- **Native refusals beyond the checks.** Each names the feature on a crystal problem, so
  that a caller below the Python adapter meets a named refusal and never reaches
  free-space or modal arithmetic. They cover:
  - the setup records: z slots and table, flow guard, dense weights, Adams, low storage
    and occupancy;
  - a run's or a probe's start with a lattice, dense planes, a monitor or edge, or
    statistics (`Workspace::refuse_crystal_run`);
  - the Adams march, a Runge–Kutta march's dense extension and the low-storage march, at
    their entries;
  - eight statistics and monitor entries of the state.
- **The lowering** (`native/src/solprop_native/_lowering.py`).
  - `_lower_crystal` fills the group from the tables. $D$ comes from
    `linear.phi_constant`, and the prefactor from the one row of
    `responses.prefactor_constant`. A prefactor that is not finite, or whose rows differ,
    is refused.
  - The plane wave lowers as a 1 × 1 grid.
  - A node chunk given by the caller is clamped to the node count.
  - `crystal_refusal(problem, request)` names an envelope grid, a multistep march, dense
    output, a lattice, a monitor and any statistic. The lowering and the session
    (`session.py`) call it first.
- **The backend** (`native/src/solprop_native/backend.py`).
  - `_refuse_unsupported` admits `CrystalRoute`.
  - `_refuse_crystal_route` refuses, in the user's terms: an envelope grid; a device
    build (unless the private `_CRYSTAL_ON_DEVICE` is set, as the device test sets it);
    `Multistep`; `LowStorageRungeKutta`; `PIController(weights=...)`; a
    `TemporalAbsorber`; a `SpatialAbsorber`'s collar; and a split crossing.
  - The session drops the power conversion of an export on every crystal route, the
    plane wave included, as the reference does (equal-flux amplitudes, §4.4).
- **Tests.**
  - GoogleTest: `native/tests/native/test_crystal.cpp` (the node pass) and
    `native/tests/native/test_crystal_checks.cpp` (the checks).
  - `tests/backends/test_native_crystal_seam.py` covers the lowering and every refusal.
    `tests/backends/test_native_crystal_stage.py` covers the stage against the
    reference, the mask, the ledger and the refusals. `tests/backends/test_native_crystal_gpu.py`
    is in the `gpu` lane.
  - `tests/backends/crystal_rows.py` holds the V-P2 rows, registered in
    `tests/capability_routes.py`. `tests/backends/test_crystal_rows_reference.py` checks
    their premises on the reference. The fixtures in `tests/backends/crystal_cases.py`
    gain a builder of variants, with the defaults unchanged.
  - Elsewhere: one test in `native/tests/test_workspace.py` (the group's declared
    extents), and the native-backend cases of `tests/backends/test_crystal_refusals.py` now expect the
    stage to run.
- **Documentation.** `docs/dev/kernel-contract.md` and `docs/dev/backends.md`. No release
  note: nothing a user can reach changes while `Simulation.from_crystal` refuses native.

##### Decisions and choices

*Decided by Chris Brahms, the contributor revising this SEP, on 2026-12-13, before the
build.* Those that Part I records (§6.9, §11) are not repeated.

1. **The split of the free-space predicate.** It is a refactor of its own that leaves
   every other route bit-identical, in place of crystal guards at each site. Cost: 69
   sites assigned one by one, and edited conditions in files that every free-space route
   uses.
2. **The plane wave is a 1 × 1 free geometry** on native, with the transverse transforms
   skipped for one node. The alternative was the modal layout, which would give the route
   two code paths.
3. **$D$ is stored once, at 32 B per sample, and $e^{\pm\delta D}$ is recomputed at each
   stage**, on the host and on a device (contract item C4). Tabulation waits for the
   low-storage march. Cost: about 10 % of a step on the Cartesian fixture
   (*Measurements*).
4. **Absorbers are refused by name in this part.** The in-stage term and the split step
   come together later. The split goes through the transverse pair at each node, never
   through the free route's stored-column shortcut.
5. **Statistics are all native**, built in two later parts. The driver's refusal of
   native is lifted with the first of them, for named statistics.
6. **The prefactor is lowered as one vector over frequency**, and the lowering refuses a
   `prefactor_constant` whose rows differ. The alternative was a dense prefactor, 32 B per
   sample more.
7. **The node chunk is the reference's plan** (`crystal_node_bytes`) on both backends,
   until the benchmarks. Native holds 0.40 of the reference's bytes per node
   (*Measurements*), so on native the chunk is conservative.
8. **The device track.** The device code is written and compiled with each part, and the
   part's rows are run on a device. A device build refuses the route until the
   qualification run is recorded here. The device test lifts the refusal through a
   private module constant (`_CRYSTAL_ON_DEVICE`), not an environment variable.

*Choices of the build*, each with its reason and its cost if wrong.

1. **A spectral-only absorber is admitted.** Its rate is folded into $D$ as
   $-\text{rate}/2$. It builds no temporal absorber, no collar and no split crossing, so
   the stage sees only a $D$ with ${\rm Re}\,D\neq0$, which §6.4's dense operator carries.
   The refusal covers the node collar, the in-stage temporal absorber and the split step.
   Cost if wrong: one parity row moves to the absorbers' part.
2. **The weighted error controller is refused on native** in the user's terms
   (`PIController(weights=...)`): "solprop-native does not yet build it for this route;
   numpy_ref runs it". The native check (`stepper.weighted_controller`) stays behind it.
   Cost: a crystal run with weighted control needs `numpy_ref` until a later part builds
   it. Part I does not list this as a limit of native (*Proposed corrections to Part I*).
3. **A run's features are refused twice**: in the lowering and the session, and again
   natively, at the setup records, the run's and probe's start and the state's entries.
   Reason: the private test seams bypass the Python refusals, and a crystal problem that
   reached a statistics kernel would read unallocated separable buffers. Cost: eight
   one-line guards in shared statistics and monitor entries, each tested.
4. **The checks are an allow-list.** They also refuse by name every array of a disabled
   group (plasma, Raman) and an elided low-storage stage register. Cost: a feature added
   to another route later must be named here to be refused on this route. Until then
   the allow-list refuses it only if it sets a field the checks read.
5. **Workspace buffers the route does not use are not allocated.** There are no
   workspace temporal rows and no statistics rows (host-level branches in `allocate`),
   so the plans of the dropped buffers are not made. Cost: the statistics rows come back
   with the statistics.
6. **The contraction is not compiled as strict code.** The strict list protects the
   marches' decision arithmetic. Response kernels contract, and are held to rounding
   budgets; the parity bound allows $\gamma_{40}$ for the pointwise operations. Cost:
   host builds may differ in the last bits (x86 against arm64 contraction choices).
7. **The node pass keeps its own copies** of the fine time window and the crop index,
   about $12n_{to}$ B, so that it can be built from the `Problem` alone.
8. **The streaming-store switch moved into `traversal.hpp`.** The node pass includes that
   header directly, and the switch was defined only in `kernels.hpp`. On x86-64, two
   inline functions would therefore have had different bodies in two translation units.
   The preprocessor block moved verbatim; no function body or token changed. On x86-64
   the preprocessed `trial.cpp` is byte-identical before and after the move.
9. **The parity rows guard each term on its own.** A row with both terms has a twin
   whose guard zeroes `chi3` alone, beside its own guard, which zeroes `d_lab`. So
   neither term can clear the guard for the other.
10. **The rows use a generic tensor, `GENERIC_D`.** It is dense, with 18 distinct
    non-zero entries in the laboratory frame. It is not Kleinman-symmetric, and is
    admitted with a symmetry tolerance of 10. It describes no lossless crystal, and
    serves only to compare the two backends' contractions. Reason: the fixtures' Kleinman
    4mm tensor, rotated about the laboratory y axis, left 8 of 18 laboratory entries
    exactly zero, which would hide a swapped Voigt column.
11. **A zero Kerr coefficient keeps the quadratic bits.** That includes `−0.0` where the
    quadratic sum of negative products of a zero field gives it, though NumPy's `einsum`
    gives `+0.0` there. The two differ only in the sign of an exact zero, which no
    product of the stage can turn into a value.
12. **The allocation test admits Kokkos's zero-byte team-scratch events** (CUDA and HIP
    labels), which every team launch fires while its level-1 scratch is zero. Any
    allocation of one byte or more fails the test.

##### Findings

- **The bit-identity baseline needs pinned transform plans.** FFTW plans chosen by
  measurement differ from process to process on one build. A control that measured its
  plans afresh failed its own comparison on the same build with 260 differences, and on
  a second build with 266. The default thread count also changes the rounding: 9 of 11
  states differ between one thread and the default on the 18-core laptop. The
  bit-identity check of other routes therefore runs on estimated plans, one thread and
  calibration off (*Verification*).
- **A true-power export of a plane-wave crystal raised on native.** The session tested
  for a spatial geometry, which the plane wave lacks, and kept the conversion. The code
  existed before this part and became reachable with the route. It now uses the
  reference's test (any crystal route) and is tested on both backends.
- **The linear rung reads 4.4e-61 to 8.3e-38 against bounds of 5.1e-13 to 9.6e-13.**
  Both backends form $e^{\delta D}u$ bit-identically (the same libm, and an exactly unit
  modulus at ${\rm Re}\,D=0$). What remains is the nonlinear term of a launch scaled by
  1e-20. The rung does test the whole step's propagator ($\lvert{\rm Im}\,D\rvert dz$ about
  3 rad on every row), but not the per-stage exponentials, which the marching rungs hold.
  A test against the exact $e^{D\,dz}u$ on the mask, independent of both backends, reads
  8.4e-17 to 1.8e-16 against bounds of 5.1e-13 to 9.1e-13.
- **The evaluation rungs are 2.2 or more orders inside their bounds (ratios 2.8e-3 to
  6.3e-3); the marching rungs 4.6 or more (2.2e-5 at most, the Tsit5 row's one step).**
  - One evaluation's bound is about 330 eps of the peak on the plane wave, and up to 620
    eps on the 9 × 12 grid at $n_{to}/n_t=4$.
  - Native lands at 0.9 to 3.7 eps of the peak, on the source's peak bins. That is the
    floor: in an independent run, a one-ulp perturbation of the launch moved the
    reference's own source by 1.5 to 3.7 eps.
  - The marching rungs are looser still, because the nonlinear increment of a step is
    about 1e-4 of the field. So the march alone sees only gross nonlinear errors. An
    omitted fine time window moves the Cartesian Kerr row's one step by 0.18 bounds and
    its eight steps by 0.22, which would pass. The source rung catches it on every row
    (*Mutants*).
- **Kokkos fires a zero-byte allocation on every team launch** while the launch's level-1
  scratch is zero (CUDA and HIP). The node pass's pack and crop are team launches, so an
  evaluation of the Cartesian grid at chunk 7 on an A40 counted 64 such events in two
  passes. None holds memory, and the free route's crossings fire the same events.
- **On native, the march does not read the problem's `stepper.tableau_nodes`.** It takes
  the stage nodes from the setup record, so a node changed in the problem record alone
  changes nothing. This is an observation about native's records, not a defect.
- **A device build fails the catalogue's crystal rows rather than skipping them**, as it
  fails the z-table session rows. The default lane is qualified on CPU builds, and device
  builds run the `gpu` lane.
- **A GCC-only error.** At 4bcb5207 a CUDA build under GCC 14 failed with `-Wshadow` as an
  error on a lambda parameter in the checks, which Apple clang did not flag. Fixed in
  201d6115.
- **A commit message states a direction the wrong way round.** The message of 391bc89c
  says the stage carries the state into the interaction picture with $e^{+\delta D}$. In
  fact $e^{+\delta D}$ carries the interaction-picture state to the laboratory frame for
  the pass, and $e^{-\delta D}$ brings the stage back. The code and its comments are
  right.

*Shared code, observed and unchanged.*

- Two native Python tests fail on the arm64 machine both at the start of this part and
  after it, when run without the thread variables of the native check script (with
  `SOLPROP_THREADS=4`, the `test_band_plasma` case passes). Both expect a thread count:
  `test_profile_import.py::test_an_exact_row_sets_the_pool_the_wait_and_the_workspace`
  and `test_band_plasma.py::test_response_column_boundary_preserves_full_and_tail_windows[19]`.
- Two C++ tests fail on a CUDA build of `main` as on this branch (issue
  [#1016](https://github.com/LupoLab/solprop/issues/1016)).

##### Verification and the validation record

**V-P2 on the CPU build.** The parity catalogue
(`test_parity_catalogue.py::test_every_rung_agrees_with_the_reference`) has twenty
crystal rows. Each runs these rungs on native and on `numpy_ref`:

- `source`, one nonlinear evaluation;
- `derivative`, one stage's derivative;
- `linear`, one step of the operator alone, with the launch scaled by 1e-20;
- `one_step`;
- `steps`, eight steps.

*Rows.*

- The grids: the plane wave (one node); the line of 16 nodes with a node chunk of 7; and
  the Cartesian 9 × 12 grid (108 nodes, not a power of two) with a chunk of 7. The line
  and the grid both leave a remainder chunk.
- At $n_{to}/n_t=2$ ($n_t=256$, $n_{to}=512$), each grid with χ⁽²⁾ alone, the Kerr term
  alone and both terms.
- At $n_{to}/n_t=4$ ($n_t=216$, $n_{to}=864$), each grid with both terms.
- A twin of each row with both terms, whose guard is the Kerr term.
- One line row with χ⁽²⁾ and a spectral loss, with ${\rm Re}\,D$ down to −1000 1/m.
- One line row with both terms, marched by Tsit5.
- Every row has branch phases (0.3, −1.1) rad and the generic tensor. Every line and
  Cartesian row has a tilted beam. The Kerr coefficient is a model value, 1e-22 m²/V².

*Bounds*, fixed before the run in `crystal_rows.py`.

- Per evaluation:
  $32\,\varepsilon\,(\lceil\log_2n_{to}\rceil+\lceil\log_2n_x\rceil+\lceil\log_2n_y\rceil)
  +\gamma_{40}$ of the peak.
- After $s$ steps: `ladder_bound("native", E·per_evaluation, n_to, E)`, with
  $E=\max(1,7s)$.
- The peak metric throughout.
- Each guard (the row's term switched off) must move the reference by more than 1000
  bounds. The smallest moves it by 1.1e7 bounds (the Cartesian Kerr twin, eight steps).

*Premises* asserted in each row: the grid's shape and oversampling; the terms present
or absent as claimed; the phases; the tilt (the launch's centroid more than a quarter
column off axis); a remainder chunk; 18 distinct non-zero tensor entries; and on the
loss row, ${\rm Re}\,D=-\text{rate}/2$ exactly on the mask.

The table gives the measured residual divided by the bound. The `linear` rung is
discussed under *Findings*. Rows with a Kerr twin read the same as their twin; the
twin's ratios are equal to the row's on every rung it runs. The "independent" column is
the source rung measured again in an independent run.

| Row | source, derivative | independent | one_step | steps |
|---|---|---|---|---|
| plane wave, χ⁽²⁾, 2 | 4.5e-3 | 4.5e-3 | 1.9e-5 | 9.3e-6 |
| plane wave, Kerr, 2 | 4.0e-3 | 4.0e-3 | 5.2e-8 | 3.2e-8 |
| plane wave, both, 2 | 2.8e-3 | 2.8e-3 | 8.2e-6 | 7.4e-6 |
| line, χ⁽²⁾, 2 | 5.2e-3 | 4.3e-3 | 1.2e-5 | 5.9e-6 |
| line, Kerr, 2 | 5.9e-3 | 5.9e-3 | 1.8e-7 | 5.8e-6 |
| line, both, 2 | 3.9e-3 | 3.9e-3 | 6.9e-6 | 4.6e-6 |
| Cartesian 9 × 12, χ⁽²⁾, 2 | 4.9e-3 | 3.8e-3 | 2.8e-6 | 2.4e-6 |
| Cartesian 9 × 12, Kerr, 2 | **6.2e-3** | **6.3e-3** | 5.4e-9 | 5.7e-7 |
| Cartesian 9 × 12, both, 2 | 4.3e-3 | 4.3e-3 | 9.2e-6 | 2.3e-6 |
| plane wave, both, 4 | 5.1e-3 | 5.1e-3 | 1.2e-5 | 8.8e-6 |
| line, both, 4 | 3.3e-3 | 3.0e-3 | 8.6e-6 | 4.5e-6 |
| Cartesian 9 × 12, both, 4 | 5.0e-3 | 5.0e-3 | 4.4e-6 | 2.2e-6 |
| line, χ⁽²⁾, 2, ${\rm Re}\,D\neq0$ | 5.2e-3 | 4.3e-3 | 6.2e-6 | 3.4e-6 |
| line, both, 2, Tsit5 | 3.9e-3 | not run | 2.2e-5 | 1.2e-5 |

- The worst case is the Cartesian Kerr row's source rung: 8.08e-16 against 1.30e-13, a
  ratio of 6.2e-3. The independent run measured 6.3e-3, which is 3.68 eps of the peak.
- The bounds run from 7.3e-14 to 1.4e-13 for one evaluation, 5.1e-13 to 9.6e-13 for one
  step, and 4.1e-12 to 7.7e-12 for eight steps.
- The two runs' source ratios differ by up to 1.1e-3, on four rows. Both are given, and
  neither is near its bound.

**The stage against the reference** (`test_native_crystal_stage.py` unless named), with
bounds derived before the run.

| Test | Case | Result |
|---|---|---|
| `test_one_embedded_step_is_the_reference_s`, every row | Solution, error estimate and error norm of one trial | Solution within 1.9e-5 of `field_bound(1)`, error estimate within 2.7e-4 of it; norm difference about 1e-12 against a derived bound of about 1e-6. Tsit5: 1.55e-17 and 1.46e-16 against 7.09e-13; norm 5.6e-14 against 2.1e-8 (relative) |
| `test_a_pair_ending_below_one_carries_the_whole_step` | Loss row, two pairs that are not first-same-as-last: midpoint/Euler ($c_{\rm last}=\tfrac12$) and a three-stage pair ($c_{\rm last}=\tfrac34$); bound $E$ = stages × steps evaluations | One step 6.6e-18 / 2.0e-13 and 1.7e-17 / 3.0e-13; eight steps 1.9e-16 / 1.6e-12 and 1.4e-16 / 2.4e-12 |
| `test_the_linear_rung_is_the_exact_propagator_s` | Plane wave, Cartesian, loss row, against `where(M, exp(D dz) u, 0)` | 8.4e-17, 1.8e-16, 1.8e-16 against 5.1e-13, 9.1e-13, 7.1e-13 |
| `test_the_recycled_stage_is_the_one_it_replaces` | DOPRI5 | Within `2·field_bound(1)`; six evaluations a step asserted |
| `test_the_load_and_the_stages_leave_nothing_off_the_mask`, `test_the_step_s_finish_zeroes_an_end_state_off_the_mask` | The off-mask line: the load, every native and reference stage row, the end state; an end state seeded off the mask | Exactly zero off $M$; on-mask values unchanged |
| `test_the_ledger_holds_the_route_s_allocations`, `test_the_crystal_rows_are_zero_on_another_route` | The five crystal rows; ten dropped workspace rows | Exact bytes; zero on a capillary problem |
| `test_a_plane_wave_s_power_export_is_the_reference_s` | Plane wave, `power=True` | Equal to the identity export on both backends; native within `field_bound(8)` of the reference |
| Refusals | Each Python, session, setup-record, run-start, probe-start and state refusal | Fires, with its message |

An independent run of the stage measured the following:

- Adaptive runs through the session (no schedule, `PIController`) take identical accepted
  and rejected step counts on both backends: line 19/1, Cartesian 16/1, loss row 19/1,
  plane wave 50/1. Their end fields agree within 4e-16 to 6e-16 of the peak.
- A start at a later plane, with and without `resume`, agrees to 9e-18.
- Node chunks of 1, 7, 108, 500 (clamped) and the default agree with the reference to
  1.7e-17 to 4.6e-17 after eight steps.
- Error estimates agree to 1.3e-16 to 1.8e-16 (2e-4 to 3e-4 of the bound), and error
  norms to 6e-14 relative.

**The node pass** (`test_crystal.cpp`; bounds stated above each test; arm64, Debug).

| Test | Reference | Bound | Measured |
|---|---|---|---|
| Each of the 18 tensor entries alone | Hand values, three unequal components, window ≠ 1 | $\gamma_8$ = 1.78e-15 | 3.39e-16 |
| The Kerr term along x, y, z and (1,1,1) | Hand values | $\gamma_{16}$ = 3.55e-15 | 4.01e-16 |
| A monochromatic plane wave at $n_{to}=2n_t$ and $4n_t$ | Analytic harmonics from the two scale factors | 5.15e-14, 5.86e-14 | 1.62e-16, 1.84e-16 |
| Synthesis then projection, orthonormal map | Identity; a transposed map must miss by 1000 bounds | 1.78e-15 | 2.27e-16; transposed 1.32 |
| 9 × 12 grid in chunks of 7, $n_{to}/n_t$ = 1, 2, 4 | A direct-sum host pass in the reference's normalisation | 4.70e-13 to 5.44e-13 | 9.51e-16 to 9.58e-16 |
| Chunks of 7, 1 and 5 against one chunk; a line along x against along y | Native | 2.84e-13, 2.27e-13 | 0 (bit-identical) |
| `chi3 = 0` launches no cubic kernel and keeps the quadratic bits | Kernel labels; a `−0.0` witness | Exact | Pass |
| An evaluation allocates nothing | Kokkos allocation callback, two passes after a warm-up | No allocation of 1 B or more | 0 |

An independent emulation of the pass's steps in NumPy, against the reference's own
functions, agreed to 0.7e-16 to 2.2e-16 of the peak. It covered the 9 × 12 grid at three
ratios, the two lines and one node.

**Mutants.** Each fault was planted in a copy of the tree outside the repository, built
there, and run against the rows through the function the catalogue calls. "Bounds" is how
far the failing rung moved. The rows were measured when there were 19 of them. The Tsit5
row was added afterwards, with its own two faults (last line).

| Fault | Rows that fail | Rungs and size (bounds) | Equivalent where |
|---|---|---|---|
| `1/n_to` for `1/n_t` at the pack | 19/19 | source 5.8e12–1.2e13; one_step, steps 1.1e7–2.4e10 | — |
| Voigt columns yz and xy swapped | 16/19 (every χ⁽²⁾ row) | source 1.5e13–2.8e13; steps 6.5e8–4.2e9 | Kerr-only rows |
| Voigt columns xx and yy swapped | 16/19 | source 9.6e12–1.8e13; steps 8.7e8–6e9 | Kerr-only rows |
| Factor 2 missing on the yz product | 16/19 | source 6.1e11–1.2e12; steps 2.7e7–1.8e8 | Kerr-only rows |
| Factor 2 missing on the xy product | 16/19 | source 5.1e12–9.6e12; steps 2.3e8–1.5e9 | Kerr-only rows |
| Cubic coefficient × 3 | 15/19 (every Kerr row) | source 5.7e10–2.8e13; one_step, steps 2.3e7–5.4e8 | χ⁽²⁾-only rows |
| Cubic coefficient × 1.001 | 15/19 | source 2.9e7–1.4e10; one_step, steps 1.1e4–2.7e5 | χ⁽²⁾-only rows |
| Fine time window omitted | 19/19 | source 1.1e5–7.9e7 | The march alone, in an independent emulation: 0.18 and 0.22 bounds on the Cartesian Kerr row, 1.55 and 1.83 on the line Kerr row, 3.97 and 4.69 on the plane-wave Kerr row. The source rung catches it on every row |
| Sign of $\delta$ in the stage input | 19/19 | one_step 9.1e6–1.9e10; steps 8e6–1.1e10 | The evaluation and linear rungs ($\delta=0$ there; linear uses the whole propagator) |
| Sign of $\delta$ in the finish | 19/19 | one_step 8.4e6–4.9e9; steps 8e6–1.4e10 | As above |
| Prefactor omitted | 19/19 | source 7.3e12–1.4e13; one_step, steps 1.2e7–3e10 | — |
| Prefactor taken from the next sample down, or up | 19/19 | source 9.3e10–3.3e11; steps 3e5–3.6e8 | — |
| Synthesis scale `1/(n_x n_y)` omitted | 13/19 (every line and Cartesian row) | source 2.4e15–9.7e18; one_step and steps 4.2e11 and 1.6e11 on the line Kerr row; the other twelve marches diverge | The plane wave, $n_xn_y=1$ |
| Branches swapped in the projection | 19/19 | source 7.2e12–1.9e13; one_step 6.9e6–2.9e10 | — |
| ${\rm Re}\,D$ ignored in the propagators | 1/19 (the loss row) | linear, one_step, steps 6.5e9 | Every row without loss, where ${\rm Re}\,D$ is a signed zero |
| x and y transposed in the scratch | 6/19 (every 9 × 12 row) | source 3.2e12–4.6e12; one_step, steps 7.4e6–2.1e9 | The line (16 × 1 and 1 × 16 are one contiguous transform) and the plane wave |
| Remainder chunk skipped | 13/19 (line and Cartesian, chunk 7) | source 5.6e24–6.4e27; every march diverges | The plane wave, one chunk |
| Whole propagator at the last stage's $\delta$ instead of the step's | 0/19 | — | Every row: DOPRI5 and Tsit5 end at $c_7=1$, where the two are equal. The whole-propagator test above kills it; its pairs end at $\tfrac12$ and $\tfrac34$, and the fault moves the end state by 0.40 and 0.20 of the peak (2e12 and 7e11 bounds) |
| Tsit5's matrix replaced by DOPRI5's in the lowering; one Tsit5 node changed in the setup record | The Tsit5 row | one_step 5.9e8 and 3.1e7; steps 1.6e8 and 7.3e6 | — |

Two masks are without effect in this part by construction. Each is tested another way.

- *The mask in the finish.* The checks hold `field_map` exactly zero where `admitted` is
  false. So the projection $\sum_kF_{kj}\tilde P_k$ is an exact zero there for any finite
  $\tilde P$, and the finish's mask cannot change a value. (A non-finite $\tilde P$
  would give NaN off $M$ on the reference and zero natively. It spreads to every column
  through the forward transverse transform, so it shows on $M$ anyway.) The finish
  keeps the mask so as not to rest on the map.
- *The mask after an accepted step.* On every problem the assembly builds, it changes at
  most the sign of a zero:
  - the load masks by $M$;
  - every stage row is exactly zero off $M$;
  - off $M$ the operator is real and non-positive (measured
    ${\rm Re}\,D\,dz\in[-0.0025,0]$, ${\rm Im}\,D=0$), so the whole propagator times zero
    is zero.

  The reference applies this mask because its finish also serves the split collar. A
  unit test (`test_the_step_s_finish_zeroes_an_end_state_off_the_mask`) seeds an end
  state off the mask through a private seam. It fails without the mask, and fails with a
  band mask in its place. The absorbers' part will make the mask observable in the rows.

The rest of the evidence was checked against faults in the same way.

- *The seam:* 27 faults, each failing at least one test. Among them: the field map's axes
  swapped, the prefactor-row check removed, $n_x$ and $n_y$ swapped, and refusals named
  after the wrong field.
- *The node pass:* 20 faults, each failing a GoogleTest. Among them: a `1/n_to` pack, two
  Voigt columns swapped, a missing factor 2, the cubic run at `chi3 = 0`, the window
  applied before the cubic, the gaps zeroed on the first chunk only, a remainder chunk
  skipped, a View allocated in an evaluation, and the fine Nyquist bin halved.
- *The stage:* each native refusal removed in turn, and the post-step mask removed, each
  failing its test. The dropped workspace rows kept, failing the ledger test.

**Other routes are unchanged, bit for bit.** A check outside the repository runs 38 cases
on native and compares SHA-256 digests with a baseline written at f36d1a7d. It compares
the final state, every statistic of every observation, every exported field, the run's
joined step history (`z`, `dz`, error norm, accepted), the periodic rows, the monitor's
records, and every ledger row by key. The ledger row `fft_plan_heap_growth`, a measured
heap delta, is checked for its presence only.

- *What it covers.* The 38 cases are catalogue rows (modal fibre and capillary, Raman,
  Adams, free line, Cartesian and radial, planar, slab guide, general modal, low storage,
  index profiles, plasma, dispersive, coupled flow, optmat, an envelope Raman case),
  adaptive runs with rejections, dense output, monitors, collar edge lines and a launch.
  - They were chosen with a coverage build, so that they execute 67 of the 69 call sites
    of the predicate that was split, 52 of them with both outcomes of the condition.
  - No probe of the catalogue's rows reaches a site outcome these 38 miss.
  - The two sites not executed are a diagnostic reached only through the private test
    module, and the TDSE host source's binding.
- *How it runs.* Every case runs with FFTW plans estimated rather than measured, with
  calibration off and with one thread (*Findings*). A second build of the baseline's
  commit, with a different build fingerprint, passes bit-identically. The check fails on
  a tampered baseline.
- *Result.* It passed at each commit that changed native code, the last of them
  32ed955c: 38 cases bit-identical, and every baseline ledger row unchanged. The new
  crystal ledger rows are zero on every other route.
- *What it gives up.* It runs on estimated plans, not the measured plans production uses,
  and on small grids (at most 108 nodes). A plan choice changes only the rounding of a
  transform, and the catalogue holds every route to its bounds under the default
  settings.

**Shared files touched.** No body of an existing kernel (a lambda or functor launched
through Kokkos) was edited. Every edit in a file that other routes use is at host level.

| File | What changed |
|---|---|
| `problem.hpp`, `problem.cpp`, `bindings/problem.cpp`, `bindings/module.cpp`, `_core.pyi` | The group, its shape checks and its registration; the two predicates |
| 15 files of `src/general/` and `src/response/`, with `problem.hpp` and `problem.cpp` | The predicate split: each call site's condition, nothing else (69 sites) |
| `general/checks.cpp` | The crystal checks first in `require_general_problem`; the free-space block of `require_spatial` skipped on a crystal problem |
| `general/general_workspace.hpp`, `general/setup.cpp` | The source, $D$ and the prefactor as members; `column_mask()` serves the crystal; allocation, upload, planning and ledger rows; the dropped rows (ternaries gated on `crystal.enabled`) |
| `general/trial.cpp`, `general/trial_stage.inc` | The fragment's include; a four-line dispatch in `evaluate_stage_source` |
| `general/trial_adams.inc`, `general/trial_low_storage.inc`, `general/statistics.cpp`, `general/statistics_monitor.inc` | One refusal line at the entry of a function |
| `general/kernels.hpp`, `general/traversal.hpp` | The streaming-store switch moved (choice 8) |
| `workspace/workspace.hpp`, `workspace/workspace.cpp` | The refusals of setup records and of a run's and probe's start |
| `CMakeLists.txt` | Two list entries |
| `_lowering.py`, `backend.py`, `session.py` | The crystal branches, the admission and its refusals, the export's power conversion |
| `tests/capability_routes.py`, `native/tests/test_workspace.py`, `tests/backends/test_crystal_refusals.py`, `tests/backends/crystal_cases.py` | The family registered; one schema test; the native cases inverted; the variant builder |

**Counts and checks.**

- On 32ed955c (the last commit that changed `native/`):
  - GoogleTest: 276 passed under the `cpu-debug` and `cpu-sanitize` presets, with no
    sanitizer report.
  - The native package's Python tests: 708 passed, 11 skipped and 2 failed. The two
    failures are those of *Findings*, which also fail at the start of this part.
  - clang-format, clang-tidy and `stubs.py --check`: clean.
- On ad37f7c4:
  - the parity catalogue: 564 passed (544 before, and 20 crystal rows);
  - `tests/backends -k crystal`: 866 passed;
  - `poe types`: 0 errors; ruff and codespell clean;
  - the repository's checks that scan the tree (tolerance defaults, skips, layers,
    process, tools, SEPs, capability queries, distribution): 1094 passed, 3 skipped, and
    3 expected failures that predate this part.
- On a7b279c2 (before the device test's assertions, the Tsit5 row and three type-checker
  comments): lint, format, types (0 errors), docstrings, spelling, licences, and the
  changelog and size checks pass. The default lane: 25058 passed, 59 skipped and 5
  expected failures, in 829 s. The documentation builds.

**On a device.** Built for CUDA 13 with GCC 14 (Kokkos architecture AMPERE86) on a
cluster, and run on one NVIDIA A40.

| What | Commit | Result |
|---|---|---|
| The node pass's GoogleTests | eca04a99 | Compiles; 11 of 12 pass. The allocation test counted 64 allocations (*Findings*), and was changed after this run |
| The build and the lambda-tag check | a8c4a9c1 | Compiles; 562 extended-lambda helpers, none shared between object files |
| The C++ suite | a8c4a9c1 | 272 run, 259 passed, 2 failed: the two of issue [#1016](https://github.com/LupoLab/solprop/issues/1016), which fail on `main` too. The allocation test passes, with 64 zero-byte team-scratch events |
| The V-P2 rows (`test_native_crystal_gpu.py`), the device refusal lifted by the test | 4636959a | 20 passed in 39 s. Each row reported `build cuda AMPERE86` and the device node-chunk rule. Over the 94 printed rung comparisons, the largest residual is 8.1e-4 of its bound. For example, plane wave, χ⁽²⁾, $n_{to}/n_t=2$: source 3.4e-16 against 1.0e-12, one step 3.9e-18 against 7.2e-12, eight steps 6.1e-17 against 5.7e-11 |
| The repository's `gpu` lane on the same build | 4636959a | `tests/`: 343 passed, 1 skipped. `native/`: 31 passed, 1 skipped. Before any native crystal code (f58c601b, same machine): 323 passed and 1 skipped; 31 passed and 1 skipped |

- The device bounds are the device envelope of `ladder_bound`, about 1.0e-12 for one
  evaluation at $n_{to}=512$, against 7.3e-14 to 1.4e-13 on the CPU.
- The device run predates the test's assertion that it ran on a device, and predates the
  Tsit5 row (0aa32b50, 09e36b47). So the device evidence is for 20 rows at 4636959a.
  The Tsit5 row and the new assertions have not yet run on a device.
- The native code at 4636959a is that of this part's head.
- CI's device compile jobs (CUDA on two architectures, and HIP) have not yet run on these
  commits. No HIP build was made.
- Outside this test, a device build still refuses the route. It does so until the
  qualification run, which also needs each statistic and a short run (§6.9).

**Row coverage of §7 after this part.**

| Row | Where validated | Not covered, or the limit |
|---|---|---|
| V-P2 | This part, on the CPU build: one linear application, one nonlinear evaluation, one step and eight steps, 20 rows. On one CUDA device, the same four comparisons on 19 of the rows plus an automatic-chunk row, at 4636959a | Each statistic and a short run (later parts); the Tsit5 row on a device; a HIP device; the qualification run |

##### Measurements

**Memory.** The native ledger of the Cartesian 9 × 12 row ($n_{to}=512$), measured when
the workspace's unused rows were dropped (59765857):

| Node chunk | Before | After |
|---|---|---|
| default (108) | 19.0 MB | 10.83 MB |
| 7 | 9.09 MB | 8.48 MB |

- An independent run measured 10.83 MB at the default chunk after the change, and
  11.54 MB at $n_{to}/n_t=4$.
- Before the change, 8.2 MB of the 19.0 MB sat in nine unused chunk-sized buffers (0.55
  MB of 9.1 MB at chunk 7).
- The march holds 14 state-sized volumes: the state and 13 beside it (§6.8 as
  corrected). $D$ is one more.

Per sample (one column at one frequency) and per node, against the reference's rows
(backends.md §8):

| Row | Native | `numpy_ref` |
|---|---|---|
| `crystal_operator` | 32 B ($D$ alone) | 96 B ($D$ and its expansion coefficients) |
| `crystal_prefactor` | 16 B per bin, one row | 64 B per sample |
| `crystal_tables` | field map 48 B, the fine window and the crop and gap indices; the mask is a row of `masks` | field map 48 B, mask 1 B, the vectors |
| `crystal_scratch` | 48 B, each component volume padded to 64 B | 48 B |
| `crystal_projection`, `crystal_absorber` | none | 32 B each |
| `crystal_node_buffers`, per node | $48(n_{to}/2+1)+24n_{to}$: 24 624 B at $n_{to}=512$, 41 520 B at 864 | $96n_{to}+48(n_{to}/2+1)$: 61 488 B and 103 728 B (native holds 0.40 of it) |

On a device, each of the pass's real row plans adds about $96n_{to}$ B per node. Only the
ledger's plan-growth row sees it. This figure comes from reading the code; it was not
measured.

**Speed.** This is one laptop measurement, not a benchmark.

- One embedded DOPRI5 step of the Cartesian fixture (16 × 8 columns, $n_\omega=129$,
  $n_{to}=512$), 50 repetitions after a warm-up, at native's default thread count:
  native 1.98 ms, `numpy_ref` 19.2 ms, a ratio of 9.7.
- In a release build of a copy, 200 repetitions per variant, one run each: 1.89 ms as
  built; 1.71 ms with $e^{\pm\delta D}$ replaced by 1; and 0.80 ms with the node pass
  removed.
- So the exponentials take about 0.18 ms a step (1.89 − 1.71 ms, about 10 %), and the
  node pass about 1.09 ms (1.89 − 0.80 ms, about 58 %). These are differences of single measurements, good to about
  ±0.05 ms.

**Size against §6.10.** Net lines added in this part's files (f58c601b..ad37f7c4, the two
test fixes left out), counted by kind with a script outside the repository. Licence
headers count as comments.

| Kind | Code | Docstrings and comments | Blank |
|---|---|---|---|
| Native C++ | 1164 | 281 | 74 |
| Native Python adapter | 166 | 42 (28 docstring, 14 comment) | 9 |
| C++ tests | 897 | 140 | 57 |
| Python tests | 2041 | 443 (361 docstring, 82 comment) | 398 |

There are also 25 lines of regenerated stubs and 2 of CMake.

- §6.10 estimates the native work of the whole SEP at 650–1050 lines of code. **This
  first part alone adds 1330 lines of code.** That is 280 above the top of the range,
  1.27 times the top and 2.05 times the bottom.
- The tests add 2938 lines of code, 3976 lines in all. That is 49–73 % of §6.10's
  4000–6000 lines of tests for the whole SEP (66–99 % counting every line).
- The parts still to come add the absorbers, the statistics, the low-storage march and
  the benchmarks. So Phase 3 will exceed §6.10's native figure by more than this part
  does. This is inferred, not measured.

##### Proposed corrections to Part I

Each gives the section, the present text, the proposed text and the evidence.

1. **§6.8, the operator's memory.**
   - *Present:* "The dense $D$ is 96 B, three state volumes: 32 B for the operator
     itself and 64 B for the coefficient arrays that the existing constructor of the
     dense constant operator stores beside it".
   - *Proposed:* add "On native, $D$ is held alone, 32 B, one state volume, and the
     prefactor as one row over frequency; the stage forms $e^{\pm\delta D}$ at each
     stage."
   - *Evidence:* the native ledger (*Measurements*); decision 3.
2. **§6.9, "the same order of operations".**
   - *Present:* "Native CPU comes after, with the same route and the same order of
     operations."
   - *Proposed:* "…with the same route, and the same order of operations up to where
     each backend applies its transforms' scale factors."
   - *Evidence:* the node pass scales the stage input by `1/(n_x n_y)` before the
     backward transverse transform, and by `1/n_t` at the pack. The reference's `ifft2`
     and `irfft` scale after their sums and multiply by the pad scale. The results agree
     to rounding (the node pass's table above).
3. **§6.10, the native estimate.**
   - *Present:* "native | 650–1050".
   - *Proposed:* state that this first part of Phase 3 alone added 1330 lines of native
     code, and carry a revised figure for Phase 3 into the closing report.
   - *Evidence:* *Measurements*.

*Differences that are not corrections.*

- §6.9 says native runs "the same route". Native refuses the weighted error controller on
  this route, which `numpy_ref` runs (choice 2). Part I does not list this as a limit.
- §6.8's "six on native", the recycled stage, is built as stated, and asserted.
- §6.8's corrected count of thirteen state volumes beside the state on native agrees with
  the native ledger.

##### What later parts inherit

*The absorbers' part.*

- The in-stage absorber term must be zeroed off $M$ inside the stage, as the reference's
  `CrystalPass.absorber_term` does. The finish's own mask covers the projection only.
- The split step goes through the transverse pair at each node, never through the
  stored-column shortcut. Its post-step mask is the one the reference applies to the
  split collar, with the energy it removes recorded.
- Native does not check ${\rm Re}\,D\le0$ off $M$. On a problem built by hand with
  ${\rm Re}\,D\,dz>709$ there, the whole propagator would be infinite, and the step NaN
  but for the post-step mask. A check is wanted, or the mask must be kept.
- If a crystal path ever reaches the workspace's own stage entry, it finds null plans
  and empty views: undefined behaviour, not an exception. One `logic_error` there would
  make it a refusal.

*The statistics parts.*

- The workspace's statistics rows, dropped here.
- The driver's admission of native.
- `_testing.projected_to_host` returns an empty array on the route, though the docstring
  of `sessions.runs.native_source` promises the evaluation's projected spectra.

*The low-storage part and the benchmarks.*

- Tabulated propagators.
- Performance only: the stage input walks a frequency-major scratch node by node, and
  the node pass's crossings of it are plain `Range2` launches.
- The node chunk, measured against the reference's plan.

*The device qualification.*

- The V-P2 rows on a device, at the final commit of the part that completes them, with
  `-rP` or `--junitxml` to keep the per-rung record (`poe test-gpu`'s `-rs` hides it).
  Then `_CRYSTAL_ON_DEVICE` can be retired.
- The device envelope of the bounds (`ladder_bound` on a device) counts the time
  transform's depth only, not the transverse transforms'. At $n_{to}=512$ it is still
  1.0e-12 for one evaluation, 7.8 to 14 times the CPU budgets of 7.3e-14 to 1.3e-13,
  which do count them.

*Small items.*

- The metadata names the synthesis and projection provider "kokkos-fft" on the route, the
  plane wave included.
- A refusal text at `trial_adams.inc` says "a separable operator has no Phi terms" where
  a crystal reaches it.
- The native refusal text is written twice, in `workspace.cpp` and in
  `trial_crystal.inc`.

##### Not done and not covered

- **Not covered by this part's evidence:**
  - An error in the shared lowering: the prefactor's crop scale, the fine time window,
    the field map. Both backends read the same lowered arrays, so parity cannot see such
    an error. The reference's own validation rows cover the translation.
  - Tsit5 beyond one row (the line with both terms).
  - An odd $n_t$ (no coarse Nyquist bin): every row uses an even one.
  - ${\rm Re}\,D\neq0$ beside the Kerr term or on a Cartesian grid: the loss row is a
    χ⁽²⁾ line.
  - Small errors: the per-evaluation bound is loose (330 to 620 eps of the peak, against
    0.9 to 3.7 eps measured), so an error below about 1e-13 of the peak would pass.
  - Errors that only GCC reports: the local presets build with clang, and one such error
    was found only by the cluster's GCC build. The route's first Linux GCC, Windows and
    HIP builds happen on CI.
  - Device code paths beyond the 20 rows at 4636959a on one CUDA device; no HIP device.
- **Not run:** `poe check-native`'s wheel stage, the slow lane, Linux and Windows CPU
  builds, and a HIP build.

##### Questions for the SEP's authors and the maintainers

1. Should the weighted error controller be built on native for this route (and in which
   part)? Or is its refusal on native accepted, with `numpy_ref` as its executor (choice
   2)?
2. The first part alone exceeds §6.10's native estimate. Should the estimate be revised
   only in the closing report, or should the remaining parts be scoped against it?
3. Is the admission in this part of a spectral-only absorber, folded into $D$, accepted
   (choice 1)?
4. The user guide says no feature runs on `numpy_ref` alone
   (`docs/guide/performance/backends.md`, *Features that run on the reference backend*),
   while `docs/guide/free-space/crystals.md` (*Reference backend only*) says this route
   does. Should the crystal route join that list as an accepted exception until the
   driver admits native, and the two pages be reconciled then?
5. The bit-identity check of other routes lives outside the repository. Should a form of
   it (estimated plans, one thread, calibration off) join the repository's tests, so
   that later parts and other contributors can run it?

#### The native absorbers on field grids (CPU)

This part was drafted by Fable 5.2 (AI) from the commits, the tests, the records of
their runs and their independent checks. Every number is as reported when its test was
written or last changed, unless it says otherwise; a number claimed as large is rounded
down and one claimed as small is rounded up. Where an independent run measured a number
again, both are given. It is for the author and the maintainers to check. Section
numbers (§) and row identifiers are those of Part I as accepted on 2026-12-13, with its
corrections of the same day to §6.5 and §6.8 (*History*). Symbols: $M$ is the sample
mask (§4.5); $\varepsilon=2^{-52}$, the spacing of binary64 numbers at one; and
$\gamma_k=k\varepsilon/(1-k\varepsilon)$, the tests' rounding bound for $k$ operations.

##### Scope

- The three absorbers of the route that are not part of $D$ (§6.5), on the native CPU
  build, on the plane wave, the line and the Cartesian grid, on field grids:
  - the node collar, a term inside the stage under both schemes;
  - the temporal absorber inside the stage, under the `"nonlinear"` scheme;
  - the temporal absorber as a split step after each accepted step, under the
    `"split_step"` scheme.
- Adaptive stepping under both schemes, and the memory ledger's rows for what the
  absorbers allocate.
- The comparisons of §6.9 that need no statistic, on nineteen new rows of the parity
  catalogue.
- Device code written to the native device rules and compiled for CUDA, and run as a
  parity comparison on one device for sixteen of the absorber rows (*Verification*, *On
  a device*). A device build still refuses the route.
- Not in this part: statistics, so the absorbed-energy account (§6.6) and the energy an
  absorber removes as a statistic; the boundary monitor, so the split's crossing clamp;
  dense output; the low-storage march; the weighted controller; the driver's admission;
  the memory check; benchmarks; the device qualification.
- Implemented on 2026-12-13 by Opus 5.5 (AI) for Chris Brahms, the contributor revising
  this SEP.
- Commits after 1e25443d (the last commit of the first part):
  - the rows' fixtures and their reference-side checks: 150b70b2, fdf6fc5d;
  - the problem's field, its lowering and the checks: 37c57c66, e44a84e3;
  - the absorber term in the node pass: f57ebd01, 2daa531f;
  - the stage with an in-stage absorber: ed3e30c1;
  - the split step: 70125dae;
  - the ledger and the tests' follow-ups: 84e6a75b, 7d8a0b9b, e489f246;
  - a correction to a GoogleTest of the first part (*Findings*): fad33096;
  - the rows in the catalogue, the split's energy check and the device test: a7a8f5ea;
  - the column weights counted with the host copies: 813270fd;
  - the adaptive marches' step tolerance, the guards of the user's absorbers, the
    remaining admitted combinations, a test of the phase-sum refusal on a free-space
    grid, and the tolerance's margin with the plan-dependent bit claims removed:
    edf6e659, 6da7e427, d7a87a6b, 46650e46, 9f518024;
  - in the same range but not part of the absorbers: the assembly's refusal of a field
    grid with no active bin (b3cf0ac2, *Findings*), and Part I's corrections to §6.5 and
    §6.8 (6b3a5fc1, with its merge da450af2);
  - this record: 28e87004, 5f80518a, c20f2efb, d0439487, b436f0fa and the commit that
    closes it.
- Changed across 1e25443d..9f518024 (`git diff --stat`): 15 files under `native/src`,
  `native/include` and `src/solprop`, +935 and −115 lines; 13 files under `tests` and
  `native/tests`, +4767 and −207 lines. Under `src/solprop` only two files changed: a
  comment in `translate/crystal_tables.py` and the empty-band refusal in
  `translate/crystal_assembly.py`. *Measurements* counts the lines by kind.

##### What the absorbers compute

Conventions, stated once because each of them is a way to be wrong by a factor.

- **Rates are power rates**, in 1/m, non-negative and finite (checked). An amplitude
  takes half: the in-stage factor on the field is $-\tfrac12\,\text{rate}$, and the
  split's factor on the field is $e^{-\frac12\alpha\,dz}$, so the energy at a time sample
  falls by $e^{-\alpha\,dz}$.
- **The absorbers act on the two branch amplitudes at each laboratory node**, never per
  stored transverse column: backward transverse transform, the product, forward
  transverse transform. At one node the pair is skipped.
- **Two time grids.** The in-stage temporal rate is sampled on the fine grid, $n_{to}$
  samples (`absorber.fine`), and its transform pair has length $n_{to}$ with the scale
  $1/n_{to}$. The split's rate is sampled on the coarse grid, $n_t$ samples
  (`absorber.coarse`), and its pair has length $n_t$ with the scale $1/n_t$. Neither is
  the source pass's pairing, which packs the coarse spectrum into the fine grid at
  $1/n_t$.
- **Transforms are unnormalised in both directions.** Native applies each scale factor
  once, on the way in: $1/(n_xn_y)$ where the amplitudes are written for the backward
  transverse transform; $1/n_{to}$ at the in-stage term's pack; $1/n_t$ at the split's
  pack. Nothing is applied on the way back. The reference's `ifft2` and `irfft` carry
  the same factors after their sums.
- **The real inverse transform at a node** reads only the real parts of the zero and
  Nyquist bins, as `irfft` does. At a node those bins are in general complex even when
  the stored columns' are not.

*The in-stage term.* With $\tilde a_j$ the stage input of branch $j$ in the laboratory
picture, $e^{\delta_iD}(u+dz\sum_ma_{im}k_m)$, at a node $n$ after the backward transverse
transform, $r_n$ the node rate and $\alpha_f(t)$ the fine temporal rate:

$$
T_j(\omega,n)=-\tfrac12\,r_n\,\tilde a_j(\omega,n)+
\Bigl[\mathcal F_t\bigl(-\tfrac12\,\alpha_f(t)\,\mathcal F_t^{-1}\tilde a_j\bigr)\Bigr](\omega,n),
$$

with $\mathcal F_t^{-1}$ the real inverse transform of length $n_{to}$ of the spectrum
zero-padded from the coarse bins, and the result cropped to the coarse bins. The two
parts add: the collar multiplies the untransformed node spectrum and is not multiplied
into the timed part. After the forward transverse transform the term joins the stage
beside the normalised polarisation, inside the same $e^{-\delta_iD}$, and is not
multiplied by the prefactor or the frequency window:

$$
k_i=e^{-\delta_iD}\Bigl(P(\omega)\,W(\omega)\sum_kF_{kj}\tilde P_k+T_j\Bigr)\ \text{on }M,
\qquad k_i=0\ \text{off }M.
$$

*The split step.* After an accepted step of length $dz$, with $\alpha_c(t)$ the coarse
temporal rate and $\mathcal F_t^{-1}$ now of length $n_t$:

$$
u\ \leftarrow\ M\,\mathcal F_\perp\,\mathcal F_t\Bigl[e^{-\frac12\alpha_c(t)\,dz}\,
\mathcal F_t^{-1}\,\mathcal F_\perp^{-1}\,(M\,u)\Bigr].
$$

It is one whole factor after the step, formed from that step's own $dz$; there are no
half steps. The node collar is not applied in it. The mask is applied before and after.

##### Delivered

- **The problem's field.** `Problem::Crystal::temporal_in_stage` (`problem.hpp`), a
  `bool`, false by default, bound and in the regenerated stubs. The lowering sets it
  where the problem has a fine temporal rate and the scheme is `"nonlinear"`
  (`_temporal_in_stage` in `_lowering.py`); it is not derived natively from the rates.
- **The checks** (`require_crystal_absorbers` in `native/src/general/checks.cpp`, called
  last by `require_crystal`).
  - Every entry of `crystal.node_rate`, `absorber.fine` and `absorber.coarse` is finite
    and not negative. A NaN or an infinity is printed by name.
  - The plane wave has no node collar.
  - The group is consistent, eight refusals that each name the field: the temporal
    absorber acts in the stage or as a split, not both; an in-stage temporal absorber
    needs `absorber.in_stage` and a fine rate of $n_{to}$ entries; a split needs a coarse
    rate of $n_t$ entries; a non-zero node rate needs `absorber.in_stage`; and the four
    converses for an array or a flag set without its user.
  - ${\rm Re}\,D\le0$ at every sample off $M$, both branches. A growing operator there
    would make $e^{+\delta D}$ overflow in the stage input and in the step's whole
    propagator.
  - The interim refusals of the first part (the node collar, `absorber.in_stage`,
    `absorber.split_step`, the rates' sizes) are gone.
- **The term in the node pass** (`CrystalSource`, `response/crystal.hpp` and
  `response/crystal.cpp`).
  - `evaluate_absorber()` forms $T$ in place on two branch volumes
    (`absorber_cells()`), of the scratch's layout `(n_omega, n_y, n_x)` with x fastest.
    The volumes are allocated when a collar, an in-stage temporal absorber or a split
    is present, on the plane wave too.
  - Named functors: `CrystalAbsorberPack`, `CrystalAbsorberRate`, `CrystalAbsorberCrop`
    and `CrystalCollar`.
  - The transverse pair reuses the source pass's plans. The temporal pair has its own
    plans over the leading `2·chunk` node rows, and over `2·tail` rows when the node
    count is not a multiple of the chunk.
  - The pack writes every fine bin it transforms (the coarse bins scaled, the rest
    zero), so no row left by the source pass can enter.
  - A collar alone takes no temporal pair.
- **The stage** (`native/src/general/trial_crystal.inc`). `evaluate_crystal_stage`
  chooses at host level. With a collar or an in-stage temporal absorber it runs sibling
  kernels, `CrystalAbsorbingInput` and `CrystalAbsorbingFinish`; otherwise the first
  part's kernels run unchanged.
  - The input also writes the branch amplitudes, at $1/(n_xn_y)$, into the absorber
    volumes. Every cell is rewritten at every stage.
  - The finish forms $e^{-\delta_iD}$ and reads the term only inside the test of the
    mask, and stores a literal zero otherwise. So a large $e^{-\delta D}$ off $M$ is
    never multiplied by zero.
- **The split step.** `GeneralWorkspace::split_step` (`trial_split_step.inc`) dispatches
  a crystal workspace to `crystal_split_step` (`trial_crystal.inc`) as its first
  statement, before the free route's factor and its per-column pass.
  - The workspace's `CrystalSplitInput` writes the state into the absorber volumes,
    masked by $M$ and scaled by $1/(n_xn_y)$.
  - `CrystalSource::apply_split(dz)` runs the backward transverse transform, the factor
    (`CrystalSplitFactor`, formed at every call from the uploaded coarse rate), per node
    chunk the pack at $1/n_t$, the real pair and the product (`CrystalSplitPack`,
    `CrystalSplitApply`), and the forward transverse transform. Its input is already
    zero off $M$ and its output is not yet masked.
  - The workspace's `CrystalSplitOutput` stores the result on $M$ and zero off it.
- **The recycled stage under the split.** The march keeps no first-same-as-last stage
  across a split step, because the split changes the state after the stage was formed
  (`collect_trial`, unchanged code). A step under the split scheme therefore evaluates
  the pass seven times, not six.
- **Adaptive stepping.** Both schemes run with a controller. Under the split the
  backend passes no occupancy record on this route, and the native `set_occupancy`
  still refuses a crystal workspace (*Choices*, 2). As built in this part: the next
  part passes the occupancy and admits the monitor.
- **Refusals in the source's own checks** (`require_crystal_source`), which guard a
  `CrystalSource` built directly from a `Problem`: the absorber volumes and the split's
  rows too large for `size_t`, each by name; a node rate, a fine rate or a coarse rate of
  the wrong size or not finite; an in-stage term without `absorber.in_stage`; a split on
  an odd $n_t$ or a cropped coarse spectrum. A problem that comes through a workspace
  meets the checks above first, so a user never sees these.
- **Allocation and ledger** (`CrystalSource::memory_ledger`, `setup.cpp`).
  - New rows, zero on every other route and without an absorber: `crystal_absorber`,
    the two branch volumes, 32 B per sample with the scratch's padding; and
    `crystal_split_rows`, $2\,\text{chunk}\,(16\,(n_t/2+1)+8\,n_t)$ B.
  - `crystal_tables` now also counts the in-stage temporal factor ($8n_{to}$ B), the
    collar factor ($8n_{\rm nodes}$ B) and the split's rate and factor ($8n_t$ B each).
    The host copy of the column weights ($8n_{\rm modes}$ B) is counted in
    `host_problem_arrays`, with the problem's other host copies.
  - `absorber_rates`, an existing row, holds the workspace's own copies of the rates.
  - The free route's gap index is no longer allocated on the route (`fine_gaps`, 1024 B
    on the fixtures, now 0).
  - After upload the host copies of the laboratory tensor and the node rate are
    released.
  - The first part's scratch-size rule could never fire, because a real field map of
    that size cannot be built. It now runs on the extents alone, before the tables are
    read, and has a test.
- **The backend** (`backend.py`). `_refuse_crystal_route` no longer refuses a
  `TemporalAbsorber`, a `SpatialAbsorber`'s collar or a split crossing.
- **Tests.**
  - `tests/backends/test_native_crystal_absorber.py`, new: each row's embedded step, the
    mask, the long step, the zero rate, the adaptive marches, the split's energy
    removal, the trial state of an assembled split problem, the stage after a split,
    the collar's absence from the split, the monitor's refusal on a split problem, and
    the occupancy. The rows' rungs are not repeated there: the parity catalogue runs
    them.
  - `tests/backends/crystal_rows.py` and `crystal_cases.py`: the nineteen rows, their
    fixtures and bounds, registered in the catalogue through `crystal_rows.rows()`.
    `test_crystal_rows_reference.py` checks their premises on the reference.
  - `tests/backends/test_native_crystal_gpu.py`: the device test now takes the absorber
    rows and the absorbers' ledger cases (*On a device*).
  - `native/tests/native/test_crystal.cpp`: the term, the split, the refusals and the
    ledger against the allocated views. `test_crystal_checks.cpp`: the node rate and
    the growing operator.
  - The seam and stage tests: the consistency refusals, the lowered flags, the ledger
    over twelve configurations, and the first part's refusal tests turned into tests
    that the absorbers run.
- **Documentation.** `docs/dev/kernel-contract.md` and `docs/dev/backends.md`.
- **Release notes.** One note for the native route as it stands after this part, the
  first part's stage included, which had none: what the CPU build runs when a backend
  is handed an assembled crystal problem, what it refuses, and that
  `Simulation.from_crystal` still refuses `backend="native"`, so no run reaches it
  through the driver. The empty-band refusal has its own note.

##### Choices and departures from Part I

*Choices of the build.* They were taken while the part was built and are for the author
and the maintainers to confirm. Each has its reason and its cost if wrong.

1. **The lowering states that the temporal absorber acts inside the stage**
   (`temporal_in_stage`); native does not infer it from the rates. A flag derived from
   a non-zero fine rate would route a problem whose rate is all zero differently from
   the reference. Cost: one field of the problem group, and eight consistency checks.
2. **An adaptive march under the split scheme is admitted, without the crossing clamp.**
   - On the reference, the split's crossing limit shortens a step only through a bound
     boundary monitor. The launch's own limit is applied at translation, as `dz_max`,
     and both backends read it.
   - Verified on the reference: the line row marched adaptively as assembled, with
     `split_crossing` removed, and with the crossing's width and launch limit cut a
     million-fold (to 1.5e-10 m, below every step) gives bit-identical step lengths,
     accept sequences and final states. Two cases: a first step of the length (43
     attempts, 2 rejected) and of an eighth of it (43 attempts, 1 rejected).
   - Native refuses a monitor on this route. So native passes no occupancy and takes
     the reference's steps.
   - Cost if wrong: the two backends would take different steps, which the adaptive
     comparison would show. The clamp, the occupancy and the monitor must arrive
     together in a later part. Until then a test holds the monitor's refusal on a split
     problem, in the session and at the workspace's run start
     (`test_a_monitor_on_a_split_problem_is_refused_by_name`).
   - Superseded by the next part, in which the three arrived together: native runs the
     monitor with the occupancy and the clamp, and the test is now
     `test_a_monitor_on_a_split_problem_is_admitted`.
3. **The node collar is built in this part**, with the temporal term, because the
   reference forms both in one pass and the collar is in-stage under both schemes.
4. **The collar multiplies the untransformed node spectrum and is added**, as the
   reference does. It is not added to the temporal rate in time.
5. **The split never takes the free route's stored-column pass** (decision 4 of the
   first part). On this route a column's one-sided spectrum is not that of a real
   signal. The cost of the shortcut was measured (*Findings*): 5.0e4 to 4.7e5 bounds
   on every row that is not a plane wave.
6. **The stage with an absorber is a pair of sibling kernels**, not an edit of the
   first part's. The absorber-free stage runs the first part's code unchanged. Cost:
   about twenty duplicated lines, to be merged when the route is complete.
7. **Native is stricter than the reference off the mask.** The finish selects zero
   there; the reference's product would give NaN where $e^{-\delta D}$ overflows. The
   test of this is native-only.
8. **The energy a split removes is not claimed through the mask.** The bound on the
   removal, summed over both states of every step, leaves a missing mask after the
   split at no more than 961.6 of the bound, on the cutoff line (emulated on the
   reference), under the detection threshold of 1000. That fault is held by the field
   rungs (6.3e8 bounds).
9. **Two rows' sanity premise is looser.** The embedded-step test requires the bound
   on the error norm to be below 1e-6 of the norm. On the Cartesian 9 × 12 in-stage
   row it is 7.407e-6, because the temporal term raises the stages' peak about 500-fold
   (3.383e10 against 6.765e7) while the error estimate stays where it was. On the
   Cartesian 20 × 22 row with the temporal term beside the collar it is 1.262e-6,
   against 3.245e-8 with the collar alone. Those two rows are premised at 1e-5. It is a
   premise on what the norm comparison resolves, not a tolerance of the comparison,
   and no parity bound changed. Cost: on those rows the norm comparison resolves 1e-5
   of the norm, not 1e-6.
10. **The line collar fixture is kept though its beam sits between the collar's
    sides.** Only 3.49e-3 of the launch energy is on collar nodes. Its guard still
    clears by 6.70e7 bounds. Cost: a collar fault that scales with the overlap is seen
    less strongly on the line than on the Cartesian collar row, whose beam is on a
    corner node (0.99997 of the energy in the collar).

*Departures from Part I.* Three were found while this part was designed. Part I was
corrected for each on 2026-12-13 (*History*); they are recorded here as found.

- §6.5, group 3, said the temporal absorber acts "per transverse column". The reference
  and the Phase 1 report apply it at each laboratory node, and native does too.
- §6.8 said a step has six evaluations on native. Under the split scheme it has seven.
- §6.8's memory paragraph did not count the volume an in-stage absorber holds: 32 B
  per sample, one more state volume.

*A difference that is not a correction.* The native free-space route's split step works
on the stored columns (issue [#1017](https://github.com/LupoLab/solprop/issues/1017)).
The crystal route's does not.

##### Findings

- **The march alone would pass a stored-column split on a plane wave only.** Planted
  natively in a build of the split's commit, the shortcut moves the cutoff rows by
  3.0e5 and 4.7e5 bounds and every other row off the plane wave by 5.0e4 to 8.0e4, and
  fails three GoogleTests. It passes on the plane wave, where a node and a column are
  the same thing. The last run of the planted faults repeats it (*Faults planted*).
- **A recycled first stage kept across a split is invisible in one step.** With the
  fault planted in a release build of the split's commit, `one_step` reads 4.999e-4 of
  its bound, that build's unfaulted figure exactly. Over eight steps it moves the rows
  by 2.1e3 to 1.8e4 bounds, and the test of the stage after a split fails. An
  independent build measured 1.06e4 bounds on a two-step comparison.
- **The mask before the split changes nothing on an assembled problem.** The trial
  state is already zero off $M$ there, and with the mask omitted every rung of all
  seven split rows had the unfaulted run's bits. A test seeds a state off the mask and
  fails without it, by 1.1e10 bounds (9.745e-4 against 8.615e-14). A second test holds
  the premise:
  on the two cutoff split rows, every reference state, and on native the field and
  each stage of every step, are zero off $M$
  (`test_the_trial_state_of_an_assembled_split_problem_is_zero_off_the_mask`).
- **A band mask in place of $M$ after the split is seen only by the cutoff rows.** On
  the five split rows whose mask is the band, every rung had the unfaulted run's bits
  with the fault planted; the cutoff line moves by 6.3e8 bounds.
- **The factor of an earlier step reused is seen only where steps differ.** On the
  rows of equal steps `one_step` is unchanged and `steps` differs by at most 6.1e-16
  relative, not bit for bit (each step's $dz$ is rounded on its own), far below any
  bound. The row of unequal steps moves by 1.5e9 bounds.
- **A tail chunk run with the full chunk's plans changes no value.** Measured 0 on 16
  and on 108 nodes. The row transforms are independent and the crop reads only the
  tail's rows, so the fault costs work and no test sees it. An independent build
  confirmed it.
- **The line collar's beam is not inside the collar** (choice 10). The launch's offset
  counts from the first node, which puts the beam at −50 µm on a grid from −750 µm.
- **A field grid with no active bin made the assembly fail with a bare NumPy error.**
  `assemble_crystal` now refuses it by name as a `TranslationError`, before the Kerr and
  Nyquist rules (b3cf0ac2, with a release note). The fault was in the route's Python
  from Phase 1, not in this part's code.
- **The phase-sum diagnostic is reachable on a crystal workspace** through the private
  test module. Its refusal said "a separable operator has no Phi terms"; it now names
  the transverse grid and `crystal.phi`. The refusal is one line for every problem with
  a transverse grid, so its text changed on the free-space routes too. No test read
  the old text; a test now holds the new one on a free-space Cartesian grid.
- **Two native runs agree to the last bit only when they use the same FFTW plans.**
  On a CPU build the row transforms are FFTW plans, and a serial row plan is measured
  (`FFTW_MEASURE`): it picks its algorithm by timing. The test suite runs with
  `SOLPROP_CALIBRATION=off`, so every process measures afresh and keeps no wisdom
  file, and may choose a different exact algorithm, with different rounding.
  - Measured on the line split row, one thread: with calibration off, the one-chunk
    end had six different digests in six processes, and a march in chunks of 6
    differed from the march in one chunk by 7.7e-16 to 1.11e-15 of the peak,
    differently each time. With the calibration store's wisdom file the one-chunk
    digest was the same in five processes and the difference 7.07e-16 every time. With
    `SOLPROP_FFTW_PLAN=estimate` and calibration off the one-chunk digest was the same
    in four processes and the chunked march bit-identical to it.
  - The in-stage row varies too: with calibration off, 5.87e-17, 5.87e-17 and 1.64e-17
    in three processes.
  - So, on a CPU build, a march in several node chunks agrees with the march in one to
    rounding (measured 7e-16 to 1.1e-15 of the peak under the split, up to 6e-17
    in-stage). It is bit-identical only when both use the same FFTW plans (for example
    `SOLPROP_FFTW_PLAN=estimate`): each chunk size is a different batched transform,
    and a fresh `FFTW_MEASURE` plan may choose a different exact algorithm in each
    process, so the last bits vary between runs. With no plan measured afresh, as with
    a kept wisdom file, the result is reproducible.
  - It is not a stale or out-of-range read. Established three ways: the pack, the
    transforms and the crop were read to cover exactly the rows and bins they use,
    with a short last chunk on its own plans; with the row buffers filled with NaN, or
    with 1e300, before every chunk, the output under estimated plans had the unpoisoned
    build's digest, in one chunk and in 6, while a pack planted one bin short did give
    NaN (the control); and 13 GoogleTests, the two tail-chunk tests among them, pass
    under the address and undefined-behaviour sanitizers with Kokkos bounds checks,
    with no report.
  - It is not threading: it persists on one thread, and within one process, once the
    plans exist, the result is reproducible.
- **What this means for the bit comparisons in this record.**
  - The check of the other routes pins its plans (*Other routes are unchanged*), so
    its bit-identity is reproducible.
  - A comparison inside one process on the same transforms (the zero-rate test, the
    GoogleTests' zeros) uses the same plans.
  - The comparisons of digests between processes made for this part (the rows'
    digests across commits; the planted faults that left a row's bits unchanged) did
    not pin their plans. Each is reported as observed. Equal bits there show that
    nothing changed; they could not have been relied on to be equal.
  - The in-stage rows' digests differed between a release build and the installed
    build, and were equal between two release builds, of the commit before the split
    and of the split's. Build flags change the bits even under estimated plans (two
    builds of one commit gave different digests there), and measured plans can too;
    which it was here was not separated.
- **A GoogleTest of the first part failed in an arm64 release build.**
  `Crystal.TheKerrTermAlongEachAxisAndTheDiagonalIsItsHandValue` read 5.01e-19 against
  a bound of 2.62e-19 at a sample that is nearly zero; in relative terms, 6.79e-15
  against $\gamma_{16}=3.55\text{e-}15$. It passed under the `cpu-debug` and
  `cpu-sanitize` presets and on the CUDA build, which is why the first part did not
  see it. The first part's table of the node pass says "arm64, Debug".
  - The cause is in the test. The pass's input and the hand value each formed the
    amplitude $1.25-0.2\,t$, and the release build, which may contract a product and a
    sum into one fused multiply-add, did so at one of the two places. At $t=6$, where
    the amplitude cancels to 0.05, the two inputs differed by 2.2e-15 relative, which
    the square and the cube raise to 4.4e-15 and 6.7e-15.
  - The test now forms the amplitudes once, and its bound $\gamma_{16}$ is derived in a
    comment (fad33096). No kernel changed.
  - After the change it reads 4.01e-16 relative in a release build and in a debug
    build, and the whole GoogleTest binary passes in the release build (300 tests).

##### Verification and the validation record

**The rows.** Nineteen rows beside the first part's twenty, each run on native and on
`numpy_ref` by the parity catalogue. An in-stage row runs `derivative`, `one_step` and
`steps`; a split row runs `one_step` and `steps` (the split does not act in one
derivative). At 9f518024 the catalogue's default lane has 583 cases where it had 564
(595 with the 12 of the slow tier), and all 39 crystal rows pass, 15 of them in the
medium tier. No earlier row changed its name, tier or rungs. Sixteen of the nineteen
were built with the absorbers; three were added last, for combinations the backend
admitted and no row ran: the Cartesian 20 × 22 collar with the temporal absorber under
each scheme, and the split at $n_{to}/n_t=4$. The fixtures:

- $n_t=256$, $n_{to}=512$, except one line row at $n_{to}/n_t=4$.
- The line has 16 nodes and the Cartesian grid 9 × 12 (108 nodes), both with a node
  chunk of 7 and so a remainder chunk, and both with a tilted beam. The collar rows
  use a line of 32 nodes and a Cartesian grid of 20 × 22 (431 of 440 nodes in the
  collar).
- The temporal rows delay the pulse by 60 fs onto the absorber's ramp. On every such
  row that is not a cutoff row the absorber removes at least 4.85e-2 of the launch
  energy (measured against the same row without it).
- The cutoff rows use a linear crystal with in-band samples off $M$: 275 on the line,
  2831 on the Cartesian grid. They run 32 steps. One of them has a node rate built by
  hand in place of a collar.
- One split row has a schedule of eight unequal steps (the first a third below the
  mean, no two consecutive steps equal).
- The plane wave runs both schemes at 8 steps, where the reference is stable (the fine
  rate peaks at 1.260e3 1/m, so $\tfrac12\,\text{rate}\,dz$ is at most 7.875e-3).

*Bounds*, fixed before the run in `crystal_rows.py` and not changed afterwards.

- Per evaluation, the first part's bound; with an in-stage absorber, in addition
  $32\,\varepsilon\,(\lceil\log_2n_{to}\rceil+\lceil\log_2n_x\rceil+\lceil\log_2n_y\rceil)
  +\gamma_8$.
- Per step under the split, in addition
  $32\,\varepsilon\,(\lceil\log_2n_t\rceil+\lceil\log_2n_x\rceil+\lceil\log_2n_y\rceil)
  +\gamma_4$.
- Seven evaluations a step, added, through `ladder_bound`; the peak metric.
- The first part's twenty rows keep their bounds bit for bit (asserted against the old
  formula written out).
- Each guard (every absorber switched off) must move the reference by more than 1000
  bounds. The smallest moves it by 6.70e7 (the line collar, eight steps).

*Premises* asserted in each row: the scheme, the in-stage term and the split as
claimed; the schedule; the chunk and its remainder; the pulse's peak within one sample
of 60 fs; the tilt; the collar's share of nodes and of energy; the count of in-band
samples off $M$; on the cutoff split rows, energy off $M$ after the first split factor
(more than 1e-8 of the launch).

The table gives the measured residual divided by the bound, and the smallest guard of
the row's rungs in bounds. The first sixteen rows are the catalogue's run at a7a8f5ea
on the arm64 CPU build (the native sources of da450af2), the last three its run at
d7a87a6b. A dash is a rung the row does not run.

| Row | derivative | one_step | steps | Smallest guard |
|---|---|---|---|---|
| line temporal in-stage | 1.434e-3 | 1.046e-5 | 5.363e-6 | 2.69e9 |
| Cartesian 9 × 12 temporal in-stage | 1.500e-3 | 3.688e-5 | 9.458e-6 | 2.09e9 |
| line temporal in-stage, $n_{to}/n_t=4$ | 1.611e-3 | 4.235e-5 | 1.095e-5 | 3.30e9 |
| plane wave temporal in-stage | 2.800e-3 | 1.791e-6 | 1.644e-5 | 3.80e9 |
| line collar | **7.487e-3** | 2.359e-6 | 2.359e-6 | **6.70e7** |
| Cartesian 20 × 22 collar | 1.991e-3 | 2.954e-5 | 7.056e-6 | 8.15e7 |
| line collar and temporal in-stage | 1.841e-3 | 3.789e-5 | 9.715e-6 | 2.51e9 |
| cutoff line temporal in-stage | 7.844e-4 | 5.797e-8 | 2.245e-6 | 2.10e8 |
| cutoff line node rate | 9.825e-4 | 3.936e-7 | 2.397e-7 | 7.56e8 |
| line temporal split | — | 4.552e-4 | 3.699e-4 | 4.64e9 |
| Cartesian 9 × 12 temporal split | — | 6.010e-4 | 2.813e-4 | 3.61e9 |
| plane wave temporal split | — | 4.380e-4 | 3.596e-4 | 6.49e9 |
| cutoff line temporal split | — | 3.465e-4 | 1.824e-4 | 3.66e8 |
| cutoff Cartesian temporal split | — | 3.577e-4 | 2.353e-4 | 3.12e8 |
| line temporal split, unequal steps | — | — | 2.610e-4 | 4.66e9 |
| line collar and temporal split | — | 2.855e-4 | 1.842e-4 | 2.36e9 |
| Cartesian 20 × 22 collar and temporal in-stage | 2.65e-3 | 5.77e-5 | 1.52e-5 | 1.96e9 |
| Cartesian 20 × 22 collar and temporal split | — | 3.23e-4 | 1.74e-4 | 1.84e9 |
| line temporal split, $n_{to}/n_t=4$ | — | 5.75e-4 | 1.99e-4 | 5.73e9 |

- The worst case is the line collar's derivative, 7.487e-3 of its bound. No bound was
  changed for these runs.
- Each absorber of a combined row moves it alone
  (`test_each_absorber_of_a_combined_row_moves_it_alone`, on the reference, the four
  rows with a collar and a temporal absorber, at `steps`): with the temporal absorber
  alone switched off the end moves by 1.76e9 bounds or more, and with the collar alone
  by 6.30e7 or more. Each is asserted above 1000.
- The residuals depend on the build at this level. Measured earlier on other builds
  (the in-stage rows at ed3e30c1, the split rows on a release build of 70125dae), four
  cells were lower than here (the line in-stage `one_step` 5.229e-6, the plane wave
  in-stage derivative 2.779e-3, the 9 × 12 split `one_step` 5.184e-4, the plane wave
  split `one_step` 4.038e-4) and others higher, up to 4.999e-4 on the split rows. The
  worst case was the same cell and the same figure.
- The in-stage bounds run from 1.95e-13 to 2.81e-13 for the derivative, 9.70e-13 to
  1.96e-12 for one step, and 7.76e-12 to 4.38e-11 for the steps (the last at 32 steps).
- The split rows sit nearer their bounds on the marching rungs than the in-stage rows
  do: 4 times or more on `one_step` (2.855e-4 or more against 5.77e-5 or less) and 10
  times or more on `steps` (1.74e-4 or more against 1.644e-5 or less). What sets this
  was not investigated.

**The stage and the split against the reference**
(`test_native_crystal_absorber.py` unless named), with bounds derived before the run.

| Test | Case | Result |
|---|---|---|
| One embedded step, every in-stage row | Solution, error estimate and error norm | On the nine rows built first: solution within 4.3e-5 of the bound, error estimate within 7.1e-4, norm within 1.3e-6 of its own bound. On the 20 × 22 collar and temporal row: solution 1.13e-16 against 1.96e-12 |
| One embedded step, the split rows that are not linear | The same, after the split | On the five built first: all within 1.6e-3 of the bound |
| `test_the_term_is_zero_off_the_mask` | The two cutoff in-stage rows, every stage of one trial | Exactly zero off $M$ on both backends. Premise: before masking, the term off $M$ reaches 0.765 and 0.573 of its peak |
| `test_a_long_step_leaves_no_nan_off_the_mask` | The cutoff row built with an evanescent cap of 1e8 1/m (${\rm Re}\,D=-10^8$ 1/m off $M$), one step of the length, 1e-4 m, so $e^{-\delta D}$ is $e^{2000}$ or more off $M$ from the first moving stage ($\delta=0.2$) and overflows | Every partial finite; every stage zero off $M$ and non-zero on it. Native only (choice 7) |
| `test_a_zero_rate_takes_the_plain_stage` | A temporal absorber whose rate is zero | It lowers to no absorber; one trial's stages and partials have the plain stage's bits. The test runs under `SOLPROP_FFTW_PLAN=estimate` |
| `test_an_in_stage_flag_with_a_zero_rate_is_the_march_without_an_absorber` | The line in-stage row with `temporal_in_stage` set and both rates all zero (the flag, `absorber.in_stage` and the $n_{to}$ zero rates asserted) | Under `SOLPROP_FFTW_PLAN=estimate`, which the test sets so that both runs use the same FFTW plans (*Findings*): the end has the bits of native's march without an absorber (asserted, beside the bound 1.09e-11). Guard, the row's own rate, 2.63e9 bounds. Run apart, a rate scaled by 1e-12 in place of zero changes the bits (departure 2.95e-14) |
| `test_an_automatic_chunk_of_several_passes_is_one_chunk_s_march` | The CPU build's automatic node chunk, its budget set so that the host rule plans several chunks (6 of 16 nodes; 11 of 32), against the same row in one chunk | Each agrees within its bound: in-stage (bound 1.09e-11), collar (1.17e-11) and split (6.4e-12). Measured with freshly measured plans: up to 1.11e-15 of the peak under the split and up to 5.87e-17 in-stage, varying between processes, and 0 in some runs; bit-identical under the same FFTW plans (*Findings*), which the test does not claim. Guards 6.7e7 bounds or more. Skipped on a device build, where the device's chunk rule does not guarantee the premise of several chunks, more than one and fewer than the nodes |
| `test_the_split_masks_a_trial_state_seeded_off_the_mask` | Cutoff line, a state seeded off $M$ through a private seam | 1.787e-3 of one split's budget on $M$ (1.539e-16 against 8.615e-14); exactly zero off $M$ |
| `test_the_first_stage_after_a_split_is_evaluated_again` | Two rows, after two steps | No recycled stage held; seven evaluations in the next trial; stage 0 equal to one evaluated afresh |
| `test_the_collar_is_not_applied_in_the_split` | Line collar and temporal split | 5.26e-16 against 3.12e-12 |
| `test_an_adaptive_march_with_an_in_stage_absorber_is_the_reference_s` | Line, in-stage temporal absorber, first step a thirtieth of the length | 261 attempts, 2 rejected, the same acceptances on both; least clearance 4.67; final state 1.19e-15 against 3.57e-10; guard 6.8e6 bounds |
| `test_an_adaptive_march_under_the_split_is_the_reference_s` | Line temporal split, first step a twenty-fourth of the length | 43 attempts, 1 rejected, the same acceptances on both; least clearance 11.5; final state 5.71e-15 against 3.42e-11; guard 7.1e7 bounds |
| `test_another_adaptive_absorber_march_is_the_reference_s` | The line collar alone (43 attempts, 2 rejected); a Cartesian 16 × 8 and a plane-wave in-stage march (261, 2 each); a plane-wave split march (44, 1) | The same acceptances; least clearance 3.64 (a landing, on the Cartesian march) and 9.59 (the plane-wave in-stage march) |
| A user's absorbers through the assembly (`test_native_crystal_stage.py`) | A `TemporalAbsorber` over 40 steps; a split over 8 on the plane wave; a collar with a split; a collar alone | In-stage: 3.707e-16 against 3.880e-11, guard 6.27e7 bounds. Plane-wave split: 9.67e-16 against 4.54e-12, guard 5.35e8. Collar and split: 1.97e-15 against 1.25e-11, guard 1.94e8. Collar: 8.19e-17 against 1.17e-11, guard 4.61e7. Every guard is asserted |
| The ledger (`test_native_crystal_stage.py`, GoogleTest) | Twelve configurations in Python, eight in C++ | Each crystal row and `host_problem_arrays` exact against a formula written apart from the code; the total equal to the sum of the source's labelled allocations; planning allocates no view on the host; after upload the host keeps the column weights alone of the seven crystal arrays (`CrystalChecks.TheHostKeepsOnlyTheColumnWeightsAfterUpload`) |
| Refusals | Each consistency refusal, each value refusal, the plane-wave collar, the growing operator, the occupancy | Fires on a lowered assembled problem with one value changed, with its message |

**How an adaptive march is compared.** A rejected or accepted step is a decision, so
the two backends are held to the same decisions and to step lengths within an
estimated tolerance, not to equal steps. The tolerance is an estimate with a stated
margin, not a bound.

- The reference's decisions are replayed through the controller's own functions, and
  the replay must reproduce every step length exactly.
- Each attempt has two sources of departure: the rounding bound of the error norm on
  the reference's own trial, and a drift term, the largest change per metre of
  $\log C=\log e-5\log dz$ over the three accepted steps around the attempt times the
  departure in $z$. They are carried through the controller's update, linear in logs,
  as coefficients over all sources, which gives an estimate $\tau_k$ of the relative
  step departure and $\nu_k$ of the norm's (at most 1.58e-2 and 8.24e-2 on the two
  rows): the first-order worst case under the controller's error model.
- The estimates are used with a margin of 2. The measured first-order worst case is
  1.04 of the estimate.
- Premises, asserted on the reference: every decision (acceptance, each factor against
  its clips, each landing, the step ceiling) is clear of its threshold by more than
  twice its estimate, the "clearance" above being the least ratio, which must exceed
  2 (least over the six marches: 3.64, 4.67, 9.59 and 11.5 on the four closest);
  $\nu<0.1$, without the margin; at least one rejection; at least two distinct
  accepted steps.
- Asserted on native: the same acceptances; each step within $e^{2\tau_k}-1$ and each
  norm within $e^{2\nu_k}-1$ of the reference's; the end within the field bound of the
  attempts; a guard above 1000 bounds. Where $\tau_k=0$ the step check is equality,
  exact by construction: the step is the controller's arithmetic on $dz$ alone.
- Measured: the largest step gap over the six marches is 2.89e-4 of the margined
  estimate (the plane-wave in-stage march).
- The first step is no longer the whole length. From there the premise cannot hold:
  the norm bound of the first two attempts is 3.4e36 times the norm or more.
- Two limits. The step tolerance rests on the controller's own error model
  ($e\propto dz^5$) and on a drift estimated by finite differences from the
  reference's march; the margin of 2 is a choice, not a derivation. And the end-state
  bound is the rounding bound along the reference's steps. It assumes the steps agree
  as measured and is not derived from $\tau$: a backend that used the whole step
  tolerance could fail it without being wrong. The measured departures of the end are
  5.71e-15 at most on the two rows, against bounds of 3.4e-11 or more.

**The energy a split removes**
(`test_the_split_s_energy_removal_is_the_reference_s`; the cutoff row is in the medium
tier). Each backend marches the row's whole schedule.

- The energy is that of §4.4, $E=\tfrac12\varepsilon_0c\sum w_cw_b\lvert a\rvert^2$ with
  the column and bin weights.
- $R=E(\text{masked launch})-E(\text{end})$ is what the whole march loses, on each
  backend. $\Delta R$ is native's less the reference's.
- $R_s=\sum_k\bigl(E(x_k)-E(y_k)\bigr)$ is the split's own removal on the reference, with
  $x_k$ and $y_k$ the states before and after the split of step $k$.
- $S$ is the bound on $R_s$: the energy bound of both states of every step, each at
  that step's field bound, summed (`split_removal_bound`). It is looser than a bound on
  the end state alone, and the `steps` rung already holds the end state. What the check
  adds is the guard in energy.
- Asserted: $\lvert\Delta R\rvert\le S$; the guard $R_s>1000\,S$; and on the line row
  that $R_s$ exceeds 4e-2 of the launch energy.

| Row | Steps | $R_s$ / launch | $R_s/S$ | $\lvert\Delta R\rvert$ | $S$ | $\lvert\Delta R\rvert/S$ |
|---|---|---|---|---|---|---|
| line temporal split | 8 | 4.878e-2 | 2.10e8 | 2.978e-23 | 3.165e-18 | 9.41e-6 |
| cutoff line temporal split | 32 | 1.827e-2 | 5.48e6 | 8.886e-27 | 4.268e-21 | 2.08e-6 |

- The test claims two faults: an absent split and a missing half in the exponent. In
  the last run of the planted faults it failed under both on both rows. It also
  failed, unclaimed, under the pack at $1/n_{to}$, the split on the stored columns and
  the skipped last chunk.
- It does not claim the mask after the split (choice 8). Emulated on the reference, a
  missing mask there moves the removal by at most 961.6 $S$, on the cutoff line.
  Planted natively it failed the cutoff row, with $\lvert\Delta R\rvert$ at 1.41e-19
  against $S=4.27\text{e-}21$. The two figures were not reconciled, and the fault stays
  with the field rungs.
- Before the test existed, native's split was applied outside the repository to the
  reference's own states before each split, on all seven split rows. The removals
  differed by at most 1.723e-5 $S$, with the reference's removal at 3.38e6 $S$ or
  more. That compares the splits on equal inputs; the test above compares two whole
  marches.

**The node pass's term and split** (`test_crystal.cpp`; bounds stated above each test;
arm64, Debug).

| Test | Reference | Bound | Measured |
|---|---|---|---|
| The term of one frequency, $n_{to}=2n_t$ and $4n_t$ | Hand value | 5.15e-14, 5.86e-14 | 1.27e-16, 6.54e-17 |
| A collar alone at one node of 9 × 12 | Hand value; the transposed node must miss by 1000 bounds | 9.41e-14 | 2.80e-15; transposed 2 |
| Collar and temporal parts add | Each part, and direct sums; the product form must miss by 1000 bounds | 5.02e-13, 1.672e-13 | 3.74e-16, 1.68e-15 |
| The term at the node, not the column | Direct sums on a line with a k-asymmetric input; per-column sums differ by 0.165 | 9.79e-14, 1.12e-13 | 9.93e-16, 1.12e-15 |
| The term with a tail chunk, 16 and 108 nodes | One chunk; then the source pass's scratch against a source without absorbers | 7.11e-14 | 0 and 0 in the run recorded; the scratch bit-identical |
| One node against a 3 × 4 grid with one column | Native, and direct sums | 9.61e-14 | 2.92e-16, 2.70e-16 |
| The split of one frequency | Hand value | 5.66e-14 | 7.88e-17 |
| The split at the node, not the column | Direct sums | 7.93e-14 | 1.08e-15 |
| The split with a tail chunk | One chunk; direct sums | 5.68e-14 | 0 in the run recorded; 1.24e-15 and 2.26e-15 |
| Two splits of different steps | Direct sums, each step's own factor | 1.585e-13 | 2.01e-15 |
| An absorber evaluation and a split allocate nothing | Kokkos allocation callback | No allocation of 1 B or more | 0 |

**Independent models.**

- A NumPy model of the reference's term, written from the reference and not from the
  C++, against values dumped from the C++ on a 3 × 4 grid with a tail chunk: 7.7e-17
  to 4.0e-16 of the peak over four cases. With the grid's axes transposed the model
  differs by 0.70 or more of the peak.
- A model of the split from explicit transform matrices, without a library FFT, on a
  random state with content off $M$, over five rows: it agrees with the reference
  within 1.7e-14 and with native within 1.7e-14, which is the model's own rounding;
  native agrees with the reference within 6.0e-16. Native is exactly zero off $M$. A
  second split on the same workspace at three times the step agrees likewise.
- An independent release build of the split's commit passes the route's Python tests
  (366) and reproduces the stored-column, recycled-stage and mask figures of
  *Findings*.
- On the reference alone, at a7a8f5ea: a NumPy model of the term and of the split
  agrees with the reference within 3.96e-16 of the peak (the term) and 2.36e-16 (the
  split). The power-rate identity $-2\,{\rm Re}\langle a,T\rangle/\langle a,a\rangle=
  \sum\text{rate}\,E^2/\sum E^2$ holds to 13 digits (578.108 1/m on both sides). One
  split removes $\sum(1-e^{-\text{rate}\,dz})E^2/\sum E^2$ of the energy, 7.18859e-3,
  within 5e-10 relative.
- The two schemes are different discretisations and are not expected to remove the
  same energy. Over the whole march the in-stage scheme removes 4.945e-2 of the launch
  energy and the split 4.878e-2, on the line, the plane wave and the 9 × 12 grid (each
  within 1e-5 of these). No test equates them.

**Faults planted.** Each was planted in a copy of the tree outside the repository and
built there. "Bounds" is how far the named rung moved, as a multiple of its bound,
rounded down to two digits.

*The last run* is of 28 faults in release builds whose native sources are those of
a7a8f5ea. For each fault the build ran every absorber row's rungs, the 302 tests of the
absorber, stage and seam modules, and the `Crystal` GoogleTests.

- All 28 are detected. 26 move a catalogue row; the row and rung named for each were
  fixed before the run.
- Two change no row and are caught by one test each: the mask before the split, and
  the finish as a product with the mask (*Findings*; choice 7).
- "On the reference" is the same fault emulated on `numpy_ref` when the rows were
  built, where it was. Each native figure had to reach a tenth of it; the lowest
  ratios are 0.28 (the recycled stage) and 0.35 (the transposed collar; whether the two
  transpositions are the same edit was not checked).
- After the run each tree was restored and rebuilt, and gave the unfaulted residuals
  and 302 passes.

| Fault | Row and rung | Bounds | On the reference | Also |
|---|---|---|---|---|
| The in-stage temporal factor zero | line temporal in-stage, derivative | 5.1e12 | 5.1e12 | 11 Python tests, 4 GoogleTests |
| The in-stage pack at $1/n_t$ for $1/n_{to}$ | line, $n_{to}/n_t=4$, derivative | 1.4e13 | — | 3.00 times the next fault on this row: the term four times too large, against twice |
| $-\text{rate}$ for $-\tfrac12\,\text{rate}$ | line temporal in-stage, derivative | 5.1e12 | — | 4.7e12 on the $n_{to}/n_t=4$ row |
| The term multiplied by the prefactor | line temporal in-stage, derivative | 8.9e29 | 8.9e29 | `one_step` not finite (a `ConvergenceError`); 17 Python tests |
| The term also written off $M$ | cutoff line temporal in-stage and cutoff line node rate, derivative | 3.9e12; 2.9e12 | 3.9e12; 2.9e12 | the line row's derivative moves too, by 4.3e9 |
| The term added after $e^{-\delta D}$ | line temporal in-stage, `one_step` | 1.0e9 | 1.0e9 | 14 Python tests |
| The volumes filled from the state, not the stage input | line temporal in-stage, `one_step` | 1.0e9 | 1.0e9 | 14 Python tests |
| The collar by stored column (the transverse pair skipped) | line collar, derivative | 1.2e14 | 1.2e14 | 2 GoogleTests |
| The collar's node index transposed | Cartesian 20 × 22 collar, derivative | 6.5e11 | 1.9e12 | 2 GoogleTests |
| The collar multiplied into the timed part | line collar and temporal in-stage, derivative | 3.7e13 | 3.8e13 | `steps` 1.3e14 |
| $1/(n_xn_y)$ missing on the volumes | Cartesian 9 × 12 temporal in-stage, derivative | 4.2e14 | 4.242e14 | 12 Python tests |
| The in-stage term on the stored columns | line temporal in-stage, derivative | 8.8e7 | 8.9e7 | 2 GoogleTests |
| The short last chunk skipped in the term | line temporal in-stage, derivative | 1.7e12 | 1.77e12 | 4 GoogleTests |
| The volumes and the term formed at the first stage only | line collar and temporal split, `steps` | 2.5e7 | 2.550e7 | `one_step` 2.5e7 (2.556e7 on the reference); 14 Python tests |
| The host choice ignores the collar | line collar, derivative | 4.6e12 | — | 7 Python tests |
| The host choice ignores the temporal absorber | line temporal in-stage, derivative | 5.1e12 | — | 10 Python tests |
| The finish as a product with the mask | no row moves | — | not finite | `test_a_long_step_leaves_no_nan_off_the_mask` fails: not finite off $M$ |
| No split | line temporal split, `one_step` | 4.6e9 | 4.6e9 | 11 Python tests, the energy check on both rows among them |
| $e^{-\alpha\,dz}$ on the field, the half missing | line temporal split, `one_step` | 4.6e9 | 4.6e9 | the energy check on both rows; 4 GoogleTests |
| The split's pack at $1/n_{to}$ for $1/n_t$ | line temporal split, `one_step` and `steps` | 6.2e11; 1.5e11 | 6.29e11; 1.566e11 | the energy check on both rows; 4 GoogleTests |
| The split on the stored columns | line and cutoff line temporal split, `one_step` | 8.0e4; 4.7e5 | 8.1e4; 4.7e5 | the energy check on both rows; 3 GoogleTests |
| No mask after the split | cutoff line temporal split, `one_step` | 6.3e8 | 6.36e8 | the line split row's `one_step` moves too, by 3.9e6 |
| A band mask for $M$ after the split | cutoff line temporal split, `one_step` | 6.3e8 | 6.36e8 | every rung of the five split rows whose mask is the band had the unfaulted run's bits |
| No mask before the split | no row moves: all 13 split rungs had the unfaulted run's bits | — | 0 | `test_the_split_masks_a_trial_state_seeded_off_the_mask` fails: 9.745e-4 against 8.615e-14, 1.1e10 bounds |
| The factor from the first call's $dz$ | line temporal split, unequal steps, `steps` | 1.5e9 | 1.5e9 | the adaptive split test as it then was (accepted steps differ by 8.1e-3 against a tolerance of 1e-9); 1 GoogleTest; rows of equal steps: *Findings* |
| The recycled first stage kept across a split | line temporal split, `steps` | 1.5e4 | 5.5e4 | 5 Python tests |
| The short last chunk skipped in the split | line temporal split, `one_step` | 1.6e9 | 1.601e9 | the energy check on both rows; 3 GoogleTests |
| The collar applied in the split as well | line collar and temporal split, `one_step` | 6.3e7 | 6.3e7 | 1 GoogleTest |

*Earlier runs*, each at the commit that built the piece, hold what the last run does not
repeat.

- *The split, at 70125dae.* The rate read time-reversed moves the line row by 3.13e8
  bounds and the Cartesian row by 2.43e8, and fails three GoogleTests. The stored-column
  split and the short last chunk pass on the plane wave, as they must.
- *The node pass's term, at f57ebd01* (seventeen faults, each against the GoogleTests).
  Sixteen fail a named test: thirteen value faults, the smallest by 3.4e10 bounds (the
  branches swapped in the pack); a fault planted in the source pass's own pack, which
  the bit comparison after the term catches; one allocation in an evaluation; the
  volume rule counted for three volumes. Among the value faults: the term's gaps left
  unzeroed (4.1e14 on 16 nodes), the pack at $1/n_t$ (1.9e13), the half missing on the
  temporal factor (1.9e13) and on the collar (1.0e13), the collar multiplied into the
  timed part (6.0e12), the collar at the transposed node (2.1e13), the transverse pair
  skipped (1.0e13), the short last chunk skipped (1.1e12), the rate time-reversed
  (3.6e12). The seventeenth, a tail chunk run with the full chunk's plans, changes no
  value (*Findings*). Two refusal arms had no firing test when the term was built;
  each now has one, and each fails with its arm removed.
- *The ledger* (ten faults). At 84e6a75b: one branch volume counted; the split's time
  rows counted as complex; the collar factor, the split factor or the temporal factor
  left out of the tables; the free route's gaps allocated; the scratch rule dropped.
  At 813270fd: the column weights left out of the host copies; the host copy of the
  node rate, or of the laboratory tensor, kept after upload. Each fails a ledger test;
  each of the last three fails the Python ledger test in all twelve configurations, by
  exactly the bytes of the array, and the GoogleTest.

**Other routes are unchanged, bit for bit.** The first part's check of 38 cases passed
after each commit that changed native code, and last at 813270fd: every case
bit-identical and every earlier ledger row unchanged.

- What makes it reproducible: the check clears the environment of every thread, FFTW
  and package setting and then runs each case on one thread, with calibration off and
  with `SOLPROP_FFTW_PLAN=estimate`. An estimated plan is chosen without timing, so
  it is the same in every process.
- The twenty rows of the first part kept their digests (final field, one trial's
  partials and its stages) from f57ebd01 to 84e6a75b, and the nine in-stage rows kept
  theirs across the split's commit, between like builds. Those digests were taken
  without pinned plans and are reported as observed (*Findings*).

**Shared files touched.** No body of an existing kernel was edited.

| File | What changed |
|---|---|
| `problem.hpp`, `_core.pyi` | One `bool` field with its table entry |
| `general/checks.cpp` | `require_crystal_absorbers` and the ${\rm Re}\,D$ check, both reached only on a crystal problem; `temporal_in_stage` refused on a disabled group; an infinity or NaN printed by name in a refusal |
| `general/trial_split_step.inc` | Six lines: the dispatch on a crystal workspace, before the existing body |
| `general/trial_adams.inc` | The text of one refusal, which every problem with a transverse grid shares (*Findings*) |
| `general/general_workspace.hpp`, `general/setup.cpp`, `general/trial.cpp` | Three declarations; the gap index skipped on a crystal problem (one conjunct); the upload's releases; the column weights in the ledger's host copies, an array that is empty on every other route; comments |
| `_lowering.py`, `backend.py` | The flag; the shared refusal pairs in one helper; the absorber refusals removed; no occupancy on the route |
| `src/solprop/translate/crystal_tables.py`, `crystal_assembly.py` | A comment; the empty-band refusal |

**Counts and checks.**

All on the arm64 CPU build unless a line says otherwise.

- On 70125dae: GoogleTest, 293 passed under `cpu-debug`; the `Crystal` tests pass under
  `cpu-sanitize` with no sanitizer report.
- On fad33096: the whole GoogleTest binary in a release build, 300 passed.
- On a7a8f5ea: the catalogue's 36 crystal rows pass; the route's Python tests (the
  absorber, stage, seam, reference-row and device modules with three neighbours), 713
  passed. The device module's 50 cases skip on a CPU build.
- On 813270fd: the `Crystal` and `GeneralState` GoogleTests under `cpu-debug`, 77
  passed; the route's Python tests with the memory, workspace and proposal tests, 1099
  passed, 53 skipped and 3 expected failures that predate this part; basedpyright 0
  errors, and 0 errors again in an environment without the native package; ruff,
  codespell, clang-format and clang-tidy clean on the files touched.
- Coverage of the two files changed under `src/solprop`: 100 % of statements and
  branches (205 and 64; 163 and 60) from the assembly, tables, problem and envelope
  tests, measured at b3cf0ac2 and again at a7a8f5ea.
- On 46650e46, whose changes since 5f80518a are tests alone: the catalogue's 39
  crystal rows pass, also under random order; the absorber, stage, seam and
  reference-row modules, 481 passed.
- On 9f518024, tests alone again: the catalogue's 39 crystal rows pass; the two
  modules it changed, 213 passed.
- The documentation build passes with this record.
- Not run for this record: the whole default lane, the slow lane, `poe check-native`.
- GCC 14 compiled the library at 5f80518a, for the device run below. It has not
  compiled the two C++ test files as changed after da450af2; they were read for
  shadowed names.

**On a device.** Built for CUDA 13 with GCC 14 on a cluster at five commits, and the
C++ suite run on one NVIDIA A40.

| Commit | Build and lambda-tag check | C++ suite |
|---|---|---|
| 37c57c66 (the checks) | Clean | 262 of 275 passed |
| f57ebd01 (the term) | Clean | 271 of 284 passed, the absorber term's tests among them |
| ed3e30c1 (the stage) | Clean | 271 of 284 passed |
| 70125dae (the split) | Clean | 277 of 290 passed |
| da450af2 (the ledger, the empty-band refusal and the merge) | Clean | 279 of 292 passed |

- In each run the only failures are the two of issue
  [#1016](https://github.com/LupoLab/solprop/issues/1016), which fail on `main` too. The
  record kept holds the totals and the failures only, so it does not say what the
  other eleven are.
- The C++ suite has not run on a device after da450af2.
- **The absorber rows on a device.** At 5f80518a a fresh environment was built with
  GCC 14 and CUDA 13 (`AMPERE86`), and the route's device test
  (`tests/backends/test_native_crystal_gpu.py`) ran on one NVIDIA A40: 50 passed. The
  test lifts the device build's refusal for itself and asserts that each row executes
  on the CUDA build.
  - The rows: the 36 catalogue rows of that commit, the sixteen absorber rows among
    them, and two more with the node chunk left automatic (twins of the 9 × 12 row at
    $n_{to}/n_t=4$ and of the 9 × 12 split row). 140 rung comparisons.
  - The worst residual is 9.556e-4 of its bound (the line collar, derivative). The
    least guard on an absorber row is 6.87e6 bounds (the line collar, `steps`).
  - The two automatic rows report a node chunk of 108, every node, by the device's
    rule. The rows with a stated chunk report it, 7, under the host rule's label; the
    plane-wave rows report 1 by the device's rule.
  - The ledger of twelve configurations holds its device figures exactly. A device
    differs from the CPU build in one row: under the split `absorber_rates` is $8n_t$ B
    larger, 4096 B on the 9 × 12 grid, the line and the plane wave against 2048 B, and
    8192 B against 6144 B with a collar. It is the free route's factor (*Known and
    left*). The plan-growth row read 0 B in all twelve.
  - In the same job the repository's device lane passed: 373 passed and 1 skipped
    under `tests/` (344 and 1 at the end of the first part), 31 passed and 1 skipped
    under `native/`.
- Not run on a device: the commits after 5f80518a, which change tests alone, and so
  the three rows added last and the tests of the zero-rate flag and of the several
  chunks.
- **A device build still refuses the route** outside that test. Lifting the refusal
  is the device qualification's (§6.9).

**Row coverage of §7 after this part.**

| Row | Where validated | Not covered, or the limit |
|---|---|---|
| V-P2 | On the CPU build: the first part's rows, and nineteen absorber rows at one derivative, one step and the steps of each schedule; adaptive marches under both schemes; the energy two split rows lose over their schedules. On one device (CUDA, A40), with the build's refusal lifted by the test: the first part's rows and sixteen of the absorber rows at the same rungs | Each statistic and a short run; the absorbed-energy account; the three absorber rows added last, on a device; the qualification run |

##### Measurements

**Memory.** Native beside the reference's `crystal_ledger`, in bytes, at $n_\omega=129$,
$n_t=256$, $n_{to}=512$ and a node chunk of 7. A dash is a row the backend does not have.

Cartesian 9 × 12 (108 columns):

| Row | No absorber: native | reference | In-stage: native | reference | Split: native |
|---|---|---|---|---|---|
| `crystal_scratch` | 668736 | 668736 | 668736 | 668736 | 668736 |
| `crystal_node_buffers` | 172368 | 430416 | 172368 | 430416 | 172368 |
| `crystal_tables` | 674888 | 687408 | 678984 | 687408 | 678984 |
| `crystal_absorber` | 0 | 0 | 445824 | 445824 | 445824 |
| `crystal_split_rows` | 0 | — | 0 | — | 57568 |
| `crystal_operator` | 445824 | 1337472 | 445824 | 1337472 | 445824 |
| `crystal_prefactor` | 2064 | 891648 | 2064 | 891648 | 2064 |
| `crystal_projection` | — | 445824 | — | 445824 | — |
| `absorber_rates` | 0 | — | 6144 | — | 2048 |

- With an in-stage absorber `crystal_absorber` is equal on the two backends, on the
  Cartesian grid and on the line (66048 B at 16 columns, 132096 B at 32).
- Under the split scheme native allocates and counts the two branch volumes, which the
  split's transverse pair works on (445824 B here). The reference's ledger counts no
  absorber volume there. The reference does hold work arrays of that size during a
  split: the backward transverse transform's result and the forward's, each a new
  state-sized array (`NumpyWorkspace._split`, read in the code). Its ledger's transient
  rows cover one stage's term and evaluation, not the finish. So the difference is an
  omission in the reference's ledger, not a difference between what the backends hold:
  native holds one such volume from construction, the reference two for the length of
  the split.
- The split's rows and plans: 61 664 B of views on a row with $n_t=256$ and chunk 7
  (the rate, the factor and `crystal_split_rows`), 12 320 B on the plane wave. Four
  more plan pairs, whose work areas the plan-growth rows see.
- On the plane wave native's scratch and absorber volumes are 144 B and 96 B above
  the reference's (6336 against 6192; 4224 against 4128): the padding.
- On a device each real row plan holds its own work rows, in no crystal row. Read
  from the code, they are counted in the plan-growth row, measured around planning.
  In the device run that row read 0 B in all twelve configurations, so where those
  work rows are counted is not established.

**Size against the estimate.** Lines across 1e25443d..9f518024, counted from the diff by
kind with a script outside the repository. A line is a comment if it begins with a
comment marker; a Python docstring line counts as code, so the Python figures overstate
code. "Net code" is the code lines added less the code lines removed; "Removed" counts
every removed line.

| Kind | Added: code | comments | blank | Removed | Net code | Net, every line |
|---|---|---|---|---|---|---|
| Native C++ | 634 | 186 | 39 | 57 | 599 | 802 |
| Native Python adapter | 45 | 2 | 6 | 49 | −3 | 4 |
| `src/solprop` | 19 | 4 | 0 | 9 | 10 | 14 |
| C++ tests | 1103 | 208 | 35 | 8 | 1100 | 1338 |
| Python tests | 2961 | 65 | 395 | 199 | 2771 | 3222 |

- This part was estimated at 350 lines of code and 500 of tests when Phase 3 was
  divided, and at 540 and 790 when it was designed.
- **It added 606 lines of code**, 820 counting every line: 256 lines and 1.74 times the
  first estimate, 1.13 times the second.
- **It added 3871 lines of test code**, 4560 counting every line: 7.75 times the first
  estimate and 4.90 times the second.
- Why the code is over: the sibling stage kernels (choice 6); the checks of
  consistency, which the estimate did not have; refusals in the source for a problem
  built by hand; the ledger's rows.
- Why the tests are over: the estimate counted the rows and a handful of tests. Built
  were nineteen rows with asserted premises (1056 lines in their first commit against
  140 estimated), direct-sum references in C++ for the term and the split (610 lines
  against 90 for the term alone), a firing test for each refusal, and the ledger over
  twelve configurations.
- With the first part's 1330, the native code of Phase 3 so far is 1926 lines (the C++
  and the adapter) against §6.10's 650–1050 for the whole SEP, 1.84 times the top of
  the range.

##### Not done and not covered

- **Not covered by this part's evidence:**
  - On a device: the three absorber rows added last, and the C++ suite after da450af2
    (above).
  - The energy removed by an absorber, as a number a user reads: no statistic runs on
    native yet. The energy check compares what two split rows lose over a march, from
    the states; it is not the absorbed-energy account.
  - A bound, in place of an estimate with a margin, on an adaptive march's step
    tolerance, and an end-state bound that allows for steps that differ (*How an
    adaptive march is compared*, the two limits).
  - The split's crossing clamp, which needs the monitor (choice 2).
  - An error in the shared lowering of the rates. Both backends read the same lowered
    arrays; the reference's own rows (V-E3) cover the translation.
  - The Tsit5 pair with an absorber: every absorber row is marched by DOPRI5.
  - An absorber beside the Kerr term on the cutoff rows, which are linear.
  - A collar fault that scales with the beam's overlap, on the line (choice 10).
  - Small errors, as in the first part: the bounds are loose against the residuals.
- **Known and left:**
  - On a device build, a split workspace still allocates the free route's factor,
    $8n_t$ B that nothing reads. It is counted in `absorber_rates`.
  - With the split's dispatch removed, the free route's pass would run on empty rows
    and crash instead of refusing. The tests catch it; a refusal inside that pass
    would edit a kernel other routes use.
  - No fault was planted natively against the tests added last (the three rows, the
    zero-rate flag, the several chunks, the adaptive marches). They rest on their
    asserted guards, and the adaptive comparison on perturbations made in Python: one
    native step off by 1e-2 and one norm off by 20 % each fail it.
  - The plane wave is recognised in the checks as $n_x=n_y=1$, so a collar on a
    one-node grid of another kind would be refused as a plane wave's.
- **Not run:** see *Counts and checks*; Linux and Windows CPU builds and a HIP build
  of these commits, which run on CI.

##### What later parts inherit

- *The statistics parts.* The absorbed-energy account and the split's removal; the
  monitor together with the occupancy and the crossing clamp.
- *The device qualification.* The lifting of the device build's refusal, the three
  rows added last on a device, the long-step test's select on a device, and the real inverse transform's treatment of complex zero and
  Nyquist bins there.
- *The low-storage part and the benchmarks.* The term's and the split's pack and crop
  are plain launches; the duplicated sibling kernels and plan helpers.

##### Questions for the SEP's authors and the maintainers

1. Is the admission of an adaptive march under the split scheme, without the crossing
   clamp while no monitor runs, accepted (choice 2)?
2. Should the reference's ledger count the work arrays of its split step
   (*Measurements*)? §6.8's memory paragraph counts the in-stage volume and not these.
3. This part is 1.74 times its estimate in code and 7.75 times in tests. Should the
   remaining parts be re-estimated on these ratios?
4. Is the comparison of an adaptive march by replayed decisions and an estimated step
   tolerance with a margin of 2 accepted, with its two limits (*Verification*)? The
   rigorous alternative for the end state is an accuracy envelope.

#### The native statistics, monitor and account on field grids (CPU)

This part was drafted by Fable 5.2 (AI) from the code, the tests and the records of
their runs and of independent checks. Every number is as reported when its test was
written or last changed; a number claimed as large is rounded down and one claimed as
small is rounded up. Where an independent run measured a number again, both are given.
It is for the author and the maintainers to check. Section numbers (§) and row
identifiers are those of Part I as accepted on 2026-12-13. Symbols as in the part
before: $M$ is the sample mask, and "a bound" is the rounding bound a test fixes before
the native result is read. $K=\varepsilon_0c/2$; $w_c$ is a column's weight (m², m or
1 by kind) and $w_b$ a bin's energy weight on the coarse time grid ($dt/n_t$ at bins 0
and $n_\omega-1$, $4\,dt/n_t$ between, on a field grid).

This record is not the part's whole report. The counts of the parity catalogue with
this part's rows, the faults planted against the finished part, its size against the
estimate and the runs on a device are not recorded here yet.

##### Scope

- On the native CPU build, on field grids, on the plane wave, the line and the
  Cartesian grid: eleven of the route's twenty statistics, the boundary monitor of the
  time window's edges with a split collar's occupancy and crossing limit, and the
  absorbed-energy account of §6.6 with its record.
- The entry point's admission of `backend="native"` for the runs native can serve.
  With it a user reaches the native route for the first time.

##### Delivered

- **The whole-plane statistics**: `energy`, `branch_energy`, `energy_window`,
  `beam_spectrum`, `spectral_flux`, `branch_spectrum`, `region_spectrum`,
  `product_margin_share` and `absorbed_power`. Each is a sum of $K\,w_cw_b|a_j|^2$ over
  the stored samples. Device kernels form the branch sums per bin, a row per region,
  the energy per column and the energy in band off $M$; the host finishes the
  statistics from one such pass an evaluation. Statistics are taken at the saved planes
  only: periodic ones are refused, as on the reference.
- **The boundary monitor.** Its power is the cycle-averaged one of the reference,
  $P(t)=\tfrac12\sum_cw_c\sum_j|z_{jc}(t)|^2$, $z$ the analytic signal of each stored
  column on the coarse time samples, with no $\varepsilon_0c$. The reading has the
  other routes' layout and goes through their watch unchanged, so the record, the
  warning, the stop and the crossing limit are theirs. Under the split scheme the
  split's sums are formed from the masked state before the factor, and the occupancy
  per walk-off bucket is read with each reading.
- **`analytic_flux`**, $\varepsilon_0c\max_tP$, from the monitor's power pass, with or
  without a bound monitor.
- **The absorbed-energy account**: the node collar and an in-stage temporal absorber
  by a trapezoid of their powers over each accepted step, with that step's own length;
  the split temporal absorber by the energy before the split less the energy after it
  and its mask, the mask's part kept beside it (`mask_after_split`). A power is
  $-\varepsilon_0c\sum w_cw_b\,{\rm Re}(a^*T)$ on $M$, with $T$ the absorber's term,
  which carries half the rate. Native's finish is its accept, so the account commits
  there and holds nothing pending; every load starts it again.
- **The account's record.** `NativeBackend.metadata()` gives it in the reference's keys
  (`node_collar`, `temporal`, `mask_after_split`, `start_powers`, `interpolated`), with
  `interpolated` always false, exactly when the last started run kept the account. The
  driver writes it with each outcome, as it does the reference's.
- **The entry point.** `SimulationSettings` records whether its backend was named
  (a hidden field, outside the resume key, the comparison and a recipe). The route
  refuses a backend left at `"auto"` and admits `"native"` on a field grid when the
  statistics are named among the eleven
  (`solprop.driver.routes.crystal.NATIVE_STATISTICS`, held equal to the native
  adapter's list by a test), `mask_warning` is `None`, the integrator is a Runge–Kutta
  tableau and the controller is unweighted. Anything else is refused with
  `parameter="backend"`, naming what native lacks, what it runs and the remedy
  `SimulationSettings(backend='numpy_ref')`. The same check runs on settings assigned
  to a built simulation.
- **Memory.** Two rows of the native ledger, zero on other routes: `crystal_statistics`,
  $40(n_{modes}+n_\omega)$ B and 56 B more while the account is kept, and
  `crystal_monitor_rows`, $32\,{\rm chunk}\,n_t+8n_t$ B from setup and $32n_t$ B more
  from the first bind. Both are held by every field-grid crystal problem, asked or not.

##### Choices and departures from Part I

*Choices of the build*, each for the author and the maintainers to confirm.

1. **`backend="auto"` chooses no backend on this route**, and a run with the default
   statistics is refused on native, because the defaults include `peak_power_total` and
   `mask_shares`, which native does not evaluate. A silent fall back to `numpy_ref`
   was not built: nothing falls back silently. Cost: a user states the backend and,
   for native, the statistics. A known limit: settings copied with
   `dataclasses.replace` from unnamed ones and given the very backend `"auto"` resolved
   to still read as unnamed.
2. **A mask-share warning level is refused on native**, not ignored: the warning reads
   `mask_shares`. Two tests hold the refusal, at the backend and at the entry point,
   and are to be removed only by the part that builds the diagnostic and takes it at
   every plane under a level.
3. **A resume that keeps the account is refused on native, by name, with the remedy.**
   A native start always loads, and the load starts the account at zero. The record
   native writes is the reference's, and the resume key leaves the backend out, so a
   file native wrote resumes on `numpy_ref`.
4. **The monitor's rows are allocated and planned at setup on every field-grid crystal
   problem**, because a run's plan reaches the workspace too late to plan a transform.
   Cost: the `crystal_monitor_rows` bytes on runs that bind no monitor.
5. **The account's removal under the split is the real signal's energy difference; the
   monitor's is the cycle-averaged share.** They are two numbers on the reference too,
   and are not merged.
6. **Statistics are refused until the warning level is bound**, on native as on the
   reference, and the binding is forgotten when the run's session closes. A second run
   on one backend binds again.

*Differences between Part I and the code*, recorded as found. Part I is not changed
here.

1. §6.5's statistics table lists `energy_window` with the time-domain statistics. Both
   backends form it as a whole-plane spectral sum over half-open frequency windows.
2. The same table gives `analytic_flux` as a time-domain synthesis of the laboratory
   fields. Both backends form it from the branch amplitudes' cycle-averaged power, the
   branch-diagonal flux (Phase 1, *The statistics and output*).
3. §6.5's monitor row reads $\tfrac{\varepsilon_0c}2|a_j|^2$ in the edge cells. The
   monitor's power carries no $\varepsilon_0c$ on either backend; its budgets are
   ratios, so no reading changes.
4. §4.4 names two departures from exact conservation, aliasing and the absorbers. The
   time window on the polarisation is a third (*Findings*, 1; Phase 1 recorded that
   "§4.4 could say so").

##### Findings

1. **The stages change the summed spectral energy at third order where the pulse
   overlaps the polarisation's time window.** The check of the account against the
   energy the march lost failed by 12 bounds on the line row with a split temporal
   absorber (3.9e-17 J/m against 3.2e-18), and the cause is not integrator error.
   - With $U=K\sum w_cw_b|a|^2$, §4.4 gives $dU/dz=-\int dA\,dt\,\mathbf E\cdot
     \partial_t\mathbf P$. The pass multiplies $\mathbf P$ by the fine time window
     $W(t)$. For a fully symmetric tensor $P_i=\partial V_3/\partial E_i$ with $V_3$
     cubic in the field, so $\mathbf E\cdot\mathbf P=3V_3$ and
     $\mathbf E\cdot\partial_t\mathbf P=2\,\partial_tV_3$, and one integration by parts
     over the periodic window gives
     $$\frac{dU}{dz}=-\int dA\,dt\,\frac{dW}{dt}\,V_3(\mathbf E).$$
     It vanishes for a field that is zero where $W<1$, which is the case §4.4's
     invariant covers. The Kerr term gives the same form with its quartic $V_4$. A
     tensor that is not Kleinman-symmetric has no $V_3$ and adds a second trilinear
     term.
   - The row's launch is delayed by 60 fs in a window of 71 fs half-width, so that it
     feeds the temporal absorber, and so sits on the ramp. The test tensor of the
     parity rows is deliberately not Kleinman-symmetric.
   - Measured on the reference, with $X$ the stages' change of $U$ over the run and
     $s$ a scale on the launch's amplitude: $X$ is 3.873e-17, 3.834e-17 and 3.832e-17
     J/m at 8, 16 and 32 steps; $X/s^3$ is 3.873e-17, 9.538e-17, 1.237e-16, 1.407e-16,
     1.509e-16 and 1.519e-16 J/m at $s$ = 1, 0.5, 0.25, 0.1, 0.01 and 0.001. An
     independent run reproduced these and separated the parts, at $s$ = 1e-2 without
     the Kerr term: 1.508e-16 J/m as built; 1.254e-16 with the tensor replaced by its
     symmetric part; no cubic part with the delay removed (a quartic one remains); zero
     to rounding with χ⁽²⁾ off as well. The Kerr term alone is quartic, 7.9e-18 $s^4$
     J/m. The division of the cubic part between the window and the tensor is read
     from that one substitution, not evaluated term by term.
   - The removal itself scales as $s^2$, so the closure is tested at $s$ = 1e-2, where
     $X$ is 2.3e-9 of the account: native's temporal channel equals native's own
     $E({\rm launch})-E({\rm end})$ within an allowance $2cs^3$, $c$ = 1.52e-16 J/m
     measured on this row and asserted as a premise on the reference, plus the rounding
     of the energies. The bound is 3.27e-22 J/m and native's residual 0.46 of it. The
     allowance is measured, not derived.
   - Consequence for a user: `absorbed_energy` and the loss of `energy` agree only to
     this exchange when a pulse reaches the time window's ramp.
2. **Estimate planning does not fix a run's transforms.** A run without a monitor
   differed between two builds by 8.2e-16 of the peak (10 620 of 16 512 samples) under
   `SOLPROP_FFTW_PLAN=estimate`. Each build had loaded its own stored FFTW wisdom,
   which FFTW uses under estimate planning too. With no wisdom loaded
   (`SOLPROP_CALIBRATION=off`, or `SOLPROP_FFTW_WISDOM` at a new path) the two builds
   agreed bit for bit on three rows. The tests that compare bits between runs set
   estimate planning and skip where a wisdom file is in use.
3. **Faults the parity rows cannot see are held by structural tests.** The evanescent
   channel of `absorbed_power`, the end-bin rules and the power summed off $M$ are zero
   or unmoved on every row, because a marched state is on $M$ and the rows' end bins
   are empty. The mask's part of a split's removal moves the account by 944.5 bounds on
   the cutoff line row and by under 0.1 on the others. Each has a named test on a state
   built for it.

##### Verification

Seventeen statistics rows (`tests/backends/crystal_statistics_rows.py`), each compared
on native and the reference at the launch and after its steps; every statistic's bound
is derived from the field bound of its rung. Worst residual over bound:

| What | Rows | Worst | Where |
|---|---|---|---|
| The nine whole-plane statistics | 17, without a monitor | 1.08e-3 | `beam_spectrum` and `spectral_flux`, the plane-wave row, launch |
| The same runs, field rungs included | 17 | 8.2e-3 | a launch field rung |
| The monitor's power | 17 | 1.00e-5 | the plane-wave row |
| $\varepsilon_0c\,dt\sum_tP$ against the energy | the same | 3.38e-3 | the plane-wave row |
| `analytic_flux` | the same | 5.28e-5 | the plane-wave row; exactly 0 on four rows |
| A direct reading, the split sums, the occupancy | line, split | 9.0e-4, 2.9e-6, 1.39e-4 | — |
| `absorbed_energy` after the steps | the absorber rows | 2.18e-5 | Cartesian 9 × 12, split; exactly 0 at every launch |
| The account's record, entry by entry | 15 | 2.3e-5 | `temporal`; `node_collar` 6.9e-8, `mask_after_split` 2.7e-11 (an independent run) |

Two rows are built through the driver and compared at four rungs, the run and its last
plane among them:

| Row | Launch, field | Launch, statistics | Steps, field | Steps, statistics | Run, field | Run, statistics | Last plane, field | Last plane, statistics |
|---|---|---|---|---|---|---|---|---|
| line, through the driver | 7.5e-3 | 2.0e-4 | 6.7e-6 | 7.9e-5 | 5.6e-6 | 7.9e-5 | 5.6e-6 | 7.9e-5 |
| line, split temporal absorber | 5.4e-3 | 1.2e-4 | 2.8e-4 (3.0e-4 in an independent run) | 1.3e-4 | 2.8e-4 | 1.3e-4 | 2.9e-4 | 1.3e-4 |

- **Through the driver.** The default boundary check's monitor runs on native and its
  record is the reference's within the monitor's bounds. A run saved by native and
  stopped after its first quarter resumes on `numpy_ref`: its account is within 4.3e-6
  of a bound, and its final field within 8.7e-5 of one, of an unbroken reference run
  (stopped inside a plane interval in an independent run: 2.0e-6). The same resume on
  native is refused by name and leaves the file unchanged.
- **The monitor's behaviour.** An adaptive march under the split with a monitor takes
  the reference's steps; a fixed schedule the crossing limit would shorten is refused
  in the reference's words; the warning and the stop have the reference's texts.
- **Independent models.** The monitor's power, reading, split sums and occupancy were
  computed again in NumPy with an explicit transform matrix and no shared code, on the
  line split row: native within 5.1e-15 relative for $P(t)$ and 1.4e-15 of $\sum P$
  for the split sums on a state seeded off $M$.
- **Faults planted** in the native code of each piece as it was built: against the
  whole-plane sums 14 killed by a row or a named test and 3 held by structural tests
  alone; against the monitor every one killed, 2 of them by structural tests alone;
  against the account 14 killed, 2 of them by structural or kernel-level tests alone,
  and one (the cycle-averaged share taken as the account's removal) not planted, since
  native has no such number to substitute, and held by a structural test on the two
  cutoff rows. None survived.
- **Other routes.** The check of 38 cases of the other routes passed bit for bit after
  each piece, and their ledger rows are unchanged.

##### Not done and not covered

- The items this record leaves out (above).
- A device: the kernels are written to the device rules; no result on a device is
  recorded here. On a device each accepted split step pays one host round trip for the
  monitor's sums, and the account several synchronisations a step; neither was timed.
- The cost of the monitor's rows and of the account per step on the CPU: not timed.
- A monitor cadence that skips steps on this route; the account with a monitor under a
  rejected step on a Cartesian grid (the line carries it).
- A column weight that is not uniform reaches no row, because the route's validation
  admits none; a kernel-level test with supplied weights holds the layout.
- A scanned crystal run: the scan's memory probe starts a session without binding the
  warning level, so a scan that asks for crystal statistics would be refused there on
  both backends. Read from the code, not run.
- The low-storage finish has no account hook; the march is refused on the route.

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
- 2026-12-10: Part I restructured for readability, after two fresh-context AI reviews of
  its readability and of its definitions (readings for clarity, not reviews against the
  acceptance criteria, so no reviewer is added). Stage 1 covers §1 to §4 and a new
  Appendix A: an overview (§2.2), a glossary (§3.1), a notation table (§4.0), the theory
  reordered so that each quantity is defined before it is used, the intermediate steps of
  the derivations written out, the focused-beam reference solutions moved to Appendix A,
  and the dated check statements moved to the check log below. No design decision,
  number, refusal, test or limit changed. One displayed equation changed: the symbol
  $S_j$, used once, was dropped from the source-identity display (§4.4). Symbols were
  renamed to remove clashes (table below). Three statements were made more exact: the
  conversion of a quoted $n_2$ on an extraordinary branch is "in error by a relative
  amount of order $\rho^2$", where the text said "exact only to order $\rho^2$"; the
  Kerr envelope products are listed in full, including the doubly conjugated ones; and
  §4.6 now says that the rectified (zero-frequency) part of $P_z$ is omitted too, and §7
  and Q3 say that the slab reference states whether it includes it. Stage 2 covers §5 to §13.
  The material that stage 1 moved out of §4 is placed: the material inputs, the
  phase-matching helper's algorithm, the carrier-lattice rule and the mask diagnostic's
  warning rule in §5, the mode solver's rules and the gauge and labelling rule in §6, and
  the test instructions in §7. Section 6 is renumbered, with the gauge and labelling rule
  (§6.3), the kernel form of the linear operator (§6.4) and `absorbed_power` (§6.6) in
  subsections of their own. The contract changes are listed once, in §9, as C1 to C10. The
  verification table is split into eight tables, and each test has an identifier and the
  phase that §11 names for it. The alternatives are grouped, and the phases and the open
  questions are given in a fixed form. In §5 to §13 no displayed equation, number, design
  decision, refusal, test, limit or citation changed. Four statements were made more
  exact. The split collar's buckets are formed from the magnitude of
  $\partial_\omega{\rm Im}\,D$, which is minus the group delay per length relative to the
  frame, where the text called $\partial_\omega{\rm Im}\,D$ the group delay. Q3 and the
  slab-reference text of §7 now say that the rectified part of $P_z$ is omitted and that
  the reference must say whether it includes it. The ten tests that §11 names in no phase
  are marked with a dash and listed in §11. The ten tolerances that the former table did
  not give are marked with a dash. Section, symbol and test maps are below. A third stage
  corrected the restructured text after four further AI readings (two for preservation of
  the former text, one of the physics, one for readability) and shortened it. It moved
  the glossary of terms first needed in §5 or later and the table of existing facilities
  to Appendix B, the expansion of the Kerr products to Appendix C and the notation table
  to Appendix D, and it collected the tolerances and margins that have no
  value yet in one table (Appendix E). The following are the only changes to the content of the
  former Part I in the whole restructure. (a) The symbol $S_j$ was dropped from the
  source-identity display. (b) Three wordings were corrected: the $+3/4$ of the two-tone
  Kerr case is the imbalance of the sum
  $\sum\omega\,{\rm Im}(\widetilde{\mathbf E}^*\cdot\widetilde{\mathbf P})$ and not an
  energy rate; $\partial_\omega{\rm Im}\,D$ is minus the group delay per length; and the
  conversion of a quoted $n_2$ is in error by a relative amount of order $\rho^2$. (c) Two
  numbers of Appendix A were made exact: the maximum of the large-walk-off form is
  $0.712/B$, with the $0.714/B$ printed in [18] kept beside it, and the optimum of the
  focusing integral is at $\Delta kL=-3.2$ in the sign used here, where the text gave
  $|\Delta k|L$. (d) Explanations were added: the glossaries, the notation tables, the
  intermediate steps of the derivations, the example of a forward root with negative
  $k_z$ (§4.2), the definition of the walk-off angle (§4.7), the statement that the
  amplitudes of the general coupling of §4.11 have their linear phase removed and that the
  coefficient is halved for SHG, and the definitions of terms of the code taken from the
  design pages. Also added: the overview of §2.2 and the summary of §4.12; the general
  anisotropic coupling of §4.11 written as an equation, with its isotropic reduction and
  $d_{\rm eff}$ as a contraction, where the text had only the sentence that the coupling
  is the projection of §4.3 (none of the three reviews above saw this equation; a
  fresh-context check on 2026-12-10 confirmed it numerically); the statements of units and
  of where the grid's measure enters (§4.0, §4.4, Appendix D), taken from the design
  pages; and the reason why the anchor's sign is not taken from the eigensolver (§6.3),
  taken from point T2 of the additional review. Two gaps of the earlier text are now
  stated as gaps: the angle convention of `CrystalOrientation` (§5.2), and who decides
  Q3, Q4, Q8 and Q9 (§12). (e) One open point is new: the zero-frequency (rectified) part of $P_z$
  drives a field that the model omits and whose size has not been assessed (§4.6); the
  slab reference states whether it includes it (§7, Q3). (f) Estimates made during the
  restructure are recorded in the check log below and are not part of the proposal.
  (g) Points that the former text leaves open are now said to be open: the thresholds of
  Appendix E, the tolerances marked with a dash in §7, and the tests whose phase is to be
  confirmed (§11). No other equation, number, test, limit or decision changed.
  Drafting agent Fable 5.2.
- 2026-12-10: Two points of an automated review of the pull request (Codex, on commit
  d640b590) addressed. The birefringence check of §6.3 compared signs at the band edges
  only, which misses a tangency and a pair of crossings; it now searches each
  principal-index difference over the band, with the sampling density and tolerance
  left open. The large-walk-off form quoted for V-N3 is the Cartesian one; the line
  geometry has $\sinh^{-1}\xi$ in place of $\tan^{-1}\xi$ (Appendix A.3, §7), checked
  numerically by the drafting agent (Fable 5.2): the walk-off average maximised over
  $\sigma$, times $B$, at $\xi=2$ is 0.890, 0.898, 0.901 on the line at $B=8,16,32$
  against 0.905, and 0.686, 0.690, 0.692 on the Cartesian geometry against 0.694. Not
  covered by the reviews below.
- 2026-12-10: A third point of the same automated review (on commit 0636c5fc)
  addressed: the general statement of the large-walk-off limit added in the previous
  entry had the prefactor $\sqrt\pi/(2B\sqrt\xi)$, twice the correct
  $\sqrt\pi/(4B\sqrt\xi)$ that follows from the $1/(4\xi)$ of $h$ and the Gaussian
  integral $\sqrt{\pi\xi}/B$. The two explicit forms were already right.
- 2026-12-10: Phase 0 (mathematical qualification) implemented on
  `feature/sep-0008-quadratic-crystal-optics`, stacked on this draft before acceptance at
  the request of the contributor revising this SEP; its report is in Part II, with
  eighteen proposed changes to Part I (F1 to F18) and new open questions Q10 to Q15. Part
  I is unchanged. Report drafted by Opus 5.5 (AI).
- 2026-12-11: Part I revised to apply the decisions on the findings F1 to F18 of the
  Phase 0 report (Part II) and on Q3 and Q4. The changes were decided by Chris Brahms,
  the contributor revising this SEP, and drafted by Claude (Opus 5.5), an AI. By finding:
  - F1, F2: the forward–backward separation is signed, and the cutoff fraction covers an
    evanescent forward root (§4.5, §6.1 rule 1, Appendix E).
  - F3: the forward pair is flux-orthonormal by construction; the claim that backward
    error times condition number bounds the source identity is corrected, and V-A2's
    per-branch tolerance carries $\max(1,\lVert K\rVert/{\rm gap})$ (§6.1 rule 4; V-M1,
    V-M2, V-M5 and V-A2 in §7).
  - F4 to F7, F13: the uniaxial pair is exempt from the birefringence refusal; every sign
    change is a zero; every interval is searched; the refusal at a biaxial equal-index
    frequency is stated as conservative; part 1 must pass first (§4.5, §6.3).
  - F8 to F11, F18: signs of $\Delta k$ against a rounding bound $\sigma$, the
    tolerance's roles, critical points at interval ends, the endpoint rule and its
    dependence on scan density, the returned group delays and angular sensitivity, and
    the labels as root order with polarisation-following labels from Phase 1 (§5.1, §5.4,
    §6.3 part 2, Appendix E).
  - F12: the anchor's refusal covers the components up to the deciding one (§6.3 part 3).
    F14: V-G1's tolerance is exact (§7).
  - F15 to F17 and Q4: the size of the wrap jump per term; moving $\omega_0$ needs a
    collar, and an envelope grid without one is refused; the frame keeps the physical
    carrier (§4.9, §5.5, Q4).
  - Q3: the omitted longitudinal feedback stays a stated limitation, with Phase 0's
    measured rate, a Phase 1 diagnostic and the follow-up #1008 (§2.4, §3.4, §4.6, §5.6,
    Q3).
  - Also: exactly three permittivity models and `CrystalMedium.uniaxial` (§5.2, §5.3);
    `CrystalOrientation.from_wave_normal` with its convention and references 19 and 20
    (§5.1, §5.2, §13); the solver's symmetric positive-definite permittivity (§6.1);
    threshold defaults and the helper's length argument (§5.4, §5.5, Appendix E); the
    slab reference's scope (§7); Phase 1's added items and a pointer to the Phase 0
    report (§11).
- 2026-12-11: Part I revised to record the decisions for the Phase 1 build. They were
  taken by Chris Brahms, the contributor revising this SEP, as decided for this build, to
  be re-worked if required; the maintainers' confirmation is still to come. Drafted by
  Claude (Opus 5.5), an AI. By decision:
  - Plane waves (Q1): a separate plane-wave grid class, not a one-column line geometry,
    reversing the recommendation of 2026-12-10, which is kept as superseded (§3.1, §5.1,
    §6.4 item 7, §6.5, §9 C8, §11, Q1).
  - Q2, Q5 and Q6: the recommendations taken forward (§12).
  - The equal-flux normalisation taken forward (§9).
  - Transverse products: no padding; admission with a margin, the two-thirds and
    one-half limits, the refusal of a launch beyond the margin and a reading of the share
    outside it; the closure of #216 (§3.4, §5.5, §6.7, §6.8, Q4, Appendix E).
  - The dense operator stores its coefficient arrays, three state volumes in all; the
    memory table recomputed without the padded scratch (§6.4, §6.8).
  - The output schema change rides with the crystal route alone; the simulation kind
    `"crystal"` (§5.6, §9).
  - `absorbed_energy` confirmed (§6.6, §9 C10); V-E2 and V-E3 adopted in Phase 1 (§7,
    §11).
  - Also: the drafting agent added to the header.
- 2026-12-11: Phase 1 report begun in Part II, with its first part, *Physics
  follow-ups*: the sample mask, branch tables that record $\omega$ and $\mathbf q$, the
  stated uniaxial case, the revised anchor rule, polarisation-following labels, the
  phase-matching helper's length, curvature and labels, and the estimate of the omitted
  longitudinal feedback, with six choices and the findings against Part I. Part I is
  unchanged. Drafted by Opus 5.5 (AI).
- 2026-12-11: Phase 1 report continued in Part II with its second part, *The seam*:
  the thresholds and frame, the plane-wave grid, `CrystalRoute` and `CrystalTables`, the
  branch tables in tiles, the dense operator and prefactor, the contract checks,
  `assemble_crystal` and the test builder, with twenty choices, the findings against
  Part I (the cutoff fraction as a maximum angle, the sign rule's tilt limit, memory and
  time) and the statements of Part I that could not be built as written. Part I is
  unchanged. Drafted by Opus 5.5 (AI).
- 2026-12-12: Phase 1 report continued in Part II with its third part, *The reference
  pass*: the quadratic source pass of the reference backend, the sample mask and the
  absorbers on the branch amplitudes, the integrators, the memory ledger and node chunk,
  the off-mask diagnostic and the energy functions, with the validation rows that need no
  statistic, fifteen choices and the findings against Part I (the temporal absorber per
  laboratory node, `"auto"` under the low-storage march, content off the mask, the
  diagnostic's weighting, memory). Part I is unchanged. Drafted by Opus 5.5 (AI).
- 2026-12-12: Phase 1 report continued in Part II with its fourth part, *The statistics
  and output*: the crystal statistics and their refusals, `absorbed_energy` and its
  account, the mask and product-box readings with the warning, the boundary monitor on
  the branch power, the crystal record and output schema 4, and the reader of a crystal
  file with every other reader refusing one, with the validation rows V-E1 (remainder),
  V-E2, V-E3, V-E6, V-G1 and V-G2 (output) and V-G5, nineteen choices and the findings
  against Part I (the monitor's cycle average, the stored field map, V-E2's
  configuration, what the medium check cannot tell apart). Part I is unchanged.
  Drafted by Opus 5.5 (AI).
- 2026-12-12: Phase 1 implemented; its report is in Part II, completed with its fifth
  part, *The entry point and the closing record*: the launch, `Simulation.from_crystal`,
  the construction report, resume, the session names, the validation rows V-A5, V-E4
  and V-G3 through the public constructor, V-G4 at the launch builder, V-N2, V-N3,
  V-N7's controller clause, V-N8 and V-N9 in a run, the convergence ladders, the manual
  page and the tutorial;
  then the departures from Part I across the phase, the findings (among them a
  backward-harmonic cascade that §4.6's feedback estimate omits), the row coverage of
  §7, sixteen proposed corrections to Part I and what Phases 2 and 3 inherit; then
  the measurements of Appendix E's thresholds, the open questions and §6.8's costs, as
  readings and rule outputs, with no threshold given a default, as decided for this
  build. Corrections to the fourth part's record.
  Part I is unchanged and the status stays Draft; the maintainers' confirmation is
  still to come. Drafted by Opus 5.5 (AI).
- 2026-12-12: Amendments after the closing record, decided by the SEP's author group:
  the crystal launch matches the free-space route (rescaled to its request, the
  spectrum outside the band cut, the launch budget optional with the free route's
  rounding share as its default) and the reported feedback index includes the
  backward-harmonic cascade; with corrections from a check of the record. Part I is
  unchanged. Drafted by Opus 5.5 (AI).
- 2026-12-12: Phase 2 report begun in Part II with its first part, *Kerr on field
  grids*, built in two parts as decided by the SEP's author group: one build of the
  branch tables, a memory check before the launch is realised, and the isotropic
  instantaneous Kerr term on the plane-wave, line and Cartesian grids of the reference
  backend, with its admission rules (strict in time and across the transverse axes),
  record and resume, its statement in the report, the summary and the output, and
  `band_weights` for Q9; the validation rows V-K1, V-K2 in a run on a field grid and
  V-K4, and V-E5 and V-M6 with the Kerr term; the decisions and the choices of the
  build, the findings (among them V-K4's full leading term), the measurements, twelve
  proposed corrections to Part I and what the second part of Phase 2 and Phase 3
  inherit. Part I is unchanged. Drafted by Opus 5.5 (AI).
- 2026-12-13: Phase 2 report continued in Part II with its second part, *Envelope
  grids*: the crystal route on envelope grids on the reference backend, with the carrier
  moved onto the frequency lattice, the envelope products of the χ⁽²⁾ tensor and the
  Kerr term with strict temporal rules, the launch, the assembly, the pass, the
  statistics, the record and the readers; the validation rows V-K2 on an envelope grid,
  V-K3 and V-P1 in two forms, and V-E5 on envelope grids; the measurement of Q4's $r^2$
  case; the measurement of an envelope grid's cost against a field grid's; the decisions
  and the choices of the build, the findings, ten proposed corrections to Part I and
  what Phase 3 inherits; and two corrected sentences in the first part's account of
  which of its later commits change validation, the table holder's copies and the `-0.0`
  normalisation (none changes what a run computes). Part I is unchanged. Drafted by
  Opus 5.5 (AI).
- 2026-12-13: `main` merged into the implementation branch. Part II notes, dated, that
  the crystal's sample mask now reaches the split collar's walk-off reading as SEP 55's
  per-channel `active` band instead of the `admitted` keyword, which was removed, and
  records in a closing section what else the merge changed for the route. Part I is
  unchanged. Drafted by Opus 5.5 (AI).
- 2026-12-13: Human review by Chris Brahms, the contributor revising this SEP: the SEP
  read and approved as it stands, with no findings recorded. Chris Brahms added to
  **Reviewers**; review status `Reviewed`. The lifecycle status stays `Draft`: acceptance
  is the maintainers'. This entry was written by Claude (Fable 5.2), an AI, at the
  reviewer's instruction.
- 2026-12-13: A point of an automated review of the pull request (Codex, on commit
  e458328c): the optimum of Appendix A.1, 1.068 at $L/b=2.84$, is the Cartesian one, and
  V-N2 also runs on the line. Appendix A.1 now restricts the optimum, the factors of the
  asymmetry and the two cautions to the Cartesian integrand and gains an item for the
  line: its Gouy surplus, its deep-focus limit, its closed form at zero mismatch and the
  absence of an optimum at a finite $L/b$. Note 1 of §7 (the V-N2 set-up) says so too.
  The line's numbers were computed by quadrature for this revision. No test's reference
  changes: V-N2 evaluates $J$ by quadrature with the integrand of its geometry. Drafted by
  Claude (Fable 5.2), an AI, after the human review recorded above.
- 2026-12-13: Part I revised to apply the corrections proposed by the implementation's
  Phase 1 and Phase 2 reports: 38 items, 14 of them with the wording amended after a
  re-check against the code with `main` merged. Four repeated statements were brought
  into line with them: the feedback estimate stored and built is the total with the
  backward-harmonic cascade (§5.6, §11); the envelope collar's rule (§5.5); the
  third-harmonic switch, which the route does not have, no longer listed as refused
  (§5.5); and `CrystalThresholds` counted as a fifth object (§5.1). Appendix A.5 was
  added with the derivation of the leading non-paraxial correction to focused SHG. The
  proposals and their evidence are in Part II of the implementation branch's copy of
  this SEP. Sections changed: §4.0 (notation), §4.5, §4.6, §4.8, §4.9, §4.10, §5.1 to
  §5.3, §5.5, §5.6, §6.5, §6.7, §6.8, §7, §8, §11, Q4 and Q9 (§12), Appendices A (A.1,
  A.3, A.5), D and E. Drafted by Claude (Opus 5.5), an AI; the derivation of Appendix
  A.5 by Claude (Fable 5.2), an AI. These revisions follow the human review recorded
  above, which read Part I before them.
- 2026-12-13: Part I brought into line with itself and the implementation in seven
  places, with no change of design: the example of §5.1 states the medium's
  `symmetry_tolerance`, the thresholds and the grids; the list of `CrystalTables` in
  §6.5 names the seventeen fields each item covers; the Phase column of §7 and the list
  of §11 give V-E5 and V-M6 their part in Phase 2; Q4 (§12) says once what was measured;
  Appendix E names the thresholds that are required arguments and the one with a
  default; the monitor table of §6.5 says the boundary monitor watches the time
  window's edges on a field grid and none runs on an envelope grid; and §5.5 lists the
  settings, statistics and readers that refuse a crystal run or its file. Drafted by
  Claude (Opus 5.5), an AI.
- 2026-12-13: Accepted by John Travers in pull request
  [#1015](https://github.com/LupoLab/solprop/pull/1015); Part I is frozen from here. Status
  `Accepted`; review status `Reviewed`, by Fable 5.2 and GPT-6 (AI) and Chris Brahms
  (human). Recorded by Claude (Opus 5.5), an AI.
- 2026-12-13: Part I records three decisions for Phase 3, taken forward by Chris Brahms,
  the contributor revising this SEP, as decided for this build, to be re-worked if
  required; the maintainers' confirmation is still to come. They belong to the text
  accepted in the same pull request. Phase 3 builds the route on native for CPU and for
  the device builds (CUDA, HIP), a device build refusing the route by name until V-P2
  has passed on a device in a qualification run on a cluster; `Final`'s condition is
  unchanged (§1, §2.3, §6.9, §7 V-P2 and its note 2, §11). Phase 3 builds field grids
  first, native refusing an envelope grid on the route by name until a later part of the
  phase (§11). Q8: dense tables, a run that does not fit refused by the memory check at
  construction, compression and tiled recomputation not built (§6.8, §11, Q8 in §12).
  Drafted by Claude (Opus 5.5), an AI.
- 2026-12-13: The second of those decisions is corrected in §11, §6.9 and note 2 of §7:
  envelope grids on native are deferred beyond this proposal and tracked in an issue,
  not built in a later part of Phase 3. Native builds the crystal route on field grids
  and refuses an envelope grid on it by name, and `Final` needs backend parity on field
  grids only. The earlier wording misstated the decision of Chris Brahms; the
  maintainers' confirmation is still to come. Drafted by Claude (Fable 5.2), an AI.
- 2026-12-13: §6.8's count of the state volumes held by the default Runge–Kutta march is
  corrected from an estimate of about nine to the counts read from the two backends,
  eleven beside the state on `numpy_ref` (Phase 0's memory ledger) and thirteen on
  native (its workspace's allocations), and the stepper column of the table follows.
  Drafted by Claude (Fable 5.2), an AI.
- 2026-12-13: §7 names what sets the tolerance of the nine tests whose entry was a dash
  (V-A4, V-A5, V-L4, V-N5, V-N6, V-N7, V-N8, V-K3, V-E4), as SEP 0 requires of an accepted
  proposal. Each entry is the source that the test built in Phases 0 to 2 uses. The
  omission was raised in review of pull request #1015. Drafted by Claude (Fable 5.2), an AI.
- 2026-12-13: V-A5's tolerance is exact for the tables and, for the run on them, exact on
  `numpy_ref` only; a backend whose transform plans can differ between runs is held to
  V-P2's parity bound (§7). Raised in review of pull request #1015. Drafted by Claude
  (Fable 5.2), an AI.
- 2026-12-13: §6.5 and §6.8 corrected against the implementation as built. The temporal
  absorber acts at each node of the transverse grid, not per transverse column (§6.5,
  group 3), as Part II's Phase 1 report already says; a step under the split-step
  temporal absorber has seven evaluations on native too (§6.8); and an absorber that acts
  inside the stage holds one more state volume, which the memory paragraph now counts
  (§6.8). Found while designing the native absorbers. Drafted by Claude (Fable 5.2), an
  AI.
- 2026-12-13: Implementation recorded as in progress, on
  `feature/sep-0008-quadratic-crystal-optics` in pull request
  [#1014](https://github.com/LupoLab/solprop/pull/1014). Phases 0 to 2 were built on that
  branch before acceptance and are reported in Part II; Phase 3 (native, CPU and device
  builds; field grids) is next. Recorded by Claude (Opus 5.5), an AI.
- 2026-12-13: Implementation updated: Part II reports the first part of Phase 3, the
  native CPU stage on field grids; absorbers, statistics, the default run, the
  low-storage march and the device qualification are still to come. Recorded by Claude
  (Opus 5.5), an AI.
- 2026-12-13: Implementation updated: Part II reports the second part of Phase 3, the
  native absorbers on field grids on the CPU build (the node collar and the temporal
  absorber inside the stage, the split-step temporal absorber at the laboratory nodes,
  adaptive stepping under both, and their ledger rows); statistics, the monitor, the
  absorbed-energy account, the default run, the low-storage march and the device
  qualification are still to come. Recorded by Claude (Fable 5.2), an AI.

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

### Check log moved from Part I — 2026-12-10

The statements below say who checked what, and when. They stood in Part I until the
restructure of 2026-12-10 and are recorded here unchanged in substance, each under the
section of the restructured Part I that it concerns. The labels R, S and T refer to the
reviews above.

- **§4.2, the 4×4 system and $C$.** The drafting agent re-derived these from
  $\nabla\times\mathbf E=i\omega\mu_0\mathbf H$ and
  $\nabla\times\mathbf H=-i\omega\mathbf D$ on 2026-12-01; they agree with the earlier
  draft.
- **§4.4, the source identity.** Derived by the reviewer (R3), and confirmed numerically
  for a rotated biaxial tensor at oblique $\mathbf q$; the isotropic case gives the scalar
  limit.
- **§4.4, the maps are real.** Checked by the reviewer (S6) on 2000 random biaxial samples
  with $|\mathbf q|$ up to $0.7k_0$.
- **§4.5, the mask and energy conservation.** The first AI review, R6, said that the mask
  breaks energy conservation; the re-review's S2 corrected it, with a numerical check in
  which 87 % of the source fell off the mask and energy was conserved to rounding.
- **§4.6, longitudinal feedback.** The additional AI review (T5) gave the isolating case
  ($\chi^{(2)}_{zxx}$ only). The statement that the omitted term is in general a local,
  Kerr-like $\gamma^2/\varepsilon_{zz}$ phase is the drafting agent's estimate.
- **§4.6, estimates made during the restructure, not part of the proposal.** They concern
  the isolating case of §4.6, with $E_x=\tfrac12(Ae^{-i\omega t}+{\rm c.c.})$, and they
  compare each omitted term with the Kerr phasor
  $\tfrac34\varepsilon_0\chi^{(3)}|A|^2A$ of §4.10. *The $2\omega$ route.* The part of
  $P_x$ at $\omega$ that the field $E_z(2\omega)$ produces is the phasor
  $-\tfrac{\varepsilon_0\gamma^2}{2\varepsilon_{zz}(2\omega)}|A|^2A$, which acts like a
  local Kerr term with
  $\chi^{(3)}_{\rm local}(2\omega)=-2\gamma^2/[3\,\varepsilon_{zz}(2\omega)]$.
  *The rectified route.* $P_z$ also has a part at zero frequency,
  $\tfrac12\varepsilon_0\gamma|A|^2$. It drives a quasi-static $E_z$, which mixes with
  the pump and gives $\chi^{(3)}=-4\gamma^2/[3\,\varepsilon_{zz}(0)]$, where
  $\varepsilon_{zz}(0)$ is the permittivity at the rectified frequency. That frequency
  lies outside the range of the optical material models, so the size of this contribution
  in a real crystal was not estimated. *Both routes.*
  $\chi^{(3)}_{\rm local}=-\tfrac23\gamma^2\,[1/\varepsilon_{zz}(2\omega)+2/\varepsilon_{zz}(0)]$.
  The rectified route is $2\varepsilon_{zz}(2\omega)/\varepsilon_{zz}(0)$ times the
  $2\omega$ route. *The cascade.* The cascaded phase of §4.11, for a process with
  coefficient $d_{\rm eff}$, mismatch $\Delta k$ and harmonic wavenumber $k_2$ and index
  $n_2$, corresponds in the same way to
  $\chi^{(3)}_{\rm casc}=-4\omega_2d_{\rm eff}^2/(3n_2c\,\Delta k)$. The ratio of the
  $2\omega$ route to the cascade (local over cascaded) is
  $\tfrac{\gamma^2}{2d_{\rm eff}^2}\,\tfrac{\Delta k}{k_2}\,\tfrac{n_2^2}{\varepsilon_{zz}(2\omega)}$.
  *Conditions,* from the AI reading of the physics on 2026-12-10, which verified the
  formulas above with its own scripts: the results hold for a plane wave; at exactly zero
  frequency the rectified route assumes the open-circuit condition $D_z=0$ (an isolated
  slab), which Maxwell's curl equations do not give there; and the tensor is taken as
  dispersionless, so that the same element $\gamma$ couples the quasi-static field to the
  optical one. *Not verified.* Two remarks of the same reading were not verified by
  anyone: that for a beam the static field depends on the shape of the polarised region
  (the reader's own judgement), and that in a real crystal the electro-optic coefficient
  has an ionic part and is not the optical $\gamma$ (from the reader's memory, with no
  source opened). The restructured §4.6 at first also called the $2\omega$ term
  "self-defocusing"; that word is not in the proposal.
- **§4.7 and the phase-matching helper (§5.4).** The synthetic uniaxial case
  with a tangential root is the additional AI review's.
- **§4.10, the nonlinear index.** The drafting agent derived the conversion on 2026-12-01
  from the phasor of $(\mathbf E\cdot\mathbf E)\mathbf E$ at $\omega$,
  $\tfrac34\varepsilon_0\chi^{(3)}|A|^2A$.
- **§4.10, the full cubic.** The additional AI review (T1) showed the pairing with two
  tones at $\omega$ and $3\omega$.
- **§4.11, the plane-wave limits.** The drafting agent re-derived the SHG and OPA
  expressions from the coupled-wave equations on 2026-12-01.
- **The gauge and labelling rule (§6.3).** The additional AI
  review's T2 showed that propagating the eigensolver's anchor sign alone does not make
  $F_E$ independent of the eigensolver's sign choices.
- **Appendix A.1, the line geometry.** Boyd does not give the line-geometry formulas; the
  drafting agent derived them by the same substitution.
- **Appendix A.1, checks of 2026-12-09.** The drafting agent checked the statements on
  the focusing integral on 2026-12-09: quadrature gives the maximum 1.0677 at
  $L/b=2.838$, $|\Delta k|L=3.255$, and 1.0675 at the quoted point; a direct integration
  of the paraxial undepleted equations on one and two transverse dimensions agrees with
  both power formulas and with the complex on-axis amplitude to $3\times10^{-4}$ at
  $|\Delta k|L=3.2$, where $\Delta k/k_1=8\times10^{-5}$, and to rounding at $\Delta k=0$.
- **Appendix A.3, conversions and the line geometry.** The prefactor of [18, eq. 2.20] is
  in Gaussian units, and the drafting agent converted it. Boyd and Kleinman do not give
  the line-geometry case, and the drafting agent derived it.
- **Appendix A.3, checks of 2026-12-10.** The drafting agent checked the statements on
  $h$ on 2026-12-10. Quadrature of $h$ gives 1.0677 at $\xi=2.838$, and $Bh$ optimised
  over $\sigma$ and $\xi$ rising to 0.706 at $B=16$ with the optimum at $\xi=1.40$. A
  direct integration of the paraxial undepleted equations with a harmonic walking off, for
  $B$ from 0 to 4 and both signs of $\sigma$, agrees with the Cartesian power formula to
  $2\times10^{-6}$ and with the line analogue to $2\times10^{-5}$. One quoted value was
  not reproduced: at $B=2$, $\xi=1.7$ the optimum $\sigma$ is 0.74, not the 0.86 of
  [18, Appendix 4]; $h$ differs by 0.14% between the two, so the maximum is flat and the
  difference does not matter to a test of $h$ at a stated $\sigma$. In the copy of [18]
  consulted, the readings of several equations of the derivation, eq. 2.6 among them, are
  disputed; the formulas used here are from blocks whose readings are not disputed, and
  the direct integration is independent of them.
- **Appendix A, two numbers made exact on 2026-12-10.** The maximum of the large-walk-off
  form $\sqrt\pi\,\tan^{-1}\xi/(2B\sqrt\xi)$ is $0.7120/B$ at $\xi=1.3917$, by a
  numerical maximisation by the AI reading of the physics and again by the drafting agent.
  The former text gave $0.714/B$, which is the number printed in [18, eq. 2.62] (the
  reading of the physics confirmed the printed number in its copy). The same reading found
  that $h$ optimised over $\sigma$ at $\xi=1.392$ is 0.9625, 0.9831 and 0.9920 of the
  limiting form at $B=4$, 8 and 16. The optimum of $|J|^2/(bL)$ is at $\Delta kL=-3.255$;
  at $L/b=2.84$ the value is 1.0675 for $\Delta kL=-3.2$ and 0.024 for $\Delta kL=+3.2$
  (both agents).
- **§4.2, the example of a forward root with negative $k_z$.** The example was added in
  the restructure. The AI reading of the physics confirmed it numerically.
- **Derivation steps added on 2026-12-10.** The drafting agent of the restructure
  (Fable 5.2) checked the steps it added with sympy, NumPy and SciPy scripts. Symbolic:
  the matrix $K$ printed in §4.2 against the six equations above it; $GK$ symmetric; the
  product $GC$ of §4.4; the scalar-limit eigenvectors of §4.3; the phasors of the
  longitudinal-feedback example of §4.6, for the $2\omega$ and the zero-frequency routes,
  and the ratio to the cascade; the two-tone phasors of §4.10 (zero with the full cubic,
  $+3/4$ without the third-harmonic product); the gain, the sinc² prefactor and the
  cascaded phase of §4.11; the trial solutions and both power formulas of Appendix A.1;
  the extraordinary surface of Appendix A.2. Numerical, on a random rotated biaxial tensor
  at oblique $\mathbf q$: two roots of each flux sign; $G$-orthogonality ($5\times10^{-16}$);
  the left eigenvectors and the source identity ($5\times10^{-16}$); real eigenvectors;
  $-\nabla_{\mathbf q}k_z=\mathbf S_\perp/S_z$ to eight digits; the flux of a two-branch
  superposition. Also numerical: a forward-flux root with negative $k_z$ in a tilted
  uniaxial crystal just below cutoff; the flux along $\mathbf k$ of an extraordinary wave
  equal to $\cos^2\rho$ times $\tfrac12n\varepsilon_0c|\mathbf E|^2$; the quadratic and
  cubic envelope expansions of §4.9 and §4.10 against the definition ($10^{-14}$), and a
  6.6 % error when the $e^{+2i\omega_0t}$ terms are left out for an octave-spanning band;
  the Parseval relation of §4.4; the focusing integral (maximum 1.0677 at $L/b=2.838$,
  $|\Delta k|L=3.255$, 1.0675 at the quoted point, 7 % from the deep-focus limit at
  $L/b=10$, $b\Delta k=-2$); and the walk-off average against $h$ at three points on the
  Cartesian and line geometries (equal to six digits). Not checked at that time: the
  large-walk-off form of $h$ (see the entry above) and the equation numbers cited from [5]
  and [18], which no source was opened to confirm.

Statements moved from §5 to §13 of Part I in the second stage of the restructure, on
2026-12-10:

- **§6.2, the state.** A draft before the first AI review said that branch amplitudes need
  "no new linear machinery". R1 corrected it, and Part I then read "The branch basis still
  wins, but not because it needs 'no new linear machinery'".
- **§6.4, the size of the walk-off.** The figure "of order $10^{-2}k_0$" is from the
  re-review (S3): $k_z(\mathbf q)-k_z(-\mathbf q)=0.011\,k_0$ on one branch for the
  re-review's test tensor. The values of that tensor are not recorded.
- **§6.5, the mask after absorbers.** The rule answers the additional AI review's T4.
- **§6.7, the polarisation taper.** The refusal answers the additional AI review's T8.
- **§6.8, the memory table.** The allocation arithmetic is the drafting agent's, of
  2026-12-01, on the pattern that the re-review described (S5).
- **§6.8, coherence lengths.** The drafting agent computed 6.2 µm at 800 nm and 12.4 µm at
  1030 nm from optmat's BBO model [12]. The re-reviewer computed 1.4 µm and 2.3 µm from
  the same models.
- **§6.10, cost.** The first estimate (2200–3300 lines of code) omitted the operator
  admission and the consumers of the former §6.3.
- **§7, test V-K2 (Kerr pairing).** The seeded two-tone case is the additional AI
  review's (T1).
- **§12, Q1 and Q7.** Part I marked Q1's proposal "Proposed in this revision" and Q7
  "Resolved in this revision". Both phrases date from the revisions of 2026-12-01 recorded
  above.
- **§12, Q5.** The isotropic Kerr term was added at the request of the contributor
  revising this SEP.
- **Checks of the second stage, 2026-12-10.** The drafting agent of the restructure
  (Fable 5.2) compared the new §5 to §13 with the former text by script. The one displayed
  equation of the former §5 to §13 is unchanged. All 271 numbers, citations, issue numbers
  and code identifiers of the former text are in the new document; the figures of the
  first cost estimate are now in this log only. The rows of the tables were counted before
  and after: 14 consumers of the former §6.3 (now
  six rows of statistics, four absorber items and four rows of monitors in §6.5), 3 rows
  of the memory table, 6 rows of the cost table, 42 tests in §7 and 12 alternatives in
  §10. The statement on the split collar's buckets was read from the docstring of
  `boundaries.split_rate_buckets` ("Walk-off rates against the frame, s/m, nonnegative").
  No derivation was redone and no source was opened in this stage.

### Section map for the 2026-12-10 restructure

The reviews above cite the sections of Part I as they were numbered before the
restructure. The table gives the new place of each.

| Former section | Now |
|---|---|
| §1 Abstract | §1 |
| §2.1 Use cases | §2.1 |
| (none) | §2.2 The approach in brief |
| §2.2 In scope | §2.3 |
| §2.3 Not in scope | §2.4 |
| §3 Context | §3.1 and Appendix B.1 (new glossary), §3.2 and Appendix B.2 (existing facilities), §3.3 (optmat), §3.4 (issues) |
| §4, opening paragraph | §4.0; the new notation table is Appendix D |
| §4.1 Frames, tensor and contraction | §4.1 |
| §4.2 The two forward modes: the 4×4 system, the forward roots, the independent check | §4.2 |
| §4.2 and §4.3, solver instructions | §6.1 |
| §4.2, degeneracy paragraph | §4.5 |
| §4.3, projection, scalar limit, field map, linear step | §4.3 |
| §4.3, the flux form and the orthogonality of the modes | §4.2 |
| §4.3, source map, equal flux, real maps | §4.4 |
| §4.3, gauge and labelling | §6.3; the domain and the refusal also in §4.5 |
| §4.3, omitted feedback | §4.6 |
| §4.4 Walk-off, dispersion and phase matching | §4.7; the helper's algorithm in §5.4 |
| §4.5 Analytic limits, plane waves | §4.11 |
| §4.5, focused beams | Appendix A.1 and A.2 |
| §4.5, focused beams with walk-off | Appendix A.3 and A.4 |
| §4.6, envelopes and carrier lattice | §4.9; the construction rule in §5.5 |
| §4.6, frame | §4.8 |
| §4.6, sample mask | §4.5; the diagnostic and its warning rule in §5.6 |
| §4.6, resolution | §6.7; the Kerr term's part also in §4.10 |
| §4.7 An isotropic Kerr term | §4.10; the two-tone example and the list of products in Appendix C |
| §4.8 Flux and energy | §4.4 |
| §4.9 Material inputs | §5.3 |
| (none) | §4.12 The model in one place |
| §4.2, §4.3, §4.5 and §4.8, instructions for tests | The notes under the tables of §7 |
| §5 Proposed interface: object table and example | §5.1 and §5.2 |
| §5, refusals at construction | §5.5 |
| §5, output | §5.6 |
| §6.1 Layers | §6.1 |
| §6.2 The state and the linear step: the two options | §6.2 |
| §6.2, the kernel's convention, the tables and the operator off the mask | §6.4 |
| §6.2, the list of contract changes | §9, items C2 to C9, each in one or two lines; the full statement of each in the numbered list of §6.4 |
| §6.3 The route, its measure, and every consumer of the rows | §6.5 |
| §6.3, the `absorbed_power` row | §6.6 |
| §6.4 The nonlinear evaluation and the seam | §6.7 |
| The contents of `CrystalTables` (former §6.3, §6.4 and §9) | §6.5, one numbered list |
| §6.5 Memory and time | §6.8 |
| §6.6 Backends | §6.9 |
| §6.7 Cost | §6.10 |
| §7 Verification and validation | §7, in eight tables; each row keeps its name and gains an identifier (list below) |
| §8 Documentation | §8 |
| §9 Compatibility and impact | §9; the contract changes are items C1 to C10 |
| §10 Alternatives considered | §10, in three tables |
| §11 Phases | §11 |
| §12 Open questions | §12 |
| "A stated tolerance", "a stated margin", "a stated bound", wherever they occurred | Unchanged in place, and listed in the table of Appendix E |
| §13 References | §13 |

Symbols renamed in the restructure, for reading the reviews above against the new text:

| Former symbol | Now | Reason |
|---|---|---|
| $B$, the 4×4 Berreman matrix | $K$ | $B$ is also the walk-off parameter of [18] and the magnetic flux density |
| $J$, the matrix of the axial flux form ("$J$-orthogonal", "$J$ form") | $G$ | $J$ is also the focusing integral |
| $S_j=(L_+C)_j$ | $(L_+C)_j$, no separate symbol | $S$ is the Poynting flux |
| $\mathbf d_j$, the displacement eigenvector of the independent check | $\hat{\mathbf D}_j$ | $d$ is the nonlinear tensor |
| $I$, the identity matrix | $\mathbf 1$ | $I$ is an intensity |
| $v$, the offset frequency of an envelope grid | $\Omega$ | $v_j$ is an eigenvector |
| $q_a$, $q_c$ in the former §4.5 | $q_\perp$, $q_\parallel$ | $a$ and $c$ have other meanings |
| $A$, the scalar amplitude in the nonlinear-index derivation | $A_1$ | $\mathbf A$ is the envelope |
| wave label $j$ in the former §4.5 ($I_j$, $P_j$) | $r$, or the explicit labels 1, 2, 3 | $j$ is the branch index |
| $U$, the 2×2 matrix of the laboratory-state option in the former §6.2 | $F_\perp$, the $x$ and $y$ rows of $F_E$ | $U$ is the pulse energy |
| $h$, the step in $\exp(hD)$ | $\Delta z$ | $\Delta z$ is the step everywhere else |
| $M_f$ in the former §6.5 | $N_{\rm fine}$, the number of points of the fine grid | $M$ is the mask |
| $\boldsymbol\kappa$ in the former §6.2 | $\mathbf q$ | one name for the physical transverse wavevector |
| $V^{-1}C$ in the former §7 | $L_+C$ | the notation of §4.3 |
| $k_{z,1}$, $k_{z,2}$, $k_{z,3}$ of the three waves; $e_{3,i}$ | $k_z^{(1)}$, $k_z^{(2)}$, $k_z^{(3)}$; $e^{(3)}_i$ | the second subscript of $k_{z,j}$ is the branch index |
| scalar routes, scalar kinds, the scalar pass | free-space routes, free-space kinds, the free-space pass | one name for the existing routes; it means every kind of `SpatialRoute`, the planar (slab) kind included (§3.1) |
| "root" of $\Delta k$ | "zero" | "root" is kept for the roots of the dispersion relation |
| "modes", "the two forward modes" | "branches" | `n_modes` counts transverse columns; "mode solver" and the test name *Modes* are kept |
| "rows" of the state, "consumers of the rows" | "indices", "the stored amplitudes" | a row is also a row of a table |
| "edge monitor" | "boundary monitor" | one name |
| $k_\perp^2$ in the table of the former §3 | $\lvert\mathbf q\rvert^2$ | one name for the physical transverse wavevector |
| "bins" in the gauge and labelling rule | "samples" | a bin is one frequency; a sample is one $(\omega,\mathbf q)$ |

Tests of §7 by their former row name, for reading the reviews above: Contraction V-A1,
Rotations V-A2, Symmetry V-A3, Non-Kleinman tensor V-A4, Material-name independence V-A5,
Modes V-M1, Near degeneracy V-M2, Scalar limit V-M3, Real maps V-M4, Source identity V-M5,
Energy identity V-M6, Walk-off and diffraction V-L1, Delay V-L2, Frame V-L3, Geometry
V-L4, Undepleted SHG, SFG V-N1, Focused SHG V-N2, Focused SHG with walk-off V-N3,
Depletion V-N4, OPA V-N5, Cascading V-N6, Mixed processes V-N7, Noncollinear SFG V-N8,
Longitudinal feedback V-N9, Isotropic Kerr V-K1, Kerr pairing V-K2, Octave-spanning Kerr
V-K3, Kerr with cascading V-K4, Mask V-E1, Absorbers and mask V-E2, Absorbed power V-E3,
Polarisation taper V-E4, Energy V-E5, Statistics V-E6, Gauge and labelling V-G1, Anchor
V-G2, Degeneracy refusal V-G3, Launch round trip V-G4, Output round trip V-G5,
Phase-matching helper V-G6, Field/envelope V-P1, Backends V-P2.
