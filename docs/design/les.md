# Large-eddy simulation

Status: implemented, [stages](#9-stages) 1 to 5 and 7; stage 6 (reacting
validation, #197) is open. Recommendations are marked **Decision**; the
alternatives considered are listed with each.

Mallard resolves every scale it computes today (DNS of flames, detonations,
Taylor-Green and isotropic turbulence). This document adds large-eddy
simulation (LES) of compressible, possibly reacting, flows with **explicit**
subgrid-scale (SGS) models: an eddy viscosity for the momentum, turbulent
Prandtl and Schmidt numbers for heat and species, and a turbulence-chemistry
closure for the filtered reaction rates.

## Goals

- **Explicit models, not implicit LES.** Results must be attributable to the
  models. The scheme's own dissipation is measured at run time and kept below
  the model's (section 4); validation shows the model-off and model-on runs
  differ by much more than the model-on runs differ under refinement of the
  numerical dissipation.
- **Unstructured, mixed and high-order meshes**: triangles, quadrilaterals,
  tetrahedra, hexahedra, prisms and pyramids, with any reconstruction (FO,
  MUSCL, TENO-E of orders 3 to 6).
- **Single gases and reacting mixtures**: finite-rate chemistry,
  mixture-averaged / unity-Lewis / constant-Lewis transport, double flux.
- **Determinism**: results bitwise independent of the MPI rank count and of
  GPU/CPU team widths, as for the rest of the solver ([mpi.md](mpi.md)).
- **No cost and no change without `[les]`**: runs without it give
  byte-identical results and keep their speed.
- **Validation with literature data and quantitative targets** (section 8).

## Non-goals

- Implicit LES, or tuning the scheme's dissipation to stand in for a model.
- Wall models (wall-modeled LES). Walls are resolved (y+ of the first cell
  about 1); wall models are designed separately in
  [wall_model.md](wall_model.md).
- RANS and hybrid RANS/LES (DES, DDES, WMLES).
- Synthetic inflow turbulence: that is #159. Cases that need it depend on it.
- Transported PDFs, CMC, linear-eddy models. Flamelet / FPV / FGM
  tabulated chemistry is designed separately in [flamelet.md](flamelet.md);
  the closure designed here keeps finite-rate chemistry with mechanisms read
  at run time.
- SGS models for the isotropic part of the SGS stress, the SGS viscous
  diffusion, the SGS pressure-dilatation and the triple correlation of the
  energy equation (section 1).

## Summary of decisions

| # | Decision | Main alternatives | Why |
|---|---|---|---|
| 1 | Favre-filtered equations closed by an eddy viscosity mu_t, with `lambda_t = cp mu_t / Pr_t` and `rho D_t = mu_t / Sc_t`; mu_t added to the molecular coefficients | Mixed or scale-similarity models; separate SGS flux kernels | Shares the viscous fluxes, boundary treatment, time step and transport infrastructure; the standard closure of compressible LES (Vreman et al. 1995; Garnier et al. 2009) |
| 2 | **Sigma model** (Nicoud et al. 2011) as the primary eddy viscosity; WALE, Vreman and Smagorinsky also available | WALE, Vreman, dynamic Smagorinsky as primary | Local, no test filter, positive; vanishes in pure shear, solid rotation, two-component and axisymmetric/isotropic expansion; cubic near walls; insensitive to the one-dimensional dilatation of flames |
| 3 | Dynamic Smagorinsky deferred | Germano-Lilly with local averaging | Needs a test filter and averaging on unstructured mixed meshes (section 2.5); Sigma gets near-wall and laminar behavior without it |
| 4 | Filter width `Delta = V^(1/d)` (d = 2 or 3) of each cell, independent of the reconstruction order; in 3D times Scotti's anisotropy factor since stage 7 (section 3); a width scaled by the reconstruction's effective resolution was tried and rejected (section 3.1) | Largest cell extent; Scotti's anisotropy correction; `h / (p + 1)` | A finite volume has one degree of freedom per cell at any order; Sigma and WALE vanish where the cells are most anisotropic (walls) |
| 5 | Eddy viscosity per cell from the viscous cell gradients, averaged to faces; zero on wall faces | Per face from face gradients | One evaluation per cell; enters the time step and output; consistent across ranks |
| 6 | A **kinetic-energy budget diagnostic** that measures the numerical dissipation of resolved kinetic energy against the SGS and molecular dissipation at run time | Inferring numerical dissipation from -dK/dt after the fact | Proves at every output which term dissipates the energy; needs no reference |
| 7 | A **low-dissipation convective flux**: a kinetic-energy-preserving (KEEP) central flux blended with the Riemann solver by a compression-only Ducros sensor | Lower TENO cutoff; Riemann solvers with scaled dissipation only; artificial viscosity | Upwind Riemann fluxes dissipate resolved energy at the grid scale at a rate comparable to the SGS model; the KEEP flux adds none, and shocks keep the Riemann solver |
| 8 | **Thickened flame (TFLES)** with dynamic thickening as the primary combustion closure; since #294 the **dynamic efficiency** `E = F^beta` (Charlette et al. 2002; Wang et al. 2011) by default, the Charlette efficiency (beta = 0.5) with Colin's u'_Delta as an option | PaSR; quasi-laminar | Works with finite-rate mechanisms and molecular transport unchanged; keeps the laminar flame speed exactly; explicit and well validated for premixed LES. Colin's u' doubles S_T at Delta = 1.6 delta_L; the dynamic exponent needs no u' and no constant (section 8.3) |
| 9 | PaSR as an optional second closure, later | None; quasi-laminar | Covers non-premixed and MILD regimes; shares TFLES's per-cell rate scaling |
| 10 | Chemistry rates scaled per cell by advancing each Strang reactor over `s dt` | Scaling the rates inside the kinetics | The constant-volume reactor is autonomous, so this is exact; no change to the kinetics or Jacobian |

## 1. Filtered equations

With the spatial filter `\bar{.}` (implicit in the grid, width $\Delta$) and the
Favre filter `\tilde{f} = \bar{rho f} / \bar{rho}`:

```
d rho/dt      + div(rho u)                                     = 0
d(rho u)/dt   + div(rho u u + p I - tau - tau_sgs)             = 0
d(rho E)/dt   + div((rho E + p) u - (tau + tau_sgs) . u + q + q_sgs) = 0
d(rho Y_k)/dt + div(rho Y_k u + j_k + j_k^sgs)                 = omega_k
```

(all variables filtered; bars and tildes dropped). The resolved stress
`tau`, heat flux `q` and diffusion fluxes `j_k` are the molecular ones
evaluated with the filtered state; `p = rho R T` with the filtered mixture
gas constant.

Closures:

- **SGS stress**, `tau_sgs = -rho (u u~ - u~ u~) = 2 mu_t (S - 1/3 tr(S) I)`.
  The isotropic part `-2/3 rho k_sgs I` is not modeled: it is absorbed into
  the pressure. At the turbulent Mach numbers of the validation cases
  (`M_t < 0.3`) it is below 1% of `p` (Erlebacher et al. 1992; Garnier et
  al. 2009, chapter 4), and modeling it (Yoshizawa) brings a constant whose
  value is uncertain.
- **SGS heat flux**, `q_sgs = -lambda_t grad T` with
  `lambda_t = cp mu_t / Pr_t` (and, for mixtures, the enthalpy carried by
  the SGS species fluxes, `sum_k h_k j_k^sgs`, which is what the molecular
  energy flux already does with `j_k`).
- **SGS species fluxes**, `j_k^sgs = -rho D_t (W_k / W) grad X_k + Y_k V_c`
  with `rho D_t = mu_t / Sc_t`, added to the molecular mixture-averaged flux
  in its Hirschfelder-Curtiss form, so the correction velocity `V_c` makes the
  total diffusive fluxes sum to zero to round-off (Poinsot & Veynante
  2012, chapter 4). With unity turbulent Lewis number (`Pr_t = Sc_t`, the
  default) the SGS enthalpy and species fluxes do not separate enthalpy from
  composition at subgrid scales.
- **Neglected**: SGS viscous diffusion, SGS pressure-dilatation, SGS
  turbulent diffusion of kinetic energy (triple correlation) and the
  nonlinearity of `tau(u)` and `q(T)`. Vreman, Geurts & Kuerten (1995) showed
  these are an order of magnitude below the retained terms in mixing layers;
  the same simplification is used by nearly all compressible LES codes.
- **Filtered reaction rates** `omega_k`: section 6.

**Decision 1.** One eddy viscosity `mu_t = rho nu_t` per cell; the
molecular viscous kernels use `mu + mu_t`, `lambda + cp mu_t / Pr_t` and the
species diffusivities plus `mu_t / Sc_t` (as `rho D_k W_k / W` in Mallard's
mole-fraction form). Defaults `Pr_t = Sc_t = 0.9`; both are inputs.

Alternatives: scale-similarity and mixed models (Bardina; Zang, Street &
Koseff) need explicit filtering of the resolved field on the unstructured
mesh, with the same test-filter difficulty as dynamic models (section 2.5);
gradient (Clark) models are not dissipative enough on their own and need an
eddy viscosity anyway. Neither is proposed.

## 2. SGS eddy viscosity

All models below give `nu_t = (C Delta)^2 D(g)` from the resolved velocity
gradient `g_ij = du_i/dx_j` (Vreman's in the form `c Delta^2 D(g)`), with
`S = (g + g^T)/2`. In 2D builds `g` is the 3x3 gradient of a flow with
`u_z = d/dz = 0`.

### 2.1 Requirements

An eddy viscosity should vanish where there is no subgrid turbulence and
scale correctly near walls. Properties of a model's `D(g)` (Nicoud et al.
2011, table I; the entries below are checked in the unit tests, section 7):

| Property | Smagorinsky | WALE | Vreman | Sigma |
|---|---|---|---|---|
| Positive, local, cheap | yes | yes | yes | yes |
| Zero in solid rotation | yes | **no** | **no** | yes |
| Zero in pure shear | **no** | yes | yes | yes |
| Zero for two-component / 2D flows | **no** | **no** | **no** | yes |
| Zero for isotropic expansion | **no** | yes | **no** | yes |
| Zero for axisymmetric expansion | **no** | **no** | **no** | yes |
| Near-wall `nu_t ~ y^3` | **no** (`y^0`) | yes | **no** (`y^1`) | yes |
| Galilean and rotation invariant | yes | yes | yes | yes |

### 2.2 Models

- **Smagorinsky** (1963): `nu_t = (C_s Delta)^2 sqrt(2 S:S)`, `C_s = 0.17`
  (Lilly's value for isotropic turbulence). Kept as the classical reference
  and for ablations; it needs wall damping, which is not provided.
- **WALE** (Nicoud & Ducros 1999):
  `nu_t = (C_w Delta)^2 (S^d:S^d)^(3/2) / ((S:S)^(5/2) + (S^d:S^d)^(5/4))`,
  `S^d = (g^2 + (g^2)^T)/2 - tr(g^2)/3 I`, `C_w = 0.5` (Nicoud & Ducros
  recommend 0.5 to 0.6 for isotropic turbulence).
- **Vreman** (2004): `nu_t = c sqrt(B / (a:a))` with `a_ij = du_j/dx_i`,
  `b = Delta^2 a^T a`, `B = b11 b22 - b12^2 + b11 b33 - b13^2 + b22 b33 - b23^2`,
  `c = 2.5 C_s^2 = 0.07`.
- **Sigma** (Nicoud, Baya Toda, Cabrit, Bose & Lee 2011):
  `nu_t = (C_sigma Delta)^2 sigma_3 (sigma_1 - sigma_2)(sigma_2 - sigma_3) / sigma_1^2`
  with `sigma_1 >= sigma_2 >= sigma_3 >= 0` the singular values of `g`,
  `C_sigma = 1.35` (calibrated on isotropic turbulence in that paper). The
  singular values are the square roots of the eigenvalues of `G = g^T g`,
  found in closed form from its invariants (the trigonometric solution of the
  characteristic cubic, as in the paper's appendix), in double precision.

### 2.3 Recommendation

**Decision 2: Sigma is the primary model** (`model = "sigma"`, the default
when `[les]` is given in 3D).

- It has every property of the table. WALE fails in solid rotation (vortex
  cores, swirling flows) and Vreman near walls and in rotation; both give an
  eddy viscosity in laminar two-dimensional regions (e.g. laminar shear
  layers and flame fronts before transition).
- For reacting flows it is the only one of the four that is zero for the
  one-dimensional dilatation across a planar flame (`g` of rank one: `sigma_2
  = sigma_3 = 0`). The others turn the thermal expansion of every flame into
  an eddy viscosity and an SGS diffusivity, which then thickens laminar
  flames. This also makes the SGS velocity of the combustion closure
  (section 6.3) free of dilatation.
- It costs one 3x3 symmetric eigenvalue problem in closed form per cell,
  negligible next to the reconstruction.
- It needs no test filter, no averaging and no extra transported field, so
  it is local, deterministic across ranks and restartable from the state.

Known limitations: Sigma vanishes for all two-dimensional flows, so 2D builds
(which cannot hold 3D turbulence anyway; they are for tests and laminar
cases) should use WALE or Vreman, and the 2D default is WALE. Its constant is
calibrated on isotropic turbulence; Nicoud et al. found the same constant
adequate for channel flow, and section 8 checks it.

**WALE** is the fallback in 2D and the comparison model in validation.
**Vreman** is the cheapest and is kept for comparison with the literature,
where it is common. **Smagorinsky** is for ablation studies: it shows what
the near-wall and laminar properties buy.

### 2.4 Rejected or deferred alternatives

- **Anisotropic minimum-dissipation (AMD)** (Rozema et al. 2015): attractive
  for anisotropic grids (it uses directional filter widths), but its
  `nu_t = max(0, ...)` clips half of the configurations and its constant
  depends on the discretization order. Possible later addition; not needed
  for the recommended validation.
- **Dynamic Smagorinsky** (Germano et al. 1991; Lilly 1992; for compressible
  flow Moin et al. 1991): **Decision 3, deferred.** See below.

### 2.5 Why not the dynamic Smagorinsky model (yet)

The Germano identity `L_ij = T_ij - \hat{tau}_ij` determines `C_s^2(x, t)` from
the resolved field filtered at a test scale `\hat{Delta} > Delta`. On
Mallard's meshes:

- **The test filter.** A discrete filter on an unstructured mixed mesh (e.g.
  a volume-weighted average over vertex neighbors) has a transfer function
  that depends on the local cell type and arrangement, so its width
  `\hat{Delta}/Delta`, which enters `M_ij` directly, is not uniform: it
  differs between hexahedra (27-cell stencil), tetrahedra (up to about 100
  vertex neighbors) and prisms. Commutative and well-defined unstructured
  filters exist (Haselbacher & Vasilyev 2003; Najafi-Yazdi, Najafi-Yazdi &
  Mongeau 2015), but they are wide, need per-cell weights computed at setup,
  and still give a mesh-dependent effective ratio at mesh transitions.
- **Averaging.** The raw coefficient `C = <L:M> / <M:M>` is negative over
  large regions and must be averaged. Plane or line averages need homogeneous
  directions, which general meshes lack. The alternatives are local volume
  averaging (another filter, with the same issues) or Lagrangian averaging
  (Meneveau, Lund & Cabot 1996), which adds two transported fields with their
  own advection scheme, restart variables and relaxation time.
- **Clipping** (`nu + nu_t >= 0`) is still required, and makes the model
  partly ad hoc.
- **Cost and halo depth**: two extra filter passes per stage over 10 to 20
  quantities, each widening the halo the eddy viscosity needs by one layer.

Sigma achieves the main benefits of the dynamic procedure (zero
`nu_t` in laminar and near-wall regions, correct `y^3`) locally. A dynamic
Sigma or dynamic Smagorinsky with Lagrangian averaging can follow if
validation shows the static constant is inadequate (stage 7).

**As implemented (stage 7, opt-in `dynamic = true`): a global dynamic
procedure.** Section 8.1 showed the best static constant depends on the
resolution (1.8 at $64^3$, 1.35 at $128^3$), which is what a dynamic constant
should capture. The global form (one constant per step, `C^2 = <L^d:M> /
<M:M>` summed over the domain) avoids the averaging and clipping problems
above, and its test filter, the volume-weighted average over a cell and its
vertex neighbors, enters only through `Delta_hat^2 = Delta^2 + 12 / d
tr(cov)` of each cell's own stencil (`3 Delta` on uniform hexahedra), so
mesh transitions are handled cell by cell. Favre-weighted `L` and `M` (Moin
et al. 1991), filtered gradients for the gradients of the filtered field.
The sums are exact (rounded once from integer sums), so the constant
does not depend on the rank count. Cost: one extra pass over the vertex
neighbors per step (about 30% of a CPU step on the CBC case, once per step).

| Case | static `C` | dynamic `C` (time mean) | result, dynamic vs static 1.35 |
|---|---|---|---|
| CBC 32³ | 1.35 / 1.8 | 1.6 (rising from 1.1) | spectral error 0.165 / 0.142 vs 0.153 / 0.151 (1.8: 0.103 / 0.082) |
| CBC 64³ | 1.35 / 1.8 | 1.4 | 0.116 / 0.077 vs 0.107 / 0.104 (1.8: 0.058 / 0.063) |
| CBC 128³ | 1.35 / 1.8 | 1.15 | **0.060 / 0.054** vs 0.063 / 0.085 (1.8: 0.124 / 0.141) |
| channel 395, 64³ | 1.35 | 1.09 | `Re_tau` 408.0 (+4.0%) vs 402.3 (+2.6%); peak `v_rms+` 0.912 vs 0.889 |

The procedure finds the right trend with resolution (1.6, 1.4, 1.15) and the
best spectra of any run at $128^3$, but not the 1.8 that fits $64^3$: that
optimum compensates the second-order scheme's damping near the cutoff,
which the Germano identity, written for the filter alone, cannot see. In the
channel the domain-wide constant is pulled down by the regions of weak SGS
activity and the mean flow is worse than with the static constant. Hence
opt-in, not the default. `eps_num / eps_sgs` stays below the criterion
(CBC 0.006-0.04, channel 0.40).

## 3. Filter width

**Decision 4.** `Delta = V^(1/d)`: the cube root of the cell volume in 3D
(Deardorff 1970), the square root of the cell area in 2D (the planar area in
axisymmetric runs), for every cell type and reconstruction order.

- **High order.** In a finite volume method each cell carries one average
  whatever the reconstruction order, so the shortest resolved wavelength is
  about `2 h` at every order; a higher-order reconstruction resolves more
  accurately the scales near that cutoff rather than smaller ones. `h / (p +
  1)`, the width used for discontinuous Galerkin and spectral-element LES
  where a cell carries `(p + 1)^d` degrees of freedom, does not apply.
  Low-order schemes damp a band below the cutoff, i.e. act as an additional
  implicit filter; this is what the dissipation budget (section 4) measures,
  rather than a factor folded into $\Delta$.
- **Anisotropy.** Deardorff's width underestimates the largest extent of
  stretched cells. Scotti, Meneveau & Lilly (1993) give a correction
  `f(a_1, a_2) = cosh(sqrt(4/27 ((ln a_1)^2 - ln a_1 ln a_2 + (ln a_2)^2)))`
  of the aspect ratios; the largest extent (`Delta_max`) is used in DES.
  Both matter most in wall cells, where Sigma and WALE are already small
  (`y^3`); the Scotti factor is 1.2 for an aspect ratio of 5 and 1.4 for 10.
  **Implemented (stage 7) as `filter_width = "scotti"`, the default in 3D**, with
  each cell's extents `h_i = V / lambda_i` from the eigenvalues of its
  projected-area tensor `1/2 sum_f A_f A_f^T / |A_f|` (exact for boxes, face
  data only, so periodic cells need no unwrapping), for the eddy viscosity
  only (TFLES keeps `V^(1/3)`). Channel at `Re_tau = 395`, $64^3$, Sigma 1.35:
  `Re_tau` 394.8 (+0.7%, against +2.6% with `V^(1/3)`), `Cf` +0.9%, `U+` at
  y+ = 30 / 100 13.40 / 16.61 (MKM 13.49 / 16.53), `eps_num / eps_sgs` 0.21;
  peak `v_rms+` 0.882, unchanged. At `Re_tau = 590` ($96^3$, section 8.2):
  `Re_tau` 596.6 (+1.6%) against 611.0 (+4.1%) with `V^(1/3)`, `Cf` +2.9%
  against +7.9%, `U+` at y+ = 30 / 100 13.33 / 16.43 (MKM 13.53 / 16.54).
  On cubic cells it is `V^(1/3)`, so the isotropic turbulence and flame cases
  are unchanged. Hence the default in 3D (2D keeps `V^(1/2)`).
- **Mixed meshes.** `V^(1/d)` is continuous across hexahedron-prism-
  tetrahedron transitions of equal edge length up to the volume ratio's
  cube root (a regular tetrahedron of edge h has `V^(1/3) = 0.49 h`, a cube
  `h`): tetrahedral regions get a smaller $\Delta$ at the same edge length,
  which is consistent with their higher number of cells per volume.

### 3.1 Order-aware models (#660)

Issue #660 asked whether the models should know the reconstruction's order: a
fifth-order scheme resolves scales that a second-order one damps, so with the
same width the model might damp scales the scheme already resolves. **Decision
4 stands (the width stays `V^(1/d)`); what changes with the order is the
gradient the models see** (`[les] gradients = "reconstruction"`, opt-in).

**Phase 1: an effective width, refuted.** `tools/docs/effective_resolution.py`
measures the modified wavenumber of each reconstruction through the real code
([theory](../theory/les.md#resolution-of-the-reconstructions-and-the-models-gradients)):
TENO5's central polynomial resolves 1.35 (2D) to 1.8 (3D) times MUSCL's
wavenumber at the 1% rule of Moura et al., and on a smooth wave TENO resolves
as its central polynomial whether or not the cell is flagged troubled (only the
sector stencils drop to MUSCL's level). Shrinking the models' width by the ratio
of TENO's effective width to MUSCL's (0.56 for TENO5 in 3D) made decaying
isotropic turbulence worse at 32³ and 48³ (spectral error 0.112 / 0.113 ->
0.158 / 0.172 at 32³): with an upwind flux TENO5 + Sigma under-dissipates near
$k_c$ already, and less model makes it worse. The opt-in width was removed.

**Diagnosis.** Two measurements on developed CBC fields:

- *Spectral eddy viscosities* (Domaradzki, Xiao & Smolarkiewicz 2003): the
  transfer of Mallard's one-step right-hand side minus the exact, dealiased
  nonlinear transfer of the same band-limited field gives the numerical part;
  the change when the model is switched on gives the model's. In units of
  $\sqrt{E(k_c)/k_c}$ at 32³ with HLLC, the numerical part rises to 0.27 at
  $k_c$ for MUSCL and to 0.39 for TENO5 (and is lower than MUSCL's below
  $0.6\,k_c$); Sigma adds 0.07 to 0.12 at all $k$. Chollet & Lesieur's target
  is 0.27 on its plateau and 0.71 at $k_c$. Both schemes plus the model fall
  short near $k_c$, which is the pile-up in the spectra. This is the
  calibration argument of ALDM (Hickel, Adams & Domaradzki 2006), applied to
  an explicit model on top of a fixed scheme.
- *The model's gradient.* The models took the least-squares gradient on the
  face neighbors (second order, transfer function $\sin(kh)/(kh)$ per
  direction). On the same fields, Sigma's mean eddy viscosity from it is 0.54
  (32³) and 0.56 (48³) of its value from the exact gradient of the
  band-limited field: Sigma at 1.35 acts like 0.75. That is why section 8.1's
  coarse runs wanted C of about 1.8-1.9 (a scan at 32³ with TENO5 + HLLC:
  C = 1.6, 1.9, 2.3 give 0.087 / 0.089, 0.062 / 0.084, 0.069 / 0.135).

**Method.** With `gradients = "reconstruction"`, the models take in each cell
TENO finds smooth the gradient of its central polynomial at the centroid,
$a_{ij}/h$ from the linear coefficients (exact for polynomials of degree
`order - 1`); troubled cells, whose faces may use the sector stencils, keep the
least-squares gradient, and so do the viscous fluxes. This restores the model's
own calibration (Nicoud et al. set $C = 1.35$ with exact gradients) instead of
retuning C per mesh. PaSR's mixing time and TFLES's efficiency follow through
$\mu_t$. Implementation:

- `TENO::smooth_gradients` (a view, empty unless the key is on): the smooth
  passes (`SmoothPass`, and `SmoothTeamPass` on GPUs) write the gradients of
  W in the same pass that evaluates the face values, after the troubled-cell
  return, so no stencil is read twice. A separate gradient pass cost +36% per
  step; the fused write costs about +7% (TENO5, 3D, Threads).
- `Solver::update_reconstruction_gradients` assembles
  `les_velocity_gradients` (polynomial where smooth, least squares where
  troubled), exchanges the halo, and the eddy-viscosity functors read it when
  it is allocated. Outside the RHS (time step, output) `TENO::cell_gradients`
  fills polynomial gradients of the current state into a view of their own,
  since the first stage's reconstruction may already be writing the stage's
  (`docs/design/mpi.md`, section 7); the time step reads the troubled-cell
  flags of the last stage, copied before that reconstruction starts.
- MUSCL and first order reject the key: their gradient is the least-squares
  one already.

**Validation: Comte-Bellot & Corrsin** (`examples/cbc_les` set-up, Sigma,
HLLC, SSPRK3, CFL 0.8, two rescaled MUSCL pre-runs; columns as in section 8.1:
log10 RMS of $E/E_\mathrm{CBC}$ for $k \le 2k_c/3$ and resolved over measured
energy up to $k_c$ at stations 2 / 3, budget shares averaged to station 3).
TENO flagged 0% of the cells troubled on every run, so the method used the
polynomial gradient everywhere.

| Mesh | Reconstruction | Model | Spectral error | Energy | Numerical | SGS | Molecular |
|---|---|---|---|---|---|---|---|
| 32³ | MUSCL, hybrid flux | Sigma | 0.153 / 0.151 | 1.54 / 1.50 | -0.044 | 0.856 | 0.188 |
| 32³ | MUSCL | Sigma | 0.083 / 0.077 | 1.14 / 1.09 | 0.592 | 0.338 | 0.071 |
| 32³ | TENO5 | none | 0.184 / 0.204 | 1.43 / 1.48 | 0.897 | 0.000 | 0.103 |
| 32³ | TENO5 | Sigma | 0.112 / 0.113 | 1.18 / 1.16 | 0.584 | 0.345 | 0.071 |
| 32³ | TENO5 | Sigma, dynamic, reconstruction gradients | 0.114 / 0.119 | 1.19 / 1.18 | 0.589 | 0.339 | 0.071 |
| 32³ | TENO5 | **Sigma, reconstruction gradients** | **0.091 / 0.094** | 1.12 / 1.09 | 0.523 | 0.413 | 0.064 |
| 48³ | MUSCL | Sigma | 0.087 / 0.111 | 1.08 / 1.03 | 0.560 | 0.338 | 0.102 |
| 48³ | TENO5 | none | 0.187 / 0.178 | 1.33 / 1.26 | 0.853 | 0.000 | 0.147 |
| 48³ | TENO5 | Sigma | 0.107 / 0.115 | 1.11 / 1.05 | 0.554 | 0.344 | 0.102 |
| 48³ | TENO5 | Sigma, dynamic, reconstruction gradients | 0.114 / 0.118 | 1.13 / 1.09 | 0.576 | 0.318 | 0.106 |
| 48³ | TENO5 | **Sigma, reconstruction gradients** | **0.097 / 0.121** | 1.06 / 1.02 | 0.501 | 0.405 | 0.094 |
| 64³ | MUSCL | Sigma | 0.112 / 0.149 | 1.04 / 1.00 | 0.537 | 0.329 | 0.134 |
| 64³ | TENO5 | Sigma | 0.117 / 0.140 | 1.06 / 1.01 | 0.531 | 0.335 | 0.134 |
| 64³ | TENO5 | Sigma, dynamic, reconstruction gradients | 0.121 / 0.131 | 1.09 / 1.04 | 0.567 | 0.291 | 0.141 |
| 64³ | TENO5 | **Sigma, reconstruction gradients** | **0.120 / 0.156** | 1.02 / 0.99 | 0.485 | 0.391 | 0.125 |

![Spectra with the least-squares and the reconstruction gradients](../images/cbc_reconstruction_gradients.png)

Findings:

- **The success criterion is met at 32³ only.** The reconstruction gradients
  beat TENO5 + Sigma at both stations at 32³ (0.091 / 0.094 against 0.112 /
  0.113, energy pile-up 1.12 / 1.09 against 1.18 / 1.16), at station 2 only at
  48³ (0.097 against 0.107; 0.121 against 0.115 at station 3), and at neither
  at 64³ (0.120 / 0.156 against 0.117 / 0.140). The pile-up shrinks at every
  resolution (the SGS share rises from 0.34 to 0.39-0.41), but from 48³ on
  that pushes the spectrum below the measurement above $0.4\,k_c$.
- **The right amount of model falls with resolution, for every scheme.** At
  64³ all runs, MUSCL included, are below the measurement from $0.4\,k_c$ on
  (log ratio -0.3 to -0.6 at $2k_c/3$) and above it by 0.15-0.2 around
  $0.2\,k_c$ (as are the runs without a model at 32³ and 48³). The global
  dynamic procedure, which lowers C, is then the best TENO5 run at station 3
  of 64³ (0.131) and the worst at 32³. So the least-squares attenuation is not
  a bias to remove everywhere: at 32³ it costs accuracy, from 48³ on it
  partly compensates for the scheme's own dissipation near $k_c$.
- **MUSCL + HLLC + Sigma stays the most accurate** at 32³ and 48³ (and the
  cheapest, about a ninth of TENO5's cost); at 64³ TENO5 + Sigma and MUSCL
  are within 0.01.
- **Per-face stencils would not change these runs.** TENO flagged no cell
  troubled, and on smooth flow every face takes the central polynomial (phase
  1), so a width or gradient that follows the per-face stencil equals the
  central polynomial's here.

**Literature and originality.** Searched 2026-11-05 (web search over Google
Scholar, arXiv and journal pages; DOIs checked on Crossref): numerics-aware
explicit SGS models (Dairay et al. 2017; Duan & Wang 2024; Sun & Verstappen
2025, arXiv:2502.08154), TENO and WENO as implicit or with explicit models (Fu,
Hu & Adams 2019; Schranner et al. 2015), ALDM (Hickel, Adams & Domaradzki
2006), MILES/ILES (Grinstein, Margolin & Rider), numerical errors in LES
(Ghosal 1996; Kravchenko & Moin 1997; Chow & Moin 2003; Park & Mahesh),
effective eddy viscosities (Domaradzki et al. 2003), high-order DG/FR LES and
their filter widths (Moura, Sherwin & Peiró 2015; Beck et al. 2016; Flad &
Gassner), the order of the SGS discretization (Banhos & Matheou 2025, no effect
in their boundary layers), order-aware TFLES/PaSR (nothing found); and, for phase 3 (2026-11-06), local
numerical dissipation (Schranner et al. 2015), low-mesh-Reynolds corrections
(Voke 1996, after Pao 1965), and balancing numerical and eddy viscosity (Sun &
Verstappen 2025; Rubio et al. 2025, arXiv:2512.04574; Duan & Wang 2024).
Evaluating the model on the element's polynomial is standard in DG and
spectral-element LES (Beck et al. 2016); taking it from a finite-volume
reconstruction's polynomial is an adaptation of that, and the attenuation
diagnosis is Domaradzki's and ALDM's method. **Verdict: not new; no row in the
[originality page](../numerics/originality.md).**

**Phase 3: calibrating the constants to the numerics.** The aim was for
Mallard to set each model's constant (or its gradient) from the numerics in
use, without changing the model's form, so that users need not tune it. C
scans on the same set-up, plus 128³ on one A100 (spectral error at stations
2 / 3; LS = least-squares gradients, rc = reconstruction gradients):

| Numerics | Mesh | Default (LS, C = 1.35) | Other constants |
|---|---|---|---|
| MUSCL + hybrid | 32³ | 0.153 / 0.151 | LS 1.8: **0.103 / 0.082** |
| MUSCL + hybrid | 48³ | 0.144 / 0.135 | LS 1.8: **0.080 / 0.060** |
| MUSCL + hybrid | 64³ | 0.107 / 0.104 | LS 1.8: **0.058 / 0.063** |
| MUSCL + hybrid | 128³ | **0.063 / 0.085** | LS 1.55: 0.082 / 0.102; LS 1.8: 0.124 / 0.141 |
| MUSCL + HLLC | 32³ | 0.083 / 0.077 | LS 1.6: **0.062 / 0.067** |
| MUSCL + HLLC | 48³ | 0.087 / 0.111 | LS 1.1: 0.101 / 0.102 |
| TENO5 + HLLC | 32³ | 0.112 / 0.113 | LS 1.6: 0.087 / 0.089; LS 1.9: **0.062 / 0.084**; LS 2.3: 0.069 / 0.135; rc 1.1: 0.119 / 0.122; rc 1.6: 0.066 / 0.083 |
| TENO5 + HLLC | 48³ | 0.107 / 0.115 | LS 1.6: 0.094 / 0.126; rc 0.9: 0.135 / 0.128; rc 1.1: 0.115 / 0.117 |
| TENO5 + HLLC | 64³ | 0.117 / 0.140 | LS 1.1: 0.125 / 0.127; rc 0.9: 0.129 / 0.127; rc 1.1: 0.119 / 0.133 |
| TENO5 + HLLC | 128³ | 0.187 / 0.222 | rc 1.35: 0.208 / 0.242 |

- **The best constant falls with resolution for every scheme.** It is above
  1.8 to 64³ and at most 1.35 at 128³ with the hybrid flux, and it falls from
  about 1.9 at 32³ toward 0 by 128³ with HLLC. The set-up is not the cause:
  with the hybrid flux, the error at a fixed constant falls under refinement
  (and the 64³ and 128³ values reproduce section 8.1).
- **With HLLC, the scheme sets an error floor** from 64³ on. All runs,
  including those without a model, have an energy excess around
  $0.2$-$0.3\,k_c$ and a deficit above about $0.4\,k_c$, the cascade blocked
  by the upwind dissipation. HLLC's dissipation at $k_c$ scales like
  $c\Delta$, the needed eddy viscosity like $\Delta^{4/3}$, and here
  $c \approx 10\,u'$.
- **Three parameter-free adjustments were tested, and none tracks the best
  constant.**
    - *Undoing the least-squares attenuation*, $C/\sqrt{r}$. On the
      hybrid-flux fields $r$ (Sigma's least-squares eddy viscosity over its
      exact-gradient value) is 0.34, 0.35 and 0.44 at 32³, 64³ and 128³ at
      station 2 (0.30, 0.34, 0.54 at station 3). On HLLC fields, whose cutoff is
      damped, it is 0.54, 0.60 and 0.65 at 32³-64³. The correction would set
      $C \approx 2.0$-$2.3$ at 128³, where 1.35 is best.
    - *Lilly's argument on a Pao spectrum* ([Pao 1965](../references.md#pao-1965),
      after [Voke 1996](../references.md#voke-1996)). It gives a parameter-free
      low-mesh-Reynolds factor: with $\rho = \nu_{t,\infty}/\nu$, solve
      $q = \exp(-\rho^{-2/3}(1-q)^{1/3})$ and set $\nu_t = \nu\,q/(1-q)$, which
      recovers Lilly's $C_s = 0.18$ as $\rho \to \infty$. At CBC's $\rho$ of
      1-6 it lowers $\nu_t$ by 3-20%, far less than the data ask for.
    - *Subtracting the scheme's own dissipation*,
      $\nu_t = \max(0, \nu_\mathrm{target} - \nu_\mathrm{num})$, with
      $\nu_\mathrm{num}$ from the kinetic-energy budget (localizable after
      [Schranner et al. 2015](../references.md#schranner-2015)). With HLLC,
      $\varepsilon_\mathrm{num}$ is 1.6-1.8 times Sigma's dissipation at every
      resolution, so the subtraction removes the model even at 32³-64³, where
      it is needed: TENO5 without a model scores 0.184 / 0.204 at 32³. It
      would work only with a fitted fraction of $\nu_\mathrm{num}$.
- The dynamic procedure, with either gradient, lowers C and is worse at
  32³-48³ (0.114 / 0.119 and 0.114 / 0.118); at 64³ it matches the default
  (0.121 / 0.131).

**Recommendation.** Keep the defaults (the literature constants with the
least-squares gradients) for every model and scheme. No parameter-free
adjustment beat them at every resolution from 32³ to 128³, and a fitted one
was ruled out. `gradients = "reconstruction"` stays opt-in and experimental:
it helps TENO on coarse meshes (32³) and hurts from 64³ on. For high-order
LES, the constant is not the problem: TENO5 with an upwind flux is limited by
the scheme from 64³ on (0.19 / 0.22 at 128³, against 0.063 / 0.085 for
MUSCL + hybrid). With the hybrid flux, TENO takes KEEP on the cell values
(section 4.4). Section 8.1's advice stands: $C = 1.5$-$1.8$ for Sigma when
$k_c$ lies in the inertial range, checked against the budget and the spectrum.

## 4. Keeping the model's dissipation dominant

### 4.1 The problem

Mallard's convective flux is an approximate Riemann solver applied to
high-order reconstructed states (TENO-E, MUSCL). Its upwind part dissipates
kinetic energy at a rate proportional to `|lambda| (u_R - u_L)^2`, where the
jump `u_R - u_L` of the reconstructions is `O(h^p)` for smooth fields but
`O(1)` relative at the grid cutoff, precisely where the SGS model acts
(Ghosal 1996; Mittal & Moin 1997; Garnier et al. 1999). Two further sources:

- TENO-E's nonlinear stencil selection discards the central stencil in
  troubled cells, and on LES meshes most cells near the cutoff are flagged
  (76% of cells at $64^3$ in `examples/isotropic_turbulence`), so the
  reconstruction falls back to more dissipative sector stencils.
- The low-Mach correction (Thornber et al. 2008) already scales the velocity
  jump by `min(1, max(M, M_cut))`, so at `M ~ 0.1` the upwind dissipation of
  the velocity field is reduced roughly tenfold; it does not remove it.

In under-resolved turbulence these terms can match or exceed the SGS
dissipation. Then the results are implicit LES, whatever model is switched
on. The design therefore (a) measures the numerical dissipation at run time,
and (b) provides a convective flux that adds none in smooth regions.

### 4.2 Dissipation budget (decision 6)

The semi-discrete rate of change of the resolved kinetic energy
`K = sum_c V_c rho_c |u_c|^2 / 2` caused by any part `R` of the right-hand
side (`R_rho`, `R_m` per cell, conservative form) is exactly

```
dK/dt|_R = sum_c V_c (u_c . R_m,c - |u_c|^2 / 2 R_rho,c)
```

Mallard evaluates it separately for the convective, molecular viscous and
SGS fluxes (one extra RHS evaluation, at the output interval only). For a
periodic or walled domain the exact (continuous) contributions are

- convection: `Pi = int p div u dV` (pressure-dilatation work; transport
  terms integrate to zero),
- molecular viscosity: `-eps_mol = -int tau : grad u dV`,
- SGS: `-eps_sgs = -int tau_sgs : grad u dV`.

The **numerical dissipation** is then `eps_num = Pi_h - dK/dt|_conv`, with
`Pi_h` the scheme's own pressure work: on interior faces, the work of the
two-point pressure flux `mean(p) n` of the cell values, `sum_f mean(p) (u_1 -
u_0) . n A_f` (a central flux with first-order states changes `K` by exactly
this, section 4.3), plus the whole kinetic-energy rate of the boundary faces'
fluxes, so that `eps_num` is the dissipation of the interior faces. The run
reports `eps_mol`, `eps_sgs`, `eps_num`, `Pi_h` (`PRESSURE_WORK`) and `Pi`
from the cell gradients (`PRESSURE_DILATATION`) in `[integrals]` (with
`budget = true`). The criterion
for an LES result to count as explicit-model LES is **`eps_num <= 0.5 eps_sgs`
averaged over the analysis window**, i.e. the model removes at least two
thirds of the energy that leaves the resolved scales through the cutoff.
`eps_num` includes the reconstruction's and the Riemann solver's dissipation
together (dK/dt of the convective operator, whatever causes it); the time
integrator's dissipation (SSPRK3's, of order `(lambda dt)^4`) is not
included and is negligible at the CFL numbers used.

Why the discrete pressure work: until #197 `eps_num` was `Pi - dK/dt|_conv`
with `Pi` from the cell gradients, exact only up to their discretization
error. That is harmless where `|Pi|` is a few percent of the dissipation
(isotropic turbulence and the channel at `M_t <= 0.2`: on the $64^3$ CBC case
with Sigma `C = 1.8` the numerical share is -0.9% with `Pi_h` against +0.7%
with `Pi`), but not in a flame at 1 atm, where thermal expansion makes `p
div u` 1e3 to 1e4 times the dissipation and the gradient estimate of `Pi`
then measures its own error (initial state of a coarse run of section 8.3's
flame: `Pi = 18.6` W from the gradients, dominated by the gas leaving
through the outlet at 1 atm, against `Pi_h = 0.022` W, `dK/dt|_conv =
0.024` W and an SGS dissipation of 0.0014 W). `Pi_h` uses the same face pressures and cell velocities as the
convective operator, so constant pressure cancels exactly and the open
boundaries' fluxes (an outlet's `p u . n`) drop out.

### 4.3 Low-dissipation convective flux (decision 7)

`[numerics] convective_flux = "hybrid"` replaces the Riemann flux by

```
F = F_KEEP(W_L, W_R) + phi_f (F_Riemann(W_L, W_R) - F_KEEP(W_L, W_R))
```

at every face quadrature point, with the same reconstructed states.

- **`F_KEEP`** is the kinetic-energy- and entropy-preserving two-point flux
  of Kuya, Totani & Kawai (2018): with arithmetic means `\bar{.}`,
  `C = \bar{rho} \bar{u}.n`, mass `C`, momentum `C \bar{u} + \bar{p} n`,
  energy `C (\bar{e} + u_L . u_R / 2) + (p_L u_R.n + p_R u_L.n) / 2`. For a
  mixture, `e = p / ((gamma - 1) rho) + e0` per side with the face's
  surrogates. Its momentum flux has Jameson's (2008) form `C \bar{u} + \bar{p}
  n` with the mass flux `C`, so for cell values (`W_L, W_R` the two cells'
  averages) the semi-discrete kinetic energy changes only by the pressure
  work, on any mesh: per face, `(u_R - u_L) . (C \bar{u} + \bar{p} n) - C
  (|u_R|^2 - |u_L|^2) / 2 = \bar{p} (u_R - u_L) . n`. With high-order
  reconstructed states this holds to the reconstruction's accuracy.
- **`phi_f = max(phi_c0, phi_c1)`** from a cell sensor: the Ducros et al.
  (1999) sensor restricted to compressions (Bhagatwala & Lele 2009),
  `theta = H(-div u) (div u)^2 / ((div u)^2 + |omega|^2 + eps)`, and
  `phi_c = 1` where `theta > theta_*` (default 0.65), else `upwind_floor` (default
  0). Shocks therefore keep the full Riemann solver and TENO's
  shock-capturing; vortical and expansion regions, and flames (expansions),
  get the central flux.
- **`eps = (kappa c / h)^2`**, with the cell's sound speed `c`, its size
  `h = V^(1/d)` and `kappa` = `dilatation_scale` (default `1e-5`). Without
  it, any compression with little vorticity has `theta ~ 1`, round-off ones
  in uniform flow included: 30% of the cells of the double Mach reflection
  (480 x 120 triangles, TENO 5), mostly in the gas at rest ahead of the
  shocks, were "shocks" whose decision depended on round-off. With
  `kappa = 1e-5` a compression without vorticity is a shock above
  `|div u| h / c = kappa sqrt(theta_* / (1 - theta_*))`, 1.4e-5, about a
  hundred times single precision's round-off at Mach 1; the double Mach
  reflection then flags 15%, and the cells compressing at `|div u| h / c`
  above 0.05 (the shocks) are flagged as before (98.6% of them, as without
  `eps`). Scaling with `c / h` makes
  `eps` a rate squared in any units, needs no reference velocity or length
  from the input, and follows the mesh. A larger `kappa` would also keep
  acoustic noise central (a freestream's, #1270): a wave of 1% of `c` over
  20 cells compresses at `|div u| h / c` = 3e-3, a shock at 0.05 and more,
  so `kappa = 0.01` separates them, as Hendrickson, Kartha & Candler (2018)
  reduce the sensor where the dilatation is small. But upwinding the
  compressions of grid-scale noise is what damps it where the central flux
  has no dissipation of its own: on Sod's problem (200 cells) the L1 density
  error rises by 1-6% at `kappa = 1e-3` and 24-27% at `0.01` (MUSCL with
  either central state, TENO 5), while up to `kappa = 3e-5` it is unchanged
  or lower. On the double Mach reflection, against a run on four times the
  cells, the density error is 0.8% lower at `kappa = 1e-5` and 46% higher
  at 0.01. In the Mach 1.7 wall-modeled channel the sensor flags 0.02% of
  the cells whatever `kappa`, and `Re_tau`, `B_q` and `T_c / T_w` differ by
  less than their statistical uncertainty between `kappa` = 0, 1e-5, 3e-3
  and 0.01 (`Re_tau` +3.0% from the DNS without `eps`, +2.8% with the
  default). So the default only removes round-off; raising `kappa` to 0.01
  trades the noise damping for less upwinding in quiet, irrotational
  regions. `dilatation_scale = 0` restores the sensor without `eps`.
- Species stay upwinded by the mass flux (Larrouturou) with the blended
  mass flux, so mass fractions stay in [0, 1] and sum to one; their
  numerical diffusion is not part of the kinetic-energy budget and is
  reported separately in validation via scalar variance decay where
  relevant.
- The low-Mach correction acts on the Riemann part only.
- Double flux: the blend applies to both of a face's fluxes, each central flux
  with its own side's frozen thermodynamics on both sides.
- Boundary faces other than walls and symmetry planes (whose mirror ghost
  states make the central flux exact: no mass flux, the pressure force)
  keep the Riemann solver.
- As implemented (stage 2): contacts and expansions are central, so on
  Sod's problem (MUSCL, 200 cells) the L1 density error is 1.8 times the
  Riemann solver's, with a 0.1% overshoot at the contact; without the
  sensor (central everywhere) the shock oscillates and the error is more
  than twice the hybrid's. With first-order reconstruction the convective
  kinetic-energy rate equals the pressure work to round-off on triangles
  and tetrahedra (tested).

Stability. The central flux has no dissipation, so the SGS model and the
molecular viscosity are the only sinks at the cutoff, which is the intended
LES. KEEP-type fluxes are stable for turbulence on smooth meshes (Kuya et al.
2018; the same form underlies the second-order central schemes of
production LES codes on unstructured meshes). The residual risk is
aliasing on very irregular meshes or with nonlinear TENO stencils; `upwind_floor
> 0` (e.g. 0.05) is the documented remedy, and the budget reports the
dissipation it adds.

Alternatives considered:

- **Lowering TENO's dissipation** (fixed small `C_T`, smaller
  `stencil_factor`, `troubled_threshold` up): reduces but never removes the
  upwind dissipation of the Riemann solver, and makes shock capturing less
  robust everywhere. Useful in combination; the budget quantifies it.
- **Scaling only the Riemann solver's dissipation** (e.g. Roe with its
  dissipation matrix multiplied by `phi`): equivalent to the blend above for
  Rusanov and close to it for Roe, but tied to one solver; the blend works
  with all five.
- **Artificial bulk viscosity (localized artificial diffusivity, Cook &
  Cabot)** for shocks with a central flux everywhere: needs second
  derivatives and tuned constants, and is itself numerical dissipation that
  the budget would have to separate.
- **Implicit LES** (no model, rely on TENO/Riemann dissipation): a non-goal.

**Contacts and fronts (#296).** The compression sensor leaves contacts and
thermal and flame fronts central. `contact_threshold` adds the indicator
`psi = h_s |s|`, `s = grad rho / rho - grad p / (gamma p)`, the entropy gradient per cell
(`h_s = 2 V / sum_f |A_f . s| / |s|`, the cell's mean width along `s`),
which is zero in acoustic waves (the LES's grid-scale noise) and of order the
density ratio's logarithm over the front's width in cells at a front. It reuses
the gradients the compression sensor already reads, so it costs no kernel and
no halo exchange; TENO's troubled-cell measure, the alternative the issue
named, exists only with TENO and fires on shocks too. `blending = "smooth"` makes each
sensor's fraction Hennemann et al.'s logistic instead of a step. Measured with
`contact_threshold = 0.02` (TENO-E 5 and MUSCL, HLLC, 2D build, double):

| Case | Riemann | compression sensor | + contact, switch | + contact, smooth |
|---|---|---|---|---|
| Sod, 200 columns of triangles, TENO-E 5: `L1(rho)` | 1.67e-3 | 4.02e-3 | 2.31e-3 | 2.29e-3 |
| Sod, the same, MUSCL | 2.05e-3 | 3.58e-3 | 2.85e-3 | 2.56e-3 |
| Spot of density 0.25 advected one period, 48² triangles, TENO-E 5: `max |p - 1|` | 3e-15 | 2.4e-2 | 6.2e-5 | 4.9e-5 |
| the same: `max rho - 1` | 8.3e-2 | 2.4e-1 | 5.7e-2 | 5.5e-2 |
| the same: `L1(rho)` | 1.77e-2 | 2.95e-2 | 1.82e-2 | 1.81e-2 |
| Shu-Osher, 200 cells, TENO-E 5: `L1(rho)` against 1600 cells | 5.6e-2 | 9.0e-2 | 6.4e-2 | 6.5e-2 |

In one dimension the compression sensor already upwinds much of a contact
(the pressure noise's compressions have no vorticity to discount them), and a
1D contact of density ratio 2 advected one period overshoots by 0.9% with the
contact sensor against 0.3% without; at ratio 7, 1.1% against 3.9%. What remains
is the central flux's dispersion in the front's smeared tails, below the
threshold; a lower threshold upwinds more of them. Larger thresholds (0.05,
0.1) leave the steeper part of the tails central and overshoot more.

**Flames and LES.** Measured on CPU at reduced resolution (2D and 3D builds,
double; MUSCL, HLLC, the hybrid flux; thresholds 0.01, 0.02 and 0.05,
switch unless marked; "Riemann" is `convective_flux = "riemann"` with the
same reconstruction):

| Case | Riemann | compression sensor | + contact 0.01 | 0.02 | 0.05 | 0.02, smooth |
|---|---|---|---|---|---|---|
| H2/air laminar flame, φ = 1 (`h2o2.yaml`), 10 cells per thermal thickness: `S_c / S_L - 1` (Cantera) | -0.33% | +6.6% | -0.35% | -0.35% | +0.86% | -0.33% |
| the same: largest pressure deviation | 28 Pa | 94 Pa | | 28 Pa | 29 Pa | |
| the same, 20 cells per thickness (strips of aspect ratio 10): `S_c / S_L - 1` | +0.40% | +1.8% | +0.40% | +0.40% | +0.44% | +0.40% |
| CH4/air laminar flame, φ = 1 (`gri30.yaml`), 5 cells per thickness, half a flame time: `S_c / S_L - 1` | +1.7% | +6.2% | +1.8% | +2.1% | +3.0% | |
| the same: largest pressure deviation | 1.4 Pa | 19 Pa | | 1.4 Pa | 2.7 Pa | |
| Flame-vortex interaction (`examples/flame_vortex`, r / δ = 4, u' / S_L = 30, 4 cells per thickness): peak heat release / planar | 1.748 | 1.834 | | 1.730 | 1.768 | |
| Thickened flame (TFLES, F = 4, 5 cells across), planar H2/air, MUSCL without limiter: `S_d / S_L - 1` | -11.4% | -6.3% | -11.2% | -11.3% | -11.7% | -11.3% |
| the same with the TFLES exclusion below | | | -7.1% | -6.3% | -6.3% | |
| Flame in decaying turbulence, TFLES + Sigma (`examples/flame_turbulence/les.toml` to 0.25 ms): mean `S_T / S_L`, 0.1-0.25 ms | | 0.959 | | 0.933 (with the exclusion: 0.959) | 0.933 | |
| the same: faces upwind / `eps_num / eps_sgs` | | 15% / 0.04 | | 28% / 0.28 (with the exclusion: 15% / 0.02) | 24% / 0.25 | |
| Comte-Bellot & Corrsin, 32³, Sigma, `les` preset: spectrum error at stations 2 / 3 | 0.083 / 0.077 | 0.153 / 0.151 | identical | identical | identical | 0.153 / 0.150 |
| the same: faces upwind / `eps_num / eps_sgs` | - / 1.76 | 0.21% / -0.03 | identical | identical | identical | 0.27% / -0.03 |
| Compressible decaying turbulence (Johnsen et al. 2010, Mt0 = 0.6), 64³, Sigma, `les` preset: faces upwind | 100% | 0.91% | 22% | 2.4% | 0.91% | 3.9% |
| the same: `eps_num / eps_sgs` | 1.30 | 0.073 | 0.39 | 0.11 | 0.073 | 0.15 |
| the same: enstrophy at t / tau = 2 (reference 26.6) | 16.3 | 24.0 | 21.0 | 23.6 | 24.0 | 23.2 |
| the same: dilatation variance at t / tau = 2 (reference 0.758) | 0.266 | 0.647 | 0.485 | 0.623 | 0.646 | 0.587 |

- Resolved flames: the compression sensor alone leaves the flame central,
  which makes it 2-7% fast and fills the domain with pressure noise
  (3-14 times the Riemann solver's). The contact sensor fires on the steep
  part of the flame (preheat zone to reaction zone, 60-80% of the heat
  release at 0.02) and brings the flame speed, thickness and noise back to
  the Riemann solver's, and the flame-vortex interaction's peak heat release
  with it (within 1%). 0.05 leaves more of the flame central.
- Thickened flames: TFLES spans the flame over `n_res` cells by
  construction, so `psi` there is about `ln(rho_u / rho_b) / n_res`, 0.45 for
  H2/air: every threshold upwinds the whole thickened flame. The central flux
  makes no noise there (25 Pa against 28 Pa upwind), and upwinding it slows
  the planar flame by 5% of `S_L` and the turbulent flame by 2.6%, with seven
  times the numerical dissipation. Hence **the contact indicator is off where
  the thickened flame model thickens (`F > 1`)**: thickened flames keep the
  compression sensor's fluxes, and contacts elsewhere in a reacting LES keep
  the contact sensor (at 0.01 the flame's edges, where `F = 1`, still fire:
  -7.1%).
- Turbulence: in nearly incompressible turbulence (CBC, Mt = 0.1) the
  entropy is uniform and no switch threshold fires (bit-identical results).
  In compressible turbulence the entropy modes do: at 0.01 a fifth of the
  faces are upwind, the numerical dissipation is 40% of the model's and the
  enstrophy and dilatation fall 12% and 25%; 0.02 costs 2% and 4%; 0.05
  changes nothing. Smooth blending upwinds more than the switch at the same
  threshold (its logistic starts at a quarter of it).
- Cell shape: the measurements above used `h = V^(1/d)`, which overstates
  a stretched cell's width across a front along it (3.2 times on the strips
  of aspect ratio 10, which is why 0.05 there upwinded as much as 0.02 on
  square cells). `h` is now the cell's mean width along `s`,
  `2 V / sum_f |A_f . s| / |s|` (volume over projected area): a box's side
  across the front, so the threshold means the same change per cell on
  boxes of any aspect ratio, and the square-cell rows are unchanged. On
  simplices the mean width is about 0.7 `V^(1/2)` (triangles) and
  0.55 `V^(1/3)` (tetrahedra): there a threshold acts as 1.4-1.8 times
  that value did with `V^(1/d)`, so the triangle rows at 0.02 correspond
  to about 0.014 now.
- Wall-bounded LES, reduced and on CPU (3D build, double, Sigma, MUSCL
  without limiter, HLLC, the hybrid flux, switch), `contact_threshold = 0`
  against the default 0.05:
    - Channel at Re<sub>τ</sub> = 395 (`examples/channel_les`, 24 × 32 × 24
      cells stretched toward the walls, t = 0-30 h/U<sub>b</sub>,
      statistics over 15-30): bit-identical (every `integrals.csv` row, the
      mean and RMS fields, `UPWIND_FRACTION`; cells upwind 0.011%,
      `eps_num / eps_sgs` = 0.053 in both).
    - Volvo cold flow (`examples/volvo_bluff_body/cold.toml`, `--ds 4e-3 --nz 8`:
      34,000 hexahedra, inlet turbulence, t = 0-40 ms, statistics over
      15-40 ms): bit-identical too (every `integrals.csv` row, the mean and
      RMS fields, `UPWIND_FRACTION`; cells upwind 0.40%, `eps_num / eps_sgs`
      = -0.98 in both at this resolution).
  Their entropy varies by `O(M^2)` (isothermal walls at Mach 0.2; air at
  288 K at Mach 0.05), far below a 5% density change per cell at constant
  pressure.
- Flames and compressible walls at the default, the same way (0.05 against
  0):
    - Flame in decaying turbulence (`examples/flame_turbulence/les.toml` to
      0.25 ms, TFLES + Sigma): the runs part from t = 0.15 ms (the
      unthickened edges of the flame fire); mean `S_T / S_L` over
      0.1-0.25 ms 0.9589 against 0.9587, cells upwind 14.0% against 13.8%,
      `eps_num / eps_sgs` -0.038 against -0.042.
    - Supersonic cooled-wall channel (`examples/channel_wmles/tl_m1.7.toml`,
      36 × 12 × 18 cells, t = 0-300, statistics over 200-300): the runs part
      within the first 200 steps (the initial transient's temperature
      fronts); Re<sub>τ</sub> 1017.7 against 1019.0 and B<sub>q</sub>
      -0.05120 against -0.05125 (blocks rms 4.5 and 2.9), cells upwind
      0.013% against 0.026%, `eps_num / eps_sgs` 0.028 against 0.038.
    - Evaporating droplets in turbulence (`examples/droplet_turbulence`,
      40³ cells, 27,000 droplets, constant-property water, to 0.4 ms, mean
      d² down 7%): bit-identical (every `integrals.csv` and droplet-probe
      row, the fields); no cell upwind. Compressible turbulence (Mt0 = 0.6, above) is unchanged at 0.05
  too. The face loop costs nothing measurable (33.1 ms per step with it
  against 32.9 without on the channel, 57.9 against 57.4 on the Volvo case).

Hence **`contact_threshold = 0.05` is the default**, with the switch, for
every hybrid-flux run and so the `les` preset: it brings unresolved
contacts and fronts back to the Riemann solver and leaves turbulence and
wall-bounded LES as they were (flames, droplets and the supersonic
cooled channel within their statistical scatter). 0.02 is better for resolved flames (it
upwinds more of their front) at a small cost in compressible turbulence;
0.01 over-dissipates compressible turbulence; 0 turns the sensor off.

### 4.4 Central flux for TENO (#689)

Section 8.1 found TENO-E with the hybrid flux unstable ($\varepsilon_\mathrm{num} = -0.22$ at
32³), and #660 (section 3.1) found TENO5 + HLLC limited by the scheme from 64³ on. The cause
is KEEP's means: its kinetic-energy identity holds for the two cells' values, and on
reconstructed states each face produces kinetic energy
$e_f = \Delta u \cdot F_m - \Delta(|u|^2/2) F_\rho - \bar{p}\, \Delta u \cdot n A$ (cell
values $u_0, u_1$, $\Delta u = u_1 - u_0$) of either sign, whose size grows with the
correction the reconstruction adds to the mean of the cells. `[numerics.hybrid] central` selects the states KEEP is fed:

- **`cell_averages`** (the default with TENO): KEEP on the two cells' values, the Riemann part
  on the reconstructed states (as for the low-dissipation unstructured schemes of
  [Subbareddy & Candler 2009](../references.md#subbareddy-candler-2009) and
  [Modesti & Pirozzoli 2017](../references.md#modesti-pirozzoli-2017)). Every interior face
  changes the kinetic energy by exactly the pressure work, on any mesh, but the central part is
  second order: in smooth flow TENO sets only the dissipation near shocks.
- **`reconstructed`** (the default with MUSCL and first order): KEEP on the reconstructed face
  states.

A third candidate was evaluated and not adopted: KEEP on the reconstructed states plus, per
interior face, a momentum diffusion $-\alpha \Delta u$ with its work
$-\alpha \Delta u \cdot \bar{u}$ in the energy flux, $\alpha = \max(0, e_f) / |\Delta u|^2$,
so that no face produces kinetic energy beyond the pressure work and both cells receive the
removed energy as heat: the kinetic-energy form of the entropy correction of Abgrall
([2018](https://doi.org/10.1016/j.jcp.2018.06.031); Abgrall, Öffner & Ranocha
[2022](https://doi.org/10.1016/j.jcp.2022.110955)), applied per finite-volume face. It is the
"KE correction" of the tables below.

Tests: `HybridFlux.TENOsCentralFluxChangesKineticEnergyOnlyByThePressureWork` (TENO states on
simplices; `reconstructed` departs from it), `HybridFlux.CellAverageCentralFluxConservesMassMomentumAndEnergy`,
and `MPITest.HybridConvectiveFluxMatchesSerial` with TENO (the halo cells' values). For a gas
mixture, `cell_averages` gives each cell's values its own surrogates `gamma` and `e0`, as the
mixture KEEP flux of section 4.3 does with the face's (with double flux, each side's central flux
takes its cell's frozen surrogates on both sides). They enter only the energy flux, so the
kinetic energy still changes by exactly the pressure work
(`HybridFlux.MixtureCellAverageCentralFluxChangesKineticEnergyOnlyByThePressureWork`, with and
without double flux); a pressure-equilibrium-preserving energy flux (#293) changes only the
energy flux and keeps this identity.

**Shocks** (`examples/sod` and `examples/shu_osher`, TENO5 on 200 cells, the examples'
Riemann solvers; L1 density error against the exact solution and against TENO5 on 3,200
cells): the sensor keeps the Riemann solver at the shocks with every central flux, and none
oscillates.

| Flux | Sod | Shu-Osher |
|---|---|---|
| Riemann solver | 0.00259 | 0.694 |
| hybrid, `reconstructed` | 0.00239 | 0.651 |
| hybrid, `cell_averages` | 0.00447 | 0.992 |
| hybrid, KE correction | 0.00283 | 0.645 |

`cell_averages` costs the accuracy of TENO's reconstruction wherever the sensor is off (1.7
times the Riemann solver's error on Sod's contact and expansion, 1.4 times on the entropy wave
behind Shu-Osher's shock); the KE correction keeps it.

**Inviscid Taylor-Green vortex** (32³, Euler, the initial field of `examples/taylor_green_3d`,
SSPRK3, CFL 0.8, HLLC as the Riemann solver; resolved kinetic energy over its initial value,
and `EPS_NUMERICAL` from `[integrals] budget`): with nothing else to remove energy, the
central flux on reconstructed states adds it, with TENO5 and with MUSCL (the `les` preset);
the cell values keep it bounded. The last two rows are on tetrahedra (`cartesian_tet`, 16³
boxes of six), where the reconstructed states add energy at a third of the rows but the
Riemann solver, where the sensor fires, removes more.

| Flux | K/K0 at t = 5 / 10 / 15 / 20 | Mean $\varepsilon_\mathrm{num}$ | Rows with $\varepsilon_\mathrm{num} < 0$ |
|---|---|---|---|
| TENO5 + HLLC | 0.892 / 0.485 / 0.341 / 0.275 | 1.04 | 0% |
| TENO5, hybrid, `reconstructed` | 0.989 / 1.268 / 1.775 / 2.512 | -2.11 | 77% |
| TENO5, hybrid, `cell_averages` | 1.000 / 0.962 / 0.825 / 0.692 | 0.49 | 18% (at least -0.012) |
| TENO5, hybrid, KE correction | 0.885 / 0.518 / 0.318 / 0.215 | 1.22 | 0% |
| MUSCL, hybrid, `reconstructed` | 0.980 / 1.044 / 1.319 / 1.851 | -1.21 | 62% |
| MUSCL, hybrid, `cell_averages` | 1.000 / 0.958 / 0.862 / 0.674 | 0.48 | 19% (at least -0.011) |
| MUSCL, hybrid, `reconstructed`, tetrahedra | 1.010 / 0.974 / 0.867 / 0.738 | 0.39 | 34% (at least -0.74) |
| MUSCL, hybrid, `cell_averages`, tetrahedra | 0.989 / 0.915 / 0.781 / 0.685 | 0.51 | 0% |

`cell_averages`' dissipation comes once the vortex breaks down, from the Riemann solver
where the sensor fires; before that $\varepsilon_\mathrm{num}$ stays at round-off. The KE correction
is stable but removes more energy than HLLC early on ($\varepsilon_\mathrm{num}$ 0.17 / 0.38 /
0.63 at t = 0.5 / 2 / 3, against 0.04 / 0.26 / 0.49).

**Comte-Bellot & Corrsin** (the set-up and columns of section 3.1: `examples/cbc_les`, Sigma
with C = 1.35, HLLC, SSPRK3, CFL 0.8, two rescaled MUSCL pre-runs; spectral error and energy
at stations 2 / 3, budget shares averaged to station 3; one A100 per run):

| Mesh | Numerics | Spectral error | Energy | Numerical | SGS | Molecular |
|---|---|---|---|---|---|---|
| 64³ | MUSCL, hybrid, `reconstructed` | 0.107 / 0.104 | 1.25 / 1.02 | -0.014 | 0.710 | 0.304 |
| 64³ | MUSCL, hybrid, `cell_averages` | 0.172 / 0.142 | 1.35 / 1.14 | 0.007 | 0.704 | 0.289 |
| 64³ | TENO5 + HLLC | 0.117 / 0.140 | 1.06 / 1.01 | 0.531 | 0.335 | 0.134 |
| 64³ | TENO5, hybrid, `reconstructed` | 0.146 / 0.124 | 1.34 / 1.11 | -0.157 | 0.813 | 0.345 |
| 64³ | TENO5, hybrid, `cell_averages` | 0.173 / 0.143 | 1.35 / 1.14 | 0.007 | 0.704 | 0.289 |
| 64³ | TENO5, hybrid, KE correction | **0.056 / 0.081** | 1.03 / 0.93 | 0.440 | 0.394 | 0.166 |
| 128³ | MUSCL, hybrid, `reconstructed` | 0.063 / 0.085 | 1.03 / 0.91 | -0.003 | 0.534 | 0.470 |
| 128³ | MUSCL, hybrid, `cell_averages` | 0.076 / 0.056 | 1.07 / 0.91 | 0.003 | 0.537 | 0.460 |
| 128³ | TENO5 + HLLC | 0.187 / 0.222 | 1.00 / 0.93 | 0.446 | 0.296 | 0.258 |
| 128³ | TENO5, hybrid, `reconstructed` | **0.058 / 0.083** | 1.03 / 0.88 | -0.047 | 0.558 | 0.489 |
| 128³ | TENO5, hybrid, `cell_averages` | 0.076 / **0.056** | 1.07 / 0.91 | 0.004 | 0.537 | 0.460 |
| 128³ | TENO5, hybrid, KE correction | 0.165 / 0.195 | 0.93 / 0.88 | 0.402 | 0.314 | 0.285 |

Findings:

- **`reconstructed` with TENO is not stable**: it adds energy at both resolutions (-16% and
  -5% of the dissipation), as in section 8.1, although at 128³ its spectrum is the closest.
- **The KE correction acts as an upwind scheme.** Its correction removes 40-44% of the
  dissipation at both resolutions, as much as HLLC does; that happens to be the right amount
  at 64³ (the best spectrum of all runs, where every central scheme with the model alone piles
  energy up) and far too much at 128³, where it shares HLLC's error floor.
- **`cell_averages` meets the goal at both resolutions**: $\varepsilon_\mathrm{num} \ge 0$ and
  under 1% of the dissipation, and at 128³ as accurate as MUSCL + hybrid (0.076 / 0.056
  against 0.063 / 0.085). At 64³ the SGS model alone leaves the pile-up that section 8.1
  found for every central scheme at C = 1.35 (energy 1.35 at station 2).
- **With `cell_averages`, TENO plays no part in smooth flow**: TENO5 and MUSCL give the same
  spectra and budgets to three digits (the sensor upwinds 0.1-0.2% of the cells, and TENO
  flags none troubled), at ten times the cost per step (309 against 33 ms at 128³ on an
  A100).

**Decision.** `cell_averages` is the default with TENO and the hybrid flux: of the fluxes
evaluated it is the only one that never adds kinetic energy and stays low-dissipation from 64³
to 128³. For LES of smooth turbulence MUSCL with the `les` preset stays the recommendation:
TENO with `cell_averages` gives the same result at ten times the cost, and earns it only where
shocks need TENO.

**The `les` preset keeps `reconstructed` (#825).** MUSCL's reconstructed states add kinetic
energy only where nothing else removes it (the inviscid Taylor-Green vortex above). With
viscosity, with or without a model, the two central fluxes are about as accurate, and
`reconstructed` is the more accurate one at the coarse resolutions LES runs at. Viscous
Taylor-Green vortex at Re = 1600 (the set-up above with `mu = 1/1600`, the `les` preset; RMS
deviation of -dK/dt from the spectral DNS of `examples/taylor_green_3d` for t = 0.5-20 over
its peak, K/K0 at t = 20 against the DNS's 0.173, the numerical share of the dissipation
over t = 0-20 and the rows with $\varepsilon_\mathrm{num} < 0$):

| Mesh | Model | Central | -dK/dt error | K/K0 at t = 20 | Numerical | Rows with $\varepsilon_\mathrm{num} < 0$ |
|---|---|---|---|---|---|---|
| 32³ | Sigma | `reconstructed` | 0.232 | 0.182 | 0.043 | 45% |
| 32³ | Sigma | `cell_averages` | 0.199 | 0.215 | 0.002 | 38% |
| 32³ | none | `reconstructed` | **0.096** | 0.132 | 0.038 | 37% |
| 32³ | none | `cell_averages` | 0.122 | **0.173** | 0.062 | 22% |
| 16³ × 6 tetrahedra | Sigma | `reconstructed` | 0.318 | 0.121 | -0.015 | 68% |
| 16³ × 6 tetrahedra | Sigma | `cell_averages` | 0.345 | 0.093 | 0.004 | 14% |

With MUSCL on the shock tubes (the set-up above, `limiter = "none"`), the L1 density error is
0.00333 / 0.742 with `reconstructed` against 0.00420 / 0.884 with `cell_averages` (Sod /
Shu-Osher; 0.00328 / 0.770 with the Riemann solver alone). Together with Comte-Bellot &
Corrsin (`cell_averages` piles up more energy at 64³: 0.172 / 0.142 against 0.107 / 0.104,
and is mixed at 128³), no case favors `cell_averages` enough to change the preset under the
channel, wall-modeled channel, flame and bluff-body validations of section 8, which use it.
The numerical share of `reconstructed` stays within -2% to +6% of the dissipation in every
viscous case here and in section 8. Runs with no viscous or model sink (Euler), and runs that
need $\varepsilon_\mathrm{num} \ge 0$ face by face (a budget read as the scheme's dissipation
alone), set `central = "cell_averages"`.

### 4.5 Pressure-equilibrium-preserving central flux (#293)

KEEP's internal energy flux $C\lbrace e\rbrace$ is not constant across a density or
composition jump at uniform pressure, so the central part makes pressure waves at every
contact it carries. `[numerics.hybrid] two_point = "pep"` ([theory](../theory/fluxes.md#pressure-equilibrium-preserving-central-flux))
replaces it by the flux of a face value of $\rho e$: KEEP-PE for one gas and for each side of
double flux, APEC for conservative mixtures. It stays opt-in; the evidence, with the central
part alone (`sensor_threshold = 1`) unless noted:

**One gas.** A density wave at uniform $p$ crossing 40 cells: KEEP perturbs $p$ by about
1e-3 with first-order states and 4e-8 with MUSCL's, KEEP-PE by round-off (as Ranocha's
flux). Kinetic energy is preserved as by KEEP (same mass and momentum fluxes).

**Double flux.** H2 and He slabs in air: KEEP-PE keeps $p$ and $u$ uniform to 1e-14, KEEP
leaves 5e-5 to 1e-2.

**Conservative mixtures.** APEC takes the cells' own $\gamma$ in its pressure part, and its
per-species $\varepsilon_k$ is what makes it work: the pressure part alone (no composition
term) diverges on every slab tested. Slabs at uniform 300 K (uniform temperature keeps the
initial cell averages in equilibrium; with a temperature jump the averaging itself
perturbs $p$ by 5e-4), max $|p/p_0 - 1|$ after a quarter flow-through, unlimited MUSCL:

| Slab in air | KEEP, 80 cells | KEEP, 160 | APEC, 80 | APEC, 160 |
|---|---|---|---|---|
| H2 | 1.4 | 0.059 | 0.0029 | 0.00084 |
| He | 0.10 | 0.049 | 0.016 | 0.0060 |
| CO2 | diverges | diverges | 0.0017 | 0.00042 |

APEC converges at order 1.4-2 against about 1 for KEEP, and with TENO5
and the sensor (the default scheme) the hydrogen slab ends 0.3% off in pressure against
KEEP's 44% (`examples/hydrogen_slab`). Its cost is one face kernel reading $2 N_s$ values
of $\varepsilon_k$ and the species slots, and $N_s$ words per cell.

**Reacting contact.** Fresh propane/air ($\phi = 0.65$, 288 K) against its burnt gas
(1766 K), 2-step chemistry, a periodic channel of 0.2 m at 17.3 m/s, tanh edges, the
default TENO5 with the sensor, 2 ms. Largest temperature (the burnt gas is at 1766 K;
mixed cells ignite at constant volume and compress, which raises any scheme above it):

| Edges, cells | KEEP | PEP | KEEP, double flux | PEP, double flux |
|---|---|---|---|---|
| 2 mm, 2 mm | 1898 K | 4899 K | 2613 K | 4351 K |
| 8 mm, 2 mm | 2016 K | 2781 K | 2283 K | 2691 K |
| 8 mm, 1 mm | 1849 K | 2460 K | | |
| 8 mm, 0.5 mm | 1796 K | 2245 K | | |

(Measured at commit 38cac441c8, before `pep` with chemistry became an input error.) Without
chemistry both stay within 16 K of 1766 K.

**Cause: not a bug, the flux's response to expansion at a density jump.** The case was taken
apart to rule out an inconsistency:

- Total energy and mass stay conserved to round-off with chemistry on, `keep` and `pep` alike
  (largest $|E/E_0 - 1|$ over the 2 ms: 8.9e-16 and 4.4e-16); the fuel burnt differs by 0.3%,
  so the heat released is the same and only its distribution differs.
- APEC's composition term carries each species' formation energy with that species' own flux
  ($\varepsilon_k$ includes it, and $\sum_k Y_k\varepsilon_k = e_0$), and $\gamma$ and
  $\varepsilon_k$ are recomputed from each stage's state, after the chemistry; double flux,
  which has neither and resets the energy by design, overshoots as much.
- The hottest cell sits at the flame front with a burnt composition, uniform pressure and a
  density 10% below its neighbors': a density undershoot, read as temperature at fixed $p$.
- Without chemistry, a hot slab given 1.3 times the pressure of its surroundings, so that it
  expands into them, overshoots to 2087 K with `pep` against 1769 K with `keep` (the mixture
  at Volvo conditions, 2 mm cells). The same holds for a perfect gas, with nothing of the
  mixture or chemistry code involved: a slab 6 times lighter at 1.3 times the pressure
  reaches 1.55 times its initial temperature with KEEP-PE and 1.17 with Ranocha's flux, both
  pressure-equilibrium preserving, on 100 cells (tanh edges one cell wide), against none with
  KEEP; on 400 cells none of them overshoots (figure).

An expanding light cell next to dense gas loses mass at the central rate
$\lbrace\rho\rbrace u_n$, several times its own $\rho u_n$, but internal energy at
KEEP-PE's $\lbrace\rho e\rbrace u_n \approx \rho e\, u_n$, so the mass that stays behind
heats; KEEP's $C\lbrace e\rbrace$ removes energy with the mass. On a resolved jump the effect
vanishes, but a flame front stays a few cells thick in the Euler equations, keeps expanding hot
gas into fresh gas, and feeds the hot cells to the chemistry: the overshoot converges slowly
(table) and a small upwind floor does not cure it (`upwind_floor = 0.05`: 3975 K, 0.2: 2935 K,
against `keep`'s 1915 K and 1942 K). `two_point = "pep"` is therefore an input error with
`[chemistry]` and with flamelet gases; it is for contacts between different gases without
combustion (injection, mixing layers, shock-bubble interactions).

![The largest temperature against time of a hot light slab of a perfect gas expanding into dense gas, with KEEP, KEEP-PE and Ranocha's flux on 100 and 400 cells](../images/theory/pressure_equilibrium_expansion-light.svg#gh-light-mode-only)
![The largest temperature against time of a hot light slab of a perfect gas expanding into dense gas, with KEEP, KEEP-PE and Ranocha's flux on 100 and 400 cells](../images/theory/pressure_equilibrium_expansion-dark.svg#gh-dark-mode-only)

*A perfect-gas slab 6 times lighter than its surroundings at 1.3 times their pressure, in a
periodic channel of 0.2 (`tools/docs/pressure_equilibrium.py`): once the expansion waves have
crossed it, the pressure-equilibrium-preserving fluxes overshoot the temperature on 100 cells,
KEEP does not, and none does on 400.*

Sharp (unresolved) contacts under the central part alone oscillate or diverge with every
two-point flux; the sensor, which reacts to compressions, does not upwind them. Whether `pep`
becomes the default for inert mixtures, or the `les` preset's (#774), is open.

### 4.6 Entropy-conservative flux of gas mixtures (#1807)

`[numerics.hybrid] two_point = "gouasmi"` ([theory](../theory/fluxes.md#entropy-conservative-flux-of-gas-mixtures))
is the mixture counterpart of `ranocha` (#288). The decisions behind it:

- **Thermally perfect species.** Gouasmi et al. derive their flux for constant $c_{v,k}$. Mallard's
  species are NASA polynomials, and what Tadmor's condition needs of the energy is the mean
  $[\![G_k]\!]/[\![\beta]\!]$ of $e_k$ over $\beta = 1/T$, with $G_k = g_k^\circ/T + R_k\ln T$. Each cell stores
  its $e_k$, $G_k$, $T$ and $c_v$ (`MixtureCellFunctor`, $2N_s + 2$ values, computed with the cell's state, halo
  cells included), so the face needs no polynomial evaluation. A fallback to $\lbrace e_k\rbrace$ below
  $\lvert[\![\beta]\!]\rvert = 10^{-5}(\beta^L + \beta^R)$ keeps the quotient's cancellation out of the flux, and the
  entropy identity holds to $O([\![\beta]\!]^3)$ there.
- **Chandrashekar's pressure, not Ranocha's.** For one gas Ranocha's flux keeps KEEP's arithmetic mean pressure and
  is pressure-equilibrium preserving. Its mixture extension needs the internal energy as a function of $p/\rho$,
  which a thermally perfect mixture does not have in closed form. Gouasmi's $\tilde p = \lbrace p\beta\rbrace/\lbrace\beta\rbrace$
  is exact for any species thermodynamics.
- **Species fluxes in the central part.** The upwinded species of the default hybrid flux take the blended mass flux
  and would break the identity. The central part's species fluxes $\lbrace\rho_k\rbrace_\ln\lbrace u_n\rbrace$ go into
  the species slots after the upwind ones (`GouasmiSpeciesFunctor`), and `face_mdot` holds only the Riemann
  part, so the species still sum to the mass flux. This costs one more face kernel, $2N_s + 2$ values per cell and
  two per face.
- **Scalar dissipation on the cells' jump.** A matrix dissipation like the single gas's needs the mixture's
  eigenvectors, and the reconstructed jump of the entropy variables needs the species' face values. Those exist
  only inside `SpeciesSlotFunctor`, one cell at a time. `entropy_stable` therefore takes
  $-\tfrac12\lambda\mathbf{H}[\![\mathbf{v}]\!]$ of the cells' values, which is entropy stable and first order where the
  sensor fires.

Measurements (2D, MUSCL, CPU):

| Case | KEEP | APEC (`pep`) | `gouasmi` |
|---|---|---|---|
| H2 slab in air, 160 cells, central part only, max $\lvert p/p_0 - 1\rvert$ (cells' values) | 0.47 | diverges | 0.017 |
| He slab, same | 0.19 | 0.013 | 0.017 |
| CO2 slab, same | diverges | 0.0009 | 0.017 |

On the cells' values the flux is stable on all three slabs, where KEEP and APEC each diverge on one. It is not
pressure-equilibrium preserving: APEC on the reconstructed states (its default with MUSCL) keeps contacts closer
to uniform. On the H2/O2/Ar-N2 shock tube (200 cells) the L1 error of $p$ is 0.0020 for the Riemann solver, 0.0035
for KEEP on the cells' values, 0.0038 for `gouasmi` and 0.0055 for `entropy_stable`.

The singular entropy variables of an absent species are the main limitation. Its central flux is zero when it is
absent from either side, so an interface between gases with no species in common stays put under the central part.
Seeding traces or an `upwind_floor` works around it, as the guide says.

## 5. Implementation: SGS fluxes in the solver

- Input `[les]`: `model` (`sigma`, `wale`, `vreman`, `smagorinsky`),
  optional `C`, `Pr_t`, `Sc_t`. `[les]` needs `type = "navier_stokes"`.
- `les.h`: the models as one POD with `KOKKOS_INLINE_FUNCTION nu_t(g,
  Delta)`, captured by value like `Euler`.
- `Delta` per cell, computed once at setup (`V^(1/d)`).
- **SGS coefficients** per cell, `[mu_t, lambda_t, mu_t / (Sc_t W)]`
  (`les_coefficients`), computed after the viscous gradients of each RHS on
  all local cells, so halo cells next to owned faces have them from the same
  gradients as their owners. Single gases take `lambda_t = cp mu_t / Pr_t`
  with the constant `cp`; mixtures each cell's `cp(T, Y)` and mean molar mass
  `W`.
- **Viscous fluxes**: `ViscousFluxFunctor` and `MixtureViscousFluxFunctor`
  add the face means of the SGS coefficients to `mu`, the conductivity and
  (mixtures) every species' `rho D_k W_k / W` (as `W_k mu_t / (Sc_t W)`).
  The molecular coefficients and their output (`MU`, `LAMBDA`, `D_k`) are
  untouched. Wall faces get no SGS flux (the wall shear stress and heat flux
  are molecular; Sigma and WALE are `O(y^3)` there anyway); other boundary
  faces take the cell's value.
- **Time step**: single gases use `max(4/3 (mu + mu_t), gamma (mu / Pr +
  mu_t / Pr_t)) / rho`; mixtures grow `nu_eff` by `max(4/3 nu_t, lambda_t /
  (rho cv), nu_t / Sc_t)`. The eddy viscosity is recomputed from the state
  in `calc_dt` (one gradient evaluation per step), so a restarted run takes
  exactly the time steps of the uninterrupted one.
- **Axisymmetric runs** are not supported (LES of turbulence is
  three-dimensional; the hoop terms would need `mu_t` in the reconstruction's
  geometric source).
- **Output**: `MU_T` (cell eddy viscosity).
- **Budget**: `[integrals] budget = true` adds the columns
  `KE_RATE_CONVECTIVE, KE_RATE_VISCOUS, KE_RATE_SGS` (the `dK/dt|_R` of
  section 4.2) and `EPS_NUMERICAL = PRESSURE_DILATATION - KE_RATE_CONVECTIVE`,
  from one extra RHS evaluation that neither updates the mixture
  temperature seeds nor advances the characteristic boundaries, so output
  does not change the solution.
- Without `[les]` no new kernel runs and no view is allocated; the existing
  kernels take the empty-view branch, so results are byte-identical.

## 6. Turbulence-chemistry interaction

### 6.1 The candidates

The filtered rates `\bar{omega}_k` must be modeled because on an LES mesh the
flame (thermal thickness `delta_L ~ 0.1-0.5 mm` for hydrocarbon and hydrogen
flames at 1 atm) is thinner than $\Delta$ (1-5 mm in a laboratory burner LES).

| Closure | Idea | With finite-rate mechanisms | Explicit? | Premixed | Non-premixed |
|---|---|---|---|---|---|
| Quasi-laminar | `omega(\tilde{Y}, \tilde{T})` | yes | **no**: an under-resolved flame is thickened by the scheme | DNS-like meshes only | if mixing is resolved |
| **TFLES** (Butler & O'Rourke 1977; Colin et al. 2000) | thicken the flame by `F` so it is resolved; restore the SGS wrinkling by an efficiency `E` | yes, unchanged | yes | yes, the standard premixed LES closure | only with the thickening switched off there (dynamic) |
| PaSR (as in Sabelnikov & Fureby 2013) | `omega = kappa omega(\tilde{Y}, \tilde{T})`, `kappa = tau_c / (tau_c + tau_mix)` | yes | yes, but `tau_c` is ill-defined for multi-step chemistry | flame still under-resolved unless the mesh resolves it | yes |

- **Quasi-laminar** (no model) is the model-off baseline. On an LES mesh it
  is implicit: the resolved flame thickness is set by the scheme's
  dissipation and the cell size. Rejected as the closure; kept as the
  reference that shows what the model changes.
- **TFLES**: the transformation `D -> F D`, `omega -> omega / F` keeps the
  laminar flame speed `s_L ~ sqrt(D omega)` and multiplies the thickness by
  `F`, for any mechanism and transport model, because it is an exact
  rescaling of the one-dimensional flame equations. The efficiency `E >= 1`
  (`D -> E F D`, `omega -> E omega / F`) multiplies the speed by `E`, the
  SGS flame-surface wrinkling. Dynamic thickening (Légier et al. 2002)
  applies `F` only in the flame through a sensor `Omega`, so
  mixing and non-reacting regions keep their molecular and SGS transport.
- **PaSR**: local, cheap, used for non-premixed and MILD combustion; but it
  does not resolve the flame structure (the flame is still thinner than the
  mesh, so its propagation is again set by numerics in premixed regimes),
  and `tau_c` for a multi-step mechanism (from the Jacobian's eigenvalues,
  from fuel consumption, from a reference flame) changes the results by
  tens of percent.

### 6.2 Recommendation

**Decision 8: TFLES with dynamic thickening and the Charlette efficiency**
is the primary closure. It keeps the finite-rate chemistry and the
molecular transport models as they are, so the laminar flame speed,
thickness ratio and response to strain are those of the mechanism; it is
explicit (every effect is a term with a model constant); and its premixed
validation is extensive (Colin et al. 2000; Charlette et al. 2002; Wang,
Boileau & Veynante 2011; Volvo and swirl burners in AVBP).

**Decision 9: PaSR is worth adding as a second closure** for non-premixed
and partially premixed cases, but after TFLES is validated. It reuses
TFLES's per-cell rate scaling (section 6.4) and the SGS mixing time
`tau_mix = Delta^2 / nu_t` from section 2, so it costs about one stage.

### 6.3 TFLES formulation

Per cell, frozen over a time step (computed at the start of each step from
the current state, so restarts reproduce):

- **Thickening** `F = 1 + (F_max - 1) Omega` with
  `F_max = max(1, n_res Delta / delta_L)`: `n_res` (default 5) cells across
  the thickened flame, `delta_L` the laminar thermal thickness (input; e.g.
  from Cantera's 1D flame, `(T_b - T_u) / max |dT/dx|`).
- **Sensor** `Omega` in [0, 1]: from the progress variable
  `c = (T - T_u) / (T_b - T_u)` clipped to [0, 1],
  `Omega = min(1, c (1 - c) / (c_0 (1 - c_0)))` with `c_0 = 0.05`: one in the
  whole flame including its preheat zone, zero in fresh and burnt gas. `T_u`
  and `T_b` are inputs. It is local (no filtering pass, so no halo exchange)
  and smooth. Alternatives: the reaction-rate sensor of Légier et al.
  (`Omega = tanh(beta omega / omega_max)`, filtered to widen it over the
  preheat zone, which needs a filtering pass and a halo exchange per step),
  and Jaravel's multi-step variant; the temperature-based sensor is chosen
  for its locality and because it cannot fire in non-reacting mixing of
  cold streams. Its weakness, heat loss lowering `c` in burnt gas, is not
  present in the validation cases.
- **Efficiency** (Charlette, Meneveau & Veynante 2002, with `beta = 0.5`):
  `E = (1 + min[F - 1, Gamma(F, u'_Delta / s_L, Re_Delta) u'_Delta / s_L])^beta`
  with the filter width of the thickened flame `Delta_e = F delta_L`, so the
  ratio `Delta_e / delta_L = F`; `Gamma` is their fit of the efficiency
  function, and `Re_Delta = u'_Delta Delta_e
  / nu`. In unthickened regions (`F = 1`) `E = 1`.
- **SGS velocity** `u'_Delta = c_2 Delta^3 |lap(curl u)|` with `c_2 = 2`
  (Colin et al. 2000), which removes the dilatational part of the resolved
  field near the flame. The Laplacian of the vorticity is the divergence of
  its least-squares gradient: two more gradient passes than the eddy
  viscosity. It is evaluated on owned cells and its result (`F`, `E`,
  `Omega` per cell) is exchanged once per step to the halo. Alternative:
  `u'_Delta` from the eddy viscosity (`nu_t / (C Delta)`), which with Sigma
  is also dilatation-free for planar flames, local and cheaper; kept as an
  option if the Laplacian proves noisy on tetrahedra.
- **Dynamic efficiency** (`efficiency = "dynamic"`, the default since
  #294; Charlette, Meneveau & Veynante 2002, part II; Wang, Boileau &
  Veynante 2011): Charlette's saturated power law at `Delta_e = F
  delta_L`, `E = (Delta_e / delta_L)^beta = F^beta`, with `beta` from the
  flame-surface identity between the combustion filter and a test filter
  of width `gamma Delta_e`: the total surface is the same at both widths,
  `<E_Delta |grad c|> = <E_gamma Delta |grad hat(c)|>`, so with `beta`
  uniform `gamma^beta = <hat(|grad c|)> / <|grad hat(c)|>`. `c` is the
  sensor's progress variable; `|grad c|` its least-squares gradient on the
  vertex-neighbor stencil. The test filter is `n` passes of the volume
  average over the cell and its vertex neighbors (the dynamic SGS
  procedure's filter, section 2.5), each of squared width `12 / d
  tr(cov)` (`8 h^2` on cubes); `n` (fixed at setup) is the smallest that
  makes `n` times that width reach `Delta_e^2` on average over the
  thickened cells (4 on uniform hexahedra at `n_res = 5`), and each cell's
  `gamma^2 = 1 + n width^2 / Delta_e^2` (`Delta_e = F_max delta_L`; 1.51 on
  cubes). The averages `<.>` are global, over the cells the mesh thickens
  (`F_max > 1`), summed exactly in fixed point like the dynamic SGS
  constant, so `beta` does not depend on the rank count; `ln gamma` enters
  `|grad hat(c)|`-weighted. `beta` is clipped to [0, 1] (fractal dimension
  2 to 3), and 0 when no flame is resolved (resolved surface below 1e-6 of
  the thickened volume over `Delta_e`: round-off of a uniform field), so it is a function of the
  state alone and restarts reproduce. No
  subgrid velocity and no constant: a flat resolved flame gives `beta = 0`
  and `E = 1`. Cost per step: one gradient of `c`, `n` filter passes with a
  halo exchange each, one gradient of `hat(c)` and one fixed-point
  reduction of four sums (the Colin operator's two vorticity passes are
  skipped). The integrals file gets a `TF_BETA` column.
- **Transport**: species diffusivities and the conductivity become
  `E F D_k` and `E F lambda`, and the SGS diffusivities `(1 - Omega) D_t`
  (the thickened flame is resolved, so its SGS transport is in `E`);
  viscosity is not thickened.
- **Chemistry**: rates `E omega / F`, see 6.4.
- **Inputs** (`[les.combustion]`): `model = "tfles"`, `delta_L`, `s_L`,
  `T_unburnt`, `T_burnt`, optional `n_res` (5),
  `efficiency = "dynamic" | "charlette" | "none"`; with `charlette`, `beta`
  (0.5), `subgrid_velocity` and `C_u`.

### 6.4 Chemistry rate scaling (decision 10)

Mallard's chemistry is Strang split: each owned cell is an adiabatic,
constant-volume reactor `dY/dt = omega(Y, T)/rho`. That system is
autonomous, so multiplying the rates by `s` is identical to integrating it
over `s dt` instead of `dt`. TFLES (`s = E / F`) and PaSR (`s = kappa`)
therefore only need a per-cell multiplier of the reactor's integration time.
The kinetics, Jacobian, Rosenbrock integrator, sub-step history (`CHEM_H`),
skipping of inactive cells and team-parallel lanes are untouched, so the
chemistry stays bitwise independent of rank count and team width.

### 6.5 Compatibility

- **Mixture-averaged, unity- and constant-Lewis transport**: thickening
  multiplies each `D_k` and `lambda` by the same factor, so Lewis numbers
  are unchanged.
- **Double flux**: concerns only the convective energy flux; independent.
- **Determinism**: `F`, `E`, `Omega` are per-cell functions of the state and
  of its gradients over the local stencil, exchanged to the halo by the same
  exchange as the state; the result is bitwise independent of the rank
  count. The only reduction, the dynamic efficiency's four domain sums, is
  exact in fixed point.

### 6.6 As implemented (stage 5)

- `F`, `E`, `Omega` and `E / F` are computed in `calc_dt` (once per step,
  from the state, so restarts reproduce) on owned cells: the vorticity from
  the transport gradients, exchanged to the halo, its least-squares gradient,
  and its Laplacian as the divergence of the face gradients (cell means
  corrected along the line of centroids, no flux through boundary faces);
  the fields are then exchanged to the halo (two exchanges of three values
  per cell and step).
- The thickening multiplies `LAMBDA`, every `rho D_k W_k / W` and the time
  step's `nu_eff` by `E F` after the eddy viscosity of each RHS, and the SGS
  heat and species coefficients by `1 - Omega`; viscosity is unchanged.
- `HRR` and `OMEGA_*` outputs are the modeled rates (times `E / F`).
- The SGS model in 2D builds should be Vreman for flames: WALE's eddy
  viscosity is not zero for the one-dimensional dilatation across a flame.
- Results, one-dimensional stoichiometric H2/air flame (h2o2.yaml,
  mixture-averaged; the runs' inputs took `s_L = 2.3324` m/s and `delta_L
  = 0.330` mm from Cantera at refine criteria 0.02, and the errors are against
  its grid-converged 2.3311 m/s), MUSCL and HLLC, strip cells of aspect ratio 10 (`Delta = 3.16
  dx`), `n_res = 5`:

    | Mesh | Model | `F` | Consumption speed | Displacement speed | Thermal thickness |
    |---|---|---|---|---|---|
    | 2 cells per `delta_L` | TFLES | 7.91 | 2.327 m/s (-0.2%) | 2.291 m/s (-1.7%) | 2.615 mm (`F delta_L` = 2.610 mm) |
    | 0.5 cells per `delta_L` | TFLES | 31.6 | 2.328 m/s (-0.1%) | 2.251 m/s (-3.4%) | |
    | 0.5 cells per `delta_L` | none (quasi-laminar) | 1 | 2.273 m/s (-2.5%) | 2.240 m/s (-3.9%) | one cell (numerical) |

    The thickened flame keeps the laminar speed and has the thickness `F
    delta_L` it is designed to have; the quasi-laminar flame's speed is also
    within 5% in this one-dimensional case, but its structure is one cell
    wide, set by the scheme. The displacement speeds include the slow drift
    of a long domain's flame position (they are fitted over the last half of
    the run). The thickened post-flame recombination zone is `F` times longer
    too (rates times `1 / F` while `c < 0.95`), so the peak temperature in a
    domain of a few thickened thicknesses stays below the adiabatic one
    (2224 K against 2384 K at `F = 7.9`).

### 6.7 Non-premixed and partially premixed flames (#754)

The temperature sensor of section 6.3 needs one `T_unburnt`, `T_burnt`,
`s_L` and `delta_L`: one premixed flame. Where fuel and oxidizer mix in the
domain, each mixture fraction `Z` has its own flame (or none), and a
temperature sensor also fires in hot products and mixing layers where
nothing burns, thickening diffusion there for no reason (Légier et al. 2002).
`sensor = "reaction"` replaces it:

- **Flame table.** `tools/setup/flame_table.py` computes the freely
  propagating Cantera flames of the two streams' mixtures from the
  stoichiometric `Z` towards each side until a flame fails or burns slower
  than `--min-speed`, and writes `Z`,
  `s_L`, `delta_L` (thermal thickness) and `omega_max`, the largest
  consumption rate of the sensor species in that flame. Its range is the
  flammable range.
- **Sensor.** Each cell's Bilger `Z` (from the solved species and the
  `fuel`/`oxidizer` streams, the same function as the `Z` output) selects the
  flame by linear interpolation. The raw sensor is the cell's consumption rate
  of the sensor species over that flame's `omega_max`, ramped linearly from 0
  at 1% to 1 at 5%; it is then averaged twice over each cell's vertex
  neighbors (the test filter of the dynamic efficiency), multiplied by 2 and
  clipped at 1. Outside the table's range `Omega = 0`.
- **Premixed burning only.** Before filtering, the raw sensor is zeroed
  where Takeno's flame index `grad Y_F . grad Y_O` (the sensor species and
  the oxidizer stream's main species, least-squares cell gradients) is not
  positive (Yamashita, Shimada & Takeno 1996).
- **Local flame.** `F = 1 + (max(1, n_res Delta / delta_L(Z)) - 1) Omega`,
  and the Charlette efficiency uses `s_L(Z)` and `delta_L(Z)`. The dynamic
  efficiency is an error with this sensor: its exponent is fitted from a
  premixed flame's resolved wrinkling, which a diffusion flame does not have.
- **Efficiency cap.** `efficiency_max` bounds `E` for either sensor, the
  usual guard against an efficiency that would move a lifted flame's base or
  a diffusion flame's reaction zone upstream by more than the subgrid
  wrinkling can justify.

Why the sensor only has to cover the reaction zone: in an inert part of a
steady flame, integrating the species and energy equations from the fresh
side gives `m (Y_k - Y_k,u) = rho D_k F dY_k/dx` and `m cp (T - T_u) = lambda
F dT/dx` (constant `cp` for the argument). Whatever `F` is there, the fluxes
that reach the reaction zone depend only on the state, not on how thick the
preheat zone is; `F` changes the preheat zone's thickness only. So `F` must be
uniform where the reaction rate is not negligible and may fall to 1 in the
preheat zone. A rate-based sensor is therefore enough, and does not fire in
inert mixing layers, burnt gas or at mixtures outside the flammable range.
The constants were chosen with a Python model of the sensor on the table's 26
Cantera flames of H2/N2 against air (Z from 0.144 to 0.644), sampled at
`n_res = 5` cells per thickened thickness for four cell alignments: at least
91% of each flame's consumption is in thickened cells (weighted by `Omega`),
and `Omega > 0` over at most 3.6 thickened thicknesses. Without the onset at
1%, the slow tails of the consumption rate in burnt gas switch the sensor on
there (`Omega > 0` over 140 thicknesses); without the gain only 82% of the
consumption is thickened. One or three filter passes give the same coverage
(91%); two keep the sensor smooth across a cell-scale reaction zone.

Why diffusion flames are left alone: a diffusion flame has no thickness of
its own; the flow's mixing sets it, and on an LES mesh that mixing is
resolved by construction. Thickening it multiplies the diffusion that feeds
it. In a planar counterflow flame of H2/N2 against air (strain 960 1/s,
5 x 2.5 mm, HLLC, MUSCL), whose heat release spans the whole mixing layer (Z
from 0.03 to 0.96, peak at Z = 0.1 to 0.15, a leaky hydrogen flame), the
sensor without the flame index covered Z = 0.16 to 0.5 with `Omega = 1` at
`F` = 2.0 (139 um cells) and 1.5 (104 um), and the integrated heat release
rose by 18% and 9% over the same meshes unthickened (2716 and 2688 W/m,
within 1% of each other): the thickened band is as wide as the mixing layer,
so the gradients that feed the flame do not drop by `F` while the
diffusivity rises by it. All of that heat release has opposed fuel and
oxidizer gradients; the flame index removes the thickening there.

Cost and determinism: one extra evaluation of the chemistry's production
rates on owned cells per step (as the `HRR` output), the two mass fractions'
gradients, and two halo exchanges (before each filter pass); no
reductions, so the fields are independent of the partition. Restarts
reproduce, as for the temperature sensor, since the sensor is computed from
the state in `calc_dt`.

## 7. Tests (each must fail under a plausible bug)

- **Model kernels** (exact values): Sigma, WALE, Vreman, Smagorinsky on
  analytic gradients: pure shear (WALE, Vreman, Sigma give 0;
  Smagorinsky `(C Delta)^2 |s|`), solid rotation (Smagorinsky and Sigma give
  0, WALE and Vreman positive), isotropic and axisymmetric expansion (Sigma
  0), a generic gradient against an independent SVD / eigenvalue
  evaluation, invariance under a random rotation `R g R^T` and under adding
  a uniform velocity (gradients unchanged), and scaling `nu_t ~ Delta^2 |g|`.
- **Filter width**: `Delta^d = V` per cell on every cell type; a test that
  turns red if the width uses an edge length, the inverse, or the
  measure of axisymmetric runs.
- **Solver**: `[les]` off is byte-identical to no `[les]`; a decaying
  random field loses kinetic energy faster with the model than without, by
  the amount the budget reports; laminar Couette and Poiseuille flows are
  unchanged by Sigma and WALE (pure shear, `mu_t = 0` to round-off) but not
  by Smagorinsky; the budget's `KE_RATE_SGS` equals `-int 2 mu_t |S^d|^2 dV`
  computed independently on a smooth field; `MU_T` output and the time
  step include `nu_t`.
- **Mixtures**: SGS species fluxes sum to zero; a uniform-composition flow
  is unchanged by `Sc_t`.
- **MPI**: distributed runs with `[les]` (2D WALE and Vreman, 3D Sigma;
  single gas and mixture; hybrid flux; TFLES) match serial runs bitwise.
- **Hybrid flux**: KEEP conserves kinetic energy to round-off with FO
  reconstruction on a periodic mesh of triangles (and tetrahedra) without
  viscosity; a shock tube still captures the shock (sensor at 1) and
  matches the exact solution as the Riemann solver alone does; free-stream
  preservation.
- **TFLES**: a 1D laminar flame thickened by `F = 4` and 8 keeps `s_L`
  within 2% and its thickness scales by `F` within 5%; `Omega` is 0 in
  fresh and burnt gas; `E = 1` for `u' = 0`; the chemistry multiplier
  `s` integrates exactly like rates scaled by `s` for a 0D reactor.

## 8. Validation

Each case is an example with its reference data, analysis tool and the
results quoted in its input header, like `examples/isotropic_turbulence`.
Every case runs three ways at the main resolution: **model on**, **model
off** (same scheme, same mesh) and with the **default upwind flux** instead
of the hybrid one, plus a **grid refinement** with the model on, and
reports the dissipation budget. The proof that the model, not the scheme,
does the work is that (a) `eps_num <= 0.5 eps_sgs`, (b) model-off differs
from the reference by much more than model-on, and (c) model-on results
converge toward the reference under refinement without retuning.

### 8.1 Decaying isotropic turbulence (Comte-Bellot & Corrsin 1971)

- Grid turbulence at `M = 5.08 cm`, `U_0 = 10 m/s`, stations
  `t U_0 / M = 42, 98, 171`. Periodic box of side `L = 11 M` (about ten
  integral scales), air viscosity; a fictitious
  sound speed sets the turbulent Mach number to 0.1 (same Reynolds number;
  compressibility effects below 1% in kinetic energy).
- Initial field: random solenoidal velocity matching the measured spectrum
  at station 1, truncated at the grid cutoff (`tools/`), uniform density and
  pressure; a short pre-run (`0.5` eddy turnover) to establish
  phase correlations is excluded from the comparison, as is common.
- Meshes `32^3` and `64^3` hexahedra (plus `64^3` tetrahedra to test the
  unstructured path), TENO5 and MUSCL, hybrid flux, Sigma (and WALE,
  Vreman, Smagorinsky at $64^3$).
- **Targets**: spectra at stations 2 and 3 within 15% of the measurements
  for `k < 2/3 k_c` (`k_c = pi N / L`); resolved kinetic energy within 5% of
  the measured energy integrated up to `k_c`; `eps_num <= 0.5 eps_sgs` over
  stations 2-3. Model-off must show the pile-up at `k_c` (central flux) or
  the over-dissipation (upwind), and miss these targets.

#### Results (stage 3, `examples/cbc_les`)

![LES spectra against Comte-Bellot & Corrsin](../images/cbc_les_validation.png)

Hexahedra, MUSCL without limiter, initial phases developed by two rescaled
pre-runs. Spectral error: log10 RMS of `E_LES / E_CBC` for `k <= 2/3 k_c`;
energy: resolved energy over the measured energy up to `k_c`; budget:
shares of the total dissipation of resolved energy, averaged over t = 0 to
station 3 (stations 2 / 3 for the first two columns):

| Mesh | Flux | Model | Spectral error | Energy | Numerical | SGS | Molecular |
|---|---|---|---|---|---|---|---|
| 32³ | hybrid | Sigma | 0.153 / 0.151 | 1.54 / 1.51 | -0.012 | 0.830 | 0.182 |
| 32³ | hybrid | Sigma `C = 1.8` | 0.103 / 0.082 | 1.29 / 1.20 | -0.002 | 0.891 | 0.111 |
| 64³ | hybrid | Sigma | 0.107 / 0.104 | 1.25 / 1.02 | 0.013 | 0.691 | 0.296 |
| 64³ | hybrid | Sigma `C = 1.8` | **0.058 / 0.063** | 1.08 / 0.97 | 0.013 | 0.796 | 0.191 |
| 64³ | hybrid | WALE | 0.090 / 0.086 | 1.20 / 0.98 | 0.007 | 0.730 | 0.263 |
| 64³ | hybrid | Vreman | 0.108 / 0.106 | 1.25 / 1.02 | 0.012 | 0.689 | 0.298 |
| 64³ | hybrid | Smagorinsky | 0.099 / 0.094 | 1.23 / 1.01 | 0.014 | 0.703 | 0.283 |
| 64³ | hybrid | none | 0.226 / 0.375 | 1.81 / 1.76 | -0.077 | 0 | 1.077 |
| 64³ | HLLC | Sigma `C = 1.8` | 0.154 / 0.217 | 0.95 / 0.93 | **0.463** | 0.435 | 0.103 |
| 64³ | HLLC | none (implicit LES) | 0.135 / 0.114 | 1.20 / 1.12 | **0.838** | 0 | 0.162 |
| 128³ | hybrid | Sigma | **0.063 / 0.085** | 1.03 / 0.91 | 0.020 | 0.522 | 0.459 |
| 128³ | hybrid | Sigma `C = 1.8` | 0.124 / 0.141 | 0.98 / 0.92 | 0.019 | 0.651 | 0.330 |
| 128³ | hybrid | none | 0.182 / 0.249 | 1.13 / 0.77 | 0.018 | 0 | 0.982 |

Findings:

- **With the hybrid flux the model does the work**: numerical dissipation
  is 1-2% of the total at every resolution (`eps_num / eps_sgs <= 0.04`,
  against the criterion 0.5). Model-off runs pile energy up at `k_c` (the
  spectrum rises by an order of magnitude) and miss the spectrum by 2-4
  times the model-on error.
- **With HLLC everywhere the scheme does the work**: 84% of the dissipation
  without a model and still 46% with one (`eps_num / eps_sgs = 1.06`), so
  such runs are implicit LES whatever the model; implicit LES matches the
  spectrum about as well as the explicit models at their default constants,
  which is why a budget, not the spectrum alone, is needed to tell them
  apart.
- **Model constant and resolution**: at $64^3$ (`k_c` in the inertial range)
  every model at its literature constant leaves a pile-up over the last
  third of the wavenumbers; Sigma with `C = 1.8` matches the spectrum to
  0.06 decades (15%). At $128^3$ the literature constant (1.35) is the best
  (0.06-0.09 decades) and 1.8 over-dissipates. The second-order
  discretization's own transfer function acts like a larger filter on the
  coarser mesh. Recommendation: keep `C = 1.35` (the default), use 1.5-1.8
  when `k_c` lies in the inertial range, and check with the budget and the
  spectrum. The channel (8.2) brackets the same range.
- **TENO-E with KEEP on its reconstructed states** ($32^3$) gave `eps_num = -0.22`:
  the nonlinear stencil selection feeds energy into the resolved field when
  nothing upwinds it. TENO with the hybrid flux therefore feeds KEEP the cell
  values (section 4.4), which matches MUSCL without limiter at ten times the
  cost; MUSCL stays the scheme for LES of smooth turbulence.
- The targets of this section (15% for every `k <= 2/3 k_c`) are met in the
  mean (0.06 decades = 15%) but not point by point: the largest single-shell
  deviation is 31-47%, at the lowest shells (few modes, realization noise of
  one random field) and near `2/3 k_c`.

### 8.2 Turbulent channel flow (Moser, Kim & Mansour 1999; Lee & Moser 2015)

- `Re_tau = 395` (and 590): box `2 pi h x 2 h x pi h`, periodic in x and z,
  isothermal no-slip walls, constant mass flow forcing at the bulk Reynolds
  number of the DNS (`Re_b = 2 h U_b / nu` about 13,700 for 395), bulk Mach 0.2.
  **Depends on #172** (mass-flow forcing and mesh stretching).
- Mesh: `Delta x+ ~ 40-50`, `Delta z+ ~ 20`, first cell `y+ < 1`, tanh
  stretching: 64 x 64 x 64 hexahedra at 395 (96 x 96 x 96 at 590), plus a
  coarser `48^3` for refinement.
- **Targets**: friction Reynolds number within 3% of the DNS (equivalently
  `C_f` within 6%); mean velocity `U+` within 3% across `y+ = 30-300`;
  peak `u'_rms+` within 10% and at `y+` 10-20; `v'_rms+`, `w'_rms+` and
  `-<u'v'>+` within 10% of their peaks. Model-off at the same mesh must
  miss `Re_tau` and the peak `u'_rms+` by more than twice the model-on
  error. Budget reported per wall-normal band.

#### Results (stage 4, `examples/channel_les`)

![LES of the channel at Re_tau = 395 against MKM](../images/channel_les_validation.png)

`Re_tau = 395`, hybrid flux, MUSCL without limiter, averaged over t =
100-300 $h/U_b$ (11-12 $h/u_\tau$), resolved fluctuations; dissipation shares of
the kinetic-energy budget over the same window:

| Mesh | Flux | Model | `Re_tau` (392.2) | `Cf` | `U+(30)` / `U+(100)` (13.49 / 16.53) | peak `v_rms+` (1.00) | numerical / SGS / molecular |
|---|---|---|---|---|---|---|---|
| 64³ | hybrid | Sigma | 402.3 (+2.6%) | +4.8% | 13.10 / 16.24 | 0.89 | 3.5 / 12.6 / 83.9% |
| 64³ | hybrid | Sigma `C = 1.8` | 389.4 (-0.7%) | -1.9% | 13.68 / 16.98 | 0.85 | 2.8 / 16.6 / 80.6% |
| 64³ | hybrid | none | 420.1 (+7.1%) | +14.2% | 12.27 / 15.16 | 0.97 | 5.0 / 0 / 95.0% |
| 64³ | HLLC | Sigma `C = 1.8` | 317.6 (-19%) | -35% | 17.86 / 22.05 | 0.78 | **13.5** / 5.4 / 81.1% |
| 48³ | hybrid | Sigma `C = 1.8` | 381.3 (-2.8%) | -5.9% | 14.09 / 17.47 | 0.80 | 3.2 / 17.9 / 78.9% |
| 48³ | hybrid | none | 405.3 (+3.3%) | +6.3% | 12.67 / 15.74 | 0.98 | 6.1 / 0 / 93.9% |

Findings:

- At $64^3$ both Sigma constants meet the `Re_tau` target (3%) and the mean
  profile target (3% for y+ = 30-300); without a model `Re_tau` is 7% high,
  more than twice the model-on errors. `v_rms+` is 11-15% low (only the
  resolved part is counted) and misses the 10% target; `u_rms`, `w_rms` and
  `-u'v'` are within 10%.
- At $48^3$ the model-off run is closer to MKM in `Re_tau` than at $64^3$ and
  than the model-on run at $48^3$ (+3.3% against -2.8%): on this mesh the
  model-off result benefits from compensating errors, so the $48^3$ pair does
  not discriminate; the $64^3$ pair does. Sigma's error decreases under
  refinement (-2.8% -> -0.7% for `C = 1.8`).
- The SGS model carries 13-18% of the dissipation of resolved energy; most
  of it is molecular at this wall-resolved resolution. The hybrid flux's
  numerical dissipation is 3-6% (`eps_num / eps_sgs` = 0.17-0.28, within the
  criterion 0.5).
- **With HLLC instead of the hybrid flux the result is wrong and the budget
  says why**: the scheme removes 2.5 times as much resolved energy as the
  model (13.5% against 5.4%), the near-wall streaks are too strong (peak
  `u_rms+` 3.77), the turbulent momentum transfer too weak, and `Re_tau`
  19% low (`Cf` -35%).
- **The DNS at `Re_tau = 180`** (`examples/channel_retau180`, 192 x 96 x
  128, no model; #209), averaged over t = 80-160 $h/U_b$: with HLLC 6.8% of
  the dissipation is numerical and `Re_tau = 173.7` (-2.5% from MKM's
  178.1, as the example's 172.6); with the hybrid flux 0.9% is numerical and
  `Re_tau = 179.8` (+0.9%). The upwind dissipation explains most of that
  DNS's deficit.

#### Results at `Re_tau = 590` (`examples/channel_les/input_590.toml`)

![LES of the channel at Re_tau = 590 against MKM](../images/channel_les_590.png)

$96^3$ hexahedra (dx+ = 38, dz+ = 19, dy+ = 0.87 at the wall), the numerics
of the 395 case, `Re_b = 21,907` (MKM's `U_b+ = 18.65`), averaged over t =
60-200 $h/U_b$ (7.6-8.1 $h/u_\tau$) after the synthetic initial field (the
figure: Sigma with Scotti's width, the default). MKM's `Re_tau = 587.2`:

| Model | `Re_tau` | `Cf` | `U+(30)` / `U+(100)` (13.53 / 16.54) | peak `u_rms+` (2.77) | peak `v_rms+` (1.04) | numerical / SGS / molecular |
|---|---|---|---|---|---|---|
| Sigma, Scotti width (default) | **596.6 (+1.6%)** | +2.9% | 13.33 / 16.43 | 2.84 | 0.95 | 3.3 / 16.2 / 80.6% |
| Sigma, `V^(1/3)` | 611.0 (+4.1%) | +7.9% | 12.90 / 15.88 | 2.83 | 0.96 | 2.3 / 13.5 / 84.2% |
| none | 632.7 (+7.8%) | +15.7% | 12.18 / 14.92 | 2.78 | 1.02 | 3.3 / 0 / 96.7% |

- With Scotti's width the targets of this section hold at 590: `Re_tau`
  within 3% (1.6%), the mean profile within 2% for y+ = 30-100, `u_rms`,
  `w_rms` and `-u'v'` within 10%. With `V^(1/3)` the model halves the
  model-off error but misses the `Re_tau` target (+4.1%); the cells are the
  same in wall units as at 395, and the near-wall ones are the more
  anisotropic, so the width matters more. `eps_num / eps_sgs` = 0.20 and
  0.17.
- **`v_rms+`** is 8-9% low at 590 and 11-12% low at 395 on $64^3$ (dx+ = 39,
  dz+ = 19), 8% low at 395 on 96 x 64 x 96 (dx+ = 26, dz+ = 13; `Re_tau`
  396.3, +1.0%): it improves with the streamwise and spanwise resolution and
  barely depends on the model (Scotti 0.88, `V^(1/3)` 0.89, `C = 1.8` 0.85,
  the dynamic constant 0.91, no model 0.97 at 395), so it is the resolution
  of the wall-normal motions of the near-wall cycle. Only the resolved part
  is counted; an isotropic SGS share `2/3 k_sgs` from Yoshizawa's estimate
  would add about 1%.

### 8.3 Reacting validation

1. **Laminar flame invariance** (stage 5, H2/air and CH4/air, existing
   `premixed_flame`): with `F = 1, 4, 8`, `s_L` within 2% of the
   unthickened flame and of Cantera; thickness ratio within 5% of `F`.
2. **Flame-vortex or flame in decaying turbulence** (2D/3D periodic box,
   no inflow needed): turbulent consumption speed against the efficiency
   function's prediction `E s_L` at modest `u'/s_L`; model-off (`E = 1`)
   comparison.
3. **Volvo bluff-body flame** (Sjunnesson, Henrikson & Löfström 1992),
   propane/air `phi = 0.65`, non-reacting
   and reacting: mean and RMS axial velocity at `x/h = 0.375, 0.95, 1.53,
   3.75, 9.4` within 10% of `U_b`, and the recirculation length. Results
   below: non-reacting done; reacting set up but not run at an acceptable
   thickening (see its plan).

#### Results: premixed flame in decaying turbulence (`examples/flame_turbulence`)

![DNS and TFLES of the H2/air flame in decaying turbulence](../images/flame_turbulence_render.png)

![Flame speed, consumption speed, flame surface and temperature PDFs](../images/flame_turbulence_les.png)

DNS reference (`input.toml`): stoichiometric H2/air, `S_L = 2.332` m/s,
`delta_L = 0.330` mm, 224 x 128 x 128 cells of `delta_L / 10`, `u' = 2.1
S_L`, `l_t / delta_L = 2.4`, `Ka = 2.0`; `h / eta = 1.4`, numerical
dissipation 0.4% of the total. The turbulent flame speed `S_T` is the rate
at which the fresh-gas volume (`theta < 0.5`, smooth) decreases per unit
cross-section (the fresh gas is at rest against the closed end), fitted
over the window. LES (`les.toml`): the same initial field box-filtered to
`Delta = 4, 8, 16` DNS cells (0.40, 0.80, 1.60 `delta_L`; `F = 2, 4, 8`
at `n_res = 5`), domains extended on the burnt side so the thickened
burnt-gas profile is not truncated. Variants: TFLES with Colin's subgrid
velocity (the default until #294), TFLES with `u' = C_u nu_t / Delta` (`C_u = 28`),
TFLES with `E = 1`, quasi-laminar (Sigma model, no flame model), and no
model at all. Laminar check: the thickened laminar flames in the same
domains give `S_T / S_L` = 0.98-1.03.

`S_T / S_L` and its error against the DNS (1.132 over 0.2-0.4 ms; 1.233
over 0.3-0.4 ms, when the wrinkling has developed):

| `Delta / delta_L` | Colin (default until #294) | `C_u = 28` | `E = 1` | quasi-laminar | no model |
|---|---|---|---|---|---|
| 0.4 (`F = 2`) | 1.056 (-6.7%) / 1.114 (-9.7%) | 1.065 (-5.9%) / 1.126 (-8.7%) | 1.050 (-7.2%) | 1.088 (-3.9%) / 1.156 (-6.2%) | 1.086 (-4.0%) |
| 0.8 (`F = 4`) | 1.053 (-6.9%) / 1.136 (-7.9%) | 1.034 (-8.6%) / 1.082 (-12%) | 0.985 (-13%) | 1.166 (+3.0%) / 1.265 (+2.6%) | 1.164 (+2.8%) |
| 1.6 (`F = 8`) | **2.240 (+98%)** / 2.361 (+91%) | 1.008 (-11%) / 1.042 (-16%) | 0.947 (-16%) | 1.051 (-7.1%) / 1.221 (-1.0%) | 1.058 (-6.6%) |

(two numbers: windows 0.2-0.4 / 0.3-0.4 ms.)

- **TFLES** converges to the DNS from below as `Delta` decreases and is
  smooth in time (rms deviation of `S_T(t)` from the DNS 8-20%), with
  `|eps_num / eps_sgs| <= 0.14` (Colin r16: 0.20). The thickened flame
  loses most of the resolved wrinkling at `F = 8` (resolved surface 0.96
  of the cross-section against the DNS's 1.13), so `E` must supply it.
- **Colin's subgrid velocity overshoots at `Delta = 1.6 delta_L`**: mean
  `E = 2.10` and `S_T` +98%. The a priori test on the filtered DNS
  (`examples/flame_turbulence/tfles_apriori.py`, t = 0.125-0.2 ms, fresh gas next to the flame)
  shows why: Colin's `u' = 2 Delta^3 |lap(curl u)|` is 3.3 / 7.0 / 10 `S_L`
  at `Delta` = 0.4 / 0.8 / 1.6 `delta_L`, while the DNS's velocity
  fluctuation below `F delta_L` is 0.6 / 1.0 / 1.2 `S_L` (5-8 times less);
  the wrinkling factor of the DNS's flame surface at the scale `F
  delta_L` is 1.003 / 1.009 / 1.022, against Colin's `E` = 1.01 / 1.16 /
  1.80. On coarse meshes the operator is dominated by the largest resolved
  eddies, which the factor 2 calibration of Colin et al. (at `Delta` well
  inside the inertial range) does not cover. Lowering `beta` to 0.3 halves
  the overshoot (`S_T` 1.24 at `F = 8`) but does not fix the operator.
- **Option `subgrid_velocity = "eddy_viscosity"`**: `u' = C_u nu_t /
  Delta`. On the same filtered DNS, Mallard's Sigma `nu_t` gives `C_u` =
  22 / 28 / 39 at the three widths (a priori, `Delta`-dependent).
  Sensitivity a posteriori, `S_T` over 0.2-0.4 ms: `C_u` = 22 / 28 / 39
  gives 0.975 / 1.008 / 1.138 at `F = 8` and 1.013 / 1.034 / 1.101 at `F =
  4`. It removes the overshoot, but `C_u` is calibrated on this DNS.
- **Quasi-laminar and model-off** runs have the closest mean `S_T` on
  coarse meshes but are erratic in time (rms deviation 32-36% at `Delta >=
  0.8 delta_L`): the flame is one or two cells thick, its speed is set by
  the scheme, and the numerical dissipation is 15% (quasi-laminar, `F =
  8`; `eps_num / eps_sgs` = 0.39) and 21% (no model) of the total. They
  are not LES by the criterion of section 4.2 at `Delta = 1.6 delta_L`.
- Temperature PDFs in the flame brush (DNS box-filtered to the LES
  width): L1 distance 0.32 / 0.58 / 0.64 for TFLES, 0.04 / 0.12 / 0.33
  quasi-laminar. TFLES puts the brush at intermediate temperatures, as a
  thickened flame must; the unthickened flame matches the filtered DNS's
  bimodal shape better at small `Delta`.

**Independent check (case 2)**, not used for any calibration: a second DNS
with a different turbulent field (seed 2, `u' = 1.42 S_L`, `l_t = 0.75`
mm, 176 x 96 x 96 cells of `delta_L / 10`, to 0.35 ms) and the same LES
variants. The turbulence is weaker and the flame stays nearly flat (DNS
resolved surface 0.97-1.00, `S_T / S_L` = 0.996 over 0.15-0.35 ms), so the
case tests whether a model invents wrinkling that is not there:

| `Delta / delta_L` | Colin (default until #294) | `C_u = 28` | `E = 1` | no model |
|---|---|---|---|---|
| 0.4 | 0.990 (-0.5%) | 0.991 (-0.5%) | 0.991 (-0.5%) | 0.989 (-0.6%) |
| 0.8 | 0.960 (-3.6%) | 0.974 (-2.2%) | 0.975 (-2.0%) | 0.989 (-0.7%, rms 46%) |
| 1.6 | **1.964 (+97%)**, `E = 1.78` | 0.993 (-0.2%), `E = 1.03` | 1.001 (+0.5%) | 0.930 (-6.6%, rms 47%) |

Colin's operator doubles the flame speed at `Delta = 1.6 delta_L` here too,
with almost no subgrid wrinkling to model; `C_u = 28` stays within 4% at
every width (over 0.25-0.35 ms as well). This confirms the overshoot and
that the eddy-viscosity velocity does not add spurious wrinkling, but it
cannot validate the magnitude of `C_u`: `E = 1` is as good in this case.
In the weak turbulence the SGS dissipation is small and `eps_num` is
negative (the scheme adds no dissipation of its own); `eps_num <= 0.5
eps_sgs` holds for every TFLES run of both cases.

**Decision (#222).** Colin's operator stayed the default (the published
model) and `subgrid_velocity = "eddy_viscosity"` (`C_u = 28`) became an
opt-in. Colin's efficiency overpredicts the turbulent flame speed by about
a factor of 2 at `Delta = 1.6 delta_L` (`F = 8`) in both cases, and is
within 10% for `Delta <= 0.8 delta_L`. `C_u = 28` is calibrated a
priori on case 1 and only checked for the absence of overshoot on case 2;
`S_T` changes by -3% to +13% over the a priori range `C_u` = 22-39 (case 1, `F = 8`).
Superseded by the dynamic efficiency below.

#### Dynamic efficiency (#294)

`efficiency = "dynamic"` (section 6.3: `E = F^beta`, `beta` from the
flame-surface identity with a test filter of `gamma = 1.51`, no subgrid
velocity, no constant), on the same LES of both cases, same initial states
(case 1: the archived ones; case 2: regenerated from its HIT pre-run, seed
2 with `u' = 3.4` m/s, whose LES initial kinetic energies match the
archived runs' to 1e-12). Colin's `F = 8` runs were repeated on the same
build and reproduce 2.240 and 1.964.

`S_T / S_L` against the DNS (case 1: 1.132 over 0.2-0.4 ms / 1.233 over
0.3-0.4 ms; case 2: 0.996 over 0.15-0.35 ms / 1.000 over 0.25-0.35 ms),
with the mean `E` in the flame:

| Case, `Delta / delta_L` | dynamic | Colin | `C_u = 28` | `E = 1` |
|---|---|---|---|---|
| 1, 0.4 (`F = 2`) | 1.082 (-4.4%) / 1.151 (-6.7%), `E` 1.03 | -6.7% / -9.7% | -5.9% / -8.7% | -7.2% |
| 1, 0.8 (`F = 4`) | 1.068 (-5.7%) / 1.119 (-9.2%), `E` 1.07 | -6.9% / -7.9% | -8.6% / -12% | -13% |
| 1, 1.6 (`F = 8`) | 1.045 (-7.7%) / 1.066 (-14%), `E` 1.09 | **+98%** / +91% | -11% / -16% | -16% |
| 2, 0.4 | 0.996 (0.0%) / 0.996 (-0.4%), `E` 1.005 | -0.5% | -0.5% | -0.5% |
| 2, 0.8 | 0.985 (-1.1%) / 0.971 (-2.9%), `E` 1.01 | -3.6% | -2.2% | -2.0% |
| 2, 1.6 | 1.055 (+5.9%) / 1.107 (+11%), `E` 1.05 | **+97%** | -0.2% | +0.5% |

- The overshoot is gone on both cases without calibration: within 8% of
  the DNS at every width over the main windows (14% and 11% over the late
  windows at `F = 8`), against Colin's factor of 2 at `F = 8`. On case 1,
  where the flame wrinkles, it is closer to the DNS than `C_u = 28` and `E
  = 1` at every width and window, and than Colin except at `F = 4` over the
  late window. On the nearly flat case 2 it adds 5-11% at `F = 8`, where
  `C_u = 28` and `E = 1` add nothing: the remaining bias.
- `beta` (integrals column `TF_BETA`) is 0.01-0.10 on case 1 and
  0.005-0.04 on case 2, rising as the flame wrinkles; `|eps_num /
  eps_sgs|` (window means) 0.03 / 0.07 / 0.12 (case 1) and 0.38 / 0.26 /
  0.46 (case 2; `E = 1` 0.37, `C_u = 28` 0.40 at `F = 8`).
- **A priori** (`examples/flame_turbulence/tfles_apriori.py` on the extracted DNS snapshots:
  the DNS top-hat filtered at `F delta_L` on the LES mesh, the model's test
  filter and global sums), against the wrinkling factor `Xi` of the DNS
  surface at the scale `F delta_L`:

    | Snapshot | `Xi` (`F` = 2 / 4 / 8) | dynamic `E` |
    |---|---|---|
    | case 1, 0.2 ms | 1.004 / 1.011 / 1.025 | 1.009 / 1.044 / 1.135 |
    | case 1, 0.4 ms | 1.082 / 1.203 / 1.404 | 1.095 / 1.332 / 1.368 |
    | case 2, 0.2 ms | 1.002 / 1.004 / 1.007 | 1.006 / 1.026 / 1.114 |
    | case 2, 0.35 ms | 1.009 / 1.023 / 1.036 | 1.015 / 1.043 / 1.157 |

    It follows the DNS's wrinkling as it grows (Colin's `E` at 0.125-0.2 ms:
    1.01 / 1.16 / 1.80) but overpredicts by up to 11% at `F = 8` when the
    flame is nearly flat: `Delta_e = 8 delta_L` exceeds the integral scale
    (`l_t` = 2.3-2.4 `delta_L`) and the test-filtered width `gamma Delta_e`
    = 12 `delta_L` is that of the box (9.6-12.8 `delta_L`), so the surface it removes is large-scale tilt of the
    front, which the power law extrapolates down to `delta_L`. The thickened
    LES flame resolves less wrinkling than the filtered DNS, so a posteriori
    `E` is lower (1.05-1.09 at `F = 8`).

- Cost (the `flame_3d` benchmark, 221,184 hexahedra, one A100, two runs
  each): 14.7 ms per step outside the chemistry against 13.6 ms with
  Colin's operator or `eddy_viscosity` (+8%); the chemistry's cost follows
  `E / F`.

**Decision (#294).** The dynamic efficiency is the default: it removes
Colin's overshoot on both cases with no constant to calibrate and is
within 8% of the DNS at `Delta = 0.4-1.6 delta_L`. Colin
(`efficiency = "charlette"`) and `C_u = 28` (`subgrid_velocity =
"eddy_viscosity"`) remain available; the Volvo input and the `flame_3d`
benchmark keep `charlette` with `eddy_viscosity`.

#### Results: partially premixed laminar flames (reaction sensor, #754)

H2:N2 = 1:1 against air at 300 K, 1 atm, h2o2.yaml, mixture-averaged
transport, MUSCL, HLLC, SSPRK3, `efficiency = "none"`, the table of
`tools/setup/flame_table.py` (51 flames, `Z` = 0.144 to 0.644, `Z_st` =
0.304). Speeds from `mallard post flame` against the table's `s_L`.

Planar premixed flames (`tools/setup/flame_restart.py`, strips 3 cells wide,
square cells, 30 flame times), consumption speed error:

| `Z` (phi) | reaction, 1 cell per `delta_L`, `n_res` = 5 (`F` = 5) | reaction, `n_res` = 10 | no model, same mesh |
|---|---|---|---|
| 0.184 (0.52) | -5.6% | -0.2% | -0.2% |
| 0.244 (0.74) | -5.3% | +0.1% | -0.7% |
| 0.304 (1.0) | -3.7% (temperature sensor -3.2%) | -0.4% (temperature -0.5%) | -18.7%, unsteady |
| 0.404 (1.5) | -3.9% | -1.5% | -27%, unsteady |
| 0.504 (2.3) | -4.9% | -2.1% | -37%, unsteady |
| 0.584 (3.2) | -7.2% | -4.2% | -41%, unsteady |

At half a cell per `delta_L` (`F` = 10) the errors at `Z` = 0.244, 0.304 and
0.504 are -4.0%, -3.7% and -4.9%: they depend on `n_res`, not on `F`, and the
two sensors agree, so the error is the discretization of the thickened flame
over 5 cells. The flame index leaves these flames unchanged (-3.68% and
-7.18% at 0.304 and 0.584 with it, -3.68% and -7.20% without). At 3 and 4
cells per `delta_L` (`F` = 1.67, 1.25) the flame at `Z_st` burns 4.8% and
4.7% slow, against 11.6% and 7.2% without the model.

Counterflow diffusion flame: plug inlets 5 mm apart, momentum-balanced (air
at 2 m/s, fuel at 2.78 m/s, strain 960 1/s), 2.5 mm high with a symmetry
plane and a pressure outlet, steady after 3 ms (mean of 11 outputs to 4 ms):

| Cells (size) | Model | Heat release (W/m) | `T_max` on the axis |
|---|---|---|---|
| 144 x 72 (34.7 um) | none (reference) | 2652 | 1713 K |
| 48 x 24 (104 um) | none | 2688 (+1.3%) | 1728 K |
| 48 x 24 | reaction sensor | 2688 (+1.3%), `Omega = 0` everywhere | 1728 K |
| 48 x 24 | reaction sensor without the flame index | 2921 (+10.1%), `F` = 1.53 | 1709 K |
| 36 x 18 (139 um) | none | 2716 (+2.4%) | 1743 K |
| 36 x 18 | reaction sensor | 2716 (+2.4%), `Omega = 0` everywhere | 1743 K |
| 36 x 18 | reaction sensor without the flame index | 3213 (+21.2%), `F` = 2.03 | 1682 K |

`Omega` is zero wherever the heat release is below 1% of its peak in every
run (no thickening in the mixing layers away from the flame or in the burnt
gas); the rise without the flame index is section 6.7's.

Triple flame (`examples/triple_flame/tfles`: the thick mixing layer, 12
`delta_L`, of `examples/triple_flame/thick` at 3 cells per `delta_L`;
`examples/triple_flame/triple_flame_analysis.py`, fitted over 5-10 flame
times of the continuation at `u_in` = 2.5 `s_L`):

| Cells per `delta_L` | Model | `U_F / s_L` | `S_tip / s_L` | `U_F / S_tip` |
|---|---|---|---|---|
| 3 | reaction sensor | 2.10 | 1.28 | 1.64 |
| 3 | reaction sensor without the flame index | 2.09 | 1.28 | 1.64 |
| 3 | none | 2.11 | 1.29 | 1.63 |
| 4 | reaction sensor | 2.24 | 1.30 | 1.72 |
| 4 | none | 2.25 | 1.31 | 1.72 |
| 12 | none (`thick`, reference) | 2.45 | 1.30 | 1.90 |

The tip burns at the resolved speed on the coarse meshes; the deficit in
`U_F` is the streamlines' divergence ahead of the tip, the same with and
without the model, and converges at second order in the cell size (14% at 3
cells, 8% at 4). It is not the drift of a flame that is not held: at `u_in`
= 2.1 `s_L` the tip stays within 0.15 `delta_L` and `U_F / s_L` = 2.09. At
these `F` the model neither helps nor hurts the edge flame; a mesh coarse
enough for large `F` would also thicken the flame against the mixing layer
(`D_TF / F`), which lowers `U_F` (Ruetsch et al. 1995), so the triple flame
is a test of the sensor's coverage, not of the closure at large `F`.

#### Results: non-premixed flame in decaying turbulence (PaSR, experimental)

DNS: an H2/N2 (25% H2) - air counterflow diffusion flame profile (`K = 160`
1/s, peak 1544 K, `Z_st = 0.556`) in the box and turbulence of the premixed
DNS, pressure outlets on both ends, to 0.4 ms (`examples/flame_turbulence/flame_turbulence.py
init --x-f`, `analyze --z-fuel --z-st`). LES at `Delta` = 0.27 and 0.53 mm
(8 and 16 DNS cells) with the Sigma model and `[les.combustion] model =
"pasr"`, against quasi-laminar chemistry. Heat release over 0.2-0.4 ms
(DNS: stoichiometric surface 1.58, `T` there 1262 K):

| `Delta` | PaSR | quasi-laminar |
|---|---|---|
| 0.27 mm | -10.7% (`kappa` 0.62 at `Z_st`) | +16.6% |
| 0.53 mm | -50% (`T_st` 892 K: near extinction; `kappa` 0.26) | +41% |

`eps_num / eps_sgs` ≤ 0.10 (PaSR) and 0.23 (quasi-laminar). PaSR moves the
heat release the right way at the finer width and overcorrects at the
coarser one, where `tau_mix = Delta^2 / (nu + nu_t)` with `C_mix = 1`
overestimates the mixing time; it ships as experimental, not as a default.

#### Results: Volvo bluff body, non-reacting (`examples/volvo_bluff_body`)

![LES of the non-reacting Volvo bluff-body flow against the LDA data](../images/volvo_cold_les.png)

The rig of Sjunnesson et al. at the conditions of the AIAA Model Validation
for Propulsion workshop: a channel of height `3 D` with an equilateral
triangle of edge `D = 40` mm, air at 288 K and `U_b = 16.6` m/s
(`Re_D = 45,000`), span periodic over `2 D` (the workshop's choice; the rig
is `6 D` wide), inlet `5 D` upstream of the base (`inlet_state` with `nscbc`, with
digital-filter turbulence, `u' = 5% U_b`, `L = 10` mm), outlet `17 D`
downstream (`outlet_pressure` with `nscbc`), no-slip adiabatic walls without a wall model.
Sigma with Scotti's width, hybrid flux, MUSCL without limiter, 2.7M
hexahedra (`examples/volvo_bluff_body/make_volvo_mesh.py`): `Delta = 1.25` mm `= D / 32` in the
near wake and shear layers, 0.6 mm at the separation corners. Statistics
over 0.08-0.30 s (about 26 shedding periods, 4 flow-throughs of the
domain), averaged over the span. Reference: the LDA data as plotted by Wu
et al. (2017), digitized from the vector figures
(`examples/volvo_bluff_body/reference`).

| Quantity | LES | Experiment |
|---|---|---|
| Recirculation length `L_r / D` (mean `U = 0` on the centerline) | 1.34 | 1.35 |
| Centerline minimum of `U / U_b` (at `x / D`) | -0.59 (0.61) | -0.64 (0.75) |
| Mean `|U - U_exp| / U_b` at `x/D` = 0.375 / 0.95 / 1.53 / 3.75 / 9.4 | 0.13 / 0.14 / 0.11 / 0.07 / 0.08 | |
| Mean `|u' - u'_exp| / U_b` at the same stations | 0.05 / 0.08 / 0.08 / 0.05 / 0.06 | |
| Shedding frequency (Strouhal `f D / U_b`) | 118 Hz (0.285) | |
| `eps_num / eps_sgs`; shares numerical / SGS / molecular | **-0.38**; -52 / 135 / 17% | |

- The recirculation length is within 1% and the RMS velocity within 10% of
  `U_b` at every station. The mean axial velocity is within 10% at
  `x/D >= 3.75` but 11-14% off (mean over each profile's points) in the
  near wake, where the error comes from the steep shear layers and the outer
  flow (1.6 `U_b` against 1.7 at `x/D = 0.95`); downstream of the bubble
  the centerline velocity recovers more slowly than measured (0.80 against
  0.97 `U_b` at `x/D = 5`), which Wu et al. (2017) also report, with other
  solvers, for this domain and inflow. The statistics at `x/D = 9.4` are not converged
  (asymmetric).
- **Budget**: `eps_num` is negative and steady (-0.38 `eps_sgs` in every
  40 ms window from 0.08 to 0.30 s): the convective operator feeds resolved
  energy at 38% of the rate the model removes it, rather than dissipating
  it. The criterion `eps_num <= 0.5 eps_sgs` holds, but the sign means the
  model's dissipation is partly offset by the scheme, not that the scheme
  helps. The section below localizes it: three quarters at the faces behind the
  turbulent inlet, where KEEP on MUSCL's states adds energy that interior
  faces would cancel, the rest at the wall cells upstream of the base. These
  results predate the fix there (central part on the cells' values next to
  open boundaries), which takes the ratio on a spanwise slice from -0.32 to
  -0.06.
- **Mesh orthogonality matters for the central flux.** A first mesh had
  vertical mesh lines meeting the slanted faces at 60 degrees: the wall
  cells there grew grid-scale velocity up to Mach 0.4-0.8 within 15-40 ms
  (also with `upwind_floor = 0.05`), while the same flow with HLLC stayed
  below 0.15. With mesh lines normal to the faces the largest Mach number
  stays at 0.2 (the separation corners). A non-rectangular inlet block
  (curved mesh lines up to the inlet face) diverged in 230 steps; the inlet
  half of the upstream block is now Cartesian.
- Cost: 626,000 steps of 0.48 us (acoustic CFL 0.8 at the 0.54 mm wall
  cells), 14 ms each on four A100s (2.8 hours).

#### Negative numerical dissipation at open boundaries (#278)

The run above had $\varepsilon_\mathrm{num} = -0.38\,\varepsilon_\mathrm{sgs}$
with `reconstructed`. The budget splits face by face: each interior face contributes the
pressure work its two cells see less the kinetic energy its flux moves into them. On a
spanwise slice of the D/32 mesh (676k cells, restarted from the full run at 0.2 s, 0.2 ms of
budget) the faces sum to $\varepsilon_\mathrm{num} = -4.1$ against
$\varepsilon_\mathrm{sgs} = 13.0$ (integrated rates):

| Faces | $\varepsilon_\mathrm{num}$ |
|---|---|
| first layer of interior faces behind the inlet | -3.1 |
| cells at the walls of the bluff body upstream of the base ($-0.5 \le x/D < 0$) | -2.1 |
| wake and the rest | +1.1 |

**Cause.** With symmetric gradients, KEEP on MUSCL states errs on an interior face by
$e_f \propto \Delta u\,(\Delta u_{f-1} - \Delta u_{f+1})/8$ (the differences across the faces
on either side): a dispersive error that cancels between neighboring faces and has zero mean in
statistically homogeneous flow. At an open boundary the boundary face takes the Riemann
flux, so the chain of canceling terms is cut, and the one-sided vertex fit that characteristic
boundaries use for their cells' gradients leaves the face behind them a mean source
$\propto \langle|\Delta u|^2\rangle - \langle\Delta u\,\Delta u'\rangle > 0$. The
digital-filter inflow feeds it grid-scale fluctuations. The grading of the mesh adds a term
$\propto g^2(h_0^2 - h_1^2)$, which is real (a unit test with a linear velocity on a graded mesh)
but small here: evaluating MUSCL at the face midpoints removes it and changes the slice's
central velocity term from -3.3 to -3.5.

**Fix.** The interior faces of cells with an open boundary face (any condition but walls and
symmetry planes) take the central part on the cells' values, as `cell_averages` does
everywhere; the Riemann part keeps the reconstructed states. On the slice
$\varepsilon_\mathrm{num}/\varepsilon_\mathrm{sgs}$ goes from -0.32 to -0.06: the inlet source
is gone, and what is left is the wall cells upstream of the base (-2.1). Taking every boundary
cell's faces on the cells' values, walls included, makes every region dissipative (+0.16), but
changes the wall cells of the channel validation (section 8.2) and is left to a separate
change validated against it. Domains without open boundaries (periodic boxes, channels) are
unchanged bit for bit. `HybridFlux.ReconstructedCentralFluxAddsNoKineticEnergyAtOpenBoundaries`
checks that KEEP adds no kinetic energy across a velocity step next to a characteristic inlet.
The remaining items of #288 (sensor-scaled entropy-stable dissipation, relaxation
Runge-Kutta) are separate.

#### Volvo bluff body, reacting: set up, not validated

`examples/volvo_bluff_body/reacting.toml`: propane-air at `phi = 0.65`, 288
K, `U_b = 17.3` m/s; `mechanisms/c3h8_2step.yaml`, the two-step mechanism of
Westbrook & Dryer (1981) with its fuel step tuned to FFCM-2's laminar flame
(`s_L` 0.167 m/s as FFCM-2, `T_b` 1772 K against 1796, thermal thickness
0.587 mm against 0.644). GRI-Mech 3.0, which is not validated for propane,
gives 0.213 m/s for this flame, 27% above FFCM-2. TFLES with the
eddy-viscosity efficiency.

What a first attempt on a 2 mm mesh (0.66M cells, `F = 21` with the
mechanism's earlier, GRI-Mech-tuned flame) showed before
it was stopped:

- **Cost**: 85 ms per step on four A100s, 8M cells/s, about 24 times the
  cost per cell of the non-reacting flow (chemistry about 40% of it); unity
  Lewis numbers saved nothing and looser integrator tolerances (`rtol` 1e-5,
  `atol` 1e-8) made the chemistry five times slower.
- **Ignition**: burnt gas only in the wake was flushed out before the
  recirculation zone formed, and the flame blew off. Burnt gas filling the
  channel downstream of the base works, but the fresh/burnt contact the
  inflow then pushes out overshoots under the central flux (2550 K from a 2
  mm edge, 1890 K from an 8 mm one); double flux diverged within 700-2800
  steps.

**Thickening must stay at `F <= 5`**, i.e. `Delta <= delta_L` wherever the
flame is, with `n_res = 5`. Estimated cost, with the earlier `delta_L` = 0.471 mm (0.20 s simulated:
0.06 s to establish the flame, 0.14 s of statistics; acoustic time step
proportional to the smallest cell; 2M cells/s per A100):

| Mesh | Cells | `F` | Steps | Time on A100s | GPU hours |
|---|---|---|---|---|---|
| 2 mm | 0.66M | 21 | 470k | 11 h on 4 | 45 |
| 1.25 mm (the non-reacting mesh) | 2.7M | 13 | 800k | 19 h on 16 | 300 |
| 1.0 mm | 5.3M | 11 | 1.0M | 31 h on 24 | 740 |
| 0.47 mm in the flame region (x < 10 D), coarser elsewhere, span 2 D | ~28M | 5 | 1.3M | ~220 h on 24 | ~5,000 |
| the same, span 1 D | ~15M | 5 | 1.3M | ~120 h on 24 | ~2,700 |

The `F <= 5` case is out of reach until the mixture solver is faster per
cell; the two-step mechanism is already the smallest that gives `s_L`
and `T_b`, so chemistry is not the lever. The affordable reacting test of
the inflow-outflow path at `F <= 5` is a premixed slot (Bunsen) jet with
digital-filter inflow, LES against a Mallard DNS of the same case, as
for the flame in decaying turbulence.

## 9. Stages

One pull request each, stacked; the umbrella issue links them.

1. **SGS eddy viscosity**: `[les]` with Sigma, WALE, Vreman, Smagorinsky;
   filter width; SGS heat and species fluxes (single gas and mixtures);
   time step; `MU_T`; dissipation budget in `[integrals]`; tests and docs.
2. **Hybrid convective flux**: KEEP flux and compression-only Ducros sensor
   for single gases, mixtures and double flux; tests and docs.
3. **Decaying isotropic turbulence validation** (Comte-Bellot & Corrsin):
   initial-field tool, reference data, example, budget study (upwind vs
   hybrid, model on vs off, $32^3$/$64^3$).
4. **Channel validation** at `Re_tau = 395` (590 if affordable), after #172.
5. **TFLES**: thickening, sensor, Charlette efficiency with Colin's
   operator, per-cell chemistry time scaling; laminar-flame invariance tests.
6. **Reacting validation**: flame in decaying turbulence, Volvo bluff body.
7. **Optional**: PaSR; dynamic Sigma / Lagrangian dynamic Smagorinsky;
   Scotti filter width; AMD.

## 10. Risks

- **Hybrid flux stability** on irregular tetrahedral meshes. Mitigation:
  `upwind_floor`, tests on tetrahedra, budget.
- **Sigma's closed-form singular values** lose relative accuracy for
  nearly degenerate `G` in single precision. Mitigation: evaluated in double
  in every build, clipped to non-negative eigenvalues.
- **The budget's `Pi`** is only as accurate as the gradients; reported with
  the result and small in the target cases.
- **Channel cost** at `Re_tau = 590` (about 1M cells, `10^5` steps): one
  A100 for about a day; 395 first.
- **TFLES sensor** based on temperature misses flames with strong heat loss;
  the reaction-rate sensor is the documented alternative.

## References

DOIs checked against Crossref. Entries move to [references.md](../references.md)
with the stage that implements them.

- Bhagatwala & Lele 2009, *J. Comput. Phys.* 228, 4965. [doi:10.1016/j.jcp.2009.04.009](https://doi.org/10.1016/j.jcp.2009.04.009)
- Butler & O'Rourke 1977, *Proc. Combust. Inst.* 16, 1503. [doi:10.1016/S0082-0784(77)80432-3](https://doi.org/10.1016/S0082-0784%2877%2980432-3)
- Charlette, Meneveau & Veynante 2002, *Combust. Flame* 131, 159. [doi:10.1016/S0010-2180(02)00400-5](https://doi.org/10.1016/S0010-2180%2802%2900400-5)
- Colin, Ducros, Veynante & Poinsot 2000, *Phys. Fluids* 12, 1843. [doi:10.1063/1.870436](https://doi.org/10.1063/1.870436)
- Comte-Bellot & Corrsin 1971, *J. Fluid Mech.* 48, 273. [doi:10.1017/S0022112071001599](https://doi.org/10.1017/S0022112071001599)
- Deardorff 1970, *J. Fluid Mech.* 41, 453. [doi:10.1017/S0022112070000691](https://doi.org/10.1017/S0022112070000691)
- Ducros, Ferrand, Nicoud, Weber, Darracq, Gacherieu & Poinsot 1999, *J. Comput. Phys.* 152, 517. [doi:10.1006/jcph.1999.6238](https://doi.org/10.1006/jcph.1999.6238)
- Erlebacher, Hussaini, Speziale & Zang 1992, *J. Fluid Mech.* 238, 155. [doi:10.1017/S0022112092001678](https://doi.org/10.1017/S0022112092001678)
- Filatyev, Driscoll, Carter & Donbar 2005, *Combust. Flame* 141, 1. [doi:10.1016/j.combustflame.2004.07.010](https://doi.org/10.1016/j.combustflame.2004.07.010)
- Garnier, Adams & Sagaut 2009, *Large Eddy Simulation for Compressible Flows*, Springer. [doi:10.1007/978-90-481-2819-8](https://doi.org/10.1007/978-90-481-2819-8)
- Garnier, Mossi, Sagaut, Comte & Deville 1999, *J. Comput. Phys.* 153, 273. [doi:10.1006/jcph.1999.6268](https://doi.org/10.1006/jcph.1999.6268)
- Germano, Piomelli, Moin & Cabot 1991, *Phys. Fluids A* 3, 1760. [doi:10.1063/1.857955](https://doi.org/10.1063/1.857955)
- Ghosal 1996, *J. Comput. Phys.* 125, 187. [doi:10.1006/jcph.1996.0088](https://doi.org/10.1006/jcph.1996.0088)
- Haselbacher & Vasilyev 2003, *J. Comput. Phys.* 187, 197. [doi:10.1016/S0021-9991(03)00095-0](https://doi.org/10.1016/S0021-9991%2803%2900095-0)
- Hendrickson, Kartha & Candler 2018, AIAA Paper 2018-3710. [doi:10.2514/6.2018-3710](https://doi.org/10.2514/6.2018-3710)
- Jameson 2008, *J. Sci. Comput.* 34, 188. [doi:10.1007/s10915-007-9172-6](https://doi.org/10.1007/s10915-007-9172-6)
- Kuya, Totani & Kawai 2018, *J. Comput. Phys.* 375, 823. [doi:10.1016/j.jcp.2018.08.058](https://doi.org/10.1016/j.jcp.2018.08.058)
- Lee & Moser 2015, *J. Fluid Mech.* 774, 395. [doi:10.1017/jfm.2015.268](https://doi.org/10.1017/jfm.2015.268)
- Légier, Poinsot, Varoquié, Lacas & Veynante 2002, in *Advances in LES of Complex Flows*, Springer, 315. [doi:10.1007/978-94-017-1998-8_27](https://doi.org/10.1007/978-94-017-1998-8_27)
- Lilly 1992, *Phys. Fluids A* 4, 633. [doi:10.1063/1.858280](https://doi.org/10.1063/1.858280)
- Meneveau, Lund & Cabot 1996, *J. Fluid Mech.* 319, 353. [doi:10.1017/S0022112096007379](https://doi.org/10.1017/S0022112096007379)
- Mittal & Moin 1997, *AIAA J.* 35, 1415. [doi:10.2514/2.253](https://doi.org/10.2514/2.253)
- Moin, Squires, Cabot & Lee 1991, *Phys. Fluids A* 3, 2746. [doi:10.1063/1.858164](https://doi.org/10.1063/1.858164)
- Moser, Kim & Mansour 1999, *Phys. Fluids* 11, 943. [doi:10.1063/1.869966](https://doi.org/10.1063/1.869966)
- Najafi-Yazdi, Najafi-Yazdi & Mongeau 2015, *J. Comput. Phys.* 292, 272. [doi:10.1016/j.jcp.2015.03.034](https://doi.org/10.1016/j.jcp.2015.03.034)
- Nicoud & Ducros 1999, *Flow Turbul. Combust.* 62, 183. [doi:10.1023/A:1009995426001](https://doi.org/10.1023/A:1009995426001)
- Nicoud, Baya Toda, Cabrit, Bose & Lee 2011, *Phys. Fluids* 23, 085106. [doi:10.1063/1.3623274](https://doi.org/10.1063/1.3623274)
- Poinsot & Veynante 2012, *Theoretical and Numerical Combustion*, 3rd ed., self-published.
- Rozema, Bae, Moin & Verstappen 2015, *Phys. Fluids* 27, 085107. [doi:10.1063/1.4928700](https://doi.org/10.1063/1.4928700)
- Sabelnikov & Fureby 2013, *Combust. Flame* 160, 83. [doi:10.1016/j.combustflame.2012.09.008](https://doi.org/10.1016/j.combustflame.2012.09.008)
- Scotti, Meneveau & Lilly 1993, *Phys. Fluids A* 5, 2306. [doi:10.1063/1.858537](https://doi.org/10.1063/1.858537)
- Sjunnesson, Henrikson & Löfström 1992, AIAA Paper 92-3650. [doi:10.2514/6.1992-3650](https://doi.org/10.2514/6.1992-3650)
- Smagorinsky 1963, *Mon. Weather Rev.* 91, 99. [doi:10.1175/1520-0493(1963)091<0099:GCEWTP>2.3.CO;2](https://doi.org/10.1175/1520-0493%281963%29091%3C0099%3AGCEWTP%3E2.3.CO%3B2)
- Vreman 2004, *Phys. Fluids* 16, 3670. [doi:10.1063/1.1785131](https://doi.org/10.1063/1.1785131)
- Vreman, Geurts & Kuerten 1995, *Appl. Sci. Res.* 54, 191. [doi:10.1007/BF00849116](https://doi.org/10.1007/BF00849116)
- Wang, Boileau & Veynante 2011, *Combust. Flame* 158, 2199. [doi:10.1016/j.combustflame.2011.04.008](https://doi.org/10.1016/j.combustflame.2011.04.008)
- Westbrook & Dryer 1981, *Combust. Sci. Technol.* 27, 31. [doi:10.1080/00102208108946970](https://doi.org/10.1080/00102208108946970)
- Wu, Ma, Lv & Ihme 2017, AIAA Paper 2017-1573 (arXiv:1707.05805). [doi:10.2514/6.2017-1573](https://doi.org/10.2514/6.2017-1573)
