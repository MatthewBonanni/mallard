# Finite-volume discretization and reconstruction

Mallard discretizes eq. (3) of [Governing equations](governing_equations.md#conservation-laws) with a cell-centered finite-volume method on
unstructured meshes: triangles and quadrilaterals in 2D, tetrahedra,
hexahedra, prisms and pyramids in 3D, with optionally curved boundary
faces. This chapter covers the semi-discrete equations, face quadrature,
curved geometry, the reconstruction of face states (first order, MUSCL,
TENO-E), the low-Mach correction of those states and the cell gradients of
the viscous terms. The numerical fluxes are in [Numerical fluxes](fluxes.md) and
the time integration in [Time integration](time_integration.md). Usage:
[Numerics](../guide/numerics.md); measured stability and accuracy limits:
[Numerical studies](../numerics/overview.md).

## Semi-discrete equations

The unknowns are the cell averages
$\overline{\mathbf{U}}_i = \lvert\Omega_i\rvert^{-1}\int_{\Omega_i}\mathbf{U}\,\mathrm{d}V$.
Integrating eq. (3) of [Governing equations](governing_equations.md#conservation-laws) over cell $i$,

$$
\begin{equation}
\frac{\mathrm{d}\overline{\mathbf{U}}_i}{\mathrm{d}t}
= -\frac{1}{\lvert\Omega_i\rvert}\sum_{f\in\partial\Omega_i} s_{i,f}\left(\mathbf{F}_f - \mathbf{F}^v_f\right) + \overline{\mathbf{S}}_i,
\label{eq:semi-discrete-equations-1}
\end{equation}
$$

where $s_{i,f} = +1$ if $i$ is the face's first cell (the normal
$\mathbf{n}_f$ points out of $i$) and $-1$ otherwise, and $\mathbf{F}_f$,
$\mathbf{F}^v_f$ are the convective and viscous fluxes integrated over the
face:

$$
\begin{equation}
\mathbf{F}_f = \frac{A_f}{2}\sum_{q} w_{f,q}\,\hat{\mathbf{F}}\left(\mathbf{U}^L_{f,q}, \mathbf{U}^R_{f,q}; \mathbf{n}_{f,q}\right),
\label{eq:semi-discrete-equations-2}
\end{equation}
$$

with face weights normalized to $\sum_q w_{f,q} = 2$ (Gauss-Legendre on
$[-1, 1]$ in 2D; 3D rules rescaled to that sum). The viscous flux uses one
point per face ([Numerical fluxes](fluxes.md#viscous-fluxes)). Each face's flux is
computed and stored once, and every cell sums its faces in a fixed order
without atomic operations (`FaceFluxSumFunctor`,
`src/numerics/flux_functor.h`), so the result is bitwise independent of
thread count and scheduling. Boundary faces use the exterior state of the
boundary condition as $\mathbf{U}^R$
([Boundary conditions and sources](boundaries_sources.md#weak-imposition)). The source term is
evaluated at the cell average.

## Face quadrature

On straight faces the quadrature points and weights are
(`src/numerics/quadrature.cpp`, `face_reconstruction.cpp`):

| Reconstruction | 2D edges | 3D triangles | 3D quadrilaterals |
|---|---|---|---|
| First order, MUSCL | 1 point (midpoint) | centroid | centroid |
| TENO-E, order 3 or 4 | Gauss-Legendre, 2 points | Dunavant rule of degree 4 | tensor Gauss-Legendre, 2 × 2 points, bilinear map |
| TENO-E, order 5 or 6 | Gauss-Legendre, 3 points | Dunavant rule of degree 5 | tensor Gauss-Legendre, 3 × 3 points, bilinear map |

so that the reconstructed polynomial, of degree one less than the order, is integrated exactly
over straight faces ([Dunavant 1985](../references.md#dunavant-1985)). Each
face has one unit normal $\mathbf{n}_f$, except curved faces, which have one
per point.

## Curved boundaries

A straight cell next to a curved wall misplaces it by $O(h^2/R)$, which
caps the order of the scheme. With high-order Gmsh boundary elements or an
analytic shape on a boundary zone (`[[mesh.curved]]`: circle, sphere or
cylinder), boundary faces follow the curved geometry
(`src/mesh/curved.cpp`; [design notes](../design/curved_boundaries.md)).

**Face maps.** A curved face is a map $\mathbf{x}(\boldsymbol{\xi})$ from its
flat reference element. Analytic shapes project a point of the straight face
radially onto the shape, minus the linear interpolant of the corners'
projection offsets, so that faces still meet at the mesh nodes. Gmsh
elements of order 2 or 3 give Lagrange edges, plus interior nodes. In 3D,
every face sharing an edge with a curved face is blended from its edges:
on triangles $\mathbf{x} = \mathbf{x}_\mathrm{lin} + \sum_e \lambda_i\lambda_j\,\mathbf{q}_e(t)$,
$t = (1 + \lambda_j - \lambda_i)/2$, with $\lambda$ the barycentric
coordinates and $\mathbf{q}_e$ the edge's deviation from its chord; on
quadrilaterals a Coons patch.

**Face quadrature.** The flat rule $(\boldsymbol{\xi}_q, \hat w_q)$ is mapped
through the face map. Each point gets the area vector
$\mathbf{a}_q = \hat w_q\,(\partial_u\mathbf{x}\times\partial_v\mathbf{x})(\boldsymbol{\xi}_q)$
(in 2D, the rotated tangent), and all area vectors are shifted by one common
vector so that they sum exactly to the face's area vector,

$$
\begin{equation}
\sum_q \mathbf{a}_q = \int_f \mathbf{n}\,\mathrm{d}S = \frac12\oint_{\partial f}\mathbf{x}\times\mathrm{d}\mathbf{x},
\label{eq:curved-boundaries}
\end{equation}
$$

which is exact for the face's curved edges. Every cell then still closes,
$\sum_f s_{i,f}\int_f\mathbf{n}\,\mathrm{d}S = 0$, and gas at rest stays at
rest to round-off. Each point carries the unit normal
$\mathbf{n}_{f,q} = \mathbf{a}_q/\lvert\mathbf{a}_q\rvert$ and the weight
$w_{f,q} = 2\lvert\mathbf{a}_q\rvert/A_f$ in eq. $\eqref{eq:semi-discrete-equations-2}$, where $A_f$ is the
length of the face's area vector.

**Cells.** Cells with a curved face are integrated over signed cones from
their vertex average $\mathbf{o}$ to each face,
$\mathbf{x} = \mathbf{o} + \tau\left(\mathbf{x}_f(\boldsymbol{\xi}) - \mathbf{o}\right)$,
$\tau\in[0, 1]$, with tensor Gauss rules over the curved faces. These rules
give the volume, the centroid, the TENO-E moments and the initial cell
averages of curved cells, exactly for polynomials.

![Quadrature on a curved boundary face](../images/theory/curved_quadrature-light.svg#gh-light-mode-only)
![Quadrature on a curved boundary face](../images/theory/curved_quadrature-dark.svg#gh-dark-mode-only)

## Reconstruction

The face states $\mathbf{U}^L$, $\mathbf{U}^R$ at each quadrature point
come from polynomials reconstructed from the cell averages around each
cell (`[numerics.face_reconstruction] type`). A single gas reconstructs the
variables named below; a gas mixture reconstructs
$\mathbf{W} = [\rho, \mathbf{u}, p]$ and its scalars separately
([below](#gas-mixtures)). Boundary faces reconstruct only the interior
side.

![Reconstruction stencils on an unstructured mesh](../images/theory/stencils-light.svg#gh-light-mode-only)
![Reconstruction stencils on an unstructured mesh](../images/theory/stencils-dark.svg#gh-dark-mode-only)

### First order

$\mathbf{U}^L_{f,q} = \overline{\mathbf{U}}_i$: piecewise constant.

### MUSCL

MUSCL ([van Leer 1979](../references.md#van-leer-1979);
`src/numerics/face_reconstruction.cpp`) reconstructs the primitive
variables $\mathbf{W} = [\rho, \mathbf{u}, p]$ linearly, with one point per
face at its centroid $\mathbf{x}_f$:

$$
\begin{equation}
\mathbf{W}^L_f = \mathbf{W}_i + \boldsymbol{\phi}_i\circ\left(\nabla\mathbf{W}_i\cdot(\mathbf{x}_f - \mathbf{x}_i)\right),
\label{eq:muscl-1}
\end{equation}
$$

with one limiter value per variable and cell; the velocity's are those of
its components in the cell's frame (below). A face side whose density or
pressure would be non-positive takes the cell value instead.

**Gradients.** Weighted least squares
([Mavriplis 2003](../references.md#mavriplis-2003)): with neighbor offsets
$\Delta\mathbf{x}_j = \mathbf{x}_j - \mathbf{x}_i$ and weights
$w_j = \lvert\Delta\mathbf{x}_j\rvert^{-2}$, $\nabla W_i$ minimizes
$\sum_j w_j\left(W_j - W_i - \nabla W_i\cdot\Delta\mathbf{x}_j\right)^2$,

$$
\begin{equation}
\left(\sum_j w_j\,\Delta\mathbf{x}_j\Delta\mathbf{x}_j^T\right)\nabla W_i = \sum_j w_j\,\Delta\mathbf{x}_j\,(W_j - W_i).
\label{eq:muscl-2}
\end{equation}
$$

The neighbors are the face neighbors. A boundary face contributes its ghost
state ([Boundary conditions and sources](boundaries_sources.md#weak-imposition)) at the mirror
image of the cell centroid, $\Delta\mathbf{x} = 2 d\,\mathbf{n}_f$ with $d$
the centroid's distance to the face; prescribed states (`dirichlet`, `inlet_state`,
`farfield`) sit at the face centroid instead. Across `outlet_extrapolation` faces
with an image face ([Boundary conditions and sources](boundaries_sources.md#transmissive-boundaries))
the neighbor is the image cell, moved outward by the translation that takes
the image face onto the boundary face. Tetrahedra, whose four face
neighbors make weakly limited MUSCL unstable, and cells on characteristic
boundaries, whose zero-gradient ghosts would halve outgoing waves, use the
linear fit over their vertex neighbors instead (the same fit as eq. $\eqref{eq:muscl-2}$
over the vertex-neighbor stencil of [below](#gradients-for-the-viscous-terms)).
A 1% acoustic pulse grows without bound in a box of generated tetrahedra
with symmetry walls, and in a Delaunay tetrahedral mesh, with the face
neighbors. Vertex neighbors are not used everywhere because their one-sided
stencils at boundaries break the exact one-dimensionality of flows along
aligned quadrilaterals.

**Limiters.** With $\Delta_{-} = \nabla W_i\cdot(\mathbf{x}_f - \mathbf{x}_i)$
at each face centroid and $\Delta_{\max}$, $\Delta_{\min}$ the largest and
smallest $W_j - W_i$ over the cell and its face neighbors (ghosts
included), $\phi_i = \min_f\phi_f$ with
([Barth & Jespersen 1989](../references.md#barth-jespersen-1989);
[Venkatakrishnan 1995](../references.md#venkatakrishnan-1995))

$$
\begin{equation}
\phi_f^\mathrm{BJ} =
\begin{cases}
\min\left(1, \Delta_{\max}/\Delta_{-}\right) & \Delta_{-} > 0, \\
\min\left(1, \Delta_{\min}/\Delta_{-}\right) & \Delta_{-} < 0, \\
1 & \Delta_{-} = 0,
\end{cases}
\qquad
\phi_f^\mathrm{V} = \frac{\Delta_{+}^2 + \varepsilon^2 + 2\Delta_{-}\Delta_{+}}{\Delta_{+}^2 + 2\Delta_{-}^2 + \Delta_{-}\Delta_{+} + \varepsilon^2},
\label{eq:muscl-3}
\end{equation}
$$

where $\Delta_{+} = \Delta_{\max}$ if $\Delta_{-} > 0$ and $\Delta_{\min}$
otherwise, and the Venkatakrishnan threshold (the default limiter) is

$$
\begin{equation}
\varepsilon^2 = (K h_i)^3\,s^2, \qquad h_i = \lvert\Omega_i\rvert^{1/d},
\label{eq:muscl-4}
\end{equation}
$$

with $K$ = `venkatakrishnan_K` (default 5) and the scale $s$ of the
variable: $\rho_i$ for density, $p_i$ for pressure, the sound speed $a_i$
for the velocity components.

**Velocity frame.** Limiting the velocity components along the axes would make
limited runs depend on the orientation of the axes
([#459](https://github.com/MatthewBonanni/mallard/issues/459)). Each cell
limits them along the unit vectors $\mathbf{e}_k$ of a frame of its own, the
rows of $\mathbf{R}_i$:

$$
\begin{equation}
\mathbf{u}^L_f = \mathbf{u}_i + \mathbf{R}_i^T\boldsymbol{\phi}_{\mathbf{u},i}\circ\left(\mathbf{R}_i\nabla\mathbf{u}_i\,(\mathbf{x}_f - \mathbf{x}_i)\right),
\label{eq:muscl-5}
\end{equation}
$$

where $\boldsymbol{\phi}_{\mathbf{u},i}$ is eq. $\eqref{eq:muscl-3}$ for the
components $\mathbf{e}_k\cdot\mathbf{u}$, with their extrema over the cell
and its neighbors. Cells whose edges give a frame (rectangles and boxes, and
the right triangles, prisms and Kuhn tetrahedra of split ones) keep that
frame: on `cartesian`, `cartesian_tri`, `cartesian_prism` and
`cartesian_tet` meshes it is the axes, and limiting is the componentwise
limiter, bit for bit. Other cells limit in the frame of the flow, chosen at
each stage: $\mathbf{e}_1$ is the leading eigenvector of

$$
\begin{equation}
\mathbf{M}_i = \nabla\mathbf{u}_i\nabla\mathbf{u}_i^T + \frac{a_i^2}{2}\left(\frac{\nabla\rho_i\nabla\rho_i^T}{\rho_i^2} + \frac{\nabla p_i\nabla p_i^T}{p_i^2}\right),
\label{eq:muscl-6}
\end{equation}
$$

(with $\nabla\mathbf{u}$ the matrix of rows $\nabla u_k$) the direction in
which the velocity, or the density and pressure, change most: the normal of
a shock or contact, the velocity jump of a shear layer. It is taken where
that direction is clear, where the change across the cell is not small,
$\lambda_1 h_i^2 > 10^{-2}(|\mathbf{u}_i|^2 + a_i^2)$, and $\lambda_2 \le
\lambda_1/4$; elsewhere the cell keeps a frame of its geometry, of the frames
made of one face normal and, in 3D, the part of another face normal along
that face, the one best aligned with the lines between its vertices (the
largest $\sum_l L_l\sum_k(\mathbf{d}_l\cdot\mathbf{e}_k)^8$ over the lines of
length $L_l$ and direction $\mathbf{d}_l$). In 3D the flow sets no direction
across $\mathbf{e}_1$, so the two components across it share one limiter:
at each face the increment across $\mathbf{e}_1$ stays within the range of
the neighbors' velocities along its own direction. Every choice moves with
the mesh and the flow: a limited run rotated or reflected together with its
mesh, initial and boundary states gives the rotated solution to round-off.
The face values of the velocity stay within the extrema of its components in
the cell's frame, which on skewed cells need not be those of its $x$, $y$
and $z$ components. On the Sod problem on unstructured triangles (h =
0.005), the L1 error of the density is 1.815e-3 (Venkatakrishnan) and
1.613e-3 (Barth-Jespersen) at any orientation, against 1.833e-3 and 1.618e-3
when limiting along the axes with the tube along $x$ and up to 1.938e-3 and
1.710e-3 at other angles. Several geometric frames of exactly regular cells
(equilateral triangles, regular tetrahedra) score the same; they take the
first in a fixed order, the same on every rank, but a rotated copy of such
a mesh picks by round-off.

![The largest difference between a limited run on a jittered quadrilateral mesh and the same run with mesh, state and boundaries rotated, against the angle of rotation: about 1e-4 when limiting along the axes, round-off in the cells' frames](../images/theory/limiter-frames-light.svg#gh-light-mode-only)
![The largest difference between a limited run on a jittered quadrilateral mesh and the same run with mesh, state and boundaries rotated, against the angle of rotation: about 1e-4 when limiting along the axes, round-off in the cells' frames](../images/theory/limiter-frames-dark.svg#gh-dark-mode-only)

*Largest difference (density, momentum and energy, relative to their
largest values) between a run on a jittered 12 x 10 quadrilateral mesh and
the same run rotated about the origin, after six SSPRK3 steps of a blast
with gravity (the case of `test/invariance_test.cpp`;
`tools/docs/limiter_frames.py`). Limiting along the axes (Mallard 0.11.0)
departs from the rotated solution by about 1e-4 at every angle but
multiples of 90°; limiting in the cells' frames, like the unlimited scheme,
stays at round-off.*

![The Barth-Jespersen and Venkatakrishnan limiter values of one face against the ratio of the neighbors' range to the face increment, and the reconstruction of a smooth wave and a jump in 18 cells with each limiter](../images/theory/limiters-light.svg#gh-light-mode-only)
![The Barth-Jespersen and Venkatakrishnan limiter values of one face against the ratio of the neighbors' range to the face increment, and the reconstruction of a smooth wave and a jump in 18 cells with each limiter](../images/theory/limiters-dark.svg#gh-dark-mode-only)

*Left: $\phi_f$ of eq. $\eqref{eq:muscl-3}$ for $\Delta_+/\Delta_- \ge 0$;
Venkatakrishnan's is smooth, reaches 1 at $\Delta_+/\Delta_- = 2$ and exceeds
it by up to 9% beyond, and its threshold $\varepsilon$ lifts it toward 1 where the
variation is small compared with the cell size. Right: the face values of 18
uniform cells in 1D (`tools/docs/limiters.py`, with the default $K = 5$).
Barth-Jespersen flattens the cells at the smooth extrema; Venkatakrishnan keeps
their slopes there and limits only next to the jump, where the unlimited
reconstruction (dashed) overshoots.*

### TENO-E

`type = "TENO"` with `order` $k = 3,\dots,6$ is the TENO-E scheme of
[Liang, Shyy & Fu 2025](../references.md#liang-shyy-fu-2025), built on TENO
([Fu, Hu & Adams 2016](../references.md#fu-hu-adams-2016)) and its
unstructured finite-volume form
([Ji, Liang & Fu 2022](../references.md#ji-liang-fu-2022)), extended to 3D
cells (`src/numerics/teno.cpp`, `teno_setup.cpp`). Implementation details
and measured stability cases: [TENO-E details](../numerics/teno_e.md).

**Polynomials.** In the cell-scaled frame $\boldsymbol{\xi} = (\mathbf{x} - \mathbf{x}_i)/h_i$,
$h_i = \lvert\Omega_i\rvert^{1/d}$, a polynomial of degree $r = k - 1$ uses
the zero-mean monomial basis

$$
\begin{equation}
\psi_l(\boldsymbol{\xi}) = \phi_l(\boldsymbol{\xi}) - \frac{1}{\lvert\Omega_i\rvert}\int_{\Omega_i}\phi_l\,\mathrm{d}V, \qquad
u(\boldsymbol{\xi}) = \overline{u}_i + \sum_{l=1}^{N_r} a_l\,\psi_l(\boldsymbol{\xi}),
\label{eq:teno-e-1}
\end{equation}
$$

with $\phi_l$ the $N_r$ monomials of degrees 1 to $r$, so that the
polynomial keeps the cell average exactly. On a stencil $\mathcal{S}$ of
cells $s$, the coefficients are the least-squares solution
([Barth & Frederickson 1990](../references.md#barth-frederickson-1990)) of

$$
\begin{equation}
\sum_l A_{sl}\,a_l = \overline{u}_s - \overline{u}_i, \qquad
A_{sl} = \frac{1}{\lvert\Omega_s\rvert}\int_{\Omega_s}\psi_l\,\mathrm{d}V, \qquad
\mathbf{a} = \mathbf{P}\left(\overline{\mathbf{u}}_\mathcal{S} - \overline{u}_i\right),
\label{eq:teno-e-2}
\end{equation}
$$

whose pseudo-inverse $\mathbf{P}$ is computed once, at start-up, by
Householder QR after column equilibration; a stencil whose equilibrated
$\mathbf{R}$ factor has a diagonal ratio above `max_condition` ($10^8$) is
rejected. At order 4 the rows are weighted by the inverse centroid distance
$h_i/\lVert\mathbf{x}_s - \mathbf{x}_i\rVert$, $\mathbf{P} = (\mathbf{W}\mathbf{A})^{+}\mathbf{W}$,
which damps the slow growth of long acoustic waves that the unweighted
degree-3 fits leave on lattices of triangles and tetrahedra
([TENO-E details](../numerics/teno_e.md#central-stencil)); the other orders
fit unweighted. Cell averages of monomials are integrated exactly (polygon or
tetrahedral decompositions, or the cone rules of curved cells; in 3D from
central moments shifted binomially). Axisymmetric runs fit r-weighted
averages.

**Stencils.** Each cell has

- one *central stencil* of about $\lceil 2N_r\rceil$ cells
    (`stencil_factor`, default 2), from vertex-neighbor layers sorted by
    centroid distance ([Tsoutsanis, Titarev & Drikakis 2011](../references.md#tsoutsanis-2011)),
    in 3D measured in a metric of the local mesh spacing where the cells are
    strongly anisotropic. A group of equidistant candidates is never split, so
    mirror-symmetric meshes give mirror-symmetric reconstructions;
- one degree-2 *sector stencil* per face, of the nearest cells whose
    centroid direction lies in the cone spanned by the face's vertices from
    the cell centroid (default 10 cells in 2D, 18 in 3D);
- across boundary faces, *mirror images* of interior cells across the
    face's line or plane, whose state is the boundary condition's ghost state
    of that cell, so boundary cells get centered stencils instead of
    one-sided extrapolation. Curved walls and curved symmetry faces take none
    (one-sided stencils), since a reflection matches a curved wall only to
    $O(h^2)$.

**Lebesgue-bound selection.** Full rank is not enough: a stencil that
resolves one direction only through small centroid offsets has full rank
and amplifies cell averages. The central stencil therefore grows, from
its nominal size up to $\lceil 3.5N_r\rceil$ cells (3D: up to $3.5N_r + 64$),
until the Lebesgue constant of its reconstruction at the cell's face
quadrature points,

$$
\begin{equation}
\Lambda = \max_q\left(\Bigl\lvert 1 - \sum_s c_{qs}\Bigr\rvert + \sum_s\lvert c_{qs}\rvert\right), \qquad
c_{qs} = \sum_l \psi_l(\boldsymbol{\xi}_q)\,P_{ls},
\label{eq:teno-e-3}
\end{equation}
$$

the largest factor by which the face values $u_q = \overline{u}_i + \sum_s c_{qs}(\overline{u}_s - \overline{u}_i)$
can amplify the cell averages, is at most 10 in 2D and 4 in 3D. If no size
reaches the bound, 2D takes the stencil with the smallest $\Lambda$, and 3D
the smallest stencil within 1.25 times the smallest $\Lambda$ found. The
lower 3D bound removes growing modes of the linearized scheme on
near-degenerate stencils ([TENO-E details](../numerics/teno_e.md#3d-stability);
why the constant bounds the reconstruction error:
[design notes](../design/lebesgue_stencils.md)).

**Wall constraints.** A stencil without mirror images is one-sided at a
curved wall, and one-sided fits of degree 4 and 5 grow in time there. The
central fit of a cell on a curved symmetry face or wall at rest therefore
takes the wall condition itself, as a constraint of the least-squares
problem ([Ollivier-Gooch & Van Altena 2002](../references.md#ollivier-gooch-van-altena-2002)):
no flow through the wall at the face's quadrature points $\boldsymbol{\xi}_q$,

$$
\begin{equation}
\mathbf{n}_q\cdot\mathbf{m}(\boldsymbol{\xi}_q) = \sum_{d=1}^{D} n_{q,d}\left(\overline{m}_{i,d} + \boldsymbol{\psi}_q^\mathsf{T}\mathbf{a}_d\right) = 0,
\label{eq:wall-constraints}
\end{equation}
$$

with $\mathbf{m}$ the momentum (the velocity for gas mixtures, which fit
$\mathbf{W}$), $\mathbf{a}_d$ the coefficients of its component $d$ and
$\boldsymbol{\psi}_q = \boldsymbol{\psi}(\boldsymbol{\xi}_q)$. Minimizing the
residual of eq. $\eqref{eq:teno-e-2}$ under these constraints corrects the
unconstrained coefficients $\mathbf{a}^0_d$ by the normal momentum $r_q$ they
leave at the wall,

$$
\begin{equation}
\mathbf{a}_d = \mathbf{a}^0_d - \sum_q \mathbf{g}_{q,d}\,r_q, \qquad
\mathbf{g}_{q,d} = \sum_{q'} \mathbf{M}\boldsymbol{\psi}_{q'}\,n_{q',d}\,S^{+}_{q'q}, \qquad
S_{qq'} = (\mathbf{n}_q\cdot\mathbf{n}_{q'})\,\boldsymbol{\psi}_q^\mathsf{T}\mathbf{M}\boldsymbol{\psi}_{q'},
\label{eq:wall-constraints-2}
\end{equation}
$$

where $\mathbf{M} = (\mathbf{A}^\mathsf{T}\mathbf{A})^{-1} = \mathbf{P}\mathbf{P}^\mathsf{T}$
and $\mathbf{S}^{+}$ is the pseudo-inverse of $\mathbf{S}$ (eigenvalues
below $10^{-6}$ of the largest left out: the many quadrature points of
a curved 3D face make $\mathbf{S}$ nearly singular). The gains $\mathbf{g}$ are
computed once, at start-up; the stencils and $\mathbf{P}$ are unchanged.
Density, energy and species are not constrained, and the momentum of a flow
that satisfies eq. $\eqref{eq:wall-constraints}$ is fitted as accurately as
before: the constrained fits keep the full degree and the design order at
curved walls ([validation](../design/curved_boundaries.md#steady-vortex-between-circular-walls)). Cells whose central stencil reaches a curved wall that the
constraints do not cover (moving walls, or `curved_wall_constraints = false`),
or two curved walls facing each other (a gap a stencil spans, one-sided at
both walls), fit at most degree `curved_wall_degree` (3), without
constraints.

**Smooth and troubled cells.** Each cell's troubled-cell measure is the
variance of the relative density jumps over its central stencil (mixtures:
the larger of that and the variance of the relative molar-mass jumps):

$$
\begin{equation}
\sigma_i = \operatorname{var}_{s\in\mathcal{S}_K}\left(\frac{\lvert\rho_s - \rho_i\rvert}{\rho_i}\right).
\label{eq:teno-e-4}
\end{equation}
$$

Cells with $\sigma_i < \sigma_L$ (`troubled_threshold`, $10^{-3}$) use the
central polynomial on the conservative variables of a single gas (on
$\mathbf{W}$ for mixtures). Troubled cells select stencils per face and per
characteristic variable: the variables are projected on the left
eigenvectors of the Euler flux Jacobian in the face's normal direction at
the mean of the two cells' states ([Toro 2009](../references.md#toro-2009)),
and for each characteristic variable the smoothness indicators of the
central polynomial $K$ and of the sector polynomials $k$,

$$
\begin{equation}
\beta = \sum_{1\le\lvert\boldsymbol{\alpha}\rvert\le r}\frac{\lvert\boldsymbol{\alpha}\rvert!}{\boldsymbol{\alpha}!}\int_{\Omega_i}\left(D^{\boldsymbol{\alpha}}u\right)^2\mathrm{d}\boldsymbol{\xi}
\quad\text{(in the scaled frame)}, \qquad
\gamma_m = \left(\frac{\min_n(\beta_n + \epsilon)}{\beta_m + \epsilon}\right)^{6}, \quad \epsilon = 10^{-12},
\label{eq:teno-e-5}
\end{equation}
$$

decide (the multinomial weights make each degree's sum the squared norm of
that derivative tensor, so the indicators do not depend on the orientation of
the axes): the central polynomial is used if
$\gamma_K/(\gamma_K + \sum_k\gamma_k) \ge C_T$; otherwise every sector
stencil with $\gamma_k/\sum_{k'}\gamma_{k'} \ge C_T$ is kept, with equal
weights (the renormalization over the sector stencils alone guarantees a
survivor). At order 4 the central polynomial is also not used on a face
whose own sector is the smoothest candidate while another sector is cut
([details](../numerics/teno_e.md#troubled-cells)). The cutoff adapts to the measure
([Liang, Shyy & Fu 2025](../references.md#liang-shyy-fu-2025)):

$$
\begin{equation}
m = \min\left(1, \max\left(0, \frac{\sigma_i - \sigma_L}{\sigma_U - \sigma_L}\right)\right), \quad
g = (1 - m)^2(1 + 2m), \quad C_T = 10^{-\lfloor 10 - 4(1 - g)\rfloor},
\label{eq:teno-e-6}
\end{equation}
$$

from $10^{-10}$ at $\sigma_L$ to $10^{-6}$ above $\sigma_U$
(`troubled_upper`, $10^{-2}$), unless `C_T` fixes it. The face values are
projected back with the right eigenvectors.

**Admissibility and bounds.** A cell whose face values have a non-positive
density or pressure anywhere falls back to first order. With
`bound_preserving = true`, troubled cells first scale their deviation from
the cell average by the largest $\theta\in[0, 1]$ that keeps every face value
$\overline{v}_i + \theta(v_q - \overline{v}_i)$ within $[m, M]$, for $v = \rho, p$
and the extrema $m$, $M$ of the cell and its face neighbors, widened by
$10^{-3}\,|\overline{v}_i|$ so that smooth extrema of a nearly uniform field
(the pressure of a low-Mach flame) stay high order
([Zhang & Shu 2010](../references.md#zhang-shu-2010)).

Admissible face values do not make the update admissible: a troubled cell's
faces take different stencils, so its face values are not those of one
polynomial with the cell's average, and their fluxes can draw more internal
energy from the cell than it holds (in flows where the internal energy is a
small part of the total, Mach 10 and above), and Roe's flux is not
positivity preserving even between first-order states. With
`[numerics] positivity_limiter = true` (on by default with
`bound_preserving = true`), in planar single-gas runs and for any
reconstruction and Riemann solver, the convective fluxes are then limited
([Hu, Adams & Shu 2013](../references.md#hu-adams-shu-2013)). With the
closure $\sum_f A_f\mathbf{n}_f = 0$, the forward-Euler update of cell $i$
with face rates $\mathbf{R}_f$ (the flux into the cell, integrated over the
face) is a convex combination of partial states,

$$
\begin{equation}
\mathbf{U}_i^{n+1} = \sum_f \mu_f\,\mathbf{U}_i^f, \quad
\mathbf{U}_i^f = \mathbf{U}_i + \frac{\kappa_i}{A_f\alpha_f}\left(\mathbf{R}_f + A_f\,\mathbf{F}(\mathbf{U}_i)\cdot\mathbf{n}_f\right), \quad
\mu_f = \frac{A_f\alpha_f}{\sum_g A_g\alpha_g}, \quad
\kappa_i = \frac{\Delta t}{\lvert\Omega_i\rvert}\sum_g A_g\alpha_g,
\label{eq:positivity-limiter}
\end{equation}
$$

with $\alpha_f$ the larger $\lvert u_n\rvert + a$ of the face's two cell
averages (or the cell and its ghost), as in the time step. For the local
Lax-Friedrichs flux of the cell averages, $\mathbf{R}_f^{LF}$, every partial
state is admissible when $\kappa_i \le 1$, that is $\mathrm{CFL} \le 0.5$ at
the start of the step. Each face takes
$\mathbf{R}_f = \mathbf{R}_f^{LF} + \theta_f(\mathbf{R}_f^{HO} - \mathbf{R}_f^{LF})$
with the largest $\theta_f \in [0, 1]$ that keeps the partial states of both
its cells above $10^{-10}$ of their Lax-Friedrichs density and pressure:
linear in $\theta_f$ for the density, and a bound for the pressure, which is
concave in $\theta_f$; a high-order flux that is not finite takes
$\theta_f = 0$. Faces that need no limiting keep their flux exactly,
and the scheme stays conservative. SSP Runge-Kutta stages are convex
combinations of such steps.

### Gas mixtures

Mixtures reconstruct $\mathbf{W} = [\rho, \mathbf{u}, p]$ with the scheme
above (TENO-E with primitive eigenvectors for any equation of state), and
the cell scalars $[Y_1,\dots,Y_{N_s}, \gamma, e_0]$ linearly with weights
shared by all of them (`src/numerics/scalar_reconstruction.cpp`,
`teno_scalars.h`), so that mass fractions summing to one sum to one at every
face point:

- MUSCL and first order: eq. $\eqref{eq:muscl-2}$ and one limiter value per cell for all
    scalars, the smallest of eq. $\eqref{eq:muscl-3}$ over them (thresholds scaled by 1 for
    $Y_k$, by $\gamma$, and by $\lvert e_0\rvert + p/(\rho(\gamma - 1))$ for
    $e_0$). Each $Y_k$ whose face values would leave $[0, 1]$ by little
    then scales its own gradient so that they stay in, and the cell's most
    abundant species takes the gradient the others give up, so that the
    gradients still sum to zero. A cut that changes $Y_k$ at a face by
    $c \geq 3\times10^{-4}$ instead goes to the shared value: a cut of one
    species alone is numerical diffusion of that species only, a
    differential diffusion of order $u\,\Delta x$ when the cut is large,
    which slowed a thickened flame by 6% of $s_L$. Between
    $3\times10^{-5}$ and $3\times10^{-4}$ a cut with own factor $s_k$
    scales the shared value by $\sigma_k = 1 - (1 - s_k)\,w(c)$ and the
    species' own gradient by $s_k/\sigma_k$, with $w$ a smoothstep in
    $\log c$ from 0 to 1, so that the limiter is continuous in the data. The
    gradients of $\gamma$ and $e_0$, and the face density, change with that
    composition at the cell's $p$ and $T$:
    $\Delta\nabla\gamma = \sum_k \partial_{Y_k}\gamma\,\Delta\nabla Y_k$
    with $\partial_{Y_k}\gamma = (c_{p,k} - \gamma c_{v,k})/c_v$,
    $\partial_{Y_k} e_0 = e_k - c_{v,k} T$ (exact, as $e_0$ is linear in
    $Y$ at fixed $T$) and $\partial_{Y_k}\rho = -\rho R_k/R$, so that the
    face state stays the state of the face composition; otherwise a species
    cut against a major species with another formation energy or molar mass
    moves $T$ and $p$ at a contact of uniform $T$ and $p$. The shared value
    is reduced further only to keep that species in $[0, 1]$ and
    $\gamma - 1$ above half its cell value. With Barth-Jespersen the mass
    fractions take no part in the shared value: each $Y_k$ is bounded the
    same way by its own gradient, but by its neighbors' range instead of
    $[0, 1]$, except the cell's most abundant species, which is kept in
    $[0, 1]$ only. Its face values are one minus the others', so they move
    with every other species' chemistry noise (a trace of $10^{-14}$ moves
    them by as much), and its range test in the shared value made every
    scalar of a cell follow that noise. Shared, the bounds put every scalar of a cell at first order
    wherever one species is about to vanish, e.g. a trace of $10^{-14}$ next
    to a cell without it;
- TENO-E: the central-stencil weights in smooth cells, and in troubled
    cells, on each face, the stencils selected for the entropy (contact)
    characteristic field; a factor $\theta$ per cell then keeps
    $Y_k\in[0, 1]$, $\gamma - 1$ above half its cell value and, in troubled
    cells, every scalar within its neighbors' range.

In both, a mass fraction that differs from its cell value by at most 16
machine epsilons over the whole stencil (a species absent from the cell next
to round-off, say $10^{-34}$) is reconstructed constant: it takes no part in
the limiter, and TENO's $\theta$ ignores it.

The face $(\gamma, e_0)$ pairs enter the Riemann solvers
([Numerical fluxes](fluxes.md#gas-mixtures)), and the face mass fractions the
species fluxes ([Numerical fluxes](fluxes.md#species-fluxes)).

## Low-Mach correction

Upwind fluxes damp the jump of the reconstructed velocity across a face at
the sound speed, a dissipation that does not vanish relative to the flow as
$M\to 0$ ([Guillard & Viozat 1999](../references.md#guillard-viozat-1999);
[Rieper 2011](../references.md#rieper-2011)). Before the Riemann solver,
Mallard scales that jump at every face point, keeping its mean
([Thornber et al. 2008](../references.md#thornber-2008);
`low_mach_correction`, `src/numerics/flux_functor.h`):

$$
\begin{equation}
\mathbf{u}^{L,R} \leftarrow \frac{\mathbf{u}^L + \mathbf{u}^R}{2} \pm z\,\frac{\mathbf{u}^L - \mathbf{u}^R}{2}, \qquad
z = \min\left(1, \max\left(M^L, M^R, M_\mathrm{cut}\right)\right),
\label{eq:low-mach-correction}
\end{equation}
$$

with $M^{L,R} = \lvert\mathbf{u}^{L,R}\rvert/a^{L,R}$ from each side's own
$\gamma$, and $M_\mathrm{cut}$ = `[numerics] low_mach_cutoff` (default 0.1;
1 disables the correction). Density, pressure and the Riemann solver are
unchanged, and supersonic faces ($z = 1$) are untouched. It applies at
interior faces and at characteristic boundaries. Its motivation and
measured effects: [Numerical studies](../numerics/overview.md#low-mach-correction).

## Gradients for the viscous terms

The viscous fluxes, the SGS models and the hybrid flux's shock sensor use
cell gradients from a weighted least-squares fit of a *quadratic* over the
cell's vertex neighbors and the ghost states of its own boundary faces
(`LSQVertexGradientFunctor`, `src/numerics/gradient.h`;
[Barth & Frederickson 1990](../references.md#barth-frederickson-1990)). With
offsets $\Delta\mathbf{x}_j$ scaled by the inverse distance of the first
point, weights $w_j = \lvert\Delta\mathbf{x}_j\rvert^{-2}$ and the
$d + d(d+1)/2$ linear and quadratic monomials $\boldsymbol{\varphi}(\Delta\mathbf{x})$,

$$
\begin{equation}
\nabla W_i = \sum_j \mathbf{c}_j\,(W_j - W_i), \qquad
\mathbf{c}_j = w_j\left[\left(\sum_m w_m\,\boldsymbol{\varphi}_m\boldsymbol{\varphi}_m^T\right)^{-1}\boldsymbol{\varphi}_j\right]_{1..d},
\label{eq:gradients-for-the-viscous-terms}
\end{equation}
$$

the first $d$ components of the least-squares solution, precomputed per
cell as fixed weights. A linear fit is only first-order accurate on the
one-sided stencils of boundary cells and on triangles, where its errors
cancel only in the interior of regular meshes; stencils that cannot
determine the quadratic (fewer than $d + d(d+1)/2$ points, or a Cholesky
pivot below $10^{-10}$ of its diagonal) use the linear fit. Ghosts sit at
the mirror image of the centroid as for MUSCL. Across `outlet_extrapolation`
boundaries with image faces the stencil continues instead, as across a
periodic seam: each boundary node maps to the matching node of its image
face, and the cells around that node, moved back by the same translation,
that land outside the domain join the stencil of every cell sharing the
node (chaining the maps of two or three boundaries at edges and corners).
Boundary cells then have the stencil of an interior cell in a flow that does
not vary normal to the boundary; one-sided stencils carry O(h) errors on
tetrahedra that the interior's do not, which made a channel with
extrapolation sides first order and drove a cross flow. Axisymmetric runs fit
r-weighted averages through the cells' second moments. Single gases
differentiate $\mathbf{W}$, with
$\nabla T = (\nabla p - R T\nabla\rho)/(\rho R)$; mixtures differentiate
$[\mathbf{u}, T, X_1,\dots,X_{N_s}]$ directly, with the wall velocity at
viscous walls and the prescribed $T$ and $X_k$ at `inlet_state` boundaries
(the cell's own values elsewhere). The face gradients built from these are
in [Numerical fluxes](fluxes.md#viscous-fluxes).

## Polyhedral cells

Polyhedra ([Meshes](../guide/meshes.md#polyhedral-cells)) have no reference
element: their geometry comes from the decomposition that defines every 3D
cell's (`cell_tetrahedra`, `Mesh::compute_geometry`; [design
notes](../design/polyhedra.md)). A face of nodes
$\mathbf{x}_1, \dots, \mathbf{x}_n$ (cyclic, $\mathbf{x}_{n+1} = \mathbf{x}_1$),
planar or not, is the fan of triangles around its vertex average
$\mathbf{c}_f = \frac{1}{n}\sum_k \mathbf{x}_k$, with area vector and centroid

$$
\begin{equation}
\mathbf{A}_f = \sum_k \mathbf{a}_k, \quad
\mathbf{a}_k = \tfrac{1}{2}(\mathbf{x}_k - \mathbf{c}_f)\times(\mathbf{x}_{k+1} - \mathbf{c}_f), \qquad
\mathbf{x}_f = \frac{\sum_k w_k\,(\mathbf{c}_f + \mathbf{x}_k + \mathbf{x}_{k+1})/3}{\sum_k w_k}, \quad
w_k = \mathbf{a}_k\cdot\frac{\mathbf{A}_f}{\lvert\mathbf{A}_f\rvert}.
\label{eq:polyhedral-cells-1}
\end{equation}
$$

$\mathbf{A}_f = \tfrac{1}{2}\sum_k \mathbf{x}_k\times\mathbf{x}_{k+1}$ whatever the
center, so the two cells of a face see the same vector, and the faces of a
cell sum to zero. The cell, with vertex average $\mathbf{o}$ and its faces
ordered outward, is the union of the tetrahedra
$(\mathbf{o}, \mathbf{c}_f, \mathbf{x}_k, \mathbf{x}_{k+1})$ of all its faces' fans:

$$
\begin{equation}
V = \sum_{f,k} V_{f,k}, \quad
V_{f,k} = \tfrac{1}{6}(\mathbf{c}_f - \mathbf{o})\cdot\left[(\mathbf{x}_k - \mathbf{o})\times(\mathbf{x}_{k+1} - \mathbf{o})\right], \qquad
\mathbf{x}_c = \frac{1}{V}\sum_{f,k} V_{f,k}\,\frac{\mathbf{o} + \mathbf{c}_f + \mathbf{x}_k + \mathbf{x}_{k+1}}{4}.
\label{eq:polyhedral-cells-2}
\end{equation}
$$

By the divergence theorem, $V = \frac{1}{3}\oint(\mathbf{x} - \mathbf{o})\cdot\mathbf{n}\,\mathrm{d}S$
over the triangulated surface for any $\mathbf{o}$, and likewise for the
first moments, so eq. $\eqref{eq:polyhedral-cells-2}$ is exact for any closed
polyhedron, convex or not: tetrahedra that reach outside a non-convex cell
have negative $V_{f,k}$ and cancel. For tetrahedra, pyramids, prisms and
hexahedra this is the decomposition Mallard always used, so mixed meshes stay
closed. Cell averages of initial conditions integrate over the same
tetrahedra.

First order and MUSCL need nothing more: the least-squares gradients over
face or vertex neighbors, the limiters and the viscous gradients of
eq. $\eqref{eq:gradients-for-the-viscous-terms}$ use only centroids, volumes,
face vectors and neighbors. On a snappyHexMesh-like mesh (blocks of a
checkerboard, every other one split into 8 hexahedra, the others polyhedra of
26 nodes and 24 faces, with the faces warped by a smooth map of the nodes),
advecting a periodic density wave with RK4 converges as on hexahedra and
tetrahedra of the same block size $1/n$:

| $n$ | polyhedra, MUSCL | order | hexahedra, MUSCL | order | tetrahedra, MUSCL | order | polyhedra, first order | order |
|---|---|---|---|---|---|---|---|---|
| 4 | 7.72e-2 | | 5.88e-2 | | 7.04e-2 | | 1.42e-1 | |
| 8 | 2.41e-2 | 1.68 | 2.65e-2 | 1.15 | 2.40e-2 | 1.55 | 1.21e-1 | 0.23 |
| 16 | 5.83e-3 | 2.05 | 5.46e-3 | 2.28 | 5.04e-3 | 2.25 | 7.64e-2 | 0.66 |
| 32 | 1.43e-3 | 2.02 | 1.13e-3 | 2.27 | 1.02e-3 | 2.30 | 4.26e-2 | 0.84 |

Max density error at $t = 1/4$ (`PeriodicAdvection3D` in `test/periodic3d_test.cpp`,
`limiter = "none"`); $n$ is blocks per side for polyhedra (4.5 $n^3$ cells:
147,456 at $n = 32$), cells per side for hexahedra ($n^3$) and cubes of 6
tetrahedra ($6n^3$).

![A polyhedron's tetrahedra, and the convergence of first order and MUSCL on polyhedra, hexahedra and tetrahedra](../images/theory/polyhedra-light.svg#gh-light-mode-only)
![A polyhedron's tetrahedra, and the convergence of first order and MUSCL on polyhedra, hexahedra and tetrahedra](../images/theory/polyhedra-dark.svg#gh-dark-mode-only)

TENO-E does not run on polyhedra yet: its moments, sector stencils and face
quadrature are written for the standard types.

## Axisymmetric cells

In axisymmetric runs ([Governing equations](governing_equations.md#axisymmetric-flows)),
each cell keeps its planar geometry for reconstruction stencils and
limiters, and adds the revolved measures
(`Mesh::make_axisymmetric`; [design notes](../design/axisymmetric.md)):
the revolved volume $\int_\Omega r\,\mathrm{d}A$ (exact for polygons), used
wherever a volume divides or weights; the revolved face area $r_f L_f$ for
the one-point viscous fluxes and the time step; the revolved centroid
$\int_\Omega\mathbf{x}\,r\,\mathrm{d}A/\int_\Omega r\,\mathrm{d}A$, at which a
linear function equals its r-weighted average; and convective face weights
$w_{f,q}\,r_q$ in eq. $\eqref{eq:semi-discrete-equations-2}$. The radial momentum source $\int_\Omega(p - \tau_{\theta\theta})\,\mathrm{d}A$
of eq. (9) of [Governing equations](governing_equations.md#axisymmetric-flows) uses the cell values (first order, MUSCL, troubled TENO cells)
or, in smooth TENO cells, the central polynomial at a collapsed Gauss rule
exact to its degree; both are exactly well balanced for uniform pressure.
