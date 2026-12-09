# Lebesgue-constant stencil selection

TENO-E fits each cell's central polynomial by least squares over its
nearest cells, and grows that stencil one entry at a time until the
reconstruction's Lebesgue constant at the cell's face quadrature points is
at most $\Lambda_\mathrm{max}$: 10 in 2D, 4 in 3D
([central stencil](../numerics/teno_e.md#central-stencil),
`teno_setup::lebesgue_constant`, `MAX_LEBESGUE_2D`, `MAX_LEBESGUE_3D` and
`LEBESGUE_SLACK` in `src/numerics/teno_setup.h`). We know of no published
scheme that sizes its reconstruction stencils this way
([originality](../numerics/originality.md#lebesgue-bound)). This page says
what the constant measures, why it bounds the error amplification of the
reconstruction, how the bounds were chosen, and what the criterion changes
against fixed stencil sizes.

## What the constant measures

Let cell $i$ have the central stencil $\mathcal{S}$ of $m$ entries (cells or
mirror images) with averages $\overline{u}_s$. The fit
$\mathbf{a} = \mathbf{P}(\overline{\mathbf{u}}_\mathcal{S} - \overline{u}_i)$,
with $\mathbf{P}$ the pseudo-inverse of the least-squares matrix of the
zero-mean basis $\psi_l$ (scaled monomials minus their cell means), gives at
each face quadrature point $\boldsymbol{\xi}_q$ of the cell the value

$$
\begin{equation}
u_q = \overline{u}_i + \sum_l \psi_l(\boldsymbol{\xi}_q)\,a_l
    = w_{qi}\,\overline{u}_i + \sum_{s\in\mathcal{S}} w_{qs}\,\overline{u}_s, \qquad
w_{qs} = c_{qs} = \sum_l \psi_l(\boldsymbol{\xi}_q)\,P_{ls}, \quad
w_{qi} = 1 - \sum_s c_{qs}.
\label{eq:weights}
\end{equation}
$$

The face value is a linear combination of the averages whose weights sum to
one: constants are reproduced. The Lebesgue constant is the largest
$\ell^1$ norm of these weights,

$$
\begin{equation}
\Lambda = \max_q \Lambda_q, \qquad
\Lambda_q = \lvert w_{qi}\rvert + \sum_s \lvert w_{qs}\rvert
          = 1 + 2\sum_{w_{q\cdot} < 0}\lvert w_{q\cdot}\rvert ,
\label{eq:lambda}
\end{equation}
$$

that is, the norm of the map from the averages of the entries (a mirror
image counts as an entry of its own, with its ghost state) to the face
values, in the maximum norm: $\lvert u_q\rvert \le \Lambda \max(\lvert\overline{u}_i\rvert,
\max_s\lvert\overline{u}_s\rvert)$, with equality for averages of $\pm 1$
following the signs of the weights. Since the weights sum to one, $\Lambda_q - 1$
is twice their negative part: $\Lambda = 1$ only for a convex combination,
which keeps the face value within the range of the averages, and
$\Lambda = 4$ allows negative weights totalling 1.5.

## Why it bounds the error amplification

The reconstruction $R$ is exact on the polynomials $\mathbb{P}_r$ of its
degree: $R(\overline{p}) = p$ wherever the least-squares system has full
rank. For a smooth $u$ and any $p \in \mathbb{P}_r$, linearity gives at a
face point

$$
u(\boldsymbol{\xi}_q) - R(\overline{u})(\boldsymbol{\xi}_q)
= (u - p)(\boldsymbol{\xi}_q) - R(\overline{u - p})(\boldsymbol{\xi}_q),
$$

and since averages are bounded by the maximum of their integrand,

$$
\begin{equation}
\lvert u(\boldsymbol{\xi}_q) - u_q\rvert \le (1 + \Lambda)\,
\inf_{p\in\mathbb{P}_r}\lVert u - p\rVert_{\infty,\Omega_\mathcal{S}}
\le (1 + \Lambda)\,C_r\,\lvert u\rvert_{r+1,\infty}\,(\rho h)^{r+1},
\label{eq:lebesgue-lemma}
\end{equation}
$$

with $\Omega_\mathcal{S}$ the cells of the stencil and $\rho h$ its radius
(Lebesgue's lemma, as for polynomial interpolation). The truncation error is
the best approximation over the stencil times $1 + \Lambda$; any
perturbation of the averages (round-off, errors carried in from upstream,
the jump of a discontinuity in a cell the fit sees) reaches the face values
amplified by at most $\Lambda$. The bound has two factors that move in
opposite directions as the stencil grows: $\Lambda$ falls, because more
cells constrain the fit, and $\rho^{r+1}$ rises, because they are farther
away. Hence the search takes the *first* size within the bound rather than
the size of the smallest $\Lambda$, which is often the largest stencil.

Full rank is the condition for $R$ to exist; $\Lambda$ measures how well
posed it is at the points where it is used. A stencil can have full rank
yet resolve one direction only through small offsets between centroids (the
$2N_r$ nearest cells of a jittered hexahedral mesh span about three layers
per direction, too few for degree 3 or 5): the fit then divides by those
offsets, and $\Lambda$ reaches tens to hundreds while the condition number
of the least-squares matrix stays moderate. The lattice stencils of regular
meshes have $\Lambda$ of 2 to 4.

What $\Lambda$ does not bound is the growth of the semi-discrete scheme.
Stability depends on the signs and placement of the weights, not only their
size: a face value that puts large weights on the cells across the face
(downwind of the outgoing wave) feeds the next cell's error back. A large
$\Lambda$ makes such weights possible, and in practice the near-degenerate
stencils that make the 3D schemes grow have large $\Lambda$, so lowering
the bound removed every growing mode of the stability battery. But the bound
is neither necessary nor sufficient: thin cells ranked by physical
distance had small $\Lambda$ and grew
([ranking metric](../numerics/teno_e.md#candidates)), the odd degrees on
pyramid lattices grow with stencils well within the bound unless they start
from $2.5N_{r+1}$ entries, and the stable and unstable stencils of those
lattices have overlapping constants
([3D stability](../numerics/teno_e.md#3d-stability)).

## How the bounds were chosen

**10, first in both dimensions** (#109). The search had grown stencils only
to full rank. On a jittered hexahedral mesh that gave order 4 thirty times
order 3's error (0.15 against 0.014 on 12³), with Lebesgue constants of 20
to 150, and the generated tetrahedral and mixed meshes had stencils up to 54
and 270, while lattice stencils sit at 2 to 5. A bound of 10 removed those
outliers; a bound of 5 also fixed the remaining slow cases (order 4 at
jitter 0.15) but doubled the order-6 stencils on tetrahedra, pyramids and
mixed meshes and made the setup 3 to 5 times slower, so 10 was kept. 2D
still uses it: the 2D lattices are stable, and on the wall-layer transition
below the bound of 10 accepts stencils of up to 9.8 at orders 4 and 6 and is
stable at every order, where the fixed stencils (59) grow.

**4 in 3D** (#126, #229). Where the ties of a 3D lattice are broken (mirror
walls of prism, tetrahedral and mixed tilings, seams, jitter), the first
size within 10 can be a near-degenerate stencil that the tie-complete shells
of the lattice skip. The linearized operator (acoustics at rest, HLLC) then
grew at 0.08 to 3.5 sound speeds over the box size; with 4 every case falls
to $10^{-7}$ or below except two slow modes
([table](../numerics/teno_e.md#3d-stability)). Bounds of 5 to 7 left the
growing modes; 4 is the largest value tried that removes them, and the
convergence rates of every cell type and order did not change.

**The slack of 1.25.** Order 6 on tetrahedra and pyramids, and wall cells of
mixed meshes at orders 5 and 6, reach no size within 4 up to the search's
cap ($3.5N_r + 64$ entries). There the stencil with the smallest $\Lambda$ is
usually the largest one tried, and up to twice as inaccurate as smaller ones
of nearly the same constant, so 3D takes the smallest size within 1.25 times
the smallest $\Lambda$ found. 2D takes the smallest $\Lambda$, which its
bound of 10 rarely needs.

## Validation

The studies are the `DISABLED_Verification/Lebesgue*` tests of
`test/lebesgue_test.cpp`, run by `tools/docs/lebesgue.py` on test-suite
builds compiled with each bound (and with $10^{300}$: no criterion, the
first full-rank stencil of $\lceil f N_r\rceil$ entries, the fixed size of
TENO on unstructured meshes). The constants are recomputed from each cell's
stored pseudo-inverse and face points, and must reproduce the kernel's face
values. The order-4 results are those of the unweighted fit, before order 4
weighted its rows by the inverse centroid distance (#1136, which changes
the stencils of tetrahedra only on the lattices: 58 entries instead of 46).
The meshes are boxes with symmetry walls on every side: in 3D
$4^3$ blocks of each generated tiling and a jittered Kuhn tetrahedral mesh
(`jittered_tetrahedral_mesh(4)`), in 2D $10^2$ blocks of quadrilaterals,
triangles and jittered mixed cells, and a wall-layer transition: four rows of
quadrilaterals of aspect ratio 3.6 to 1.25 along the bottom under jittered
triangles (`stretched_transition_mesh`). Stability is the largest speed at
$t = 2$ of a grid-scale velocity perturbation of $10^{-3}$ of a gas at rest
(HLLC, SSPRK3, CFL 0.2) on boxes of the 3D stability battery (prisms of
aspect ratio 2, $6\times 6\times 4$, with walls on every side or on two;
$4^3$ mixed tilings; $4^3$ jittered tetrahedra, walls) and on the two 2D
meshes with walls. A growing mode takes it far above $10^{-3}$; otherwise
it decays to about $10^{-4}$.

**The chosen constants.** Fixed $\lceil 2N_r\rceil$ stencils reach 12 to 250
in 3D on the tetrahedral, mixed and jittered meshes, where the walls break
the ties of the lattice (11 on pyramids at order 5, at most 4.7 on
hexahedra and prisms), and 59 on the 2D wall-layer transition at order 4
(11 at order 6); on the other 2D meshes they stay below 3.5, so the 2D
bound changes nothing there. With the bound, every cell is within it at
orders 3 and 4 except four corner cells of the jittered tetrahedra (up to
5.6). Where no size reaches 4, the slack rule takes constants up to 6.3
(order 6 on tetrahedra, every cell), 5.1 (pyramids, order 6), 6.6 (wall
cells of the mixed tilings and prisms at orders 5 and 6) and 7.6 / 9.5
(orders 5 / 6 at corners of the jittered tetrahedra). Those cells were
stable in every case below.

![Lebesgue constants of the chosen central stencils and of fixed-size stencils by cell type and order, in 3D and 2D, on boxes with walls](../images/theory/teno_lebesgue_selected-light.svg#gh-light-mode-only)
![Lebesgue constants of the chosen central stencils and of fixed-size stencils by cell type and order, in 3D and 2D, on boxes with walls](../images/theory/teno_lebesgue_selected-dark.svg#gh-dark-mode-only)

*Thick bars: the median to the largest constant of the chosen stencils
(dot); thin bars: of the fixed $\lceil 2N_r\rceil$ stencils (triangle).*

**Accuracy, stability and size against the bound** (3D):

![Face-value error, largest speed of a perturbation at rest and mean central stencil size against the Lebesgue bound, for fixed stencil sizes and bounds 10, 6, 4 and 3](../images/theory/teno_lebesgue_bound-light.svg#gh-light-mode-only)
![Face-value error, largest speed of a perturbation at rest and mean central stencil size against the Lebesgue bound, for fixed stencil sizes and bounds 10, 6, 4 and 3](../images/theory/teno_lebesgue_bound-dark.svg#gh-dark-mode-only)

*Left: the largest face-value error of a smooth field on $8^3$ blocks,
geometric mean over the six meshes, relative to the bound of 4. Middle: the
largest speed at $t = 2$ (order 5, not drawn, grows as order 4 does with
fixed $2N_r$ stencils: 0.28 to 0.47). Right: the mean central stencil size
over the number of coefficients $N_r$.*

- **Without the criterion** (fixed $\lceil 2N_r\rceil$), the walled prism
    boxes grow at orders 4 to 6 (speeds of 0.18 to 0.57 by $t = 2$) and the
    mixed box at order 5 (0.29); in 2D, the wall-layer transition grows at
    order 4 (0.32). Accuracy drops where the constants are large: at order 4,
    the mixed tilings converge at order 0.96 between $4^3$ and $8^3$
    blocks, with 6.9 times the error of the bound.
- **Bounds of 10 and 6** still grow on the walled prisms (0.55 and 0.044 at
    order 4 with walls all around, 0.52 and 0.25 with side walls, and 0.24 and
    0.29 at order 6 with side walls), as in #126. They are the most accurate at order 6 (0.68 and
    0.83 times the error of 4), because more cells keep the smallest stencils.
- **4 and 3** are stable everywhere. 3 makes the stencils larger (up to 1.2
    times at order 5) and the errors up to 1.7 times larger (geometric mean
    at order 5, 3.6 at most), as $\eqref{eq:lebesgue-lemma}$ predicts once
    $\rho^{r+1}$ dominates.
- **Fixed $\lceil 3N_r\rceil$**, the remedy without a criterion (a larger
    fixed size everywhere), is stable on every case of this battery too. In 3D its stencils are larger than the
    bound's at orders 3, 5 and 6 (30, 105 and 184 entries on average against
    24, 100 and 173) and its errors 1.0 to 1.25 times larger (geometric mean;
    1.8 at most). In 2D, where the bound of 10 grows only the stencils that
    need it (18.6 entries on average at order 4 against 18.6 fixed), $3N_r$
    takes 1.5 times the entries and has 1.4 to 3.7 times the error at orders 3 to 6.

So the criterion gives the stability of the larger fixed stencils without
their cost: it grows only the cells that need it, and only as far as they
need. The bound of 4 is the largest of those tried that is stable on the
battery; its errors are within 6% of the best stable choice at orders 3 to
5, and at order 6 the bound of 3 is 18% more accurate with 2% larger
stencils.

## Tests

| Test | Fails if |
|---|---|
| `Orders/LebesgueBound.ChosenCentralStencilsAreWithinTheBoundOnAMixedMeshWithWalls` (orders 3 to 6; 3D: $6^3$ mixed tilings, 2D: the wall-layer transition) | a chosen stencil's constant, recomputed from the stored tables, exceeds the bound (the bound raised, the criterion bypassed, the constant computed wrongly or at other points, or a table stored other than the one scored), or the recomputed weights do not reproduce the kernel's face values |
| `LebesgueBoundSolver.PerturbationAtRestStaysBoundedWhereFixedStencilsGrow` (2D and 3D) | a perturbation at rest grows at order 4 on the wall-layer transition (2D) or the walled prisms (3D), as it does with fixed stencils and, in 3D, with the bound of 10 |
| `TENO3DJittered.OrderFourBeatsOrderThreeOnJitteredHexahedraAndPrisms` | full-rank stencils of large constant come back (#109) |
| `EvenOrders/TENO3DSideWalls.*` | the 3D bound goes back to 10 (#126) |
| `DISABLED_Verification/LebesgueStudy.*`, `DISABLED_Verification/LebesgueStability.*` | nothing: they record the studies above for `tools/docs/lebesgue.py` |

## Related work

Lebesgue constants have rated reconstruction operators before: the
control-volume partitions of the spectral volume method were chosen to
minimize them (Wang 2002; Chen 2005). Fixed stencil sizes are the rule for
unstructured WENO and TENO: about twice the number of coefficients, nearest
by distance or gathered by neighbor layers (Tsoutsanis, Titarev & Drikakis
2011; Ji, Liang & Fu 2022). Tsoutsanis (2019) compared stencil selection
algorithms on unstructured meshes (how the cells are gathered, the size
factor, the directional stencils' cover and compactness) and found that
adapting the selection to the cell quality saves cost; that judges the
mesh around a cell, while the Lebesgue constant judges the reconstruction
the stencil produces, at the points where it is evaluated, and so sees
mirror images, ties and anisotropy alike. Zangeneh and Ollivier-Gooch (2019)
modify reconstructions until the discrete operator's eigenvalues are stable,
an a posteriori test of the whole scheme; the Lebesgue bound is an a priori
test of each cell, cheap enough to run inside the stencil search.

- P. Tsoutsanis, Stencil selection algorithms for WENO schemes on unstructured meshes, *J. Comput. Phys. X* 4, 100037 (2019). [doi:10.1016/j.jcpx.2019.100037](https://doi.org/10.1016/j.jcpx.2019.100037)
- Further references: [originality](../numerics/originality.md#references).
