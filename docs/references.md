# References

The numerical methods Mallard implements and the reference data it is validated against, grouped by topic. Each entry says where Mallard uses it. Techniques with no entry here (the transmissive image faces, the mirror ghost cells of TENO-E stencils, the deterministic face-flux accumulation, the stencil-driven halo depth) are Mallard's own and are described in the [theory manual](theory/index.md). The design notes ([distributed memory](design/mpi.md), [chemistry](design/chemistry.md)) cite their own sources for work not yet implemented.

## Reconstruction

- <a id="van-leer-1979"></a>B. van Leer, Towards the ultimate conservative difference scheme. V. A second-order sequel to Godunov's method, *J. Comput. Phys.* 32, 101–136 (1979). [doi:10.1016/0021-9991(79)90145-1](https://doi.org/10.1016/0021-9991%2879%2990145-1)
  Used in: MUSCL reconstruction (`type = "MUSCL"`; `src/numerics/face_reconstruction.cpp`).
- <a id="barth-jespersen-1989"></a>T. J. Barth and D. C. Jespersen, The design and application of upwind schemes on unstructured meshes, AIAA Paper 89-0366, 27th Aerospace Sciences Meeting (1989). [doi:10.2514/6.1989-366](https://doi.org/10.2514/6.1989-366)
  Used in: the `barth_jespersen` MUSCL limiter.
- <a id="venkatakrishnan-1995"></a>V. Venkatakrishnan, Convergence to steady state solutions of the Euler equations on unstructured grids with limiters, *J. Comput. Phys.* 118, 120–130 (1995). [doi:10.1006/jcph.1995.1084](https://doi.org/10.1006/jcph.1995.1084)
  Used in: the `venkatakrishnan` MUSCL limiter (the default) and its threshold `(K h)³` (`venkatakrishnan_K`).
- <a id="mavriplis-2003"></a>D. J. Mavriplis, Revisiting the least-squares procedure for gradient reconstruction on unstructured meshes, AIAA Paper 2003-3986, 16th AIAA Computational Fluid Dynamics Conference (2003). [doi:10.2514/6.2003-3986](https://doi.org/10.2514/6.2003-3986)
  Used in: the inverse-distance-weighted least-squares gradients of MUSCL and of the viscous terms (`src/numerics/gradient.h`).
- <a id="barth-frederickson-1990"></a>T. J. Barth and P. O. Frederickson, Higher order solution of the Euler equations on unstructured grids using quadratic reconstruction, AIAA Paper 90-0013, 28th Aerospace Sciences Meeting (1990). [doi:10.2514/6.1990-13](https://doi.org/10.2514/6.1990-13)
  Used in: k-exact least-squares reconstruction (TENO-E polynomials; the quadratic fit of the viscous cell gradients).
- <a id="fu-hu-adams-2016"></a>L. Fu, X. Y. Hu and N. A. Adams, A family of high-order targeted ENO schemes for compressible-fluid simulations, *J. Comput. Phys.* 305, 333–359 (2016). [doi:10.1016/j.jcp.2015.10.037](https://doi.org/10.1016/j.jcp.2015.10.037)
  Used in: the TENO stencil selection with a sharp cutoff C<sub>T</sub>, on which TENO-E builds.
- <a id="ji-liang-fu-2022"></a>F. Ji, T. Liang and L. Fu, A class of new high-order finite-volume TENO schemes for hyperbolic conservation laws with unstructured meshes, *J. Sci. Comput.* 92, 61 (2022). [doi:10.1007/s10915-022-01925-5](https://doi.org/10.1007/s10915-022-01925-5)
  Used in: TENO on unstructured meshes; the fallback that renormalizes the small-stencil weights ([TENO-E details](numerics/teno_e.md)).
- <a id="liang-shyy-fu-2025"></a>T. Liang, W. Shyy and L. Fu, Efficient arbitrary-high-order TENO schemes with local adaptive dissipation for compressible flow simulation on unstructured meshes, *J. Sci. Comput.* 104, 1 (2025). [doi:10.1007/s10915-025-02918-w](https://doi.org/10.1007/s10915-025-02918-w)
  Used in: TENO-E, the `TENO` reconstruction of orders 3 to 6: large central and sector stencils, the density-based troubled-cell indicator, characteristic-wise selection with the adaptive cutoff (`src/numerics/teno.cpp`, `teno.h`).
- <a id="tsoutsanis-2011"></a>P. Tsoutsanis, V. A. Titarev and D. Drikakis, WENO schemes on arbitrary mixed-element unstructured meshes in three space dimensions, *J. Comput. Phys.* 230, 1585–1601 (2011). [doi:10.1016/j.jcp.2010.11.023](https://doi.org/10.1016/j.jcp.2010.11.023)
  Used in: building the TENO-E central stencil from neighbor layers sorted by centroid distance.
- <a id="tsoutsanis-2019"></a>P. Tsoutsanis, Stencil selection algorithms for WENO schemes on unstructured meshes, *J. Comput. Phys. X* 4, 100037 (2019). [doi:10.1016/j.jcpx.2019.100037](https://doi.org/10.1016/j.jcpx.2019.100037)
  Used in: the comparison of fixed and cell-quality stencil selection with the Lebesgue bound ([design notes](design/lebesgue_stencils.md#related-work)).
- <a id="ollivier-gooch-van-altena-2002"></a>C. Ollivier-Gooch and M. Van Altena, A high-order-accurate unstructured mesh finite-volume scheme for the advection–diffusion equation, *J. Comput. Phys.* 181, 729–752 (2002). [doi:10.1006/jcph.2002.7159](https://doi.org/10.1006/jcph.2002.7159)
  Used in: the wall constraints of the TENO-E central fits at curved symmetry faces and walls (`curved_wall_constraints`, `TENO::init_wall_constraints`).
- <a id="zhang-shu-2010"></a>X. Zhang and C.-W. Shu, On maximum-principle-satisfying high order schemes for scalar conservation laws, *J. Comput. Phys.* 229, 3091–3120 (2010). [doi:10.1016/j.jcp.2009.12.030](https://doi.org/10.1016/j.jcp.2009.12.030)
  Used in: the scaling limiter of `bound_preserving = true`, which scales troubled-cell polynomials toward the cell average to keep density and pressure within the neighbors' range.
- <a id="hu-adams-shu-2013"></a>X. Y. Hu, N. A. Adams and C.-W. Shu, Positivity-preserving method for high-order conservative schemes solving compressible Euler equations, *J. Comput. Phys.* 242, 169–180 (2013). [doi:10.1016/j.jcp.2013.01.024](https://doi.org/10.1016/j.jcp.2013.01.024)
  Used in: the positivity limiter of the convective fluxes (`[numerics] positivity_limiter`, on by default with `bound_preserving = true`), which blends each face flux toward the Lax-Friedrichs flux of the cell averages where the update would leave a cell without positive density or pressure (`limit_flux_positivity`, `src/solver/solver_convective_flux.cpp`).

## Riemann solvers

- <a id="toro-2009"></a>E. F. Toro, *Riemann Solvers and Numerical Methods for Fluid Dynamics: A Practical Introduction*, 3rd ed., Springer (2009). [doi:10.1007/b79761](https://doi.org/10.1007/b79761)
  Used in: the exact Riemann solver of the tests (`test/exact_riemann.h`), the HLLC star states (Toro's equations 10.37–10.39), the Euler eigenvectors of the characteristic decomposition and the Roe solver, and the spherical explosion test (§17.1.3).
- <a id="rusanov-1962"></a>V. V. Rusanov, The calculation of the interaction of non-stationary shock waves and obstacles, *USSR Comput. Math. Math. Phys.* 1, 304–320 (1962). [doi:10.1016/0041-5553(62)90062-9](https://doi.org/10.1016/0041-5553%2862%2990062-9)
  Used in: `riemann_solver = "Rusanov"`.
- <a id="harten-lax-van-leer-1983"></a>A. Harten, P. D. Lax and B. van Leer, On upstream differencing and Godunov-type schemes for hyperbolic conservation laws, *SIAM Rev.* 25, 35–61 (1983). [doi:10.1137/1025002](https://doi.org/10.1137/1025002)
  Used in: `riemann_solver = "HLL"`, and the HLL part of RHLL.
- <a id="einfeldt-1988"></a>B. Einfeldt, On Godunov-type methods for gas dynamics, *SIAM J. Numer. Anal.* 25, 294–318 (1988). [doi:10.1137/0725021](https://doi.org/10.1137/0725021)
- <a id="einfeldt-1991"></a>B. Einfeldt, C.-D. Munz, P. L. Roe and B. Sjögreen, On Godunov-type methods near low densities, *J. Comput. Phys.* 92, 273–295 (1991). [doi:10.1016/0021-9991(91)90211-3](https://doi.org/10.1016/0021-9991%2891%2990211-3)
  Used in: the wave-speed estimates (from Roe averages) of HLL and HLLC.
- <a id="toro-spruce-speares-1994"></a>E. F. Toro, M. Spruce and W. Speares, Restoration of the contact surface in the HLL-Riemann solver, *Shock Waves* 4, 25–34 (1994). [doi:10.1007/BF01414629](https://doi.org/10.1007/BF01414629)
  Used in: `riemann_solver = "HLLC"` (the default).
- <a id="roe-1981"></a>P. L. Roe, Approximate Riemann solvers, parameter vectors, and difference schemes, *J. Comput. Phys.* 43, 357–372 (1981). [doi:10.1016/0021-9991(81)90128-5](https://doi.org/10.1016/0021-9991%2881%2990128-5)
  Used in: `riemann_solver = "Roe"`, the Roe part of RHLL, and the Roe averages of the wave-speed estimates.
- <a id="harten-1983"></a>A. Harten, High resolution schemes for hyperbolic conservation laws, *J. Comput. Phys.* 49, 357–393 (1983). [doi:10.1016/0021-9991(83)90136-5](https://doi.org/10.1016/0021-9991%2883%2990136-5)
  Used in: the entropy fix of the Roe solver on the acoustic waves.
- <a id="glaister-1988"></a>P. Glaister, An approximate linearised Riemann solver for the Euler equations for real gases, *J. Comput. Phys.* 74, 382–408 (1988). [doi:10.1016/0021-9991(88)90084-8](https://doi.org/10.1016/0021-9991%2888%2990084-8)
  Used in: the Roe and RHLL solvers for gas mixtures, a Roe linearization for a general equation of state.
- <a id="shuen-liou-van-leer-1990"></a>J.-S. Shuen, M.-S. Liou and B. van Leer, Inviscid flux-splitting algorithms for real gases with non-equilibrium chemistry, *J. Comput. Phys.* 90, 371–395 (1990). [doi:10.1016/0021-9991(90)90172-W](https://doi.org/10.1016/0021-9991%2890%2990172-W)
  Used in: the Roe and RHLL solvers for gas mixtures: the Roe average of a multicomponent gas, whose composition waves move with the contact.
- <a id="nishikawa-kitamura-2008"></a>H. Nishikawa and K. Kitamura, Very simple, carbuncle-free, boundary-layer-resolving, rotated-hybrid Riemann solvers, *J. Comput. Phys.* 227, 2560–2581 (2008). [doi:10.1016/j.jcp.2007.11.003](https://doi.org/10.1016/j.jcp.2007.11.003)
  Used in: `riemann_solver = "RHLL"`, the rotated hybrid of HLL and Roe.
- <a id="kim-kim-rho-2001"></a>K. H. Kim, C. Kim and O.-H. Rho, Methods for the accurate computations of hypersonic flows: I. AUSMPW+ scheme, *J. Comput. Phys.* 174, 38–80 (2001). [doi:10.1006/jcph.2001.6873](https://doi.org/10.1006/jcph.2001.6873)
  Used in: RHLL's pressure weight $\min(p_l/p_r,\, p_r/p_l)^3$, which blends the rotated flux toward HLL across faces that carry a shock.
- <a id="quirk-1994"></a>J. J. Quirk, A contribution to the great Riemann solver debate, *Int. J. Numer. Methods Fluids* 18, 555–574 (1994). [doi:10.1002/fld.1650180603](https://doi.org/10.1002/fld.1650180603)
  Used in: the carbuncle and odd–even decoupling tests that RHLL passes and HLLC and Roe fail (`test/solver_test.cpp`; the Shu–Osher validation).

- <a id="guillard-viozat-1999"></a>H. Guillard and C. Viozat, On the behaviour of upwind schemes in the low Mach number limit, *Comput. Fluids* 28, 63–86 (1999). [doi:10.1016/S0045-7930(98)00017-6](https://doi.org/10.1016/S0045-7930%2898%2900017-6)
  Used in: the motivation of the low-Mach correction: upwind dissipation that scales with the sound speed as M → 0.
- <a id="rieper-2011"></a>F. Rieper, A low-Mach number fix for Roe's approximate Riemann solver, *J. Comput. Phys.* 230, 5263–5287 (2011). [doi:10.1016/j.jcp.2011.03.025](https://doi.org/10.1016/j.jcp.2011.03.025)
  Used in: the motivation of the low-Mach correction, and its normal-velocity-only variant that was compared against Thornber's.
- <a id="thornber-2008"></a>B. Thornber, A. Mosedale, D. Drikakis, D. Youngs and R. J. R. Williams, An improved reconstruction method for compressible flows with low Mach number features, *J. Comput. Phys.* 227, 4873–4894 (2008). [doi:10.1016/j.jcp.2008.01.036](https://doi.org/10.1016/j.jcp.2008.01.036)
  Used in: the low-Mach correction of the face velocity jump, `[numerics] low_mach_cutoff`.
- <a id="weiss-smith-1995"></a>J. M. Weiss and W. A. Smith, Preconditioning applied to variable and constant density flows, *AIAA J.* 33, 2050–2057 (1995). [doi:10.2514/3.12946](https://doi.org/10.2514/3.12946)
  Used in: the cutoff Mach number of the low-Mach correction (`low_mach_cutoff`, default 0.1).

## Viscous terms and transport

- <a id="diskin-2010"></a>B. Diskin, J. L. Thomas, E. J. Nielsen, H. Nishikawa and J. A. White, Comparison of node-centered and cell-centered unstructured finite-volume discretizations: viscous fluxes, *AIAA J.* 48, 1326–1338 (2010). [doi:10.2514/1.44940](https://doi.org/10.2514/1.44940)
  Used in: the viscous face gradients, the average of the two cell gradients corrected along the face normal so that their component along the line of centroids equals the direct difference (`src/numerics/viscous_flux.h`).
- <a id="nishikawa-2010"></a>H. Nishikawa, Beyond interface gradient: a general principle for constructing diffusion schemes, AIAA Paper 2010-5093 (2010). [doi:10.2514/6.2010-5093](https://doi.org/10.2514/6.2010-5093)
  Used in: the damping of the jump of the two polynomials' values in the face gradients of `[numerics] viscous_gradients = "reconstruction"` (`src/numerics/viscous_flux.h`).
- <a id="sutherland-1893"></a>W. Sutherland, The viscosity of gases and molecular force, *Phil. Mag.* (5) 36, 507–531 (1893). [doi:10.1080/14786449308620508](https://doi.org/10.1080/14786449308620508)
  Used in: `viscosity_model = "sutherland"`.
- <a id="wilke-1950"></a>C. R. Wilke, A viscosity equation for gas mixtures, *J. Chem. Phys.* 18, 517–519 (1950). [doi:10.1063/1.1747673](https://doi.org/10.1063/1.1747673)
  Used in: the mixture viscosity of the mixture-averaged transport model, and its mixing operator in the thermal diffusion coefficients.
- <a id="mathur-tondon-saxena-1967"></a>S. Mathur, P. K. Tondon and S. C. Saxena, Thermal conductivity of binary, ternary and quaternary mixtures of rare gases, *Mol. Phys.* 12, 569–579 (1967). [doi:10.1080/00268976700100731](https://doi.org/10.1080/00268976700100731)
  Used in: the mixture thermal conductivity, the mean of the mole-fraction-weighted arithmetic and harmonic means.

## Large-eddy simulation

- <a id="smagorinsky-1963"></a>J. Smagorinsky, General circulation experiments with the primitive equations, *Mon. Weather Rev.* 91, 99–164 (1963). [doi:10.1175/1520-0493(1963)091<0099:GCEWTP>2.3.CO;2](https://doi.org/10.1175/1520-0493%281963%29091%3C0099%3AGCEWTP%3E2.3.CO%3B2)
  Used in: `[les] model = "smagorinsky"`.
- <a id="deardorff-1970"></a>J. W. Deardorff, A numerical study of three-dimensional turbulent channel flow at large Reynolds numbers, *J. Fluid Mech.* 41, 453–480 (1970). [doi:10.1017/S0022112070000691](https://doi.org/10.1017/S0022112070000691)
  Used in: the LES filter width `V^(1/3)`.
- <a id="nicoud-ducros-1999"></a>F. Nicoud and F. Ducros, Subgrid-scale stress modelling based on the square of the velocity gradient tensor, *Flow Turbul. Combust.* 62, 183–200 (1999). [doi:10.1023/A:1009995426001](https://doi.org/10.1023/A:1009995426001)
  Used in: `[les] model = "wale"`.
- <a id="vreman-2004"></a>A. W. Vreman, An eddy-viscosity subgrid-scale model for turbulent shear flow: algebraic theory and applications, *Phys. Fluids* 16, 3670–3681 (2004). [doi:10.1063/1.1785131](https://doi.org/10.1063/1.1785131)
  Used in: `[les] model = "vreman"`.
- <a id="nicoud-2011"></a>F. Nicoud, H. Baya Toda, O. Cabrit, S. Bose and J. Lee, Using singular values to build a subgrid-scale model for large eddy simulations, *Phys. Fluids* 23, 085106 (2011). [doi:10.1063/1.3623274](https://doi.org/10.1063/1.3623274)
  Used in: `[les] model = "sigma"` (the default in 3D), its constant and the closed-form singular values; the table of model properties checked in `test/les_test.cpp`.
- <a id="germano-1991"></a>M. Germano, U. Piomelli, P. Moin and W. H. Cabot, A dynamic subgrid-scale eddy viscosity model, *Phys. Fluids A* 3, 1760–1765 (1991). [doi:10.1063/1.857955](https://doi.org/10.1063/1.857955)
  Used in: `[les] dynamic = true`, the identity that sets the constant.
- <a id="lilly-1992"></a>D. K. Lilly, A proposed modification of the Germano subgrid-scale closure method, *Phys. Fluids A* 4, 633–635 (1992). [doi:10.1063/1.858280](https://doi.org/10.1063/1.858280)
  Used in: `[les] dynamic = true`, the least-squares constant `<L:M> / <M:M>`.
- <a id="moin-1991"></a>P. Moin, K. Squires, W. Cabot and S. Lee, A dynamic subgrid-scale model for compressible turbulence and scalar transport, *Phys. Fluids A* 3, 2746–2757 (1991). [doi:10.1063/1.858164](https://doi.org/10.1063/1.858164)
  Used in: `[les] dynamic = true`, the Favre-weighted test-filtered stresses.
- <a id="moura-2015"></a>R. C. Moura, S. J. Sherwin and J. Peiró, Linear dispersion–diffusion analysis and its application to under-resolved turbulence simulations using discontinuous Galerkin spectral/hp methods, *J. Comput. Phys.* 298, 695–710 (2015). [doi:10.1016/j.jcp.2015.06.020](https://doi.org/10.1016/j.jcp.2015.06.020)
  Used in: the effective resolution of the reconstructions (`tools/docs/effective_resolution.py`, the 1% rule).
- <a id="pirozzoli-2006"></a>S. Pirozzoli, On the spectral properties of shock-capturing schemes, *J. Comput. Phys.* 219, 489–497 (2006). [doi:10.1016/j.jcp.2006.07.009](https://doi.org/10.1016/j.jcp.2006.07.009)
  Used in: the modified wavenumbers of the nonlinear reconstructions (`tools/docs/effective_resolution.py`).
- <a id="chow-moin-2003"></a>F. K. Chow and P. Moin, A further study of numerical errors in large-eddy simulations, *J. Comput. Phys.* 184, 366–380 (2003). [doi:10.1016/S0021-9991(02)00020-7](https://doi.org/10.1016/S0021-9991(02)00020-7)
  Used in: filter-to-grid ratios and numerical errors of LES (LES design notes, section 3.1).
- <a id="garnier-1999"></a>E. Garnier, M. Mossi, P. Sagaut, P. Comte and M. Deville, On the use of shock-capturing schemes for large-eddy simulation, *J. Comput. Phys.* 153, 273–311 (1999). [doi:10.1006/jcph.1999.6268](https://doi.org/10.1006/jcph.1999.6268)
  Used in: explicit models on top of upwind schemes (LES design notes, section 3.1).
- <a id="domaradzki-2003"></a>J. A. Domaradzki, Z. Xiao and P. K. Smolarkiewicz, Effective eddy viscosities in implicit large eddy simulations of turbulent flows, *Phys. Fluids* 15, 3890–3893 (2003). [doi:10.1063/1.1624610](https://doi.org/10.1063/1.1624610)
  Used in: the spectral eddy viscosities of the numerics and the model (LES theory, design notes section 3.1).
- <a id="chollet-1981"></a>J.-P. Chollet and M. Lesieur, Parameterization of small scales of three-dimensional isotropic turbulence utilizing spectral closures, *J. Atmos. Sci.* 38, 2747–2757 (1981). [doi:10.1175/1520-0469(1981)038<2747:POSSOT>2.0.CO;2](https://doi.org/10.1175/1520-0469(1981)038%3C2747:POSSOT%3E2.0.CO;2)
  Used in: the target spectral eddy viscosity (LES theory, design notes section 3.1).
- <a id="hickel-2006"></a>S. Hickel, N. A. Adams and J. A. Domaradzki, An adaptive local deconvolution method for implicit LES, *J. Comput. Phys.* 213, 413–436 (2006). [doi:10.1016/j.jcp.2005.08.017](https://doi.org/10.1016/j.jcp.2005.08.017)
  Used in: calibrating a scheme's spectral eddy viscosity against Chollet-Lesieur (LES design notes, section 3.1).
- <a id="banhos-2025"></a>L. Banhos and G. Matheou, Effects of discretization of Smagorinsky–Lilly subgrid scale model on large-eddy simulation of stable boundary layers, *Atmosphere* 16, 310 (2025). [doi:10.3390/atmos16030310](https://doi.org/10.3390/atmos16030310)
  Used in: the order of the model's gradients, `[les] gradients` (LES design notes, section 3.1).
- <a id="beck-2016"></a>A. D. Beck, D. G. Flad, C. Tonhäuser, G. Gassner and C.-D. Munz, On the influence of polynomial de-aliasing on subgrid scale models, *Flow Turbul. Combust.* 97, 475–511 (2016). [doi:10.1007/s10494-016-9704-y](https://doi.org/10.1007/s10494-016-9704-y)
  Used in: models evaluated on the element polynomials of high-order LES, `[les] gradients` (LES design notes, section 3.1).
- <a id="pao-1965"></a>Y.-H. Pao, Structure of turbulent velocity and scalar fields at large wavenumbers, *Phys. Fluids* 8, 1063–1075 (1965). [doi:10.1063/1.1761356](https://doi.org/10.1063/1.1761356)
  Used in: the low-mesh-Reynolds factor tested for the model constants (LES design notes, section 3.1).
- <a id="voke-1996"></a>P. R. Voke, Subgrid-scale modelling at low mesh Reynolds number, *Theor. Comput. Fluid Dyn.* 8, 131–143 (1996). [doi:10.1007/BF00312367](https://doi.org/10.1007/BF00312367)
  Used in: the low-mesh-Reynolds factor tested for the model constants (LES design notes, section 3.1).
- <a id="schranner-2015"></a>F. S. Schranner, J. A. Domaradzki, S. Hickel and N. A. Adams, Assessing the numerical dissipation rate and viscosity in numerical simulations of fluid flows, *Comput. Fluids* 114, 84–97 (2015). [doi:10.1016/j.compfluid.2015.02.011](https://doi.org/10.1016/j.compfluid.2015.02.011)
  Used in: the local numerical dissipation tested for the model constants (LES design notes, section 3.1).
- <a id="scotti-1993"></a>A. Scotti, C. Meneveau and D. K. Lilly, Generalized Smagorinsky model for anisotropic grids, *Phys. Fluids A* 5, 2306–2308 (1993). [doi:10.1063/1.858537](https://doi.org/10.1063/1.858537)
  Used in: `[les] filter_width = "scotti"`.
- <a id="vreman-geurts-kuerten-1995"></a>B. Vreman, B. Geurts and H. Kuerten, Subgrid-modelling in LES of compressible flow, *Appl. Sci. Res.* 54, 191–203 (1995). [doi:10.1007/BF00849116](https://doi.org/10.1007/BF00849116)
  Used in: the SGS terms of the filtered energy equation that are kept and neglected.
- <a id="garnier-adams-sagaut-2009"></a>E. Garnier, N. Adams and P. Sagaut, *Large Eddy Simulation for Compressible Flows*, Springer (2009). [doi:10.1007/978-90-481-2819-8](https://doi.org/10.1007/978-90-481-2819-8)
  Used in: the Favre-filtered equations and the eddy-viscosity closure of the SGS heat flux.
- <a id="ghosal-1996"></a>S. Ghosal, An analysis of numerical errors in large-eddy simulations of turbulence, *J. Comput. Phys.* 125, 187–206 (1996). [doi:10.1006/jcph.1996.0088](https://doi.org/10.1006/jcph.1996.0088)
  Used in: the motivation of the kinetic-energy budget (`[integrals] budget`), which separates the scheme's dissipation from the model's.
- <a id="kuya-totani-kawai-2018"></a>Y. Kuya, K. Totani and S. Kawai, Kinetic energy and entropy preserving schemes for compressible flows by split convective forms, *J. Comput. Phys.* 375, 823–853 (2018). [doi:10.1016/j.jcp.2018.08.058](https://doi.org/10.1016/j.jcp.2018.08.058)
  Used in: the central (KEEP) flux of `convective_flux = "hybrid"` (`riemann::KEEP`).
- <a id="jameson-2008"></a>A. Jameson, Formulation of kinetic energy preserving conservative schemes for gas dynamics and direct numerical simulation of one-dimensional viscous compressible flow in a shock tube using entropy and kinetic energy preserving schemes, *J. Sci. Comput.* 34, 188–208 (2008). [doi:10.1007/s10915-007-9172-6](https://doi.org/10.1007/s10915-007-9172-6)
  Used in: the condition on the momentum flux under which the central flux changes the kinetic energy only by the pressure work (tested in `test/les_test.cpp`).
- <a id="tadmor-2003"></a>E. Tadmor, Entropy stability theory for difference approximations of nonlinear conservation laws and related time-dependent problems, *Acta Numer.* 12, 451–512 (2003). [doi:10.1017/S0962492902000156](https://doi.org/10.1017/S0962492902000156)
  Used in: the entropy-conservation condition of the two-point flux $[\![\mathbf{v}]\!]\cdot\hat{\mathbf{F}} = [\![\rho u_n]\!]$ (`[numerics.hybrid] two_point = "ranocha"`, tested in `test/entropy_flux_test.cpp`).
- <a id="shima-2021"></a>N. Shima, Y. Kuya, Y. Tamaki and S. Kawai, Preventing spurious pressure oscillations in split convective form discretization for compressible flows, *J. Comput. Phys.* 427, 110060 (2021). [doi:10.1016/j.jcp.2020.110060](https://doi.org/10.1016/j.jcp.2020.110060)

- <a id="terashima-2025"></a>H. Terashima, N. Ly and M. Ihme, Approximately pressure-equilibrium-preserving scheme for fully conservative simulations of compressible multi-species and real-fluid interfacial flows, *J. Comput. Phys.* 524, 113701 (2025). [doi:10.1016/j.jcp.2024.113701](https://doi.org/10.1016/j.jcp.2024.113701)

- <a id="ranocha-2020-ec"></a>H. Ranocha, Entropy conserving and kinetic energy preserving numerical methods for the Euler equations using summation-by-parts operators, in *Spectral and High Order Methods for Partial Differential Equations ICOSAHOM 2018*, Lect. Notes Comput. Sci. Eng. 134, 525–535 (2020). [doi:10.1007/978-3-030-39647-3_42](https://doi.org/10.1007/978-3-030-39647-3_42)
  Used in: `[numerics.hybrid] two_point = "ranocha"` (`riemann::Ranocha`), an entropy-conservative, kinetic-energy- and pressure-equilibrium-preserving central flux.
- <a id="ismail-roe-2009"></a>F. Ismail and P. L. Roe, Affordable, entropy-consistent Euler flux functions II: Entropy production at shocks, *J. Comput. Phys.* 228, 5410–5436 (2009). [doi:10.1016/j.jcp.2009.04.021](https://doi.org/10.1016/j.jcp.2009.04.021)
  Used in: the series for the logarithmic mean near equal arguments (`riemann::inv_ln_mean`).
- <a id="ranocha-2023"></a>H. Ranocha, M. Schlottke-Lakemper, J. Chan, A. M. Rueda-Ramírez, A. R. Winters, F. Hindenlang and G. J. Gassner, Efficient implementation of modern entropy stable and kinetic energy preserving discontinuous Galerkin methods for conservation laws, *ACM Trans. Math. Softw.* 49, 37 (2023). [doi:10.1145/3625559](https://doi.org/10.1145/3625559)
  Used in: the form and threshold of the logarithmic mean's series (`riemann::inv_ln_mean`).
- <a id="fjordholm-mishra-tadmor-2012"></a>U. S. Fjordholm, S. Mishra and E. Tadmor, Arbitrarily high-order accurate entropy stable essentially nonoscillatory schemes for systems of conservation laws, *SIAM J. Numer. Anal.* 50, 544–573 (2012). [doi:10.1137/110836961](https://doi.org/10.1137/110836961)
  Used in: `[numerics.hybrid] dissipation = "entropy_stable"` (`riemann::EntropyStableDissipation`), dissipation of the reconstructed jump in scaled entropy variables with the sign of the cells' jump (TeCNO).
- <a id="barth-1999"></a>T. J. Barth, Numerical methods for gasdynamic systems on unstructured meshes, in *An Introduction to Recent Developments in Theory and Numerics for Conservation Laws*, Lect. Notes Comput. Sci. Eng. 5, 195–285 (1999). [doi:10.1007/978-3-642-58535-7_5](https://doi.org/10.1007/978-3-642-58535-7_5)
- <a id="gouasmi-2020"></a>A. Gouasmi, K. Duraisamy and S. M. Murman, Formulation of entropy-stable schemes for the multicomponent compressible Euler equations, *Comput. Methods Appl. Mech. Eng.* 363, 112912 (2020). [doi:10.1016/j.cma.2020.112912](https://doi.org/10.1016/j.cma.2020.112912)
- <a id="chandrashekar-2013"></a>P. Chandrashekar, Kinetic energy preserving and entropy stable finite volume schemes for compressible Euler and Navier-Stokes equations, *Commun. Comput. Phys.* 14, 1252–1286 (2013). [doi:10.4208/cicp.170712.010313a](https://doi.org/10.4208/cicp.170712.010313a)
  Used in: the scaling of the Euler eigenvectors with $\mathbf{R}\mathbf{T}\mathbf{R}^\mathsf{T} = \partial\mathbf{U}/\partial\mathbf{v}$ of the entropy-stable dissipation.
- <a id="subbareddy-candler-2009"></a>P. K. Subbareddy and G. V. Candler, A fully discrete, kinetic energy consistent finite-volume scheme for compressible flows, *J. Comput. Phys.* 228, 1347–1364 (2009). [doi:10.1016/j.jcp.2008.10.026](https://doi.org/10.1016/j.jcp.2008.10.026)
  Used in: `[numerics.hybrid] central = "cell_averages"`, a kinetic-energy-consistent central flux on the cell values with upwind dissipation from the reconstructed states.
- <a id="modesti-pirozzoli-2017"></a>D. Modesti and S. Pirozzoli, A low-dissipative solver for turbulent compressible flows on unstructured meshes, with OpenFOAM implementation, *Comput. Fluids* 152, 14–23 (2017). [doi:10.1016/j.compfluid.2017.04.012](https://doi.org/10.1016/j.compfluid.2017.04.012)
  Used in: `[numerics.hybrid] central = "cell_averages"` (an energy-preserving flux on the cell values, diffusion only where a sensor fires).
- <a id="ducros-1999"></a>F. Ducros, V. Ferrand, F. Nicoud, C. Weber, D. Darracq, C. Gacherieu and T. Poinsot, Large-eddy simulation of the shock/turbulence interaction, *J. Comput. Phys.* 152, 517–549 (1999). [doi:10.1006/jcph.1999.6238](https://doi.org/10.1006/jcph.1999.6238)
  Used in: the shock sensor of the hybrid flux.
- <a id="bhagatwala-lele-2009"></a>A. Bhagatwala and S. K. Lele, A modified artificial viscosity approach for compressible turbulence simulations, *J. Comput. Phys.* 228, 4965–4969 (2009). [doi:10.1016/j.jcp.2009.04.009](https://doi.org/10.1016/j.jcp.2009.04.009)
  Used in: restricting the Ducros sensor to compressions, so expansions and flames keep the central flux.
- <a id="hendrickson-2018"></a>T. R. Hendrickson, A. Kartha and G. V. Candler, An improved Ducros sensor for the simulation of compressible flows with shocks, AIAA Paper 2018-3710 (2018). [doi:10.2514/6.2018-3710](https://doi.org/10.2514/6.2018-3710)
  Used in: `[numerics.hybrid] dilatation_scale`, the Ducros sensor's `eps`, which discounts small dilatations.
- <a id="colin-2000"></a>O. Colin, F. Ducros, D. Veynante and T. Poinsot, A thickened flame model for large eddy simulations of turbulent premixed combustion, *Phys. Fluids* 12, 1843–1863 (2000). [doi:10.1063/1.870436](https://doi.org/10.1063/1.870436)
  Used in: `[les.combustion] model = "tfles"`, and its subgrid velocity `2 Delta^3 |lap(curl u)|`.
- <a id="charlette-2002"></a>F. Charlette, C. Meneveau and D. Veynante, A power-law flame wrinkling model for LES of premixed turbulent combustion. Part I: non-dynamic formulation and initial tests, *Combust. Flame* 131, 159–180 (2002). [doi:10.1016/S0010-2180(02)00400-5](https://doi.org/10.1016/S0010-2180%2802%2900400-5)
  Used in: the efficiency `E` of the thickened flame (`efficiency = "charlette"`), and its saturated power law `E = F^beta` (`efficiency = "dynamic"`, the default).
- <a id="charlette-2002b"></a>F. Charlette, C. Meneveau and D. Veynante, A power-law flame wrinkling model for LES of premixed turbulent combustion. Part II: dynamic formulation, *Combust. Flame* 131, 181–197 (2002). [doi:10.1016/S0010-2180(02)00401-7](https://doi.org/10.1016/S0010-2180%2802%2900401-7)
  Used in: the Germano-like identity for the flame surface that sets `beta` (`efficiency = "dynamic"`).
- <a id="wang-2011"></a>G. Wang, M. Boileau and D. Veynante, Implementation of a dynamic thickened flame model for large eddy simulations of turbulent premixed combustion, *Combust. Flame* 158, 2199–2213 (2011). [doi:10.1016/j.combustflame.2011.04.008](https://doi.org/10.1016/j.combustflame.2011.04.008)
  Used in: the dynamic efficiency of the thickened flame, with the combustion filter width `F delta_L` and a global `beta` (`efficiency = "dynamic"`; `src/solver/solver_les.cpp`).
- <a id="volpiani-2016"></a>P. S. Volpiani, T. Schmitt and D. Veynante, A posteriori tests of a dynamic thickened flame model for large eddy simulations of turbulent premixed combustion, *Combust. Flame* 174, 166–178 (2016). [doi:10.1016/j.combustflame.2016.08.007](https://doi.org/10.1016/j.combustflame.2016.08.007)
  Used in: the dynamic efficiency as the default, and its a posteriori test against filtered DNS over several filter widths ([design/les.md](design/les.md), section 8.3).
- <a id="legier-2002"></a>J.-P. Légier, T. Poinsot, B. Varoquié, F. Lacas and D. Veynante, Large eddy simulation of a non-premixed turbulent burner using a dynamically thickened flame model, in *Advances in LES of Complex Flows*, Springer, 315–326 (2002). [doi:10.1007/978-94-017-1998-8_27](https://doi.org/10.1007/978-94-017-1998-8_27)
  Used in: thickening only where the flame sensor is on (dynamic thickening), and the reaction-rate sensor for non-premixed and partially premixed flames ([design/les.md](design/les.md), section 6.7).
- <a id="butler-orourke-1977"></a>T. D. Butler and P. J. O'Rourke, A numerical method for two dimensional unsteady reacting flows, *Proc. Combust. Inst.* 16, 1503–1515 (1977). [doi:10.1016/S0082-0784(77)80432-3](https://doi.org/10.1016/S0082-0784%2877%2980432-3)
  Used in: the thickening transformation `D -> F D`, `omega -> omega / F` that keeps the laminar flame speed.

## Wall modeling

- <a id="choi-moin-2012"></a>H. Choi and P. Moin, Grid-point requirements for large eddy simulation: Chapman's estimates revisited, *Phys. Fluids* 24, 011702 (2012). [doi:10.1063/1.3676783](https://doi.org/10.1063/1.3676783)
  Used in: the cost argument for wall-modeled LES ([Wall models](theory/wall_models.md)).
- <a id="larsson-2016"></a>J. Larsson, S. Kawai, J. Bodart and I. Bermejo-Moreno, Large eddy simulation with modeled wall-stress: recent progress and future directions, *Mech. Eng. Rev.* 3, 15-00418 (2016). [doi:10.1299/mer.15-00418](https://doi.org/10.1299/mer.15-00418)
- <a id="bose-park-2018"></a>S. T. Bose and G. I. Park, Wall-modeled large-eddy simulation for complex turbulent flows, *Annu. Rev. Fluid Mech.* 50, 535–561 (2018). [doi:10.1146/annurev-fluid-122316-045241](https://doi.org/10.1146/annurev-fluid-122316-045241)
  Used in (these two): the wall-stress coupling, in which the model's stress and heat flux replace the wall's viscous flux.
- <a id="kawai-larsson-2012"></a>S. Kawai and J. Larsson, Wall-modeling in large eddy simulation: Length scales, grid resolution, and accuracy, *Phys. Fluids* 24, 015105 (2012). [doi:10.1063/1.3678331](https://doi.org/10.1063/1.3678331)
  Used in: the exchange point a height `h` off the wall (the log-layer mismatch); the equilibrium ODE model (`model = "equilibrium"`; `src/physics/wall_model.h`).
- <a id="van-driest-1956"></a>E. R. van Driest, On turbulent flow near a wall, *J. Aeronaut. Sci.* 23, 1007–1011 (1956). [doi:10.2514/8.3713](https://doi.org/10.2514/8.3713)
  Used in: the damping of the wall models' mixing length (`A_plus`).
- <a id="griffin-2021"></a>K. P. Griffin, L. Fu and P. Moin, Velocity transformation for compressible wall-bounded turbulent flows with and without heat transfer, *Proc. Natl. Acad. Sci.* 118, e2111144118 (2021). [doi:10.1073/pnas.2111144118](https://doi.org/10.1073/pnas.2111144118)
- <a id="griffin-2023"></a>K. P. Griffin, L. Fu and P. Moin, Near-wall model for compressible turbulent boundary layers based on an inverse velocity transformation, *J. Fluid Mech.* 970, A36 (2023). [doi:10.1017/jfm.2023.627](https://doi.org/10.1017/jfm.2023.627)
  Used in (these two): the default wall model (`model = "gfm"`), the inverse of the 2021 transformation with the Reynolds analogy through the exchange point.
- <a id="zhang-2014"></a>Y.-S. Zhang, W.-T. Bi, F. Hussain and Z.-S. She, A generalized Reynolds analogy for compressible wall-bounded turbulent flows, *J. Fluid Mech.* 739, 392–420 (2014). [doi:10.1017/jfm.2013.620](https://doi.org/10.1017/jfm.2013.620)
  Used in: the temperature-velocity relation and heat flux of the `gfm` wall model (`s`).
- <a id="lee-moser-2015"></a>M. Lee and R. D. Moser, Direct numerical simulation of turbulent channel flow up to Re<sub>τ</sub> ≈ 5200, *J. Fluid Mech.* 774, 395–415 (2015). [doi:10.1017/jfm.2015.268](https://doi.org/10.1017/jfm.2015.268)
- <a id="trettel-larsson-2016"></a>A. Trettel and J. Larsson, Mean velocity scaling for compressible wall turbulence with heat transfer, *Phys. Fluids* 28, 026102 (2016). [doi:10.1063/1.4942022](https://doi.org/10.1063/1.4942022)
  Used in (these two): `examples/channel_wmles`, the wall-modeled channels at Re<sub>τ</sub> = 2000 and 5200 and the isothermal supersonic channels ([design notes](design/wall_model.md#10-results)).

## Boundary conditions

- <a id="sabelnikov-fureby-2013"></a>V. Sabelnikov and C. Fureby, LES combustion modeling for high Re flames using a multi-phase analogy, *Combust. Flame* 160, 83–96 (2013). [doi:10.1016/j.combustflame.2012.09.008](https://doi.org/10.1016/j.combustflame.2012.09.008)
  Used in: the partially stirred reactor (`[les.combustion] model = "pasr"`), its reacting fraction `kappa = tau_c / (tau_c + tau_mix)`.
- <a id="poinsot-lele-1992"></a>T. J. Poinsot and S. K. Lele, Boundary conditions for direct simulations of compressible viscous flows, *J. Comput. Phys.* 101, 104–129 (1992). [doi:10.1016/0021-9991(92)90046-2](https://doi.org/10.1016/0021-9991%2892%2990046-2)
  Used in: the LODI relations of the characteristic boundaries (`outlet_pressure` with `nscbc`, `inlet_state` with `nscbc`; `BoundaryData::characteristic_W` in `src/boundary/boundary.h`) and their viscous outflow conditions.
- <a id="rudy-strikwerda-1980"></a>D. H. Rudy and J. C. Strikwerda, A nonreflecting outflow boundary condition for subsonic Navier-Stokes calculations, *J. Comput. Phys.* 36, 55–70 (1980). [doi:10.1016/0021-9991(80)90174-6](https://doi.org/10.1016/0021-9991%2880%2990174-6)
  Used in: the pressure relaxation of `outlet_pressure` with `nscbc` and its default `sigma`.
- <a id="selle-nicoud-poinsot-2004"></a>L. Selle, F. Nicoud and T. Poinsot, Actual impedance of nonreflecting boundary conditions: implications for computation of resonators, *AIAA J.* 42(5), 958–964 (2004). [doi:10.2514/1.1883](https://doi.org/10.2514/1.1883)
  Used in: the reflection coefficient of the relaxed outlet, against which the acoustic-pulse test checks `outlet_pressure` with `nscbc`.
- <a id="yoo-2005"></a>C. S. Yoo, Y. Wang, A. Trouvé and H. G. Im, Characteristic boundary conditions for direct simulations of turbulent counterflow flames, *Combust. Theory Model.* 9(4), 617–646 (2005). [doi:10.1080/13647830500307378](https://doi.org/10.1080/13647830500307378)
  Used in: the transverse terms of the characteristic boundaries.
- <a id="yoo-im-2007"></a>C. S. Yoo and H. G. Im, Characteristic boundary conditions for simulations of compressible reacting flows with multi-dimensional, viscous and reaction effects, *Combust. Theory Model.* 11(2), 259–286 (2007). [doi:10.1080/13647830600898995](https://doi.org/10.1080/13647830600898995)
  Used in: the transverse terms and the treatment of multicomponent, reacting flows at characteristic boundaries.
- <a id="lodato-2008"></a>G. Lodato, P. Domingo and L. Vervisch, Three-dimensional boundary conditions for direct and large-eddy simulation of compressible viscous flows, *J. Comput. Phys.* 227, 5105–5143 (2008). [doi:10.1016/j.jcp.2008.01.038](https://doi.org/10.1016/j.jcp.2008.01.038)
  Used in: the relaxation of the transverse terms with `beta` equal to the Mach number (`beta`).
- <a id="marchal-2026"></a>T. Marchal, M. Ruello, H. Deniau and G. Daviller, Navier-Stokes characteristic boundary conditions for the Spectral Difference method on simplex elements (2026). [arXiv:2611.10839](https://arxiv.org/abs/2611.10839)
  Used in: inlets leaving the transverse terms out of the velocity (`beta = 0` by default for `inlet_state` with `nscbc`).
- <a id="granet-2010"></a>V. Granet, O. Vermorel, T. Leonard, L. Gicquel and T. Poinsot, Comparison of nonreflecting outlet boundary conditions for compressible solvers on unstructured grids, *AIAA J.* 48(10), 2348–2364 (2010). [doi:10.2514/1.J050391](https://doi.org/10.2514/1.J050391)
  Used in: the default `beta` and the vortex-outflow validation of `outlet_pressure` with `nscbc`.
- <a id="moghadam-2011"></a>M. Esmaily Moghadam, Y. Bazilevs, T.-Y. Hsia, I. E. Vignon-Clementel and A. L. Marsden, A comparison of outlet boundary treatments for prevention of backflow divergence with relevance to blood flow simulations, *Comput. Mech.* 48, 277–291 (2011). [doi:10.1007/s00466-011-0599-0](https://doi.org/10.1007/s00466-011-0599-0)
  Used in: the backflow stabilization tried, and not adopted, for `outlet_pressure` with `nscbc` (docs/design/nscbc.md).
- <a id="odier-2019"></a>N. Odier, M. Sanjosé, L. Gicquel, T. Poinsot, S. Moreau and F. Duchaine, A characteristic inlet boundary condition for compressible, turbulent, multispecies turbomachinery flows, *Comput. Fluids* 178, 41–55 (2019). [doi:10.1016/j.compfluid.2018.09.014](https://doi.org/10.1016/j.compfluid.2018.09.014)
  Used in: the relaxation of the stagnation pressure of `inlet_stagnation` with `nscbc` (docs/design/nscbc.md).
- <a id="bodony-2006"></a>D. J. Bodony, Analysis of sponge zones for computational fluid mechanics, *J. Comput. Phys.* 212, 681–702 (2006). [doi:10.1016/j.jcp.2005.07.014](https://doi.org/10.1016/j.jcp.2005.07.014)
  Used in: the sponge layers (`[[sponges]]`; `src/solver/solver_sponge.cpp`).
- <a id="mani-2012"></a>A. Mani, Analysis and optimization of numerical sponge layers as a nonreflective boundary treatment, *J. Comput. Phys.* 231, 704–716 (2012). [doi:10.1016/j.jcp.2011.10.017](https://doi.org/10.1016/j.jcp.2011.10.017)
  Used in: the sponge layers and the advice to ramp their strength.

## Inflow turbulence

- <a id="klein-2003"></a>M. Klein, A. Sadiki and J. Janicka, A digital filter based generation of inflow data for spatially developing direct numerical or large eddy simulations, *J. Comput. Phys.* 186(2), 652–665 (2003). [doi:10.1016/S0021-9991(03)00090-1](https://doi.org/10.1016/S0021-9991%2803%2900090-1)
  Used in: the digital filter of `[boundaries.turbulence]` (Gaussian kernels and their widths; `src/boundary/synthetic_inflow.cpp`).
- <a id="lund-1998"></a>T. S. Lund, X. Wu and K. D. Squires, Generation of turbulent inflow data for spatially-developing boundary layer simulations, *J. Comput. Phys.* 140(2), 233–258 (1998). [doi:10.1006/jcph.1998.5882](https://doi.org/10.1006/jcph.1998.5882)
  Used in: the Cholesky factor that gives the synthetic fluctuations their Reynolds stress; recycling-rescaling, weighed in [synthetic_inflow.md](design/synthetic_inflow.md).
- <a id="touber-sandham-2009"></a>E. Touber and N. D. Sandham, Large-eddy simulation of low-frequency unsteadiness in a turbulent shock-induced separation bubble, *Theor. Comput. Fluid Dyn.* 23(2), 79–107 (2009). [doi:10.1007/s00162-009-0103-z](https://doi.org/10.1007/s00162-009-0103-z)
  Used in: the digital filter in compressible simulations (design comparison).
- <a id="xie-castro-2008"></a>Z.-T. Xie and I. P. Castro, Efficient generation of inflow conditions for large eddy simulation of street-scale flows, *Flow Turbul. Combust.* 81(3), 449–470 (2008). [doi:10.1007/s10494-008-9151-5](https://doi.org/10.1007/s10494-008-9151-5)
  Used in: design comparison (the forward-stepwise, exponential time correlation that Mallard does not use).
- <a id="kempf-2005"></a>A. Kempf, M. Klein and J. Janicka, Efficient generation of initial- and inflow-conditions for transient turbulent flows in arbitrary geometries, *Flow Turbul. Combust.* 74(1), 67–84 (2005). [doi:10.1007/s10494-005-3140-8](https://doi.org/10.1007/s10494-005-3140-8)
  Used in: design comparison (digital filtering in arbitrary geometries).
- <a id="jarrin-2006"></a>N. Jarrin, S. Benhamadouche, D. Laurence and R. Prosser, A synthetic-eddy-method for generating inflow conditions for large-eddy simulations, *Int. J. Heat Fluid Flow* 27(4), 585–593 (2006). [doi:10.1016/j.ijheatfluidflow.2006.02.006](https://doi.org/10.1016/j.ijheatfluidflow.2006.02.006)
  Used in: design comparison (synthetic eddy method).
- <a id="poletto-2013"></a>R. Poletto, T. Craft and A. Revell, A new divergence free synthetic eddy method for the reproduction of inlet flow conditions for LES, *Flow Turbul. Combust.* 91(3), 519–539 (2013). [doi:10.1007/s10494-013-9488-2](https://doi.org/10.1007/s10494-013-9488-2)
  Used in: design comparison (divergence-free synthetic eddies).
- <a id="kim-castro-xie-2013"></a>Y. Kim, I. P. Castro and Z.-T. Xie, Divergence-free turbulence inflow conditions for large-eddy simulations with incompressible flow solvers, *Comput. Fluids* 84, 56–68 (2013). [doi:10.1016/j.compfluid.2013.06.001](https://doi.org/10.1016/j.compfluid.2013.06.001)
  Used in: design comparison (the dilatation of digital-filter fields and its pressure fluctuations).
- <a id="guezennec-poinsot-2009"></a>N. Guézennec and T. Poinsot, Acoustically nonreflecting and reflecting boundary conditions for vorticity injection in compressible solvers, *AIAA J.* 47(7), 1709–1722 (2009). [doi:10.2514/1.41749](https://doi.org/10.2514/1.41749)
  Used in: the incoming wave of an inlet whose target varies in time, `-rho c du_n,t/dt` (`CharacteristicStateFunctor` in `src/numerics/characteristic.h`).
- <a id="keating-2004"></a>A. Keating, U. Piomelli, E. Balaras and H.-J. Kaltenbach, A priori and a posteriori tests of inflow conditions for large-eddy simulation, *Phys. Fluids* 16(12), 4696–4712 (2004). [doi:10.1063/1.1811672](https://doi.org/10.1063/1.1811672)
  Used in: the development length of synthetic inflow in a channel, against which the channel validation compares.
- <a id="wu-2017"></a>X. Wu, Inflow turbulence generation methods, *Annu. Rev. Fluid Mech.* 49, 23–49 (2017). [doi:10.1146/annurev-fluid-010816-060322](https://doi.org/10.1146/annurev-fluid-010816-060322)
  Used in: the comparison of inflow methods in [synthetic_inflow.md](design/synthetic_inflow.md); precursor simulations, in [precursor inflow](theory/les.md#precursor-inflow) and [precursor_inflow.md](design/precursor_inflow.md).
- <a id="comte-bellot-corrsin-1966"></a>G. Comte-Bellot and S. Corrsin, The use of a contraction to improve the isotropy of grid-generated turbulence, *J. Fluid Mech.* 25(4), 657–682 (1966). [doi:10.1017/S0022112066000338](https://doi.org/10.1017/S0022112066000338)
  Used in: the decay exponent of grid turbulence, against which the duct validation compares.
- <a id="batchelor-townsend-1948"></a>G. K. Batchelor and A. A. Townsend, Decay of turbulence in the final period, *Proc. R. Soc. Lond. A* 194(1039), 527–543 (1948). [doi:10.1098/rspa.1948.0095](https://doi.org/10.1098/rspa.1948.0095)
  Used in: the final-period decay exponent, the low-Reynolds-number bound of the duct validation.

- <a id="kraichnan-1970"></a>R. H. Kraichnan, Diffusion by a random velocity field, *Phys. Fluids* 13(1), 22–31 (1970). [doi:10.1063/1.1692799](https://doi.org/10.1063/1.1692799)
  Used in: synthetic turbulence of initial states (`[initialize.turbulence]`; `src/solver/synthetic_turbulence.cpp`): a sum of Fourier modes, each normal to its wavevector, so divergence-free at every point.
- <a id="bailly-juve-1999"></a>C. Bailly and D. Juvé, A stochastic approach to compute subsonic noise using linearized Euler's equations, AIAA Paper 99-1872, 5th AIAA/CEAS Aeroacoustics Conference (1999). [doi:10.2514/6.1999-1872](https://doi.org/10.2514/6.1999-1872)
  Used in: the von Kármán-Pao spectrum of synthetic turbulence (`spectrum = "von_karman_pao"`) and its dissipation range.
- <a id="pope-2000"></a>S. B. Pope, *Turbulent Flows*, Cambridge University Press (2000).
  Used in: the integral length scale of synthetic turbulence (`length_scale`), from the energy spectrum (§6.5); the Langevin subgrid velocity of `subgrid_dispersion` (§12.3) and its constant C<sub>k</sub> = 0.094 (§13.4).

## Time integration and time step

- <a id="shu-osher-1988"></a>C.-W. Shu and S. Osher, Efficient implementation of essentially non-oscillatory shock-capturing schemes, *J. Comput. Phys.* 77, 439–471 (1988). [doi:10.1016/0021-9991(88)90177-5](https://doi.org/10.1016/0021-9991%2888%2990177-5)
- <a id="gottlieb-shu-1998"></a>S. Gottlieb and C.-W. Shu, Total variation diminishing Runge–Kutta schemes, *Math. Comp.* 67, 73–85 (1998). [doi:10.1090/S0025-5718-98-00913-2](https://doi.org/10.1090/S0025-5718-98-00913-2)
  Used in: `time_integrator = "SSPRK3"` (the default; `src/numerics/time_integrator.cpp`).
- <a id="kutta-1901"></a>W. Kutta, Beitrag zur näherungsweisen Integration totaler Differentialgleichungen, *Z. Math. Phys.* 46, 435–453 (1901).
  Used in: `time_integrator = "RK4"`, the classical fourth-order Runge–Kutta method.
- <a id="kraaijevanger-1991"></a>J. F. B. M. Kraaijevanger, Contractivity of Runge–Kutta methods, *BIT* 31, 482–528 (1991). [doi:10.1007/BF01933264](https://doi.org/10.1007/BF01933264)
- <a id="spiteri-ruuth-2002"></a>R. J. Spiteri and S. J. Ruuth, A new class of optimal high-order strong-stability-preserving time discretization methods, *SIAM J. Numer. Anal.* 40, 469–491 (2002). [doi:10.1137/S0036142901389025](https://doi.org/10.1137/S0036142901389025)
  Used in: `time_integrator = "SSPRK54"`, the five-stage fourth-order SSP method (SSP coefficient 1.508), from Spiteri and Ruuth's Shu–Osher form, re-solved to 50 digits.
- <a id="ketcheson-2008"></a>D. I. Ketcheson, Highly efficient strong stability-preserving Runge–Kutta methods with low-storage implementations, *SIAM J. Sci. Comput.* 30, 2113–2136 (2008). [doi:10.1137/07070485X](https://doi.org/10.1137/07070485X)
- <a id="ketcheson-2010"></a>D. I. Ketcheson, Runge–Kutta methods with minimum storage implementations, *J. Comput. Phys.* 229, 1763–1773 (2010). [doi:10.1016/j.jcp.2009.11.006](https://doi.org/10.1016/j.jcp.2009.11.006)
  Used in: the 3S* low-storage form of `SSPRK54` and `RDPK3Sp35` (`LowStorage3S` in `src/numerics/time_integrator.cpp`), here written for the deviations from U<sup>n</sup>.
- <a id="carpenter-kennedy-1994"></a>M. H. Carpenter and C. A. Kennedy, Fourth-order 2N-storage Runge–Kutta schemes, NASA TM-109112 (1994). [NTRS 19940028444](https://ntrs.nasa.gov/citations/19940028444)
  Used in: `time_integrator = "CK45"` (solution 3, five stages, fourth order).
- <a id="ranocha-2022"></a>H. Ranocha, L. Dalcin, M. Parsani and D. I. Ketcheson, Optimized Runge–Kutta methods with automatic step size control for compressible computational fluid dynamics, *Commun. Appl. Math. Comput.* 4, 1191–1228 (2022). [doi:10.1007/s42967-021-00159-w](https://doi.org/10.1007/s42967-021-00159-w)
  Used in: `time_integrator = "RDPK3Sp35"` and `[numerics.error_control]`, its PID controller and default coefficients (`src/numerics/step_control.cpp`).
- <a id="kennedy-carpenter-lewis-2000"></a>C. A. Kennedy, M. H. Carpenter and R. M. Lewis, Low-storage, explicit Runge–Kutta schemes for the compressible Navier–Stokes equations, *Appl. Numer. Math.* 35, 177–219 (2000). [doi:10.1016/S0168-9274(99)00141-5](https://doi.org/10.1016/S0168-9274%2899%2900141-5)
- <a id="soderlind-wang-2006"></a>G. Söderlind and L. Wang, Adaptive time-stepping and computational stability, *J. Comput. Appl. Math.* 185, 225–243 (2006). [doi:10.1016/j.cam.2005.03.008](https://doi.org/10.1016/j.cam.2005.03.008)
  Used in: the step-ratio limiter `1 + atan(x - 1)` of the error controller.
- <a id="ranocha-2020"></a>H. Ranocha, M. Sayyari, L. Dalcin, M. Parsani and D. I. Ketcheson, Relaxation Runge–Kutta methods: fully discrete explicit entropy-stable schemes for the compressible Euler and Navier–Stokes equations, *SIAM J. Sci. Comput.* 42, A612–A638 (2020). [doi:10.1137/19M1263480](https://doi.org/10.1137/19M1263480)
  Not implemented yet: relaxation needs an entropy-stable spatial discretization (#288) to make the step entropy-conservative or -dissipative ([time integration](theory/time_integration.md#runge-kutta-methods)).
- <a id="blazek-2015"></a>J. Blazek, *Computational Fluid Dynamics: Principles and Applications*, 3rd ed., Butterworth-Heinemann (2015). [doi:10.1016/C2013-0-19038-1](https://doi.org/10.1016/C2013-0-19038-1)
  Used in: the local time step from convective and viscous spectral radii (`Solver::calc_dt_cfl1`), and the characteristic far-field condition (`type = "farfield"`), which takes the outgoing Riemann invariant from the interior and the incoming one from the free stream.

## Quadrature and geometry

- <a id="dunavant-1985"></a>D. A. Dunavant, High degree efficient symmetrical Gaussian quadrature rules for the triangle, *Int. J. Numer. Methods Eng.* 21, 1129–1148 (1985). [doi:10.1002/nme.1620210612](https://doi.org/10.1002/nme.1620210612)
  Used in: cell averages of analytical initial conditions, TENO-E integrals in 2D, and face quadrature on triangular faces in 3D (`src/numerics/quadrature.cpp`).
- <a id="duffy-1982"></a>M. G. Duffy, Quadrature over a pyramid or cube of integrands with a singularity at a vertex, *SIAM J. Numer. Anal.* 19, 1260–1262 (1982). [doi:10.1137/0719090](https://doi.org/10.1137/0719090)
- <a id="stroud-1971"></a>A. H. Stroud, *Approximate Calculation of Multiple Integrals*, Prentice-Hall (1971).
  Used in: collapsed (conical product) Gauss rules on triangles and tetrahedra, for TENO-E moments and 3D analytical initial conditions (`src/numerics/teno.cpp`, `src/solver/solver_initialize.cpp`). Gauss–Legendre rules integrate the faces.
- <a id="kuhn-1960"></a>H. W. Kuhn, Some combinatorial lemmas in topology, *IBM J. Res. Dev.* 4, 518–524 (1960). [doi:10.1147/rd.45.0518](https://doi.org/10.1147/rd.45.0518)
  Used in: `type = "cartesian_tet"`, six tetrahedra per block of a generated box.
- <a id="baerentzen-aanaes-2005"></a>J. A. Bærentzen and H. Aanæs, Signed distance computation using the angle weighted pseudonormal, *IEEE Trans. Vis. Comput. Graph.* 11, 243–253 (2005). [doi:10.1109/TVCG.2005.49](https://doi.org/10.1109/TVCG.2005.49)
  Used in: the sign of the distance to the closed surfaces of regions from STL and OBJ files (`src/common/geometry.h`).
- <a id="ericson-2005"></a>C. Ericson, *Real-Time Collision Detection*, Morgan Kaufmann (2005).
  Used in: the closest point on a triangle (§5.1.5) and the bounding volume hierarchy of regions from STL and OBJ files.

## Parallelism, meshes and software

- <a id="skilling-2004"></a>J. Skilling, Programming the Hilbert curve, *AIP Conf. Proc.* 707, 381–387 (2004). [doi:10.1063/1.1751381](https://doi.org/10.1063/1.1751381)
  Used in: `partitioner = "hilbert"` (`src/parallel/partition.cpp`).
- <a id="deveci-2016"></a>M. Deveci, S. Rajamanickam, K. D. Devine and Ü. V. Çatalyürek, Multi-jagged: A scalable parallel spatial partitioning algorithm, *IEEE Trans. Parallel Distrib. Syst.* 27, 803–817 (2016). [doi:10.1109/TPDS.2015.2412545](https://doi.org/10.1109/TPDS.2015.2412545)
  Used in: `partitioner = "multijagged"` (`src/parallel/partition.cpp`).
- <a id="sanders-seemaier-2023"></a>P. Sanders and D. Seemaier, Distributed deep multilevel graph partitioning, in *Euro-Par 2023: Parallel Processing*, Lecture Notes in Computer Science, Springer, 443–457 (2023). [doi:10.1007/978-3-031-39698-4_30](https://doi.org/10.1007/978-3-031-39698-4_30)
  Used in: `partitioner = "graph"` through dKaMinPar ([KaMinPar](https://github.com/KaHIP/KaMinPar); `Mallard_ENABLE_KAMINPAR`).
- <a id="trott-2022"></a>C. R. Trott et al., Kokkos 3: Programming model extensions for the exascale era, *IEEE Trans. Parallel Distrib. Syst.* 33, 805–817 (2022). [doi:10.1109/TPDS.2021.3097283](https://doi.org/10.1109/TPDS.2021.3097283)
  Used in: all of Mallard's kernels and data ([Kokkos](https://github.com/kokkos/kokkos)).
- <a id="geuzaine-remacle-2009"></a>C. Geuzaine and J.-F. Remacle, Gmsh: A 3-D finite element mesh generator with built-in pre- and post-processing facilities, *Int. J. Numer. Methods Eng.* 79, 1309–1331 (2009). [doi:10.1002/nme.2579](https://doi.org/10.1002/nme.2579)
  Used in: the Gmsh 2.2 and 4.1 mesh reader, and the meshes of `tools/mesh/make_cylinder_mesh.py`, `examples/mallard/make_mallard_mesh.py` and `examples/sphere_re300/make_sphere_re300_mesh.py`.
- [toml11](https://github.com/ToruNiina/toml11) reads the input file. [exprtk](https://www.partow.net/programming/exprtk/) (A. Partow, MIT License): kexpr, Mallard's expression language, follows its syntax, operator semantics and numerics (literal conversion, integer powers), so that its values match exprtk's bitwise.

## Chemistry and multicomponent flow

- <a id="kee-coltrin-glarborg-2003"></a>R. J. Kee, M. E. Coltrin and P. Glarborg, *Chemically Reacting Flow: Theory and Practice*, Wiley (2003). [doi:10.1002/0471461296](https://doi.org/10.1002/0471461296)
  Used in: the thermally perfect mixture (NASA polynomials), rates of progress and equilibrium constants, the mixture-averaged transport model with its correction velocity (`[chemistry]`, `src/chemistry`).
- <a id="cantera"></a>D. G. Goodwin, R. L. Speth, H. K. Moffat and B. W. Weber, *Cantera: An object-oriented software toolkit for chemical kinetics, thermodynamics, and transport processes*, https://www.cantera.org. [doi:10.5281/zenodo.742000](https://doi.org/10.5281/zenodo.742000)
  Used in: the mechanism file format (YAML) Mallard reads, the transport-property fits ported from Cantera, and the reference data of the chemistry tests and validation (generated by scripts in `tools/`; Mallard does not link Cantera).
- <a id="chapman-cowling-1970"></a>S. Chapman and T. G. Cowling, *The Mathematical Theory of Non-Uniform Gases*, 3rd ed., Cambridge University Press (1970).
- <a id="zirwes-kronenburg-2025"></a>T. Zirwes and A. Kronenburg, Assessment of approximate Soret diffusion models for hydrogen and ammonia combustion, *Flow Turbul. Combust.* 115, 1631–1650 (2025). [doi:10.1007/s10494-025-00680-5](https://doi.org/10.1007/s10494-025-00680-5)
- <a id="monchick-mason-1961"></a>L. Monchick and E. A. Mason, Transport properties of polar gases, *J. Chem. Phys.* 35, 1676–1697 (1961). [doi:10.1063/1.1732130](https://doi.org/10.1063/1.1732130)
  Used in (these three): the mixture-averaged thermal diffusion coefficients of `physics.soret` (Cantera's model, with its fits of the collision integral C*).
- <a id="dixon-lewis-1968"></a>G. Dixon-Lewis, Flame structure and flame reaction kinetics II. Transport phenomena in multicomponent systems, *Proc. R. Soc. Lond. A* 307, 111–135 (1968). [doi:10.1098/rspa.1968.0178](https://doi.org/10.1098/rspa.1968.0178)
- <a id="ern-giovangigli-1994"></a>A. Ern and V. Giovangigli, *Multicomponent Transport Algorithms*, Lecture Notes in Physics Monographs m24, Springer (1994). [doi:10.1007/978-3-540-48650-3](https://doi.org/10.1007/978-3-540-48650-3)
- <a id="ern-giovangigli-1998"></a>A. Ern and V. Giovangigli, Thermal diffusion effects in hydrogen-air and methane-air flames, *Combust. Theory Model.* 2, 349–372 (1998). [doi:10.1088/1364-7830/2/4/001](https://doi.org/10.1088/1364-7830/2/4/001)
  Used in (these three): the assessment of full multicomponent transport (Cantera's L-matrix model) in `docs/design/chemistry.md`.
- <a id="gilbert-luther-troe-1983"></a>R. G. Gilbert, K. Luther and J. Troe, Theory of thermal unimolecular reactions in the fall-off range. II. Weak collision rate constants, *Ber. Bunsenges. Phys. Chem.* 87, 169–177 (1983). [doi:10.1002/bbpc.19830870218](https://doi.org/10.1002/bbpc.19830870218)
  Used in: Troe falloff reactions.
- <a id="stewart-larson-golden-1989"></a>P. H. Stewart, C. W. Larson and D. M. Golden, Pressure and temperature dependence of reactions proceeding via a bound complex. 2. Application to 2CH3 → C2H5 + H, *Combust. Flame* 75, 25–31 (1989). [doi:10.1016/0010-2180(89)90084-9](https://doi.org/10.1016/0010-2180%2889%2990084-9)
  Used in: SRI falloff reactions.
- <a id="hairer-wanner-1996"></a>E. Hairer and G. Wanner, *Solving Ordinary Differential Equations II: Stiff and Differential-Algebraic Problems*, 2nd ed., Springer (1996). [doi:10.1007/978-3-642-05221-7](https://doi.org/10.1007/978-3-642-05221-7)
  Used in: the RODAS Rosenbrock integrator of the chemistry source and `mallard reactor`.
- <a id="shampine-reichelt-1997"></a>L. F. Shampine and M. W. Reichelt, The MATLAB ODE suite, *SIAM J. Sci. Comput.* 18, 1–22 (1997). [doi:10.1137/S1064827594276424](https://doi.org/10.1137/S1064827594276424)
- <a id="hindmarsh-2005"></a>A. C. Hindmarsh, P. N. Brown, K. E. Grant, S. L. Lee, R. Serban, D. E. Shumaker and C. S. Woodward, SUNDIALS: Suite of nonlinear and differential/algebraic equation solvers, *ACM Trans. Math. Softw.* 31, 363–396 (2005). [doi:10.1145/1089014.1089020](https://doi.org/10.1145/1089014.1089020)
  Used in (these two): the variable-order BDF integrator of the chemistry, `[chemistry] integrator = "bdf"` (its backward-difference form and step changes from Shampine and Reichelt; CVODE's Newton iteration, Jacobian reuse and failure handling; `src/chemistry/bdf.h`).
- <a id="strang-1968"></a>G. Strang, On the construction and comparison of difference schemes, *SIAM J. Numer. Anal.* 5, 506–517 (1968). [doi:10.1137/0705041](https://doi.org/10.1137/0705041)
  Used in: the Strang splitting of chemistry around the flow step.
- <a id="wu-ma-ihme-2019"></a>H. Wu, P. C. Ma and M. Ihme, Efficient time-stepping techniques for simulating turbulent reactive flows with stiff chemistry, *Comput. Phys. Commun.* 243, 81–96 (2019). [doi:10.1016/j.cpc.2019.04.016](https://doi.org/10.1016/j.cpc.2019.04.016)
  Used in: SIMPLER balanced splitting of chemistry and transport (`[chemistry] coupling = "simpler"`).
- <a id="larrouturou-1991"></a>B. Larrouturou, How to preserve the mass fractions positivity when computing compressible multi-component flows, *J. Comput. Phys.* 95, 59–84 (1991). [doi:10.1016/0021-9991(91)90253-H](https://doi.org/10.1016/0021-9991%2891%2990253-H)
  Used in: the species fluxes (mass-flux upwinding of the reconstructed mass fractions).
- <a id="abgrall-karni-2001"></a>R. Abgrall and S. Karni, Computations of compressible multifluids, *J. Comput. Phys.* 169, 594–623 (2001). [doi:10.1006/jcph.2000.6685](https://doi.org/10.1006/jcph.2000.6685)
- <a id="billet-abgrall-2003"></a>G. Billet and R. Abgrall, An adaptive shock-capturing algorithm for solving unsteady reactive flows, *Comput. Fluids* 32, 1473–1495 (2003). [doi:10.1016/S0045-7930(03)00004-5](https://doi.org/10.1016/S0045-7930%2803%2900004-5)
- <a id="ma-lv-ihme-2017"></a>P. C. Ma, Y. Lv and M. Ihme, An entropy-stable hybrid scheme for simulations of transcritical real-fluid flows, *J. Comput. Phys.* 340, 330–357 (2017). [doi:10.1016/j.jcp.2017.03.022](https://doi.org/10.1016/j.jcp.2017.03.022)
  Used in (these three): the double-flux option for oscillation-free material and temperature interfaces.
- <a id="barlow-2001"></a>R. S. Barlow, A. N. Karpetis, J. H. Frank and J.-Y. Chen, Scalar profiles and NO formation in laminar opposed-flow partially premixed methane/air flames, *Combust. Flame* 127, 2102–2118 (2001). [doi:10.1016/S0010-2180(01)00313-3](https://doi.org/10.1016/S0010-2180%2801%2900313-3)
- <a id="grosshandler-1993"></a>W. L. Grosshandler, RADCAL: a narrow-band model for radiation calculations in a combustion environment, NIST Technical Note 1402 (1993). [doi:10.6028/NIST.TN.1402](https://doi.org/10.6028/NIST.TN.1402)
  Used in (these two): the optically thin radiation model of the TNF workshop, `[radiation]` (the Planck-mean absorption coefficients of H2O, CO2, CO and CH4 fitted to RADCAL; `src/chemistry/radiation.h`).
- <a id="pierce-moin-2004"></a>C. D. Pierce and P. Moin, Progress-variable approach for large-eddy simulation of non-premixed turbulent combustion, *J. Fluid Mech.* 504, 73–97 (2004). [doi:10.1017/S0022112004008213](https://doi.org/10.1017/S0022112004008213)
- <a id="ihme-pitsch-2008"></a>M. Ihme and H. Pitsch, Prediction of extinction and reignition in nonpremixed turbulent flames using a flamelet/progress variable model. 1. A priori study and presumed PDF closure, *Combust. Flame* 155, 70–89 (2008). [doi:10.1016/j.combustflame.2008.04.001](https://doi.org/10.1016/j.combustflame.2008.04.001)
  Used in (these two): the flamelet/progress variable model, `physics.gas = "flamelet"` with `fpv` tables (`src/physics/flamelet.h`).
- <a id="gicquel-2000"></a>O. Gicquel, N. Darabiha and D. Thévenin, Laminar premixed hydrogen/air counterflow flame simulations using flame prolongation of ILDM with differential diffusion, *Proc. Combust. Inst.* 28, 1901–1908 (2000). [doi:10.1016/S0082-0784(00)80594-9](https://doi.org/10.1016/S0082-0784%2800%2980594-9)
  Used in: `fpi` tables of premixed flames for the flamelet gas.
- <a id="saghafian-2015"></a>A. Saghafian, V. E. Terrapon and H. Pitsch, An efficient flamelet-based combustion model for compressible flows, *Combust. Flame* 162, 652–667 (2015). [doi:10.1016/j.combustflame.2014.08.007](https://doi.org/10.1016/j.combustflame.2014.08.007)
  Used in: the compressible thermodynamics of flamelet tables (`saghafian2015`): $\gamma$ linear in $T$ about the tabulated state, and $T$ from the internal energy in closed form.
- <a id="pierce-moin-1998"></a>C. D. Pierce and P. Moin, A dynamic model for subgrid-scale variance and dissipation rate of a conserved scalar, *Phys. Fluids* 10, 3041–3044 (1998). [doi:10.1063/1.869832](https://doi.org/10.1063/1.869832)
  Used in: the algebraic subgrid variance of the mixture fraction of the flamelet gas (`physics.variance = "algebraic"`).
- <a id="kaul-2013"></a>C. M. Kaul, V. Raman, E. Knudsen, E. S. Richardson and J. H. Chen, Large eddy simulation of a lifted ethylene flame using a dynamic nonequilibrium model for subfilter scalar variance and dissipation rate, *Proc. Combust. Inst.* 34, 1289–1297 (2013). [doi:10.1016/j.proci.2012.06.079](https://doi.org/10.1016/j.proci.2012.06.079)
  Used in: the transported second moment of the mixture fraction (`physics.variance = "transported"`).
- <a id="ffcm2-2023"></a>Y. Zhang, W. Dong, L. A. Vandewalle, R. Xu, G. P. Smith and H. Wang, *Foundational Fuel Chemistry Model Version 2.0 (FFCM-2)*, https://web.stanford.edu/group/haiwanglab/FFCM2/ (2023).
  Used in: `mechanisms/ffcm2.yaml` and `mechanisms/ffcm2_9999K.yaml`, the recommended C0-C4 mechanism.
- <a id="franzelli-2012"></a>B. Franzelli, E. Riber, L. Y. M. Gicquel and T. Poinsot, Large Eddy Simulation of combustion instabilities in a lean partially premixed swirled flame, *Combust. Flame* 159, 621–637 (2012). [doi:10.1016/j.combustflame.2011.08.004](https://doi.org/10.1016/j.combustflame.2011.08.004)
  Used in: `mechanisms/ch4_bfer.yaml`, the two-step mechanism 2S-CH4-BFER (lean branch) of `examples/flame_vortex_quenching`.

## Lagrangian particles

- <a id="stokes-1851"></a>G. G. Stokes, On the effect of the internal friction of fluids on the motion of pendulums, *Trans. Camb. Phil. Soc.* 9, 8–106 (1851).
  Used in: `drag = "stokes"` of solid particles, the drag of a sphere in creeping flow.
- <a id="schiller-naumann-1933"></a>L. Schiller and A. Naumann, Über die grundlegenden Berechnungen bei der Schwerkraftaufbereitung, *Z. Ver. Dtsch. Ing.* 77, 318–320 (1933).
  Used in: `drag = "schiller_naumann"` of solid particles (`src/particles/particle_forces.h`), with [Clift, Grace & Weber (1978)](#clift-grace-weber-1978) for its range and accuracy.
- <a id="singh-2022"></a>N. Singh, M. Kroells, C. Li, E. Ching, M. Ihme, C. J. Hogan and T. E. Schwartzentruber, General drag coefficient for flow over spherical particles, *AIAA J.* 60, 587–597 (2022). [doi:10.2514/1.J060648](https://doi.org/10.2514/1.J060648), [arXiv:2012.04813](https://arxiv.org/abs/2012.04813)
  Used in: `drag = "singh"` of solid particles (`src/particles/particle_forces.h`, Appendix C).
- <a id="abraham-1970"></a>F. F. Abraham, Functional dependence of drag coefficient of a sphere on Reynolds number, *Phys. Fluids* 13, 2194–2195 (1970). [doi:10.1063/1.1693218](https://doi.org/10.1063/1.1693218)
  Used in: the continuum drag of `drag = "singh"`, $C_D = (24/\delta_0^2)(1 + \delta_0/Re_p^{1/2})^2$ with $\delta_0 = 9.4$.
- <a id="davies-1945"></a>C. N. Davies, Definitive equations for the fluid resistance of spheres, *Proc. Phys. Soc.* 57, 259–270 (1945). [doi:10.1088/0959-5309/57/4/301](https://doi.org/10.1088/0959-5309/57/4/301)
  Used in: the constants of the slip correction of `drag = "singh"` ($A_1 = 2.514$, $A_2 = 0.8$, $A_3 = 0.55$ for $Kn = \lambda/d$).
- <a id="tenneti-garg-subramaniam-2011"></a>S. Tenneti, R. Garg and S. Subramaniam, Drag law for monodisperse gas–solid systems using particle-resolved direct numerical simulation of flow past fixed assemblies of spheres, *Int. J. Multiphase Flow* 37, 1072–1092 (2011). [doi:10.1016/j.ijmultiphaseflow.2011.05.010](https://doi.org/10.1016/j.ijmultiphaseflow.2011.05.010)
  Used in: `drag = "tenneti"` of solid particles (`particles::tenneti_drag_factor`, Eq. 43), less its mean pressure gradient's part.
- <a id="gidaspow-1994"></a>D. Gidaspow, *Multiphase Flow and Fluidization: Continuum and Kinetic Theory Descriptions*, Academic Press, Boston (1994).
  Used in: `drag = "gidaspow"` of solid particles (`particles::gidaspow_drag_factor`): Ergun's drag below a gas fraction of 0.8, Wen and Yu's above.
- <a id="ergun-1952"></a>S. Ergun, Fluid flow through packed columns, *Chem. Eng. Prog.* 48, 89–94 (1952).
  Used in: the dense branch of `drag = "gidaspow"`.
- <a id="wen-yu-1966"></a>C. Y. Wen and Y. H. Yu, Mechanics of fluidization, *Chem. Eng. Prog. Symp. Ser.* 62, 100–111 (1966).
  Used in: the dilute branch of `drag = "gidaspow"`.
- <a id="khalloufi-capecelatro-2023"></a>M. Khalloufi and J. Capecelatro, Drag force of compressible flows past random arrays of spheres, *Int. J. Multiphase Flow* 165, 104496 (2023). [doi:10.1016/j.ijmultiphaseflow.2023.104496](https://doi.org/10.1016/j.ijmultiphaseflow.2023.104496), [arXiv:2208.09965](https://arxiv.org/abs/2208.09965)
  Used in: `drag = "khalloufi_capecelatro"` of solid particles (Eqs. 3.2–3.4): Singh et al.'s drag in a suspension, at an effective Mach number.
- <a id="sangani-zhang-prosperetti-1991"></a>A. S. Sangani, D. Z. Zhang and A. Prosperetti, The added mass, Basset, and viscous drag coefficients in nondilute bubbly liquids undergoing small-amplitude oscillatory motion, *Phys. Fluids A* 3, 2955–2970 (1991). [doi:10.1063/1.857838](https://doi.org/10.1063/1.857838)
  Used in: the volume-fraction factor $(1 + 2\phi)/(1 - \phi)^2$ of `drag = "khalloufi_capecelatro"`.
- <a id="snider-2001"></a>D. M. Snider, An incompressible three-dimensional multiphase particle-in-cell model for dense particle flows, *J. Comput. Phys.* 170, 523–549 (2001). [doi:10.1006/jcph.2001.6747](https://doi.org/10.1006/jcph.2001.6747)
  Used in: the granular stress of `coupling = "four-way"` (`particles::GranularStress`).
- <a id="harris-crighton-1994"></a>S. E. Harris and D. G. Crighton, Solitons, solitary waves, and voidage disturbances in gas-fluidized beds, *J. Fluid Mech.* 266, 243–276 (1994). [doi:10.1017/S0022112094000996](https://doi.org/10.1017/S0022112094000996)
  Used in: the form of the granular stress of `coupling = "four-way"`.
- <a id="andrews-orourke-1996"></a>M. J. Andrews and P. J. O'Rourke, The multiphase particle-in-cell (MP-PIC) method for dense particulate flows, *Int. J. Multiphase Flow* 22, 379–402 (1996). [doi:10.1016/0301-9322(95)00072-0](https://doi.org/10.1016/0301-9322(95)00072-0)
  Used in: the particle-phase stress of `coupling = "four-way"`.
- <a id="gunn-1978"></a>D. J. Gunn, Transfer of heat or mass to particles in fixed and fluidised beds, *Int. J. Heat Mass Transfer* 21, 467–476 (1978). [doi:10.1016/0017-9310(78)90080-7](https://doi.org/10.1016/0017-9310(78)90080-7)
  Used in: `nusselt = "gunn"` of heated solid particles (`particles::gunn_nusselt`).
- <a id="maxey-riley-1983"></a>M. R. Maxey and J. J. Riley, Equation of motion for a small rigid sphere in a nonuniform flow, *Phys. Fluids* 26, 883–889 (1983). [doi:10.1063/1.864230](https://doi.org/10.1063/1.864230)
  Used in: the equation of motion of solid particles, and its `"pressure_gradient"` and `"added_mass"` forces.
- <a id="auton-1988"></a>T. R. Auton, J. C. R. Hunt and M. Prud'homme, The force exerted on a body in inviscid unsteady non-uniform rotational flow, *J. Fluid Mech.* 197, 241–257 (1988). [doi:10.1017/S0022112088003246](https://doi.org/10.1017/S0022112088003246)
  Used in: the added-mass coefficient $C_A = 1/2$ of the `"added_mass"` force in nonuniform flow.
- <a id="saffman-1968"></a>P. G. Saffman, The lift on a small sphere in a slow shear flow — Corrigendum, *J. Fluid Mech.* 31, 624 (1968). [doi:10.1017/S0022112068999990](https://doi.org/10.1017/S0022112068999990)
  Used in: the coefficient 1.615 of the `"saffman_lift"` force.
- <a id="saffman-1965"></a>P. G. Saffman, The lift on a small sphere in a slow shear flow, *J. Fluid Mech.* 22, 385–400 (1965). [doi:10.1017/S0022112065000824](https://doi.org/10.1017/S0022112065000824)
  Used in: the `"saffman_lift"` force of solid particles.
- <a id="boussinesq-1885"></a>J. Boussinesq, Sur la résistance qu'oppose un liquide indéfini en repos, sans pesanteur, au mouvement varié d'une sphère solide qu'il mouille sur toute sa surface, quand les vitesses restent bien continues et assez faibles pour que leurs carrés et produits soient négligeables, *C. R. Acad. Sci. Paris* 100, 935–937 (1885).
- <a id="basset-1888"></a>A. B. Basset, *A Treatise on Hydrodynamics*, vol. 2, ch. 22, Deighton, Bell and Co., Cambridge (1888).
  Used in (these two): the `"basset_history"` force of solid particles (`particles::Solid::history_integral`, `src/particles/particle_forces.h`).
- <a id="beylkin-monzon-2010"></a>G. Beylkin and L. Monzón, Approximation by exponential sums revisited, *Appl. Comput. Harmon. Anal.* 28, 131–149 (2010). [doi:10.1016/j.acha.2009.08.011](https://doi.org/10.1016/j.acha.2009.08.011)
  Used in: the sum of exponentials that approximates the Basset kernel $1/\sqrt{t}$ (`particles::basset_exponentials`), from the trapezoidal rule on its integral representation.
- <a id="van-hinsberg-2011"></a>M. A. T. van Hinsberg, J. H. M. ten Thije Boonkkamp and H. J. H. Clercx, An efficient, second order method for the approximation of the Basset history force, *J. Comput. Phys.* 230, 1465–1478 (2011). [doi:10.1016/j.jcp.2010.11.014](https://doi.org/10.1016/j.jcp.2010.11.014)
  Used in: the history force's tail as exponentials advanced recursively in time, which Mallard extends down to the step (its rates and the slip linear over each step: [numerics](numerics/particles.md#integration-in-time)).
- <a id="mei-adrian-1992"></a>R. Mei and R. J. Adrian, Flow past a sphere with an oscillation in the free-stream velocity and unsteady drag at finite Reynolds number, *J. Fluid Mech.* 237, 323–341 (1992). [doi:10.1017/S0022112092003434](https://doi.org/10.1017/S0022112092003434)
  Used in: the range of the Basset kernel, whose memory decays faster at finite $Re_p$.
- <a id="talbot-1980"></a>L. Talbot, R. K. Cheng, R. W. Schefer and D. R. Willis, Thermophoresis of particles in a heated boundary layer, *J. Fluid Mech.* 101, 737–758 (1980). [doi:10.1017/S0022112080001905](https://doi.org/10.1017/S0022112080001905)
  Used in: the `"thermophoresis"` force of solid particles (`src/particles/particle_forces.h`).
- <a id="ranz-marshall-1952"></a>W. E. Ranz and W. R. Marshall, Evaporation from drops, *Chem. Eng. Prog.* 48, 141–146 and 173–180 (1952).
  Used in: the Nusselt number of the heat transfer of solid particles (`specific_heat` in `[particles]`), and the Sherwood and Nusselt numbers of evaporating droplets; their suspended water droplet is the experiment of the [single-droplet evaporation tutorial](tutorials/droplet_evaporation.md).
- <a id="yu-zhang-2021"></a>Z. Yu and H. Zhang, Reaction front development from ignition spots in n-heptane/air mixtures: low-temperature chemistry effects induced by ultrafine water droplet evaporation, arXiv:2104.00823 (2021). [arXiv:2104.00823](https://arxiv.org/abs/2104.00823)
  Used in: Ranz & Marshall's water-droplet measurements, replotted in its Fig. A2, read for the [single-droplet evaporation tutorial](tutorials/droplet_evaporation.md).
- <a id="huang-zhao-xu-li-zhang-2021"></a>Z. Huang, M. Zhao, Y. Xu, G. Li and H. Zhang, Eulerian-Lagrangian modelling of detonative combustion in two-phase gas-droplet mixtures with OpenFOAM: validations and verifications, arXiv:2009.09596 (2021). [arXiv:2009.09596](https://arxiv.org/abs/2009.09596)
  Used in: Ranz & Marshall's water-droplet measurements, replotted in its Fig. 11, read for the [single-droplet evaporation tutorial](tutorials/droplet_evaporation.md).
- <a id="abramzon-sirignano-1989"></a>B. Abramzon and W. A. Sirignano, Droplet vaporization model for spray combustion calculations, *Int. J. Heat Mass Transfer* 32, 1605–1618 (1989). [doi:10.1016/0017-9310(89)90043-4](https://doi.org/10.1016/0017-9310(89)90043-4)
  Used in: `evaporation = "abramzon_sirignano"` of droplets: the film correction F(B), the heat transfer number B_T and the 1/3 rule (`src/particles/particle_evaporation.h`).
- <a id="spalding-1953"></a>D. B. Spalding, The combustion of liquid fuels, *Proc. Combust. Inst.* 4, 847–864 (1953). [doi:10.1016/S0082-0784(53)80110-4](https://doi.org/10.1016/S0082-0784(53)80110-4)
  Used in: the mass transfer number B_M and the d^2 law of `evaporation = "d2_law"`.
- <a id="adachi-1997"></a>M. Adachi, V. G. McDonell, D. Tanaka, J. Senda and H. Fujimoto, Characterization of fuel vapor concentration inside a flash boiling spray, SAE Technical Paper 970871 (1997). [doi:10.4271/970871](https://doi.org/10.4271/970871)
  Used in: `flash_boiling = "adachi"` of droplets: the coefficient of the heat transfer from a superheated liquid to the bubbles inside it, $h(\Delta T)$ in three power laws of the superheat (`particles::flash_coefficient`, `src/particles/particle_evaporation.h`).
- <a id="zuo-2000"></a>B. Zuo, A. M. Gomes and C. J. Rutland, Modelling superheated fuel sprays and vaporization, *Int. J. Engine Res.* 1, 321–336 (2000). [doi:10.1243/1468087001545218](https://doi.org/10.1243/1468087001545218)
  Used in: the flash-boiling droplet whose evaporation adds the flash rate $\pi d^2 h(\Delta T)\,\Delta T / L$ to the surface evaporation of a boiling droplet, at the boiling temperature of the gas pressure.
- <a id="orourke-amsden-1987"></a>P. J. O'Rourke and A. A. Amsden, The TAB method for numerical calculation of spray droplet breakup, SAE Technical Paper 872089 (1987). [doi:10.4271/872089](https://doi.org/10.4271/872089)
  Used in: `model = "tab"` of `[particles.breakup]`: the Taylor analogy of the droplet's distortion, its constants, and the Sauter radius of the children (`src/particles/particle_breakup.h`).
- <a id="reitz-1987"></a>R. D. Reitz, Modeling atomization processes in high-pressure vaporizing sprays, *Atomisation Spray Technol.* 3, 309–337 (1987).
  Used in: `model = "kh_rt"` of `[particles.breakup]`: the wavelength and growth rate of the fastest Kelvin-Helmholtz wave and the stripping toward `B0` times the wavelength (`src/particles/particle_breakup.h`).
- <a id="beale-reitz-1999"></a>J. C. Beale and R. D. Reitz, Modeling spray atomization with the Kelvin-Helmholtz/Rayleigh-Taylor hybrid model, *Atomization Sprays* 9, 623–650 (1999). [doi:10.1615/AtomizSpr.v9.i6.40](https://doi.org/10.1615/AtomizSpr.v9.i6.40)
  Used in: `model = "kh_rt"` of `[particles.breakup]`: the Rayleigh-Taylor breakup of decelerating droplets and the constants `B1`, `C_RT`, and `C_tau` (`src/particles/particle_breakup.h`).
- <a id="kawano-2004"></a>D. Kawano, Y. Goto, M. Odaka and J. Senda, Modeling atomization and vaporization processes of flash-boiling spray, SAE Technical Paper 2004-01-0534 (2004). [doi:10.4271/2004-01-0534](https://doi.org/10.4271/2004-01-0534)
  Used in: `flash = "senda"` of `[particles.breakup]`: the critical void fraction 0.55 (`void_fraction`) at which a flashing droplet bursts and the diameter of its fragments, the spacing of its bubbles (`src/particles/particle_breakup.h`).
- <a id="senda-1994"></a>J. Senda, Y. Hojyo and H. Fujimoto, Modeling of atomization process in flash boiling spray, SAE Technical Paper 941925 (1994). [doi:10.4271/941925](https://doi.org/10.4271/941925)
  Used in: `flash = "senda"` of `[particles.breakup]`: the number of bubbles per volume of a superheated liquid, $5.757\times10^{12} \exp(-5.279/\Delta T)$ per m³ (`src/particles/particle_breakup.h`).
- <a id="saha-2023"></a>A. Saha, A. Y. Deshmukh, T. Grenga and H. Pitsch, Physics-based reduced-order modeling of flash-boiling sprays in the context of internal combustion engines, arXiv:2307.03722 (2023). [doi:10.48550/arXiv.2307.03722](https://doi.org/10.48550/arXiv.2307.03722)
  Used in: `flash = "senda"` of `[particles.breakup]`: the inertial growth of the bubbles, $\dot R = (2/3\,(p_{sat} - p)/\rho_l)^{1/2}$, to the critical void fraction (`src/particles/particle_breakup.h`).
- <a id="bell-2014"></a>I. H. Bell, J. Wronski, S. Quoilin and V. Lemort, Pure and pseudo-pure fluid thermophysical property evaluation and the open-source thermophysical property library CoolProp, *Ind. Eng. Chem. Res.* 53, 2498–2508 (2014). [doi:10.1021/ie4033999](https://doi.org/10.1021/ie4033999)
  Used in: the tables of the named liquids of droplets (`fluid` in `[particles.liquid]`, `src/particles/liquid_coolprop.cpp`), from CoolProp's equations of state and transport and surface tension correlations, whose sources the [guide's table](guide/particles.md#named-liquids) lists.
- <a id="miller-harstad-bellan-1998"></a>R. S. Miller, K. Harstad and J. Bellan, Evaluation of equilibrium and non-equilibrium evaporation models for many-droplet gas-liquid flow simulations, *Int. J. Multiphase Flow* 24, 1025–1055 (1998). [doi:10.1016/S0301-9322(98)00028-7](https://doi.org/10.1016/S0301-9322(98)00028-7)
  Used in: the comparison of the equilibrium d^2 law and Abramzon-Sirignano models behind the droplets' default.
- <a id="capecelatro-desjardins-2013"></a>J. Capecelatro and O. Desjardins, An Euler–Lagrange strategy for simulating particle-laden flows, *J. Comput. Phys.* 238, 1–31 (2013). [doi:10.1016/j.jcp.2012.12.015](https://doi.org/10.1016/j.jcp.2012.12.015)
  Used in: the deposition of two-way coupling sources and dispersed-phase fields as a deposit spread by diffusion over a width in physical units (`deposition_width` in `[particles]`, `src/particles/particle_coupling.cpp`).
- <a id="shallcross-fox-capecelatro-2020"></a>G. S. Shallcross, R. O. Fox and J. Capecelatro, A volume-filtered description of compressible particle-laden flows, *Int. J. Multiphase Flow* 122, 103138 (2020). [doi:10.1016/j.ijmultiphaseflow.2019.103138](https://doi.org/10.1016/j.ijmultiphaseflow.2019.103138)
  Used in: the volume-filtered gas equations of dense suspensions, with the force $p\nabla\alpha$ and its work $-p\,\partial\alpha/\partial t$ (`volume_filtered` in `[particles]`, `src/particles/volume_filter.h`).
- <a id="ling-2012"></a>Y. Ling, J. L. Wagner, S. J. Beresh, S. P. Kearney and S. Balachandar, Interaction of a planar shock wave with a dense particle curtain: Modeling and experiments, *Phys. Fluids* 24, 113301 (2012). [doi:10.1063/1.4768815](https://doi.org/10.1063/1.4768815)
  Used in: the volume-filtered gas of dense suspensions: a particle layer as an area change of the gas, whose quasi-1D nozzle solution the shock-layer test compares with (`test/particles_volume_filter_test.cpp`).
- <a id="lefebvre-mcdonell-2017"></a>A. H. Lefebvre and V. G. McDonell, *Atomization and Sprays*, 2nd ed., CRC Press (2017). [doi:10.1201/9781315120911](https://doi.org/10.1201/9781315120911)
  Used in: the size distributions of `[[particles.injectors]]` (Rosin-Rammler, log-normal, Nukiyama-Tanasawa) and their mean diameters.
- <a id="steele-2014"></a>G. L. Steele, D. Lea and C. H. Flood, Fast splittable pseudorandom number generators, *Proc. 2014 ACM Int. Conf. on Object Oriented Programming Systems Languages & Applications (OOPSLA)*, 453–472 (2014). [doi:10.1145/2660193.2660195](https://doi.org/10.1145/2660193.2660195)
  Used in: the counter-based random numbers of `[[particles.injectors]]` (SplitMix64's finalizer, `particles::Random` in `src/particles/particle_injection.h`).
- <a id="taylor-1922"></a>G. I. Taylor, Diffusion by continuous movements, *Proc. London Math. Soc.* s2-20, 196–212 (1922). [doi:10.1112/plms/s2-20.1.196](https://doi.org/10.1112/plms/s2-20.1.196)
  Used in: the long-time diffusivity σ² T of the subgrid velocity of `subgrid_dispersion`, set to the LES's ν<sub>t</sub> / Sc<sub>t</sub>.
- <a id="gillespie-1996"></a>D. T. Gillespie, Exact numerical simulation of the Ornstein-Uhlenbeck process and its integral, *Phys. Rev. E* 54, 2084–2091 (1996). [doi:10.1103/PhysRevE.54.2084](https://doi.org/10.1103/PhysRevE.54.2084)
  Used in: the exact joint sampling over a step of the subgrid velocity and displacement of `subgrid_dispersion` (`src/particles/particle_dispersion.h`).
- <a id="thomson-1987"></a>D. J. Thomson, Criteria for the selection of stochastic models of particle trajectories in turbulent flows, *J. Fluid Mech.* 180, 529–556 (1987). [doi:10.1017/S0022112087001940](https://doi.org/10.1017/S0022112087001940)
  Used in: the well-mixed condition, whose drift for inhomogeneous turbulence `subgrid_dispersion` leaves out.
- <a id="maxey-1987"></a>M. R. Maxey, The gravitational settling of aerosol particles in homogeneous turbulence and random flow fields, *J. Fluid Mech.* 174, 441–465 (1987). [doi:10.1017/S0022112087000193](https://doi.org/10.1017/S0022112087000193)
- <a id="ferry-balachandar-2001"></a>J. Ferry and S. Balachandar, A fast Eulerian method for disperse two-phase flow, *Int. J. Multiphase Flow* 27, 1199–1226 (2001). [doi:10.1016/S0301-9322(00)00069-0](https://doi.org/10.1016/S0301-9322%2800%2900069-0)
  Used in (these two): the expansion of a small particle's velocity in its relaxation time, whose first term is the equilibrium velocity toward which particles faster than the step relax.
- <a id="squires-eaton-1991"></a>K. D. Squires and J. K. Eaton, Preferential concentration of particles by turbulence, *Phys. Fluids A* 3, 1169–1178 (1991). [doi:10.1063/1.858045](https://doi.org/10.1063/1.858045)
- <a id="elghobashi-1994"></a>S. Elghobashi, On predicting particle-laden turbulent flows, *Appl. Sci. Res.* 52, 309–329 (1994). [doi:10.1007/BF00936835](https://doi.org/10.1007/BF00936835)
- <a id="balachandar-eaton-2010"></a>S. Balachandar and J. K. Eaton, Turbulent dispersed multiphase flow, *Annu. Rev. Fluid Mech.* 42, 111–133 (2010). [doi:10.1146/annurev.fluid.010908.165243](https://doi.org/10.1146/annurev.fluid.010908.165243)
  Used in (these three): the regimes of particle-laden flow (one-way coupling of dilute suspensions, Stokes numbers) in the [theory manual](theory/particles.md) and the [user guide](guide/particles.md#which-particles).
- <a id="crowe-2011"></a>C. T. Crowe, J. D. Schwarzkopf, M. Sommerfeld and Y. Tsuji, *Multiphase Flows with Droplets and Particles*, 2nd ed., CRC Press (2011). [doi:10.1201/b11103](https://doi.org/10.1201/b11103)
  Used in: the magnitudes of the forces on a particle, among them those Mallard leaves out, and the motion of a sphere with the Basset force from rest, against which the tests check it.
- <a id="haselbacher-2007"></a>A. Haselbacher, F. M. Najjar and J. P. Ferry, An efficient and robust particle-localization algorithm for unstructured grids, *J. Comput. Phys.* 225, 2198–2213 (2007). [doi:10.1016/j.jcp.2007.03.018](https://doi.org/10.1016/j.jcp.2007.03.018)
  Used in: the location of particles by walking across faces (`Walker`, `src/particles/particles.h`).
- <a id="ireland-2016"></a>P. J. Ireland, A. D. Bragg and L. R. Collins, The effect of Reynolds number on inertial particle dynamics in isotropic turbulence. Part 1. Simulations without gravitational effects, *J. Fluid Mech.* 796, 617–658 (2016). [doi:10.1017/jfm.2016.238](https://doi.org/10.1017/jfm.2016.238)
  Used in: `examples/particle_clustering` and its `particle_clustering.py` (the exponent c1 of the particles' radial distribution function against the Stokes number, `examples/particle_clustering/reference/ireland2016_c1.csv`, read from figure 22(b)).

## Derived output fields

- <a id="hunt-wray-moin-1988"></a>J. C. R. Hunt, A. A. Wray and P. Moin, Eddies, streams, and convergence zones in turbulent flows, Center for Turbulence Research, Proceedings of the Summer Program 1988, 193–208 (1988).
  Used in: the `Q_CRITERION` output field (`src/solver/derived_fields.h`).
- <a id="jeong-hussain-1995"></a>J. Jeong and F. Hussain, On the identification of a vortex, *J. Fluid Mech.* 285, 69–94 (1995). [doi:10.1017/S0022112095000462](https://doi.org/10.1017/S0022112095000462)
  Used in: the `LAMBDA2` output field, the middle eigenvalue of S² + Ω² by Jacobi rotations (`src/solver/derived_fields.h`).
- <a id="bilger-starner-kee-1990"></a>R. W. Bilger, S. H. Stårner and R. J. Kee, On reduced mechanisms for methane-air combustion in nonpremixed flames, *Combust. Flame* 80, 135–149 (1990). [doi:10.1016/0010-2180(90)90122-8](https://doi.org/10.1016/0010-2180%2890%2990122-8)
  Used in: the `MIXTURE_FRACTION` output field, Bilger's element-based mixture fraction (`src/solver/derived_fields.cpp`).
- <a id="yamashita-shimada-takeno-1996"></a>H. Yamashita, M. Shimada and T. Takeno, A numerical study on flame stability at the transition point of jet diffusion flames, *Proc. Combust. Inst.* 26, 27–34 (1996). [doi:10.1016/S0082-0784(96)80196-2](https://doi.org/10.1016/S0082-0784%2896%2980196-2)
  Used in: the `FLAME_INDEX` output field, Takeno's flame index normalized to [-1, 1] (`src/solver/derived_fields.h`); the premixed-only reaction sensor of thickened flames ([design/les.md](design/les.md), section 6.7).
- <a id="peters-2000"></a>N. Peters, *Turbulent Combustion*, Cambridge University Press (2000). [doi:10.1017/CBO9780511612701](https://doi.org/10.1017/CBO9780511612701)
  Used in: the `SCALAR_DISSIPATION` output field, χ = 2 D \|∇Z\|² of the mixture fraction (`src/solver/derived_fields.cpp`).

## Grid convergence and discretization error

- <a id="roache-1994"></a>P. J. Roache, Perspective: a method for uniform reporting of grid refinement studies, *J. Fluids Eng.* 116, 405–413 (1994). [doi:10.1115/1.2910291](https://doi.org/10.1115/1.2910291)
  Used in: the grid convergence index (GCI) of `mallard post convergence` (`src/common/convergence.cpp`).
- <a id="roache-1998"></a>P. J. Roache, *Verification and Validation in Computational Science and Engineering*, Hermosa Publishers, Albuquerque (1998).
  Used in: the GCI's factors of safety, 1.25 with an order observed on three or more grids and 3 with two grids and an assumed order (`mallard post convergence`).
- <a id="celik-2008"></a>I. B. Celik, U. Ghia, P. J. Roache, C. J. Freitas, H. Coleman and P. E. Raad, Procedure for estimation and reporting of uncertainty due to discretization in CFD applications, *J. Fluids Eng.* 130, 078001 (2008). [doi:10.1115/1.2960953](https://doi.org/10.1115/1.2960953)
  Used in: the procedure of `mallard post convergence` (eqs. 1–7: the representative cell size, the observed order by fixed-point iteration, the extrapolated value, the approximate and extrapolated relative errors, the fine-grid GCI; oscillatory convergence when e32 / e21 < 0); its Table 1 is a test (`test/post_convergence_test.cpp`).
- <a id="nparc-spatial-convergence"></a>NPARC Alliance, Examination of spatial grid convergence, NASA Glenn Research Center, CFD Verification and Validation website. [grc.nasa.gov](https://www.grc.nasa.gov/www/wind/valid/tutorial/spatconv.html)
  Used in: a test of `mallard post convergence`, its worked example of inlet pressure recovery on three grids (`test/post_convergence_test.cpp`).

## Statistics of time series

- <a id="white-1997"></a>K. P. White Jr., An effective truncation heuristic for bias reduction in simulation output, *Simulation* 69, 323–334 (1997). [doi:10.1177/003754979706900601](https://doi.org/10.1177/003754979706900601)
  Used in: MSER-5, the end of the initial transient in `[statistics.convergence]` (`src/solver/statistical_convergence.h`).
- <a id="hoad-2010"></a>K. Hoad, S. Robinson and R. Davies, Automating warm-up length estimation, *J. Oper. Res. Soc.* 61, 1389–1403 (2010). [doi:10.1057/jors.2009.87](https://doi.org/10.1057/jors.2009.87)
  Used in: MSER-5 with batches of 5 and its rejection of a minimum in the second half (`src/solver/statistical_convergence.h`).
- <a id="schmeiser-1982"></a>B. Schmeiser, Batch size effects in the analysis of simulation output, *Oper. Res.* 30, 556–568 (1982). [doi:10.1287/opre.30.3.556](https://doi.org/10.1287/opre.30.3.556)
  Used in: confidence intervals by batch means, 10 to 30 batches (`src/solver/statistical_convergence.h`).
- <a id="madras-sokal-1988"></a>N. Madras and A. D. Sokal, The pivot algorithm: a highly efficient Monte Carlo method for the self-avoiding walk, *J. Stat. Phys.* 50, 109–186 (1988). [doi:10.1007/BF01022990](https://doi.org/10.1007/BF01022990)
  Used in: the integrated autocorrelation time with the automatic window M >= 5 tau (`src/solver/statistical_convergence.h`).
- <a id="abramowitz-stegun-1964"></a>M. Abramowitz and I. A. Stegun, *Handbook of Mathematical Functions*, National Bureau of Standards (1964), 26.7.3–4.
  Used in: Student's t distribution for integer degrees of freedom (`src/solver/statistical_convergence.cpp`).
- <a id="mckay-1979"></a>M. D. McKay, R. J. Beckman and W. J. Conover, A comparison of three methods for selecting values of input variables in the analysis of output from a computer code, *Technometrics* 21, 239–245 (1979). [doi:10.1080/00401706.1979.10489755](https://doi.org/10.1080/00401706.1979.10489755)
  Used in: Latin-hypercube designs of campaigns (`tools/mallard/campaign/spec.py`).
- <a id="joe-kuo-2008"></a>S. Joe and F. Y. Kuo, Constructing Sobol sequences with better two-dimensional projections, *SIAM J. Sci. Comput.* 30, 2635–2654 (2008). [doi:10.1137/070709359](https://doi.org/10.1137/070709359)
  Used in: the direction numbers of campaigns' Sobol designs (`tools/mallard/campaign/sobol.py`).

## Validation cases and reference data

- <a id="comte-bellot-corrsin-1971"></a>G. Comte-Bellot and S. Corrsin, Simple Eulerian time correlation of full- and narrow-band velocity signals in grid-generated, 'isotropic' turbulence, *J. Fluid Mech.* 48, 273–337 (1971). [doi:10.1017/S0022112071001599](https://doi.org/10.1017/S0022112071001599)
- <a id="saad-2017"></a>T. Saad, D. Cline, R. Stoll and J. C. Sutherland, Scalable tools for generating synthetic isotropic turbulence with arbitrary spectra, *AIAA J.* 55, 327–331 (2017). [doi:10.2514/1.J055230](https://doi.org/10.2514/1.J055230)
  Used in (these two): `examples/cbc_les` (LES of decaying grid turbulence); the measured spectra at the three stations as tabulated with the second's TurboGenPY (`examples/cbc_les/reference/cbc_spectra.csv`, in SI units).

- <a id="fedkiw-merriman-osher-1997"></a>R. P. Fedkiw, B. Merriman and S. Osher, High accuracy numerical methods for thermally perfect gas flows with chemistry, *J. Comput. Phys.* 132, 175–190 (1997). [doi:10.1006/jcph.1996.5622](https://doi.org/10.1006/jcph.1996.5622)
- <a id="martinez-ferrer-2014"></a>P. J. Martínez Ferrer, R. Buttay, G. Lehnasch and A. Mura, A detailed verification procedure for compressible reactive multicomponent Navier–Stokes solvers, *Comput. Fluids* 89, 88–110 (2014). [doi:10.1016/j.compfluid.2013.10.014](https://doi.org/10.1016/j.compfluid.2013.10.014)
  Used in (these two): `examples/reactive_shock_tube` (the reflected-shock ignition of 2H2–O2–7Ar).
- <a id="sdt"></a>*Shock and Detonation Toolbox* (SDToolbox), Explosion Dynamics Laboratory, California Institute of Technology, https://shepherd.caltech.edu/EDL/PublicResources/sdt/
  Used in: the CJ speed and ZND structure of `examples/detonation_1d` (`tools/setup/detonation_reference.py` follows its method with Cantera).
- <a id="sod-1978"></a>G. A. Sod, A survey of several finite difference methods for systems of nonlinear hyperbolic conservation laws, *J. Comput. Phys.* 27, 1–31 (1978). [doi:10.1016/0021-9991(78)90023-2](https://doi.org/10.1016/0021-9991%2878%2990023-2)
  Used in: `examples/sod` and the shock-tube tests.
- <a id="shu-osher-1989"></a>C.-W. Shu and S. Osher, Efficient implementation of essentially non-oscillatory shock-capturing schemes, II, *J. Comput. Phys.* 83, 32–78 (1989). [doi:10.1016/0021-9991(89)90222-2](https://doi.org/10.1016/0021-9991%2889%2990222-2)
  Used in: `examples/shu_osher`.
- <a id="shu-1998"></a>C.-W. Shu, Essentially non-oscillatory and weighted essentially non-oscillatory schemes for hyperbolic conservation laws, in *Advanced Numerical Approximation of Nonlinear Hyperbolic Equations*, Lecture Notes in Mathematics 1697, Springer, 325–432 (1998). [doi:10.1007/BFb0096355](https://doi.org/10.1007/BFb0096355)
  Used in: the isentropic vortex of the design-order convergence study.
- <a id="woodward-colella-1984"></a>P. Woodward and P. Colella, The numerical simulation of two-dimensional fluid flow with strong shocks, *J. Comput. Phys.* 54, 115–173 (1984). [doi:10.1016/0021-9991(84)90142-6](https://doi.org/10.1016/0021-9991%2884%2990142-6)
  Used in: `examples/double_mach`.
- <a id="schulz-rinne-1993"></a>C. W. Schulz-Rinne, J. P. Collins and H. M. Glaz, Numerical solution of the Riemann problem for two-dimensional gas dynamics, *SIAM J. Sci. Comput.* 14, 1394–1414 (1993). [doi:10.1137/0914082](https://doi.org/10.1137/0914082)
- <a id="lax-liu-1998"></a>P. D. Lax and X.-D. Liu, Solution of two-dimensional Riemann problems of gas dynamics by positive schemes, *SIAM J. Sci. Comput.* 19, 319–340 (1998). [doi:10.1137/S1064827595291819](https://doi.org/10.1137/S1064827595291819)
- <a id="liska-wendroff-2003"></a>R. Liska and B. Wendroff, Comparison of several difference schemes on 1D and 2D test problems for the Euler equations, *SIAM J. Sci. Comput.* 25, 995–1017 (2003). [doi:10.1137/S1064827502402120](https://doi.org/10.1137/S1064827502402120)
  Used in: `examples/riemann_2d` and `examples/riemann_2d_quads` (configuration 3).
- <a id="naca-1953"></a>Ames Research Staff, Equations, tables, and charts for compressible flow, NACA Report 1135 (1953). [NTRS 19930091059](https://ntrs.nasa.gov/citations/19930091059)
  Used in: the oblique-shock relations against which `examples/wedge` and its test are checked.
- <a id="schlichting-gersten-2017"></a>H. Schlichting and K. Gersten, *Boundary-Layer Theory*, 9th ed., Springer (2017). [doi:10.1007/978-3-662-52919-5](https://doi.org/10.1007/978-3-662-52919-5)
  Used in: the exact viscous solutions of the tests (Couette flow, Stokes' first problem, conduction between walls).
- <a id="daru-tenaud-2009"></a>V. Daru and C. Tenaud, Numerical simulation of the viscous shock tube problem by using a high resolution monotonicity-preserving scheme, *Comput. Fluids* 38, 664–676 (2009). [doi:10.1016/j.compfluid.2008.06.008](https://doi.org/10.1016/j.compfluid.2008.06.008)
- <a id="zhou-xu-liu-2018"></a>G. Zhou, K. Xu and F. Liu, Grid-converged solution and analysis of the unsteady viscous flow in a two-dimensional shock tube, *Phys. Fluids* 30, 016102 (2018). [doi:10.1063/1.4998300](https://doi.org/10.1063/1.4998300)
  Used in: `examples/viscous_shock_tube` and the reference wall density of `examples/viscous_shock_tube/plot_viscous_shock_tube.py`.
- <a id="williamson-1988"></a>C. H. K. Williamson, Defining a universal and continuous Strouhal–Reynolds number relationship for the laminar vortex shedding of a circular cylinder, *Phys. Fluids* 31, 2742–2744 (1988). [doi:10.1063/1.866978](https://doi.org/10.1063/1.866978)
  Used in: the Strouhal number against the Reynolds number of the campaigns tutorial (`tutorials/campaign/plot_campaign.py`).
- <a id="williamson-1996"></a>C. H. K. Williamson, Vortex dynamics in the cylinder wake, *Annu. Rev. Fluid Mech.* 28, 477–539 (1996). [doi:10.1146/annurev.fl.28.010196.002401](https://doi.org/10.1146/annurev.fl.28.010196.002401)
- <a id="liu-zheng-sung-1998"></a>C. Liu, X. Zheng and C. H. Sung, Preconditioned multigrid methods for unsteady incompressible flows, *J. Comput. Phys.* 139, 35–57 (1998). [doi:10.1006/jcph.1997.5859](https://doi.org/10.1006/jcph.1997.5859)
- <a id="park-kwon-choi-1998"></a>J. Park, K. Kwon and H. Choi, Numerical solutions of flow past a circular cylinder at Reynolds numbers up to 160, *KSME Int. J.* 12, 1200–1205 (1998). [doi:10.1007/BF02942594](https://doi.org/10.1007/BF02942594)
  Used in: `examples/cylinder` (Strouhal number, drag and lift at Re = 100).
- <a id="dennis-chang-1970"></a>S. C. R. Dennis and G.-Z. Chang, Numerical solutions for steady flow past a circular cylinder at Reynolds numbers up to 100, *J. Fluid Mech.* 42, 471–489 (1970). [doi:10.1017/S0022112070001428](https://doi.org/10.1017/S0022112070001428)
- <a id="fornberg-1980"></a>B. Fornberg, A numerical study of steady viscous flow past a circular cylinder, *J. Fluid Mech.* 98, 819–855 (1980). [doi:10.1017/S0022112080000419](https://doi.org/10.1017/S0022112080000419)
- <a id="coutanceau-bouard-1977"></a>M. Coutanceau and R. Bouard, Experimental determination of the main features of the viscous flow in the wake of a circular cylinder in uniform translation. Part 1. Steady flow, *J. Fluid Mech.* 79, 231–256 (1977). [doi:10.1017/S0022112077000135](https://doi.org/10.1017/S0022112077000135)
- <a id="taira-colonius-2007"></a>K. Taira and T. Colonius, The immersed boundary method: a projection approach, *J. Comput. Phys.* 225, 2118–2137 (2007). [doi:10.1016/j.jcp.2007.03.005](https://doi.org/10.1016/j.jcp.2007.03.005)
  Used in (these four): the [from-run-to-figure tutorial](tutorials/post_processing.md) (the drag coefficient, recirculation length and separation angle of the steady wake at Re = 40).
- <a id="johnson-patel-1999"></a>T. A. Johnson and V. C. Patel, Flow past a sphere up to a Reynolds number of 300, *J. Fluid Mech.* 378, 19–70 (1999). [doi:10.1017/S0022112098003206](https://doi.org/10.1017/S0022112098003206)
- <a id="tomboulides-1993"></a>A. G. Tomboulides, S. A. Orszag and G. E. Karniadakis, Direct and large-eddy simulation of the flow past a sphere, in *Engineering Turbulence Modelling and Experiments 2*, Elsevier, 273–282 (1993). [doi:10.1016/B978-0-444-89802-9.50030-7](https://doi.org/10.1016/B978-0-444-89802-9.50030-7)
- <a id="tomboulides-orszag-2000"></a>A. G. Tomboulides and S. A. Orszag, Numerical investigation of transitional and weak turbulent flow past a sphere, *J. Fluid Mech.* 416, 45–73 (2000). [doi:10.1017/S0022112000008880](https://doi.org/10.1017/S0022112000008880)
- <a id="kim-kim-choi-2001"></a>J. Kim, D. Kim and H. Choi, An immersed-boundary finite-volume method for simulations of flow in complex geometries, *J. Comput. Phys.* 171, 132–150 (2001). [doi:10.1006/jcph.2001.6778](https://doi.org/10.1006/jcph.2001.6778)
- <a id="constantinescu-squires-2003"></a>G. S. Constantinescu and K. D. Squires, LES and DES investigations of turbulent flow over a sphere at Re = 10,000, *Flow Turbul. Combust.* 70, 267–298 (2003). [doi:10.1023/B:APPL.0000004937.34078.71](https://doi.org/10.1023/B:APPL.0000004937.34078.71)
  Used in: `examples/sphere_re300` and `examples/sphere_re300/plot_sphere_re300.py` (Strouhal number, mean drag and lift at Re = 300: Johnson & Patel, Tomboulides et al., Kim et al., and the laminar Re = 300 validation of Constantinescu & Squires; Tomboulides & Orszag describe the regime, a single-frequency shedding that keeps a plane of symmetry).
- <a id="lamb-1932"></a>H. Lamb, *Hydrodynamics*, 6th ed., Cambridge University Press (1932), chapter V.
- <a id="bassi-rebay-1997"></a>F. Bassi and S. Rebay, High-order accurate discontinuous finite element solution of the 2D Euler equations, *J. Comput. Phys.* 138, 251–285 (1997). [doi:10.1006/jcph.1997.5454](https://doi.org/10.1006/jcph.1997.5454)
  Used in (these two): `examples/ellipsoid` and `examples/ellipsoid/compare_ellipsoid.py` (potential flow past a prolate spheroid: the wall pressure, from the surface speed (1 + k) times the tangential free stream; Bassi & Rebay show that flat-sided wall faces, not the order of the scheme, set the spurious entropy and drag of high-order inviscid flow past curved walls).
- <a id="brachet-1983"></a>M. E. Brachet, D. I. Meiron, S. A. Orszag, B. G. Nickel, R. H. Morf and U. Frisch, Small-scale structure of the Taylor–Green vortex, *J. Fluid Mech.* 130, 411–452 (1983). [doi:10.1017/S0022112083001159](https://doi.org/10.1017/S0022112083001159)
- <a id="van-rees-2011"></a>W. M. van Rees, A. Leonard, D. I. Pullin and P. Koumoutsakos, A comparison of vortex and pseudo-spectral methods for the simulation of periodic vortical flows at high Reynolds numbers, *J. Comput. Phys.* 230, 2794–2805 (2011). [doi:10.1016/j.jcp.2010.11.031](https://doi.org/10.1016/j.jcp.2010.11.031)
- <a id="wang-2013"></a>Z. J. Wang et al., High-order CFD methods: current status and perspective, *Int. J. Numer. Methods Fluids* 72, 811–845 (2013). [doi:10.1002/fld.3767](https://doi.org/10.1002/fld.3767)
  Used in: `examples/taylor_green_3d`, compared with the 512³ pseudo-spectral DNS of the International Workshop on High-Order CFD Methods (case C3.5; [data](https://cfd.ku.edu/hiocfd/spectral_Re1600_512.gdiag)).
- <a id="johnsen-2010"></a>E. Johnsen, J. Larsson, A. V. Bhagatwala, W. H. Cabot, P. Moin, B. J. Olson, P. S. Rawat, S. K. Shankar, B. Sjögreen, H. C. Yee, X. Zhong and S. K. Lele, Assessment of high-resolution methods for numerical simulations of compressible turbulence with shock waves, *J. Comput. Phys.* 229, 1213–1237 (2010). [doi:10.1016/j.jcp.2009.10.028](https://doi.org/10.1016/j.jcp.2009.10.028)
- <a id="lele-2012"></a>S. K. Lele, Simulations of turbulent flows with strong shocks and density variations, final report DE-FC02-06ER25787, Stanford University (2012). [doi:10.2172/1052207](https://doi.org/10.2172/1052207)
- <a id="subramaniam-2019"></a>A. Subramaniam, M. L. Wong and S. K. Lele, A high-order weighted compact high resolution scheme with boundary closures for compressible turbulent flows with shocks, *J. Comput. Phys.* 397, 108822 (2019). [doi:10.1016/j.jcp.2019.07.021](https://doi.org/10.1016/j.jcp.2019.07.021)
- <a id="samtaney-2001"></a>R. Samtaney, D. I. Pullin and B. Kosović, Direct numerical simulation of decaying compressible turbulence and shocklet statistics, *Phys. Fluids* 13, 1415–1430 (2001). [doi:10.1063/1.1355682](https://doi.org/10.1063/1.1355682)
  Used in: `examples/isotropic_turbulence` and `examples/isotropic_turbulence/plot_isotropic_turbulence.py`: the decaying isotropic turbulence case of Johnsen et al. and their filtered 256³ reference (read from the same figure in Lele's report), the filtered 512³ DNS and spectra of Subramaniam et al. (whose appendix F gives the post-processing of both references), and the regime of Samtaney et al.; also `viscosity_model = "power_law"`.
- <a id="reveillon-vervisch-2005"></a>J. Réveillon and L. Vervisch, Analysis of weakly turbulent dilute-spray flames and spray combustion regimes, *J. Fluid Mech.* 537, 317–347 (2005). [doi:10.1017/S0022112005005227](https://doi.org/10.1017/S0022112005005227)
  Used in: droplet statistics on the mixture fraction, `[[statistics.conditional]]` with `particles = true` (`src/solver/conditional_statistics.cpp`).
- <a id="ruetsch-1995"></a>G. R. Ruetsch, L. Vervisch and A. Liñán, Effects of heat release on triple flames, *Phys. Fluids* 7, 1447–1454 (1995). [doi:10.1063/1.868531](https://doi.org/10.1063/1.868531)
- <a id="veynante-1994"></a>D. Veynante, L. Vervisch, T. Poinsot, A. Liñán and G. Ruetsch, Triple flame structure and diffusion flame stabilization, *Proceedings of the Summer Program 1994*, Center for Turbulence Research, Stanford University (1994). [oa.upm.es/1537](https://oa.upm.es/1537/)
  Used in (these two): `examples/triple_flame` and `examples/triple_flame/triple_flame_analysis.py` (the propagation speed U<sub>F</sub> / S<sub>L</sub> against the mixing thickness at the flame, D<sub>TF</sub>, and the weak-gradient limit √(ρ<sub>u</sub> / ρ<sub>b</sub>)).
- <a id="poinsot-1990"></a>T. Poinsot, D. Veynante and S. Candel, Diagrams of premixed turbulent combustion based on direct simulation, *Proc. Combust. Inst.* 23, 613–619 (1990). [doi:10.1016/S0082-0784(06)80308-5](https://doi.org/10.1016/S0082-0784%2806%2980308-5)
- <a id="poinsot-1991"></a>T. Poinsot, D. Veynante and S. Candel, Quenching processes and premixed turbulent combustion diagrams, *J. Fluid Mech.* 228, 561–606 (1991). [doi:10.1017/S0022112091002823](https://doi.org/10.1017/S0022112091002823)
  Used in (these two): `examples/flame_vortex`, `examples/flame_vortex_quenching` and `examples/flame_vortex/flame_vortex_analysis.py` (the vortex-pair scales r and u′, the four outcomes and the 5% cut-off of the spectral diagram; their one-step flame with a linear heat loss, Le = 1.2, and its quenching).
- <a id="ju-1997"></a>Y. Ju, H. Guo, K. Maruta and F. Liu, On the extinction limit and flammability limit of non-adiabatic stretched methane–air premixed flames, *J. Fluid Mech.* 342, 315–334 (1997). [doi:10.1017/S0022112097005636](https://doi.org/10.1017/S0022112097005636)
- <a id="ju-masuya-ronney-1998"></a>Y. Ju, G. Masuya and P. D. Ronney, Effects of radiative emission and absorption on the propagation and extinction of premixed gas flames, *Proc. Combust. Inst.* 27, 2619–2626 (1998). [doi:10.1016/S0082-0784(98)80116-1](https://doi.org/10.1016/S0082-0784%2898%2980116-1)
  Used in (these two): the radiative flammability limits of the 1D radiation checks (`docs/design/chemistry.md`): the optically thin limit flame speed near e<sup>-1/2</sup> of the adiabatic one, and the limits of the optically thin model.
- The spherical explosion of `examples/explosion_3d` is from [Toro (2009)](#toro-2009), §17.1.3.
- <a id="noh-1987"></a>W. F. Noh, Errors for calculations of strong shocks using an artificial viscosity and an artificial heat flux, *J. Comput. Phys.* 72, 78–120 (1987). [doi:10.1016/0021-9991(87)90074-X](https://doi.org/10.1016/0021-9991(87)90074-X)
  Used in: `examples/noh_axisymmetric` and `examples/noh_axisymmetric/plot_noh.py` (the spherical Noh problem and its exact solution).
- <a id="clift-grace-weber-1978"></a>R. Clift, J. R. Grace and M. E. Weber, *Bubbles, Drops, and Particles*, Academic Press (1978).
  Used in: `examples/sphere_axisymmetric` and `examples/sphere_axisymmetric/plot_sphere_axisymmetric.py` (correlations of the drag coefficient and the separation angle of a sphere in steady flow, 20 < Re < 260), with [Johnson & Patel (1999)](#johnson-patel-1999) for the wake length.
- <a id="sankaran-2005"></a>R. Sankaran, H. G. Im, E. R. Hawkes and J. H. Chen, The effects of non-uniform temperature distribution on the ignition of a lean homogeneous hydrogen–air mixture, *Proc. Combust. Inst.* 30, 875–882 (2005). [doi:10.1016/j.proci.2004.08.176](https://doi.org/10.1016/j.proci.2004.08.176)
- <a id="chen-2006"></a>J. H. Chen, E. R. Hawkes, R. Sankaran, S. D. Mason and H. G. Im, Direct numerical simulation of ignition front propagation in a constant volume with temperature inhomogeneities: I. Fundamental analysis and diagnostics, *Combust. Flame* 145, 128–144 (2006). [doi:10.1016/j.combustflame.2005.09.017](https://doi.org/10.1016/j.combustflame.2005.09.017)
- <a id="hawkes-2006"></a>E. R. Hawkes, R. Sankaran, P. P. Pébay and J. H. Chen, Direct numerical simulation of ignition front propagation in a constant volume with temperature inhomogeneities: II. Parametric study, *Combust. Flame* 145, 145–159 (2006). [doi:10.1016/j.combustflame.2005.09.018](https://doi.org/10.1016/j.combustflame.2005.09.018)
- <a id="passot-pouquet-1987"></a>T. Passot and A. Pouquet, Numerical simulation of compressible homogeneous flows in the turbulent regime, *J. Fluid Mech.* 181, 441–466 (1987). [doi:10.1017/S0022112087002167](https://doi.org/10.1017/S0022112087002167)
  Used in: `examples/autoignition_2d` (the configuration of Chen et al. and Hawkes et al., the displacement-speed diagnostic of their fronts, and the regime criterion of Sankaran et al. in `examples/autoignition_2d/autoignition_analysis.py`; the Passot–Pouquet spectrum of the initial temperature and velocity fields in `examples/autoignition_2d/autoignition_restart.py`); `spectrum = "passot_pouquet"` of synthetic turbulence (`[initialize.turbulence]`).
- <a id="widnall-tsai-1977"></a>S. E. Widnall and C.-Y. Tsai, The instability of the thin vortex ring of constant vorticity, *Phil. Trans. R. Soc. Lond. A* 287, 273–305 (1977). [doi:10.1098/rsta.1977.0146](https://doi.org/10.1098/rsta.1977.0146)
- <a id="blanco-rodriguez-le-dizes-2016"></a>F. J. Blanco-Rodríguez and S. Le Dizès, Elliptic instability of a curved Batchelor vortex, *J. Fluid Mech.* 804, 224–247 (2016), and its corrigendum (2017, [hal-01430558](https://hal.science/hal-01430558)). [doi:10.1017/jfm.2016.533](https://doi.org/10.1017/jfm.2016.533)
- <a id="hattori-2019"></a>Y. Hattori, F. J. Blanco-Rodríguez and S. Le Dizès, Numerical stability analysis of a vortex ring with swirl, *J. Fluid Mech.* 878, 5–36 (2019). [doi:10.1017/jfm.2019.621](https://doi.org/10.1017/jfm.2019.621)
- <a id="saffman-1970"></a>P. G. Saffman, The velocity of viscous vortex rings, *Stud. Appl. Math.* 49, 371–380 (1970). [doi:10.1002/sapm1970494371](https://doi.org/10.1002/sapm1970494371)
  Used in (these four): `examples/vortex_ring_3d` and `examples/vortex_ring_3d/vortex_ring.py`: the azimuthal instability of a Gaussian vortex ring against the elliptic-instability growth rate of the corrigendum, `σ 2πR²/Γ = 0.5171 ln(8R/a) − 0.9285` (Widnall & Tsai's mechanism for a Lamb–Oseen core), with the viscous damping of its figure 8 and the most unstable wavenumber `k a = 2.33` of Hattori et al.; the ring's self-induced speed from Saffman.
