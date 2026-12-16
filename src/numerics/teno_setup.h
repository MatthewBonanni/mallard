/**
 * @file teno_setup.h
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief TENO-E table setup, per cell on the device (internal to the TENO implementation).
 * @version 0.1
 * @date 2026-10-09
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#ifndef TENO_SETUP_H
#define TENO_SETUP_H

#include <array>
#include <cmath>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#include <Kokkos_Core.hpp>

#include "boundary.h"
#include "face_weights.h"
#include "mesh.h"
#include "teno.h"

namespace teno_setup {

// Relative tolerance for geometric tests on the mesh, whose coordinates are rtype
constexpr double GEOMETRY_TOL = precision_tol<double>(1e-10, 1e-5);

// Largest accepted Lebesgue constant of a central stencil's reconstruction at
// the cell's face quadrature points. Full-rank stencils that resolve a
// direction only through small centroid offsets reach tens to hundreds and
// amplify the truncation error alike.
constexpr double MAX_LEBESGUE_2D = 10.0;
// In 3D a bound of 10 still accepts near-degenerate stencils wherever the ties
// of a lattice are broken (mirror walls of prism, tetrahedral and mixed
// tilings, seams, jittered meshes): their face values follow the cells across
// the face, and the linearized scheme grows (#126, #229). Lattices are stable
// up to about 10 only because their tie-complete shells skip those sizes.
constexpr double MAX_LEBESGUE_3D = 4.0;
// Where no stencil reaches it (order 6 on tetrahedra and pyramids: 4.3-5), the
// smallest stencil within this factor of the best one found; the best alone is
// often the largest stencil, and markedly less accurate
constexpr double LEBESGUE_SLACK = 1.25;
// On the pyramid lattice, the linearized scheme of the odd degrees grows with
// every stencil within the Lebesgue bound below about 2.5 times the monomials
// of degree r + 1, a threshold found by von Neumann analysis (#236)
constexpr double PYRAMID_ODD_FACTOR = 2.5;
// An odd-degree fit has no dissipation at the order of its leading error: that error,
// of the even degree r + 1, leaves the face jump only where the stencil is balanced
// about the cell. Ranked by physical distance, the cells of a mesh stretched below the
// ranking metric's cut-off (aspect ratios of 1.5 to 2.5) take the r + 1 layers they
// need along their longer axis on one side only, and at order 4 the linearized scheme
// grows at a fraction of the sound speed over the cell size (#975, #1913). So a central
// stencil of degree REACH_DEGREE must reach (r - 1) / 2 + REACH_MARGIN spacings on both
// sides of the cell along each principal axis of the spacing (balanced_reach); one that
// does not is ranked in the spacing metric instead, if that reaches farther. Margins of
// 0.25 to 0.35 also stabilize order 6 on stretched boxes, but cost it up to 5 times its
// accuracy on triangles of aspect ratio 2, which are stable without the rule
constexpr uint8_t REACH_DEGREE = 3;
constexpr double REACH_MARGIN = 0.25;
/** @brief The reach, in spacings, that a central stencil of degree r needs (REACH_MARGIN). */
KOKKOS_INLINE_FUNCTION double balanced_reach(const int r) { return 0.5 * (r - 1) + REACH_MARGIN; }
// At degree 5 the same holds on graded hexahedra (#1232): physical distance takes the
// third layer's axial cell on the finer side only, so the stencil reaches 3 layers one
// way and 2 the other, and the linearized scheme grows at up to 0.06 sound speeds over
// the cell size. Ranking in the spacing metric does not remove that, and searching on
// to a larger stencil in the ranking's order costs up to 1.7 times the face-value
// error. So a 3D central stencil of BALANCE_DEGREE short of balanced_reach on one side
// of an axis takes, ahead of their turn, the nearest candidates that reach farther on
// that side, if it stays within the Lebesgue bound
constexpr uint8_t BALANCE_DEGREE = 5;
// The scheme degree whose central fits weight each entry by the inverse distance of its
// centroid: unweighted, the face jump of degree 3 is slightly anti-dissipative for long
// acoustic waves on lattices of triangles and tetrahedra, which then grow (#1136)
constexpr uint8_t WEIGHTED_FIT_DEGREE = 3;
// A cell with no full-rank central stencil up to the 3D cap searches on to this
// factor times it. Physical distance takes the r + 1 cell layers that degree r
// needs along the coarsest axis only from about the square of the spacing ratio
// times as many cells, and keeps up to the ranking metric's cut-off: order-6
// prisms stretched 1.2 to 1.6 : 1 along their axis need 1.2 to 1.85 times the cap
constexpr double WIDE_FACTOR = 2.0;

// The search tries central stencils of up to this many times nk entries past
// where it starts, from stencil_factor times nk but never below 2 (the default):
// a narrower window can hold only sizes that split a lattice shell (#1683)
constexpr double SEARCH_WINDOW = 1.5;

/** @brief Central stencil size up to which the search tries, before the 3D search's extra 64 entries. */
inline uint16_t central_cap(const uint8_t nk, const double stencil_factor) {
    return static_cast<uint16_t>(std::ceil(((stencil_factor > 2.0 ? stencil_factor : 2.0) + SEARCH_WINDOW) * nk));
}

/** @brief The most entries a central stencil of nk monomials can have: the search's cap, in 3D times WIDE_FACTOR. */
inline uint16_t widest_large(const uint8_t nk, const double stencil_factor) {
    const uint16_t cap = central_cap(nk, stencil_factor);
    return N_DIM == 3 ? static_cast<uint16_t>(WIDE_FACTOR * (cap + 64)) : cap;
}

/** @brief Central stencil size to start from on a pyramid, at degree r, given the size ns elsewhere. */
inline uint16_t pyramid_start(const uint8_t r, const uint16_t ns) {
    if (r % 2 == 0) return ns;
    const auto n = static_cast<uint16_t>(std::ceil(PYRAMID_ODD_FACTOR * teno::n_dof(static_cast<uint8_t>(r + 1))));
    return n > ns ? n : ns;
}

/**
 * @brief Weight of a central-fit entry in a fit of WEIGHTED_FIT_DEGREE: the inverse
 *        distance between its centroid and the cell's, in cell sizes.
 * @param means Means of the monomials, the entry's from index first on; the first N_DIM are the linear ones.
 * @param mean0 The cell's own means.
 */
template <class Means>
KOKKOS_INLINE_FUNCTION double fit_weight(const Means & means, const size_t first, const double * mean0) {
    double d2 = 0.0;
    for (int l = 0; l < N_DIM; l++) {
        const double d = means[first + size_t(l)] - mean0[l];
        d2 += d * d;
    }
    return 1.0 / Kokkos::sqrt(d2);
}

/**
 * @brief Coordinate axes along which a cell's neighbors all lie level with
 *        it: bit d for axis d. A mesh one cell thick across an axis (a
 *        strip, slab or pencil) has no neighbors across it, mirror images
 *        aside, so no stencil there resolves a polynomial's variation along
 *        that axis. Give each neighbor's offset (in cell sizes) to add().
 */
struct FlatAxes {
    static constexpr uint8_t ALL = static_cast<uint8_t>((1u << N_DIM) - 1u);
    uint8_t flat = ALL;
    KOKKOS_INLINE_FUNCTION void add(const double * offset) {
        for (int d = 0; d < N_DIM; d++) {
            if (Kokkos::fabs(offset[d]) > GEOMETRY_TOL) flat = static_cast<uint8_t>(flat & ~(1u << d));
        }
    }
    /** @return 0 when every axis is spanned, or no neighbor was added. */
    KOKKOS_INLINE_FUNCTION uint8_t axes() const { return flat == ALL ? uint8_t(0) : flat; }
};

/** @brief The monomials a least-squares fit takes, in increasing order. */
struct FitColumns {
    int n = 0;
    uint8_t col[teno::MAX_NK] = {};
};

/** @brief Monomials l < n_max of no flat axis (FlatAxes): the basis of the polynomials that the stencils resolve. */
KOKKOS_INLINE_FUNCTION FitColumns fit_columns(const uint8_t flat, const int n_max) {
    FitColumns fit;
    for (int l = 0; l < n_max; l++) {
        uint8_t e[3] = {0, 0, 0};
        if constexpr (N_DIM == 2) {
            teno::exponents(static_cast<uint8_t>(l), e[0], e[1]);
        } else {
            teno::exponents(static_cast<uint8_t>(l), e[0], e[1], e[2]);
        }
        bool kept = true;
        for (int d = 0; d < N_DIM; d++) kept = kept && !(((flat >> d) & 1u) != 0 && e[d] > 0);
        if (kept) fit.col[fit.n++] = static_cast<uint8_t>(l);
    }
    return fit;
}

/**
 * @brief Spread a least-squares solution X (m rows of fit.n columns) over
 *        rows of n columns, the fit's columns at their monomials and zero in
 *        the others, in place.
 */
template <typename L>
KOKKOS_INLINE_FUNCTION void widen(const L & X, const int m, const FitColumns & fit, const int n) {
    if (fit.n == n) return;
    for (int s = m - 1; s >= 0; s--) {
        int k = fit.n - 1;
        for (int l = n - 1; l >= 0; l--) {
            if (k >= 0 && fit.col[k] == l) {
                X[s * n + l] = X[s * fit.n + k];
                k--;
            } else {
                X[s * n + l] = 0.0;
            }
        }
    }
}

/** @brief Element k of one cell's array in a batch: interleaved across cells on GPUs. */
template <typename T>
struct Lane {
    T * p;
    size_t stride;

    /** @brief Element k, of any integral type like a View's indices (the loops index in int). */
    template <typename I>
    KOKKOS_INLINE_FUNCTION T & operator[](const I k) const {
        static_assert(std::is_integral_v<I>);
        return p[static_cast<size_t>(k) * stride];
    }

    KOKKOS_INLINE_FUNCTION
    Lane at(const size_t k) const { return Lane{p + k * stride, stride}; }
};

/**
 * @brief An array of cap elements for each of slots cells. On GPUs element k
 *        of every cell is contiguous, so that a warp working on consecutive
 *        cells reads consecutive words; on the host each cell's array is.
 */
template <typename T, class Space = Kokkos::DefaultExecutionSpace::memory_space>
struct SlotArray {
    Kokkos::View<T *, Kokkos::LayoutRight, Space> data;
    size_t cap = 0;
    size_t slots = 0;
    bool interleaved = false;

    SlotArray() = default;
    SlotArray(const std::string & label, const size_t cap_in, const size_t slots_in, const bool interleaved_in)
        : data(Kokkos::view_alloc(Kokkos::WithoutInitializing, label), cap_in * slots_in), cap(cap_in),
          slots(slots_in), interleaved(interleaved_in) {}

    KOKKOS_INLINE_FUNCTION
    Lane<T> lane(const size_t slot) const {
        return interleaved ? Lane<T>{data.data() + slot, slots} : Lane<T>{data.data() + slot * cap, 1};
    }
};

/**
 * @brief Tables of a batch of cells before packing, one slot per cell, at the
 *        largest stencil sizes the searches allow.
 */
template <class Space>
struct TableBatchT {
    template <typename T>
    using V = Kokkos::View<T, Kokkos::LayoutRight, Space>;
    uint32_t slots = 0;
    uint8_t nk = 0;
    uint16_t max_large = 0;   // central stencil entries per cell
    uint16_t max_small = 0;   // sector stencil entries per cell, all faces
    V<uint8_t *> status;         // (slot): OK, or why the cell must be redone on the host
    V<uint8_t *> gather_depth;   // (slot)
    V<uint8_t *> failed_large;   // (slot): no central stencil, and the search was not cut by the halo
    V<uint8_t *> invalid_small;  // (slot): sector stencils left out
    V<uint16_t *> large_size;    // (slot)
    V<uint16_t **> small_size;   // (slot, face)
    V<uint16_t *> small_total;   // (slot)
    SlotArray<rtype, Space> scale, basis_mean, si;  // si: 2D only
    SlotArray<int32_t, Space> large_cells, large_faces, small_cells, small_faces;  // sectors one after another
    SlotArray<rtype, Space> large_pinv, small_pinv;  // (s * width + l)

    TableBatchT() = default;
    TableBatchT(const uint32_t n, const uint8_t nk_in, const uint16_t max_large_in, const uint16_t max_small_in,
                const bool interleaved)
        : slots(n), nk(nk_in), max_large(max_large_in), max_small(max_small_in),
          status("teno_batch_status", n), gather_depth("teno_batch_depth", n), failed_large("teno_batch_failed", n),
          invalid_small("teno_batch_invalid", n), large_size("teno_batch_large_size", n),
          small_size("teno_batch_small_size", n, teno::MAX_FACES), small_total("teno_batch_small_total", n),
          scale("teno_batch_scale", 1, n, interleaved), basis_mean("teno_batch_mean", nk_in, n, interleaved),
          si("teno_batch_si", N_DIM == 2 ? size_t(nk_in) * (nk_in + 1) / 2 : 0, n, interleaved),
          large_cells("teno_batch_large_cells", max_large_in, n, interleaved),
          large_faces("teno_batch_large_faces", max_large_in, n, interleaved),
          small_cells("teno_batch_small_cells", max_small_in, n, interleaved),
          small_faces("teno_batch_small_faces", max_small_in, n, interleaved),
          large_pinv("teno_batch_large_pinv", size_t(max_large_in) * nk_in, n, interleaved),
          small_pinv("teno_batch_small_pinv", size_t(max_small_in) * teno::NK_SMALL, n, interleaved) {}
};

using TableBatch = TableBatchT<Kokkos::DefaultExecutionSpace::memory_space>;

/**
 * @brief Whether stencils take no mirror images across boundary face f (with
 *        condition bc): curved wall and symmetry faces, which no reflection
 *        across a plane matches beyond second order, unless curved_mirrors.
 *        Curved far fields and inflows keep theirs.
 */
inline bool one_sided_face(const Mesh & mesh, const BoundaryCondition & bc, const uint32_t f, const bool curved_mirrors) {
    return mesh.curved_geometry && !curved_mirrors && mesh.curved_geometry->face_is_curved(f) &&
           (bc.is_wall() || bc.type == BoundaryType::SYMMETRY);
}

/**
 * @brief Whether the flow does not cross a face of condition bc: symmetry faces and walls at rest, where
 *        TENO's central fits can impose it (TENO::init_wall_constraints).
 */
inline bool no_flow_face(const BoundaryCondition & bc) {
    if (bc.type == BoundaryType::SYMMETRY) return true;
    if (!bc.is_wall()) return false;
    for (int d = 0; d < N_DIM; d++) {
        if (bc.data[1 + d] != rtype(0)) return false;
    }
    return true;
}

/**
 * @brief Whether a one-sided face (one_sided_face) caps the degree of the central fits that reach it: those
 *        the wall constraints do not cover.
 */
inline bool caps_degree(const BoundaryCondition & bc, const bool wall_constraints) {
    return !(wall_constraints && no_flow_face(bc));
}

/** @brief A cell's curved wall faces without mirror images: some cap the degree, or else the constraints cover all. */
enum WallCell : uint8_t { WALL_NONE = 0, WALL_CAPPING = 1, WALL_CONSTRAINED = 2 };

/**
 * @brief Marks wall_cell (WallCell) and the outward unit normal of each WALL_CONSTRAINED cell's curved walls;
 *        whether any cell is at such a wall.
 */
template <typename FaceBC, typename BCs, typename Cells, typename Normals>
bool mark_wall_cells(const Mesh & mesh, const FaceBC & face_bc, const BCs & bcs, const bool wall_constraints,
                     const Cells & wall_cell, const Normals & wall_normal) {
    bool any = false;
    for (uint32_t f = 0; f < mesh.n_faces; f++) {
        if (mesh.h_cells_of_face(f, 1) >= 0 || face_bc(f) < 0) continue;
        const BoundaryCondition & bc = bcs(face_bc(f));
        if (!one_sided_face(mesh, bc, f, false)) continue;
        const uint32_t c = static_cast<uint32_t>(mesh.h_cells_of_face(f, 0));
        any = true;
        if (caps_degree(bc, wall_constraints)) {
            wall_cell(c) = WALL_CAPPING;
        } else {
            if (wall_cell(c) == WALL_NONE) wall_cell(c) = WALL_CONSTRAINED;
            for (uint32_t d = 0; d < N_DIM; d++) wall_normal(c, d) += double(mesh.h_face_normals(f, d));
        }
    }
    for (uint32_t c = 0; c < mesh.n_cells; c++) {
        if (wall_cell(c) != WALL_CONSTRAINED) continue;
        double norm = 0.0;
        for (uint32_t d = 0; d < N_DIM; d++) norm += wall_normal(c, d) * wall_normal(c, d);
        for (uint32_t d = 0; d < N_DIM; d++) wall_normal(c, d) /= std::sqrt(norm);
    }
    return any;
}

/**
 * @brief The first of the n cells cell_at(0 .. n-1) of a stencil with which it reaches a curved wall that caps its
 *        degree: a WALL_CAPPING cell, or a WALL_CONSTRAINED one facing away from the first of them (opposite walls:
 *        the constraints act on the cells at the wall, which leaves stencils spanning a gap between walls
 *        one-sided at both, unconstrained); n if none.
 */
template <typename Cells, typename Normals, typename CellAt>
KOKKOS_INLINE_FUNCTION uint32_t wall_reach(const uint32_t n, const Cells & wall_cell, const Normals & wall_normal,
                                           const CellAt & cell_at) {
    int64_t first = -1;
    for (uint32_t s = 0; s < n; s++) {
        const uint32_t c = cell_at(s);
        const uint8_t kind = wall_cell(c);
        if (kind == WALL_CAPPING) return s;
        if (kind != WALL_CONSTRAINED) continue;
        if (first < 0) {
            first = c;
            continue;
        }
        double dot = 0.0;
        for (uint32_t d = 0; d < N_DIM; d++) dot += wall_normal(uint32_t(first), d) * wall_normal(c, d);
        if (dot < 0.0) return s;
    }
    return n;
}

/** @brief A cell's size h, which scales its tables: the cube root of its volume (2D: square root of its area). */
inline double cell_scale(const Mesh & mesh, const uint32_t c) {
    return N_DIM == 3 ? std::cbrt(double(mesh.h_cell_volume(c))) : std::sqrt(double(mesh.h_cell_volume(c)));
}

#if N_DIM == 2
/**
 * @brief (face): whether it is a boundary face with other boundary faces of the
 *        domain in the strip behind it, which can drop its mirror images past
 *        the far side of a thin body: the fit then depends on more than the
 *        cells and faces around it.
 */
std::vector<uint8_t> boundary_behind(const Mesh & mesh, const BoundaryData & boundaries);
#endif

/** @brief Whether batches interleave their cells (GPUs). */
bool batch_interleaved();

/** @brief The device copy of a batch on the host. */
TableBatch device_copy(const TableBatchT<Kokkos::HostSpace> & h);

/** @brief Makes out a batch with rows for width central stencil entries, keeping its first n slots. */
void widen(TableBatch & out, uint16_t width, uint32_t n);

/**
 * @brief Why a cell's setup stopped: OUT_OF_SCRATCH is redone on the host with
 *        more room; WIDE (no full-rank central stencil up to the cap) on the
 *        host with rows for central stencils past it (WIDE_FACTOR), from there;
 *        TOO_MANY_PLANES (its search meets more distinct mirror planes than an
 *        entry can index) is not.
 */
enum Status : uint8_t { OK = 0, OUT_OF_SCRATCH = 1, TOO_MANY_PLANES = 2, WIDE = 3 };

/** @brief Options and sizes of the setup. */
struct Options {
    uint8_t degree = 4;
    uint8_t nk = 0;
    uint16_t ns = 0;         // central stencil size to start from
    uint16_t nss = 0;        // sector stencil size
    double max_condition = 1e8;
    uint32_t batch_cells = 0;  // cells per device batch; 0 picks one from the device memory
    bool host_only = false;    // run every cell on the host (tests)
    const std::vector<uint32_t> * cells = nullptr;  // the cells that will be set up, if not all reconstructed ones
    bool curved_mirrors = false;  // mirror images across curved wall and symmetry faces (their planes) too
    uint8_t curved_wall_degree = 3;  // largest central degree of stencils reaching a curved wall without mirrors
    bool wall_constraints = true;    // ... that the wall constraints do not cover (caps_degree)
    uint16_t wall_ns = 0;            // central stencil size to start from at that degree
    double stencil_factor = 2.0;     // central stencil size per fitted monomial
    std::vector<double> face_points;  // 2D: the face quadrature's points on [-1, 1]
    bool sector_stencils = true;      // false: the central stencils alone, without sectors or smoothness matrices
    bool defer_moments = false;       // 3D: no cell moments until compute_moments() or compute_all_moments()
    // 3D: cells known to have no full-rank central stencil up to the cap (SetupHandle::wide_cells of a setup
    // of the same stencils), which go to the host's widened search without trying the sizes up to it
    const std::vector<uint32_t> * wide_cells = nullptr;
};

/** @brief Timings of the last setup, in seconds. */
struct Timings {
    double geometry = 0.0;  // per-cell scales, metrics, moments and bounding boxes
    double tables = 0.0;    // stencils, pseudo-inverses and smoothness indicators
    double host_cells = 0.0;  // cells redone on the host
    uint64_t n_host_cells = 0;
};

class Setup2D;
class Setup3D;

/**
 * @brief The TENO-E precomputation of a mesh: the geometry it needs (ranking
 *        metrics, and in 3D cell moments and bounding boxes), computed once,
 *        and the tables of any batch of cells. Every cell's tables are a function of
 *        the mesh alone, computed with the same sequence of floating-point
 *        operations on the device and on the host, so they do not depend on
 *        the batch, the thread count or where they ran.
 */
class SetupHandle {
    public:
        SetupHandle(const Mesh & mesh, const BoundaryData & boundaries, Kokkos::View<rtype ***> face_quad_points,
                      FaceWeights<> face_quad_weights, const Options & options);
        ~SetupHandle();

        /**
         * @brief Tables of cells[0..n) into slots 0..n of out (out.slots >= n);
         *        cells must be reconstructed cells.
         */
        void compute(const Kokkos::View<uint32_t *> & cells, uint32_t n, TableBatch & out);

        /** @brief Cells per batch: what fits the device, for the cells to set up. */
        uint32_t batch_cells() const;

        uint16_t max_large() const;
        uint16_t max_small() const;
        const Timings & timings() const;

        /** @brief The cells set up so far with no full-rank central stencil up to the cap (3D; none in 2D). */
        const std::vector<uint32_t> & wide_cells() const;

        /**
         * @brief The central moments of cells [0, n_direct) followed by those of
         *        the cells extra, from which the troubled passes form the
         *        smoothness matrices: the setup's own array if that is all of
         *        them (3D; empty in 2D).
         */
        teno::Moments moments(uint32_t n_direct, const Kokkos::View<uint32_t *> & extra) const;

        /**
         * @brief With defer_moments, the moments of the given cells, or of
         *        every cell: a cell's tables read the moments of the cells its
         *        search visits (3D; nothing in 2D).
         */
        void compute_moments(const std::vector<uint32_t> & cells);
        void compute_all_moments();

    private:
        std::unique_ptr<std::conditional_t<N_DIM == 2, Setup2D, Setup3D>> impl;
};

/**
 * @brief Least-squares pseudo-inverse of the m x n matrix A (row-major) as TENO's tables take theirs: on return
 *        P(l, s) = X[s * n + l]. False if A is rank deficient or its condition number exceeds max_condition.
 */
bool least_squares_inverse(std::vector<double> A, int m, int n, double max_condition, std::vector<double> & X);

/**
 * @brief The vertex-neighbor layers the stencil search of each of cells visits (TableBatch::gather_depth),
 *        from the search alone, on the host: no stencils or tables. Reads options.nk, nss and sector_stencils.
 */
std::vector<uint8_t> search_depths(const Mesh & mesh, const Options & options, const std::vector<uint32_t> & cells);

/** @brief The terms of every smoothness-matrix entry of the given degree, in the order the setup sums them. */
teno::SmoothnessTerms smoothness_terms(uint8_t degree);

/** @brief Central moments per cell for the given degree. */
uint16_t n_moments(uint8_t degree);

/**
 * @brief Metric (3 x 3, row-major) in which the stencil candidates of cell i
 *        are ranked by distance: the identity unless the spacing of its vertex
 *        neighbors (completed across its boundary faces by mirror images) is
 *        markedly anisotropic; and the principal axes of that spacing.
 *        Callers on several threads build the mesh's vertex neighbors first.
 */
struct RankingMetric {
    std::array<double, 9> metric;  // (3 x 3, row-major)
    // Rows k < N_DIM: the principal axes of the spacing, each over its spacing
    // relative to their geometric mean (all zero for a degenerate spacing)
    std::array<double, 9> axes;
};

RankingMetric ranking_metric(const Mesh & mesh, const Kokkos::View<int32_t *>::host_mirror_type & face_bc,
                             const Kokkos::View<BoundaryCondition *>::host_mirror_type & bcs, uint32_t i);

}  // namespace teno_setup

#endif // TENO_SETUP_H
