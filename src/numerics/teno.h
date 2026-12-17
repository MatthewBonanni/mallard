/**
 * @file teno.h
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Device helpers for the TENO-E reconstruction.
 * @version 0.2
 * @date 2026-10-02
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#ifndef TENO_H
#define TENO_H

#include <Kokkos_Core.hpp>
#include <limits>
#include <string>
#include <vector>

#include "common.h"
#include "structured_blocks.h"

namespace teno {

constexpr uint8_t MAX_DEGREE = 5;

/**
 * @brief Number of non-constant N_DIM-variate monomials of total degree <= r.
 */
KOKKOS_INLINE_FUNCTION
constexpr uint8_t n_dof(const uint8_t r) {
    if constexpr (N_DIM == 2) {
        return static_cast<uint8_t>((r + 1) * (r + 2) / 2 - 1);
    } else {
        return static_cast<uint8_t>((r + 1) * (r + 2) * (r + 3) / 6 - 1);
    }
}

constexpr uint8_t MAX_NK = n_dof(MAX_DEGREE);     // non-constant dofs
constexpr uint8_t NK_SMALL = n_dof(2);            // degree-2 dofs
constexpr uint8_t MAX_FACES = (N_DIM == 2) ? 4 : 6;
constexpr uint8_t MAX_FACE_QUAD = (N_DIM == 2) ? 4 : 9;
constexpr uint32_t MAX_WALL_POINTS = uint32_t(MAX_FACES) * MAX_FACE_QUAD;  // wall points per cell

/**
 * @brief Relative widening of the neighbor range in bound-preserving scaling:
 *        a smooth extremum overshoots its neighbors' averages, and where a
 *        quantity barely varies (the pressure of a low-Mach flame) that
 *        overshoot is far below the quantity but not below its range.
 */
constexpr rtype BOUND_SLACK = 1.0e-3_r;

/**
 * @brief Stencil entries reached across a periodic rotation. The face field
 *        of a stencil slot holds the mirror face (or -1) of an entry whose
 *        cell and mirror face do not turn. Otherwise it holds
 *        -2 - ((b + 1) ROTATION_SPAN + (rel + REL_BIAS) TURN_SPAN + turns + TURN_BIAS),
 *        with b the mirror face's boundary ordinal (TENO::boundary_faces, -1
 *        if none), turns the turns about the axis of the cell (or of the
 *        mirror face) that bring it into the reconstructed cell's frame, and
 *        rel those of the cell relative to its mirror face: its state turns
 *        by rel into the face's frame, takes the ghost there, then by turns.
 */
constexpr int32_t TURN_SPAN = 64;
constexpr int32_t TURN_BIAS = 32;
constexpr int32_t REL_SPAN = 5;
constexpr int32_t REL_BIAS = 2;
constexpr int32_t ROTATION_SPAN = TURN_SPAN * REL_SPAN;
constexpr int64_t MAX_ROTATED_BOUNDARY_FACES = (int64_t(1) << 31) / ROTATION_SPAN - 2;

/** @brief Face field of an entry with mirror face `face` (or -1; boundary ordinal `boundary`). */
KOKKOS_INLINE_FUNCTION
int32_t entry_code(const int32_t face, const int32_t boundary, const int turns, const int rel) {
    if (turns == 0 && rel == 0) return face;
    if (turns <= -TURN_BIAS || turns >= TURN_BIAS || rel < -REL_BIAS || rel > REL_BIAS) {
        Kokkos::abort("TENO: a stencil turns too often about the periodic rotation's axis.");
    }
    return -2 - ((boundary + 1) * ROTATION_SPAN + (rel + REL_BIAS) * TURN_SPAN + (turns + TURN_BIAS));
}

/**
 * @brief The mirror face (or -1) of a face field, the row of
 *        TENO::entry_rotations that turns the entry into the reconstructed
 *        cell's frame (-1: none) and the row that turns the cell into its
 *        mirror face's (-1: none).
 */
template <typename Faces>
KOKKOS_INLINE_FUNCTION
int32_t entry_face(const int32_t code, const Faces & boundary_faces, int32_t & row, int32_t & rel_row) {
    row = -1;
    rel_row = -1;
    if (code >= -1) return code;
    const int32_t x = -2 - code;
    row = x % TURN_SPAN;
    const int32_t rel = (x / TURN_SPAN) % REL_SPAN - REL_BIAS;
    if (rel != 0) rel_row = rel + TURN_BIAS;
    const int32_t b = x / ROTATION_SPAN - 1;
    return b < 0 ? -1 : boundary_faces(b);
}

/**
 * @brief Index of entry (l, m), l <= m, of a symmetric n x n matrix stored as
 *        its upper triangle, row by row.
 */
KOKKOS_INLINE_FUNCTION
constexpr uint16_t upper_index(const uint8_t l, const uint8_t m, const uint8_t n) {
    return static_cast<uint16_t>(l * n - l * (l - 1) / 2 + (m - l));
}

/**
 * @brief log2 of the cells per slice of PackedStencils: 32 on GPUs, so that a
 *        warp reads consecutive words, and 1 on the host, where each cell's
 *        stencil is then contiguous.
 */
constexpr uint8_t SLICE_SHIFT =
    Kokkos::SpaceAccessibility<Kokkos::DefaultExecutionSpace, Kokkos::HostSpace>::accessible ? 0 : 5;

/**
 * @brief A block shape (BlockStencils) as one cell reads it: slot s holds the
 *        cell at offsets[s] from base, the cell itself or, with a lattice,
 *        the cell's lattice position, whose cell lattice holds. With mirrors,
 *        a slot s whose mirrors[2 s] is not NO_MIRROR holds that cell's image
 *        across face slot mirrors[2 s + 1] of the cell at mirrors[2 s] from
 *        base. No offsets: the cell reads its packed stencil.
 */
struct BlockShape {
    static constexpr int32_t NO_MIRROR = std::numeric_limits<int32_t>::min();
    const int32_t * offsets = nullptr;
    const int32_t * mirrors = nullptr;
    const uint32_t * face_offsets = nullptr;  // the mesh's offsets_faces_of_cell
    const uint32_t * faces = nullptr;         // the mesh's faces_of_cell
    const int32_t * lattice = nullptr;
    int32_t base = 0;

    KOKKOS_INLINE_FUNCTION
    int32_t at(const int32_t offset) const { return lattice ? lattice[base + offset] : base + offset; }

    KOKKOS_INLINE_FUNCTION
    int32_t cell(const uint32_t s) const { return at(offsets[s]); }

    KOKKOS_INLINE_FUNCTION
    int32_t face(const uint32_t s) const {
        if (!mirrors || mirrors[2 * s] == NO_MIRROR) return -1;
        return static_cast<int32_t>(faces[face_offsets[at(mirrors[2 * s])] + static_cast<uint32_t>(mirrors[2 * s + 1])]);
    }
};

/**
 * @brief Per-cell stencils of different sizes, stored without padding to the
 *        largest one in the mesh. Slot s of a cell's stencil holds an entry
 *        and `width` pseudo-inverse entries. An entry e >= 0 is the stencil
 *        cell e, without a mirror face; e < 0 is the image -1 - e, whose cell
 *        and mirror boundary face (TENO's face field) images holds at
 *        2 (-1 - e) and 2 (-1 - e) + 1: images are rare, so the face field
 *        is stored only for them. Consecutive cells form slices of 2^shift
 *        cells; a slice is padded to its largest stencil and interleaves its
 *        cells' slots. The pseudo-inverse entries are packed the same way,
 *        in blocks of 2^shift tables, and a cell finds its own through
 *        pinv_index: (first slot of its block) << shift | its lane. Without
 *        shared tables, a cell's block is its slice and its lane its own;
 *        with them (always, outside tests), the cells of a stencil shape point
 *        to one table. With single, pinv holds the pseudo-inverse entries as
 *        floats, two to an element, at the same indices.
 */
struct PackedStencils {
    Kokkos::View<uint64_t *> slice_start;  // (slice): first slot of the slice
    Kokkos::View<uint64_t *> pinv_index;   // (cell): where its pseudo-inverse entries are
    Kokkos::View<int32_t *> cells;
    Kokkos::View<int32_t *> images;        // (2 image + {0: cell, 1: face field})
    Kokkos::View<rtype *> pinv;
    uint8_t shift = SLICE_SHIFT;
    uint8_t width = 0;
    bool single = false;
    bool shared = false;  // cells share pseudo-inverses (host-side flag)
    // shared, host: (2 shape + {0: its pinv_index, 1: global id of the cell whose table it is}), by pinv_index
    Kokkos::View<uint64_t *, Kokkos::HostSpace> shape_owner;

    /** @brief Elements of pinv that hold n entries. */
    KOKKOS_INLINE_FUNCTION
    static size_t pinv_elements(const size_t n, const bool single) {
        return single ? (n * sizeof(float) + sizeof(rtype) - 1) / sizeof(rtype) : n;
    }

    /** @brief The entry of image k. */
    KOKKOS_INLINE_FUNCTION
    static int32_t image_entry(const uint64_t k) { return -1 - static_cast<int32_t>(k); }

    /** @brief One cell's stencil, resolved once per cell, for pseudo-inverse entries of type T. */
    template <typename T>
    struct RowT {
        const T * pinv_;
        const int32_t * cells_;
        const int32_t * images_;
        uint8_t shift;

        KOKKOS_INLINE_FUNCTION
        int32_t cell(const uint32_t s) const {
            const int32_t e = cells_[s << shift];
            return e >= 0 ? e : images_[2 * (-1 - e)];
        }

        KOKKOS_INLINE_FUNCTION
        int32_t face(const uint32_t s) const {
            const int32_t e = cells_[s << shift];
            return e >= 0 ? -1 : images_[2 * (-1 - e) + 1];
        }

        /** @brief Entry l of slot s, for pseudo-inverses of WIDTH entries per slot. */
        template <uint8_t WIDTH>
        KOKKOS_INLINE_FUNCTION
        rtype pinv(const uint32_t s, const uint32_t l) const { return rtype(pinv_[(s * WIDTH + l) << shift]); }
    };
    using Row = RowT<rtype>;

    /**
     * @brief RowT of a cell that reads its central stencil by a block shape:
     *        the same entries and pseudo-inverse entries, without reading the
     *        cell's slots. LATTICE: the shape counts from the cell's lattice
     *        position (BlockShape::lattice), else from the cell. MIRRORED: the
     *        shape holds mirror images (shapes [n_plain, n_mirrored) of
     *        BlockStencils), else no slot has a mirror face.
     */
    template <typename T, bool LATTICE, bool MIRRORED>
    struct BlockRowT {
        const T * pinv_;
        BlockShape shape_;
        uint8_t shift;

        KOKKOS_INLINE_FUNCTION
        int32_t cell(const uint32_t s) const {
            const int32_t at = shape_.base + shape_.offsets[s];
            if constexpr (LATTICE) return shape_.lattice[at];
            return at;
        }

        KOKKOS_INLINE_FUNCTION
        int32_t face(const uint32_t s) const {
            if constexpr (MIRRORED) return shape_.face(s);
            return -1;
        }

        template <uint8_t WIDTH>
        KOKKOS_INLINE_FUNCTION
        rtype pinv(const uint32_t s, const uint32_t l) const { return rtype(pinv_[(s * WIDTH + l) << shift]); }
    };

    /**
     * @brief BlockRowT if the shape has offsets, else RowT: for threads of one
     *        team whose cells take either.
     */
    template <typename T>
    struct MixedRowT {
        RowT<T> packed;
        BlockShape shape_;

        KOKKOS_INLINE_FUNCTION
        int32_t cell(const uint32_t s) const { return shape_.offsets ? shape_.cell(s) : packed.cell(s); }

        KOKKOS_INLINE_FUNCTION
        int32_t face(const uint32_t s) const { return shape_.offsets ? shape_.face(s) : packed.face(s); }

        template <uint8_t WIDTH>
        KOKKOS_INLINE_FUNCTION
        rtype pinv(const uint32_t s, const uint32_t l) const { return packed.template pinv<WIDTH>(s, l); }
    };

    // The arrays are single allocations whose base pointers reach the kernels
    // as parameters: pointers loaded from device memory (e.g. a table of
    // separately allocated chunks) compile to generic loads, which made the
    // reconstruction up to 30% slower
    // T: float if single, else rtype
    template <typename T = rtype>
    KOKKOS_INLINE_FUNCTION
    const T * pinv_of(const uint32_t c) const {
        const uint64_t own = pinv_index(c);
        const uint32_t mask = (1u << shift) - 1;
        return reinterpret_cast<const T *>(pinv.data()) + (((own >> shift) * width) << shift) + (own & mask);
    }

    template <typename T = rtype>
    KOKKOS_INLINE_FUNCTION
    RowT<T> row(const uint32_t c) const {
        const uint64_t start = slice_start(c >> shift);
        const uint32_t lane = c & ((1u << shift) - 1);
        return RowT<T>{pinv_of<T>(c), cells.data() + (start << shift) + lane, images.data(), shift};
    }

    /** @brief block_row(c, shape) if the shape has offsets, else row(c). */
    template <typename T = rtype>
    KOKKOS_INLINE_FUNCTION
    MixedRowT<T> mixed_row(const uint32_t c, const BlockShape & shape) const {
        if (shape.offsets) return MixedRowT<T>{RowT<T>{pinv_of<T>(c), nullptr, nullptr, shift}, shape};
        return MixedRowT<T>{row<T>(c), shape};
    }

    /** @brief The row of cell c, which reads its stencil by the block shape (BlockRowT). */
    template <typename T = rtype, bool LATTICE = false, bool MIRRORED = false>
    KOKKOS_INLINE_FUNCTION
    BlockRowT<T, LATTICE, MIRRORED> block_row(const uint32_t c, const BlockShape & shape) const {
        return BlockRowT<T, LATTICE, MIRRORED>{pinv_of<T>(c), shape, shift};
    }
};

/**
 * @brief Central stencils by index arithmetic (see
 *        docs/design/structured_blocks.md): slot s of a cell of a block shape
 *        holds the cell plus the shape's offset s. The shapes from n_direct on
 *        count from the cell's lattice position instead (Mesh::
 *        structured_lattice), for the cells outside the blocks whose stencils
 *        lie in one lattice: along partition cuts, block edges and corners.
 *        The shapes in [n_plain, n_mirrored) hold mirror images, whose mirror
 *        faces they find as faces of cells at offsets too (BlockShape): the
 *        block's plain shapes, those with images, the lattice's with images,
 *        then its plain ones.
 */
struct BlockStencils {
    static constexpr uint32_t NONE = ~0u;
    Kokkos::View<uint32_t *> shape;   // (reconstructed cell): its block shape, or NONE; empty if no cell has one
    Kokkos::View<int32_t *> offsets;  // (shape stride + s)
    Kokkos::View<int32_t *> mirrors;  // (((shape - n_plain) stride + s) 2 + {0, 1}), shapes [n_plain, n_mirrored)
    Kokkos::View<uint32_t *> offsets_faces_of_cell;
    Kokkos::View<uint32_t *> faces_of_cell;
    Kokkos::View<int32_t *> lattice;   // (lattice position): its cell, or -1
    Kokkos::View<int32_t *> position;  // (reconstructed cell): its lattice position, read by shapes from n_direct
    uint32_t stride = 0;
    uint32_t n_plain = 0;
    uint32_t n_direct = 0;
    uint32_t n_mirrored = 0;

    KOKKOS_INLINE_FUNCTION
    uint32_t shape_of(const uint32_t c) const { return shape.extent(0) ? shape(c) : NONE; }

    KOKKOS_INLINE_FUNCTION
    const int32_t * offsets_of(const uint32_t k) const { return offsets.data() + size_t(k) * stride; }

    /** @brief Shape k as cell c reads it, or none (the packed stencil) for NONE. */
    KOKKOS_INLINE_FUNCTION
    BlockShape shape_at(const uint32_t c, const uint32_t k) const {
        if (k == NONE) return BlockShape{};
        const bool on_lattice = k >= n_direct;
        const bool mirrored = k >= n_plain && k < n_mirrored;
        return BlockShape{offsets_of(k), mirrored ? mirrors.data() + size_t(k - n_plain) * stride * 2 : nullptr,
                          offsets_faces_of_cell.data(), faces_of_cell.data(), on_lattice ? lattice.data() : nullptr,
                          on_lattice ? position(c) : static_cast<int32_t>(c)};
    }
};

/**
 * @brief One-sided least-squares fits of the cells whose central stencils
 *        mirror cells across a wall, for the viscous gradients
 *        (TENO::wall_fits): the stencil's own cells alone, without the
 *        mirror images, whose odd reflection of the velocity (and of the
 *        temperature of isothermal walls) is smooth only where the wall's
 *        second derivatives vanish, plus the wall's condition at the
 *        quadrature points of the walls the stencil mirrored across. Each fit
 *        is in TENO's frame of the cell, monomials of (x - x_c) / h minus
 *        their means mean(fit, l): the fit with the wall points (wall_pinv,
 *        and wall_sum, the sum of its columns of the wall points) serves the
 *        velocity, as V = rho (u - u_w), which vanishes there, and isothermal
 *        walls' energy, as rho (E - e_w); the fit without them (free_pinv),
 *        the density and adiabatic walls' energy. Gas mixtures fit
 *        [rho, u, rho T] in place of the conservative variables, rho T =
 *        p / R of each cell's composition, with u - u_w and isothermal
 *        walls' rho (T - T_w) vanishing at the wall points; adiabatic walls
 *        fit T, and the mass fractions, with their normal derivatives
 *        vanishing there (neumann_pinv: no heat or species cross).
 */
struct WallFits {
    Kokkos::View<uint32_t *> cells;     // (fit): the cell
    Kokkos::View<int32_t *> bc;         // (fit): its wall's condition (BoundaryData::bcs)
    Kokkos::View<rtype *> scale;        // (fit): h
    Kokkos::View<uint16_t *> size;      // (fit): stencil entries
    Kokkos::View<uint32_t **> entries;  // (fit, s): the stencil's cells
    Kokkos::View<int8_t **> turns;      // (fit, s): its entry_rotations row (-1: none), on rotational meshes
    Kokkos::View<rtype **> mean;        // (fit, l)
    Kokkos::View<rtype ***> free_pinv;  // (fit, l, s)
    Kokkos::View<rtype ***> wall_pinv;  // (fit, l, s)
    Kokkos::View<rtype **> wall_sum;    // (fit, l)
    // Gas mixtures, else empty
    Kokkos::View<rtype ***> neumann_pinv;  // (fit, l, s)
    Kokkos::View<int32_t *> of_cell;       // (cell): its fit, or -1

    uint32_t n_fits() const { return static_cast<uint32_t>(cells.extent(0)); }
};

/** @brief The block of each of cells [0, n_blocks): its index in blocks. */
std::vector<uint32_t> cells_block(const std::vector<StructuredBlock> & blocks, uint32_t n_blocks);

/**
 * @brief Sets b's lattice from the local cells' lattice positions (Mesh::
 *        structured_lattice) and the positions of cells [0, n_rows).
 */
void upload_lattice(BlockStencils & b, const std::vector<int32_t> & position, uint32_t n_positions, uint32_t n_rows,
                    const std::string & label);

/** @brief (cell, k): central moments of each cell, mean of ((x - x_c) / h_c)^a ... (3D). */
using Moments = Kokkos::View<double **, Kokkos::LayoutRight>;

/**
 * @brief The terms of the smoothness-indicator matrix (3D): entry e
 *        (upper_index(l, m)) is sum_t weight(t) moments(cell, moment(t)) over
 *        t in [start(e), start(e + 1)), with products of D^beta factors and
 *        multinomial coefficients (whole numbers below 2^16) as weights;
 *        term(t) holds weight(t) << 16 | moment(t).
 */
struct SmoothnessTerms {
    Kokkos::View<uint32_t *> start;
    Kokkos::View<uint32_t *> term;

    /**
     * @brief Entries [e0, e0 + G) below n from one cell's moments into out,
     *        each summed in term order and rounded as the setup's sum was,
     *        which contracted no multiply and add into an FMA; the G sums are
     *        interleaved so that their latencies overlap.
     */
    template <uint32_t G>
    KOKKOS_INLINE_FUNCTION
    void entries(const uint32_t e0, const uint32_t n, const double * moments, rtype * out) const {
        uint32_t t[G], end[G];
        double sum[G];
        uint32_t longest = 0;
        for (uint32_t g = 0; g < G; g++) {
            const bool in = e0 + g < n;
            t[g] = in ? start(e0 + g) : 0;
            end[g] = in ? start(e0 + g + 1) : 0;
            sum[g] = 0.0;
            longest = (end[g] - t[g]) > longest ? end[g] - t[g] : longest;
        }
        for (uint32_t k = 0; k < longest; k++) {
            for (uint32_t g = 0; g < G; g++) {
                if (t[g] + k < end[g]) {
                    const uint32_t w = term(t[g] + k);
                    sum[g] = add_product_rn(sum[g], double(w >> 16), moments[w & 0xFFFFu]);
                }
            }
        }
        for (uint32_t g = 0; g < G; g++) {
            if (e0 + g < n) out[e0 + g] = rtype(sum[g]);
        }
    }

    /** @brief s + a b, each rounded, never fused. */
    KOKKOS_INLINE_FUNCTION
    static double add_product_rn(const double s, const double a, const double b) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
        KOKKOS_IF_ON_DEVICE((return __dadd_rn(s, __dmul_rn(a, b));))
        KOKKOS_IF_ON_HOST((const volatile double p = a * b; return s + p;))
#else
        const volatile double p = a * b;
        return s + p;
#endif
    }
};

/**
 * @brief Exponents (a, b) of the l-th monomial xi^a eta^b, ordered by total
 *        degree: (1,0), (0,1), (2,0), (1,1), (0,2), (3,0), ...
 */
KOKKOS_INLINE_FUNCTION
void exponents(const uint8_t l, uint8_t & a, uint8_t & b) {
    uint8_t d = 1;
    uint8_t first = 0;
    while (l >= first + d + 1) {
        first = static_cast<uint8_t>(first + d + 1);
        d++;
    }
    a = static_cast<uint8_t>(d - (l - first));
    b = static_cast<uint8_t>(l - first);
}

/**
 * @brief Exponents (a, b, c) of the l-th trivariate monomial xi^a eta^b zeta^c,
 *        ordered by total degree, then by decreasing a, then decreasing b:
 *        (1,0,0), (0,1,0), (0,0,1), (2,0,0), (1,1,0), (1,0,1), (0,2,0), ...
 */
KOKKOS_INLINE_FUNCTION
void exponents(const uint8_t l, uint8_t & a, uint8_t & b, uint8_t & c) {
    uint8_t idx = 0;
    for (uint8_t d = 1;; d++) {
        for (int i = d; i >= 0; i--) {
            for (int j = d - i; j >= 0; j--) {
                if (idx == l) {
                    a = static_cast<uint8_t>(i);
                    b = static_cast<uint8_t>(j);
                    c = static_cast<uint8_t>(d - i - j);
                    return;
                }
                idx++;
            }
        }
    }
}

template <typename T> KOKKOS_INLINE_FUNCTION
T ipow(const T x, const uint8_t n) {
    T result = 1;
    for (uint8_t i = 0; i < n; i++) result *= x;
    return result;
}

/**
 * @brief Evaluate all monomials of degree 1..r at (xi, eta).
 */
template <typename T> KOKKOS_INLINE_FUNCTION
void monomials(const uint8_t r, const T xi, const T eta, T * phi) {
    // Powers by repeated multiplication, as ipow forms them
    T px[MAX_DEGREE + 1], py[MAX_DEGREE + 1];
    px[0] = py[0] = T(1);
    for (uint8_t k = 1; k <= r; k++) {
        px[k] = px[k - 1] * xi;
        py[k] = py[k - 1] * eta;
    }
    uint8_t l = 0;
    for (uint8_t d = 1; d <= r; d++) {
        for (uint8_t b = 0; b <= d; b++) phi[l++] = px[d - b] * py[b];
    }
}

/**
 * @brief Derivatives with respect to xi and eta of all monomials of degree
 *        1..r at (xi, eta).
 */
template <typename T> KOKKOS_INLINE_FUNCTION
void monomial_gradients(const uint8_t r, const T xi, const T eta, T * d_xi, T * d_eta) {
    const uint8_t nk = n_dof(r);
    for (uint8_t l = 0; l < nk; l++) {
        uint8_t a, b;
        exponents(l, a, b);
        d_xi[l] = a > 0 ? T(a) * ipow(xi, a - 1) * ipow(eta, b) : T(0);
        d_eta[l] = b > 0 ? T(b) * ipow(xi, a) * ipow(eta, b - 1) : T(0);
    }
}

/**
 * @brief Evaluate all trivariate monomials of degree 1..r at (xi, eta, zeta).
 */
template <typename T> KOKKOS_INLINE_FUNCTION
void monomials(const uint8_t r, const T xi, const T eta, const T zeta, T * phi) {
    // Powers by repeated multiplication, as ipow forms them
    T px[MAX_DEGREE + 1], py[MAX_DEGREE + 1], pz[MAX_DEGREE + 1];
    px[0] = py[0] = pz[0] = T(1);
    for (uint8_t k = 1; k <= r; k++) {
        px[k] = px[k - 1] * xi;
        py[k] = py[k - 1] * eta;
        pz[k] = pz[k - 1] * zeta;
    }
    uint8_t l = 0;
    for (uint8_t d = 1; d <= r; d++) {
        for (int i = d; i >= 0; i--) {
            for (int j = d - i; j >= 0; j--) phi[l++] = px[i] * py[j] * pz[d - i - j];
        }
    }
}

/**
 * @brief Derivatives of all monomials of degree 1..r at a point x (N_DIM
 *        coordinates, already scaled): d[l * N_DIM + k] = d phi_l / d x_k.
 */
template <typename T> KOKKOS_INLINE_FUNCTION
void monomial_derivatives(const uint8_t r, const T * x, T * d) {
    const uint8_t nk = n_dof(r);
    for (uint8_t l = 0; l < nk; l++) {
        uint8_t e[3] = {0, 0, 0};
        if constexpr (N_DIM == 2) {
            exponents(l, e[0], e[1]);
        } else {
            exponents(l, e[0], e[1], e[2]);
        }
        for (uint8_t k = 0; k < N_DIM; k++) {
            T v = T(e[k]);
            for (uint8_t j = 0; j < N_DIM && e[k] > 0; j++) v *= ipow(x[j], static_cast<uint8_t>(j == k ? e[j] - 1 : e[j]));
            d[l * N_DIM + k] = v;
        }
    }
}

/**
 * @brief Monomials at a point x (N_DIM coordinates, already scaled).
 */
template <typename T> KOKKOS_INLINE_FUNCTION
void monomials(const uint8_t r, const T * x, T * phi) {
    if constexpr (N_DIM == 2) {
        monomials(r, x[0], x[1], phi);
    } else {
        monomials(r, x[0], x[1], x[2], phi);
    }
}

/**
 * @brief Left (L) and right (R) eigenvectors of the Euler flux Jacobian in
 *        direction n for conservative variables, at state W = [rho, u, p].
 *        Characteristic order: u_n - a, u_n (entropy), u_n + a, then one
 *        u_n (shear) wave per tangent of tangent_basis(n).
 */
KOKKOS_INLINE_FUNCTION
void eigenvectors(const rtype * W, const rtype * n, const rtype gamma,
                  rtype L[N_CONSERVATIVE][N_CONSERVATIVE],
                  rtype R[N_CONSERVATIVE][N_CONSERVATIVE]) {
    constexpr uint8_t E = N_DIM + 1;
    const rtype * u = W + 1;
    const rtype a = Kokkos::sqrt(gamma * W[E] / W[0]);
    const rtype q2 = dot<N_DIM>(u, u);
    const rtype H = a * a / (gamma - 1.0_r) + 0.5_r * q2;
    const rtype qn = dot<N_DIM>(u, n);
    rtype t[N_DIM - 1][N_DIM];
    tangent_basis(n, t[0], t[N_DIM - 2]);
    const rtype b1 = (gamma - 1.0_r) / (a * a);
    const rtype b2 = 0.5_r * b1 * q2;

    R[0][0] = 1.0;        R[0][1] = 1.0;      R[0][2] = 1.0;
    R[E][0] = H - a * qn; R[E][1] = 0.5_r * q2; R[E][2] = H + a * qn;
    L[0][0] = 0.5_r * (b2 + qn / a); L[0][E] = 0.5_r * b1;
    L[1][0] = 1.0_r - b2;            L[1][E] = -b1;
    L[2][0] = 0.5_r * (b2 - qn / a); L[2][E] = 0.5_r * b1;
    FOR_I_DIM {
        R[1 + i][0] = u[i] - a * n[i];
        R[1 + i][1] = u[i];
        R[1 + i][2] = u[i] + a * n[i];
        L[0][1 + i] = 0.5_r * (-b1 * u[i] - n[i] / a);
        L[1][1 + i] = b1 * u[i];
        L[2][1 + i] = 0.5_r * (-b1 * u[i] + n[i] / a);
    }
    for (uint8_t k = 0; k < N_DIM - 1; k++) {
        const uint8_t c = 3 + k;
        R[0][c] = 0.0;
        R[E][c] = dot<N_DIM>(u, t[k]);
        L[c][0] = -R[E][c];
        L[c][E] = 0.0;
        FOR_I_DIM {
            R[1 + i][c] = t[k][i];
            L[c][1 + i] = t[k][i];
        }
    }
}

/**
 * @brief Left (L) and right (R) eigenvectors of the Euler equations in
 *        primitive variables W = [rho, u, p] in direction n, for sound speed
 *        a: valid for any equation of state. Same characteristic order as
 *        eigenvectors(): u_n - a, u_n (entropy, here the density at fixed p
 *        and u), u_n + a, then the shear waves.
 */
KOKKOS_INLINE_FUNCTION
void primitive_eigenvectors(const rtype * W, const rtype a, const rtype * n,
                            rtype L[N_CONSERVATIVE][N_CONSERVATIVE],
                            rtype R[N_CONSERVATIVE][N_CONSERVATIVE]) {
    constexpr uint8_t E = N_DIM + 1;
    const rtype rho = W[0];
    rtype t[N_DIM - 1][N_DIM];
    tangent_basis(n, t[0], t[N_DIM - 2]);
    for (uint8_t r = 0; r < N_CONSERVATIVE; r++) {
        for (uint8_t c = 0; c < N_CONSERVATIVE; c++) {
            L[r][c] = 0.0_r;
            R[r][c] = 0.0_r;
        }
    }
    // Acoustic waves r = [1, -+a n / rho, a^2], entropy r = [1, 0, 0], shear r = [0, t, 0]
    R[0][0] = 1.0_r;
    R[0][1] = 1.0_r;
    R[0][2] = 1.0_r;
    R[E][0] = a * a;
    R[E][2] = a * a;
    L[0][E] = 0.5_r / (a * a);
    L[2][E] = 0.5_r / (a * a);
    L[1][0] = 1.0_r;
    L[1][E] = -1.0_r / (a * a);
    FOR_I_DIM {
        R[1 + i][0] = -a * n[i] / rho;
        R[1 + i][2] = a * n[i] / rho;
        L[0][1 + i] = -0.5_r * rho * n[i] / a;
        L[2][1 + i] = 0.5_r * rho * n[i] / a;
    }
    for (uint8_t k = 0; k < N_DIM - 1; k++) {
        FOR_I_DIM {
            R[1 + i][3 + k] = t[k][i];
            L[3 + k][1 + i] = t[k][i];
        }
    }
}

/**
 * @brief Adaptive cutoff C_T from the troubled-cell measure sigma
 *        (Liang, Shyy & Fu 2025): 1e-10 near sigma_L, 1e-6 above sigma_U.
 */
KOKKOS_INLINE_FUNCTION
rtype adaptive_CT(const rtype sigma, const rtype sigma_L, const rtype sigma_U) {
    const rtype m = (sigma >= sigma_U) ? 1.0_r : Kokkos::fmin(1.0_r, Kokkos::fmax(0.0_r, (sigma - sigma_L) / (sigma_U - sigma_L)));
    const rtype g = (1.0_r - m) * (1.0_r - m) * (1.0_r + 2.0_r * m);
    const rtype psi = 10.0_r - 4.0_r * (1.0_r - g);
    return Kokkos::pow(10.0_r, -Kokkos::floor(psi));
}

} // namespace teno

#endif // TENO_H
