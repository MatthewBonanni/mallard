/**
 * @file remap.h
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Conservative, high-order remap of cell averages between meshes:
 *        each source cell's least-squares polynomial integrated exactly over
 *        its intersections with the target cells (see docs/design/remap.md).
 * @version 0.1
 * @date 2026-10-15
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#ifndef REMAP_H
#define REMAP_H

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "input.h"

#include "box_tree.h"
#include "data_writer.h"
#include "overlap.h"

class ConjugateHeatTransfer;
class Mesh;

namespace remap {

constexpr uint8_t MAX_DEGREE = 5;

struct Options {
    uint8_t degree = 2;         // of the source polynomials
    bool limit = true;          // keep them within the averages of their vertex neighbors
    bool axisymmetric = false;  // averages weighted by r = y, as cell_measure
};

/** @brief What a remap did, summed over the ranks' owned cells. */
struct Report {
    uint64_t n_source = 0, n_target = 0;
    uint64_t n_partial = 0;      // target cells the source mesh covers only in part
    uint64_t n_nearest = 0;      // target cells it misses, which take the nearest source cell's average
    double max_uncovered = 0.0;  // largest uncovered fraction of a target cell
    uint64_t n_reduced = 0;      // fitted source cells whose stencils allowed only a lower degree
    uint64_t n_limited = 0;      // fitted source cells whose polynomials the limiter scaled down
    std::vector<double> source_total, target_total;  // integral of each variable
    std::vector<double> source_magnitude;            // integral of its magnitude
};

/** @brief Halo layers a source mesh needs for polynomials of this degree. */
int halo_layers(uint8_t degree);

/**
 * @brief The source mesh described by the [mesh] table and [[periodic]]
 *        entries of input, partitioned over the ranks, with halo_layers(degree)
 *        layers (collective): the flow's cells alone when the run has solids.
 */
std::shared_ptr<Mesh> source_mesh(const Input & input, uint8_t degree, const ConjugateHeatTransfer * solids = nullptr);

/**
 * @brief Cell averages on a source mesh (owned cells and halo), as
 *        polynomials of the cells the rank owns. A cell's polynomial is
 *        fitted the first time a target cell cuts it: a source cell wholly
 *        inside one target cell contributes its average and measure alone.
 */
class Source {
    public:
        /**
         * @param values [variable][local cell] averages on every local cell.
         * @param groups Per variable, a group id: variables of the same group
         *        (>= 0) share one limiter factor, so that linear relations
         *        between them (e.g. sum of rho Y_k = rho) survive; -1 alone.
         */
        Source(std::shared_ptr<const Mesh> mesh, const std::vector<std::vector<double>> & values,
               const std::vector<int> & groups, const Options & options);

        /**
         * @brief Averages [variable][cell] of the first n cells of target
         *        (collective): the integral of the source polynomials over
         *        each target cell's intersection with the source cells, over
         *        the measure of that intersection. Target cells outside the
         *        source mesh take the average of the source cell with the
         *        nearest centroid.
         */
        std::vector<std::vector<double>> to(const Mesh & target, uint32_t n, Report & report) const;

    private:
        /** @brief Weighted measure and integrals of every variable over simplices inside owned cell c. */
        void integrate(uint32_t c, const std::vector<overlap::Simplex> & simplices, double * out) const;
        /** @brief Fits the polynomials of the owned cells marked in need that have none yet. */
        void fit(const std::vector<uint8_t> & need) const;
        void fit(uint32_t c) const;
        void limit(uint32_t c) const;
        void monomials(uint32_t c, const overlap::Point & x, double * phi) const;

        std::shared_ptr<const Mesh> mesh;
        VertexNeighbors neighbors;  // fit and limit read them from threads
        Options options;
        uint32_t n_owned = 0, n_vars = 0, n_max = 0;  // n_max: monomials of options.degree, constant included
        std::vector<std::array<uint8_t, 3>> exponents;  // monomial l, constant first, by total degree
        std::vector<overlap::Point> center;   // [local cell] centroid (weighted)
        std::vector<double> size;             // [local cell] measure^(1/N_DIM)
        std::vector<double> measure;          // [local cell] weighted measure
        std::vector<double> moments;          // [local cell][n_max] means of ((x - center) / size)^l
        std::vector<std::vector<double>> values;  // [var][local cell] averages
        std::vector<int> groups;                  // [var] limiter group
        mutable std::vector<uint8_t> fitted;      // [owned cell]
        mutable std::vector<uint8_t> degree;      // [owned cell], once fitted
        mutable std::vector<double> coefficients;  // [owned cell][var][n_max], constant slot unused
        BoxTree tree;
        std::vector<overlap::Region> regions;  // [owned cell]
        mutable uint64_t n_reduced = 0, n_limited = 0;
};

/** @brief The source of cell averages [variable][global cell] in source's global cell order. */
Source global_source(std::shared_ptr<const Mesh> source, const std::vector<std::vector<double>> & values,
                     const std::vector<int> & groups, const Options & options);

/**
 * @brief field remapped onto target's owned cells (collective): [variable][global cell] in target's global
 *        cell order, zero where another rank owns the cell.
 */
std::vector<std::vector<double>> remap_global(const Source & field, const Mesh & target, Report & report);

/** @brief remap_global of global_source(source, values, groups, options). */
std::vector<std::vector<double>> remap_global(std::shared_ptr<const Mesh> source,
                                              const std::vector<std::vector<double>> & values,
                                              const std::vector<int> & groups, const Options & options,
                                              const Mesh & target, Report & report);

/** @brief Reads the keys of [initialize] type = "remap" and of its source mesh, without either file. */
void read(const Input & input);

/**
 * @brief The restart file named by [initialize] file, on the source mesh of
 *        [initialize.mesh] (and [[initialize.periodic]], else the run's
 *        [[periodic]]), remapped to every local cell of target: variables,
 *        step, time and attributes; no face records (collective). With solids,
 *        the source mesh is the flow's part of [initialize.mesh].
 */
RestartData remap_restart(const Input & input, const Mesh & target, bool axisymmetric, Report & report,
                          const ConjugateHeatTransfer * solids = nullptr);

/** @brief Text of a report for the run log. */
std::string describe(const Report & report, const std::vector<std::string> & names);

} // namespace remap

#endif // REMAP_H
