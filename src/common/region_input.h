/**
 * @file region_input.h
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Regions read from input tables: named regions, regions of the mesh,
 *        and the regions a run uses.
 * @version 0.1
 * @date 2026-11-04
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#ifndef REGION_INPUT_H
#define REGION_INPUT_H

#include <array>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "cell_fields.h"
#include "input.h"
#include "region.h"

namespace region {

class MovingFractions;

/**
 * @brief What a region may refer to besides [regions]: the mesh, whose
 *        boundary zones, cell zones and whole domain are regions by name.
 */
struct MeshRegions {
    const Mesh * mesh = nullptr;
    std::vector<std::string> boundary_zones;  // every rank's, sorted
    std::vector<std::string> cell_zones;
    std::array<std::array<double, 3>, 2> domain = {};  // a box around the owned cells of every rank
    std::vector<std::array<double, 3>> translations;   // of the periodic lattice's directions (0 for the rotation's)
    int rotation = -1;                                  // the direction that rotates, or -1
    double angle = 0.0;                                 // its angle (degrees) about axis through center
    std::array<double, 3> center = {0.0, 0.0, 0.0}, axis = {0.0, 0.0, 1.0};
    bool any_cell_zone = false;  // without the mesh: any other name may be a cell zone of the mesh file

    MeshRegions() = default;
    /** @brief The automatic regions of the mesh. Collective. */
    explicit MeshRegions(const Mesh & mesh);

    /**
     * @brief Before the mesh is read: its boundary zones (those of the
     *        input's conditions), and any other name a cell zone, so that
     *        the regions' keys are read and checked. Surfaces count as
     *        closed, and nothing wraps across periodic boundaries; the mesh
     *        decides those.
     */
    static MeshRegions without_mesh(std::vector<std::string> boundary_zones);

    /** @brief The automatic region names: domain, the boundary zones, the cell zones. */
    std::vector<std::string> names() const;

    /** @brief Whether the faces of the zones form closed surfaces (2D: curves). Collective. */
    bool closed(const std::vector<std::string> & zones) const;
};

/**
 * @brief The [regions] table of an input (named regions), or null without one.
 */
const Input * named_regions(const Input & input);

/**
 * @brief The definition of a region from its input table. See docs/input.md.
 * @param value The region's table, or the name of one in names or of an
 *        automatic region of the mesh; the parts of booleans may be names too.
 * @param where Its place in the input, for error messages.
 * @param names The named regions (named_regions of the input), or null.
 * @param mesh The automatic regions, or null for none. Parsing a region of
 *        the mesh is collective.
 */
Definition parse(const Input & value, const std::string & where, const Input * names = nullptr,
                 const MeshRegions * mesh = nullptr);

/** @brief The region of parse. */
Region read(const Input & value, const std::string & where, const Input * names = nullptr,
            const MeshRegions * mesh = nullptr);

/** @brief The boundary of a filled region, as {type = "boundary", of = ...} gives it. */
Region boundary(const Region & filled);

/** @brief Whether a region holds an open surface from an STL or OBJ file (only ever a surface or curve region). */
bool open_surface(const Region & region);

/** @brief An error unless the region given at where has the dimension of the mesh (a volume, or an area in 2D). */
void require_full_dimension(const Region & region, const Input & value, const std::string & where);

/**
 * @brief Whether a condition or isosurface field anywhere in the input reads
 *        CONDITION_GRADIENT_FIELDS, without counting any key as read: the
 *        vertex neighbors of their cells then need velocity gradients too.
 */
bool conditions_read_gradients(const Input & input);

/** @brief The cells of the mesh a region covers (increasing) and its fractions there: the nonzero ones of cell_fractions. */
struct CellFractions {
    std::vector<uint32_t> cells;
    std::vector<double> values;
};

/**
 * @brief The regions that the region keys of a run give on its mesh. A named
 *        region is parsed, and its volume fractions computed, once for all
 *        the keys that name it. The mesh's boundary zones, cell zones and
 *        domain are regions by name too.
 */
class Regions {
    public:
        /**
         * @brief Reads [regions] of input lazily: names nothing refers to stay
         *        unused keys. A name of [regions] that is also a region of the
         *        mesh is an error. Collective.
         */
        Regions(const Input & input, const Mesh & mesh);

        /** @brief Before the mesh is read (MeshRegions::without_mesh): get() only. */
        Regions(const Input & input, MeshRegions automatic);

        /** @brief The region a key gives: an inline table or a name. Collective. */
        const Region & get(const Input & value, const std::string & where);

        /** @brief The cells it covers, with its fractions there, kept for every key that names it. Collective. */
        const CellFractions & cells(const Input & value, const std::string & where);

        /** @brief Its volume fractions in every cell of the mesh (see cell_fractions), from cells(). Collective. */
        std::vector<double> fractions(const Input & value, const std::string & where);

        /**
         * @brief The fractions of a moving filled region (or one of the
         *        solution) on mesh, with the levels of its conditions on
         *        fields: one for every key whose region has its definition, so
         *        that its consumers place it once per time. Collective.
         */
        std::shared_ptr<const MovingFractions> moving(const Mesh & mesh, const Region & region,
                                                      const std::vector<std::string> & species, const CellFields & fields);

        /** @brief The regions the run uses, in the order of first use: by name, or by the key of inline ones. */
        std::vector<std::pair<std::string, const Region *>> used() const;

        /** @brief The regions of the mesh. */
        const MeshRegions & automatic() const { return m_automatic; }

    private:
        struct Entry {
            Region region;
            std::optional<CellFractions> cells;  // until asked for
            std::string label;
        };
        Entry & entry(const Input & value, const std::string & where);

        const Input * m_names;
        const Mesh * m_mesh;
        MeshRegions m_automatic;
        std::vector<std::unique_ptr<Entry>> m_entries;
        std::map<std::string, size_t> m_by_name;  // names, and the keys of inline regions
        std::map<std::pair<const Mesh *, std::string>, std::shared_ptr<const MovingFractions>> m_moving;  // by definition
};

} // namespace region

#endif // REGION_INPUT_H
