/**
 * @file polyhedral_fixtures.h
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Polyhedral test meshes, written as OpenFOAM polyMesh directories and
 *        Fluent mesh files.
 * @version 0.12
 * @date 2026-12-07
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#ifndef POLYHEDRAL_FIXTURES_H
#define POLYHEDRAL_FIXTURES_H

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <string>
#include <tuple>
#include <vector>

/**
 * @brief The box [0, L]^3 as snappyHexMesh leaves a 2:1 refinement: n x n x n
 *        blocks (n even) in a checkerboard, blocks with i + j + k odd split
 *        into 8 hexahedra, the others whole, each a polyhedron of 26 nodes and
 *        24 quadrilateral faces (each side split in four by its neighbor's
 *        refinement, the boundary's too, so that opposite sides match for
 *        [[periodic]]). Interior nodes move by warp L sin(2 pi x / L)
 *        sin(2 pi y / L) sin(2 pi z / L) along each axis, which warps the faces
 *        out of their planes; boundary nodes stay. As OpenFOAM orders it:
 *        internal faces by owner then neighbor, then the patches left, right
 *        (x), bottom, top (y), back, front (z); each face's normal points out
 *        of its owner. 4.5 n^3 cells.
 */
struct CheckerboardMesh {
    struct Face {
        uint64_t owner, neighbor;  // neighbor: 0 on the boundary
        std::array<uint64_t, 4> nodes;
    };
    uint64_t n_cells = 0;
    std::vector<std::array<double, 3>> points;
    std::vector<Face> internal;
    std::array<std::vector<Face>, 6> patches;
    static constexpr const char * patch_names[6] = {"left", "right", "bottom", "top", "back", "front"};

    CheckerboardMesh(uint32_t n, double warp, double L = 1.0) {
        const uint32_t m = 2 * n;  // fine cells per side
        auto point = [&](uint32_t i, uint32_t j, uint32_t k) { return (uint64_t(i) * (m + 1) + j) * (m + 1) + k; };
        auto fine = [&](uint32_t i, uint32_t j, uint32_t k) { return (uint64_t(i) * m + j) * m + k; };
        std::vector<uint64_t> cell_of(uint64_t(m) * m * m);
        for (uint32_t I = 0; I < n; I++) {
            for (uint32_t J = 0; J < n; J++) {
                for (uint32_t K = 0; K < n; K++) {
                    const bool split = (I + J + K) % 2 == 1;
                    const uint64_t whole = n_cells;
                    if (!split) n_cells++;
                    for (uint32_t c = 0; c < 8; c++) {
                        cell_of[fine(2 * I + (c >> 2), 2 * J + ((c >> 1) & 1), 2 * K + (c & 1))] = split ? n_cells++ : whole;
                    }
                }
            }
        }
        for (uint32_t a = 0; a < 3; a++) {
            const uint32_t b = (a + 1) % 3, c = (a + 2) % 3;
            for (uint32_t s = 0; s <= m; s++) {
                for (uint32_t u = 0; u < m; u++) {
                    for (uint32_t v = 0; v < m; v++) {
                        // Corners counterclockwise about +a (e_b x e_c = e_a)
                        std::array<uint64_t, 4> nodes;
                        const uint32_t du[4] = {0, 1, 1, 0}, dv[4] = {0, 0, 1, 1};
                        for (size_t q = 0; q < 4; q++) {
                            std::array<uint32_t, 3> x{};
                            x[a] = s;
                            x[b] = u + du[q];
                            x[c] = v + dv[q];
                            nodes[q] = point(x[0], x[1], x[2]);
                        }
                        auto cell_at = [&](uint32_t t) {
                            std::array<uint32_t, 3> x{};
                            x[a] = t;
                            x[b] = u;
                            x[c] = v;
                            return cell_of[fine(x[0], x[1], x[2])];
                        };
                        std::array<uint64_t, 4> reversed = {nodes[0], nodes[3], nodes[2], nodes[1]};
                        if (s == 0) {
                            patches[2 * a].push_back({cell_at(0), 0, reversed});
                        } else if (s == m) {
                            patches[2 * a + 1].push_back({cell_at(m - 1), 0, nodes});
                        } else {
                            const uint64_t lo = cell_at(s - 1), hi = cell_at(s);
                            if (lo == hi) continue;
                            internal.push_back(lo < hi ? Face{lo, hi, nodes} : Face{hi, lo, reversed});
                        }
                    }
                }
            }
        }
        std::sort(internal.begin(), internal.end(), [](const Face & x, const Face & y) {
            return std::tie(x.owner, x.neighbor, x.nodes) < std::tie(y.owner, y.neighbor, y.nodes);
        });
        for (uint32_t i = 0; i <= m; i++) {
            for (uint32_t j = 0; j <= m; j++) {
                for (uint32_t k = 0; k <= m; k++) {
                    const double x[3] = {double(i) / m, double(j) / m, double(k) / m};
                    const double d = warp * std::sin(2.0 * M_PI * x[0]) * std::sin(2.0 * M_PI * x[1]) *
                                     std::sin(2.0 * M_PI * x[2]);
                    const bool boundary = i == 0 || j == 0 || k == 0 || i == m || j == m || k == m;
                    points.push_back({L * (x[0] + (boundary ? 0.0 : d)), L * (x[1] + (boundary ? 0.0 : d)),
                                      L * (x[2] + (boundary ? 0.0 : d))});
                }
            }
        }
    }

    std::vector<const Face *> faces() const {
        std::vector<const Face *> out;
        for (const Face & f : internal) out.push_back(&f);
        for (const auto & patch : patches) {
            for (const Face & f : patch) out.push_back(&f);
        }
        return out;
    }
};

/** @brief Write the checkerboard mesh (CheckerboardMesh) as an OpenFOAM polyMesh (ASCII); returns its number of cells. */
inline uint64_t write_checkerboard_polymesh(const std::filesystem::path & case_dir, uint32_t n, double warp,
                                            double L = 1.0) {
    const CheckerboardMesh mesh(n, warp, L);
    const std::filesystem::path dir = case_dir / "constant" / "polyMesh";
    std::filesystem::create_directories(dir);
    auto header = [](std::ofstream & out, const char * cls, const char * object) {
        out << "FoamFile\n{\n    version     2.0;\n    format      ascii;\n    class       " << cls
            << ";\n    location    \"constant/polyMesh\";\n    object      " << object << ";\n}\n\n";
    };
    {
        std::ofstream out(dir / "points");
        out.precision(17);
        header(out, "vectorField", "points");
        out << mesh.points.size() << "\n(\n";
        for (const auto & x : mesh.points) out << "(" << x[0] << " " << x[1] << " " << x[2] << ")\n";
        out << ")\n";
    }
    const std::vector<const CheckerboardMesh::Face *> faces = mesh.faces();
    {
        std::ofstream out(dir / "faces");
        header(out, "faceList", "faces");
        out << faces.size() << "\n(\n";
        for (const auto * f : faces) out << "4(" << f->nodes[0] << " " << f->nodes[1] << " " << f->nodes[2] << " " << f->nodes[3] << ")\n";
        out << ")\n";
    }
    {
        std::ofstream out(dir / "owner");
        header(out, "labelList", "owner");
        out << faces.size() << "\n(\n";
        for (const auto * f : faces) out << f->owner << "\n";
        out << ")\n";
    }
    {
        std::ofstream out(dir / "neighbour");
        header(out, "labelList", "neighbour");
        out << mesh.internal.size() << "\n(\n";
        for (const auto & f : mesh.internal) out << f.neighbor << "\n";
        out << ")\n";
    }
    {
        std::ofstream out(dir / "boundary");
        header(out, "polyBoundaryMesh", "boundary");
        out << "6\n(\n";
        uint64_t start = mesh.internal.size();
        for (size_t p = 0; p < 6; p++) {
            out << "    " << CheckerboardMesh::patch_names[p] << "\n    {\n        type            patch;\n        nFaces          "
                << mesh.patches[p].size() << ";\n        startFace       " << start << ";\n    }\n";
            start += mesh.patches[p].size();
        }
        out << ")\n";
    }
    return mesh.n_cells;
}

/**
 * @brief Write the checkerboard mesh (CheckerboardMesh) as a Fluent mesh file
 *        whose cell zone "fluid" is polyhedral: ASCII with a mixed cell section
 *        listing each cell's type (7 for the whole blocks, 4 for the
 *        hexahedra), or binary (double-precision nodes) with a cell section of
 *        type 7, as Fluent writes polyhedral meshes. Each face's normal points
 *        to its cell c1, away from c0 (Fluent's right-hand rule), or the other
 *        way if normal_into_c0. Returns the number of cells.
 */
inline uint64_t write_checkerboard_fluent(const std::filesystem::path & file, uint32_t n, double warp, bool binary,
                                          bool normal_into_c0 = false, double L = 1.0) {
    const CheckerboardMesh mesh(n, warp, L);
    std::filesystem::create_directories(file.parent_path());
    std::ofstream out(file, std::ios::binary);
    auto put = [&](auto value) { out.write(reinterpret_cast<const char *>(&value), sizeof(value)); };
    const uint64_t n_nodes = mesh.points.size(), n_faces = mesh.faces().size();
    out << std::hex << "(0 \"checkerboard of polyhedra\")\n(2 3)\n(10 (0 1 " << n_nodes << " 0 3))\n";
    if (binary) {
        out << "(3010 (1 1 " << n_nodes << " 1 3)(";
        for (const auto & x : mesh.points) {
            for (double v : x) put(v);
        }
        out << ")\nEnd of Binary Section   3010)\n";
    } else {
        out << "(10 (1 1 " << n_nodes << " 1 3)(\n" << std::setprecision(17) << std::defaultfloat;
        for (const auto & x : mesh.points) out << x[0] << " " << x[1] << " " << x[2] << "\n";
        out << std::hex << "))\n";
    }
    out << "(12 (0 1 " << mesh.n_cells << " 0 0))\n";
    if (binary) {
        out << "(12 (2 1 " << mesh.n_cells << " 1 7))\n";
    } else {
        std::vector<uint32_t> n_faces_of(mesh.n_cells, 0);
        for (const auto & f : mesh.internal) {
            n_faces_of[f.owner]++;
            n_faces_of[f.neighbor]++;
        }
        for (const auto & patch : mesh.patches) {
            for (const auto & f : patch) n_faces_of[f.owner]++;
        }
        out << "(12 (2 1 " << mesh.n_cells << " 1 0)(\n";
        for (uint64_t c = 0; c < mesh.n_cells; c++) out << (n_faces_of[c] == 6 ? 4 : 7) << (c % 16 == 15 ? "\n" : " ");
        out << "))\n";
    }
    out << "(13 (0 1 " << n_faces << " 0 0))\n";
    uint64_t first = 1;
    auto section = [&](uint32_t zone, int bc_type, const std::vector<CheckerboardMesh::Face> & faces, bool interior) {
        const uint64_t last = first + faces.size() - 1;
        out << (binary ? "(2013 (" : "(13 (") << zone << " " << first << " " << last << " " << bc_type << " 4)(";
        if (!binary) out << "\n";
        for (const auto & f : faces) {
            // The normal points out of the owner, which is c0, or c1 if normal_into_c0 (on the boundary: reversed)
            std::array<uint64_t, 4> nodes = f.nodes;
            int64_t c0 = int64_t(f.owner) + 1, c1 = interior ? int64_t(f.neighbor) + 1 : 0;
            if (normal_into_c0 && interior) std::swap(c0, c1);
            if (normal_into_c0 && !interior) nodes = {f.nodes[0], f.nodes[3], f.nodes[2], f.nodes[1]};
            if (binary) {
                for (uint64_t v : nodes) put(int32_t(v + 1));
                put(int32_t(c0));
                put(int32_t(c1));
            } else {
                out << nodes[0] + 1 << " " << nodes[1] + 1 << " " << nodes[2] + 1 << " " << nodes[3] + 1 << " " << c0
                    << " " << c1 << "\n";
            }
        }
        out << (binary ? ")\nEnd of Binary Section   2013)\n" : "))\n");
        first = last + 1;
    };
    section(3, 2, mesh.internal, true);
    for (uint32_t p = 0; p < 6; p++) section(4 + p, 3, mesh.patches[p], false);
    out << std::dec << "(45 (2 fluid fluid)())\n(45 (3 interior default-interior)())\n";
    for (uint32_t p = 0; p < 6; p++) out << "(45 (" << 4 + p << " wall " << CheckerboardMesh::patch_names[p] << ")())\n";
    return mesh.n_cells;
}

#endif // POLYHEDRAL_FIXTURES_H
