/**
 * @file conjugate3d_test.cpp
 * @brief Conjugate heat transfer in 3D: a curved interface is the same
 *        surface to the flow and to the solids.
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 */

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "comm.h"
#include "gmsh_fixtures.h"
#include "mesh.h"
#include "mesh_block.h"
#include "solver.h"
#include "test_fixtures.h"

namespace {

constexpr double R_MID = 1.25;

/**
 * @brief The spherical shell of gmsh_fixtures.h (hexahedra, r in [SHELL_R_IN, SHELL_R_OUT]) as a Gmsh 2.2 file
 *        whose inner half of the layers is gas (cell zone "gas") and outer half solid ("ring"), with face zones
 *        "inner", "solid_interface" (the sphere r = R_MID between them) and "outer", all of linear elements.
 */
std::string two_zone_shell(const int n, const int n_r) {
    const Shell shell_mesh = shell(n, n_r, false);
    std::ostringstream s;
    s.precision(17);
    s << "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$PhysicalNames\n5\n2 1 \"inner\"\n2 2 \"solid_interface\"\n"
      << "2 3 \"outer\"\n3 4 \"gas\"\n3 5 \"ring\"\n$EndPhysicalNames\n$Nodes\n" << shell_mesh.nodes.size() << "\n";
    for (size_t k = 0; k < shell_mesh.nodes.size(); k++) {
        s << k + 1 << " " << shell_mesh.nodes[k][0] << " " << shell_mesh.nodes[k][1] << " " << shell_mesh.nodes[k][2] << "\n";
    }
    std::vector<std::string> elements;
    const auto element = [&](const std::string & type, const int tag, const std::vector<uint32_t> & nodes) {
        std::string e = type + " 2 " + std::to_string(tag) + " " + std::to_string(tag);
        for (const uint32_t k : nodes) e += " " + std::to_string(k + 1);
        elements.push_back(e);
    };
    for (const Mesh::BoundaryFace & f : shell_mesh.faces) element("3", f.zone == "inner" ? 1 : 3, f.nodes);
    // The cells of each quadrilateral of the cubed sphere, layer by layer outward: the gas's outermost layer's
    // top faces (the hexahedron's nodes 4 to 7) are the interface
    for (size_t c = 0; c < shell_mesh.cells.size(); c++) {
        const int layer = int(c % size_t(n_r));
        const auto & v = shell_mesh.cells[c];
        element("5", layer < n_r / 2 ? 4 : 5, v);
        if (layer == n_r / 2 - 1) element("3", 2, {v[4], v[5], v[6], v[7]});
    }
    s << "$EndNodes\n$Elements\n" << elements.size() << "\n";
    for (size_t k = 0; k < elements.size(); k++) s << k + 1 << " " << elements[k] << "\n";
    s << "$EndElements\n";
    return s.str();
}

/** @brief Gas at rest in the inner shell beside the solid outer shell, with the three spheres projected. */
std::string shell_case(const std::string & mesh) {
    std::ostringstream s;
    s << "[run]\nn_steps = 1\ncfl = 0.8\n[mesh]\ntype = \"file\"\nfilename = \"" << mesh << "\"\n";
    for (const auto & [zone, r] : {std::pair<const char *, double>{"inner", SHELL_R_IN}, {"solid_interface", R_MID},
                                   {"outer", SHELL_R_OUT}}) {
        s << "[[mesh.curved]]\nzone = \"" << zone << "\"\ntype = \"sphere\"\ncenter = [0.0, 0.0, 0.0]\nradius = " << r
          << "\nfilled = false\n";
    }
    s << "[initialize]\ntype = \"constant\"\nu = [0.0, 0.0, 0.0]\np = 1.0\nT = 1.0\n"
      << "[[boundaries]]\nname = \"inner\"\ntype = \"wall_isothermal\"\nT = 1.5\n"
      << "[numerics.face_reconstruction]\ntype = \"MUSCL\"\n[physics]\ntype = \"navier_stokes\"\ngamma = 1.4\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\nmu = 0.05\nPr = 0.7\n"
      << "[[materials]]\nname = \"slab\"\ndensity = 1.0\nspecific_heat = 1.0\nconductivity = 0.5\n"
      << "[[solids]]\nzone = \"ring\"\nmaterial = \"slab\"\ninitial_temperature = 1.0\n"
      << "[[solid_boundaries]]\nname = \"outer\"\ntype = \"fixed_temperature\"\ntemperature = 1.0\n"
      << "[output]\ncheck_interval = 1000000\n";
    return s.str();
}

/** @brief Total volume of a mesh's owned cells, and the length of the area vectors of its interface faces of owned cells. */
std::array<double, 2> volume_and_interface(const Mesh & m, const bool distributed) {
    std::array<double, 2> out = {0.0, 0.0};
    for (uint32_t c = 0; c < m.n_owned(); c++) out[0] += double(m.h_cell_volume(c));
    for (const FaceZone & zone : m.h_face_zones()) {
        if (zone.get_name() != SOLID_INTERFACE_ZONE) continue;
        for (uint32_t k = 0; k < zone.n_faces(); k++) {
            const uint32_t f = zone.h_faces(k);
            if (static_cast<uint32_t>(m.h_cells_of_face(f, 0)) < m.n_owned()) out[1] += double(m.h_face_area(f));
        }
    }
    if (distributed) {
        for (double & v : out) v = comm::allreduce(v, comm::Op::SUM);
    }
    return out;
}

} // namespace

// The sphere between gas and solid is curved on both sides: the gas and the
// solid fill the exact shells, to roundoff,
// and the interface faces have the same area vectors on either side, those
// of the curved faces, so the heat flux one side computes from a face's area
// is the other side's. Straight solid faces (curved geometry applied to the
// flow alone) leave the solid the faceted shell's volume, 1.7e-2 short, and
// the interface the flat faces' areas, 5.6e-3 short, on 8 x 8 faces per cube face.
TEST(Conjugate3DTest, CurvedInterfaceIsTheSameSurfaceOnBothSides) {
    const std::string mesh = write_temp_shared("mallard_cht3d_shell.msh", two_zone_shell(8, 4));
    Solver solver;
    ASSERT_EQ(solver.init(parse_toml(shell_case(mesh))), 0);
    const auto gas = volume_and_interface(*solver.get_mesh(), solver.is_distributed());
    const auto solid = volume_and_interface(solver.get_conjugate()->solid().get_mesh(), solver.is_distributed());
    const auto ball = [](const double r) { return 4.0 / 3.0 * M_PI * r * r * r; };
    const double V_gas = ball(R_MID) - ball(SHELL_R_IN), V_solid = ball(SHELL_R_OUT) - ball(R_MID);
    std::cout << "volume errors " << gas[0] / V_gas - 1.0 << ", " << solid[0] / V_solid - 1.0 << "; interface areas "
              << gas[1] << ", " << solid[1] << " (sphere " << 4.0 * M_PI * R_MID * R_MID << ")" << std::endl;
    EXPECT_NEAR(gas[0], V_gas, 1e-12 * V_gas);
    EXPECT_NEAR(solid[0], V_solid, 1e-12 * V_solid);
    EXPECT_NEAR(solid[1], gas[1], 1e-13 * gas[1]);
}
