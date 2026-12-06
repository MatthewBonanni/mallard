/**
 * @file data_writer_hdf5.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief HDF5 solution output with XDMF indexes for ParaView.
 * @version 0.5
 * @date 2026-10-04
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include "data_writer.h"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <mutex>
#include <sstream>

#include "comm.h"
#include "common_io.h"
#include "compression.h"
#include "file_format.h"
#include "hdf5_util.h"
#include "node_projection.h"
#include "provenance.h"

namespace {

std::string mesh_file(const std::string & prefix) { return prefix + "_mesh.h5"; }

std::string file_name(const std::string & path) { return std::filesystem::path(path).filename().string(); }

void write_xdmf_file(const std::string & filename, const std::string & grids) {
    std::ofstream out(partial_name(filename));
    if (!out.good()) throw cannot_write("the XDMF file", filename);
    out << "<?xml version=\"1.0\" ?>\n"
        << provenance::xml_comment() << "\n"
        << "<!DOCTYPE Xdmf SYSTEM \"Xdmf.dtd\" []>\n"
        << "<Xdmf Version=\"3.0\">\n"
        << "  <Domain>\n"
        << grids << "  </Domain>\n"
        << "</Xdmf>\n";
    out.close();
    if (!out) throw cannot_write("the XDMF file", filename);
    publish_file("the XDMF file", filename);
}

} // namespace

std::string DataWriter::xdmf_grid(const std::string & stem, const IndexEntry & entry, const std::string & indent) const {
    const std::string mesh_h5 = file_name(mesh_file(prefix));
    const std::string data_h5 = file_name(stem) + ".h5";
    const std::string real = "NumberType=\"Float\" Precision=\"" + std::to_string(sizeof(rtype)) + "\" Format=\"HDF\"";
    const uint64_t n_cells = cell_order.n_global();
    std::ostringstream out;
    out << std::setprecision(std::numeric_limits<double>::max_digits10);
    out << indent << "<Grid Name=\"" << file_name(stem) << "\" GridType=\"Uniform\">\n"
        << indent << "  <Time Value=\"" << entry.t << "\"/>\n";
    if (entry.step >= 0) out << indent << "  <Information Name=\"step\" Value=\"" << entry.step << "\"/>\n";
    out << indent << "  <Topology TopologyType=\"Mixed\" NumberOfElements=\"" << n_cells << "\">\n"
        << indent << "    <DataItem Dimensions=\"" << hdf5_topology_size
        << "\" NumberType=\"Int\" Precision=\"8\" Format=\"HDF\">" << mesh_h5 << ":/cells/topology</DataItem>\n"
        << indent << "  </Topology>\n"
        << indent << "  <Geometry GeometryType=\"" << (N_DIM == 2 ? "XY" : "XYZ") << "\">\n"
        << indent << "    <DataItem Dimensions=\"" << hdf5_n_nodes << " " << N_DIM << "\" " << real << ">" << mesh_h5
        << ":/nodes/coordinates</DataItem>\n"
        << indent << "  </Geometry>\n";
    for (const auto & field : fields) {
        const bool is_vector = field.n_vtk_components() > 1;
        out << indent << "  <Attribute Name=\"" << field.name << "\" AttributeType=\""
            << (is_vector ? "Vector" : "Scalar") << "\" Center=\"Cell\">\n"
            << indent << "    <Information Name=\"units\" Value=\"" << field_units::xml_escape(field.description.units())
            << "\"/>\n"
            << indent << "    <Information Name=\"long_name\" Value=\""
            << field_units::xml_escape(field.description.long_name) << "\"/>\n";
        if (const std::string methods = cell_methods(field.name); !methods.empty()) {
            out << indent << "    <Information Name=\"cell_methods\" Value=\"" << methods << "\"/>\n";
        }
        out << indent << "    <DataItem Dimensions=\"" << n_cells << (is_vector ? " 3" : "") << "\" " << real << ">"
            << data_h5 << ":/fields/" << field.name << "</DataItem>\n"
            << indent << "  </Attribute>\n";
    }
    for (const auto & field : node_fields) {
        const bool is_vector = field.n_vtk_components() > 1;
        out << indent << "  <Attribute Name=\"" << field.name << "\" AttributeType=\""
            << (is_vector ? "Vector" : "Scalar") << "\" Center=\"Node\">\n"
            << indent << "    <Information Name=\"units\" Value=\"" << field_units::xml_escape(field.description.units())
            << "\"/>\n"
            << indent << "    <Information Name=\"long_name\" Value=\""
            << field_units::xml_escape(field.description.long_name) << "\"/>\n"
            << indent << "    <Information Name=\"" << continuity::KEY << "\" Value=\"" << continuity::C0 << "\"/>\n"
            << indent << "    <DataItem Dimensions=\"" << hdf5_n_nodes << (is_vector ? " 3" : "") << "\" " << real << ">"
            << data_h5 << ":/fields/" << field.name << "</DataItem>\n"
            << indent << "  </Attribute>\n";
    }
    out << indent << "</Grid>\n";
    return out.str();
}

void DataWriter::write_xdmf(const std::string & stem, const Index & series) const {
    write_xdmf_file(stem + ".xmf", xdmf_grid(stem, series.back(), "    "));
    std::string grids =
        "    <Grid Name=\"" + file_name(prefix) + "\" GridType=\"Collection\" CollectionType=\"Temporal\">\n";
    for (const auto & e : series) {
        grids += xdmf_grid(std::filesystem::path(e.file).replace_extension().string(), e, "      ");
    }
    grids += "    </Grid>\n";
    write_xdmf_file(prefix + ".xmf", grids);
}

void DataWriter::resume_xdmf(rtype t) {
    // Keep the snapshots of the previous run's series up to the restart time
    std::ifstream in(prefix + ".xmf");
    const std::filesystem::path dir = std::filesystem::path(prefix).parent_path();
    // Each uniform grid: its time, step (if recorded) and the file of its fields
    std::string line;
    bool in_grid = false;
    IndexEntry entry;
    while (std::getline(in, line)) {
        if (line.find("<Grid Name=\"") != std::string::npos && line.find("GridType=\"Uniform\"") != std::string::npos) {
            in_grid = true;
            entry = IndexEntry{};
            continue;
        }
        if (!in_grid) continue;
        if (const size_t a = line.find("<Time Value=\""); a != std::string::npos) {
            entry.t = std::stod(line.substr(a + 13));
        } else if (const size_t s = line.find("<Information Name=\"step\" Value=\""); s != std::string::npos) {
            entry.step = std::stoll(line.substr(s + sizeof("<Information Name=\"step\" Value=\"") - 1));
        } else if (const size_t f = line.find(":/fields/"); f != std::string::npos && entry.file.empty()) {
            const size_t start = line.rfind('>', f) + 1;
            entry.file = (dir / line.substr(start, f - start)).string();
        } else if (line.find("</Grid>") != std::string::npos) {
            in_grid = false;
            if (!entry.file.empty() && entry.t <= static_cast<double>(t) * (1.0 + 1.0e-12) + 1.0e-300) {
                history.push_back(entry);
            }
        }
    }
}

#ifdef Mallard_HAS_HDF5

using namespace h5;

namespace {

constexpr const char * MESH_FORMAT = "mallard-solution-mesh";
constexpr const char * SOLUTION_FORMAT = "mallard-solution";

/** @brief XDMF code of a cell in a Mixed topology, by node count. */
uint64_t xdmf_type(uint32_t n_nodes) {
    if (N_DIM == 2 && n_nodes == 3) return 4;  // Triangle
    if (N_DIM == 2 && n_nodes == 4) return 5;  // Quadrilateral
    if (N_DIM == 3 && n_nodes == 4) return 6;  // Tetrahedron
    if (N_DIM == 3 && n_nodes == 5) return 7;  // Pyramid
    if (N_DIM == 3 && n_nodes == 6) return 8;  // Wedge
    if (N_DIM == 3 && n_nodes == 8) return 9;  // Hexahedron
    throw std::runtime_error("DataWriter: no XDMF cell type for a " + std::to_string(N_DIM) + "D cell with " +
                             std::to_string(n_nodes) + " nodes.");
}

} // namespace

bool have_hdf5_deflate() {
    const std::lock_guard<std::mutex> lock(h5::mutex());
    return H5Zfilter_avail(H5Z_FILTER_DEFLATE) > 0 && H5Zfilter_avail(H5Z_FILTER_SHUFFLE) > 0;
}

// Serial runs on several ranks (tests) hold the whole mesh on every rank: the root writes alone
void DataWriter::write_hdf5_mesh() {
    const std::lock_guard<std::mutex> lock(h5::mutex());
    hdf5_mesh_written = true;
    const bool distributed = mesh->n_global_cells > 0;
    const uint32_t n_owned = mesh->n_owned();
    const uint64_t n_cells = distributed ? mesh->n_global_cells : mesh->n_cells;
    const uint64_t n_nodes = distributed ? mesh->n_global_nodes : mesh->n_nodes;
    auto global_node = [&](uint32_t n) { return distributed ? mesh->h_global_node_id[n] : uint64_t(n); };

    // Owned cells as XDMF Mixed records (type, then nodes in VTK order), and the nodes they use
    std::vector<uint64_t> cell_ids(n_owned), offsets{0}, topology;
    std::vector<bool> used(mesh->n_nodes, false);
    for (uint32_t i = 0; i < n_owned; i++) {
        cell_ids[i] = mesh->h_global_cell(i);
        const uint32_t n = mesh->h_n_nodes_of_cell(i);
        topology.push_back(xdmf_type(n));
        for (uint32_t k = 0; k < n; k++) {
            const uint32_t node = mesh->h_node_of_cell(i, vtk_local_node(n, k));
            topology.push_back(global_node(node));
            used[node] = true;
        }
        offsets.push_back(topology.size());
    }
    cell_order = GlobalOrder(cell_ids, n_cells, distributed);
    const auto [block_offsets, block_topology] = cell_order.gather_csr(offsets, topology);

    std::vector<uint64_t> node_ids;
    std::vector<rtype> coords;
    hdf5_nodes.clear();
    for (uint32_t n = 0; n < mesh->n_nodes; n++) {
        if (!used[n]) continue;
        hdf5_nodes.push_back(n);
        node_ids.push_back(global_node(n));
        FOR_I_DIM coords.push_back(mesh->h_node_coords(n, i));
    }
    hdf5_node_order = GlobalOrder(node_ids, n_nodes, distributed);
    const GlobalOrder & node_order = hdf5_node_order;
    const std::vector<rtype> block_coords = node_order.gather<rtype>(coords, N_DIM);

    // This rank's records follow those of the lower ranks; the last rank closes the offsets
    uint64_t first = 0, total = block_topology.size();
    bool last = true;
    if (distributed) {
        const std::vector<uint64_t> sizes = comm::allgatherv(std::vector<uint64_t>{total});
        total = 0;
        for (int r = 0; r < comm::size(); r++) {
            if (r < comm::rank()) first += sizes[static_cast<size_t>(r)];
            total += sizes[static_cast<size_t>(r)];
        }
        last = comm::rank() == comm::size() - 1;
    }
    hdf5_n_nodes = n_nodes;
    hdf5_topology_size = total;
    std::vector<int64_t> starts(cell_order.size() + (last ? 1 : 0));
    for (size_t i = 0; i < starts.size(); i++) starts[i] = int64_t(first + block_offsets[i]);
    const std::vector<int64_t> records(block_topology.begin(), block_topology.end());

    const std::string filename = mesh_file(prefix);
    if (hdf5_reuse_mesh) {
        // A continued series: the mesh file its snapshots name is the run's mesh
        int32_t same = 1;
        if (comm::is_root()) {
            Handle file(H5Fopen(filename.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Fclose, "opening " + filename);
            same = h5::n_rows(file, "nodes/coordinates") == n_nodes && h5::n_rows(file, "cells/topology") == total;
        }
        if (distributed && comm::size() > 1) same = comm::allreduce(same, comm::Op::MIN);
        if (!same) {
            throw std::runtime_error("DataWriter: " + filename +
                                     " holds another mesh than the series continued; move the series away to start a new one.");
        }
        return;
    }
    const std::string & provenance = provenance::json();
    const bool deflate = compression == Compression::ZLIB;
    Handle fapl(file_access(distributed), H5Pclose, "H5Pcreate");
    Handle fcpl(file_creation(fapl, provenance.size()), H5Pclose, "H5Pcreate");
    Handle dxpl(transfer(distributed), H5Pclose, "H5Pcreate");
    Handle file(H5Fcreate(partial_name(filename).c_str(), H5F_ACC_TRUNC, fcpl, fapl), H5Fclose,
                "creating " + filename);
    {
        Handle root(H5Gopen2(file, "/", H5P_DEFAULT), H5Gclose, "H5Gopen2");
        write_strings_attribute(root, provenance::ATTRIBUTE, {provenance});
        write_strings_attribute(root, "format", {MESH_FORMAT});
        write_int_attribute(root, "version", static_cast<int>(file_format::HDF5_OUTPUT.version));
        write_int_attribute(root, "dimension", N_DIM);
    }
    {
        Handle group(H5Gcreate2(file, "nodes", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Gclose, "H5Gcreate2");
        write_dataset(group, "coordinates", n_nodes, N_DIM, node_order.first(), node_order.size(), block_coords.data(),
                      dxpl, deflate, !distributed, io_threads);
        annotate(group, "coordinates", FieldDescription{dim::length, "node coordinates", "", ""});
    }
    {
        Handle group(H5Gcreate2(file, "cells", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Gclose, "H5Gcreate2");
        write_dataset(group, "offsets", n_cells + 1, 1, cell_order.first(), starts.size(), starts.data(), dxpl, deflate,
                      !distributed, io_threads);
        write_dataset(group, "topology", total, 1, first, records.size(), records.data(), dxpl, deflate, !distributed,
                      io_threads);
    }
}

void DataWriter::write_hdf5(const std::string & stem, const Block & meta, const Values & snapshot) {
    const std::lock_guard<std::mutex> lock(h5::mutex());
    const bool distributed = mesh->n_global_cells > 0;
    const uint32_t n_owned = mesh->n_owned();
    uint32_t width = 0;
    for (const auto & field : fields) width += field.n_vtk_components();
    std::vector<rtype> values(size_t(n_owned) * width);
    size_t at = 0;
    for (uint32_t i = 0; i < n_owned; i++) {
        for (size_t f = 0; f < fields.size(); f++) {
            const uint32_t n_comp = fields[f].n_vtk_components();
            for (uint32_t k = 0; k < n_comp; k++) values[at++] = snapshot[f][size_t(i) * n_comp + k];
        }
    }
    if (relative_error > 0.0) compression::round_to_relative_error(values, relative_error);
    const std::vector<rtype> block = cell_order.gather<rtype>(values, width);
    const uint64_t n = cell_order.size();

    const std::string & provenance = provenance::json();
    const bool deflate = compression == Compression::ZLIB;
    const std::string filename = stem + ".h5";
    Handle fapl(file_access(distributed), H5Pclose, "H5Pcreate");
    Handle fcpl(file_creation(fapl, provenance.size()), H5Pclose, "H5Pcreate");
    Handle dxpl(transfer(distributed), H5Pclose, "H5Pcreate");
    Handle file(H5Fcreate(partial_name(filename).c_str(), H5F_ACC_TRUNC, fcpl, fapl), H5Fclose,
                "creating " + filename);
    {
        Handle root(H5Gopen2(file, "/", H5P_DEFAULT), H5Gclose, "H5Gopen2");
        write_strings_attribute(root, provenance::ATTRIBUTE, {provenance});
        write_strings_attribute(root, "format", {SOLUTION_FORMAT});
        write_int_attribute(root, "version", static_cast<int>(file_format::HDF5_OUTPUT.version));
        write_int_attribute(root, "dimension", N_DIM);
        write_attribute(root, "step", static_cast<uint64_t>(meta.step));
        write_attribute(root, "time", meta.time);
        write_strings_attribute(root, "mesh", {file_name(mesh_file(prefix))});
        if (!meta.continuity.empty()) write_strings_attribute(root, continuity::KEY.c_str(), {meta.continuity});
    }
    if (snapshot_blocks) {
        const std::string text = meta.json();
        put_string_row(file, snapshot_block::DATASET, 1, 0, comm::is_root() || !distributed, text,
                       snapshot_block::dataset_width(text.size()), dxpl);
    }
    Handle group(H5Gcreate2(file, "fields", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Gclose, "H5Gcreate2");
    std::vector<rtype> column;
    uint32_t c0 = 0;
    for (const auto & field : fields) {
        const uint32_t n_comp = field.n_vtk_components();
        column.resize(n * n_comp);
        for (uint64_t row = 0; row < n; row++) {
            for (uint32_t k = 0; k < n_comp; k++) column[row * n_comp + k] = block[row * width + c0 + k];
        }
        write_dataset(group, field.name.c_str(), cell_order.n_global(), int(n_comp), cell_order.first(), n,
                      column.data(), dxpl, deflate, !distributed, io_threads);
        annotate(group, field.name, field.description);
        h5::cell_methods(group, field.name, cell_methods(field.name));
        c0 += n_comp;
    }
    for (size_t f = 0; f < node_fields.size(); f++) {
        const Field & field = node_fields[f];
        const uint32_t n_comp = field.n_vtk_components();
        std::vector<rtype> local = at_nodes(field, snapshot[fields.size() + f], hdf5_nodes);
        if (relative_error > 0.0) compression::round_to_relative_error(local, relative_error);
        const std::vector<rtype> nodal = hdf5_node_order.gather<rtype>(local, n_comp);
        write_dataset(group, field.name.c_str(), hdf5_n_nodes, int(n_comp), hdf5_node_order.first(),
                      hdf5_node_order.size(), nodal.data(), dxpl, deflate, !distributed, io_threads);
        annotate(group, field.name, field.description);
        snapshot_block::Field point{field.name, "", "", "", 0.0, snapshot_block::value::POINT_VALUE, {}};
        if (snapshot_blocks) h5::cell_methods(group, field.name, snapshot_block::cell_methods(point));
    }
}

#else

bool have_hdf5_deflate() { return false; }

void DataWriter::write_hdf5_mesh() { throw std::logic_error("DataWriter: HDF5 output without HDF5"); }

void DataWriter::write_hdf5(const std::string &, const Block &, const Values &) {
    throw std::logic_error("DataWriter: HDF5 output without HDF5");
}

#endif
