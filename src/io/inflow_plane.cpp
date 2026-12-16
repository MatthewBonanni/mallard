/**
 * @file inflow_plane.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Plane files of precursor inflows.
 * @version 0.1
 * @date 2026-12-02
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include "inflow_plane.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

#include "common_io.h"
#include "json.h"

namespace inflow_plane {

static_assert(std::endian::native == std::endian::little, "plane files store little-endian values");

double Grid::coordinate(const uint32_t d, const uint32_t i) const {
    if (n[d] <= 1) return lo[d];
    if (i + 1 == n[d]) return hi[d];
    return lo[d] + (hi[d] - lo[d]) * (double(i) / double(n[d] - 1));
}

bool Grid::same(const Grid & other) const {
    if (dim != other.dim || normal != other.normal || axes != other.axes || n != other.n) return false;
    double extent = 0.0;
    for (uint32_t d = 0; d < transverse(); d++) extent = std::max(extent, std::abs(hi[d] - lo[d]));
    const double tol = 1e-12 * std::max(extent, 1e-300);
    for (uint32_t d = 0; d < transverse(); d++) {
        if (std::abs(lo[d] - other.lo[d]) > tol || std::abs(hi[d] - other.hi[d]) > tol) return false;
    }
    return std::abs(position - other.position) <= tol;
}

std::string file_name(const std::string & dir, const uint64_t index) {
    std::ostringstream name;
    name << std::setw(6) << std::setfill('0') << index << EXTENSION;
    return (std::filesystem::path(dir) / name.str()).string();
}

void write(const std::string & file, const Plane & plane) {
    const Grid & g = plane.grid;
    if (plane.values.size() != g.points() * plane.fields.size()) {
        throw std::logic_error("inflow_plane::write: " + std::to_string(plane.values.size()) + " values for " +
                               std::to_string(g.points()) + " points and " + std::to_string(plane.fields.size()) +
                               " fields");
    }
    auto list = [&](auto values, auto item) {
        std::string s = "[";
        for (uint32_t d = 0; d < g.transverse(); d++) s += (d ? "," : "") + item(values[d]);
        return s + "]";
    };
    auto integer = [](uint32_t v) { return std::to_string(v); };
    auto real = [](double v) { return json::number(v); };
    std::string fields = "[";
    for (size_t k = 0; k < plane.fields.size(); k++) fields += (k ? "," : "") + json::quote(plane.fields[k]);
    fields += "]";
    const std::string header = json::Object()
                                   .add("dim", g.dim)
                                   .add("step", plane.step)
                                   .add("time", plane.time)
                                   .add("normal", g.normal)
                                   .add("position", g.position)
                                   .raw("axes", list(g.axes, integer))
                                   .raw("n", list(g.n, integer))
                                   .raw("lo", list(g.lo, real))
                                   .raw("hi", list(g.hi, real))
                                   .raw("fields", fields)
                                   .add("values", "float64 little-endian, (point, field)")
                                   .str();
    create_parent_directories("the plane file", file);
    {
        std::ofstream out(partial_name(file), std::ios::binary);
        if (!out) throw cannot_write("the plane file", partial_name(file));
        out << SCHEMA << " " << VERSION << "\n" << header << "\n";
        out.write(reinterpret_cast<const char *>(plane.values.data()),
                  static_cast<std::streamsize>(plane.values.size() * sizeof(double)));
        if (!out) throw cannot_write("the plane file", partial_name(file));
    }
    publish_file("the plane file", file);
}

Plane read(const std::string & file, const bool header_only) {
    std::ifstream in(file, std::ios::binary);
    if (!in) throw cannot_read("the plane file", file);
    auto fail = [&](const std::string & what) { return std::runtime_error(file + " is not a plane file: " + what + "."); };
    std::string first, header;
    std::getline(in, first);
    std::getline(in, header);
    std::istringstream schema(first);
    std::string name;
    int version = 0;
    schema >> name >> version;
    if (name != SCHEMA) throw fail("its first line is not \"" + std::string(SCHEMA) + " <version>\"");
    if (version != VERSION) {
        throw std::runtime_error(file + " is a plane file of version " + std::to_string(version) +
                                 ", which this Mallard does not read (it reads version " + std::to_string(VERSION) + ").");
    }
    json::Value h;
    try {
        h = json::parse(header);
    } catch (const std::exception & e) {
        throw fail(std::string("its header is not JSON (") + e.what() + ")");
    }
    Plane p;
    try {
        Grid & g = p.grid;
        g.dim = static_cast<uint32_t>(h["dim"].number);
        if (g.dim != 2 && g.dim != 3) throw fail("dim is not 2 or 3");
        p.step = static_cast<uint64_t>(h["step"].number);
        p.time = h["time"].number;
        g.normal = static_cast<uint32_t>(h["normal"].number);
        g.position = h["position"].number;
        for (const char * key : {"axes", "n", "lo", "hi"}) {
            if (h[key].array.size() != g.transverse()) throw fail(std::string(key) + " does not have dim - 1 entries");
        }
        for (uint32_t d = 0; d < g.transverse(); d++) {
            g.axes[d] = static_cast<uint32_t>(h["axes"].array[d].number);
            g.n[d] = static_cast<uint32_t>(h["n"].array[d].number);
            g.lo[d] = h["lo"].array[d].number;
            g.hi[d] = h["hi"].array[d].number;
            if (g.n[d] < 2) throw fail("a direction has fewer than 2 points");
        }
        for (const json::Value & f : h["fields"].array) p.fields.push_back(f.string);
    } catch (const std::out_of_range & e) {
        throw fail(std::string("its header lacks a key (") + e.what() + ")");
    }
    if (header_only) return p;
    p.values.resize(p.grid.points() * p.fields.size());
    in.read(reinterpret_cast<char *>(p.values.data()), static_cast<std::streamsize>(p.values.size() * sizeof(double)));
    if (!in || in.peek() != std::ifstream::traits_type::eof()) {
        throw fail("it does not hold " + std::to_string(p.values.size()) + " values after its header");
    }
    return p;
}

std::vector<std::string> list(const std::string & dir) {
    std::vector<std::string> files;
    std::error_code ec;
    if (!std::filesystem::is_directory(dir, ec)) return files;
    for (const auto & entry : std::filesystem::directory_iterator(dir, ec)) {
        if (entry.is_regular_file() && entry.path().extension() == EXTENSION) files.push_back(entry.path().string());
    }
    std::sort(files.begin(), files.end());
    return files;
}

} // namespace inflow_plane
