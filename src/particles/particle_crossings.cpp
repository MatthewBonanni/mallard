/**
 * @file particle_crossings.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief [[particles.crossings]]: the particles leaving through a boundary
 *        zone, once each, and those crossing a surface, at every crossing,
 *        with their fields, recorded on the device and written after each step.
 * @version 0.1
 * @date 2026-11-21
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <span>

#include "comm.h"
#include "common_io.h"
#include "gated.h"
#include "mesh.h"
#include "particles.h"
#include "provenance.h"
#include "region_input.h"

using particles::EMPTY;

namespace {

const std::string DOCS = "docs/guide/particles.md#particle-crossings";
const std::string FLUX_DOCS = "docs/guide/particles.md#particle-fluxes";

} // namespace

std::vector<Particles::CrossingEntry> Particles::crossing_entries(const Input & table,
                                                                  region::Regions & regions) const {
    std::vector<CrossingEntry> out;
    for (const bool tally : {false, true}) {
        const std::string key = tally ? "fluxes" : "crossings";
        if (!contains_optional(table, key)) continue;
        const std::string docs = tally ? FLUX_DOCS : DOCS;
        const auto entries = find_value<std::vector<Input>>(table, key);
        if (entries.size() > particles::MAX_CROSSINGS) {
            throw InputError(Diagnostic{.key = "particles." + key, .line = line_of(table, key),
                                        .message = "has " + std::to_string(entries.size()) + " entries, at most " +
                                                   std::to_string(particles::MAX_CROSSINGS),
                                        .docs = docs});
        }
        const size_t first = out.size();
        for (size_t k = 0; k < entries.size(); k++) {
            const Input & e = entries[k];
            CrossingEntry c;
            c.input = e;
            c.tally = tally;
            c.where = "particles." + key + "[" + std::to_string(k) + "]";
            c.name = find_value<std::string>(e, "name");
            for (size_t j = first; j < out.size(); j++) {
                if (out[j].name == c.name) {
                    throw InputError(Diagnostic{.key = c.where + ".name", .line = line_of(e, "name"),
                                                .message = "\"" + c.name + "\" names two entries", .docs = docs});
                }
            }
            c.file = find_value_or<std::string>(e, "file", "particle_" + key + "_" + c.name + ".csv");
            if (tally) {
                c.interval = find_value_or<uint64_t>(e, "interval", 1);
                if (c.interval == 0) {
                    throw InputError(Diagnostic{.key = c.where + ".interval", .line = line_of(e, "interval"),
                                                .message = "must be positive", .docs = docs});
                }
            }
            regions.get(e.at("region"), c.where + ".region");
            std::vector<std::string> names;
            if (contains_optional(e, "fields")) names = find_value<std::vector<std::string>>(e, "fields");
            c.fields = resolve_fields(names, c.where + ".fields", line_of(e, "fields"), docs);
            out.push_back(std::move(c));
        }
    }
    return out;
}

void Particles::init_crossings(const Input & input, const Input & table, region::Regions & regions,
                               const RestartArrays * restart) {
    const std::vector<CrossingEntry> entries = crossing_entries(table, regions);
    if (entries.empty()) return;
    const auto h_action = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), walker.face_action);
    std::vector<uint32_t> mask(mesh->n_faces, 0u);
    bool any_exits = false;
    size_t n_recorded_pieces = 0;
    bool recorded_exits = false;
    const bool resume = find_value_or<std::string>(input, "initialize", "type", "") == "restart";
    for (const CrossingEntry & entry_keys : entries) {
        const bool tally = entry_keys.tally;
        const std::string docs = tally ? FLUX_DOCS : DOCS;
        const Input & e = entry_keys.input;
        const std::string & where = entry_keys.where;
        particles::Crossing c;
        c.name = entry_keys.name;
        c.file = entry_keys.file;
        c.interval = entry_keys.interval;
        const Input & value = e.at("region");
        const region::Region & region = regions.get(value, where + ".region");
        c.region = value.is_string() ? value.as_string() : region.summary();
        auto fail = [&](const std::string & message, const std::string & fix) {
            return InputError(Diagnostic{.key = where + ".region", .line = line_of(e, "region"), .message = message,
                                         .fix = fix, .docs = docs});
        };
        if (region.dimension() != N_DIM - 1 || region.moving() || region.pieces().empty()) {
            throw fail("must be a boundary zone or a surface (a curve in 2D) that does not move",
                       "Name a boundary zone, or give the surface of a region of shapes, e.g. "
                       "{type = \"boundary\", of = ...}");
        }
        size_t n_zones = 0;
        for (const auto & piece : region.pieces()) n_zones += piece.zones.empty() ? 0u : 1u;
        if (n_zones != 0 && n_zones != region.pieces().size()) {
            throw fail("mixes boundary zones and other surfaces", "Give each its own entry");
        }
        c.exits = n_zones > 0;
        const uint32_t entry = static_cast<uint32_t>(crossings.size());
        // Entries that average fields append their events, as those of [[particles.crossings]] do
        const bool appends = !tally || !entry_keys.fields.columns.empty();
        if (tally) events.tallied |= 1u << entry;
        if (tally && appends) events.fielded |= 1u << entry;
        if (c.exits) {
            any_exits = true;
            recorded_exits = recorded_exits || appends;
            bool leaves = false;
            for (const auto & piece : region.pieces()) {
                for (const std::string & name : piece.zones) {
                    for (const FaceZone & zone : mesh->h_face_zones()) {
                        if (zone.get_name() != name) continue;
                        for (uint32_t i = 0; i < zone.n_faces(); i++) {
                            const uint32_t f = zone.h_faces(i);
                            mask[f] |= 1u << entry;
                            leaves = leaves || h_action(f) == particles::EXIT || h_action(f) == particles::STICK;
                        }
                    }
                }
            }
            leaves = distributed ? comm::allreduce(uint32_t(leaves), comm::Op::MAX) > 0 : leaves;
            if (!leaves) {
                throw fail("\"" + c.region + "\" is a boundary no particle leaves through: they reflect off it",
                           "Name an inlet, outlet or far-field zone, or a wall of [[particles.walls]] that catches "
                           "particles");
            }
        } else {
            for (const auto & piece : region.pieces()) {
                if (piece.carriers.size() != 1 || piece.edges || piece.cells >= 0 ||
                    piece.inside.size() + piece.outside.size() > particles::MAX_CLIPS) {
                    throw fail("is a surface particle crossings do not follow: the boundary of a region of shapes "
                               "(clipped to at most " + std::to_string(particles::MAX_CLIPS) + " others) is",
                               "Use {type = \"boundary\", of = ...} of a region of shapes, a flat disk or rectangle");
                }
                auto shapes = [&](const uint32_t filled) {
                    if (region.filled()[filled].kind != region::Filled::Kind::SHAPES) {
                        throw fail("is a surface of the mesh or of the solution, which crossings do not follow",
                                   "Use a surface of a region of shapes");
                    }
                    return region.with_root(filled).device();
                };
                if (surfaces.size() == particles::MAX_SURFACES) {
                    throw fail("adds more than " + std::to_string(particles::MAX_SURFACES) +
                                   " pieces of surfaces over every entry",
                               "Use fewer surfaces");
                }
                particles::Surface s;
                s.carrier = shapes(piece.carriers[0]);
                for (const uint32_t f : piece.inside) {
                    s.clip_inside[s.n_clips] = true;
                    s.clip[s.n_clips++] = shapes(f);
                }
                for (const uint32_t f : piece.outside) s.clip[s.n_clips++] = shapes(f);
                s.entry = entry;
                s.sign = piece.flip ? -1.0 : 1.0;
                surfaces.push_back(s);
                n_recorded_pieces += appends ? 1 : 0;
            }
        }
        c.fields = entry_keys.fields.fields;
        c.columns = entry_keys.fields.columns;
        if (comm::is_root() && output_files_enabled()) {
            const std::string what = tally ? "the particle fluxes file" : "the particle crossings file";
            create_parent_directories(what, c.file);
            const bool append = resume && std::filesystem::exists(c.file) && std::filesystem::file_size(c.file) > 0;
            std::ofstream out(c.file, append ? std::ios::app : std::ios::trunc);
            if (!out) throw cannot_write(what, c.file);
            if (!append) out << (tally ? flux_header(c) : record_header(c.fields, c.exits ? "" : ",DIRECTION")) << "\n";
        }
        crossings.push_back(std::move(c));
    }

    // Each particle crosses each recorded piece at most once per step, and leaves once
    const size_t rows = size_t(capacity) * (n_recorded_pieces + (recorded_exits ? 1 : 0));
    events.tally = Kokkos::View<uint64_t *[2], Kokkos::LayoutRight>("particle_fluxes_tally", crossings.size());
    events.count = Kokkos::View<uint32_t>("particle_crossings_count");
    events.id = Kokkos::View<uint64_t *>("particle_crossings_id", rows);
    events.slot = Kokkos::View<uint32_t *>("particle_crossings_slot", rows);
    events.entry = Kokkos::View<uint32_t *>("particle_crossings_entry", rows);
    events.alpha = Kokkos::View<double *>("particle_crossings_alpha", rows);
    events.direction = Kokkos::View<int8_t *>("particle_crossings_direction", rows);
    events.x = decltype(events.x)("particle_crossings_x", rows);
    if (any_exits) {
        exit_mask = Kokkos::View<uint32_t *>("particle_exit_mask", mesh->n_faces);
        Kokkos::deep_copy(exit_mask, Kokkos::View<const uint32_t *, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(
                                         mask.data(), mask.size()));
    }
    crossing_start = decltype(crossing_start)("particle_crossing_start", capacity);
    crossing_id = Kokkos::View<uint64_t *>("particle_crossing_id", capacity);
    uint32_t width_max = 0;
    for (const auto & c : crossings) width_max = std::max(width_max, static_cast<uint32_t>(c.columns.size()));
    crossing_columns = Kokkos::View<uint32_t **>("particle_crossing_columns", crossings.size(), width_max);
    crossing_width = Kokkos::View<uint32_t *>("particle_crossing_width", crossings.size());
    crossing_values = Kokkos::View<double **, Kokkos::LayoutRight>("particle_crossing_values", rows, width_max);
    auto h_columns = Kokkos::create_mirror_view(crossing_columns);
    auto h_width = Kokkos::create_mirror_view(crossing_width);
    for (size_t e = 0; e < crossings.size(); e++) {
        h_width(e) = static_cast<uint32_t>(crossings[e].columns.size());
        for (size_t j = 0; j < crossings[e].columns.size(); j++) h_columns(e, j) = crossings[e].columns[j];
    }
    Kokkos::deep_copy(crossing_columns, h_columns);
    Kokkos::deep_copy(crossing_width, h_width);
    if (events.tallied != 0) init_flux_sums(width_max, restart);
    remember_positions();
}

void Particles::init_flux_sums(const uint32_t width_max, const RestartArrays * restart) {
    using particles::CrossingEvents;
    events.n_sums = CrossingEvents::FLUX_FIELDS + 2 * width_max;
    events.sums = Kokkos::View<int64_t *>("particle_fluxes_sums", crossings.size() * events.n_sums * EXACT_SUMS_WIDTH);
    events.weighed = is_solid;
    if (is_solid) {
        events.props = props;
        events.block = x;
        events.width = width;
        events.mass_at = is_droplet ? N_DIM + particles::Droplet::MASS : CrossingEvents::NO_MASS;
        events.density = solid.density;
    }
    h_flux_tally = mirrors(events.tally);
    h_flux_sums = mirrors(events.sums);
    for (auto & c : crossings) c.summed.assign(size_t(events.n_sums) * EXACT_SUMS_WIDTH, 0);
    // A restart continues each open interval the file carries: on one rank, the sums being exact
    auto h_tally = Kokkos::create_mirror_view(events.tally);
    auto h_sums = Kokkos::create_mirror_view(events.sums);
    for (size_t e = 0; e < crossings.size(); e++) {
        particles::Crossing & c = crossings[e];
        if (c.interval == 0 || !restart) continue;
        const size_t n = 3 + (CrossingEvents::FLUX_FIELDS + 2 * c.columns.size()) * EXACT_SUMS_WIDTH;
        for (const auto & [key, values] : *restart) {
            if (key != "PARTICLE_FLUXES_" + c.name || values.size() != n) continue;
            c.t_start = values[0];
            c.resumed = true;
            if (distributed && !comm::is_root()) break;
            for (size_t i = 0; i < 2; i++) h_tally(e, i) = static_cast<uint64_t>(values[1 + i]);
            for (size_t k = 0; k + 3 < n; k++) h_sums(e * events.n_sums * EXACT_SUMS_WIDTH + k) = static_cast<int64_t>(values[3 + k]);
        }
    }
    Kokkos::deep_copy(events.tally, h_tally);
    Kokkos::deep_copy(events.sums, h_sums);
}

void Particles::remember_positions() {
    if (crossings.empty() || capacity == 0) return;
    const auto ids = id;
    const auto xs = x;
    const auto starts = crossing_start;
    const auto start_id = crossing_id;
    const uint32_t w = width;
    gated::parallel_for("particle_remember_positions", capacity, KOKKOS_LAMBDA(const uint32_t s) {
        start_id(s) = ids(s);
        for (uint32_t i = 0; i < 3; i++) starts(s, i) = i < N_DIM ? static_cast<double>(xs(w * s + i)) : 0.0;
    });
}

void Particles::detect_crossings() {
    if (surfaces.empty()) return;
    particles::Surface pieces[particles::MAX_SURFACES];
    const uint32_t n_pieces = static_cast<uint32_t>(surfaces.size());
    for (uint32_t k = 0; k < n_pieces; k++) pieces[k] = surfaces[k];
    const auto ids = id;
    const auto xs = x;
    const auto starts = crossing_start;
    const auto start_id = crossing_id;
    const auto recorded = events;
    const uint32_t w = width;
    gated::parallel_for("particle_detect_crossings", capacity, KOKKOS_LAMBDA(const uint32_t s) {
        // A particle that was not in this slot at the step's start (it arrived since) has no path here
        if (ids(s) == EMPTY || start_id(s) != ids(s)) return;
        const double p0[3] = {starts(s, 0), starts(s, 1), starts(s, 2)};
        const double p1[3] = {static_cast<double>(xs(w * s)), static_cast<double>(xs(w * s + 1)),
                              N_DIM == 3 ? static_cast<double>(xs(w * s + N_DIM - 1)) : 0.0};
        for (uint32_t k = 0; k < n_pieces; k++) {
            const particles::Surface & piece = pieces[k];
            const double d0 = piece.sign * piece.carrier.distance(p0);
            const double d1 = piece.sign * piece.carrier.distance(p1);
            if ((d0 < 0.0) == (d1 < 0.0)) continue;
            // Where the path from p0 to p1 meets the surface: regula falsi (Illinois) on the distance
            double a = 0.0, b = 1.0, fa = d0, fb = d1, alpha = 0.0, p[3];
            int side = 0;
            for (int iteration = 0; iteration < 12; iteration++) {
                alpha = (a * fb - b * fa) / (fb - fa);
                for (int i = 0; i < 3; i++) p[i] = p0[i] + alpha * (p1[i] - p0[i]);
                const double f = piece.sign * piece.carrier.distance(p);
                if (f == 0.0 || b - a < 1e-15) break;
                if ((f < 0.0) == (fb < 0.0)) {
                    b = alpha;
                    fb = f;
                    if (side == -1) fa *= 0.5;
                    side = -1;
                } else {
                    a = alpha;
                    fa = f;
                    if (side == 1) fb *= 0.5;
                    side = 1;
                }
            }
            bool on = true;
            for (uint32_t j = 0; j < piece.n_clips; j++) on = on && ((piece.clip[j].distance(p) < 0.0) == piece.clip_inside[j]);
            if (on) recorded.add(ids(s), s, piece.entry, alpha, d1 < 0.0 ? int8_t(-1) : int8_t(1), p);
        }
    });
}

void Particles::evaluate_crossings() {
    if (!records_crossings() && events.fielded == 0) return;
    const auto recorded = events;
    const auto xs = x;
    const auto a = aux;
    const auto Wp = W_point;
    const auto columns = crossing_columns;
    const auto widths = crossing_width;
    const auto out = crossing_values;
    const uint32_t w = width, n_aux = quantities.n_aux();
    const double gas_R = R;
    const bool inertia = is_solid, heat = heated, drops = is_droplet;
    const particles::Solid sphere = solid;
    const particles::Droplet drop = droplet;
    const auto Y = scalars;
    const auto pc = point_cell;
    const auto prop = props;
    const double rho_solid = is_solid ? static_cast<double>(solid.density) : Kokkos::Experimental::quiet_NaN_v<double>;
    const auto mass_column = static_cast<uint32_t>(particles::N_BASE_VARIABLES + quantity_names().size());
    const particles::QuantityFunctor q = quantities.functor();
    gated::parallel_for("particle_evaluate_crossings", out.extent(0), KOKKOS_LAMBDA(const uint32_t k) {
        if (k >= recorded.count() || widths(recorded.entry(k)) == 0) return;
        const uint32_t s = recorded.slot(k), e = recorded.entry(k);
        rtype values[particles::MAX_VARIABLES];
        const rtype * block = xs.data() + size_t(w) * s;
        for (uint32_t j = 0; j < w && j < particles::MAX_VARIABLES; j++) values[j] = block[j];
        FOR_I_DIM values[i] = static_cast<rtype>(recorded.x(k, i));
        rtype Ws[N_CONSERVATIVE];
        FOR_I_CONSERVATIVE Ws[i] = Wp(s, i);
        double vars[particles::MAX_VARIABLES];
        rtype v[N_DIM];
        FOR_I_DIM v[i] = inertia ? values[N_DIM + i] : Ws[1 + i];
        double Tp = heat ? static_cast<double>(sphere.temperature(values + N_DIM)) : 0.0;
        double T_gas = gas_R > 0.0 ? static_cast<double>(Ws[N_DIM + 1]) / (static_cast<double>(Ws[0]) * gas_R)
                                   : Kokkos::Experimental::quiet_NaN_v<double>;
        double d = inertia ? static_cast<double>(prop(s, 0)) : Kokkos::Experimental::quiet_NaN_v<double>;
        if (drops) {
            drop.velocity(values + N_DIM, v);
            Tp = drop.temperature(values + N_DIM);
            T_gas = drop.gas_temperature(Ws, &Y(pc(s), 0));
            d = drop.diameter_of(static_cast<double>(values[N_DIM + particles::Droplet::MASS]), Tp);
        }
        double material[particles::N_MATERIAL];
        drop.material(drops, rho_solid, Tp, material);
        particles::fill_base(vars, values, 0.0, Ws, v, heat || drops ? &Tp : nullptr, T_gas, d, material);
        q.fill(vars, values, a.data() + size_t(n_aux) * s, nullptr);
        for (uint32_t j = 0; j < widths(e); j++) {
            const uint32_t c = columns(e, j);
            out(k, j) = c == mass_column ? static_cast<double>(values[N_DIM + particles::Droplet::MASS]) : vars[c];
        }
        if (!((recorded.fielded >> e) & 1u)) return;
        int64_t * acc = recorded.sums.data() + (size_t(e) * recorded.n_sums + particles::CrossingEvents::FLUX_FIELDS) *
                                                   EXACT_SUMS_WIDTH;
        for (uint32_t j = 0; j < widths(e); j++) {
            exact_sums_atomic_add(acc + 2 * j * EXACT_SUMS_WIDTH, out(k, j));
            exact_sums_atomic_add(acc + (2 * j + 1) * EXACT_SUMS_WIDTH, out(k, j) * out(k, j));
        }
    });
    // Without records to write, the events of fluxes are spent here
    if (records_crossings()) return;
    const Kokkos::View<uint32_t> count = events.count;
    gated::parallel_for("particle_fluxes_spent", 1, KOKKOS_LAMBDA(const uint32_t) { count() = 0; });
}

bool Particles::records_crossings() const {
    return std::any_of(crossings.begin(), crossings.end(), [](const auto & c) { return c.interval == 0; });
}

void Particles::write_crossings(const uint64_t step, const double t, const double dt) {
    if (!records_crossings()) return;
    auto h_count = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), events.count);
    const uint32_t n = h_count();
    if (n > events.slot.extent(0)) {
        throw std::logic_error("particles: " + std::to_string(n) + " crossings in one step, which hold " +
                               std::to_string(events.slot.extent(0)));
    }
    const size_t width_max = crossing_values.extent(1);
    const size_t stride = 6 + width_max;  // entry, alpha, direction, x, y, z, values
    std::vector<uint64_t> ids(n);
    std::vector<double> rows(n * stride);
    if (n > 0) {
        const std::pair<size_t, size_t> range{0, n};
        auto copy = [&](const auto & view) {
            return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), Kokkos::subview(view, range));
        };
        const auto e_id = copy(events.id);
        const auto h_entry = copy(events.entry);
        const auto h_alpha = copy(events.alpha);
        const auto h_direction = copy(events.direction);
        Kokkos::View<double *[3], Kokkos::LayoutRight> x_rows(
            Kokkos::view_alloc(Kokkos::WithoutInitializing, "particle_crossings_x_rows"), n);
        Kokkos::deep_copy(x_rows, Kokkos::subview(events.x, range, Kokkos::ALL));
        const auto e_x = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), x_rows);
        const auto h_values = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), Kokkos::subview(crossing_values, range, Kokkos::ALL));
        for (size_t k = 0; k < n; k++) {
            ids[k] = e_id(k);
            double * r = rows.data() + stride * k;
            r[0] = h_entry(k);
            r[1] = h_alpha(k);
            r[2] = h_direction(k);
            for (size_t i = 0; i < 3; i++) r[3 + i] = e_x(k, i);
            for (size_t j = 0; j < width_max; j++) r[6 + j] = h_values(k, j);
        }
        Kokkos::deep_copy(events.count, 0u);
    }
    if (distributed) {
        ids = comm::gatherv(ids);
        rows = comm::gatherv(rows);
    }
    if (!comm::is_root() || !output_files_enabled()) return;
    // Each particle crosses a piece once per step: by entry, id and fraction of the step, on any rank count
    std::vector<size_t> order(ids.size());
    std::iota(order.begin(), order.end(), size_t(0));
    std::sort(order.begin(), order.end(), [&](size_t i, size_t j) {
        const double * a = rows.data() + stride * i;
        const double * b = rows.data() + stride * j;
        if (a[0] != b[0]) return a[0] < b[0];
        if (ids[i] != ids[j]) return ids[i] < ids[j];
        return a[1] < b[1];
    });
    size_t at = 0;
    for (size_t e = 0; e < crossings.size(); e++) {
        particles::Crossing & c = crossings[e];
        const size_t begin = at;
        while (at < order.size() && rows[stride * order[at]] == double(e)) at++;
        if (c.interval > 0) continue;
        if (c.started && begin == at) continue;
        std::ofstream out(c.file, std::ios::app);
        if (!out) throw cannot_write("the particle crossings file", c.file);
        if (!c.started) out << provenance::csv_comment() << "\n";
        c.started = true;
        out << std::setprecision(17);
        for (size_t k = begin; k < at; k++) {
            const double * r = rows.data() + stride * order[k];
            out << step << "," << t - (1.0 - r[1]) * dt << "," << ids[order[k]];
            for (size_t i = 0; i < N_DIM; i++) out << "," << r[3 + i];
            if (!c.exits) out << "," << static_cast<int>(r[2]);
            for (size_t j = 0; j < c.columns.size(); j++) out << "," << r[6 + j];
            out << "\n";
        }
    }
}

std::string Particles::record_header(const std::vector<ParticleField> & fields, const std::string & extra) {
    std::string out = std::string("step,t,id,x,y") + (N_DIM == 3 ? ",z" : "") + extra;
    for (const auto & f : fields) {
        if (f.n_components == 1) {
            out += "," + f.name;
        } else {
            for (uint32_t i = 0; i < f.n_components; i++) out += "," + f.name + "_" + "XYZ"[i];
        }
    }
    return out;
}

std::vector<std::string> Particles::crossing_files() const {
    std::vector<std::string> out;
    for (const auto & c : crossings) {
        if (c.interval == 0) out.push_back(c.file);
    }
    return out;
}

bool Particles::fluxes_due(const uint64_t step) const {
    return std::any_of(crossings.begin(), crossings.end(),
                       [&](const auto & c) { return c.interval > 0 && step % c.interval == 0; });
}

std::string Particles::flux_header(const particles::Crossing & c) const {
    std::string out = "step,t,t_start,PARCELS_OUT,PARCELS_IN,PARCELS_NET";
    if (is_solid) out += ",PARTICLES_OUT,PARTICLES_IN,PARTICLES_NET,MASS_OUT,MASS_IN,MASS_NET,MASS_RATE";
    for (const auto & f : c.fields) {
        for (uint32_t i = 0; i < f.n_components; i++) {
            const std::string name = f.n_components == 1 ? f.name : f.name + "_" + "XYZ"[i];
            out += ",MEAN_" + name + ",STD_" + name;
        }
    }
    return out;
}

std::vector<int64_t> Particles::open_flux(const size_t e, const uint64_t * tally, const int64_t * sums) const {
    const particles::Crossing & c = crossings[e];
    const size_t n = (particles::CrossingEvents::FLUX_FIELDS + 2 * c.columns.size()) * EXACT_SUMS_WIDTH;
    std::vector<int64_t> out(2 + n);
    for (size_t i = 0; i < 2; i++) out[i] = static_cast<int64_t>(tally[2 * e + i] - c.counted[i]);
    const int64_t * at = sums + e * events.n_sums * EXACT_SUMS_WIDTH;
    for (size_t k = 0; k < n; k++) out[2 + k] = at[k] - c.summed[k];
    for (size_t k = 0; k < n; k += EXACT_SUMS_WIDTH) exact_sums_carry(out.data() + 2 + k);
    return out;
}

void Particles::write_fluxes(const uint64_t step, const double t) {
    if (!fluxes_due(step)) return;
    const auto h_tally = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), events.tally);
    const auto h_sums = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), events.sums);
    std::vector<size_t> due, at;
    std::vector<int64_t> open;
    const size_t n_entry = size_t(events.n_sums) * EXACT_SUMS_WIDTH;
    for (size_t e = 0; e < crossings.size(); e++) {
        particles::Crossing & c = crossings[e];
        if (c.interval == 0 || step % c.interval != 0) continue;
        due.push_back(e);
        at.push_back(open.size());
        const std::vector<int64_t> o = open_flux(e, h_tally.data(), h_sums.data());
        open.insert(open.end(), o.begin(), o.end());
        // The next interval counts from here; carrying keeps the sums' integers from growing
        int64_t * sums = h_sums.data() + e * n_entry;
        for (size_t k = 0; k < n_entry; k += EXACT_SUMS_WIDTH) exact_sums_carry(sums + k);
        c.counted[0] = h_tally(e, 0);
        c.counted[1] = h_tally(e, 1);
        c.summed.assign(sums, sums + n_entry);
    }
    if (events.sums.span() > 0) Kokkos::deep_copy(events.sums, h_sums);
    if (distributed) comm::allreduce(std::span<int64_t>(open), comm::Op::SUM);
    for (size_t k = 0; k < due.size(); k++) {
        particles::Crossing & c = crossings[due[k]];
        const double t_start = c.t_start;
        c.t_start = t;
        if (!comm::is_root() || !output_files_enabled()) continue;
        std::ofstream out(c.file, std::ios::app);
        if (!out) throw cannot_write("the particle fluxes file", c.file);
        if (!c.started) out << provenance::csv_comment() << "\n";
        c.started = true;
        const int64_t * o = open.data() + at[k];
        const int64_t * acc = o + 2;
        const auto total = [&](const uint32_t j) { return exact_sums_total(acc + j * EXACT_SUMS_WIDTH); };
        const auto net = [&](const uint32_t j) {
            int64_t d[EXACT_SUMS_WIDTH];
            for (uint32_t i = 0; i < EXACT_SUMS_LIMBS; i++) d[i] = acc[j * EXACT_SUMS_WIDTH + i] - acc[(j + 1) * EXACT_SUMS_WIDTH + i];
            d[EXACT_SUMS_LIMBS] = acc[j * EXACT_SUMS_WIDTH + EXACT_SUMS_LIMBS] + acc[(j + 1) * EXACT_SUMS_WIDTH + EXACT_SUMS_LIMBS];
            return exact_sums_total(d);
        };
        out << std::setprecision(17) << step << "," << t << "," << t_start << "," << o[0] << "," << o[1] << ","
            << o[0] - o[1];
        if (is_solid) {
            using particles::CrossingEvents;
            for (const uint32_t j : {CrossingEvents::FLUX_PARTICLES, CrossingEvents::FLUX_MASS}) {
                out << "," << total(j) << "," << total(j + 1) << "," << net(j);
            }
            out << "," << net(CrossingEvents::FLUX_MASS) / (t - t_start);
        }
        const double n = static_cast<double>(o[0] + o[1]);
        for (uint32_t j = 0; j < c.columns.size(); j++) {
            const double nan = std::numeric_limits<double>::quiet_NaN();
            const uint32_t sum = particles::CrossingEvents::FLUX_FIELDS + 2 * j;
            const double mean = n > 0.0 ? total(sum) / n : nan;
            const double var = n > 0.0 ? total(sum + 1) / n - mean * mean : nan;
            out << "," << mean << "," << (n > 0.0 ? std::sqrt(std::max(var, 0.0)) : nan);
        }
        out << "\n";
    }
}

void Particles::resume_fluxes(const double t) {
    for (auto & c : crossings) {
        if (!c.resumed) c.t_start = t;
    }
}

RestartArrays Particles::flux_arrays() const {
    RestartArrays arrays;
    for (size_t e = 0; e < crossings.size(); e++) {
        const particles::Crossing & c = crossings[e];
        if (c.interval == 0) continue;
        std::vector<int64_t> open = open_flux(e, h_flux_tally.data(), h_flux_sums.data());
        if (distributed) {
            comm::allreduce(std::span<int64_t>(open), comm::Op::SUM);
            for (size_t k = 2; k < open.size(); k += EXACT_SUMS_WIDTH) exact_sums_carry(open.data() + k);
        }
        std::vector<double> values{c.t_start};
        for (const int64_t v : open) values.push_back(static_cast<double>(v));
        arrays.emplace_back("PARTICLE_FLUXES_" + c.name, std::move(values));
    }
    return arrays;
}

std::vector<std::string> Particles::flux_files() const {
    std::vector<std::string> out;
    for (const auto & c : crossings) {
        if (c.interval > 0) out.push_back(c.file);
    }
    return out;
}
