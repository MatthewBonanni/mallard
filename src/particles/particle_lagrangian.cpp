/**
 * @file particle_lagrangian.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Lagrangian statistics of the particles: reading [[particles.autocorrelation]] and [[particles.pairs]],
 *        their origins, displacements, rows and files.
 * @version 0.1
 * @date 2026-12-08
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include "particle_lagrangian.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <unordered_map>

#include "comm.h"
#include "common_io.h"
#include "log.h"
#include "provenance.h"

namespace particles {

namespace {

const std::string DOCS = "docs/guide/particles.md#lagrangian-statistics";

constexpr const char * AXES[] = {"X", "Y", "Z"};

// Pairs at the origin beyond this are an input error rather than an exhausted memory
constexpr size_t MAX_PAIRS = 100000000;

/** @brief The combinations n in {-1, 0, 1}^k of k translations, in a fixed order, zero first. */
std::vector<std::array<int, 3>> combinations(const size_t k) {
    std::vector<std::array<int, 3>> out = {{0, 0, 0}};
    size_t total = 1;
    for (size_t j = 0; j < k; j++) total *= 3;
    for (size_t c = 0; c < total; c++) {
        std::array<int, 3> n{0, 0, 0};
        size_t rest = c;
        for (size_t j = 0; j < k; j++) {
            n[j] = static_cast<int>(rest % 3) - 1;
            rest /= 3;
        }
        if (n != std::array<int, 3>{0, 0, 0}) out.push_back(n);
    }
    return out;
}

} // namespace

std::array<double, N_DIM> nearest_image(const std::array<double, N_DIM> & r,
                                        const std::vector<std::array<double, N_DIM>> & translations) {
    std::array<double, N_DIM> best = r;
    double best2 = 0.0;
    for (size_t d = 0; d < N_DIM; d++) best2 += r[d] * r[d];
    if (translations.empty()) return best;
    for (const auto & n : combinations(translations.size())) {
        std::array<double, N_DIM> s = r;
        for (size_t j = 0; j < translations.size(); j++) {
            for (size_t d = 0; d < N_DIM; d++) s[d] += n[j] * translations[j][d];
        }
        double s2 = 0.0;
        for (size_t d = 0; d < N_DIM; d++) s2 += s[d] * s[d];
        if (s2 < best2) {
            best = s;
            best2 = s2;
        }
    }
    return best;
}

void LagrangianStatistics::read(const Input & table) {
    for (const bool pairs : {false, true}) {
        const std::string key = pairs ? "pairs" : "autocorrelation";
        if (!contains_optional(table, key)) continue;
        const auto list = find_value<std::vector<Input>>(table, key);
        for (size_t k = 0; k < list.size(); k++) {
            const Input & in = list[k];
            const std::string where = "particles." + key + "[" + std::to_string(k) + "]";
            Entry e;
            e.pairs = pairs;
            e.name = find_value<std::string>(in, "name");
            for (const Entry & other : entries) {
                if (other.pairs == pairs && other.name == e.name) {
                    throw InputError(Diagnostic{.key = where + ".name", .line = line_of(in, "name"),
                                                .message = "\"" + e.name + "\" names two entries of particles." + key,
                                                .docs = DOCS});
                }
            }
            e.interval = find_value_or<uint64_t>(in, "interval", 1);
            if (e.interval == 0) {
                throw InputError(Diagnostic{.key = where + ".interval", .line = line_of(in, "interval"),
                                            .message = "must be positive", .docs = DOCS});
            }
            if (const auto s = find_real_optional(in, "start", dim::time, "the first row")) {
                e.start = static_cast<double>(*s);
            }
            e.file = find_value_or<std::string>(in, "file", "particle_" + key + "_" + e.name + ".csv");
            if (pairs) {
                const std::vector<rtype> band = find_real_vector(in, "separation", dim::length);
                if (band.size() != 2 || !(band[0] >= 0.0_r) || !(band[1] > band[0]) || !std::isfinite(band[1])) {
                    throw InputError(Diagnostic{.key = where + ".separation", .line = line_of(in, "separation"),
                                                .message = "must be [min, max] with 0 <= min < max",
                                                .docs = DOCS});
                }
                e.separation[0] = static_cast<double>(band[0]);
                e.separation[1] = static_cast<double>(band[1]);
            }
            entries.push_back(std::move(e));
        }
    }
}

double LagrangianStatistics::covariance_trace(const Entry & e) {
    const size_t n = e.members.size();
    if (n == 0) return std::numeric_limits<double>::quiet_NaN();
    double trace = 0.0;
    for (size_t d = 0; d < N_DIM; d++) {
        double s = 0.0, s2 = 0.0;
        for (size_t m = 0; m < n; m++) {
            const double v = e.v0[N_DIM * m + d];
            s += v;
            s2 += v * v;
        }
        const double mean = s / static_cast<double>(n);
        trace += s2 / static_cast<double>(n) - mean * mean;
    }
    return trace;
}

void LagrangianStatistics::start(const std::vector<std::array<rtype, N_DIM>> & translations, const bool rotational,
                                 const RestartArrays * restart) {
    m_translations.clear();
    m_rotational = rotational;
    for (const auto & t : translations) {
        std::array<double, N_DIM> d{};
        for (size_t i = 0; i < N_DIM; i++) d[i] = static_cast<double>(t[i]);
        bool zero = true;
        for (size_t i = 0; i < N_DIM; i++) zero = zero && d[i] == 0.0;
        if (!zero) m_translations.push_back(d);
    }
    for (Entry & e : entries) {
        if (e.pairs && rotational) {
            throw InputError(Diagnostic{.key = "particles.pairs",
                                        .message = "separations across rotational periodic sides are not supported",
                                        .fix = "Use translational periodic sides, or none",
                                        .docs = DOCS});
        }
        if (!restart) continue;
        const std::string array = (e.pairs ? "PARTICLE_PAIRS_" : "PARTICLE_AUTOCORRELATION_") + e.name;
        const std::vector<double> * values = nullptr;
        for (const auto & [key, v] : *restart) {
            if (key == array) values = &v;
        }
        if (!values || values->empty()) continue;
        const size_t stride = e.pairs ? 2 + N_DIM : 1 + 3 * N_DIM;
        if ((values->size() - 1) % stride != 0) {
            throw std::runtime_error("particles: the restart file's " + array + " has " +
                                     std::to_string(values->size()) + " values");
        }
        e.t0 = (*values)[0];
        const size_t n = (values->size() - 1) / stride;
        const double * p = values->data() + 1;
        if (e.pairs) {
            for (size_t k = 0; k < n; k++) {
                e.members.push_back(static_cast<uint64_t>(p[stride * k]));
                e.members.push_back(static_cast<uint64_t>(p[stride * k + 1]));
            }
            std::sort(e.members.begin(), e.members.end());
            e.members.erase(std::unique(e.members.begin(), e.members.end()), e.members.end());
            const auto index = [&](double id) {
                return static_cast<uint32_t>(std::lower_bound(e.members.begin(), e.members.end(),
                                                              static_cast<uint64_t>(id)) - e.members.begin());
            };
            for (size_t k = 0; k < n; k++) {
                e.pair.push_back({index(p[stride * k]), index(p[stride * k + 1])});
                for (size_t d = 0; d < N_DIM; d++) e.r0.push_back(p[stride * k + 2 + d]);
            }
        } else {
            for (size_t k = 0; k < n; k++) {
                e.members.push_back(static_cast<uint64_t>(p[stride * k]));
                for (size_t d = 0; d < N_DIM; d++) e.v0.push_back(p[stride * k + 1 + d]);
                for (size_t d = 0; d < N_DIM; d++) e.x_last.push_back(p[stride * k + 1 + N_DIM + d]);
                for (size_t d = 0; d < N_DIM; d++) e.dx.push_back(p[stride * k + 1 + 2 * N_DIM + d]);
            }
            e.c0 = covariance_trace(e);
        }
        e.started = e.resumed = true;
    }
}

bool LagrangianStatistics::due(const uint64_t step) const {
    for (const Entry & e : entries) {
        if (step % e.interval == 0) return true;
    }
    return false;
}

void LagrangianStatistics::due_limits(const uint64_t step, uint64_t & step_limit) const {
    for (const Entry & e : entries) step_limit = std::min(step_limit, (step / e.interval + 1) * e.interval);
}

void LagrangianStatistics::take_origin(Entry & e, const double t, const LagrangianSample & local,
                                       const bool distributed) const {
    std::vector<uint64_t> ids = local.id;
    std::vector<double> xv = local.xv;
    if (distributed) {
        ids = comm::allgatherv(ids);
        xv = comm::allgatherv(xv);
    }
    const size_t n = ids.size();
    std::vector<size_t> order(n);
    std::iota(order.begin(), order.end(), size_t(0));
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return ids[a] < ids[b]; });
    e.t0 = t;
    e.started = true;
    if (!e.pairs) {
        for (const size_t k : order) {
            e.members.push_back(ids[k]);
            for (size_t d = 0; d < N_DIM; d++) e.v0.push_back(xv[2 * N_DIM * k + N_DIM + d]);
            for (size_t d = 0; d < N_DIM; d++) e.x_last.push_back(xv[2 * N_DIM * k + d]);
        }
        e.dx.assign(e.x_last.size(), 0.0);
        e.c0 = covariance_trace(e);
        return;
    }
    // Candidates in bins of the band's width, about each periodic image of the first of a pair
    std::vector<std::array<double, N_DIM>> x(n);
    for (size_t m = 0; m < n; m++) {
        for (size_t d = 0; d < N_DIM; d++) x[m][d] = xv[2 * N_DIM * order[m] + d];
    }
    const double h = e.separation[1];
    const auto bin = [&](const std::array<double, N_DIM> & p, const std::array<int64_t, 3> & offset) {
        uint64_t key = 0;
        for (size_t d = 0; d < N_DIM; d++) {
            const int64_t i = static_cast<int64_t>(std::floor(p[d] / h)) + offset[d];
            key = key * 0x9e3779b97f4a7c15ull + static_cast<uint64_t>(i);
        }
        return key;
    };
    std::unordered_map<uint64_t, std::vector<uint32_t>> bins;
    for (uint32_t m = 0; m < n; m++) bins[bin(x[m], {0, 0, 0})].push_back(m);
    const auto images = combinations(m_translations.size());
    std::vector<std::array<int64_t, 3>> neighbors;
    for (const auto & o : combinations(N_DIM)) neighbors.push_back({o[0], o[1], o[2]});
    std::vector<uint32_t> seen(n, UINT32_MAX);
    std::vector<std::pair<std::array<uint32_t, 2>, std::array<double, N_DIM>>> found;
    for (uint32_t a = 0; a < n; a++) {
        for (const auto & image : images) {
            std::array<double, N_DIM> q = x[a];
            for (size_t j = 0; j < m_translations.size(); j++) {
                for (size_t d = 0; d < N_DIM; d++) q[d] += image[j] * m_translations[j][d];
            }
            for (const auto & offset : neighbors) {
                const auto it = bins.find(bin(q, offset));
                if (it == bins.end()) continue;
                for (const uint32_t b : it->second) {
                    if (b <= a || seen[b] == a) continue;
                    seen[b] = a;
                    std::array<double, N_DIM> r{};
                    for (size_t d = 0; d < N_DIM; d++) r[d] = x[b][d] - x[a][d];
                    r = nearest_image(r, m_translations);
                    double r2 = 0.0;
                    for (size_t d = 0; d < N_DIM; d++) r2 += r[d] * r[d];
                    const double s = std::sqrt(r2);
                    if (s >= e.separation[0] && s <= e.separation[1]) found.push_back({{a, b}, r});
                }
            }
        }
        if (found.size() > MAX_PAIRS) {
            throw std::runtime_error("particles.pairs \"" + e.name + "\": more than " + std::to_string(MAX_PAIRS) +
                                     " pairs at t = " + logging::real(t) + "; narrow the separation band");
        }
    }
    if (found.empty()) {
        throw std::runtime_error("particles.pairs \"" + e.name + "\": no two of the " + std::to_string(n) +
                                 " particles at t = " + logging::real(t) + " are between " +
                                 logging::real(e.separation[0]) + " and " + logging::real(e.separation[1]) +
                                 " apart");
    }
    std::sort(found.begin(), found.end(), [](const auto & p, const auto & q) { return p.first < q.first; });
    // Members: the particles of some pair, renumbered in id order
    std::vector<uint32_t> renumber(n, UINT32_MAX);
    for (const auto & f : found) renumber[f.first[0]] = renumber[f.first[1]] = 0;
    for (uint32_t m = 0; m < n; m++) {
        if (renumber[m] == 0) {
            renumber[m] = static_cast<uint32_t>(e.members.size());
            e.members.push_back(ids[order[m]]);
        }
    }
    for (const auto & f : found) {
        e.pair.push_back({renumber[f.first[0]], renumber[f.first[1]]});
        for (size_t d = 0; d < N_DIM; d++) e.r0.push_back(f.second[d]);
    }
}

std::vector<double> LagrangianStatistics::gather_members(const Entry & e, const LagrangianSample & local,
                                                         const bool distributed) const {
    const size_t n = e.members.size(), W = 2 * N_DIM;
    std::vector<double> values(n * (W + 1), 0.0);
    for (size_t k = 0; k < local.id.size(); k++) {
        const auto it = std::lower_bound(e.members.begin(), e.members.end(), local.id[k]);
        if (it == e.members.end() || *it != local.id[k]) continue;
        const size_t m = static_cast<size_t>(it - e.members.begin());
        // + 0.0: -0.0 as the sum over ranks gives it
        for (size_t j = 0; j < W; j++) values[W * m + j] = local.xv[W * k + j] + 0.0;
        values[W * n + m] = 1.0;
    }
    // Each member is on one rank at most: the sums are exact
    if (distributed) comm::allreduce(std::span<double>(values), comm::Op::SUM);
    return values;
}

void LagrangianStatistics::displace(Entry & e, const std::vector<double> & values) const {
    const size_t n = e.members.size(), W = 2 * N_DIM;
    const double * present = values.data() + W * n;
    for (size_t m = 0; m < n; m++) {
        if (present[m] == 0.0) continue;
        std::array<double, N_DIM> step{};
        for (size_t d = 0; d < N_DIM; d++) step[d] = values[W * m + d] - e.x_last[N_DIM * m + d];
        step = nearest_image(step, m_translations);
        for (size_t d = 0; d < N_DIM; d++) {
            e.dx[N_DIM * m + d] += step[d];
            e.x_last[N_DIM * m + d] = values[W * m + d];
        }
    }
}

std::vector<double> LagrangianStatistics::row(const Entry & e, const std::vector<double> & values) const {
    const size_t n = e.members.size(), W = 2 * N_DIM;
    const double * present = values.data() + W * n;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> out;
    if (!e.pairs) {
        // COUNT, C_XX.., RHO, X2, X2_X.., DX_X..
        double count = 0.0, s0[N_DIM] = {}, s[N_DIM] = {}, sp[N_DIM] = {}, sx[N_DIM] = {}, sx2[N_DIM] = {};
        for (size_t m = 0; m < n; m++) {
            if (present[m] == 0.0) continue;
            count += 1.0;
            for (size_t d = 0; d < N_DIM; d++) {
                const double v0 = e.v0[N_DIM * m + d], v = values[W * m + N_DIM + d];
                s0[d] += v0;
                s[d] += v;
                sp[d] += v0 * v;
                const double dx = e.dx[N_DIM * m + d];
                sx[d] += dx;
                sx2[d] += dx * dx;
            }
        }
        out.push_back(count);
        double trace = 0.0;
        for (size_t d = 0; d < N_DIM; d++) {
            const double c = count > 0.0 ? sp[d] / count - (s0[d] / count) * (s[d] / count) : nan;
            out.push_back(c);
            trace += c;
        }
        out.push_back(trace / e.c0);
        // Displacements across rotational periodic sides would turn with them
        const bool dispersion = count > 0.0 && !m_rotational;
        double x2 = 0.0;
        for (size_t d = 0; d < N_DIM; d++) x2 += sx2[d];
        out.push_back(dispersion ? x2 / count : nan);
        for (size_t d = 0; d < N_DIM; d++) out.push_back(dispersion ? sx2[d] / count : nan);
        for (size_t d = 0; d < N_DIM; d++) out.push_back(dispersion ? sx[d] / count : nan);
        return out;
    }
    // COUNT, R2, DR2, R2_X..
    double count = 0.0, r2 = 0.0, dr2 = 0.0, ri2[N_DIM] = {};
    for (size_t k = 0; k < e.pair.size(); k++) {
        const uint32_t a = e.pair[k][0], b = e.pair[k][1];
        if (present[a] == 0.0 || present[b] == 0.0) continue;
        count += 1.0;
        std::array<double, N_DIM> r{};
        for (size_t d = 0; d < N_DIM; d++) r[d] = values[W * b + d] - values[W * a + d];
        r = nearest_image(r, m_translations);
        for (size_t d = 0; d < N_DIM; d++) {
            const double dr = r[d] - e.r0[N_DIM * k + d];
            r2 += r[d] * r[d];
            dr2 += dr * dr;
            ri2[d] += r[d] * r[d];
        }
    }
    out.push_back(count);
    out.push_back(count > 0.0 ? r2 / count : nan);
    out.push_back(count > 0.0 ? dr2 / count : nan);
    for (size_t d = 0; d < N_DIM; d++) out.push_back(count > 0.0 ? ri2[d] / count : nan);
    return out;
}

void LagrangianStatistics::write(Entry & e, const uint64_t step, const double t, const std::vector<double> & values) {
    const std::vector<double> r = row(e, values);
    if (!comm::is_root()) return;
    // A fresh run starts the file; a restarted one appends, after its provenance line
    const bool append = e.written || e.resumed;
    const bool header = !e.written && (!e.resumed || !std::filesystem::exists(e.file) ||
                                       std::filesystem::file_size(e.file) == 0);
    const std::string what = e.pairs ? "the particle pairs file" : "the particle autocorrelation file";
    if (!e.written) create_parent_directories(what, e.file);
    std::ofstream out(e.file, append ? std::ios::app : std::ios::trunc);
    if (!out) throw cannot_write(what, e.file);
    if (!e.written) out << provenance::csv_comment() << "\n";
    if (header) {
        out << "step,t,TAU,COUNT";
        if (e.pairs) {
            out << ",R2,DR2";
            for (size_t d = 0; d < N_DIM; d++) out << ",R2_" << AXES[d];
        } else {
            for (size_t d = 0; d < N_DIM; d++) out << ",C_" << AXES[d] << AXES[d];
            out << ",RHO,X2";
            for (size_t d = 0; d < N_DIM; d++) out << ",X2_" << AXES[d];
            for (size_t d = 0; d < N_DIM; d++) out << ",DX_" << AXES[d];
        }
        out << "\n";
    }
    e.written = true;
    out << std::setprecision(17) << step << "," << t << "," << t - e.t0 << "," << static_cast<uint64_t>(r[0]);
    for (size_t j = 1; j < r.size(); j++) out << "," << r[j];
    out << "\n";
}

void LagrangianStatistics::sample(const uint64_t step, const double t, const LagrangianSample & local,
                                  const bool distributed) {
    for (Entry & e : entries) {
        if (step % e.interval != 0) continue;
        if (!e.started) {
            const double tol = static_cast<double>(precision_tol(1e-9, 1e-5)) * (e.start ? std::abs(*e.start) : 0.0);
            if (e.start && t < *e.start - tol) continue;
            take_origin(e, t, local, distributed);
        }
        const std::vector<double> values = gather_members(e, local, distributed);
        if (!e.pairs) displace(e, values);
        write(e, step, t, values);
    }
}

RestartArrays LagrangianStatistics::restart_arrays() const {
    RestartArrays arrays;
    for (const Entry & e : entries) {
        if (!e.started) continue;
        std::vector<double> v = {e.t0};
        if (e.pairs) {
            for (size_t k = 0; k < e.pair.size(); k++) {
                v.push_back(static_cast<double>(e.members[e.pair[k][0]]));
                v.push_back(static_cast<double>(e.members[e.pair[k][1]]));
                for (size_t d = 0; d < N_DIM; d++) v.push_back(e.r0[N_DIM * k + d]);
            }
            arrays.emplace_back("PARTICLE_PAIRS_" + e.name, std::move(v));
        } else {
            for (size_t m = 0; m < e.members.size(); m++) {
                v.push_back(static_cast<double>(e.members[m]));
                for (size_t d = 0; d < N_DIM; d++) v.push_back(e.v0[N_DIM * m + d]);
                for (size_t d = 0; d < N_DIM; d++) v.push_back(e.x_last[N_DIM * m + d]);
                for (size_t d = 0; d < N_DIM; d++) v.push_back(e.dx[N_DIM * m + d]);
            }
            arrays.emplace_back("PARTICLE_AUTOCORRELATION_" + e.name, std::move(v));
        }
    }
    return arrays;
}

std::vector<std::string> LagrangianStatistics::files() const {
    std::vector<std::string> out;
    for (const Entry & e : entries) out.push_back(e.file);
    return out;
}

std::vector<std::string> LagrangianStatistics::summary() const {
    std::vector<std::string> out;
    for (const Entry & e : entries) {
        std::string line = (e.pairs ? "pairs " : "autocorrelation ") + e.name + ": ";
        if (e.pairs) {
            line += "separation " + logging::real(e.separation[0]) + " to " + logging::real(e.separation[1]) + ", ";
        }
        line += "from " + (e.start ? "t = " + logging::real(*e.start) : std::string("the first row")) +
                ", every " + std::to_string(e.interval) + " steps -> " + e.file;
        out.push_back(line);
    }
    return out;
}

} // namespace particles
