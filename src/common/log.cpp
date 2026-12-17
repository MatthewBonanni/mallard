/**
 * @file log.cpp
 * @brief Console output implementation.
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 */

#include "log.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <utility>

#include <unistd.h>

#include "comm.h"
#include "diagnostic_code.h"
#include "json.h"
#include "provenance.h"
#include "run_log.h"
#include "units.h"

namespace logging {

namespace {

bool phase_open = false;
Sink sink;
std::string pending_line;  // stdout's text after its last newline, for the sink

/** @brief Text for stdout: the console's, else the sink's line by line. */
void out(std::string_view text, bool flush) {
    if (!sink) {
        std::cout << text;
        if (flush) std::cout << std::flush;
        return;
    }
    pending_line += text;
    for (size_t end = pending_line.find('\n'); end != std::string::npos; end = pending_line.find('\n')) {
        const std::string line = pending_line.substr(0, end);
        pending_line.erase(0, end + 1);
        sink(Level::INFO, "", line);
    }
}
// Wide enough for the longest setup phase, "mesh quality and resolution"
constexpr size_t PHASE_WIDTH = static_cast<size_t>(KEY_WIDTH) + 10;

bool env_set(const char * name) {
    const char * value = std::getenv(name);
    return value != nullptr && value[0] != '\0' && std::string_view(value) != "0";
}

bool want_color(int fd) {
    if (env_set("NO_COLOR")) return false;
    if (env_set("CLICOLOR_FORCE")) return true;
    const char * term = std::getenv("TERM");
    if (term != nullptr && std::string_view(term) == "dumb") return false;
    // MPI launchers give each rank a pseudo-terminal even when their own output goes to a file
    const bool launched = comm::size() > 1 || env_set("OMPI_COMM_WORLD_SIZE") || env_set("PMI_SIZE") ||
                          env_set("PMIX_RANK");
    return !launched && isatty(fd);
}

/// Fixed-point with 3 significant digits for values in [1, 1000): 1.23, 12.3, 123.
std::string sig3(double v) {
    const double a = std::fabs(v);
    return format(a < 9.995 ? "%.2f" : (a < 99.95 ? "%.1f" : "%.0f"), v);
}

const char * ansi(Style s) {
    switch (s) {
        case Style::BOLD: return "\033[1m";
        case Style::DIM: return "\033[2m";
        case Style::RED: return "\033[1;31m";
        case Style::YELLOW: return "\033[1;33m";
        case Style::GREEN: return "\033[32m";
        case Style::CYAN: return "\033[36m";
    }
    return "";
}

std::string paint(std::string_view text, Style s, bool on) {
    if (!on) return std::string(text);
    return ansi(s) + std::string(text) + "\033[0m";
}

/// Columns a UTF-8 string takes: its code points (status marks like ✓ are one column).
size_t columns(std::string_view text) {
    size_t n = 0;
    for (const char c : text) n += (static_cast<unsigned char>(c) & 0xC0) != 0x80;
    return n;
}

/// The micro prefix: the micro sign in a UTF-8 locale (the first of LC_ALL, LC_CTYPE, LANG set), else "u".
const char * micro() {
    static const char * prefix = [] {
        for (const char * name : {"LC_ALL", "LC_CTYPE", "LANG"}) {
            const char * value = std::getenv(name);
            if (value == nullptr || value[0] == '\0') continue;
            std::string v(value);
            std::transform(v.begin(), v.end(), v.begin(), [](unsigned char c) { return char(std::tolower(c)); });
            return v.find("utf-8") != std::string::npos || v.find("utf8") != std::string::npos ? "\u00b5" : "u";
        }
        return "u";
    }();
    return prefix;
}

bool digit(const char c) { return std::isdigit(static_cast<unsigned char>(c)) != 0; }

/// Where a number cell's decimal point is (or would be) and where its number ends and its unit or "%" begins;
/// point is npos if the cell is no number.
struct NumberCell {
    size_t point, end;
};

NumberCell number_cell(std::string_view s) {
    constexpr size_t NONE = std::string_view::npos;
    if (s == "-") return {1, 1};
    size_t i = 0;
    if (i < s.size() && (s[i] == '-' || s[i] == '+')) i++;
    size_t point = NONE;
    if (s.substr(i, 3) == "inf" || s.substr(i, 3) == "nan") {
        i += 3;
        point = i;
    } else {
        size_t digits = 0;
        // A comma groups digits: "1,024"
        auto grouping = [&](const size_t j) { return s[j] == ',' && digits > 0 && j + 1 < s.size() && digit(s[j + 1]); };
        for (; i < s.size() && (digit(s[i]) || grouping(i)); i++) digits += digit(s[i]);
        point = i;
        if (i < s.size() && s[i] == '.') {
            for (i++; i < s.size() && digit(s[i]); i++) digits++;
        }
        if (digits == 0) return {NONE, NONE};
        if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
            i++;
            if (i < s.size() && (s[i] == '+' || s[i] == '-')) i++;
            const size_t exponent = i;
            while (i < s.size() && digit(s[i])) i++;
            if (i == exponent) return {NONE, NONE};
        }
    }
    const std::string_view rest = s.substr(i);
    const bool word = rest.size() > 1 && rest[0] == ' ' && rest.find_first_of(" \n", 1) == NONE;
    return rest.empty() || rest == "%" || word ? NumberCell{point, i} : NumberCell{NONE, NONE};
}

void close_phase() {
    if (phase_open) {
        out("\n", false);
        phase_open = false;
    }
}

} // namespace

std::string format(const char * fmt, ...) {
    va_list args;
    va_start(args, fmt);
    va_list copy;
    va_copy(copy, args);
    const int n = std::vsnprintf(nullptr, 0, fmt, copy);
    va_end(copy);
    std::string out(n > 0 ? static_cast<size_t>(n) : 0, '\0');
    if (n > 0) std::vsnprintf(out.data(), static_cast<size_t>(n) + 1, fmt, args);
    va_end(args);
    return out;
}

std::vector<std::string> align_decimals(std::vector<std::string> column) {
    // The decimal points share a column, and so do the first letters of the units after the numbers
    std::vector<NumberCell> cell(column.size());
    size_t left = 0, right = 0, unit = 0;
    for (size_t i = 0; i < column.size(); i++) {
        cell[i] = number_cell(column[i]);
        if (cell[i].point == std::string_view::npos) continue;
        left = std::max(left, cell[i].point);
        right = std::max(right, cell[i].end - cell[i].point);
        unit = std::max(unit, columns(column[i]) - cell[i].end);
    }
    for (size_t i = 0; i < column.size(); i++) {
        const auto [point, end] = cell[i];
        if (point == std::string_view::npos) continue;
        const size_t tail = columns(column[i]) - end;
        column[i] = std::string(left - point, ' ') + column[i].substr(0, end) + std::string(right - (end - point), ' ') +
                    column[i].substr(end) + std::string(unit - tail, ' ');
    }
    return column;
}

bool color_stdout() {
    static const bool on = want_color(STDOUT_FILENO);
    return on && !sink;
}

bool color_stderr() {
    static const bool on = want_color(STDERR_FILENO);
    return on && !sink;
}

Sink set_sink(Sink s) {
    std::swap(sink, s);
    pending_line.clear();
    return s;
}

std::string style(std::string_view text, Style s) {
    return paint(text, s, color_stdout());
}

std::string style(std::string_view text, Style s, bool on) { return paint(text, s, on); }

void line(std::string_view text) {
    if (!comm::is_root()) return;
    close_phase();
    out(std::string(text) + "\n", true);
}

void section(std::string_view title, std::string_view right) {
    if (!comm::is_root()) return;
    const int used = 4 + static_cast<int>(columns(title)) + (right.empty() ? 0 : 1 + static_cast<int>(columns(right)));
    std::string text = style("== ", Style::DIM) + style(title, Style::BOLD) + " ";
    text += style(std::string(static_cast<size_t>(std::max(3, WIDTH - used - 1)), '='), Style::DIM);
    if (!right.empty()) text += " " + std::string(right);
    line();
    line(text);
}

void item(std::string_view key, std::string_view value) {
    if (!comm::is_root()) return;
    std::string padded(key);
    if (padded.size() < KEY_WIDTH) padded.resize(KEY_WIDTH, ' ');
    line("  " + padded + " " + std::string(value));
}

void items(const Items & list) {
    for (const auto & [key, value] : list) item(key, value);
}

void table(const std::vector<std::string> & header, const std::vector<std::vector<std::string>> & input) {
    std::vector<std::vector<std::string>> rows = input;
    for (size_t c = 0; c < header.size(); c++) {
        std::vector<std::string> column;
        for (const auto & row : rows) {
            if (c < row.size()) column.push_back(row[c]);
        }
        column = align_decimals(std::move(column));
        size_t k = 0;
        for (auto & row : rows) {
            if (c < row.size()) row[c] = column[k++];
        }
    }
    std::vector<size_t> width(header.size());
    for (size_t c = 0; c < header.size(); c++) width[c] = columns(header[c]);
    for (const auto & row : rows) {
        for (size_t c = 0; c < row.size() && c < width.size(); c++) width[c] = std::max(width[c], columns(row[c]));
    }
    const auto text = [&](const std::vector<std::string> & row) {
        std::string out = " ";
        for (size_t c = 0; c < row.size() && c < width.size(); c++) {
            std::string cell = row[c];
            if (c + 1 < row.size()) cell.append(width[c] - columns(cell), ' ');
            out += " " + cell + (c + 1 < row.size() ? " " : "");
        }
        while (!out.empty() && out.back() == ' ') out.pop_back();
        return out;
    };
    line(style(text(header), Style::DIM));
    for (const auto & row : rows) line(text(row));
}

namespace {
PhaseObserver * phase_observer = nullptr;
}

PhaseObserver::PhaseObserver(std::function<void(std::string_view)> on_phase)
    : function(std::move(on_phase)), outer(phase_observer) {
    phase_observer = this;
}
PhaseObserver::~PhaseObserver() { phase_observer = outer; }

void begin_phase(std::string_view name) {
    if (phase_observer) phase_observer->function(name);
    if (!comm::is_root()) return;
    close_phase();
    std::string padded(name);
    if (padded.size() < PHASE_WIDTH) padded.resize(PHASE_WIDTH, ' ');
    out("  " + padded, true);
    phase_open = true;
}

void end_phase(double seconds) {
    if (!comm::is_root()) return;
    // Something printed since begin_phase moved the time onto its own line
    if (!phase_open) out("  " + std::string(PHASE_WIDTH, ' '), false);
    // Lines print one at a time, so each time is aligned against the widest duration() instead of the whole column;
    // "2m 05s" ends where "1.23 ms" does
    const std::vector<std::string> column = align_decimals({duration(seconds), "000.00 ms"});
    const size_t width = columns(column[0]), widest = columns(column[1]);
    std::string text = std::string(width < widest ? widest - width : 0, ' ') + column[0];
    while (!text.empty() && text.back() == ' ') text.pop_back();
    out(text + "\n", true);
    phase_open = false;
}

namespace {

bool verbose = false;
std::vector<std::pair<std::string, uint64_t>> written_since;

void remark(const uint64_t step, const double t, std::string_view kind, std::string_view text) {
    line("  " + style(">>", Style::CYAN) + " step " + count(step) + ", t = " + units::with(format("%.6g", t), "s") +
         ": " + std::string(kind) + ": " + std::string(text));
}

void record(const uint64_t step, const double t, std::string_view kind, std::string_view text,
            const std::vector<std::pair<std::string, std::string>> & fields = {}) {
    json::Object event;
    event.add("type", "event").add("step", step).add("t", t).add("kind", kind).add("text", text);
    for (const auto & [key, value] : fields) event.raw(key, value);
    run_log::write(event);
}

} // namespace

void event(uint64_t step, double t, std::string_view kind, std::string_view text,
           const std::vector<std::pair<std::string, std::string>> & fields) {
    if (!comm::is_root()) return;
    remark(step, t, kind, text);
    record(step, t, kind, text, fields);
}

void written(uint64_t step, double t, std::string_view kind, std::string_view path, std::string_view reason,
             std::string_view writer, const std::vector<WrittenFile> & files) {
    if (!comm::is_root()) return;
    if (verbose) remark(step, t, "wrote " + std::string(kind), path);
    uint64_t bytes = 0;
    std::string list = "[";
    for (const WrittenFile & f : files) {
        if (list.size() > 1) list += ",";
        json::Object o;
        o.add("path", f.path).add("bytes", f.bytes);
        file_hash::add(o, f.hash);
        list += o.str();
        bytes += f.bytes;
    }
    run_log::write(json::Object()
                       .add("type", "output")
                       .add("step", step)
                       .add("t", t)
                       .add("kind", kind)
                       .add("path", path)
                       .add("reason", reason)
                       .add("writer", writer)
                       .add("run_id", provenance::run_id())
                       .add("complete", true)
                       .add("bytes", bytes)
                       .raw("files", list + "]"));
    auto it = std::find_if(written_since.begin(), written_since.end(), [&](const auto & k) { return k.first == kind; });
    if (it == written_since.end()) {
        written_since.emplace_back(std::string(kind), 1);
    } else {
        it->second++;
    }
}

void written(uint64_t step, double t, std::string_view kind, std::string_view path, std::string_view reason,
             std::string_view writer) {
    if (comm::is_root()) written(step, t, kind, path, reason, writer, {written_file(std::string(path))});
}

std::string take_written() {
    std::string out;
    for (const auto & [kind, n] : written_since) out += (out.empty() ? "" : ", ") + count(n) + " " + kind;
    written_since.clear();
    return out;
}

bool written_pending() { return !written_since.empty(); }

void set_verbose(const bool on) { verbose = on; }

std::string diagnostic(const bool is_error, std::string_view code, std::string_view message, const bool color) {
    return paint(std::string(is_error ? "error " : "warning ") + std::string(code) + ":", is_error ? Style::RED : Style::YELLOW,
                 color) +
           " " + std::string(message) + "\n  " + paint(diagnostic_code::docs(code), Style::DIM, color);
}

namespace {
WarningCapture * capture = nullptr;

// One write of the whole line: mpirun of Open MPI 5 (PMIx 5 and 6.1) holds back a stderr line not yet ended and
// prepends it to the rank's next stdout data
void write_line(std::ostream & out, const std::string & text) { out << text + "\n" << std::flush; }
}

WarningCapture::WarningCapture() : outer(capture) { capture = this; }
WarningCapture::~WarningCapture() { capture = outer; }

void warning(std::string_view code, std::string_view message) { warning(code, message, {}); }

void unrecorded_warning(std::string_view code, std::string_view message) {
    if (!comm::is_root()) return;
    if (capture) {
        capture->warnings.emplace_back(code, message);
        return;
    }
    close_phase();
    if (sink) {
        sink(Level::WARNING, code, message);
    } else {
        std::cout << std::flush;
        write_line(std::cerr, diagnostic(false, code, message, color_stderr()));
    }
}

void warning(std::string_view code, std::string_view message,
             const std::vector<std::pair<std::string, std::string>> & fields) {
    if (!comm::is_root()) return;
    unrecorded_warning(code, message);
    json::Object record;
    record.add("type", "warning").add("code", std::string(code)).add("message", message).add(
        "docs", diagnostic_code::docs(code));
    for (const auto & [key, value] : fields) record.raw(key, value);
    run_log::write(record, true);
}

void error(std::string_view code, std::string_view message) {
    close_phase();
    std::string prefix = comm::size() > 1 ? format("[rank %d] ", comm::rank()) : "";
    if (sink) {
        sink(Level::ERROR, code, prefix + std::string(message));
    } else {
        std::cout << std::flush;
        write_line(std::cerr, prefix + diagnostic(true, code, message, color_stderr()));
    }
    run_log::write(json::Object().add("type", "error").add("code", std::string(code)).add("message", message).add(
        "docs", diagnostic_code::docs(code)));
}

std::string count(uint64_t n) {
    std::string digits = std::to_string(n);
    std::string out;
    const size_t len = digits.size();
    for (size_t i = 0; i < len; i++) {
        if (i > 0 && (len - i) % 3 == 0) out += ',';
        out += digits[i];
    }
    return out;
}

std::string count(uint64_t n, std::string_view noun) {
    return count(n) + " " + std::string(noun) + (n == 1 ? "" : "s");
}

std::string duration(double s) {
    if (!std::isfinite(s) || s < 0.0) return "--";
    if (s < 0.9995e-3) return sig3(s * 1.0e6) + " " + micro() + "s";
    if (s < 0.9995) return sig3(s * 1.0e3) + " ms";
    if (s < 59.95) return sig3(s) + " s";
    const uint64_t total = static_cast<uint64_t>(std::llround(s));
    const uint64_t h = total / 3600, m = (total / 60) % 60, sec = total % 60;
    if (h == 0) return format("%llum %02llus", static_cast<unsigned long long>(m), static_cast<unsigned long long>(sec));
    return format("%lluh %02llum", static_cast<unsigned long long>(h), static_cast<unsigned long long>(m));
}

std::string si(double v) {
    if (!std::isfinite(v)) return "--";
    const char * suffix[] = {"", "k", "M", "G", "T", "P"};
    int k = 0;
    while (std::fabs(v) >= 999.5 && k < 5) {
        v /= 1000.0;
        k++;
    }
    return (k == 0 ? format("%.0f", v) : sig3(v)) + suffix[k];
}

std::string real(double v) {
    return format("%.6g", v);
}

} // namespace logging
