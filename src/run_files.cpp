/**
 * @file run_files.cpp
 * @brief `mallard files RUN_DIR`: the manifest of a run directory, from its run
 *        log, and `mallard files --hash`: hashes of files, byte ranges and
 *        prefixes, for planning, resuming and verifying transfers.
 *
 * Objects (snapshots, restart files, the files the run read) are identified by
 * the hash their records give, streams (the run log, CSV files) by their length
 * and the SHA-256 of that prefix. Only what the run log does not record is
 * hashed. docs/design/gui.md, "Content addressing".
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 */

#include <algorithm>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <type_traits>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include "cli.h"
#include "commands.h"
#include "common_io.h"
#include "diagnostic_code.h"
#include "file_hash.h"
#include "interfaces.h"
#include "json.h"
#include "log.h"
#include "provenance.h"

namespace fs = std::filesystem;

namespace {

using logging::count;

std::string text(const json::Value * v) {
    if (!v || v->is_null()) return "";
    if (v->type == json::Value::Type::STRING) return v->string;
    if (v->type == json::Value::Type::NUMBER) return json::number(v->number);
    return "";
}

/** @brief Closes a file descriptor when it goes out of scope. */
struct Descriptor {
    int fd;
    ~Descriptor() {
        if (fd >= 0) ::close(fd);
    }
};

/**
 * @brief SHA-256 of a byte range, and of each chunk it covers when it starts at a chunk boundary (chunk 0: no
 *        chunks), the last one cut by the range's end.
 */
struct RangeHash {
    std::string sha256;
    std::vector<std::string> chunks;
    std::string error;
};

RangeHash hash_range(const std::string & path, uint64_t offset, uint64_t length, uint64_t chunk) {
    RangeHash out;
    const Descriptor file{::open(path.c_str(), O_RDONLY)};
    struct stat st {};
    if (file.fd < 0 || ::fstat(file.fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        out.error = "cannot read it";
        return out;
    }
    const uint64_t size = static_cast<uint64_t>(st.st_size);
    if (offset > size || length > size - offset) {
        out.error = "it has " + count(size, "byte") + ", fewer than the range's end at " + std::to_string(offset + length);
        return out;
    }
    const bool chunked = chunk > 0 && offset % chunk == 0;
    std::vector<char> buffer(size_t(4) << 20);
    provenance::Sha256 whole, part;
    uint64_t at = offset, in_chunk = 0;
    const uint64_t end = offset + length;
    while (at < end) {
        uint64_t want = std::min<uint64_t>(buffer.size(), end - at);
        if (chunked) want = std::min(want, chunk - in_chunk);
        const ssize_t got = ::pread(file.fd, buffer.data(), static_cast<size_t>(want), static_cast<off_t>(at));
        if (got <= 0) {
            out.error = "cannot read it";
            return out;
        }
        const size_t n = static_cast<size_t>(got);
        whole.update(buffer.data(), n);
        at += n;
        if (!chunked) continue;
        part.update(buffer.data(), n);
        in_chunk += n;
        if (in_chunk == chunk || at == end) {
            out.chunks.push_back(part.hex());
            part = provenance::Sha256{};
            in_chunk = 0;
        }
    }
    out.sha256 = whole.hex();
    return out;
}

std::string strings_json(const std::vector<std::string> & items) {
    std::string out = "[";
    for (const std::string & s : items) out += (out.size() > 1 ? "," : "") + json::quote(s);
    return out + "]";
}

std::optional<uint64_t> size_of(const fs::path & file) {
    std::error_code error;
    if (!fs::is_regular_file(file, error)) return std::nullopt;
    const auto size = fs::file_size(file, error);
    if (error) return std::nullopt;
    return static_cast<uint64_t>(size);
}

bool digits(const std::string & s) {
    return !s.empty() && std::all_of(s.begin(), s.end(), [](char c) { return c >= '0' && c <= '9'; });
}

// ---------------------------------------------------------------- --hash

/** @brief The hash of one FILE[:OFFSET:LENGTH]: of the file as its output record gives it, or of the range. */
std::string hash_json(const std::string & spec, uint64_t chunk, bool & ok) {
    std::string path = spec;
    std::optional<std::pair<uint64_t, uint64_t>> range;
    if (const size_t b = spec.rfind(':'); b != std::string::npos && b > 0) {
        if (const size_t a = spec.rfind(':', b - 1); a != std::string::npos && digits(spec.substr(a + 1, b - a - 1)) &&
                                                     digits(spec.substr(b + 1))) {
            path = spec.substr(0, a);
            range = {std::stoull(spec.substr(a + 1, b - a - 1)), std::stoull(spec.substr(b + 1))};
        }
    }
    json::Object o;
    o.add("path", path);
    const std::optional<uint64_t> size = size_of(path);
    if (!size) {
        ok = false;
        return o.add("error", std::string("not a file this can read")).str();
    }
    o.add("bytes", *size);
    if (!range) {
        const file_hash::Hash h = file_hash::of_file(path, chunk);
        if (h.empty()) {
            ok = false;
            return o.add("error", std::string("cannot read it")).str();
        }
        file_hash::add(o, h);
        return o.str();
    }
    const RangeHash h = hash_range(path, range->first, range->second, chunk);
    o.add("offset", range->first).add("length", range->second);
    if (!h.error.empty()) {
        ok = false;
        return o.add("error", h.error).str();
    }
    o.add("sha256", h.sha256);
    if (!h.chunks.empty()) {
        o.add("chunk_bytes", chunk).add("first_chunk", range->first / chunk).raw("chunks", strings_json(h.chunks));
    }
    return o.str();
}

int hashes(const cli::Args & args, const std::string & format) {
    uint64_t chunk = file_hash::DEFAULT_CHUNK_BYTES;
    if (args.has("--chunk-bytes")) {
        const std::string c = args.value_or("--chunk-bytes", "");
        if (!digits(c) || std::stoull(c) == 0) {
            return cli::usage_error(*cli::command("files"), "--chunk-bytes takes a positive number of bytes, not " + c);
        }
        chunk = std::stoull(c);
    }
    bool ok = true;
    std::vector<std::string> results;
    for (const std::string & spec : args.positional) {
        results.push_back(hash_json(spec, chunk, ok));
        if (format == "jsonl") std::cout << results.back() << "\n" << std::flush;
    }
    if (format == "json") {
        std::string list = "[";
        for (const std::string & r : results) list += (list.size() > 1 ? "," : "") + r;
        std::cout << json::Object()
                         .add("schema", interfaces::RUN_FILES.name)
                         .add("version", interfaces::RUN_FILES.version)
                         .raw("hashes", list + "]")
                         .str()
                  << "\n";
    } else if (format == "text") {
        std::vector<std::vector<std::string>> rows;
        for (const std::string & r : results) {
            const json::Value v = json::parse(r);
            std::string what = "file";
            if (v.has("offset")) what = text(v.find("offset")) + "+" + text(v.find("length"));
            std::string hash = text(v.find("sha256"));
            if (hash.empty() && v.has("sha256_tree")) hash = text(v.find("sha256_tree")) + " (chunk tree)";
            rows.push_back({text(v.find("path")), what, text(v.find("bytes")), v.has("error") ? text(v.find("error")) : hash});
        }
        logging::table({"file", "bytes hashed", "file bytes", "SHA-256"}, rows);
    }
    return ok ? 0 : 1;
}

// ---------------------------------------------------------------- the manifest

/** @brief A file of an entry, as recorded: its path, size and hash (sha256, or sha256_tree and its chunks). */
struct Piece {
    std::string path;
    uint64_t bytes = 0;
    json::Value record;
};

/** @brief A line of the manifest: an object (of one or several files), a stream, a live, derived or partial file. */
struct Entry {
    std::string type;  ///< object, stream, live, derived, partial
    std::string role;  ///< output, run_log, input, mesh, read; empty for a file the run log does not record
    std::string path;  ///< relative to the run directory, as recorded
    std::string kind, writer, reason, run_id;
    std::optional<uint64_t> step;
    std::optional<double> t;
    std::vector<Piece> pieces;     ///< recorded objects: their files; the first is the entry's own path if one file
    json::Value hash;              ///< a file read: its record (sha256 or sha256_tree)
    std::optional<uint64_t> bytes;  ///< on disk; for recorded objects, as recorded
    std::string state;             ///< recorded objects and files read: present, missing, differs
    file_hash::Hash computed;      ///< an object the run log does not record: its hash
    std::string prefix_sha256;     ///< a stream: SHA-256 of its first bytes
};

json::Value * member(json::Value & v, const std::string & key) {
    for (size_t i = 0; i < v.names.size(); i++) {
        if (v.names[i] == key) return &v.members[i];
    }
    return nullptr;
}

/** @brief The run log of a run directory, read for its manifest. */
struct Log {
    bool found = false;
    bool running = false;  ///< its last run has no end record
    std::string run_id;    ///< of the last run
    std::vector<json::Value> starts;
    std::vector<json::Value> outputs;  ///< every output record, each with the files a rewind moved renamed
};

Log read_log(const fs::path & dir) {
    Log log;
    std::ifstream in(dir / "mallard.jsonl");
    for (std::string line; std::getline(in, line);) {
        json::Value v;
        try {
            v = json::parse(line);
        } catch (const std::exception &) {
            continue;  // A last line cut short by a run that was killed
        }
        log.found = true;
        const std::string type = text(v.find("type"));
        if (type == "start") {
            // The files a rewind set aside are found where it put them
            const json::Value * restart = v.find("restart");
            const json::Value * moved = restart ? restart->find("superseded") : nullptr;
            if (moved && moved->type == json::Value::Type::ARRAY) {
                std::map<std::string, std::string> to;
                for (const json::Value & m : moved->array) to[text(m.find("path"))] = text(m.find("to"));
                const auto rename = [&](json::Value & record) {
                    json::Value * path = member(record, "path");
                    if (path && to.contains(path->string)) path->string = to[path->string];
                };
                for (json::Value & record : log.outputs) {
                    rename(record);
                    if (json::Value * files = member(record, "files")) {
                        for (json::Value & f : files->array) rename(f);
                    }
                }
            }
            log.run_id = text(v.find("run_id"));
            log.running = true;
            log.starts.push_back(std::move(v));
        } else if (type == "end") {
            log.running = false;
        } else if (type == "output") {
            log.outputs.push_back(std::move(v));
        }
    }
    return log;
}

/** @brief Whether a record of a file gives its hash: files appended to in place have none. */
bool hashed(const json::Value & f) { return f.has("sha256") || f.has("sha256_tree"); }

fs::path on_disk(const fs::path & dir, const std::string & path) {
    return fs::path(path).is_absolute() ? fs::path(path) : dir / path;
}

/** @brief Derived files, which readers regenerate: series indexes and the run report. */
bool derived_name(const std::string & name) {
    for (const char * ext : {".pvd", ".vtkhdf.series", ".xmf"}) {
        if (name.ends_with(ext)) return true;
    }
    return name == "report.html";
}

std::vector<Entry> manifest(const fs::path & dir, const Log & log) {
    std::vector<Entry> entries;
    const auto key = [&](const std::string & path) {
        const fs::path p = on_disk(dir, path).lexically_normal();
        const fs::path relative = p.lexically_relative(dir);
        return (relative.empty() ? p : relative).generic_string();
    };

    // What the runs read: the input, the mesh and every other file, of the latest run that read each
    std::vector<Entry> read;
    std::map<std::string, size_t> read_at;
    for (const json::Value & start : log.starts) {
        const json::Value * block = start.find("provenance");
        if (!block) continue;
        const auto add = [&](const std::string & role, const std::string & kind, const std::string & path,
                             const json::Value & record) {
            if (path.empty()) return;
            Entry e;
            e.type = "object";
            e.role = role;
            e.kind = kind;
            e.path = path;
            e.run_id = text(start.find("run_id"));
            json::Value hash;
            hash.type = json::Value::Type::OBJECT;
            for (const char * k : {"sha256", "sha256_tree", "chunk_bytes"}) {
                if (const json::Value * v = record.find(k)) {
                    hash.names.push_back(k);
                    hash.members.push_back(*v);
                }
            }
            e.hash = hash;
            const auto [it, added] = read_at.emplace(role + "\n" + key(path), read.size());
            if (added) {
                read.push_back(std::move(e));
            } else {
                read[it->second] = std::move(e);
            }
        };
        if (const json::Value * input = block->find("input")) add("input", "input", text(input->find("file")), *input);
        if (const json::Value * mesh = block->find("mesh"); mesh && text(mesh->find("type")) == "file") {
            add("mesh", "mesh", text(mesh->find("file")), *mesh);
        }
        if (const json::Value * files = block->find("files"); files && files->type == json::Value::Type::ARRAY) {
            for (const json::Value & f : files->array) add("read", text(f.find("kind")), text(f.find("path")), f);
        }
    }
    for (Entry & e : read) {
        const fs::path file = on_disk(dir, e.path);
        std::error_code error;
        e.bytes = size_of(file);
        e.state = fs::exists(file, error) ? "present" : "missing";
        entries.push_back(std::move(e));
    }

    // What they wrote: each output record is an object of its files (a snapshot and its pieces); a file a later
    // record names again is that record's
    std::map<std::string, size_t> latest;  ///< file -> index of the record that names it last
    for (size_t r = 0; r < log.outputs.size(); r++) {
        if (const json::Value * files = log.outputs[r].find("files")) {
            for (const json::Value & f : files->array) latest[key(text(f.find("path")))] = r;
        }
    }
    std::set<std::string> streams, live;
    for (size_t r = 0; r < log.outputs.size(); r++) {
        const json::Value & record = log.outputs[r];
        const json::Value * files = record.find("files");
        if (!files || files->type != json::Value::Type::ARRAY) continue;
        Entry e;
        e.type = "object";
        e.role = "output";
        e.path = text(record.find("path"));
        e.kind = text(record.find("kind"));
        e.writer = text(record.find("writer"));
        e.reason = text(record.find("reason"));
        e.run_id = text(record.find("run_id"));
        if (const json::Value * s = record.find("step"); s && s->type == json::Value::Type::NUMBER) {
            e.step = static_cast<uint64_t>(s->number);
        }
        if (const json::Value * t = record.find("t"); t && t->type == json::Value::Type::NUMBER) e.t = t->number;
        for (const json::Value & f : files->array) {
            const std::string path = text(f.find("path"));
            if (latest[key(path)] != r) continue;
            if (!hashed(f)) {
                // Appended to in place: the run log, CSV files, a probe's HDF5 file
                (path.ends_with(".csv") ? streams : live).insert(key(path));
                continue;
            }
            const json::Value * bytes = f.find("bytes");
            e.pieces.push_back({path, bytes ? static_cast<uint64_t>(bytes->number) : 0, f});
        }
        if (e.pieces.empty()) continue;
        // The record's own path first: the file that opens the object (a .pvtu before its pieces)
        std::stable_partition(e.pieces.begin(), e.pieces.end(), [&](const Piece & p) { return p.path == e.path; });
        uint64_t total = 0;
        e.state = "present";
        for (const Piece & p : e.pieces) {
            total += p.bytes;
            const std::optional<uint64_t> size = size_of(on_disk(dir, p.path));
            if (!size) {
                e.state = "missing";
            } else if (*size != p.bytes && e.state == "present") {
                e.state = "differs";
            }
        }
        e.bytes = total;
        entries.push_back(std::move(e));
    }

    // Streams: the run log, and the CSV files of forces, integrals and probes that the runs' inputs name
    std::set<std::string> writers;
    for (const json::Value & start : log.starts) {
        const json::Value * resolved = start.find("provenance") ? start["provenance"].find("input") : nullptr;
        resolved = resolved ? resolved->find("resolved") : nullptr;
        if (!resolved || resolved->type != json::Value::Type::STRING) continue;
        try {
            for (const std::string & f : small_outputs(resolved->string, writers)) streams.insert(key(f));
        } catch (const std::exception &) {
            // An input this build cannot read: its CSV files are listed as files the run log does not record
        }
    }
    for (const json::Value & record : log.outputs) {
        if (text(record.find("kind")) == "vtkhdf") writers.insert(text(record.find("writer")));
    }
    const auto add_file = [&](const std::string & type, const std::string & role, const std::string & path,
                              const std::string & kind) {
        Entry e;
        e.type = type;
        e.role = role;
        e.path = path;
        e.kind = kind;
        e.bytes = size_of(on_disk(dir, path));
        if (!e.bytes) return;
        if (type == "stream") e.prefix_sha256 = hash_range(on_disk(dir, path).string(), 0, *e.bytes, 0).sha256;
        entries.push_back(std::move(e));
    };
    if (log.found) add_file("stream", "run_log", "mallard.jsonl", "run_log");
    for (const std::string & s : streams) add_file("stream", "output", s, "csv");
    for (const std::string & l : live) {
        std::string kind;
        for (const json::Value & record : log.outputs) {
            if (record.find("files")) {
                for (const json::Value & f : record["files"].array) {
                    if (key(text(f.find("path"))) == l) kind = text(record.find("kind"));
                }
            }
        }
        add_file("live", "output", l, kind);
    }

    // Files in the directory that the run log does not record: derived, partial, or objects it never named
    std::set<std::string> listed;
    for (const Entry & e : entries) {
        listed.insert(key(e.path));
        for (const Piece & p : e.pieces) listed.insert(key(p.path));
    }
    std::set<std::string> indexes;  ///< VTKHDF series indexes: PREFIX.vtkhdf over PREFIX_<n>.vtkhdf
    for (const std::string & w : writers) {
        if (!w.empty()) indexes.insert(key(w + ".vtkhdf"));
    }
    std::vector<std::string> unrecorded;
    std::error_code error;
    for (auto it = fs::recursive_directory_iterator(dir, fs::directory_options::skip_permission_denied, error);
         !error && it != fs::recursive_directory_iterator(); it.increment(error)) {
        if (!it->is_regular_file(error)) continue;
        const std::string path = it->path().lexically_relative(dir).generic_string();
        if (!listed.contains(path)) unrecorded.push_back(path);
    }
    std::sort(unrecorded.begin(), unrecorded.end());
    for (const std::string & path : unrecorded) {
        const std::string name = fs::path(path).filename().string();
        if (path.ends_with(PARTIAL)) {
            add_file("partial", "", path, "");
        } else if (derived_name(name) || indexes.contains(path)) {
            add_file("derived", "", path, "");
        } else if (name == "mallard.run.json" || name == "STOP" || name == "CHECKPOINT" || name == "SET") {
            add_file("live", "", path, "");
        } else {
            Entry e;
            e.type = "object";
            e.path = path;
            e.bytes = size_of(dir / path);
            e.computed = file_hash::of_file((dir / path).string());
            if (!e.bytes || e.computed.empty()) continue;
            entries.push_back(std::move(e));
        }
    }
    return entries;
}

// ---------------------------------------------------------------- selection

struct Selection {
    std::optional<uint64_t> step_min, step_max;
    std::optional<double> t_min, t_max;
    std::set<std::string> kinds, writers, roles, types;

    bool selects(const Entry & e) const {
        if ((step_min || step_max) && (!e.step || (step_min && *e.step < *step_min) || (step_max && *e.step > *step_max))) {
            return false;
        }
        if ((t_min || t_max) && (!e.t || (t_min && *e.t < *t_min) || (t_max && *e.t > *t_max))) return false;
        if (!kinds.empty() && !kinds.contains(e.kind)) return false;
        if (!writers.empty() && !writers.contains(e.writer)) return false;
        if (!roles.empty() && !roles.contains(e.role.empty() ? "unrecorded" : e.role)) return false;
        return types.empty() || types.contains(e.type);
    }
};

std::set<std::string> listed_values(const std::string & list) {
    std::set<std::string> out;
    size_t at = 0;
    while (at <= list.size()) {
        const size_t comma = std::min(list.find(',', at), list.size());
        if (comma > at) out.insert(list.substr(at, comma - at));
        at = comma + 1;
    }
    return out;
}

/** @brief "A:B", "A:", ":B" or "A" into its bounds; false if a bound is not a number. */
template <typename T>
bool bounds(const std::string & value, std::optional<T> & low, std::optional<T> & high) {
    const size_t colon = value.find(':');
    const auto number = [](const std::string & s, std::optional<T> & out) {
        if (s.empty()) return true;
        try {
            size_t used = 0;
            if constexpr (std::is_integral_v<T>) {
                if (!digits(s)) return false;
                out = static_cast<T>(std::stoull(s, &used));
            } else {
                out = static_cast<T>(std::stod(s, &used));
            }
            return used == s.size();
        } catch (const std::exception &) {
            return false;
        }
    };
    if (colon == std::string::npos) {
        if (value.empty() || !number(value, low)) return false;
        high = low;
        return true;
    }
    return number(value.substr(0, colon), low) && number(value.substr(colon + 1), high) && (low || high);
}

// ---------------------------------------------------------------- output

std::string entry_json(const Entry & e, bool pieces) {
    json::Object o;
    o.add("type", e.type);
    o.raw("role", e.role.empty() ? "null" : json::quote(e.role));
    o.add("path", e.path);
    if (!e.kind.empty()) o.add("kind", e.kind);
    if (!e.writer.empty()) o.add("writer", e.writer);
    if (e.step) o.add("step", *e.step);
    if (e.t) o.add("t", *e.t);
    if (!e.reason.empty()) o.add("reason", e.reason);
    if (!e.run_id.empty()) o.add("run_id", e.run_id);
    o.raw("bytes", e.bytes ? std::to_string(*e.bytes) : "null");
    if (!e.state.empty()) o.add("state", e.state);
    if (!e.pieces.empty()) {
        o.add("pieces", e.pieces.size());
        if (e.pieces.size() == 1) {
            for (const char * k : {"sha256", "sha256_tree", "chunk_bytes"}) {
                if (const json::Value * v = e.pieces[0].record.find(k)) o.raw(k, json::dump(*v));
            }
        }
        if (pieces) {
            std::string list = "[";
            for (const Piece & p : e.pieces) {
                json::Object f;
                f.add("path", p.path).add("bytes", p.bytes);
                for (const char * k : {"sha256", "sha256_tree", "chunk_bytes", "chunks"}) {
                    if (const json::Value * v = p.record.find(k)) f.raw(k, json::dump(*v));
                }
                list += (list.size() > 1 ? "," : "") + f.str();
            }
            o.raw("files", list + "]");
        }
    }
    if (e.hash.type == json::Value::Type::OBJECT) {
        for (size_t i = 0; i < e.hash.names.size(); i++) o.raw(e.hash.names[i], json::dump(e.hash.members[i]));
    }
    if (!e.computed.sha256.empty()) o.add("sha256", e.computed.sha256);
    if (!e.computed.sha256_tree.empty()) {
        o.add("sha256_tree", e.computed.sha256_tree).add("chunk_bytes", e.computed.chunk_bytes);
        if (pieces) o.raw("chunks", strings_json(e.computed.chunks));
    }
    if (!e.prefix_sha256.empty()) o.add("prefix_sha256", e.prefix_sha256);
    return o.str();
}

/** @brief Counts and bytes of the entries, each file counted once, in all and by type. */
std::string summary_json(const std::vector<const Entry *> & selected) {
    struct Totals {
        uint64_t entries = 0, files = 0, bytes = 0;
    };
    Totals all;
    std::map<std::string, Totals> by_type;
    std::set<std::string> counted;
    for (const Entry * e : selected) {
        Totals & t = by_type[e->type];
        t.entries++;
        all.entries++;
        if (e->pieces.empty()) {
            if (!counted.insert(e->path).second) continue;
            const uint64_t bytes = e->bytes.value_or(0);
            t.files++;
            t.bytes += bytes;
            all.files++;
            all.bytes += bytes;
        }
        for (const Piece & p : e->pieces) {
            if (!counted.insert(p.path).second) continue;
            t.files++;
            t.bytes += p.bytes;
            all.files++;
            all.bytes += p.bytes;
        }
    }
    const auto totals = [](const Totals & t) {
        return json::Object().add("entries", t.entries).add("files", t.files).add("bytes", t.bytes).str();
    };
    json::Object types;
    for (const auto & [type, t] : by_type) types.raw(type, totals(t));
    return json::Object()
        .add("entries", all.entries)
        .add("files", all.files)
        .add("bytes", all.bytes)
        .raw("by_type", types.str())
        .str();
}

std::string header_json(const std::string & dir, const Log & log) {
    json::Object o;
    o.add("schema", interfaces::RUN_FILES.name).add("version", interfaces::RUN_FILES.version).add("directory", dir);
    o.raw("run_id", log.run_id.empty() ? "null" : json::quote(log.run_id));
    o.add("running", log.running);
    return o.str();
}

std::string short_hash(const Entry & e) {
    std::string h;
    if (e.pieces.size() == 1) h = file_hash::recorded(e.pieces[0].record);
    if (h.empty() && e.hash.type == json::Value::Type::OBJECT) h = file_hash::recorded(e.hash);
    if (h.empty()) h = e.computed.sha256.empty() ? e.computed.sha256_tree : e.computed.sha256;
    if (h.empty()) h = e.prefix_sha256;
    return h.substr(0, 16);
}

int run_manifest(const cli::Args & args, const std::string & format) {
    const std::string dir = args.positional[0];
    Selection select;
    const cli::Command & files = *cli::command("files");
    if (args.has("--steps") && !bounds(args.value_or("--steps", ""), select.step_min, select.step_max)) {
        return cli::usage_error(files, "--steps takes STEP, FIRST:LAST, FIRST: or :LAST, not " + args.value_or("--steps", ""));
    }
    if (args.has("--times") && !bounds(args.value_or("--times", ""), select.t_min, select.t_max)) {
        return cli::usage_error(files, "--times takes T, T0:T1, T0: or :T1 in seconds, not " + args.value_or("--times", ""));
    }
    select.kinds = listed_values(args.value_or("--kinds", ""));
    select.writers = listed_values(args.value_or("--writers", ""));
    select.roles = listed_values(args.value_or("--roles", ""));
    select.types = listed_values(args.value_or("--types", ""));
    for (const std::string & t : select.types) {
        if (t != "object" && t != "stream" && t != "live" && t != "derived" && t != "partial") {
            return cli::usage_error(files, "--types takes object, stream, live, derived and partial, not " + t);
        }
    }

    const Log log = read_log(dir);
    if (!log.found) {
        logging::error(diagnostic_code::LIST, "mallard files: " + dir + " has no run log (mallard.jsonl) to list its "
                                              "files from: a run directory of Mallard 0.10 and later has one, unless "
                                              "[output] run_log = \"\"");
        return 1;
    }
    fs::path root = fs::path(dir).lexically_normal();
    if (!root.has_filename() && root.has_parent_path()) root = root.parent_path();
    const std::vector<Entry> entries = manifest(root, log);
    std::vector<const Entry *> selected;
    for (const Entry & e : entries) {
        if (select.selects(e)) selected.push_back(&e);
    }
    const bool pieces = args.has("--pieces");
    const bool summary = args.has("--summary");
    bool damaged = false;
    for (const Entry * e : selected) damaged = damaged || (e->state == "missing" && e->role == "output") || e->state == "differs";

    if (format == "jsonl") {
        std::cout << header_json(dir, log) << "\n";
        if (summary) {
            std::cout << "{\"type\":\"summary\"," << summary_json(selected).substr(1) << "\n";
        } else {
            for (const Entry * e : selected) std::cout << entry_json(*e, pieces) << "\n";
        }
        return damaged ? 1 : 0;
    }
    if (format == "json") {
        std::string out = header_json(dir, log);
        out.pop_back();
        out += ",\"summary\":" + summary_json(selected);
        if (!summary) {
            std::string list = "[";
            for (const Entry * e : selected) list += (list.size() > 1 ? "," : "") + entry_json(*e, pieces);
            out += ",\"files\":" + list + "]";
        }
        std::cout << out << "}\n";
        return damaged ? 1 : 0;
    }

    const json::Value s = json::parse(summary_json(selected));
    logging::section("Files of " + dir, count(static_cast<uint64_t>(s["files"].number), "file") + ", " +
                                             count(static_cast<uint64_t>(s["bytes"].number), "byte"));
    logging::item("Run", log.run_id + (log.running ? " (running, or killed: no end record)" : ""));
    std::vector<std::vector<std::string>> rows;
    for (const std::string & type : s["by_type"].keys()) {
        const json::Value & t = s["by_type"][type];
        rows.push_back({type, count(static_cast<uint64_t>(t["entries"].number)),
                        count(static_cast<uint64_t>(t["files"].number)), count(static_cast<uint64_t>(t["bytes"].number))});
    }
    logging::table({"type", "entries", "files", "bytes"}, rows);
    if (summary) return damaged ? 1 : 0;
    rows.clear();
    for (const Entry * e : selected) {
        rows.push_back({e->type, e->role.empty() ? "-" : e->role, e->path, e->kind.empty() ? "-" : e->kind,
                        e->step ? std::to_string(*e->step) : "-", e->t ? json::number(*e->t) : "-",
                        e->bytes ? count(*e->bytes) : "-", e->pieces.size() > 1 ? std::to_string(e->pieces.size()) : "",
                        short_hash(*e), e->state.empty() ? "" : e->state});
        if (pieces && e->pieces.size() > 1) {
            for (const Piece & p : e->pieces) {
                rows.push_back({"", "", "  " + p.path, "", "", "", count(p.bytes), "",
                                file_hash::recorded(p.record).substr(0, 16), ""});
            }
        }
    }
    logging::section("Files", count(selected.size()) + (selected.size() == 1 ? " entry" : " entries"));
    logging::table({"type", "role", "path", "kind", "step", "t [s]", "bytes", "pieces", "hash", "state"}, rows);
    return damaged ? 1 : 0;
}

} // namespace

int run_files_main(const cli::Args & args) {
    const std::string format = args.value_or("--format", "text");
    if (format != "text" && format != "json" && format != "jsonl") {
        return cli::usage_error(*cli::command("files"), "--format takes text, json or jsonl, not " + format);
    }
    try {
        return args.has("--hash") ? hashes(args, format) : run_manifest(args, format);
    } catch (const std::exception & e) {
        logging::error(diagnostic_code::LIST, std::string("mallard files: ") + e.what());
        return 1;
    }
}
