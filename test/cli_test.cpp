/**
 * @file cli_test.cpp
 * @brief Every command of the mallard executable has a help page that covers
 *        its options, usage errors point at it, and the CLI docs match it.
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <regex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>

#include "archive.h"
#include "build_info.h"
#include "cli.h"
#include "comm.h"
#include "common_typedef.h"
#include "data_paths.h"
#include "expression.h"
#include "file_hash.h"
#include "interfaces.h"
#include "json.h"
#include "json_schema.h"
#include "liquid_library.h"
#include "output_reader.h"
#include "provenance.h"

#ifdef Mallard_HAS_HDF5
#include "hdf5_util.h"
#endif

extern char ** environ;

namespace {

namespace fs = std::filesystem;

struct Result {
    int status = -1;
    std::string out, err;
};

std::string read_file(const fs::path & path) {
    std::ifstream in(path);
    std::stringstream text;
    text << in.rdbuf();
    return text.str();
}

/** @brief The front end next to the solver of this build, else the solver. */
std::string mallard() {
    const fs::path solver = mallard_executable();
    const fs::path front_end = solver.parent_path() / "mallard";
    return fs::exists(front_end) ? front_end.string() : solver.string();
}

/**
 * @brief Runs mallard with these arguments, outside any MPI launcher this test runs under; killed after a minute.
 *        launched: under the MPI launcher of the build, for commands that start MPI (an MPI library need not
 *        start a process without its launcher).
 */
Result run(const std::vector<std::string> & args, bool launched = false) {
    std::vector<std::string> command;
#ifdef MALLARD_MPIEXEC
    if (launched) command = {MALLARD_MPIEXEC, "-n", "1"};
#else
    (void)launched;
#endif
    command.push_back(mallard());
    command.insert(command.end(), args.begin(), args.end());
    std::vector<std::string> env;
    for (char ** e = environ; *e; e++) {
        const std::string var = *e;
        bool launcher = false;
        for (const char * prefix : {"OMPI_", "PMIX_", "PRTE_", "PMI_", "HYDRA_", "MPIR_", "I_MPI_"}) {
            launcher = launcher || var.rfind(prefix, 0) == 0;
        }
        if (!launcher) env.push_back(var);
    }
    std::vector<char *> argv, envp;
    for (auto & a : command) argv.push_back(a.data());
    for (auto & e : env) envp.push_back(e.data());
    argv.push_back(nullptr);
    envp.push_back(nullptr);
    const pid_t pid = fork();
    if (pid == 0) {
        setpgid(0, 0);
        const int out = open("out.txt", O_WRONLY | O_CREAT | O_TRUNC, 0644);
        const int err = open("err.txt", O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (out < 0 || err < 0) _exit(126);
        dup2(out, 1);
        dup2(err, 2);
        execve(argv[0], argv.data(), envp.data());
        _exit(127);
    }
    Result r;
    if (pid < 0) return r;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::minutes(1);
    int wstatus = 0;
    bool hung = false;
    while (waitpid(pid, &wstatus, WNOHANG) == 0) {
        if (std::chrono::steady_clock::now() > deadline) {
            hung = true;
            kill(-pid, SIGKILL);
            waitpid(pid, &wstatus, 0);
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    if (!hung && WIFEXITED(wstatus)) r.status = WEXITSTATUS(wstatus);
    r.out = read_file("out.txt");
    r.err = read_file("err.txt");
    if (hung) r.err += "\n(killed: no exit within a minute)";
    return r;
}

std::vector<std::string> words(std::string_view name) {
    std::vector<std::string> out;
    std::istringstream in{std::string(name)};
    for (std::string w; in >> w;) out.push_back(w);
    return out;
}

bool contains(const std::string & text, std::string_view part) { return text.find(part) != std::string::npos; }

/** @brief A time as mallard info prints it: the run's time in this build's precision, %.9g. */
std::string printed_time(double t) {
    char out[32];
    std::snprintf(out, sizeof out, "%.9g", static_cast<double>(static_cast<rtype>(t)));
    return out;
}

/** @brief Whether a line of text starts with these cells, columns apart (two spaces or more). */
bool has_row(const std::string & text, const std::vector<std::string> & cells) {
    std::istringstream in(text);
    for (std::string line; std::getline(in, line);) {
        std::vector<std::string> found;
        size_t at = line.find_first_not_of(' ');
        while (at != std::string::npos) {
            const size_t end = line.find("  ", at);
            found.push_back(line.substr(at, end == std::string::npos ? std::string::npos : end - at));
            at = end == std::string::npos ? end : line.find_first_not_of(' ', end);
        }
        if (found.size() >= cells.size() && std::equal(cells.begin(), cells.end(), found.begin())) return true;
    }
    return false;
}

/** @brief The help page as the CLI docs show it: the build's version as <version>. */
template <typename T>
std::string docs_page(const T & command) {
    std::ostringstream out;
    cli::print_help(out, command);
    std::string page = out.str();
    const std::string version = mallard_version();
    for (size_t pos = page.find(version); pos != std::string::npos; pos = page.find(version, pos)) {
        page.replace(pos, version.size(), "<version>");
    }
    return page;
}

#define SKIP_UNDER_MPI() \
    if (comm::size() > 1) GTEST_SKIP() << "runs mallard itself"

} // namespace

TEST(CliTest, EveryCommandIsComplete) {
    const auto groups = cli::groups();
    for (const cli::Command & c : cli::commands()) {
        SCOPED_TRACE(cli::title(c));
        EXPECT_NE(std::find(groups.begin(), groups.end(), c.group), groups.end()) << c.group;
        EXPECT_FALSE(c.summary.empty());
        EXPECT_FALSE(c.synopsis.empty());
        EXPECT_FALSE(c.description.empty());
        EXPECT_FALSE(c.examples.empty());
        EXPECT_FALSE(c.exit_status.empty());
        EXPECT_NE(c.run, nullptr);
        const auto w = words(c.name);
        if (w.size() > 1) {
            const auto families = cli::families();
            EXPECT_TRUE(std::any_of(families.begin(), families.end(), [&](const cli::Family & f) {
                return f.name == w[0];
            })) << "no family " << w[0];
        }
    }
}

TEST(CliTest, HelpOfEveryCommandCoversItsOptions) {
    SKIP_UNDER_MPI();
    for (const cli::Command & c : cli::commands()) {
        const std::string title = cli::title(c);
        SCOPED_TRACE(title);
        for (const std::vector<std::string> & tail : {std::vector<std::string>{"--help"}, {"-h"}}) {
            std::vector<std::string> args = words(c.name);
            args.insert(args.end(), tail.begin(), tail.end());
            const Result r = run(args);
            EXPECT_EQ(r.status, 0) << r.err;
            EXPECT_TRUE(contains(r.out, "Usage: " + title)) << r.out;
            EXPECT_TRUE(contains(r.out, cli::docs_url(c))) << r.out;
            for (const cli::Option & o : c.options) {
                EXPECT_TRUE(contains(r.out, o.name)) << o.name;
                if (!o.alias.empty()) {
                    EXPECT_TRUE(contains(r.out, o.alias)) << o.alias;
                }
            }
        }
    }
}

TEST(CliTest, HelpAnywhereInTheArgumentsShowsThePage) {
    SKIP_UNDER_MPI();
    const Result r = run({"check", "missing.toml", "--ranks", "4", "--help"});
    EXPECT_EQ(r.status, 0) << r.err;
    EXPECT_TRUE(contains(r.out, "Usage: mallard check")) << r.out;
    const Result convert = run({"mesh", "convert", "missing.msh", "--help"});
    EXPECT_EQ(convert.status, 0) << convert.err;
    EXPECT_TRUE(contains(convert.out, "Usage: mallard mesh convert")) << convert.out;
}

TEST(CliTest, TopLevelPageListsEveryCommandAndFamily) {
    SKIP_UNDER_MPI();
    const Result r = run({"--help"});
    EXPECT_EQ(r.status, 0) << r.err;
    for (const cli::Command & c : cli::commands()) {
        if (!c.name.empty()) {
            EXPECT_TRUE(contains(r.out, cli::title(c) + " ")) << c.name;
        }
    }
    for (const cli::Option & o : cli::global_options()) EXPECT_TRUE(contains(r.out, o.name)) << o.name;
    for (const cli::Family & f : cli::families()) {
        const Result page = run({std::string(f.name), "--help"});
        EXPECT_EQ(page.status, 0) << f.name << ": " << page.err;
        for (const cli::Command & c : cli::commands()) {
            const auto w = words(c.name);
            if (w.size() > 1 && w[0] == f.name) {
                EXPECT_TRUE(contains(page.out, cli::title(c))) << c.name;
            }
        }
    }
}

TEST(CliTest, UnknownOptionIsAUsageErrorPointingAtHelp) {
    SKIP_UNDER_MPI();
    for (const cli::Command & c : cli::commands()) {
        const std::string title = cli::title(c);
        SCOPED_TRACE(title);
        std::vector<std::string> args = words(c.name);
        args.push_back("--no-such-option");
        const Result r = run(args);
        EXPECT_EQ(r.status, 2);
        EXPECT_EQ(r.err, "error E-USAGE: " + title + ": unknown option --no-such-option (see " + title +
                             " --help)\n  docs/guide/running.md#e-usage\n");
    }
    const Result r = run({"no-such-command"});
    EXPECT_EQ(r.status, 2);
    EXPECT_EQ(r.err, "error E-USAGE: mallard: unknown command no-such-command; to run an input file, give it with -i: "
                     "mallard -i no-such-command (see mallard --help)\n  docs/guide/running.md#e-usage\n");
    const Result typo = run({"chek", "input.toml"});
    EXPECT_EQ(typo.status, 2);
    EXPECT_EQ(typo.err, "error E-USAGE: mallard: unknown command chek (did you mean \"check\"?)\n"
                        "  docs/guide/running.md#e-usage\n");
    const Result dim = run({"--dim", "4", "-i", "input.toml"});
    EXPECT_EQ(dim.status, 2);
    EXPECT_EQ(dim.err, "error E-USAGE: mallard: --dim takes 2 or 3 (see mallard --help)\n"
                       "  docs/guide/running.md#e-usage\n");
}

TEST(CliTest, CommandErrorsHaveTheirCode) {
    SKIP_UNDER_MPI();
    const Result r = run({"info", "no_such_file.vtkhdf"});
    EXPECT_EQ(r.status, 1);
    EXPECT_EQ(r.err.rfind("error E-INFO: mallard info: ", 0), 0u) << r.err;
    EXPECT_NE(r.err.find("\n  docs/guide/running.md#e-info\n"), std::string::npos) << r.err;
}

TEST(CliTest, UserDocsShowEveryHelpPage) {
    const fs::path docs = fs::path(source_dir()) / "docs" / "guide" / "cli.md";
    if (!fs::exists(docs)) GTEST_SKIP() << "no docs in " << source_dir();
    const std::string text = read_file(docs);
    for (const cli::Command & c : cli::commands()) {
        EXPECT_TRUE(contains(text, "```text\n" + docs_page(c) + "```\n"))
            << cli::title(c) << ": docs/guide/cli.md is out of date; "
            << "python tools/docs/cli.py --mallard build/src/mallard updates it";
    }
    for (const cli::Family & f : cli::families()) {
        EXPECT_TRUE(contains(text, "```text\n" + docs_page(f) + "```\n")) << f.name << ": docs/guide/cli.md is out of date";
    }
}

TEST(CliTest, InstallVerifyRunsEachSolverAgainstTheExactSolution) {
    SKIP_UNDER_MPI();
    const Result r = run({"install", "verify", "--format", "json", "--kokkos-num-threads=2"});
    ASSERT_EQ(r.status, 0) << r.out << r.err;
    const json::Value v = json::parse(r.out);
    EXPECT_EQ(v["schema"].string, "mallard-install-verify");
    EXPECT_EQ(v["version"].number, 1);
    EXPECT_TRUE(v["passed"].boolean);
    EXPECT_EQ(v["mallard"].string, mallard_version());
    std::vector<std::string> names;
    for (const json::Value & c : v["checks"].array) {
        SCOPED_TRACE(c["name"].string + " " + c["detail"].string);
        EXPECT_TRUE(c["passed"].boolean);
        if (c["dim"].number != Mallard_DIM) continue;
        names.push_back(c["name"].string);
        if (c["name"].string == "run") {
            EXPECT_NEAR(c["monitors"]["min_rho"].number, 0.125, 0.0025);
            EXPECT_NEAR(c["monitors"]["max_mach"].number, 0.929, 0.05);
            EXPECT_GT(c["steps"].number, 0);
        }
    }
    EXPECT_EQ(names, (std::vector<std::string>{"environment", "run"}));
}

TEST(CliTest, InstallVerifyFailsTheChecksALauncherCannotRun) {
    SKIP_UNDER_MPI();
    const Result r = run({"install", "verify", "--format", "json", "--launcher", "false"});
    EXPECT_EQ(r.status, 1) << r.out << r.err;
    const json::Value v = json::parse(r.out);
    EXPECT_FALSE(v["passed"].boolean);
    ASSERT_FALSE(v["checks"].array.empty());
    for (const json::Value & c : v["checks"].array) {
        EXPECT_FALSE(c["passed"].boolean) << c["name"].string;
        EXPECT_EQ(c["detail"].string.rfind("exit 1", 0), 0u) << c["detail"].string;
    }
    const Result text = run({"install", "verify", "--launcher", "false"});
    EXPECT_EQ(text.status, 1);
    EXPECT_TRUE(contains(text.out, "The install does not work")) << text.out;
}

TEST(CliTest, TestOptionsOnItsPageReachGoogleTest) {
    const cli::Command & test = *cli::command("test");
    cli::Args parsed;
    std::string error;
    ASSERT_TRUE(cli::parse(test, {"--gtest_filter=Sod*", "--gtest_list_tests", "--gtest_shuffle", "--dim", "2"},
                           parsed, error))
        << error;
    const std::vector<std::string> gtest = {"--gtest_filter=Sod*", "--gtest_list_tests", "--gtest_shuffle"};
    EXPECT_EQ(parsed.passthrough, gtest);
    EXPECT_EQ(parsed.value_or("--dim", ""), "2");
}

TEST(CliTest, TestHelpIsMallardsPageAlone) {
    SKIP_UNDER_MPI();
    const Result r = run({"test", "--help"});
    EXPECT_EQ(r.status, 0) << r.err;
    std::ostringstream page;
    cli::print_help(page, *cli::command("test"));
    EXPECT_EQ(r.out, page.str());
}

TEST(CliTest, InputUpgradeSaysWhereItLookedForTheMesh) {
    SKIP_UNDER_MPI();
    // The mesh sits next to the input, but relative paths start from the working directory, as in a run
    const fs::path dir = "upgrade_case";
    fs::create_directories(dir);
    fs::copy_file(source_dir() + "/test/data/meshes/cyl3d.msh", dir / "mesh.msh", fs::copy_options::overwrite_existing);
    std::ofstream(dir / "input.toml") << "[mesh]\nfilename = \"mesh.msh\"\n[[mesh.curved]]\nzone = \"wall\"\n"
                                         "shape = \"sphere\"\ncenter = [0, 0, 0]\nradius = 1\n";
    const std::string input = (dir / "input.toml").string();
    const Result r = run({"input", "upgrade", input});
    EXPECT_EQ(r.status, 1);
    EXPECT_TRUE(contains(r.err, "can't tell 2D or 3D: mesh file 'mesh.msh' not found relative to the working "
                                "directory (" + fs::current_path().string() + "); run from the directory you run "
                                "the case in, or pass --dim 2|3"))
        << r.err;
    const Result stated = run({"input", "upgrade", "--dim", "3", input});
    EXPECT_EQ(stated.status, 0) << stated.err;
    EXPECT_TRUE(contains(stated.out, "type = \"sphere\"\nfilled = false")) << stated.out;
}

namespace {

/** @brief Whether two JSON values are equal, member names and order included. */
bool same(const json::Value & a, const json::Value & b) {
    if (a.type != b.type || a.boolean != b.boolean || a.number != b.number || a.string != b.string ||
        a.names != b.names || a.array.size() != b.array.size()) {
        return false;
    }
    for (size_t i = 0; i < a.array.size(); i++) {
        if (!same(a.array[i], b.array[i])) return false;
    }
    for (size_t i = 0; i < a.members.size(); i++) {
        if (!same(a.members[i], b.members[i])) return false;
    }
    return true;
}

/** @brief Runs a two-step case in the working directory: VTU snapshots and restart files under case/. */
Result small_run() {
    const bool three = Mallard_DIM == 3;
    std::ofstream("small.toml")
        << "[run]\nn_steps = 2\ndt = 1.0e-3\n[mesh]\ntype = \"cartesian\"\nNx = 4\nNy = 3\nLx = 1.0\nLy = 1.0\n"
        << (three ? "Nz = 3\nLz = 1.0\n[[periodic]]\nzones = [\"back\", \"front\"]\n" : "")
        << "[[periodic]]\nzones = [\"left\", \"right\"]\n[[periodic]]\nzones = [\"bottom\", \"top\"]\n"
        << "[initialize]\ntype = \"analytical\"\nrho = \"1.0 + 0.3 * x\"\n"
        << (three ? "u = [\"0.3\", \"0.0\", \"0.0\"]\n" : "u = [\"0.3\", \"0.0\"]\n")
        << "p = \"1.0\"\n[physics]\ntype = \"euler\"\ngamma = 1.4\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\n"
        << "[[write_data]]\nprefix = \"case/flow\"\nformat = \"vtu\"\ninterval = 2\nfields = [\"RHO\", \"U\"]\n"
        << "[[write_data]]\nprefix = \"case/restart\"\nformat = \"restart\"\ninterval = 2\n";
    return run({"-i", "small.toml", "--kokkos-num-threads=1"}, true);
}

} // namespace

TEST(CliTest, InfoOfAPastReleasesRestartFileSaysWhatIsInIt) {
    SKIP_UNDER_MPI();
    const std::string file = source_dir() + "/test/data/formats/v0.8.0/gas_000002.restart";
    const Result r = run({"info", file}, true);
    EXPECT_EQ(r.status, 0) << r.err;
    const std::vector<std::vector<std::string>> rows = {
        {"Kind", "restart"},
        {"Format", "restart, version 2"},
        {"Values", "2D, double precision"},
        {"Simulated time", "t = 0.0288616582 s, step 2"},
        {"Note", "no run block: written before Mallard 0.9, or not by Mallard"},
        {"Note", "no snapshot block (written before Mallard 0.10): step and time are the format's own records; "
                 "reason, run and stored precision are unknown"},
        {"cells"},
        {"30"},
        {"field", "units", "components", "min", "max", "description"},
        {"RHO", "kg m-3", "1"},
        {"RHOE", "kg m-1 s-2", "1"},
    };
    for (const auto & row : rows) EXPECT_TRUE(has_row(r.out, row)) << row[0] << "\n" << r.out;
    const Result input = run({"info", "--input", file}, true);
    EXPECT_EQ(input.status, 1);
    EXPECT_TRUE(contains(input.err, "has no run block")) << input.err;
    EXPECT_FALSE(contains(r.out, "This snapshot")) << r.out;
}

TEST(CliTest, InfoOfARunsFilesGivesItsInputAndFields) {
    SKIP_UNDER_MPI();
    const Result ran = small_run();
    ASSERT_EQ(ran.status, 0) << ran.err;
    const Result resolved = run({"input", "resolve", "small.toml"}, true);
    ASSERT_EQ(resolved.status, 0) << resolved.err;
    const Result input = run({"info", "--input", "case/flow_000002.vtu"}, true);
    EXPECT_EQ(input.status, 0) << input.err;
    EXPECT_EQ(input.out, resolved.out);
    EXPECT_EQ(run({"info", "--input", "case/restart_000002.restart"}, true).out, resolved.out);

    const Result text = run({"info", "case/flow_000002.vtu"}, true);
    ASSERT_EQ(text.status, 0) << text.err;
    const std::vector<std::vector<std::string>> rows = {
        {"Kind", "snapshot"},
        {"Simulated time", "t = " + printed_time(2.0e-3) + " s, step 2"},
        {"cells", "points"},
        {Mallard_DIM == 3 ? "36" : "12"},
        {"axis", "min [m]", "max [m]"},
        {"x", "0", "1"},
        {"field", "units", "components", "min", "max", "value", "stored", "description"},
        {"RHO", "kg m-3", "1"},
        {"U", "m s-1", "3"},
        {"Input file", "small.toml"},
        {"Input recorded", "resolved; mallard info --input prints it"},
        {"Restarted from", "no: a fresh start"},
        {"Step", "2"},
        {"Time", printed_time(2.0e-3) + " s"},
        {"Reason", "interval"},
        {"Format", "vtu, version 1"},
    };
    for (const auto & row : rows) EXPECT_TRUE(has_row(text.out, row)) << row[0] << "\n" << text.out;
    // The run's block and this snapshot's, in that order, each its own section
    const size_t run_section = text.out.find("Run ="), snapshot_section = text.out.find("This snapshot =");
    ASSERT_NE(run_section, std::string::npos) << text.out;
    ASSERT_NE(snapshot_section, std::string::npos) << text.out;
    EXPECT_LT(run_section, snapshot_section);
    EXPECT_TRUE(contains(text.out, "same for every file of the run")) << text.out;
    EXPECT_TRUE(contains(text.out, "ranges at t = " + printed_time(2.0e-3) + " s")) << text.out;
    EXPECT_EQ(run({"info", "--format", "yaml", "case/flow_000002.vtu"}, true).status, 2);

    const Result described = run({"info", "--format", "json", "case/flow_000002.vtu"}, true);
    ASSERT_EQ(described.status, 0) << described.err;
    const json::Value v = json::parse(described.out);
    EXPECT_EQ(v["kind"].string, "snapshot");
    EXPECT_EQ(v["format"].string, "VTU");
    EXPECT_EQ(v["dim"].number, Mallard_DIM);
    EXPECT_EQ(v["mesh"]["cells"].number, Mallard_DIM == 3 ? 36 : 12);
    EXPECT_NEAR(v["snapshots"].array.at(0)["t"].number, 2.0e-3, 1e-8);
    const auto & fields = v["fields"].array;
    ASSERT_EQ(fields.size(), 2u);
    EXPECT_EQ(fields[0]["name"].string, "RHO");
    EXPECT_EQ(fields[0]["units"].string, "kg m-3");
    EXPECT_EQ(fields[1]["name"].string, "U");
    EXPECT_EQ(fields[1]["components"].number, 3);
    EXPECT_NEAR(fields[0]["min"].number, 1.0, 0.1);
    EXPECT_EQ(v["run"]["input"]["file"].string, "small.toml");
    const json::Value & snapshot = v["snapshots"].array.at(0);
    EXPECT_EQ(snapshot["step"].number, 2);
    EXPECT_EQ(snapshot["snapshot"]["step"].number, 2);
    EXPECT_EQ(snapshot["snapshot"]["reason"].string, "interval");
    EXPECT_EQ(snapshot["run_id"].string, v["run"]["run"]["run_id"].string);
    EXPECT_EQ(snapshot["snapshot"]["run_id"].string, v["run"]["run"]["run_id"].string);
    const auto & recorded = snapshot["snapshot"]["fields"].array;
    ASSERT_EQ(recorded.size(), 2u);
    EXPECT_EQ(recorded[0]["value"].string, "cell_average");
    EXPECT_EQ(recorded[1]["value"].string, "cell_state");
}

TEST(CliTest, InfoAndDiffSayWhetherProbeValuesArePointValuesOrOfCells) {
    SKIP_UNDER_MPI();
    const bool three = Mallard_DIM == 3;
    std::ofstream input("probes.toml");
    input << "[run]\nn_steps = 2\ndt = 1.0e-3\n[mesh]\ntype = \"cartesian\"\nNx = 8\nNy = 8\nLx = 1.0\nLy = 1.0\n"
          << (three ? "Nz = 4\nLz = 1.0\n[[periodic]]\nzones = [\"back\", \"front\"]\n" : "")
          << "[[periodic]]\nzones = [\"left\", \"right\"]\n[[periodic]]\nzones = [\"bottom\", \"top\"]\n"
          << "[initialize]\ntype = \"analytical\"\nrho = \"1.0 + 0.3 * x * x\"\n"
          << (three ? "u = [\"0.3\", \"0.0\", \"0.0\"]\n" : "u = [\"0.3\", \"0.0\"]\n")
          << "p = \"1.0\"\n[physics]\ntype = \"euler\"\ngamma = 1.4\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\n"
          << "[numerics.face_reconstruction]\ntype = \"TENO\"\norder = 3\n";
    for (const char * sampling : {"cell", "point"}) {
        input << "[[probes]]\nname = \"" << sampling << "\"\nsampling = \"" << sampling << "\"\nformat = \"vtp\"\n"
              << "file = \"case/" << sampling << ".pvd\"\nfields = [\"RHO\", \"P\"]\nn_points = 5\n"
              << "start = " << (three ? "[0.1, 0.3, 0.4]" : "[0.1, 0.3]") << "\nend = "
              << (three ? "[0.9, 0.3, 0.4]" : "[0.9, 0.3]") << "\ninterval = 2\n";
    }
    input.close();
    const Result ran = run({"-i", "probes.toml", "--kokkos-num-threads=1"}, true);
    ASSERT_EQ(ran.status, 0) << ran.err;

    const Result point = run({"info", "case/point.pvd"}, true);
    ASSERT_EQ(point.status, 0) << point.err;
    EXPECT_TRUE(has_row(point.out, {"Point values", "TENO, order 3; falling back to linear_least_squares, then "
                                                    "cell_average"}))
        << point.out;
    const Result cell = run({"info", "case/cell.pvd"}, true);
    ASSERT_EQ(cell.status, 0) << cell.err;
    EXPECT_FALSE(contains(cell.out, "Point values")) << cell.out;

    const Result compared = run({"diff", "case/cell.pvd", "case/point.pvd", "--tol", "1", "--format", "json"}, true);
    EXPECT_EQ(compared.status, 0) << compared.err;
    const json::Value v = json::parse(compared.out);
    EXPECT_EQ(v["result"].string, "warning");
    std::map<std::string, const json::Value *> fields;
    for (const json::Value & f : v["fields"].array) fields[f["name"].string] = &f;
    ASSERT_TRUE(fields.count("RHO") && fields.count("P")) << compared.out;
    EXPECT_EQ((*fields["RHO"])["value_a"].string, "cell_average");
    EXPECT_EQ((*fields["RHO"])["value_b"].string, "point_value");
    EXPECT_EQ((*fields["RHO"])["status"].string, "warning");
    EXPECT_EQ((*fields["P"])["value_a"].string, "cell_state");
    const Result text = run({"diff", "case/cell.pvd", "case/point.pvd", "--tol", "1"}, true);
    EXPECT_TRUE(has_row(text.out, {"WARN", "RHO", "cell_average", "point_value"})) << text.out;
    EXPECT_TRUE(contains(text.out, "different kinds of values")) << text.out;
    const Result itself = run({"diff", "case/point.pvd", "case/point.pvd", "--format", "json"}, true);
    EXPECT_EQ(json::parse(itself.out)["result"].string, "ok") << itself.out;
}

TEST(CliTest, InfoOfARunDirectoryListsItsRunAndFiles) {
    SKIP_UNDER_MPI();
    ASSERT_EQ(small_run().status, 0);
    const Result r = run({"info", "."}, true);
    EXPECT_EQ(r.status, 0) << r.err;
    const std::vector<std::vector<std::string>> rows = {
        {"Ended (finished): n_steps = 2 reached, at step 2, t = 0.002 s"},
        {"Last snapshot: case/flow_000002.vtu, step 2, t = 0.002 s"},
        {"Last restart: case/restart_000002.restart, step 2, t = 0.002 s"},
        {"file", "kind", "times", "first t [s]", "last t [s]", "last step", "fields", "format"},
        {"case/flow.pvd", "snapshot", "2", "0", printed_time(2.0e-3), "2", "2", "PVD series index (VTU snapshots)"},
        {"case/restart_000002.restart", "restart", "1", printed_time(2.0e-3), printed_time(2.0e-3), "2", Mallard_DIM == 3 ? "5" : "4", "restart"},
    };
    for (const auto & row : rows) EXPECT_TRUE(has_row(r.out, row)) << row[0] << "\n" << r.out;
    // A series is listed by its index, not its snapshots
    EXPECT_FALSE(has_row(r.out, {"case/flow_000002.vtu"})) << r.out;
    EXPECT_EQ(run({"info", "--input", "."}, true).out, run({"input", "resolve", "small.toml"}, true).out);
}

TEST(CliTest, InfoOfARunDirectorySummarizesItsOutcomeHealthCostAndWarnings) {
    SKIP_UNDER_MPI();
    ASSERT_EQ(small_run().status, 0);
    std::ofstream("mallard.jsonl", std::ios::app) << R"({"type":"warning","message":"a recorded warning"})" << "\n";
    const Result r = run({"info", "."}, true);
    EXPECT_EQ(r.status, 0) << r.err;
    const auto heading = [&](const std::string & title, const std::string & status) {
        return std::regex_search(r.out, std::regex("== " + title + " =+ " + status + "\n"));
    };
    EXPECT_TRUE(heading("Outcome", "WARN")) << r.out;
    EXPECT_TRUE(has_row(r.out, {"Ended (finished): n_steps = 2 reached, at step 2, t = 0.002 s"})) << r.out;
    EXPECT_TRUE(heading("Health", "ok")) << r.out;
    EXPECT_TRUE(has_row(r.out, {"quantity", "value", "units", "step", "at"})) << r.out;
    EXPECT_TRUE(has_row(r.out, {"steps", "2", "steps", "this run's"})) << r.out;
    EXPECT_TRUE(heading("Warnings", "WARN")) << r.out;
    EXPECT_TRUE(has_row(r.out, {"- a recorded warning"})) << r.out;
    std::istringstream lines(r.out);
    std::string line, previous = "";
    for (bool first = true; std::getline(lines, line); first = false, previous = line) {
        if (!first && line.starts_with("== ")) {
            EXPECT_EQ(previous, "") << line << "\n" << r.out;
        }
    }
}

TEST(CliTest, InfoOfARunDirectoryChecksItsFilesAgainstTheirRecords) {
    SKIP_UNDER_MPI();
    ASSERT_EQ(small_run().status, 0);
    const Result clean = run({"info", "--verify", "."}, true);
    EXPECT_EQ(clean.status, 0) << clean.out;
    EXPECT_TRUE(has_row(clean.out, {"Recorded files", "all present, as written"})) << clean.out;

    // Same size, other contents: only the hash tells
    const std::string vtu = "case/flow_000000.vtu";
    {
        std::fstream f(vtu, std::ios::in | std::ios::out | std::ios::binary);
        f.seekg(-2, std::ios::end);
        const char c = static_cast<char>(f.get());
        f.seekp(-2, std::ios::end);
        f.put(c == 'x' ? 'y' : 'x');
    }
    EXPECT_EQ(run({"info", "."}, true).status, 0);
    const Result changed = run({"info", "--verify", "."}, true);
    EXPECT_EQ(changed.status, 1);
    EXPECT_TRUE(has_row(changed.out, {vtu, "its contents differ from what the run wrote (SHA-256)"})) << changed.out;

    const std::string restart = "case/restart_000002.restart";
    fs::resize_file(restart, fs::file_size(restart) - 8);
    const Result cut = run({"info", "."}, true);
    EXPECT_EQ(cut.status, 1);
    EXPECT_TRUE(contains(cut.out, "the run wrote")) << cut.out;
    EXPECT_TRUE(contains(cut.out, "changed or cut short since")) << cut.out;

    // A file whose write did not finish keeps its temporary name, and is refused
    fs::copy_file("case/flow_000002.vtu", "case/flow_000004.vtu.partial");
    const Result partial = run({"info", "case/flow_000004.vtu.partial"}, true);
    EXPECT_EQ(partial.status, 1);
    EXPECT_TRUE(contains(partial.err, "its write did not finish")) << partial.err;
    EXPECT_TRUE(contains(run({"info", "."}, true).out, "its write did not finish"));
}

TEST(CliTest, InfoOfAMeshFileReportsItsQualityAndWritesIt) {
    SKIP_UNDER_MPI();
    const std::string mesh =
        source_dir() + (Mallard_DIM == 3 ? "/test/data/meshes/cyl3d.msh" : "/test/data/meshes/cyl2d.msh");
    const Result r = run({"info", "--mesh-fields", "quality", mesh}, true);
    EXPECT_EQ(r.status, 0) << r.err;
    const std::vector<std::vector<std::string>> rows = {
        {"Format", "Gmsh"},
        {"boundary zone", "faces"},
        {"metric", "units", "max", "mean", "limit", "cells over limit"},
        {"non-orthogonality", "deg"},
        {"skewness", "dimensionless"},
        {"aspect ratio", "dimensionless"},
        {"volume ratio", "dimensionless"},
        {"metric", "value", "cell", "x [m]", "y [m]"},
    };
    for (const auto & row : rows) EXPECT_TRUE(has_row(r.out, row)) << row[0] << "\n" << r.out;
    size_t written = 0;
    for (const auto & entry : fs::directory_iterator(".")) {
        written += entry.path().filename().string().starts_with("quality_");
    }
    EXPECT_EQ(written, 1u);
    const Result not_a_mesh =
        run({"info", "--mesh-fields", "quality", source_dir() + "/test/data/formats/gas.toml"}, true);
    EXPECT_EQ(not_a_mesh.status, 2);
    EXPECT_TRUE(contains(not_a_mesh.err, "--mesh-fields takes a mesh file")) << not_a_mesh.err;
}

TEST(CliTest, InfoOfAMeshFileListsItsCaseViewBlocksWithTheirZones) {
    SKIP_UNDER_MPI();
    const std::string mesh =
        source_dir() + (Mallard_DIM == 3 ? "/test/data/meshes/cyl3d.msh" : "/test/data/meshes/cyl2d.msh");
    const Result r = run({"info", "--view", "view", "--format", "json", mesh}, true);
    ASSERT_EQ(r.status, 0) << r.err;
    const json::Value view = json::parse(r.out)["view"];
    EXPECT_EQ(view["schema"].string, interfaces::CASE_VIEW.name);
    EXPECT_TRUE(view["geometry_only"].boolean);
    size_t zones = 0;
    for (const json::Value & b : view["blocks"].array) {
        if (b["kind"].string != "boundary") continue;
        zones++;
        EXPECT_EQ(b["zone"].string, b["name"].string);
        EXPECT_TRUE(b["key"].is_null());
        EXPECT_GT(b["cells"].number, 0.0);
    }
    EXPECT_GT(zones, 0u);
}

TEST(CliTest, GeometryOnlyChecksRefuseTheOptionsOfTheWholeCheck) {
    SKIP_UNDER_MPI();
    const Result r = run({"check", "input.toml", "--geometry-only", "--initial", "state"});
    EXPECT_EQ(r.status, 2);
    EXPECT_TRUE(contains(r.err, "--initial needs the whole check, not --geometry-only")) << r.err;
}

namespace {

/** @brief The working directory moved to dir while it lives. */
struct InDirectory {
    fs::path previous = fs::current_path();
    explicit InDirectory(const fs::path & dir) { fs::current_path(dir); }
    ~InDirectory() { fs::current_path(previous); }
};

/** @brief A flow past a cylinder whose mesh is outside its run directory, and whose probe points are inside it. */
void write_pack_case() {
    const bool three = Mallard_DIM == 3;
    fs::create_directories("study/data");
    fs::create_directories("study/run");
    fs::copy_file(source_dir() + (three ? "/test/data/meshes/cyl3d.msh" : "/test/data/meshes/cyl2d.msh"),
                  "study/data/cyl.msh");
    std::ofstream("study/run/points.txt") << (three ? "0.6 0.0 0.15\n0.0 0.7 0.15\n" : "0.6 0.0\n0.0 0.7\n");
    const std::string u = three ? "[0.2, 0.0, 0.0]" : "[0.2, 0.0]";
    std::ofstream input("study/run/input.toml");
    input << "[run]\nn_steps = 4\ncfl = 0.5\n[mesh]\ntype = \"file\"\nfilename = \"../data/cyl.msh\"\n"
          << "[initialize]\ntype = \"analytical\"\nT = \"0.7142857142857143\"\np = \"0.7142857142857143 * (1 + "
             "0.1 * x)\"\nu = "
          << (three ? "[\"0.2\", \"0.05 * y\", \"0.0\"]" : "[\"0.2\", \"0.05 * y\"]") << "\n"
          << "[physics]\ntype = \"euler\"\ngamma = 1.4\np_ref = 0.7142857142857143\nT_ref = 0.7142857142857143\n"
          << "rho_ref = 1.0\n[numerics]\nriemann_solver = \"HLLC\"\n[numerics.face_reconstruction]\ntype = \"MUSCL\"\n";
    for (const char * zone : {"inlet", "outlet"}) {
        input << "[[boundaries]]\nname = \"" << zone << "\"\ntype = \"farfield\"\nu = " << u
              << "\np = 0.7142857142857143\nT = 0.7142857142857143\n";
    }
    for (const std::string zone : {"walls", "cylinder", "back", "front"}) {
        if (three || (zone != "back" && zone != "front")) input << "[[boundaries]]\nname = \"" << zone << "\"\ntype = \"symmetry\"\n";
    }
    input << "[[forces]]\nzone = \"cylinder\"\ninterval = 1\nfile = \"solut/forces.csv\"\n"
          << "[[probes]]\nname = \"pts\"\ntype = \"points\"\npoints_file = \"points.txt\"\ninterval = 1\n"
          << "fields = [\"RHO\"]\n"
          << "[[write_data]]\nprefix = \"solut/flow\"\nformat = \"vtu\"\ninterval = 2\nfields = [\"RHO\"]\n"
          << "[[write_data]]\nprefix = \"solut/restart\"\nformat = \"restart\"\ninterval = 2\n";
}

std::vector<std::string> words_of(const std::string & command) {
    std::istringstream in(command);
    std::vector<std::string> out;
    for (std::string w; in >> w;) out.push_back(w);
    return out;
}

/** @brief The manifest's files of a role, by path. */
std::vector<std::string> paths_of(const json::Value & manifest, const std::string & role) {
    std::vector<std::string> out;
    for (const auto & f : manifest["files"].array) {
        if (f["role"].string == role) out.push_back(f["path"].string);
    }
    return out;
}

} // namespace

TEST(CliTest, PackReproducesARunBitForBit) {
    SKIP_UNDER_MPI();
    if (std::system("tar --version > /dev/null 2>&1") != 0) GTEST_SKIP() << "no tar";
    write_pack_case();
    {
        // A run, then one continued from its restart file given on the command line
        const InDirectory in("study/run");
        ASSERT_EQ(run({"-i", "input.toml", "--kokkos-num-threads=1"}, true).status, 0) << read_file("err.txt");
        const Result continued =
            run({"-i", "input.toml", "--restart", "solut/restart_000002.restart", "--kokkos-num-threads=1"}, true);
        ASSERT_EQ(continued.status, 0) << continued.err;
    }
    const std::string name = std::string("study") + (archive::have_gzip() ? ".tar.gz" : ".tar");
    const Result packed = run({"pack", "study/run", "-o", name}, true);
    ASSERT_EQ(packed.status, 0) << packed.err;
    const Result verified = run({"pack", "--verify", name}, true);
    EXPECT_EQ(verified.status, 0) << verified.out << verified.err;
    EXPECT_TRUE(has_row(verified.out, {"Against the run", "4 files checked against the SHA-256 the run recorded"}))
        << verified.out;

    fs::create_directories("elsewhere");
    ASSERT_EQ(std::system(("tar -xf " + name + " -C elsewhere").c_str()), 0);
    const json::Value manifest = json::parse(read_file("elsewhere/study/manifest.json"));
    // The mesh is one level up, so the case keeps the run directory's name below the layout around it
    EXPECT_EQ(manifest["rerun"]["directory"].string, "case/run");
    EXPECT_EQ(manifest["rerun"]["command"].string,
              "mallard -i input.toml --restart solut/restart_000002.restart");
    EXPECT_EQ(paths_of(manifest, "mesh"), std::vector<std::string>{"case/data/cyl.msh"});
    std::vector<std::string> read = paths_of(manifest, "read");
    std::sort(read.begin(), read.end());
    EXPECT_EQ(read, (std::vector<std::string>{"case/run/points.txt", "case/run/solut/restart_000002.restart"}));
    // Small outputs: the CSV files, not the snapshots
    const std::vector<std::string> outputs = paths_of(manifest, "output");
    EXPECT_EQ(outputs, (std::vector<std::string>{"output/solut/forces.csv", "output/probe_pts.csv"}));

    {
        const InDirectory in("elsewhere/study/case/run");
        std::vector<std::string> command = words_of(manifest["rerun"]["command"].string);
        command.erase(command.begin());
        command.push_back("--kokkos-num-threads=1");
        const Result rerun = run(command, true);
        ASSERT_EQ(rerun.status, 0) << rerun.err;
        const fs::path original = fs::path("../../../../study/run/solut");
        for (const char * file : {"restart_000004.restart", "flow_000004.vtu"}) {
            const Result same = run({"diff", (original / file).string(), (fs::path("solut") / file).string()}, true);
            EXPECT_EQ(same.status, 0) << file << "\n" << same.out << same.err;
        }
    }

    // A file changed since the archive was made, and one added, are found; so is one changed since the run read it
    {
        std::fstream points("elsewhere/study/case/run/points.txt", std::ios::in | std::ios::out | std::ios::binary);
        points.seekp(0);
        points.put('1');
    }
    ASSERT_EQ(std::system("cd elsewhere && COPYFILE_DISABLE=1 tar -cf ../tampered.tar study"), 0);
    const Result tampered = run({"pack", "--verify", "tampered.tar"}, true);
    EXPECT_EQ(tampered.status, 1);
    EXPECT_TRUE(has_row(tampered.out, {"case/run/points.txt", "its SHA-256 differs from the manifest's"}))
        << tampered.out;
    EXPECT_TRUE(has_row(tampered.out, {"case/run/points.txt", "differs from what the run read (its run block's SHA-256)"}))
        << tampered.out;
    EXPECT_TRUE(has_row(tampered.out, {"case/run/mallard.jsonl", "not in the manifest"})) << tampered.out;
    const Result tampered_json = run({"pack", "--verify", "tampered.tar", "--format", "json"}, true);
    EXPECT_EQ(tampered_json.status, 1);
    const json::Value report = json::parse(tampered_json.out);
    EXPECT_EQ(report["result"].string, "differs");
    EXPECT_FALSE(report["problems"].array.empty()) << tampered_json.out;
    std::ofstream("study/run/points.txt", std::ios::app) << "\n";
    const Result changed = run({"pack", "study/run", "-o", "changed.tar"}, true);
    EXPECT_EQ(changed.status, 1);
    EXPECT_TRUE(contains(changed.err, "changed since the run read it")) << changed.err;
    EXPECT_FALSE(fs::exists("changed.tar"));
    EXPECT_FALSE(fs::exists("changed.tar.partial"));
}

namespace {

/** @brief The entries of a manifest of mallard files RUN_DIR --format json, by path and role. */
std::map<std::string, json::Value> manifest_entries(const json::Value & manifest) {
    std::map<std::string, json::Value> out;
    for (const json::Value & e : manifest["files"].array) {
        out[e["path"].string + (e["role"].is_null() ? "" : " " + e["role"].string)] = e;
    }
    return out;
}

} // namespace

TEST(CliTest, FilesOfARunDirectoryIdentifiesEachFileForACopyToBePlannedResumedAndVerified) {
    SKIP_UNDER_MPI();
    write_pack_case();
    {
        // A run, then one rewound to its first restart file: the files of step 4 are set aside, then written again
        const InDirectory in("study/run");
        ASSERT_EQ(run({"-i", "input.toml", "--kokkos-num-threads=1"}, true).status, 0) << read_file("err.txt");
        ASSERT_EQ(run({"-i", "input.toml", "--restart", "solut/restart_000002.restart", "--kokkos-num-threads=1"}, true)
                      .status,
                  0);
    }
    fs::copy_file("study/run/solut/flow_000004.vtu", "study/run/solut/flow_000006.vtu.partial");
    std::ofstream("study/run/notes.txt") << "not the run's\n";
    const Result r = run({"files", "study/run", "--format", "json"}, true);
    ASSERT_EQ(r.status, 0) << r.out << r.err;
    const json::Value manifest = json::parse(r.out);
    const json_schema::Schemas schemas(source_dir() + "/schemas");
    for (const std::string & e : schemas.validate("mallard-run-files.v1.schema.json", manifest)) ADD_FAILURE() << e;
    EXPECT_FALSE(manifest["running"].boolean);
    const std::map<std::string, json::Value> entries = manifest_entries(manifest);
    const auto entry = [&](const std::string & key) {
        const auto it = entries.find(key);
        return it == entries.end() ? json::Value{} : it->second;
    };
    const auto sha256_of = [](const std::string & file) { return provenance::sha256_file("study/run/" + file); };

    // Objects by the hash their records give, each record one object: as the file is
    for (const std::string file : {"solut/restart_000004.restart", "solut/flow_000004.vtu", "solut/flow_000000.vtu"}) {
        const json::Value e = entry(file + " output");
        ASSERT_EQ(e["type"].string, "object") << file << "\n" << r.out;
        EXPECT_EQ(e["sha256"].string, sha256_of(file)) << file;
        EXPECT_EQ(e["bytes"].number, static_cast<double>(fs::file_size("study/run/" + file))) << file;
        EXPECT_EQ(e["state"].string, "present") << file;
        EXPECT_EQ(e["pieces"].number, 1.0) << file;
    }
    EXPECT_EQ(entry("solut/restart_000004.restart output")["step"].number, 4.0);
    // What the rewind set aside is found where it went
    size_t rewound = 0;
    for (const auto & [key, e] : entries) {
        if (!contains(key, ".rewound/")) continue;
        rewound++;
        EXPECT_EQ(e["state"].string, "present") << key;
        EXPECT_EQ(e["sha256"].string, sha256_of(e["path"].string)) << key;
    }
    EXPECT_GE(rewound, 2u) << r.out;
    // The files the runs read, with their roles; the restart the second read is also one the first wrote
    EXPECT_EQ(entry("input.toml input")["sha256"].string, sha256_of("input.toml"));
    EXPECT_EQ(entry("../data/cyl.msh mesh")["sha256"].string, sha256_of("../data/cyl.msh"));
    EXPECT_EQ(entry("points.txt read")["state"].string, "present");
    EXPECT_EQ(entry("solut/restart_000002.restart read")["kind"].string, "restart");
    // Streams by their length and the SHA-256 of that prefix, which --hash of a range gives too
    for (const std::string file : {"mallard.jsonl", "solut/forces.csv", "probe_pts.csv"}) {
        const json::Value e = entry(file + (file == "mallard.jsonl" ? " run_log" : " output"));
        ASSERT_EQ(e["type"].string, "stream") << file << "\n" << r.out;
        const auto bytes = static_cast<uint64_t>(e["bytes"].number);
        const Result prefix = run({"files", "--hash", "study/run/" + file + ":0:" + std::to_string(bytes), "--format",
                                   "json"}, true);
        ASSERT_EQ(prefix.status, 0) << prefix.err;
        EXPECT_EQ(json::parse(prefix.out)["hashes"].array.at(0)["sha256"].string, e["prefix_sha256"].string) << file;
    }
    // What the run log does not record: derived, partial, and hashed here
    EXPECT_EQ(entry("solut/flow.pvd")["type"].string, "derived");
    EXPECT_EQ(entry("solut/flow_000006.vtu.partial")["type"].string, "partial");
    EXPECT_EQ(entry("notes.txt")["type"].string, "object");
    EXPECT_EQ(entry("notes.txt")["sha256"].string, sha256_of("notes.txt"));

    // Selections priced without the list, each file once
    const Result restarts = run({"files", "study/run", "--summary", "--kinds", "restart", "--format", "json"}, true);
    ASSERT_EQ(restarts.status, 0) << restarts.err;
    const json::Value summary = json::parse(restarts.out);
    EXPECT_FALSE(summary.has("files"));
    uint64_t bytes = 0, files = 0;
    for (const auto & [key, e] : entries) {
        if (e.has("kind") && e["kind"].string == "restart" && e["role"].string == "output") {
            bytes += static_cast<uint64_t>(e["bytes"].number);
            files++;
        }
    }
    EXPECT_EQ(summary["summary"]["files"].number, static_cast<double>(files));
    EXPECT_EQ(summary["summary"]["bytes"].number, static_cast<double>(bytes));
    const Result step4 = run({"files", "study/run", "--steps", "4", "--roles", "output", "--format", "jsonl", "--pieces"}, true);
    ASSERT_EQ(step4.status, 0) << step4.err;
    std::istringstream lines(step4.out);
    std::string line;
    std::getline(lines, line);
    EXPECT_EQ(json::parse(line)["schema"].string, "mallard-run-files");
    size_t n = 0;
    for (; std::getline(lines, line); n++) {
        const json::Value e = json::parse(line);
        EXPECT_EQ(e["step"].number, 4.0) << line;
        ASSERT_EQ(e["files"].array.size(), 1u) << line;
        EXPECT_EQ(e["files"].array[0]["sha256"].string, e["sha256"].string) << line;
    }
    EXPECT_GE(n, 2u) << step4.out;

    // A recorded output that is gone, or cut short, fails the manifest
    fs::resize_file("study/run/solut/flow_000002.vtu", fs::file_size("study/run/solut/flow_000002.vtu") - 1);
    fs::remove("study/run/solut/flow_000004.vtu");
    const Result damaged = run({"files", "study/run", "--format", "json"}, true);
    EXPECT_EQ(damaged.status, 1);
    const std::map<std::string, json::Value> after = manifest_entries(json::parse(damaged.out));
    EXPECT_EQ(after.at("solut/flow_000004.vtu output")["state"].string, "missing");
    EXPECT_EQ(after.at("solut/flow_000002.vtu output")["state"].string, "differs");
    EXPECT_TRUE(has_row(run({"files", "study/run"}, true).out, {"object", "output", "solut/flow_000004.vtu"}));
}

TEST(CliTest, FilesHashGivesTheChunkTreeOfRecordsAndTheChunksOfARangeToVerifyACopyByChunk) {
    SKIP_UNDER_MPI();
    std::string bytes;
    for (int i = 0; i < 5000; i++) bytes += static_cast<char>('a' + i % 26);
    std::ofstream("data.bin", std::ios::binary) << bytes;
    const Result whole = run({"files", "--hash", "data.bin", "--chunk-bytes", "1000", "--format", "json"}, true);
    ASSERT_EQ(whole.status, 0) << whole.err;
    const json::Value file = json::parse(whole.out)["hashes"].array.at(0);
    const json_schema::Schemas schemas(source_dir() + "/schemas");
    for (const std::string & e : schemas.validate("mallard-run-files.v1.schema.json", json::parse(whole.out))) ADD_FAILURE() << e;
    std::vector<std::string> chunks;
    for (const json::Value & c : file["chunks"].array) chunks.push_back(c.string);
    ASSERT_EQ(chunks.size(), 5u);
    EXPECT_EQ(file["sha256_tree"].string, file_hash::tree(chunks));
    EXPECT_EQ(file["sha256_tree"].string, file_hash::of_file("data.bin", 1000).sha256_tree);
    EXPECT_FALSE(file.has("sha256"));

    // A range from a chunk boundary: its SHA-256 and its chunks, the last cut by its end
    const Result range = run({"files", "--hash", "data.bin:2000:1500", "--chunk-bytes", "1000", "--format", "jsonl"}, true);
    ASSERT_EQ(range.status, 0) << range.err;
    const json::Value part = json::parse(range.out);
    EXPECT_EQ(part["sha256"].string, provenance::sha256(bytes.substr(2000, 1500)));
    EXPECT_EQ(part["first_chunk"].number, 2.0);
    ASSERT_EQ(part["chunks"].array.size(), 2u);
    EXPECT_EQ(part["chunks"].array[0].string, chunks[2]);
    EXPECT_EQ(part["chunks"].array[1].string, provenance::sha256(bytes.substr(3000, 500)));
    const Result unaligned = run({"files", "--hash", "data.bin:10:20", "--format", "json"}, true);
    EXPECT_EQ(json::parse(unaligned.out)["hashes"].array.at(0)["sha256"].string, provenance::sha256(bytes.substr(10, 20)));
    EXPECT_FALSE(json::parse(unaligned.out)["hashes"].array.at(0).has("chunks"));

    // A range past the end, or a file that is not there, is an error of its own line
    const Result past = run({"files", "--hash", "data.bin:4000:2000", "missing.bin", "data.bin", "--format", "json"}, true);
    EXPECT_EQ(past.status, 1);
    const json::Value results = json::parse(past.out)["hashes"];
    ASSERT_EQ(results.array.size(), 3u);
    EXPECT_TRUE(contains(results.array[0]["error"].string, "5,000 bytes")) << past.out;
    EXPECT_TRUE(results.array[1].has("error"));
    EXPECT_EQ(results.array[2]["sha256"].string, provenance::sha256(bytes));

    EXPECT_EQ(run({"files", "--hash", "data.bin", "--steps", "1"}, true).status, 2);
    EXPECT_EQ(run({"files", "--hash", "data.bin", "--chunk-bytes", "0"}, true).status, 2);
    EXPECT_EQ(run({"files", ".", "--sha256"}, true).status, 2);
    EXPECT_EQ(run({"files", ".", "--format", "yaml"}, true).status, 2);
}

TEST(CliTest, RunSetChangesSettingsAsCtlSetDoesAndPackRepeatsThem) {
    SKIP_UNDER_MPI();
    fs::create_directories("set_run");
    {
        const InDirectory in("set_run");
        ASSERT_EQ(small_run().status, 0);
        const Result r =
            run({"-i", "small.toml", "--set", "n_steps=4", "--set=write_data.1.interval=1", "--kokkos-num-threads=1"}, true);
        ASSERT_EQ(r.status, 0) << r.err;
        for (const char * file : {"case/restart_000001.restart", "case/restart_000003.restart", "case/restart_000004.restart"}) {
            EXPECT_TRUE(fs::exists(file)) << file;
        }
        EXPECT_FALSE(fs::exists("case/restart_000005.restart"));
        std::vector<std::string> settings;
        std::ifstream log("mallard.jsonl");
        for (std::string line; std::getline(log, line);) {
            const json::Value v = json::parse(line);
            if (v["type"].string != "event" || v["kind"].string != "set") continue;
            EXPECT_EQ(v["source"].string, "--set");
            settings.push_back(v["setting"].string);
        }
        EXPECT_EQ(settings, (std::vector<std::string>{"n_steps=4", "write_data.1.interval=1"}));
    }
    if (std::system("tar --version > /dev/null 2>&1") == 0) {
        const Result packed = run({"pack", "set_run", "-o", "set_run.tar", "--format", "json"}, true);
        ASSERT_EQ(packed.status, 0) << packed.err;
        EXPECT_EQ(json::parse(packed.out)["rerun"]["command"].string,
                  "mallard -i small.toml --set n_steps=4 --set write_data.1.interval=1");
    }
    const InDirectory in("set_run");
    // The checks of mallard ctl set: a key it does not change, or a setting without a value, is an input error
    const Result refused = run({"-i", "small.toml", "--set", "n_steps=3", "--set", "cfl=0.5", "--kokkos-num-threads=1"}, true);
    EXPECT_EQ(refused.status, 1);
    EXPECT_TRUE(contains(refused.err, "error E-INPUT: --set cfl: cannot be changed while the run goes on")) << refused.err;
    const Result bare = run({"-i", "small.toml", "--set", "n_steps", "--kokkos-num-threads=1"}, true);
    EXPECT_EQ(bare.status, 1);
    EXPECT_TRUE(contains(bare.err, "--set expected key=value, got 'n_steps'")) << bare.err;
}

TEST(CliTest, ListFieldsGivesTheCatalogOrOneCasesFields) {
    SKIP_UNDER_MPI();
    const Result catalog = run({"list", "fields"}, true);
    EXPECT_EQ(catalog.status, 0) << catalog.err;
    EXPECT_TRUE(contains(catalog.out, "== Fields: conservative")) << catalog.out;
    const std::vector<std::vector<std::string>> catalog_rows = {
        {"field", "units", "description", "needs", "available in"},
        {"RHO", "kg m-3", "density", "every case", "write_data, probes, statistics"},
        {"CFL", "dimensionless", "local CFL number", "every case", "write_data"},
        {"MU_T", "kg m-1 s-1", "eddy viscosity", "[les]", "write_data"},
        {"MACH", "dimensionless", "Mach number", "every case", "write_data, post derive"},
        {"U", "m s-1", "velocity (vector)", "every case", "write_data, probes, statistics"},
        {"VORTICITY", "s-1", "vorticity (vector)", "every case", "write_data, post derive"},
        {"Y_<s>", "dimensionless", "mass fraction of species s", "a mixture", "write_data, probes, statistics"},
        {"MASS_FLUX", "kg m-2 s-1", "normal mass flux", "[[probes]] on a surface or boundary zone", "probes"},
        {"MEAN_<A>", "A's", "time average of A", "[statistics] fields with A, or [[probes]] averaging A",
         "write_data, probes"},
        {"SOURCE_<A>", "A's s-1", "source of A, per second", "[[sources]] or [source]", "write_data"},
        {"SKEWNESS", "dimensionless", "largest face skewness", "every case", "write_data"},
        {"DELTA_OVER_ETA", "dimensionless", "cell size over the estimated Kolmogorov length",
         "mallard check --mesh-fields (resolution estimates)", "-"},
    };
    for (const auto & row : catalog_rows) EXPECT_TRUE(has_row(catalog.out, row)) << row[0] << "\n" << catalog.out;
    EXPECT_TRUE(contains(catalog.out, "MEAN_<A>")) << catalog.out;
    ASSERT_EQ(small_run().status, 0);
    const Result text = run({"list", "fields", "small.toml"}, true);
    ASSERT_EQ(text.status, 0) << text.err;
    const std::vector<std::vector<std::string>> case_rows = {
        {"field", "units", "description", "available in"},
        {"RHO", "kg m-3", "density", "write_data, probes, statistics"},
        {"U_X", "m s-1", "x component of velocity", "write_data, probes, statistics"},
        {"Q_CRITERION", "s-2", "Q-criterion", "write_data, post derive"},
        {"P_MAX", "kg m-1 s-2", "largest pressure seen", "write_data"},
        {"field", "units", "needs"},
        {"MU_T", "kg m-1 s-1", "[les]"},
    };
    for (const auto & row : case_rows) EXPECT_TRUE(has_row(text.out, row)) << row[0] << "\n" << text.out;
    EXPECT_EQ(run({"list", "fields", "--format", "yaml"}, true).status, 2);
    const Result listed = run({"list", "fields", "small.toml", "--format", "json"}, true);
    ASSERT_EQ(listed.status, 0) << listed.err;
    const json::Value v = json::parse(listed.out);
    EXPECT_EQ(v["dim"].number, Mallard_DIM);
    std::vector<std::string> names;
    for (const auto & f : v["fields"].array) names.push_back(f["name"].string);
    for (const char * name : {"RHO", "U_X", "P", "Q_CRITERION", "MACH", "LAMBDA2", "SCHLIEREN", "P_MAX"}) {
        EXPECT_NE(std::find(names.begin(), names.end(), name), names.end()) << name;
    }
    EXPECT_EQ(std::count(names.begin(), names.end(), "U_Z"), Mallard_DIM == 3 ? 1 : 0);
    std::vector<std::string> missing;
    for (const auto & f : v["missing"].array) missing.push_back(f["name"].string + ": " + f["needs"].string);
    EXPECT_NE(std::find(missing.begin(), missing.end(), "MU_T: [les]"), missing.end());
    EXPECT_NE(std::find(missing.begin(), missing.end(), "Y_<s>: a mixture"), missing.end());
    for (const auto & f : v["fields"].array) {
        if (f["name"].string != "P") continue;
        std::vector<std::string> where;
        for (const auto & w : f["available"].array) where.push_back(w.string);
        EXPECT_EQ(where, (std::vector<std::string>{"write_data", "probes", "statistics"}));
    }
}

TEST(CliTest, OutputGuideTableIsTheFieldCatalog) {
    SKIP_UNDER_MPI();
    const fs::path docs = fs::path(source_dir()) / "docs" / "guide" / "output.md";
    if (!fs::exists(docs)) GTEST_SKIP() << "no docs in " << source_dir();
    const std::string text = read_file(docs);
    const std::string begin = "<!-- BEGIN GENERATED fields -->\n", end = "<!-- END GENERATED fields -->";
    ASSERT_TRUE(contains(text, begin) && contains(text, end));
    const size_t from = text.find(begin) + begin.size();
    std::istringstream table(text.substr(from, text.find(end) - from));
    std::vector<std::vector<std::string>> rows;
    for (std::string line; std::getline(table, line);) {
        std::vector<std::string> cells;
        const std::string inner = line.size() > 4 ? line.substr(2, line.size() - 4) : "";
        for (size_t at = 0;;) {
            const size_t stop = inner.find(" | ", at);
            std::string c = inner.substr(at, stop == std::string::npos ? std::string::npos : stop - at);
            if (c.size() > 1 && c.front() == '`' && c.back() == '`') c = c.substr(1, c.size() - 2);
            cells.push_back(c);
            if (stop == std::string::npos) break;
            at = stop + 3;
        }
        rows.push_back(cells);
    }
    const Result listed = run({"list", "fields", "--format", "json"}, true);
    ASSERT_EQ(listed.status, 0) << listed.err;
    const json::Value v = json::parse(listed.out);
    ASSERT_EQ(rows.size(), v["fields"].array.size() + 2)
        << "docs/guide/output.md is out of date; python tools/docs/fields.py --mallard build/src/mallard updates it";
    std::string group;
    for (size_t i = 0; i < v["fields"].array.size(); i++) {
        const json::Value & f = v["fields"].array[i];
        std::string where;
        for (const auto & w : f["available"].array) where += (where.empty() ? "" : ", ") + w.string;
        const std::string needs = f.has("needs") ? f["needs"].string : "every case";
        const std::vector<std::string> expected = {f["group"].string == group ? "" : f["group"].string,
                                                   f["name"].string,
                                                   f["units"].string,
                                                   f["long_name"].string,
                                                   needs,
                                                   where.empty() ? "-" : where};
        group = f["group"].string;
        EXPECT_EQ(rows[i + 2], expected)
            << "docs/guide/output.md is out of date; python tools/docs/fields.py --mallard build/src/mallard updates it";
    }
}

// An inert flamelet case is marked as the frozen flamelet model, whose keys a front end applies to switch to it.
// Catches the listing or the marking falling back to the reacting flamelet.
TEST(CliTest, ListModelsMarksAnInertFlameletCase) {
    SKIP_UNDER_MPI();
    std::ofstream("inert_flamelet_models.toml") << "[physics]\ngas = \"flamelet\"\ntable = \"t.h5\"\n"
                                                   "[chemistry]\nenabled = false\n";
    const Result text = run({"list", "models", "inert_flamelet_models.toml"}, true);
    EXPECT_EQ(text.status, 0) << text.err;
    EXPECT_TRUE(contains(text.out, "frozen_flamelet *")) << text.out;
    const Result listed = run({"list", "models", "inert_flamelet_models.toml", "--format", "json"}, true);
    ASSERT_EQ(listed.status, 0) << listed.err;
    const json::Value v = json::parse(listed.out);
    EXPECT_EQ(v["current"].string, "frozen_flamelet");
    const json::Value * frozen = nullptr;
    for (const json::Value & m : v["models"].array) {
        if (m["name"].string == "frozen_flamelet") frozen = &m;
    }
    ASSERT_NE(frozen, nullptr) << listed.out;
    EXPECT_EQ((*frozen)["sets"]["physics.gas"].string, "\"flamelet\"");
    EXPECT_EQ((*frozen)["sets"]["chemistry.enabled"].string, "false");
    EXPECT_EQ((*frozen)["requires"].array.size(), 1u);
}

TEST(CliTest, ListSpeciesGivesTheMechanismsSpecies) {
    SKIP_UNDER_MPI();
    if (Mallard_DIM != 2) GTEST_SKIP() << "the mixture fixture is a 2D case";
    std::string mixture = read_file(source_dir() + "/test/data/formats/mixture.toml");
    const std::string relative = "\"../../../mechanisms/h2o2.yaml\"";
    ASSERT_NE(mixture.find(relative), std::string::npos);
    mixture.replace(mixture.find(relative), relative.size(), "\"" + source_dir() + "/mechanisms/h2o2.yaml\"");
    std::ofstream("mixture.toml") << mixture;
    const Result r = run({"list", "species", "mixture.toml"}, true);
    EXPECT_EQ(r.status, 0) << r.err;
    EXPECT_TRUE(has_row(r.out, {"#", "species"})) << r.out;
    const std::vector<std::string> species = {"H2", "H", "O", "O2", "OH", "H2O", "HO2", "H2O2", "AR", "N2"};
    for (size_t i = 0; i < species.size(); i++) {
        EXPECT_TRUE(has_row(r.out, {std::to_string(i), species[i]})) << species[i] << "\n" << r.out;
    }
    const Result listed = run({"list", "species", "mixture.toml", "--format", "json"}, true);
    ASSERT_EQ(listed.status, 0) << listed.err;
    std::vector<std::string> names;
    const json::Value v = json::parse(listed.out);
    for (const auto & s : v["species"].array) names.push_back(s.string);
    EXPECT_EQ(names, species);
    ASSERT_EQ(small_run().status, 0);
    const Result gas = run({"list", "species", "small.toml"}, true);
    EXPECT_EQ(gas.status, 0) << gas.err;
    EXPECT_TRUE(contains(gas.out, "a single gas, no species")) << gas.out;
    const Result broken = run({"list", "species", "missing.toml"}, true);
    EXPECT_EQ(broken.status, 1);
}

TEST(CliTest, ListFieldsAndSpeciesNeedNoMesh) {
    SKIP_UNDER_MPI();
    ASSERT_EQ(small_run().status, 0);
    std::string text = read_file("small.toml");
    const std::string generated = "type = \"cartesian\"\nNx = 4\nNy = 3\nLx = 1.0\nLy = 1.0\n";
    ASSERT_NE(text.find(generated), std::string::npos);
    text.replace(text.find(generated), generated.size(), "type = \"file\"\nfilename = \"absent.msh\"\n");
    std::ofstream("absent.toml") << text;
    ASSERT_FALSE(fs::exists("absent.msh"));
    const Result with_mesh = run({"list", "fields", "small.toml", "--format", "json"}, true);
    const Result without = run({"list", "fields", "absent.toml", "--format", "json"}, true);
    ASSERT_EQ(without.status, 0) << without.err;
    std::string expected = with_mesh.out;
    expected.replace(expected.find("small.toml"), 10, "absent.toml");
    EXPECT_EQ(without.out, expected);
    EXPECT_EQ(run({"list", "fields", "absent.toml"}, true).status, 0);

    std::string mixture = read_file(source_dir() + "/test/data/formats/mixture.toml");
    const std::string relative = "\"../../../mechanisms/h2o2.yaml\"";
    mixture.replace(mixture.find(relative), relative.size(), "\"" + source_dir() + "/mechanisms/h2o2.yaml\"");
    const std::string mesh = "type = \"cartesian\"\n";
    ASSERT_NE(mixture.find(mesh), std::string::npos);
    mixture.replace(mixture.find(mesh), mesh.size(), "type = \"file\"\nfilename = \"absent.msh\"\n");
    std::ofstream("mixture_absent.toml") << mixture;
    const Result species = run({"list", "species", "mixture_absent.toml", "--format", "json"}, true);
    ASSERT_EQ(species.status, 0) << species.err;
    std::vector<std::string> names;
    const json::Value listed = json::parse(species.out);
    for (const auto & s : listed["species"].array) names.push_back(s.string);
    EXPECT_EQ(names, (std::vector<std::string>{"H2", "H", "O", "O2", "OH", "H2O", "HO2", "H2O2", "AR", "N2"}));
}

namespace {

/**
 * @brief A reactor input of the repository, run from anywhere and cut short:
 *        its mechanism by absolute path, fewer cells and a shorter time (the same keys).
 */
std::string short_reactor_input(const fs::path & file) {
    const std::map<std::string, std::string> shorter = {
        {"end_time", "2.0e-6"}, {"output_interval", "1.0e-6"}, {"cells", "16"}, {"samples", "4"}, {"repeats", "1"}};
    std::istringstream in(read_file(file));
    std::string out;
    for (std::string line; std::getline(in, line);) {
        const std::string key = line.substr(0, line.find_first_of(" ="));
        if (key == "mechanism") {
            const size_t open = line.find('"');
            const fs::path mechanism = line.substr(open + 1, line.rfind('"') - open - 1);
            line = "mechanism = \"" + (file.parent_path() / mechanism).lexically_normal().string() + "\"";
        } else if (shorter.count(key)) {
            line = key + " = " + shorter.at(key);
        }
        out += line + "\n";
    }
    return out;
}

/** @brief The line of the input's text that starts with this text, from 1. */
size_t line_starting(const std::string & text, const std::string & start) {
    std::istringstream in(text);
    size_t n = 1;
    for (std::string line; std::getline(in, line); n++) {
        if (line.rfind(start, 0) == 0) return n;
    }
    return 0;
}

} // namespace

TEST(CliTest, ReactorRejectsUnusedKeysAsARunDoes) {
    SKIP_UNDER_MPI();
    const std::string input = short_reactor_input(source_dir() + "/examples/h2_ignition/input.toml");
    const auto with = [&](const std::string & after, const std::string & line) {
        std::string text = input;
        text.insert(text.find(after) + after.size(), line);
        std::ofstream("reactor_keys.toml") << text;
        return text;
    };
    fs::remove("reactor.csv");
    const std::string misspelled = with("[chemistry]\n", "max_step = 1000\n");
    const Result unused = run({"reactor", "-i", "reactor_keys.toml", "--kokkos-num-threads=1"}, true);
    EXPECT_EQ(unused.status, 1);
    EXPECT_TRUE(contains(unused.err, "E-KEY-UNUSED")) << unused.err;
    EXPECT_TRUE(contains(unused.err, "reactor_keys.toml: keys that are unknown or unused with these settings "
                                     "(mallard check lists them all):\n  line " +
                                         std::to_string(line_starting(misspelled, "max_step")) +
                                         ": chemistry.max_step (did you mean chemistry.max_steps?)"))
        << unused.err;
    EXPECT_FALSE(fs::exists("reactor.csv"));

    const std::string benchmark = with("atol = 1.0e-10\n", "[benchmark]\ncells = 16\nsamples = 4\nrepeats = 1\n"
                                                           "dt = [1.0e-8]\nlane = 4\noutput = \"keys.csv\"\n");
    const Result bench = run({"reactor", "-i", "reactor_keys.toml", "--kokkos-num-threads=1"}, true);
    EXPECT_EQ(bench.status, 1);
    EXPECT_TRUE(contains(bench.err, "line " + std::to_string(line_starting(benchmark, "lane =")) +
                                        ": benchmark.lane (did you mean benchmark.lanes?)"))
        << bench.err;

    std::string missing = input;
    missing.replace(missing.find("\nend_time = "), 12, "\nend_tim = ");
    std::ofstream("reactor_keys.toml") << missing;
    const Result stopped = run({"reactor", "-i", "reactor_keys.toml", "--kokkos-num-threads=1"}, true);
    EXPECT_EQ(stopped.status, 1);
    EXPECT_TRUE(contains(stopped.err, "possibly misspelled:\n  line " +
                                          std::to_string(line_starting(missing, "end_tim =")) +
                                          ": reactor.end_tim (did you mean reactor.end_time?)"))
        << stopped.err;
}

TEST(CliTest, EveryReactorInputOfTheRepositoryRunsClean) {
    SKIP_UNDER_MPI();
    if (!fs::exists(source_dir() + "/benchmarks")) GTEST_SKIP() << "no benchmarks in an install tree";
    size_t ran = 0;
    for (const char * dir : {"/examples", "/benchmarks"}) {
        for (const auto & entry : fs::recursive_directory_iterator(source_dir() + dir)) {
            if (entry.path().extension() != ".toml" || line_starting(read_file(entry.path()), "[reactor]") == 0) continue;
            const std::string text = short_reactor_input(entry.path());
            const size_t open = text.find("mechanism = \"") + 13;
            if (!fs::exists(text.substr(open, text.find('"', open) - open))) continue;  // a mechanism fetched apart
            std::ofstream("reactor_input.toml") << text;
            const Result r = run({"reactor", "-i", "reactor_input.toml", "--kokkos-num-threads=1"}, true);
            EXPECT_EQ(r.status, 0) << entry.path() << "\n" << r.err;
            EXPECT_FALSE(contains(r.err, "E-")) << entry.path() << "\n" << r.err;
            ran++;
        }
    }
    EXPECT_GE(ran, 5u);
}

TEST(CliTest, CheckWithoutAnInputChecksTheEnvironment) {
    SKIP_UNDER_MPI();
    const Result text = run({"check", "--kokkos-num-threads=1"}, true);
    ASSERT_EQ(text.status, 0) << text.err;
    EXPECT_TRUE(contains(text.out, "== Environment")) << text.out;
    EXPECT_FALSE(contains(text.out, "== Input")) << text.out;
    for (const char * check : {"Kokkos", "MPI", "GPU-aware MPI", "NCCL", "HDF5", "CGNS", "zlib", "KaMinPar"}) {
        EXPECT_TRUE(has_row(text.out, {"ok", check})) << check << "\n" << text.out;
    }
    EXPECT_TRUE(has_row(text.out, {"rank", "host", "device", "GPU", "CPUs", "threads", "binding"})) << text.out;
    EXPECT_TRUE(has_row(text.out, {"0"})) << text.out;
    EXPECT_EQ(run({"check", "--ranks", "4"}, true).status, 2);

    // One source for the build: the run block of every output file
    ASSERT_EQ(small_run().status, 0);
    const Result listed = run({"check", "small.toml", "--format", "json", "--kokkos-num-threads=1"}, true);
    ASSERT_EQ(listed.status, 0) << listed.err;
    const json::Value environment = json::parse(listed.out)["environment"];
    const json::Value file = json::parse(run({"info", "--format", "json", "case/flow_000002.vtu"}, true).out);
    EXPECT_EQ(environment["build"].keys(), file["run"]["build"].keys());
    EXPECT_EQ(environment["build"]["dim"].number, file["run"]["build"]["dim"].number);
    EXPECT_EQ(environment["dependencies"]["mpi"].string, file["run"]["dependencies"]["mpi"].string);
    EXPECT_EQ(environment["placement"].array.size(), 1u);
    EXPECT_EQ(environment["placement"].array[0]["threads"].number, 1);
}

TEST(CliTest, VersionJsonGivesTheBuildAndTheSchemaOfEveryInterface) {
    SKIP_UNDER_MPI();
    const Result plain = run({"--version"});
    EXPECT_EQ(plain.status, 0) << plain.err;
    EXPECT_EQ(plain.out, "Mallard " + mallard_version() + "\n");
    EXPECT_EQ(run({"version"}).out, plain.out);
    EXPECT_EQ(run({"version", "--format", "xml"}).status, 2);

    const Result r = run({"version", "--format", "json"});
    ASSERT_EQ(r.status, 0) << r.err;
    const json::Value v = json::parse(r.out);
    EXPECT_EQ(v["schema"].string, "mallard-capabilities");
    EXPECT_EQ(v["mallard"]["version"].string, mallard_version());
    EXPECT_EQ(v["build"]["dim"].number, Mallard_DIM);
    for (const char * key : {"precision", "backend", "host_backend", "mpi", "gpu_aware_mpi", "nccl", "hdf5", "coolprop", "cgns", "zlib"}) {
        EXPECT_TRUE(v["build"].has(key)) << key;
    }
    EXPECT_EQ(v["build"]["coolprop"].boolean, particles::coolprop_available());
    const auto & dims = v["dimensions"].array;
    EXPECT_TRUE(std::any_of(dims.begin(), dims.end(), [](const json::Value & d) { return d.number == Mallard_DIM; }));
    const json::Value & interfaces = v["interfaces"];
    EXPECT_EQ(interfaces["capabilities"]["schema"].string, v["schema"].string);
    EXPECT_EQ(interfaces["capabilities"]["version"].number, v["version"].number);
    for (const std::string & name : interfaces.keys()) {
        EXPECT_FALSE(interfaces[name]["schema"].string.empty()) << name;
        EXPECT_GE(interfaces[name]["version"].number, 1.0) << name;
    }
    const auto commands = interfaces["run_control"]["commands"].array;
    EXPECT_TRUE(std::any_of(commands.begin(), commands.end(), [](const json::Value & c) { return c.string == "set"; }));

    // Each interface's own output carries the schema and version listed
    const auto expect_listed = [&](const std::string & name, const json::Value & out) {
        EXPECT_EQ(out["schema"].string, interfaces[name]["schema"].string) << name;
        EXPECT_EQ(out["version"].number, interfaces[name]["version"].number) << name;
    };
    const Result check = run({"check", "--format", "json", "--kokkos-num-threads=1"}, true);
    ASSERT_EQ(check.status, 0) << check.err;
    const json::Value report = json::parse(check.out);
    expect_listed("check_report", report);
    EXPECT_EQ(v["build"].keys(), report["environment"]["build"].keys());
    const Result keys = run({"list", "keys", "--format", "json"}, true);
    ASSERT_EQ(keys.status, 0) << keys.err;
    expect_listed("key_catalog", json::parse(keys.out));
    const Result functions = run({"list", "expressions", "--format", "json"}, true);
    ASSERT_EQ(functions.status, 0) << functions.err;
    expect_listed("expressions", json::parse(functions.out));
    ASSERT_EQ(small_run().status, 0);
    std::ifstream log("mallard.jsonl");
    std::string first;
    std::getline(log, first);
    const json::Value start = json::parse(first);
    expect_listed("run_log", start);
    expect_listed("run_block", start["provenance"]);
    const Result directory = run({"info", ".", "--format", "json"}, true);
    expect_listed("run_directory", json::parse(directory.out));
    const Result files = run({"files", ".", "--format", "json"}, true);
    expect_listed("run_files", json::parse(files.out));
}

TEST(CliTest, ListKeysGivesTheCatalogOrOneCasesKeys) {
    SKIP_UNDER_MPI();
    const Result numerics = run({"list", "keys", "numerics"}, true);
    ASSERT_EQ(numerics.status, 0) << numerics.err;
    EXPECT_TRUE(contains(numerics.out, "== Keys: [numerics]")) << numerics.out;
    EXPECT_TRUE(has_row(numerics.out, {"key", "type", "units", "default", "values"})) << numerics.out;
    EXPECT_TRUE(has_row(numerics.out, {"numerics.riemann_solver", "string", "\"HLLC\"", "HLL, HLLC, RHLL, Roe, Rusanov"}))
        << numerics.out;
    EXPECT_FALSE(contains(numerics.out, "mesh.Nx")) << numerics.out;
    const Result typo = run({"list", "keys", "numerix"}, true);
    EXPECT_EQ(typo.status, 2);
    EXPECT_TRUE(contains(typo.err, "did you mean \"numerics\"")) << typo.err;
    // Every file of the catalog is a key, including those whose file names are percent-encoded
    const Result all = run({"list", "keys", "--format", "json"}, true);
    ASSERT_EQ(all.status, 0) << all.err;
    const json::Value catalog = json::parse(all.out)["keys"];
    for (const fs::path & dir : data_dirs()) {
        if (!fs::is_directory(dir / "docs" / "input-keys")) continue;
        const auto files = std::distance(fs::directory_iterator(dir / "docs" / "input-keys"), fs::directory_iterator());
        EXPECT_EQ(catalog.keys().size(), static_cast<size_t>(files));
        break;
    }
    for (const char * key : {"boundaries.nscbc.sigma_t", "boundaries.nscbc.sigma_T", "regions.<name>.type"}) {
        EXPECT_TRUE(catalog.has(key)) << key;
    }

    ASSERT_EQ(small_run().status, 0);
    const Result text = run({"list", "keys", "[write_data]", "small.toml"}, true);
    ASSERT_EQ(text.status, 0) << text.err;
    EXPECT_TRUE(has_row(text.out, {"key", "set", "type", "units", "default", "values"})) << text.out;
    EXPECT_TRUE(has_row(text.out, {"write_data.fields", "yes", "array"})) << text.out;
    EXPECT_FALSE(contains(text.out, "physics.gamma")) << text.out;
    // The same keys mallard check --catalog writes
    ASSERT_EQ(run({"check", "small.toml", "--catalog", "keys.json"}, true).status, 0);
    const Result listed = run({"list", "keys", "small.toml", "--format", "json"}, true);
    ASSERT_EQ(listed.status, 0) << listed.err;
    const json::Value keys = json::parse(listed.out)["keys"];
    EXPECT_EQ(keys.keys(), json::parse(read_file("keys.json")).keys());
    EXPECT_TRUE(keys["physics.gamma"]["set"].boolean);
    EXPECT_FALSE(keys["run.cfl"]["set"].boolean);
    // Keys that take expressions say of which variables, array components (u) included
    const std::vector<std::string> xyz = {"x", "y", "z"};
    for (const char * key : {"initialize.rho", "initialize.u", "initialize.p"}) {
        ASSERT_TRUE(keys[key].has("expression")) << key;
        std::vector<std::string> variables;
        for (const json::Value & v : keys[key]["expression"]["variables"].array) variables.push_back(v.string);
        EXPECT_EQ(variables, xyz) << key;
    }
    EXPECT_FALSE(keys["physics.gamma"].has("expression"));
}

TEST(CliTest, ExpressionEvalIsTheSolversEvaluatorBitForBit) {
    SKIP_UNDER_MPI();
    const std::string text = "1 + 0.1*sin(2*pi*x)*exp(-y) + x^3 / (1 + x*y)";
    const Result r = run({"expression", "eval", "--key", "initialize.rho", "--expr", text, "--grid", "x=0:1:5",
                          "--grid", "y=0:0.5:3", "--format", "json", "--kokkos-num-threads=1"},
                         true);
    ASSERT_EQ(r.status, 0) << r.err;
    const json::Value v = json::parse(r.out);
    EXPECT_EQ(v["schema"].string, interfaces::EXPRESSION_EVAL.name);
    ASSERT_EQ(v["shape"].array.size(), 2u);
    const auto & xs = v["grid"]["x"].array;
    const auto & ys = v["grid"]["y"].array;
    const auto & values = v["values"].array;
    ASSERT_EQ(xs.size() * ys.size(), values.size());
    // The values setup gets at those points (the solver's evaluate_at, on its device), bit for bit
    Kokkos::View<rtype *[N_DIM]> coords("coords", values.size());
    const auto h = Kokkos::create_mirror_view(coords);
    std::vector<uint32_t> rows(values.size());
    for (size_t i = 0; i < xs.size(); i++) {
        for (size_t j = 0; j < ys.size(); j++) {
            const size_t k = i * ys.size() + j;
            rows[k] = static_cast<uint32_t>(k);
            for (int d = 0; d < N_DIM; d++) h(k, d) = 0;
            h(k, 0) = static_cast<rtype>(xs[i].number);
            h(k, 1) = static_cast<rtype>(ys[j].number);
            ASSERT_EQ(double(h(k, 0)), xs[i].number);
            ASSERT_EQ(double(h(k, 1)), ys[j].number);
        }
    }
    Kokkos::deep_copy(coords, h);
    const Expression expression("initialize.rho", 0, text, {"x", "y", "z"});
    const std::vector<double> expected = evaluate_at({&expression}, coords, rows);
    for (size_t k = 0; k < values.size(); k++) {
        EXPECT_EQ(std::memcmp(&values[k].number, &expected[k], sizeof(double)), 0)
            << k << ": " << values[k].number << " vs " << expected[k];
    }

    // The parser's error, naming the key, instead of values
    const Result bad = run({"expression", "eval", "--key", "initialize.rho", "--expr", "1 + w", "--format", "json"}, true);
    EXPECT_EQ(bad.status, 1);
    const json::Value e = json::parse(bad.out);
    EXPECT_TRUE(e["values"].is_null());
    EXPECT_EQ(e["error"]["key"].string, "initialize.rho");
    EXPECT_TRUE(contains(e["error"]["message"].string, "unknown symbol 'w'")) << bad.out;
    const Result none = run({"expression", "eval", "--key", "physics.gamma", "--expr", "1.4"}, true);
    EXPECT_EQ(none.status, 1);
    EXPECT_TRUE(contains(none.err, "does not take an expression")) << none.err;
    EXPECT_EQ(run({"expression", "eval", "--key", "initialize.rho", "--expr", "x", "--grid", "w=0:1:2"}, true).status, 2);
}

TEST(CliTest, ListKeysAndCheckAnswerForAnInputStillBeingWritten) {
    SKIP_UNDER_MPI();
    // A failure names the output that is not JSON
    const auto parsed = [](const Result & r) {
        try {
            return json::parse(r.out);
        } catch (const std::exception & e) {
            ADD_FAILURE() << e.what() << "\nexit status " << r.status << "\nstdout:\n" << r.out << "\nstderr:\n" << r.err;
            return json::Value();
        }
    };
    const std::string mesh = "[mesh]\ntype = \"cartesian\"\nNx = 4\nNy = 3\nLx = 1.0\nLy = 1.0\n" +
                             std::string(Mallard_DIM == 3 ? "Nz = 3\nLz = 1.0\n" : "");
    std::ofstream("only_mesh.toml") << mesh;
    const Result listed = run({"list", "keys", "only_mesh.toml", "--format", "json"}, true);
    ASSERT_EQ(listed.status, 0) << listed.err;
    const json::Value out = parsed(listed);
    EXPECT_TRUE(out["keys"]["mesh.Nx"]["set"].boolean);
    EXPECT_FALSE(out["complete"].boolean);
    std::vector<std::string> missing;
    for (const json::Value & d : out["diagnostics"].array) {
        if (d["severity"].string == "error" && d["missing"].boolean) missing.push_back(d["key"].string);
    }
    EXPECT_EQ(missing, (std::vector<std::string>{"run", "physics"})) << listed.out;
    EXPECT_EQ(run({"check", "only_mesh.toml", "--partial"}, true).status, 0);
    EXPECT_EQ(run({"check", "only_mesh.toml"}, true).status, 1);

    // A mesh file not there yet: list keys reads no mesh, check reports it as a missing piece
    ASSERT_EQ(small_run().status, 0);
    std::string text = read_file("small.toml");
    const size_t begin = text.find("type = \"cartesian\""), end = text.find("[initialize]");
    text.replace(begin, end - begin, "type = \"file\"\nfilename = \"not_yet.msh\"\n");
    std::ofstream("no_mesh_yet.toml") << text;
    const Result no_mesh = run({"list", "keys", "no_mesh_yet.toml", "--format", "json"}, true);
    ASSERT_EQ(no_mesh.status, 0) << no_mesh.err;
    const json::Value keys = parsed(no_mesh);
    EXPECT_TRUE(keys["complete"].boolean) << no_mesh.out;
    EXPECT_TRUE(keys["diagnostics"].array.empty()) << no_mesh.out;
    EXPECT_TRUE(keys["keys"].has("physics.gamma")) << no_mesh.out;
    const Result checked = run({"check", "no_mesh_yet.toml", "--partial", "--format", "json"}, true);
    EXPECT_EQ(checked.status, 0) << checked.out;
    const json::Value report = parsed(checked);
    std::vector<json::Value> errors;
    for (const json::Value & d : report["diagnostics"].array) {
        if (d["severity"].string == "error") errors.push_back(d);
    }
    ASSERT_EQ(errors.size(), 1u) << checked.out;
    EXPECT_EQ(errors[0]["key"].string, "mesh.filename");
    EXPECT_TRUE(errors[0]["missing"].boolean);
    EXPECT_EQ(errors[0]["line"].number, 6.0);
    EXPECT_EQ(errors[0]["column"].number, 12.0);
    EXPECT_EQ(run({"check", "no_mesh_yet.toml"}, true).status, 1);

    // A wrong value is an error, and the keys read so far are still listed
    std::string wrong_input = mesh;
    wrong_input.replace(wrong_input.find("Nx = 4"), 6, "Nx = 4.0");
    std::ofstream("wrong.toml") << wrong_input;
    const Result wrong = run({"list", "keys", "wrong.toml", "--format", "json"}, true);
    EXPECT_EQ(wrong.status, 1) << wrong.out;
    EXPECT_TRUE(parsed(wrong)["keys"].has("mesh.type")) << wrong.out;
    const Result text_list = run({"list", "keys", "only_mesh.toml"}, true);
    EXPECT_EQ(text_list.status, 0) << text_list.err;
    EXPECT_TRUE(contains(text_list.out, "before it stopped at the errors below")) << text_list.out;
    EXPECT_TRUE(contains(text_list.err, "the [physics] table is missing")) << text_list.err;

    // input resolve: the same diagnostics, and no resolved input to use
    const Result resolved = run({"input", "resolve", "only_mesh.toml", "--format", "json"}, true);
    EXPECT_EQ(resolved.status, 1) << resolved.out;
    const json::Value described = parsed(resolved);
    EXPECT_FALSE(described["complete"].boolean);
    EXPECT_EQ(described["diagnostics"].array.size(), 2u) << resolved.out;
    EXPECT_TRUE(contains(run({"input", "resolve", "only_mesh.toml"}, true).err, "the [physics] table is missing"));
}

TEST(CliTest, InputResolveNeedsNoMesh) {
    SKIP_UNDER_MPI();
    const bool three = Mallard_DIM == 3;
    fs::copy_file(source_dir() + (three ? "/test/data/meshes/cyl3d.msh" : "/test/data/meshes/cyl2d.msh"), "mesh.msh");
    const std::string vector = three ? "[10.0, 0.0, 0.0]" : "[10.0, 0.0]";
    std::ostringstream text;
    text << "[run]\nn_steps = 1\n[mesh]\ntype = \"file\"\nfilename = \"mesh.msh\"\n"
         << "[physics]\ntype = \"navier_stokes\"\ngamma = 1.4\np_ref = 101325.0\nT_ref = 300.0\nrho_ref = 1.1766\n"
         << "mu = 1.8e-5\n[numerics]\npreset = \"second_order\"\n"
         << "[initialize]\np = 101325.0\nT = 300.0\nu = " << vector << "\n"
         << "[[boundaries]]\nname = \"inlet\"\ntype = \"inlet_state\"\nu = " << vector
         << "\np = 101325.0\nT = 300.0\n"
         << "[[boundaries]]\nname = \"outlet\"\ntype = \"outlet_pressure\"\np = 101325.0\n"
         << "[[boundaries]]\nname = \"walls\"\ntype = \"symmetry\"\n"
         << "[[boundaries]]\nname = \"cylinder\"\ntype = \"wall_adiabatic\"\n"
         << (three ? "[[boundaries]]\nname = \"back\"\ntype = \"symmetry\"\n"
                     "[[boundaries]]\nname = \"front\"\ntype = \"symmetry\"\n"
                   : "")
         << "[[probes]]\nname = \"wake\"\ntype = \"point\"\npoint = " << (three ? "[1.5, 0.5, 0.15]" : "[1.5, 0.5]")
         << "\nfields = [\"P\", \"U\"]\n"
         << "[[probes]]\nname = \"surface\"\nboundary = \"cylinder\"\nfields = [\"P\"]\nreductions = [\"mean\"]\n"
         << "[[forces]]\nzone = \"cylinder\"\n"
         << "[statistics]\nfields = [\"P\"]\n"
         << "[[write_data]]\nprefix = \"flow\"\ninterval = 1\nfields = [\"RHO\", \"P\"]\n"
         << "[[write_data]]\nregion = \"cylinder\"\nprefix = \"wall\"\ninterval = 1\nfields = [\"P\"]\n"
         << "[output]\nhash_mesh = false\n";
    std::ofstream("mesh.toml") << text.str();
    std::string absent = text.str();
    absent.replace(absent.find("\"mesh.msh\""), 10, "\"absent.msh\"");
    std::ofstream("absent.toml") << absent;
    ASSERT_FALSE(fs::exists("absent.msh"));

    // Without the mesh, the keys and values the setup reads with it
    ASSERT_EQ(run({"check", "mesh.toml", "--catalog", "keys.json"}, true).status, 0);
    const Result listed = run({"list", "keys", "absent.toml", "--format", "json"}, true);
    ASSERT_EQ(listed.status, 0) << listed.err;
    const json::Value with_mesh = json::parse(read_file("keys.json"));
    const json::Value without = json::parse(listed.out)["keys"];
    EXPECT_EQ(without.keys(), with_mesh.keys());
    for (const std::string & key : with_mesh.keys()) {
        if (!without.has(key)) continue;
        // list keys gives an optional table the input does not set the type and form of the general catalog
        json::Value listed_key = without[key];
        if (!with_mesh[key].has("type") && !with_mesh[key].has("form")) {
            for (size_t i = listed_key.names.size(); i-- > 0;) {
                if (listed_key.names[i] == "type" || listed_key.names[i] == "form") {
                    listed_key.names.erase(listed_key.names.begin() + static_cast<std::ptrdiff_t>(i));
                    listed_key.members.erase(listed_key.members.begin() + static_cast<std::ptrdiff_t>(i));
                }
            }
        }
        EXPECT_TRUE(same(listed_key, with_mesh[key])) << key;
    }

    const Result resolved = run({"input", "resolve", "mesh.toml"}, true);
    ASSERT_EQ(resolved.status, 0) << resolved.err;
    const Result resolved_absent = run({"input", "resolve", "absent.toml"}, true);
    ASSERT_EQ(resolved_absent.status, 0) << resolved_absent.err;
    std::string expected = resolved.out;
    expected.replace(expected.find("\"mesh.msh\""), 10, "\"absent.msh\"");
    EXPECT_EQ(resolved_absent.out, expected);
    EXPECT_TRUE(contains(resolved.out, "[[probes]]")) << resolved.out;

    const Result described = run({"input", "resolve", "absent.toml", "--format", "json"}, true);
    ASSERT_EQ(described.status, 0) << described.err;
    const json::Value v = json::parse(described.out);
    EXPECT_EQ(v["resolved"].string, resolved_absent.out);
    EXPECT_EQ(v["preset"]["name"].string, "second_order");
    EXPECT_TRUE(contains(v["preset_summary"].string, "second_order")) << described.out;
    EXPECT_TRUE(v["complete"].boolean);
    EXPECT_TRUE(v["missing"].array.empty()) << described.out;
}

TEST(CliTest, InputResolveGivesEachEntryTheVariablesOfItsOwnData) {
    SKIP_UNDER_MPI();
    const bool three = Mallard_DIM == 3;
    std::ofstream("jet.csv") << "y, T\n0.0, 300.0\n1.0, 350.0\n";
    std::ostringstream text;
    text << "[run]\nn_steps = 1\n[mesh]\ntype = \"cartesian\"\nNx = 4\nNy = 4\n" << (three ? "Nz = 2\n" : "")
         << "[physics]\ntype = \"euler\"\ngamma = 1.4\np_ref = 1.0\nT_ref = 300.0\nrho_ref = 1.0\n"
         << "[initialize]\np = 1.0\nT = 300.0\nu = " << (three ? "[1.0, 0.0, 0.0]" : "[1.0, 0.0]") << "\n"
         << "[[boundaries]]\nname = \"left\"\ntype = \"inlet_state\"\nu = " << (three ? "[1.0, 0.0, 0.0]" : "[1.0, 0.0]")
         << "\np = 1.0\nT = \"jet_T\"\n"
         << "[[boundaries.data]]\nname = \"jet\"\nfile = \"jet.csv\"\n"
         << "[[boundaries]]\nname = \"right\"\ntype = \"outlet_pressure\"\np = 1.0\n";
    for (const char * side : {"bottom", "top", "back", "front"}) {
        if (three || (std::string(side) != "back" && std::string(side) != "front")) {
            text << "[[boundaries]]\nname = \"" << side << "\"\ntype = \"symmetry\"\n";
        }
    }
    std::ofstream("data.toml") << text.str();
    const Result r = run({"input", "resolve", "data.toml", "--format", "json"}, true);
    ASSERT_EQ(r.status, 0) << r.err;
    const json::Value expressions = json::parse(r.out)["expressions"];
    ASSERT_TRUE(expressions.has("boundaries[0].T")) << r.out;
    ASSERT_EQ(expressions["boundaries[0].T"]["case_variables"].array.size(), 1u) << r.out;
    EXPECT_EQ(expressions["boundaries[0].T"]["case_variables"].array[0].string, "jet_T");
    EXPECT_EQ(expressions["boundaries[0].T"]["variables"].array[0].string, "x");
    ASSERT_TRUE(expressions.has("boundaries[1].p")) << r.out;
    EXPECT_FALSE(expressions["boundaries[1].p"].has("case_variables")) << r.out;
}

TEST(CliTest, KeyCatalogHasNoValueStandingForOffOrAutomatic) {
    SKIP_UNDER_MPI();
    const Result all = run({"list", "keys", "--format", "json"}, true);
    ASSERT_EQ(all.status, 0) << all.err;
    const json::Value catalog = json::parse(all.out)["keys"];
    // A key with no default says what leaving it out means ("unset") instead of a sentinel default
    const auto sentinel = [](const std::string & text) {
        if (text == "\"\"" || text == "''") return true;
        char * end = nullptr;
        const double x = std::strtod(text.c_str(), &end);
        return end != text.c_str() && *end == '\0' && (x < 0.0 || !std::isfinite(x) || std::abs(x) >= 1e15);
    };
    for (const std::string & key : catalog.keys()) {
        const json::Value & entry = catalog[key];
        if (const json::Value * d = entry.find("default")) {
            EXPECT_FALSE(sentinel(d->string)) << key << " = " << d->string;
        }
        if (const json::Value * by_dim = entry.find("defaults_by_dim")) {
            for (const std::string & dim : by_dim->keys()) {
                EXPECT_FALSE(sentinel((*by_dim)[dim].string)) << key << " (" << dim << "D) = " << (*by_dim)[dim].string;
            }
        }
    }
    EXPECT_EQ(catalog["run.t_wall_stop"]["unset"].string, "no wall-clock limit");
    const Result text = run({"list", "keys", "run"}, true);
    ASSERT_EQ(text.status, 0) << text.err;
    EXPECT_TRUE(has_row(text.out, {"run.t_wall_stop", "number", "s", "unset: no wall-clock limit"})) << text.out;
}

TEST(CliTest, ListKeysGivesWhatEachDescribedValueDoesAndCosts) {
    SKIP_UNDER_MPI();
    const bool three = Mallard_DIM == 3;
    std::ofstream("particles.toml")
        << "[run]\nn_steps = 1\ndt = 1.0e-3\n[mesh]\ntype = \"cartesian\"\nNx = 4\nNy = 4\nLx = 1.0\nLy = 1.0\n"
        << (three ? "Nz = 4\nLz = 1.0\n[[periodic]]\nzones = [\"back\", \"front\"]\n" : "")
        << "[[periodic]]\nzones = [\"left\", \"right\"]\n[[periodic]]\nzones = [\"bottom\", \"top\"]\n"
        << "[initialize]\np = 1.0\nT = 1.0\nu = " << (three ? "[0.1, 0.0, 0.0]" : "[0.1, 0.0]") << "\n"
        << "[physics]\ntype = \"navier_stokes\"\nunits = \"nondimensional\"\nmu = 0.01\ngamma = 1.4\n"
        << "p_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\n"
        << "[particles]\ntype = \"solid\"\ndiameter = 0.01\ndensity = 1000.0\nforces = [\"saffman_lift\"]\n"
        << "points = [" << (three ? "[0.5, 0.5, 0.5]" : "[0.5, 0.5]") << "]\n";
    const Result listed = run({"list", "keys", "particles", "particles.toml", "--format", "json"}, true);
    ASSERT_EQ(listed.status, 0) << listed.err;
    const json::Value forces = json::parse(listed.out)["keys"]["particles.forces"];
    const json::Value * notes = forces.find("value_notes");
    ASSERT_NE(notes, nullptr) << listed.out;
    for (const json::Value & value : forces["values"].array) {
        const json::Value * note = notes->find(value.string);
        ASSERT_NE(note, nullptr) << value.string;
        EXPECT_FALSE((*note)["summary"].string.empty()) << value.string;
        EXPECT_FALSE((*note)["cost_why"].string.empty()) << value.string;
        const std::string cost = value.string == "basset_history"      ? "expensive"
                                 : value.string == "inviscid_unsteady" ? "moderate"
                                                                       : "cheap";
        EXPECT_EQ((*note)["cost"].string, cost) << value.string;
    }
    const Result text = run({"list", "keys", "particles.forces", "particles.toml"}, true);
    ASSERT_EQ(text.status, 0) << text.err;
    EXPECT_TRUE(contains(text.out, "basset_history (expensive)")) << text.out;
    EXPECT_TRUE(contains(text.out, "pressure_gradient (cheap)")) << text.out;
}

TEST(CliTest, ListTemplatesIsWhatNewListShowedWhichStillWorks) {
    SKIP_UNDER_MPI();
    const Result listed = run({"list", "templates"});
    EXPECT_EQ(listed.status, 0) << listed.err;
    EXPECT_TRUE(contains(listed.out, "cylinder")) << listed.out;
    const Result old = run({"new", "--list"});
    EXPECT_EQ(old.status, 0);
    EXPECT_EQ(old.out, listed.out);
    EXPECT_TRUE(contains(old.err, "use mallard list templates")) << old.err;
}

// The JSON a front end creates cases from lists every template of the text listing, in its group, with the
// dimension and summary the text shows and a source directory that exists.
TEST(CliTest, ListTemplatesJsonIsTheTextListing) {
    SKIP_UNDER_MPI();
    const Result text = run({"list", "templates"});
    ASSERT_EQ(text.status, 0) << text.err;
    const Result listed = run({"list", "templates", "--format", "json"});
    ASSERT_EQ(listed.status, 0) << listed.err;
    const json::Value v = json::parse(listed.out);
    EXPECT_EQ(v["schema"].string, interfaces::TEMPLATES.name);
    EXPECT_EQ(v["version"].number, interfaces::TEMPLATES.version);
    std::vector<std::string> groups;
    for (const json::Value & g : v["groups"].array) {
        groups.push_back(g["name"].string);
        EXPECT_TRUE(contains(text.out, "\n" + g["title"].string + "\n")) << g["title"].string;
    }
    const std::regex row("\n  \\S+ +[23]D  ");
    const auto rows = std::distance(std::sregex_iterator(text.out.begin(), text.out.end(), row), std::sregex_iterator());
    ASSERT_GT(rows, 0);
    EXPECT_EQ(v["templates"].array.size(), static_cast<size_t>(rows));
    for (const json::Value & t : v["templates"].array) {
        const std::string & name = t["name"].string;
        EXPECT_NE(std::find(groups.begin(), groups.end(), t["group"].string), groups.end()) << name;
        const std::string dim = t["dim"].number == 3 ? "3D  " : "2D  ";
        EXPECT_TRUE(std::regex_search(text.out, std::regex("\n  " + name + " +" + dim))) << name;
        EXPECT_TRUE(contains(text.out, dim + t["summary"].string + "\n")) << name;
        EXPECT_TRUE(std::filesystem::is_directory(source_dir() + "/" + t["source"].string)) << name;
        EXPECT_FALSE(t["files"].array.empty()) << name;
    }
    EXPECT_EQ(run({"list", "templates", "--format", "yaml"}).status, 2);
}

namespace {

/** @brief The largest |B - A| over the cells of a field of two files, and its cell, from the reader. */
std::pair<double, size_t> largest_difference(const std::string & a, const std::string & b, const std::string & field) {
    const std::vector<double> x = output::read(output::open(a), field, 0);
    const std::vector<double> y = output::read(output::open(b), field, 0);
    std::pair<double, size_t> out = {0.0, 0};
    for (size_t i = 0; i < x.size(); i++) {
        if (std::abs(y[i] - x[i]) > out.first) out = {std::abs(y[i] - x[i]), i};
    }
    return out;
}

/** @brief Runs steps (two) steps of a periodic case on an N x (3N/4) mesh (x 3N/4 in 3D), writing restart files and VTU snapshots to dir/. */
Result diff_case(const std::string & dir, uint32_t n, const std::string & rho, int steps = 2) {
    const bool three = Mallard_DIM == 3;
    fs::create_directories(dir);
    std::ofstream(dir + "/input.toml")
        << "[run]\nn_steps = " << steps << "\ndt = 1.0e-3\n[mesh]\ntype = \"cartesian\"\nNx = " << n << "\nNy = " << 3 * n / 4
        << "\nLx = 1.0\nLy = 1.0\n" << (three ? "Nz = " + std::to_string(3 * n / 4) + "\nLz = 1.0\n[[periodic]]\nzones = [\"back\", \"front\"]\n" : "")
        << "[[periodic]]\nzones = [\"left\", \"right\"]\n[[periodic]]\nzones = [\"bottom\", \"top\"]\n"
        << "[initialize]\ntype = \"analytical\"\nrho = \"" << rho << "\"\n"
        << (three ? "u = [\"0.3\", \"0.0\", \"0.0\"]\n" : "u = [\"0.3\", \"0.0\"]\n")
        << "p = \"1.0\"\n[physics]\ntype = \"euler\"\ngamma = 1.4\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\n"
        << "[[write_data]]\nprefix = \"" << dir << "/flow\"\nformat = \"vtu\"\ninterval = 2\nfields = [\"RHO\", \"U\"]\n"
        << "[[write_data]]\nprefix = \"" << dir << "/restart\"\nformat = \"restart\"\ninterval = 2\n";
    return run({"-i", dir + "/input.toml", "--kokkos-num-threads=1"}, true);
}

} // namespace

TEST(CliTest, DiffOfRestartFilesSaysWhetherAndWhereTheirStatesDiffer) {
    SKIP_UNDER_MPI();
    const std::string dir = source_dir() + "/test/data/formats/";
    const std::string first = dir + "v0.8.0/gas_000000.restart", later = dir + "v0.8.0/gas_000002.restart";
    const Result same = run({"diff", later, dir + "v0.7.0/gas_000002.restart"}, true);
    EXPECT_EQ(same.status, 0) << same.err;
    EXPECT_TRUE(contains(same.out, "Result: ok, identical, the same state bit for bit (exit status 0)")) << same.out;
    EXPECT_TRUE(has_row(same.out, {"ok", "RHOE", "kg m-1 s-2", "0 of 30", "0", "0", "0"})) << same.out;

    const Result differ = run({"diff", first, later, "--format", "json"}, true);
    EXPECT_EQ(differ.status, 1) << differ.err;
    const json::Value v = json::parse(differ.out);
    EXPECT_EQ(v["result"].string, "error");
    EXPECT_EQ(v["time"]["status"].string, "error");
    ASSERT_EQ(v["fields"].array.size(), 4u);
    for (const json::Value & f : v["fields"].array) {
        SCOPED_TRACE(f["name"].string);
        const auto [linf, cell] = largest_difference(first, later, f["name"].string);
        EXPECT_GT(linf, 0.0);
        EXPECT_DOUBLE_EQ(f["absolute"]["linf"].number, linf);
        EXPECT_EQ(f["max_at"]["index"].number, static_cast<double>(cell));
        EXPECT_EQ(f["status"].string, "error");
    }
    const Result loose = run({"diff", first, later, "--tol", "1"}, true);
    EXPECT_EQ(loose.status, 0) << loose.err;
    EXPECT_TRUE(contains(loose.out, "Result: WARN, within tolerance, differences but none beyond it (exit status 0)"))
        << loose.out;
    EXPECT_EQ(run({"diff", first, later, "--tol", "1,RHOE=1e-6"}, true).status, 1);
    EXPECT_EQ(run({"diff", first, later, "--tol", "small"}, true).status, 2);

    const std::string nscbc = dir + "v0.8.0/nscbc_000002.restart";
    const Result faces = run({"diff", nscbc, dir + "v0.7.0/nscbc_000002.restart", "--format", "json"}, true);
    EXPECT_EQ(faces.status, 0) << faces.err;
    const json::Value f = json::parse(faces.out)["restart"]["faces"];
    EXPECT_EQ(f["values"].number, static_cast<double>(output::open(nscbc).restart.n_faces));
    EXPECT_EQ(f["status"].string, "ok");
    const Result no_faces = run({"diff", dir + "v0.8.0/nscbc_000000.restart", nscbc}, true);
    EXPECT_EQ(no_faces.status, 1);
    EXPECT_TRUE(has_row(no_faces.out, {"ERROR", "face records", "0 faces in A, 10 in B"})) << no_faces.out;
    EXPECT_TRUE(contains(no_faces.out, "Result: ERROR, beyond tolerance: RHO, RHOU_X, RHOU_Y, RHOE (exit status 1)")) << no_faces.out;

    const Result mesh = run({"diff", dir + "annulus.msh", later}, true);
    EXPECT_EQ(mesh.status, 3);
    EXPECT_TRUE(contains(mesh.err, "is a mesh file, which holds no field values")) << mesh.err;
}

TEST(CliTest, DiffMatchesCellsByTheirPlaceAndRemapsAcrossMeshes) {
    SKIP_UNDER_MPI();
    const std::string linear = "1.0 + 0.3 * x";
    ASSERT_EQ(diff_case("coarse", 4, linear).status, 0);
    ASSERT_EQ(diff_case("other", 4, linear + " + 0.1 * x * y").status, 0);
    ASSERT_EQ(diff_case("fine", 8, linear).status, 0);

    const Result located = run({"diff", "coarse/restart_000000.restart", "other/restart_000000.restart", "--format", "json"}, true);
    EXPECT_EQ(located.status, 1) << located.err;
    const json::Value rho = json::parse(located.out)["fields"].array.at(0);
    ASSERT_EQ(rho["name"].string, "RHO");
    const auto & x = rho["max_at"]["x"].array;
    ASSERT_EQ(x.size(), size_t(Mallard_DIM));
    EXPECT_NEAR(x[0].number, 0.875, 1e-6);
    EXPECT_NEAR(x[1].number, 5.0 / 6.0, 1e-6);

    // Series of different lengths are matched by time, not position
    ASSERT_EQ(diff_case("longer", 4, linear, 4).status, 0);
    const Result timed = run({"diff", "longer/flow.pvd", "coarse/flow.pvd", "--time", "0.0021", "--format", "json"}, true);
    EXPECT_EQ(timed.status, 0) << timed.err;
    const json::Value t = json::parse(timed.out);
    EXPECT_EQ(t["a"]["snapshot"].number, 1);
    EXPECT_EQ(t["b"]["snapshot"].number, 1);
    EXPECT_EQ(run({"diff", "longer/flow.pvd", "coarse/flow.pvd", "--format", "json"}, true).status, 1);
    const Result no_step = run({"diff", "coarse/restart_000002.restart", "other/restart_000002.restart", "--step", "3"}, true);
    EXPECT_EQ(no_step.status, 3);
    EXPECT_TRUE(contains(no_step.err, "has no snapshot of step 3")) << no_step.err;
    EXPECT_EQ(run({"diff", "longer/flow.pvd", "coarse/flow.pvd", "--step", "2", "--time", "0"}, true).status, 2);

    const Result mixed = run({"diff", "coarse/restart_000002.restart", "coarse/flow_000002.vtu"}, true);
    EXPECT_EQ(mixed.status, 3);
    EXPECT_TRUE(contains(mixed.err, "not the mesh's global cell order")) << mixed.err;

    const Result refused = run({"diff", "coarse/restart_000000.restart", "fine/restart_000000.restart"}, true);
    EXPECT_EQ(refused.status, 3);
    EXPECT_TRUE(contains(refused.err, "different meshes; --remap compares B on A's mesh")) << refused.err;

    // The fine mesh nests in the coarse one: its averages, remapped conservatively, are the coarse averages
    const double rounding = 100.0 * static_cast<double>(std::numeric_limits<rtype>::epsilon());
    char tol[32];
    std::snprintf(tol, sizeof tol, "%.3g", rounding);
    const Result remapped = run({"diff", "coarse/restart_000000.restart", "fine/restart_000000.restart", "--remap", "--tol",
                                 tol, "--format", "json"}, true);
    EXPECT_EQ(remapped.status, 0) << remapped.err << remapped.out;
    const json::Value r = json::parse(remapped.out);
    EXPECT_EQ(r["compared"].string, "remap");
    EXPECT_EQ(r["remap"]["source_cells"].number, Mallard_DIM == 3 ? 8 * 6 * 6 : 8 * 6);
    for (const json::Value & f : r["fields"].array) {
        EXPECT_LT(f["relative"]["linf"].number, rounding) << f["name"].string;
    }
}

TEST(CliTest, CompletionCoversEveryCommandAndOption) {
    for (const std::string shell : {"bash", "zsh", "fish"}) {
        SCOPED_TRACE(shell);
        const std::string script = cli::completion_script(shell);
        ASSERT_FALSE(script.empty());
        auto has = [&](std::string_view name) {
            std::string spelled(name);
            if (shell == "fish" && name.starts_with("--")) {
                spelled = "-l " + spelled.substr(2);
            } else if (shell == "fish" && name.starts_with('-')) {
                spelled = "-s " + spelled.substr(1);
            }
            return std::regex_search(script, std::regex("(^|[ '(])" + spelled + "([ ':=)]|$)"));
        };
        for (const cli::Command & c : cli::commands()) {
            for (const std::string & w : words(c.name)) EXPECT_TRUE(has(w)) << c.name;
            for (const cli::Option & o : c.options) {
                if (o.name.ends_with('*')) continue;
                EXPECT_TRUE(has(o.name)) << c.name << " " << o.name;
                if (!o.alias.empty()) {
                    EXPECT_TRUE(has(o.alias)) << c.name << " " << o.alias;
                }
            }
        }
        for (const cli::Option & o : cli::global_options()) EXPECT_TRUE(has(o.name)) << o.name;
    }
    EXPECT_TRUE(cli::completion_script("tcsh").empty());
}

namespace {

/** @brief Runs a script with a shell, if installed (else -1): its exit status, out its output. */
int run_shell(const std::string & shell, const std::string & flags, const fs::path & script, std::string & out) {
    if (std::system(("command -v " + shell + " > /dev/null 2>&1").c_str()) != 0) return -1;
    const int status = std::system((shell + " " + flags + " " + script.string() + " > shell_out.txt 2>&1").c_str());
    out = read_file("shell_out.txt");
    return WIFEXITED(status) ? WEXITSTATUS(status) : -2;
}

/**
 * @brief Completes each line (the words after mallard; the last is the one completed) with the bash completion,
 *        in dir: got, one line each, " " + the completions sorted, each followed by a space. The status of bash, -1
 *        if it is not installed.
 */
int bash_complete(const fs::path & dir, const std::vector<std::vector<std::string>> & lines,
                  std::vector<std::string> & got) {
    const Result script = run({"completion", "bash"});
    EXPECT_EQ(script.status, 0) << script.err;
    std::ofstream(dir / "mallard.bash") << script.out;
    std::ofstream driver(dir / "driver.sh");
    driver << "export LC_ALL=C\ncd '" << dir.string() << "' && source mallard.bash || exit 1\n";
    for (const auto & line : lines) {
        driver << "COMP_WORDS=('" << mallard() << "'";
        for (const std::string & w : line) driver << " '" << w << "'";
        driver << "); COMP_CWORD=" << line.size() << "; COMPREPLY=(); _mallard\n"
               << "printf '%s\\n' \"${COMPREPLY[@]}\" | sort | tr '\\n' ' '; echo\n";
    }
    driver.close();
    std::string out;
    const int status = run_shell("bash", "--norc --noprofile", dir / "driver.sh", out);
    got.clear();
    std::istringstream in(out);
    for (std::string l; std::getline(in, l);) got.push_back(" " + l);
    if (status == 0) {
        EXPECT_EQ(got.size(), lines.size()) << out;
    } else if (status != -1) {
        ADD_FAILURE() << out;
    }
    got.resize(lines.size());
    return status;
}

} // namespace

TEST(CliTest, BashCompletesCommandsOptionsAndValues) {
    SKIP_UNDER_MPI();
    const fs::path dir = fs::absolute("completion_case");
    fs::remove_all(dir);
    fs::create_directories(dir / "solut");
    fs::create_directories(dir / "run1");
    for (const char * f : {"case.toml", "notes.txt", "mesh.h5", "solut/restart_000010.restart"}) std::ofstream(dir / f);
    const std::vector<std::vector<std::string>> lines = {
        {""},
        {"input", ""},
        {"--res"},
        {"-i", ""},
        {"-i", "case.toml", "--restart", ""},
        {"--restart", "solut/"},
        {"--restart", "=", ""},
        {"ctl", ""},
        {"ctl", "run1", ""},
        {"ctl", "run1", "set", ""},
        {"new", ""},
        {"test", "--gtest_f"},
        {"check", "case.toml", "--kokkos-n"},
        {"--dim", ""},
        {"--dim", "3", "check", "--ranks", ""},
        {"completion", ""},
        {"mesh", "convert", "case.toml", ""},
        {"input", "upgrade", "--dim", ""},
    };
    std::vector<std::string> got;
    const int status = bash_complete(dir, lines, got);
    if (status == -1) GTEST_SKIP() << "no bash";
    ASSERT_EQ(status, 0);
    for (const char * w : {"ctl", "check", "new", "input", "mesh", "test", "completion"}) {
        EXPECT_TRUE(contains(got[0], std::string(" ") + w + " ")) << w << ":" << got[0];
    }
    EXPECT_FALSE(contains(got[0], " upgrade ")) << got[0];
    EXPECT_TRUE(contains(got[1], " upgrade ")) << got[1];
    EXPECT_FALSE(contains(got[1], " check ")) << got[1];
    EXPECT_EQ(got[2], " --restart ");
    EXPECT_EQ(got[3], " case.toml run1 solut ");
    EXPECT_EQ(got[4], " latest run1 solut ");
    EXPECT_EQ(got[5], " solut/restart_000010.restart ");
    EXPECT_EQ(got[6], " latest run1 solut ");
    EXPECT_EQ(got[7], " run1 solut ");
    EXPECT_EQ(got[8], " checkpoint set status stop ");
    EXPECT_EQ(got[9], "  ");
    EXPECT_TRUE(contains(got[10], " cylinder ")) << got[10];
    EXPECT_TRUE(contains(got[10], " sod ")) << got[10];
    EXPECT_EQ(got[11], " --gtest_fail_fast --gtest_filter= ");
    EXPECT_EQ(got[12], " --kokkos-num-threads= ");
    EXPECT_EQ(got[13], " 2 3 ");
    EXPECT_EQ(got[14], "  ");
    EXPECT_EQ(got[15], " bash fish zsh ");
    EXPECT_EQ(got[16], " mesh.h5 run1 solut ");
    EXPECT_EQ(got[17], " 2 3 ");
}

TEST(CliTest, ZshAndFishCompletionParse) {
    SKIP_UNDER_MPI();
    for (const std::string shell : {"zsh", "fish"}) {
        SCOPED_TRACE(shell);
        const Result script = run({"completion", shell});
        ASSERT_EQ(script.status, 0) << script.err;
        const std::string file = "completion." + shell;
        std::ofstream(file) << script.out;
        std::string out;
        const int status = run_shell(shell, "-n", file, out);
        if (status != -1) {
            EXPECT_EQ(status, 0) << out;
        }
    }
}

TEST(CliTest, CompletionOffersTheKeyAndFieldCatalogs) {
    SKIP_UNDER_MPI();
    const Result listed_keys = run({"list", "keys", "--format", "json"}, true);
    ASSERT_EQ(listed_keys.status, 0) << listed_keys.err;
    std::vector<std::string> keys, numerics;
    for (const std::string & key : json::parse(listed_keys.out)["keys"].keys()) {
        const std::string section = key.substr(0, key.find('.'));
        if (std::find(keys.begin(), keys.end(), section) == keys.end()) keys.push_back(section);
        if (key.find('<') != std::string::npos || key == section) continue;
        keys.push_back(key);
        if (key.starts_with("numerics.f")) numerics.push_back(key);
    }
    const Result listed_fields = run({"list", "fields", "--format", "json"}, true);
    ASSERT_EQ(listed_fields.status, 0) << listed_fields.err;
    std::vector<std::string> fields;
    const json::Value field_catalog = json::parse(listed_fields.out);
    for (const json::Value & f : field_catalog["fields"].array) {
        if (f["name"].string.find('<') == std::string::npos) fields.push_back(f["name"].string);
    }
    ASSERT_FALSE(numerics.empty());
    ASSERT_TRUE(std::find(fields.begin(), fields.end(), "MACH") != fields.end());

    const fs::path dir = fs::absolute("completion_catalogs");
    fs::remove_all(dir);
    fs::create_directories(dir);
    std::ofstream(dir / "case.toml");
    const std::vector<std::vector<std::string>> lines = {
        {"list", "keys", ""},
        {"list", "keys", "numerics.f"},
        {"post", "extract", "flow.vtkhdf.series", "--fields", ""},
        {"post", "extract", "flow.vtkhdf.series", "--fields", "RHO,U,"},
        {"diff", "a.restart", "b.restart", "--fields", "=", "RHO,"},
    };
    std::vector<std::string> got;
    const int status = bash_complete(dir, lines, got);
    if (status == -1) GTEST_SKIP() << "no bash";
    ASSERT_EQ(status, 0);
    auto expected = [](std::vector<std::string> words, const std::string & head) {
        for (std::string & w : words) w = head + w;
        std::sort(words.begin(), words.end());
        std::string out = " ";
        for (const std::string & w : words) out += w + " ";
        return out;
    };
    std::vector<std::string> keys_or_input = keys;
    keys_or_input.push_back("case.toml");
    EXPECT_EQ(got[0], expected(keys_or_input, ""));
    EXPECT_EQ(got[1], expected(numerics, ""));
    EXPECT_EQ(got[2], expected(fields, ""));
    EXPECT_EQ(got[3], expected(fields, "RHO,U,"));
    EXPECT_EQ(got[4], expected(fields, "RHO,"));

    for (const std::string shell : {"zsh", "fish"}) {
        SCOPED_TRACE(shell);
        const Result script = run({"completion", shell});
        ASSERT_EQ(script.status, 0) << script.err;
        for (const std::string & w : keys) EXPECT_TRUE(contains(script.out, "'" + w + "'")) << w;
        for (const std::string & w : fields) EXPECT_TRUE(contains(script.out, "'" + w + "'")) << w;
    }
}

TEST(CliTest, CompletionOffersPostDeriveOnlyTheFieldsItWrites) {
    SKIP_UNDER_MPI();
    const Result listed = run({"list", "fields", "--format", "json"}, true);
    ASSERT_EQ(listed.status, 0) << listed.err;
    std::vector<std::string> derived;
    const json::Value catalog = json::parse(listed.out);
    for (const json::Value & f : catalog["fields"].array) {
        const std::vector<json::Value> & where = f["available"].array;
        const bool writes =
            std::any_of(where.begin(), where.end(), [](const json::Value & w) { return w.string == "post derive"; });
        if (writes && f["name"].string.find('<') == std::string::npos) derived.push_back(f["name"].string);
    }
    std::sort(derived.begin(), derived.end());
    ASSERT_TRUE(std::find(derived.begin(), derived.end(), "MACH") != derived.end());
    ASSERT_TRUE(std::find(derived.begin(), derived.end(), "RHO") == derived.end());
    auto expected = [&](const std::string & head) {
        std::string out = " ";
        for (const std::string & w : derived) out += head + w + " ";
        return out;
    };

    const fs::path dir = fs::absolute("completion_derive");
    fs::remove_all(dir);
    fs::create_directories(dir);
    const std::vector<std::vector<std::string>> lines = {
        {"post", "derive", "flow.vtkhdf", "--fields", ""},
        {"post", "derive", "flow.vtkhdf", "--fields", "MACH,P0,"},
        {"post", "derive", "flow.vtkhdf", "--fields", "=", "MACH,"},
    };
    std::vector<std::string> got;
    const int status = bash_complete(dir, lines, got);
    if (status != -1) {
        ASSERT_EQ(status, 0);
        EXPECT_EQ(got[0], expected(""));
        EXPECT_EQ(got[1], expected("MACH,P0,"));
        EXPECT_EQ(got[2], expected("MACH,"));
    }

    // zsh: the catalog the value of post derive --fields completes from, and its words
    const Result zsh = run({"completion", "zsh"});
    ASSERT_EQ(zsh.status, 0) << zsh.err;
    std::ofstream(dir / "mallard.zsh") << zsh.out;
    std::ofstream(dir / "driver.zsh") << "export LC_ALL=C\ncompdef() { :; }\nsource '" << (dir / "mallard.zsh").string() << "' || exit 1\n"
                                      << "_mallard_value 'post derive' --fields || exit 1\n"
                                      << "[[ $reply == @* ]] || exit 1\n_mallard_catalog ${reply#@}\n"
                                      << "print -l -- ${(o)reply} | tr '\\n' ' '\n";
    std::string zsh_out;
    const int zsh_status = run_shell("zsh", "-f", dir / "driver.zsh", zsh_out);
    if (zsh_status != -1) {
        EXPECT_EQ(zsh_status, 0) << zsh_out;
        EXPECT_EQ(" " + zsh_out, expected("")) << zsh_out;
    }

    // fish: the same, read from the script
    const Result fish = run({"completion", "fish"});
    ASSERT_EQ(fish.status, 0) << fish.err;
    std::smatch option;
    ASSERT_TRUE(std::regex_search(fish.out, option,
                                  std::regex("__mallard_is \\\\'post derive\\\\'' -l fields "
                                             "-a '\\(__mallard_list ([a-z_]+)\\)'")))
        << fish.out;
    std::smatch words;
    ASSERT_TRUE(std::regex_search(fish.out, words,
                                  std::regex("\n        case " + option[1].str() + "\n            printf '%s\\\\n' ([^\n]*)")))
        << fish.out;
    std::vector<std::string> fish_words;
    std::istringstream in(words[1].str());
    for (std::string w; in >> w;) fish_words.push_back(w.substr(1, w.size() - 2));
    std::sort(fish_words.begin(), fish_words.end());
    EXPECT_EQ(fish_words, derived);
}

// mallard table check accepts the fixture tables and reports what the reader read, in the JSON a table
// generator's conformance tests read; refuses a damaged table with the reader's reason and status 1; and
// warns of a table a run warns of. Catches a summary of other fields than the table's (precision, axes,
// provenance), a refusal that exits 0 or loses its reason, and a dropped transport warning.
TEST(CliTest, TableCheckReadsTablesAsARunDoes) {
    SKIP_UNDER_MPI();
    const std::string fixture = source_dir() + "/test/data/flamelet/fixture_fpv.h5";
    const Result r = run({"table", "check", fixture, "--format", "json"});
    const json::Value v = json::parse(r.out);
    EXPECT_EQ(v["schema"].string, interfaces::TABLE_CHECK.name);
    EXPECT_EQ(v["version"].number, interfaces::TABLE_CHECK.version);
#ifndef Mallard_HAS_HDF5
    EXPECT_EQ(r.status, 1);
    EXPECT_FALSE(v["valid"].boolean);
    EXPECT_TRUE(contains(v["error"].string, "this build has no HDF5")) << r.out;
#else
    ASSERT_EQ(r.status, 0) << r.err;
    EXPECT_TRUE(v["valid"].boolean);
    EXPECT_TRUE(v["error"].is_null());
    EXPECT_TRUE(v["warnings"].array.empty());
    const json::Value & t = v["table"];
    EXPECT_EQ(t["model"].string, "fpv");
    EXPECT_EQ(t["thermodynamics"].string, "saghafian2015");
    EXPECT_EQ(t["transport"].string, "unity-lewis");
    EXPECT_EQ(t["pressure"].number, 101325.0);
    EXPECT_EQ(t["precision"].string, "float64");
    ASSERT_EQ(t["axes"].array.size(), 3u);
    const json::Value & sz = t["axes"].array[1];
    EXPECT_EQ(sz["name"].string, "SZ");
    EXPECT_EQ(sz["nodes"].number, 3);
    EXPECT_EQ(sz["of"].string, "Z");
    EXPECT_TRUE(t["axes"].array[0]["of"].is_null());
    bool bounds = false;
    for (const json::Value & f : t["fields"].array) {
        if (f["name"].string != "C_MAX") continue;
        bounds = true;
        EXPECT_EQ(f["axes"].array.size(), 2u);
        EXPECT_EQ(f["precision"].string, "float64");
    }
    EXPECT_TRUE(bounds) << r.out;
    const json::Value & p = t["provenance"];
    EXPECT_EQ(p["generator"]["name"].string, "mallard-test-fixture");
    EXPECT_EQ(p["generator"]["version"].string, "3");
    EXPECT_EQ(p["created"].string, "2026-11-29T00:00:00Z");
    EXPECT_EQ(p["mechanism"]["sha256"].string, "0efc6c52862741a29e0c29b65d979c7d8cb409db5282bca83b9c5437b3d8c8d4");
    EXPECT_EQ(p["dependencies"]["h5py"].string, "3.16.0");

    const Result f32 = run({"table", "check", source_dir() + "/test/data/flamelet/fixture_fpv_f32.h5", "--format", "json"});
    ASSERT_EQ(f32.status, 0) << f32.err;
    EXPECT_EQ(json::parse(f32.out)["table"]["precision"].string, "float32");
    EXPECT_TRUE(t["flame"].is_null());
    EXPECT_TRUE(t["flammability"].is_null());

    const Result fpi = run({"table", "check", source_dir() + "/test/data/flamelet/fixture_fpi.h5", "--format", "json"});
    ASSERT_EQ(fpi.status, 0) << fpi.err;
    const json::Value premixed = json::parse(fpi.out)["table"];
    EXPECT_EQ(premixed["model"].string, "fpi");
    EXPECT_EQ(premixed["flame"].string, "free");
    ASSERT_EQ(premixed["flammability"].array.size(), 2u);
    EXPECT_EQ(premixed["flammability"].array[0].number, 0.05);
    EXPECT_EQ(premixed["flammability"].array[1].number, 0.8);

    const Result heated =
        run({"table", "check", source_dir() + "/test/data/flamelet/fixture_fpv_heat_loss.h5", "--format", "json"});
    ASSERT_EQ(heated.status, 0) << heated.err;
    const json::Value heated_table = json::parse(heated.out);
    const json::Value & heated_axes = heated_table["table"]["axes"];
    ASSERT_EQ(heated_axes.array.size(), 4u);
    EXPECT_EQ(heated_axes.array[2]["name"].string, "H_NORM");
    EXPECT_EQ(heated_axes.array[2]["quantity"].string, "H");

    const Result text = run({"table", "check", fixture});
    EXPECT_EQ(text.status, 0) << text.err;
    EXPECT_TRUE(has_row(text.out, {"SZ", "3", "0", "1", "1", "ZVAR", "normalized-variance of Z"})) << text.out;

    fs::copy_file(fixture, "table_check_damaged.h5", fs::copy_options::overwrite_existing);
    fs::resize_file("table_check_damaged.h5", fs::file_size(fixture) - 8);
    const Result damaged = run({"table", "check", "table_check_damaged.h5", "--format", "json"});
    EXPECT_EQ(damaged.status, 1);
    const json::Value refused = json::parse(damaged.out);
    EXPECT_FALSE(refused["valid"].boolean);
    EXPECT_TRUE(refused["table"].is_null());
    EXPECT_TRUE(contains(refused["error"].string, "table_check_damaged.h5: it is not an HDF5 file, or it is damaged"))
        << damaged.out;
    EXPECT_EQ(damaged.err.rfind("error E-TABLE: mallard table check: ", 0), 0u) << damaged.err;

    fs::copy_file(fixture, "table_check_transport.h5", fs::copy_options::overwrite_existing);
    {
        const std::lock_guard<std::mutex> lock(h5::mutex());
        const h5::Handle h5(H5Fopen("table_check_transport.h5", H5F_ACC_RDWR, H5P_DEFAULT), H5Fclose, "opening");
        const h5::Handle model_data(H5Gopen2(h5, "model_data", H5P_DEFAULT), H5Gclose, "model_data");
        h5::check(H5Adelete(model_data, "transport"), "transport");
        h5::write_string_scalar_attribute(model_data, "transport", "mixture-averaged");
    }
    const Result other = run({"table", "check", "table_check_transport.h5", "--format", "json"});
    EXPECT_EQ(other.status, 0) << other.err;
    const json::Value warned = json::parse(other.out);
    ASSERT_EQ(warned["warnings"].array.size(), 1u) << other.out;
    EXPECT_EQ(warned["warnings"].array[0]["code"].string, "W-TABLE-TRANSPORT");
    EXPECT_EQ(warned["table"]["transport"].string, "mixture-averaged");
#endif
}
