/**
 * @file campaign_main.cpp
 * @brief `mallard campaign COMMAND [campaign.toml]`: runs the campaign driver, `python -m mallard.campaign`.
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 */

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include <unistd.h>

#include "build_info.h"
#include "cli.h"
#include "commands.h"
#include "diagnostic_code.h"
#include "log.h"

namespace fs = std::filesystem;

namespace {

/** @brief The directory holding the Python package with the campaign driver, or empty. */
fs::path package_dir() {
    for (const fs::path & dir : data_dirs()) {
        if (fs::exists(dir / "tools" / "mallard" / "campaign" / "__main__.py")) return dir / "tools";
    }
    return {};
}

int forward(const std::string & command, const cli::Args & args) {
    const fs::path tools = package_dir();
    if (tools.empty()) {
        logging::error(diagnostic_code::EXECUTABLE,
                       "mallard campaign: the Python package mallard is not in share/mallard/tools of this install "
                       "(set MALLARD_DATA_DIR to a source tree or install prefix that has it)");
        return 1;
    }
    const char * python_env = std::getenv("MALLARD_PYTHON");
    const std::string python = python_env && *python_env ? python_env : "python3";
    std::vector<std::string> argv = {python, "-m", "mallard.campaign", command};
    argv.insert(argv.end(), args.positional.begin(), args.positional.end());
    for (const auto & [name, value] : args.values) {
        const auto every = args.repeated.find(name);
        if (every == args.repeated.end()) {
            argv.push_back(name);
            continue;
        }
        for (const std::string & v : every->second) argv.insert(argv.end(), {name, v});
    }
    const char * path = std::getenv("PYTHONPATH");
    const std::string python_path = tools.string() + (path && *path ? ":" + std::string(path) : "");
    setenv("PYTHONPATH", python_path.c_str(), 1);
    setenv("MALLARD_EXECUTABLE", executable_path().c_str(), 1);
    std::vector<char *> c_args;
    for (std::string & a : argv) c_args.push_back(a.data());
    c_args.push_back(nullptr);
    execvp(c_args[0], c_args.data());
    logging::error(diagnostic_code::EXECUTABLE, "mallard campaign: cannot run " + python + ": " + std::strerror(errno) +
                                                    ". It needs Python 3 with numpy; set MALLARD_PYTHON to one.");
    return 1;
}

} // namespace

int campaign_plan_main(const cli::Args & args) { return forward("plan", args); }
int campaign_run_main(const cli::Args & args) { return forward("run", args); }
int campaign_status_main(const cli::Args & args) { return forward("status", args); }
int campaign_results_main(const cli::Args & args) { return forward("results", args); }
int campaign_convergence_main(const cli::Args & args) { return forward("convergence", args); }
int campaign_keys_main(const cli::Args & args) { return forward("keys", args); }
