/**
 * @file validate_main.cpp
 * @brief `mallard validate`: runs Mallard's validation runner, tools/mallard/validate.py, with this mallard.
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

int validate_main(const cli::Args & args) {
    fs::path data;
    for (const fs::path & dir : data_dirs()) {
        if (fs::exists(dir / "tools" / "mallard" / "validate.py")) {
            data = dir;
            break;
        }
    }
    if (data.empty()) {
        logging::error(diagnostic_code::EXECUTABLE,
                       "mallard validate: tools/mallard/validate.py is in none of Mallard's data directories (set "
                       "MALLARD_DATA_DIR to the source tree, or to the install tree's share/mallard)");
        return 1;
    }
    const char * env_python = std::getenv("MALLARD_PYTHON");
    std::string python = env_python && *env_python ? env_python : "python3";
    std::string pythonpath = (data / "tools").string();
    if (const char * old = std::getenv("PYTHONPATH"); old && *old) pythonpath += ":" + std::string(old);
    setenv("PYTHONPATH", pythonpath.c_str(), 1);
    setenv("MALLARD_DATA_DIR", data.c_str(), 1);
    setenv("MALLARD_EXECUTABLE", executable_path().c_str(), 1);

    std::vector<std::string> argv = {python, "-m", "mallard.validate"};
    for (const cli::Option & option : cli::command("validate")->options) {
        const std::string name(option.name);
        if (!args.has(name) || name.ends_with('*')) continue;
        if (option.value.empty()) {
            argv.push_back(name);
            continue;
        }
        for (const std::string & value : args.every(name)) argv.insert(argv.end(), {name, value});
    }
    argv.insert(argv.end(), args.passthrough.begin(), args.passthrough.end());
    argv.insert(argv.end(), args.positional.begin(), args.positional.end());
    std::vector<char *> c_args;
    for (std::string & a : argv) c_args.push_back(a.data());
    c_args.push_back(nullptr);
    execvp(c_args[0], c_args.data());
    logging::error(diagnostic_code::EXECUTABLE, "mallard validate: cannot run " + python + ": " +
                                                    std::strerror(errno) +
                                                    " (MALLARD_PYTHON names the Python to use, with numpy)");
    return 1;
}
