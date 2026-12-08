/**
 * @file main.cpp
 * @brief Main file for Mallard.
 * @version 0.1
 * @date 2023-12-17
 *
 * @copyright Copyright (c) 2023 Matthew Bonanni
 */

#include <unistd.h>

#include <cstdio>

#include "cli.h"
#include "front_end.h"

/**
 * @brief Entry point of the program.
 * @param argc Number of command-line arguments.
 * @param argv Array of command-line arguments.
 * @return Exit status.
 */
int main(int argc, char* argv[]) {
    // A line of stdout up to 1 MiB, such as a JSON report, in one write. mpirun of Open MPI 5 gives each rank a
    // terminal, whose line buffer is 1 KiB on Linux, and prepends the part of a line not yet ended to the rank's
    // next stderr data (PMIx up to 6.1, which reads 4 KiB at a time). glibc ignores the size without a buffer
    static char line[size_t(1) << 20];
    if (isatty(STDOUT_FILENO)) std::setvbuf(stdout, line, _IOLBF, sizeof line);
    if (front_end::invoked(argv[0])) return front_end::main(argc, argv);
    return cli::main(argc, argv);
}
