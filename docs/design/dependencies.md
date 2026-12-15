# Dependencies

Status: implemented (issue #1829, after toml11 in #1830).
User docs: [Dependencies](../installation.md#dependencies).

Mallard bundles no third-party sources. Every library is declared once, with its
pinned release, in `cmake/dependencies.cmake`, and provided by CMake's FetchContent
at configure time.

## Decision

- **Found first, else fetched.** HDF5, CGNS, yaml-cpp, toml11, GoogleTest and
  KaMinPar are declared with `FIND_PACKAGE_ARGS`: an installed package that
  satisfies the version is used, and only a missing one is downloaded and built.
  System packages, Spack and module trees then supply what they have, without an
  option per library.
- **Kokkos is always built unless asked otherwise.** Kokkos has no
  `FIND_PACKAGE_ARGS`, so a default build compiles the pinned release with the
  configure's own `Kokkos_ENABLE_*` and `Kokkos_ARCH_*`. The backend decides where
  every kernel runs, its compile flags, and which results are bitwise
  reproducible; a Kokkos found by accident (a Homebrew or module install on the
  path) must never decide them. An installed Kokkos is used only with
  `FETCHCONTENT_TRY_FIND_PACKAGE_MODE=ALWAYS`, which Spack passes, and configure
  then checks it: version 5, C++20, and every backend and architecture requested
  in the cache among the ones it was built with (`Kokkos_DEVICES`, `Kokkos_ARCH`),
  failing with a message that names the mismatch.
- **The View guards work either way.** The offset and size guards of #983 copy
  `Kokkos_View.hpp` and `View/Kokkos_BasicView.hpp` from the fetched source tree
  (`kokkos_SOURCE_DIR`) or from the installed Kokkos's include directories, and
  patch them into `kokkos_index_guard/` and `kokkos_entries_guard/`. A patch that
  no longer applies is an error for the pinned Kokkos and a warning for an
  installed one.
- **CUDA through the host compiler.** `nvcc_wrapper` lives in the Kokkos source,
  which does not exist before configure, so CUDA builds name the host compiler
  (`-DCMAKE_CXX_COMPILER=g++`) and the in-tree Kokkos routes the sources that use it
  through its launcher and `nvcc_wrapper`. An installed Kokkos's `nvcc_wrapper`
  still works as the compiler (Spack's `+cuda`).
- **Offline builds.** Installed packages with
  `FETCHCONTENT_TRY_FIND_PACKAGE_MODE=ALWAYS FETCHCONTENT_FULLY_DISCONNECTED=ON`
  (Spack's mode); or `external/<name>`, which `cmake -P cmake/dependencies.cmake`
  fills and the release source archive carries, used in place of the download
  while installed packages still come first; or `FETCHCONTENT_SOURCE_DIR_<NAME>`.

Alternatives rejected: git submodules (a `--recursive` clone or a separate
`git submodule update`, source trees that GitHub's archives leave out, and a
second copy of every library that Spack never uses); `USE_SYSTEM_<NAME>` options
(one per library, with defaults that had drifted apart, ON for some and OFF for
others, and nothing a package manager could set once for all); finding Kokkos first
like the rest (a default build could silently pick up a serial or OpenMP Kokkos and
ignore `-DKokkos_ENABLE_CUDA=ON`).
