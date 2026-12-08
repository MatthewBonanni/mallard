# Contributing to Mallard

Thank you for helping. Bug reports, questions, documentation fixes, examples and
new physics are all welcome, from first-time contributors and CFD experts alike.
This page is the source of truth for how changes land; if anything here is unclear,
that is a documentation bug worth reporting.

Everyone taking part follows the [Code of Conduct](CODE_OF_CONDUCT.md).

- [Reporting bugs and asking questions](#reporting-bugs-and-asking-questions)
- [Building and testing](#building-and-testing)
- [Code style](#code-style)
- [Adding a feature, end to end](#adding-a-feature-end-to-end)
- [Reproducibility](#reproducibility)
- [Compatibility](#compatibility)
- [Pull requests and CI](#pull-requests-and-ci)

## Reporting bugs and asking questions

- **Bugs:** open an issue with the *Bug report* template. The most useful reports
  have the smallest input file that shows the problem, the Mallard version or git
  commit, the build (2D/3D, backend, precision, MPI ranks) and the full error or
  log. Once Mallard writes a provenance block into its output files, paste that
  block: it records all of this.
- **Features:** open an issue with the *Feature request* template. Describe the
  problem first (the flow, the quantity, the case you cannot run), then the
  solution you have in mind and a reference (paper, other code) if there is one.
  For larger changes, agree on the design in the issue before writing code.
- **Questions:** check the [user guide](docs/guide/input_files.md), the
  [tutorials](docs/tutorials/index.md) and [every input key](docs/input.md) first;
  if they do not answer it, open an issue with the *Question* template. A question
  the docs should have answered is also a documentation bug.
- **Security issues:** do not open a public issue; contact
  [@MatthewBonanni](https://github.com/MatthewBonanni) privately as described in the
  [Code of Conduct](CODE_OF_CONDUCT.md#enforcement).

## Building and testing

[Installation](docs/installation.md) covers building in full. For development:

```sh
git clone --recursive https://github.com/MatthewBonanni/mallard.git
cd mallard
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DUSE_SYSTEM_KOKKOS=OFF \
    -DKokkos_ENABLE_THREADS=ON -DMallard_WARNINGS_AS_ERRORS=ON
cmake --build build -j
./build/src/mallard test
```

- Build 3D in a separate directory with `-DMallard_DIM=3`; code that is not
  dimension specific must build and pass in both.
- Run a subset while iterating: `./build/src/mallard test --gtest_filter='TENO*'`.
  `mallard test` runs the test suite of a build (`build/test/mallard-test2d`, or
  `mallard-test3d` in 3D) or every one of an install tree (`--dim 2|3` picks one).
  Run the whole suite, 2D and 3D, before asking for review.
- With MPI (`-DMallard_ENABLE_MPI=ON`), run the multi-rank tests on 2 to 4 ranks:
  `mpirun -n 3 ./build/src/mallard test --gtest_filter='CommTest.*:MeshBlockTest.*:DistributedMeshTest.*:MPITest.*:MPI3DTest.*:ProbesTest.*'`.
  CI also runs the whole suite on 3 ranks, so every test must pass on any
  number: a test that inspects one rank's cells runs its solver undistributed
  (`set_distributed(false)`) or reduces over the ranks, loops over owned cells
  (halo cells hold stale values), and leaves shared files to rank 0 (files that
  every rank writes on its own go in `rank_scratch_dir()`). An undistributed
  solver communicates with its own rank alone, so every rank writes its files:
  give them `rank_scratch_dir()` or `serial_name()`. `MALLARD_TEST_TIMEOUT=<seconds>`
  aborts a test that runs longer, naming it, as CI does for the MPI runs.
  Ranks on several machines need `TMPDIR` on a filesystem they all share: the
  tests' files live there, and the suite stops at once, saying so, when a rank
  cannot see rank 0's temporary directory. A test fails, and keeps its
  directory, when a file in it is still open or mapped at its end, since shared
  storage cannot remove such a file.
- Python tools (`tools/`) need numpy, scipy, matplotlib, imageio and
  imageio-ffmpeg; a virtual environment works.

## Code style

- **Style:** the [Google C++ Style Guide](https://google.github.io/styleguide/cppguide.html),
  in C++20. Match the surrounding code where the two differ.
- **Spelling:** American, everywhere: code, comments, messages, and docs (`color`, `center`, `modeling`, `initialize`). `tools/dev/check_spelling.py` enforces it in CI.
- **Oxford comma:** always, in every list of three or more (`x, y, and z`).
- **Comments:** Doxygen (`/** ... */`, `@brief`, `@param`, `@return`) on every public
  interface: classes, functions, and members declared in headers. Elsewhere, keep
  comments minimal: say *why* when it is not obvious, never restate *what* the code
  does. Rationale and measurements belong in the pull request or in `docs/design/`.
- **Warnings are errors.** CI builds with `-DMallard_WARNINGS_AS_ERRORS=ON` on GCC,
  Clang and nvcc, with `-Wall -Wextra -Wpedantic -Wshadow -Wconversion
  -Wsign-conversion -Wdouble-promotion -Wold-style-cast` and more (see
  `mallard_target_warnings` in [CMakeLists.txt](CMakeLists.txt)). Fix the cause;
  use explicit `static_cast`s for intended conversions, and `rtype` (not `double`)
  for floating-point values so single precision builds too.
- **Input keys** are read only through `Input` (`src/common/input.h`), never
  `toml::value` or `toml::table` directly (configuration fails if you do). Every
  key setup reads is then validated automatically: misspelled or unused keys are
  errors, with suggestions.
- **Error messages** teach: an invalid value throws an `InputError` built from a
  `Diagnostic` (key, line from `line_of`, what is wrong, the accepted values, the
  fix and the docs page); `missing_key`, `not_accepted` and `cannot_read` cover the
  common cases. A run and `mallard check` report it the same way, and
  `test/error_messages_test.cpp` holds an example of each kind.
- **Kokkos device code** must run on CUDA and HIP, not only on the CPU backends:
    - Kernels (`KOKKOS_LAMBDA`, functors) capture by value; never capture `this` or
      references to host objects. Copy the members a kernel needs into locals first.
    - Inside kernels: no `std::` containers or strings, no exceptions, no virtual
      calls, no allocation, no I/O. Functions called from kernels are
      `KOKKOS_INLINE_FUNCTION`; types captured by kernels are trivially copyable.
    - Kokkos computes a View's offset in the common type of the indices, so at
      least one index is 32 bits or wider: indices that are all `uint8_t` or
      `uint16_t` wrap the offset, and the build rejects them.
    - Data lives in `Kokkos::View`s in the default memory space; copy to the host
      with `Kokkos::deep_copy` (or a mirror) outside the time loop, not per step.
    - Only contiguous subviews copy between host and device. A row range of a
      View of rank 2 or more is contiguous in `LayoutRight` but not in `LayoutLeft`,
      the default on CUDA and HIP, so its copy works on host backends and throws on
      GPUs. Copy the whole View, pack the rows on the device first, or declare the
      View `LayoutRight`; `tools/dev/check_subview_copies.py` (in `precheck.sh`)
      flags such copies.
    - A View of rank 2 or more holds at most 2^32 entries: Kokkos computes its offset
      in 32 bits, which Mallard's copy of `Kokkos_View.hpp` makes unsigned
      (`src/CMakeLists.txt`), and every allocation is checked
      (`src/common/view_entries.h`). Larger data goes in a rank-1 View indexed
      with 64 bits, as `teno::PackedStencils` does.
    - Results must not depend on the backend, thread count or rank count: reductions
      that feed the solution must be deterministic (the suite checks bitwise
      reproducibility across ranks and restarts; see [Reproducibility](#reproducibility)).
    - nvcc compiles every source, including host-only code, so a host-only change can
      still break the CUDA build; the CUDA compile jobs in CI catch this.

## Adding a feature, end to end

A feature is done when a user can find it, use it and trust it. A pull request
that adds or changes behavior includes:

1. **Code**, in `src/`, following the style above. New input keys are read through
   `Input` with explicit defaults.
   Communication between ranks during the run (exchanges, reductions, gathers on
   the step path) needs an NCCL path on the device stream that the step's CUDA
   graph can capture (`comm::allreduce_device`, `HaloExchange`), MPI as the
   fallback in builds without NCCL, and a test comparing the two bit for bit
   (`expect_matches_serial` runs both); setup, partitioning and I/O collectives
   are exempt.
   Work on the step path is capturable in the step CUDA graph: no host work per
   step (no host reads of device results, allocations, fences or host branches on
   the solution; time-dependent values come from the device step time), with a
   test asserting that the step is graphed in CUDA builds
   (`expect_matches_serial_with_and_without_step_graphs`). On every backend that
   test also runs the code the capture records under Kokkos Tools callbacks
   (`StepGraphGuard`), which fail it on a fence, an allocation or a copy through
   pageable host memory there; MPI's host-staged fallbacks mark themselves with
   `comm::HostStaged`.
2. **Tests** in `test/` (GoogleTest, registered in
   [test/CMakeLists.txt](test/CMakeLists.txt)). Each test must fail for a plausible
   regression: prefer checks against an exact solution, a design order of
   accuracy, conservation, symmetry or an independent reference (an exact
   Riemann solver, Cantera) over restating the implementation. If you cannot name
   the bug a test would catch, it is not worth keeping. A test that runs a
   combination of features lists them in [test/features.toml](test/features.toml)
   for the [feature matrix](docs/guide/features.md).
3. **Documentation**, following [docs/design/documentation.md](docs/design/documentation.md):
    - the user-facing explanation (when to use it, a minimal TOML snippet, keys with
      defaults, pitfalls) in the topic's page of `docs/guide/`;
    - every new key with its default in [docs/input.md](docs/input.md);
    - equations and sources in `docs/theory/`, design rationale and measurements in
      `docs/design/`, and new references in [docs/references.md](docs/references.md);
    - figures drawn by a script in `tools/docs/` as a light/dark SVG pair
      (`python tools/docs/make_figures.py --mallard build/src/mallard`), never
      hand-edited images;
    - a new output field in the units table of `src/io/field_units.cpp` (or the
      derived-field catalog `src/solver/derived_catalog.h`), and in the output
      guide's field table (`python tools/docs/fields.py --mallard build/src/mallard`).
4. **An example** in `examples/<case>/` with its `input.toml` and a row in
   [examples/README.md](examples/README.md), ideally compared with a reference
   (exact solution, experiment, DNS). Add it to the example list in
   [test/example_inputs.h](test/example_inputs.h) where that applies, so the suite
   keeps it running.
5. **A changelog fragment**: a PR that changes `src/` adds
   `changelog/<branch>.<added|changed|deprecated|removed|fixed|security>.md` with one
   `- ` bullet per change (see [changelog/README.md](changelog/README.md)). Changes
   that alter results go under `changed`. CI fails without one; maintainers add the
   `no-changelog` label to PRs that do not need one.
6. **README and website:** the [website](https://matthewbonanni.github.io/mallard/)
   builds its documentation pages from `docs/`. If the feature belongs in the
   README's feature list, add it there and to the same card of the website's home
   page (`content/index.md` of `MatthewBonanni/mallard-website`), which lists the
   same features.

Small fixes need only what applies: a bug fix needs a test that failed before the
fix and a `fixed` fragment; a documentation fix needs neither.

## Reproducibility

- **Always bitwise:** within one build and version, results do not depend on the
  rank count, partition, thread count, `step_queue`, CUDA graphs or restarts. Sums
  that feed the solution are exact (fixed point, as in `ExactSums`) or in an order
  fixed by global ids, never floating-point atomics or reductions whose order depends
  on the ranks or the schedule, and the TENO setup gives the same tables on
  the host and the device (the stencil cache is portable). This is never traded
  for speed: it costs under 0.5% per step and 4% of the TENO fits
  ([measurements](docs/design/performance.md#16-cost-of-bitwise-reproducibility-429)),
  and it is what lets `mallard diff` check restarts and partitions with no
  tolerance.
- **Bitwise against `main` by default:** a change that is not meant to change the
  arithmetic (refactors, memory layout, scheduling, most performance work) shows
  restart files bitwise identical to `main` on the cases of
  [Verification](docs/design/performance.md#verification).
- **Last bits may move with a measured reason:** a change that reorders arithmetic
  for speed may change the last bits against `main` if the PR gives the speedup
  (performance suite or a real case, before and after), `mallard diff --tol` on the
  same cases showing round-off differences only, an unchanged verification manual
  (every study within its bounds), and a `changed` changelog fragment. The
  guarantees above still hold for the new code.

## Compatibility

Users keep their inputs, files, scripts, and results across releases: the
[compatibility promises](docs/guide/compatibility.md) say what each release keeps
(from 1.0, every 1.x keeps everything 1.0 had). A pull request that touches one of
these interfaces follows these rules:

- **Input keys and options** are renamed, moved, or removed only through a rule in
  `src/common/input_upgrade.cpp` (deprecated first, with `since` and `removed`; from
  1.0, `removed` is the next major release), a row of the table in
  [Inputs from older releases](docs/guide/input_files.md#inputs-from-older-releases),
  and a `deprecated` changelog fragment. New keys have defaults that keep what inputs
  without them did.
- **Commands and options** of `mallard` are renamed only with the old name kept as a
  deprecated alias ([command-line rules](docs/design/cli.md#rules)), and removed only
  once deprecated (from 1.0, only in a major release).
- **File formats** change only by a new format version, keeping the reader of every
  older one, with a fixture in `test/data/formats/` that a test reads
  ([Formats and compatibility](docs/guide/output.md#formats-and-compatibility)).
- **Results** that change beyond round-off, including through a changed default, need
  a `changed` fragment naming the cases and the size of the change, and how to get the
  old behavior back where possible. Widening a tolerance of
  `FormatCompatTest.RestartFilesOfPastReleasesStartARun` is such a change.
- **JSON outputs** gain members within their schema's version; a change that breaks a
  reader increments it.

`tools/dev/check_compat.py` (in `precheck.sh` and CI) fails a branch that drops an
input key, an accepted option, a command, or a command-line option without the
deprecation above, or a format fixture from the tests. A deliberate break (a major
release, or a key that never had an effect) needs a maintainer's `breaking` label,
which skips the check in CI, and the changelog entry that explains it.

## Pull requests and CI

- Branch from `main` (on a fork, or a branch if you have access) and open a pull
  request early as a draft if you want feedback. Keep each PR to one change.
- Fill in the PR template: what and why, the exact commands you ran to validate it
  and their results, and whether it touches device code.
- Pull requests are squash-merged: the PR title becomes the commit subject on
  `main`, so make it descriptive. Intermediate commits on the branch need not be
  tidy; push new commits rather than rewriting history once a review has started.
- Pull requests open at the same time edit the same docs, so write them to merge
  without conflicts:
    - in the README and the docs, one item per line (a bullet or a table row): a new
      item is a line of its own, not more text on another item's line;
    - where the order of a list carries no meaning (the README's command-line tools,
      the calls of `tools/docs/make_figures.py`), keep it alphabetical and add new
      items in their place, so that additions of different pull requests land on
      different lines;
    - in a merge, generated text is regenerated, not merged by hand: the "Used in"
      lines (`python tools/docs/used_in.py`), the feature matrix
      (`python tools/docs/feature_matrix.py`) and `docs/input-keys.json`
      (`python tools/dev/input_catalog.py build ...`).
- **Before asking for CI**, run `tools/dev/precheck.sh`: in a few seconds and without a
  build, it checks that the branch merges into `main` and runs CI's checks that need no
  build (spelling, docs, feature matrix, changelog) on the merge.
- **CI does not run on every push.** When a PR is ready to land, a maintainer (or
  you, with write access) runs `gh workflow run ci.yml --ref <branch>`. The run sets
  the commit status `CI` on the head commit: pending while it runs, then success or
  failure, and its *Details* link shows every job and its log. `main` requires a
  passing `CI` status on the PR's current head, so a new push needs a new run.
  CI builds with warnings as errors. A branch runs the gate: the full suite in 2D and 3D
  with OpenMP, MPI on 1 to 4 ranks and single precision, and GCC 16 and Clang 23, on
  x86-64. The MPI builds check the bounds of every Kokkos View access
  (`-DKokkos_ENABLE_DEBUG_BOUNDS_CHECK=ON`), so an index out of range aborts the test that
  reaches it, naming the View, even when only several ranks or a large mesh reach it; build
  the same way to reproduce such a failure. Each job also shows on the PR as its own status,
  `CI / <job>`; the longest suites are split across several jobs (`CI / mpi-3d-1of6`, ...) on one build
  (`CI / build-mpi-3d`), each running a share of the tests of about equal duration
  (`tools/dev/test_split.py`, from the durations of `main`'s newest passed run, or else
  `tools/dev/test_times.json`, which `test_split.py refresh` rewrites), and the suites without MPI run as several processes at once, so a test must
  not depend on another having run in the same process nor share a file path with another,
  and a test that reruns the test binary passes its own `--gtest_filter` (CI sets
  `GTEST_FILTER`) and unsets `GTEST_TOTAL_SHARDS` and `GTEST_SHARD_INDEX`.
  Documentation-only changes skip the build jobs (the run takes about a minute).
- **`main` runs everything nightly** when it has changed: every supported compiler
  on x86-64 and arm64, macOS, Spack on RHEL 8 and 9, every CUDA version, the tutorials and
  case templates, and the fuzzers, so a full run never holds the runners PRs need. Each
  merge runs the gate on `main` too, unless it lands a tree that already passed the gate in
  a batch (`tools/dev/main_covered.sh`). A failure opens an issue labeled `ci-main`, fixed
  before anything else lands; the next passing full run closes it. `-f full=true` runs all of it on a branch,
  for a change that targets one of those platforms.
- **Batches**: maintainers land several ready PRs on one run by merging their heads onto
  `main` in a `batch/*` branch and running the gate there; `batch.yml`, dispatched on
  `main` with that run and the heads, checks that the run passed and contains each head,
  then sets `CI` on them.
- **After resolving a merge conflict** on a PR whose CI already passed, rerun only
  what the resolution can affect: `gh workflow run ci.yml --ref <branch> -f
  only=openmp,mpi-3d` (backend names, `tutorials`, `device`, `spack`, `fuzz`, whatever their tier;
  any other name fails the run). The `CI` status records the subset. A resolution in build files,
  shared headers or anything the whole suite exercises needs the full run.
- **Only the tests a change can affect**: `-f gtest_filter=<pattern>` runs only those tests
  in the backend jobs (`-*` for none), which still build and run their other checks in full.
  Each night `main` maps every test to the files it depends on (`coverage.yml`,
  `tools/dev/test_coverage.py`), and each backend job uploads its results as JUnit XML
  (`junit-<job>`), so the tooling that dispatches CI can pick the filter.
- **Device builds**: CUDA, HIP (ROCm) and SYCL (oneAPI), 2D and 3D, compile only,
  run when a branch's changes touch device code: `tools/dev/device_changes.sh` decides (a
  changed `src/` file with Kokkos device constructs, or a Kokkos update). `main` also
  runs the CUDA builds on every push that runs the gate (on a branch, CUDA 13.5 on x86-64; on `main`, every
  CUDA version). `-f device=true` forces all three. Each CUDA build compiles its objects
  in three jobs (`CI / cuda-13.5-2d-1of3`, ...) and links them in `CI / cuda-13.5-2d`.
- **GPU CI.** Device code is also run on NVIDIA A100 GPUs by a maintainer-run GPU
  CI, outside GitHub Actions: CUDA 12 and 13 builds in 2D and 3D, the full test suite
  on the GPU (including the CUDA-graph path), the MPI tests on 2 ranks with NCCL's and MPI's
  halo exchanges, and the [performance suite](benchmarks/README.md) against per-hardware baselines. It
  posts the commit statuses `gpu/tests` and `gpu/perf` on the PR's head commit, so
  its results show on the PR next to `CI`. A PR that changes device code merges only
  with both passing. You do not need a GPU to contribute: say in the PR template
  whether device code changed, and a maintainer runs it. Performance claims need
  numbers from the performance suite or a real case, before and after.
- **GPU runtime checks**, run on demand when A100 time is available, with one command:
  `tools/dev/gpu_runtime_tests.sh [--full] BUILD` on a CUDA build. It runs the step graph and
  stream ordering tests, then NVIDIA's compute-sanitizer (`memcheck`, `racecheck`, `synccheck`)
  on a representative set of tests, on one GPU and on 2 ranks (`MPIEXEC=none` on one GPU).
  compute-sanitizer misreports kernels in step graphs
  ([#1076](https://github.com/MatthewBonanni/mallard/issues/1076)), so the sanitized tests run
  with `MALLARD_TEST_CUDA_GRAPHS=off`: every solver as with `[run] cuda_graphs = false`, and
  the assertions that steps were graphed are skipped. `racecheck` fails on hazards it rates as
  errors, not on its warnings, which Kokkos' reductions of large values raise. `memcheck` and
  `initcheck` skip the CUDA API errors that NCCL and Open MPI make and handle
  (`tools/dev/compute_sanitizer_suppressions.xml`), and `memcheck` reports explicit API errors
  only: the driver's log lines cannot be suppressed. `--full` adds
  `initcheck`, `memcheck` on the whole suite but the chemistry reactor tests (hours), and every MPI test on the ranks `MPIEXEC` starts (several nodes for NCCL
  across the network).
- Sanitizers (AddressSanitizer and UndefinedBehaviorSanitizer) run nightly on
  `main`.
- **Support matrix.** [Supported platforms](docs/guide/support.md) lists every CI job and
  what it builds and runs; a PR that adds, removes or renames a job updates it and the
  [supported-platforms table](docs/installation.md#supported-platforms) (CI checks both).
- **Support policy.** Mallard supports the two newest major releases of GCC and of
  Clang, the current Xcode, the two newest CUDA minor releases, and the latest ROCm and
  oneAPI, each tested in CI ([supported platforms](docs/installation.md#supported-platforms)).
  When GCC or LLVM releases a new major version, one PR adds it and drops the oldest:
  the CI jobs, the minimums in `CMakeLists.txt` and the Spack package's `conflicts`, and
  the docs, together. CUDA, ROCm and oneAPI releases move the device jobs the same way.

## Releasing

A maintainer releases version X.Y.Z in four steps:

1. A release PR folds the changelog fragments into `CHANGELOG.md`
   (`python3 tools/dev/changelog.py release X.Y.Z`) and bumps the version in
   `CMakeLists.txt` and `CITATION.cff`; it lands like any other PR. The version follows
   [semantic versioning](docs/guide/compatibility.md#versions): from 1.0, `release`
   refuses a patch release with `added` or `deprecated` entries and a minor one with
   `removed` entries.
2. `gh workflow run release.yml --ref main -f version=X.Y.Z` builds and smoke-tests the
   container images, the portable binaries and the Spack package from `main`, pushes
   the images, and only then creates the tag `vX.Y.Z` and a draft release holding the
   archives and `release-manifest.json`. A failed build leaves no tag: fix it on `main`
   and dispatch again.
3. `gh release edit vX.Y.Z --draft=false --notes-file notes.md` publishes the draft with
   the release notes (`python3 tools/dev/changelog.py notes X.Y.Z > notes.md`, then
   edited), which also publishes the website.
4. A PR adds the release's [format fixtures](test/data/formats/README.md)
   (`test/data/formats/generate.sh <build> vX.Y.Z`, from a build of the tag) and lists
   them in `test/format_compat_test.cpp`; from 1.0, the next release's precheck fails
   without them.

By contributing, you agree that your contributions are licensed under the
[Apache License, Version 2.0](LICENSE).
