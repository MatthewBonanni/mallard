# Compatibility

Why the [compatibility promises](../guide/compatibility.md) are what they are,
and what checks each one. Issue
[#488](https://github.com/MatthewBonanni/mallard/issues/488).

- [Principles](#principles)
- [Choices](#choices)
- [What enforces each promise](#what-enforces-each-promise)
- [What is left to the release](#what-is-left-to-the-release)

## Principles

- **A promise without a check is a hope.** Each promise names the test or
  check that turns red when a change breaks it, run where the change is made
  (a pull request), not where a user finds it.
- **The interfaces are the ones users touch:** input files, the files a run
  writes, the command line and its JSON, the APIs, and results. Internals
  (`src/`, log text, the TENO cache) stay free to change.
- **Deprecate, then remove.** Since 0.9.0 a renamed key is read with a warning
  for at least one minor release. From 1.0 the warning lasts until the next
  major release, so an input written for 1.0 needs no edit before 2.0, and
  `mallard input upgrade` is the one migration path.
- **Backward, not forward.** A release reads what older releases wrote and
  rejects newer files and unknown keys clearly. Forward compatibility (1.2
  reading 1.3's files or keys) would mean writing old versions or ignoring
  unknown keys, which would give up the unused-key errors that catch typos.

## Choices

- **Results agree to round-off across releases, not bitwise.** Bitwise
  reproducibility within a build is a property of the code that costs under
  0.5% per step ([measurements](performance.md#16-cost-of-bitwise-reproducibility-429));
  across releases it would forbid every reordering of arithmetic for speed,
  which [CONTRIBUTING](../../CONTRIBUTING.md#reproducibility) allows with a
  measured reason. A stated numeric tolerance for every case is not meaningful
  either: chaotic flows (turbulence, detonations) amplify round-off to order
  one over a long run. So the promise is round-off on short runs, checked on
  fixed cases, and every larger change is written down.
- **Changed defaults count as result changes.** An input that leaves a key out
  gets its default, so a new default changes its results; it needs the same
  **Changed** entry as a scheme fix, with the value that restores the old
  behavior.
- **Patch releases only fix.** Additions and deprecations go in minor releases,
  so a patch can be applied without reading anything but **Fixed**.
- **Bugs users relied on are not promises.** A key that setup read and never
  used, or a value accepted and then ignored, may become an error in any
  release, under **Fixed**. Keeping such inputs running would keep the bug.
- **JSON grows within a version.** Every machine-readable output already
  carries a schema and an integer version that only a breaking change
  increments ([session design](session.md#schemas-versions-and-compatibility));
  1.x adds no new mechanism.

## What enforces each promise

| Promise | Check | Where |
|---|---|---|
| A key or option is not dropped without a deprecation rule | `tools/dev/check_compat.py`: a key of the merge base's key catalog (`docs/input-keys/`) missing from the branch's, or an accepted value missing from a key's `values`, needs a rule in `src/common/input_upgrade.cpp` | `tools/dev/precheck.sh`, the first job of `ci.yml` |
| A deprecated key is read until it is removed, and removed only after a minor release (0.x) or in the next major release (1.x) | `InputUpgradeTest.KeysAreDeprecatedBeforeRemovalAndFrom10RemovedOnlyInTheNextMajorRelease` | test suite |
| Inputs of every release upgrade cleanly | `tools/dev/check_upgrade_input.py`, on every release tag | `ci.yml`, OpenMP job |
| A command or option is not dropped unless it was deprecated, and from 1.0 only in a major release | `tools/dev/check_compat.py`, on `docs/guide/cli.md`, which `CliTest.UserDocsShowEveryHelpPage` keeps equal to the help pages | precheck, `ci.yml`, test suite |
| Files of past releases are read | `FormatCompatTest`, `OutputReaderTest`: the fixture sets of `test/data/formats/` | test suite |
| Each fixture set is read, and every 1.x minor release has one | `tools/dev/check_compat.py` | precheck, `ci.yml` |
| Newer files are rejected clearly | `FormatCompatTest.*OfANewerFormatAreRejectedClearly` | test suite |
| Results agree to round-off with past releases | `FormatCompatTest.RestartFilesOfPastReleasesStartARun`: two steps from each release's restart file match this build's to 1e-10, or to a tolerance a comment explains | test suite |
| Results within a build are bitwise | the rank, restart, and step-graph tests ([Reproducibility](../../CONTRIBUTING.md#reproducibility)) | test suite |
| The version number fits the changes | `tools/dev/changelog.py release`: from 1.0, refuses a patch release with **Added** or **Deprecated** entries and a non-major release with **Removed** ones | the release pull request |

`check_compat.py` compares with the merge base, so changes landing on `main`
meanwhile do not count against a branch. A deliberate break (a major release,
or a key that never had an effect) lands with the pull request labeled
`breaking`, which skips it in CI; `PRECHECK_SKIP_COMPAT=1` skips it locally.

The key catalog is what setup reads from the examples, the tutorials, and
`tools/dev/catalog_inputs/`, so a key leaves it only when no input sets it up.
The tutorials job checks that the catalog is current (`input_catalog.py build
--check`); a key that disappears because its last example went away is kept by
an input in `tools/dev/catalog_inputs/`.

## What is left to the release

- **At 1.0:** the CMake package's version file accepts the same major version
  (`SameMajorVersion`, today `SameMinorVersion`), and the library gets its
  SONAME ([C++ API design](cpp_api.md#abi-and-stability-policy)).
- **At each release:** add its format fixture set (`test/data/formats/generate.sh`)
  and list it in `FormatCompatTest`; `check_compat.py` fails the next release
  without it, from 1.0.
