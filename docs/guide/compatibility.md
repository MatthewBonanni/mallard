# Compatibility

What a new Mallard release keeps working: your input files, the files a run
wrote, the commands and scripts that call `mallard`, and the results. From 1.0,
every 1.x release keeps all of them; the [changelog](../../CHANGELOG.md) lists
everything a release changes, under **Changed**, **Deprecated** and **Removed**.
[Design notes](../design/compatibility.md)

- [Versions](#versions)
- [What 1.x keeps](#what-1x-keeps)
- [Inputs](#inputs)
- [Files](#files)
- [Command line and programs](#command-line-and-programs)
- [Results](#results)
- [What is not covered](#what-is-not-covered)
- [Upgrading](#upgrading)
- [Before 1.0](#before-10)

## Versions

Mallard follows [semantic versioning](https://semver.org/): version X.Y.Z is
major X, minor Y and patch Z. `mallard version` prints it.

| Release | What it may do | Example |
|---|---|---|
| Patch (1.2.3 to 1.2.4) | Fix bugs. No new keys, options or commands, and no deprecations | A crash or a wrong value fixed |
| Minor (1.2 to 1.3) | Add features; deprecate keys, options and commands, which keep working | A new boundary type; a key renamed, the old name read with a warning |
| Major (1.x to 2.0) | Remove what a 1.x release deprecated, and nothing that was not deprecated first | A deprecated key rejected, with the command that rewrites it |

A major release is announced in the changelog of the 1.x releases before it:
every **Deprecated** entry names the release that removes it.

## What 1.x keeps

| Interface | The promise, from 1.0 to every later 1.x |
|---|---|
| [Inputs](#inputs) | An input file that runs on 1.0 runs on every 1.x. A renamed or moved key keeps working with a warning until 2.0 |
| [Files](#files) | Restart files, meshes, outputs, and flamelet tables written by any 1.x are read by every later 1.x |
| [Command line](#command-line-and-programs) | Every `mallard` command and option, its exit statuses, and its `--format json` output keep working. A renamed command or option keeps its old name as a deprecated alias until 2.0 |
| [Programs](#command-line-and-programs) | The JSON interfaces (`schema`, `version`), the [C++ API](cpp_api.md#compatibility), and the [Python package](python.md) gain members and functions; nothing a 1.0 program uses goes away before 2.0 |
| [Results](#results) | The same input, on a build of the same configuration, gives the same results to round-off; a release that changes results says so under **Changed**, with the size of the change |

## Inputs

An input file that runs on 1.0 runs on every 1.x, with the same meaning:

- **Renamed, moved, or replaced keys and options** keep working until 2.0:
  the run reads them and prints a `W-KEY-DEPRECATED` warning naming the line,
  the new key and the release that removes the old one. `mallard check` lists
  them, and `mallard input upgrade` rewrites them, keeping your comments and
  layout ([Inputs from older releases](input_files.md#inputs-from-older-releases)).
- **New keys** have defaults that keep what an input without them did.
- **A changed default** changes the results of inputs that leave the key out,
  so a minor release changes one only to fix a wrong result, under **Changed**
  with the key and the value that restores the old behavior.
- **Unknown and unused keys stay errors**, so an input that uses a key added
  in 1.3 is rejected by 1.2, with the key named. Inputs move forward, not
  back.

At 2.0, `mallard input upgrade` brings any 1.x input up to date; run it before
you upgrade, or after, on the error's advice.

## Files

Every file Mallard writes carries a format version
([Formats and compatibility](output.md#formats-and-compatibility) lists them
all):

- **Every later 1.x reads them.** A 1.x release reads the restart files,
  HDF5 meshes, snapshots, probe files, run records, and flamelet tables (version
  1, [table format](../design/table_format.md)) of every earlier 1.x release, and
  the 0.x files that 1.0 reads: every restart file since 0.1 and every HDF5 mesh
  since 0.3. A restart file continues a run on a build of the same dimension and
  precision; `mallard info FILE.restart` says whether it does, and if not, why.
- **Older releases do not read newer files.** A release writes the newest
  version of each format, and a file of a version newer than the reading
  release's is rejected with a message that names both. It is never misread.
- **Outputs gain content within a version.** A new array, attribute, or JSON
  member keeps the version; a change in the meaning or layout of what is
  there gets a new version, and the readers of the older ones stay.
- The TENO cache (`cache_file`) is not a file format: a release rebuilds it
  when it does not match.

## Command line and programs

- **Commands and options** of the [command line](cli.md) keep their names,
  meaning and exit statuses (0 success, 1 failure, 2 usage error, 3 stopped on
  request). A renamed command or option keeps the old name until 2.0, which runs
  it with a `W-OPTION-DEPRECATED` notice naming the new one.
- **JSON output.** Each `--format json` output, the run log, the run and
  snapshot blocks, and the session protocol carry a `schema` and an integer
  `version` ([interfaces](cli.md)). A 1.x release adds members, records, and
  methods within a version and ignores none a 1.0 reader relies on; read
  members you know and ignore the rest.
- **Diagnostic codes** (`E-KEY-UNUSED`, `W-KEY-DEPRECATED`, ...) keep their
  meaning and are never reused; the text of messages may change.
- **The C++ API** (`include/mallard/`) and the **Python package** take
  additions only within a major version ([C++ API](cpp_api.md#compatibility),
  [Python package](python.md)).

## Results

- **Within a build, results are bitwise reproducible:** the same input gives the
  same bits on any number of ranks, threads, or partitions, with or without
  CUDA graphs, and across restarts
  ([Reproducibility](../../CONTRIBUTING.md#reproducibility)).
- **Across releases, results agree to round-off, not bitwise.** A release may
  reorder arithmetic for speed, which moves the last bits; `mallard diff --tol`
  compares two runs.
- **A change beyond round-off is listed.** A fix to a scheme, a model, or a
  default that changes results is a **Changed** entry of the changelog that
  names what changes, on which cases, by how much, and how to get the old
  behavior back where that is possible. A patch release changes results only
  to fix a bug.

## What is not covered

- The text of logs, reports, warnings, and help pages (the codes and the JSON
  are covered).
- Performance and memory use, which releases improve; the
  [performance suite](../../benchmarks/README.md) tracks them.
- Bitwise results across releases, compilers, backends, or precisions.
- Inputs that relied on a bug, such as a key that a setup read but never used:
  a release that fixes it may reject them, under **Fixed**.
- `src/` and its headers, the build's CMake internals, and the TENO cache.
- Files written by a newer release than the one reading them.

## Upgrading

```sh
mallard input upgrade --check input.toml      # exit status 1: keys to update
mallard input upgrade input.toml > new.toml   # the changes on stderr
mallard info solut/case_000100.restart        # continuable by this build?
```

Read the release's **Changed** and **Deprecated** entries for the features
your case uses, then rerun.

## Before 1.0

Until 1.0, a minor release (0.11 to 0.12) may change inputs, files, the command
line, and results, and lists each change under **Changed** with what to do.
Some promises already hold: renamed keys are deprecated for at least one minor
release before removal (since 0.9.0), every restart file since 0.1 and every
HDF5 mesh since 0.3 is read, and results are bitwise reproducible within a build.
