# Command line

How the `mallard` command is laid out, and the rules every command follows. The
user-facing pages are in [Command line](../guide/cli.md).

## Layout

```text
Run       mallard -i input.toml [--restart latest] [--set k=v] | ctl | reactor | campaign plan|run|status|results|convergence
Set up    mallard new | input upgrade | input resolve | restart convert
Inspect   mallard check [input.toml] | info <file> | list fields|species|templates|keys | session | diff | table check
Mesh      mallard mesh convert | extrude
Post      mallard post extract|derive|average|convergence|render
Share     mallard pack
Maintain  mallard test | completion | version
```

| Command | Group | Status |
|---|---|---|
| `mallard -i input.toml`, `ctl`, `reactor` | Run | available |
| `--restart latest` | Run | available |
| `campaign plan\|run\|status\|results\|convergence` | Run | available; runs the Python driver `python -m mallard.campaign` ([design](campaigns.md)) |
| `new`, `input upgrade`, `input resolve` | Set up | available |
| `restart convert` | Set up | available; on the case setup of `check`, with the restart path's [gas conversion](../guide/flamelet.md#converting-between-finite-rate-and-fpv) |
| `check input.toml` | Inspect | available |
| `check --view DIR`, `info MESH --view DIR` (the case view) | Inspect | available: ParaView file and annotated images; particle injectors with them ([#759](https://github.com/MatthewBonanni/mallard/issues/759)) |
| `check` with no input (the environment) | Inspect | available |
| `info <file>`, `info <run-dir>` | Inspect | available; on the [output reader](output_reader.md) |
| `info <run-dir> --html` (the run report) | Inspect | planned ([#515](https://github.com/MatthewBonanni/mallard/issues/515)) |
| `list fields\|species\|templates\|keys` | Inspect | available (`new --list` is a deprecated alias of `list templates`) |
| `session` (JSON-RPC on stdio for programs) | Inspect | available: case check and key listings, the same handlers as their one-shots; run control, launch, views, cuts and picks planned ([design](session.md), [#1340](https://github.com/MatthewBonanni/mallard/issues/1340)) |
| `diff` | Inspect | available; on the [output reader](output_reader.md), `--remap` on the [remap](remap.md) |
| `table check` | Inspect | available; on the flamelet table reader (`Table::read`) |
| `mesh convert` | Mesh | available |
| `mesh extrude` | Mesh | planned |
| `post extract` | Post | available; on the [output reader](output_reader.md#mallard-post-extract) |
| `post derive` | Post | available; on `post extract`'s case setup, with the in-run [derived fields](../guide/output.md#derived-fields) |
| `post average` | Post | available; on `post extract`'s case setup, with the in-run [statistics](../guide/statistics.md#averages-of-saved-snapshots-mallard-post-average) |
| `post flame` | Post | available; on `post extract`'s case setup, with the run's production rates through [statistics](../guide/statistics.md); flame surface area and wrinkling with `--surface`; local displacement and consumption speeds on it planned ([#942](https://github.com/MatthewBonanni/mallard/issues/942)) |
| `post convergence` | Post | available (scalars and `--exact` norms); norms against the finest run planned |
| `post signal` | Post | available; on the output reader's CSV tables, with the probes' [time spectra](../guide/probes.md#time-spectra) and [`[statistics.convergence]`](../guide/statistics.md#convergence-statisticsconvergence) |
| `post render` | Post | planned ([#516](https://github.com/MatthewBonanni/mallard/issues/516)) |
| `pack`, `pack --verify` | Share | available; on the run record (the files a run read, the output records) |
| `test`, `completion`, `version` (`--version`) | Maintain | available |

## Rules

- **Frequent actions are top-level verbs** (`check`, `new`, `ctl`); **families
  are noun groups** (`mesh`, `input`, `post`) whose verbs follow the noun:
  `mallard mesh convert`, `mallard post extract`. `mallard <family> --help`
  lists a family's commands.
- **One home per concept.** Mesh-quality and stencil fields come from
  `--mesh-fields`, not a command of their own; there is one field registry;
  regions describe all geometry; catalogs (fields, species, templates, keys)
  are under `mallard list`.
- **Renaming a released command keeps the old name** as a deprecated alias
  for at least one minor release, which runs the command with a notice naming
  the new one. A command renamed before any release shipped it needs none.
- **One table.** Every command is a row of the command table
  (`cli::commands()` in `src/commands.cpp`): its group, one-line summary,
  synopsis, description, options, arguments, examples, exit status, how the
  front end finds its dimension, and the function that runs it. The parser,
  the dispatcher, every help page, the top-level page (grouped as above), the
  user docs and shell completion are made from it, so a command or option
  cannot exist without its help.
- **Help pages.** Each has a synopsis, a description, every option with its
  argument and default, examples, the exit status and a link to its section of
  the [Command line](../guide/cli.md) page. `-h` or `--help` anywhere in a
  command's arguments prints its page with exit status 0. Versions in help
  text are the build's (`{version}` in the table).
- **Usage errors** (an unknown option or command, a missing argument) print
  one line, `mallard <cmd>: <what> (see mallard <cmd> --help)`, with exit
  status 2. Other failures exit with 1; a run stopped on request with 3.
- **Placeholders say what completes them.** `mallard completion` reads an
  option's value and a command's arguments by their spelling: lowercase
  alternatives (`2|3`, `FILE|latest`, `status|checkpoint|stop|set`) are words
  to offer; `FILE` and `INPUT` are files (`*.toml` for `-i`, `*.restart` for
  `--restart`), `NAME.ext` files of that extension, `DIR`, `RUN_DIR` and
  `DIRECTORY` directories, `TEMPLATE` the templates `mallard new` lists,
  `SECTION` the sections and keys of the key catalog (or an input file), and
  the value of `--fields` the output fields of the field catalog, item by item
  of the comma-separated list; anything else (`N`, `KEY=VALUE`) completes
  nothing. A pass-through row offers the options its help names
  (`--kokkos-num-threads=8`). So a command added to the table completes with
  no change to the scripts.
- **Pass-through options** are rows whose name ends in `*`: `--kokkos-*` for
  every command that starts Kokkos, `--gtest_*` for `mallard test`.
- **Tests** (`test/cli_test.cpp`) run every command's `--help` and fail if a
  command lacks a summary, a group or a page, or if its page misses an option
  the parser accepts; check that `docs/guide/cli.md` shows every page as
  it is (`python tools/docs/cli.py --mallard build/src/mallard` regenerates
  it); and check that each shell's completion has every command and option,
  that bash completes them, their values and the key and field catalogs as
  `mallard list keys` and `mallard list fields` print them, and that the zsh
  and fish scripts parse (where those shells are installed).

## Adding a command

1. A row in `src/commands.cpp` with every field, in its group of the layout
   above; a `Family` row for a new noun. Spell its placeholders so they
   complete (see the rules above).
2. Its run function takes the parsed `cli::Args`; it reports misuse the parser
   cannot see with `cli::usage_error`.
3. `python tools/docs/cli.py --mallard build/src/mallard` adds its page to
   the user docs; move its row in the table above from planned to available.
