# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this project is

**kaval** is a Python CLI tool for orchestrating computational experiments across HPC environments. It reads YAML experiment suite files, expands parameter combinations (cartesian product), and submits jobs to SLURM clusters or runs them locally.

## Setup

```bash
uv sync               # install pyyaml dependency into .venv
```

## Running experiments

```bash
uv run python3 run-experiments.py <suite-name> --machine <target> [options]
```

Key flags:
- `--machine`: `shared` | `horeka` | `horeka2` | `supermuc` | `lichtenberg` | `generic-job-file`
- `--search-dirs`: directories to search for `.suite.yaml` files
- `--cores` / `--min-cores` / `--max-cores`: core count control; special tokens: `pow2` (1,2,4,…), `sqr` (1,4,9,16,…), `sqr-pow2` (powers of two that are also squares: 1,4,16,64,…), `node-size-pow2` (tpn,2×tpn,…), or `node-size-pow2-sqr` (the largest square ≤ each of those, e.g. 36, 81, 169, … for tpn 48; on ceil(square / tpn) nodes, which can be one node less, e.g. 6084 on 127 of 6144's 128). Both need tasks per node: the suite's, `--tasks-per-node`, or the machine's default. The same tokens and `min_cores`/`max_cores` bounds may be set in the suite YAML (`ncores`, `min_cores`, `max_cores`); CLI flags override the suite values (defaults: min 1, max 8000).
- `--fresh`: wipe experiment directory before running
- `--test`: use test partition on SLURM clusters
- `--no-job-grouping`: SLURM machine types only. By default, every config/seed/thread-count combination for a given input and core count is packed into one sbatch job file as multiple sequential `mpiexec` invocations. This flag disables that grouping, producing one job file per `mpiexec` invocation instead (job/log/error-log file names and the SLURM time limit become per-invocation rather than aggregated).
- `--pack-jobs`: SLURM machine types only; excludes `--no-job-grouping`. Packs the runs of *all* suites given on the command line into as few job files as possible, to stay under a cluster's job-count limit: runs are grouped by node count (and queue/islands/tasks-per-node) regardless of suite or input — e.g. a 729-rank run lands in the 16-node job — and each group is split greedily in order once `--max-job-time` (sum of per-run time limits; unbounded if omitted) would be exceeded. Each run keeps its own suite's output path and `config.json`; only the job files and job logs go to `<experiment-data-dir>/<pack-name>/{jobfiles,output}` (`--pack-name`, default `packed`, gets `--prefix`/`--suffix` and the date suffix; `--job-output-dir` and `--fresh` apply to it too). Job files are named `<pack-name>-n<nodes>-<k>`. Implemented by `pack_jobs()` on top of `SBatchRunner.collect_jobs()`, which `execute()` also uses.
- `input_settings` (suite top level): `{<substring>: {time_limit, job_time_limit, min_cores, max_cores}}`. Each key selects the inputs whose name or short name contains it (case-insensitive, like `--input-filter`; beware that long names contain their parameters, e.g. `rmat` matches `input_format`), so one suite can give each input of a shared instance set its own limits and core range without copying its definitions. Limits override the instance set's and may be core-count maps. `min_cores`/`max_cores` skip the input's runs outside the range (e.g. a graph that does not fit in memory on few nodes), on top of the global `--min-cores`/`--max-cores`. An input matched by two keys is an error, an unused key a warning. Implemented by `apply_input_settings()` in `expcore.py` and `ExperimentSuite.input_allows_cores()`
- `time_limit` / `job_time_limit` values (suite top level, per input, or through an import's `with:`) may be one limit or a map from core count to limit, e.g. `time_limit: {48: 30m, 384: 10m, 3072: 5m}`: a step function, each limit applies from its core count up to the next key, below the smallest key the smallest key's limit. For strong scaling, where one input's run time falls with the core count. Implemented by `parse_time_limit_spec()`/`resolve_time_limit()` in `expcore.py`; the getters `get_input_time_limit(name, cores)` / `get_input_job_time_limit(name, cores)` resolve it per job
- `job_time_limit` (suite top level, or per `graphs`/`inputs` entry, where it can also come through an import's `with:`): caps the SLURM time limit of an (input, ncores) job, which is otherwise the sum of its runs' `time_limit`s. Per-run timeouts are unchanged, and it never raises a job's limit. In `--pack-jobs`, each input's share of a packed job is capped the same way, before `--max-job-time` splits. Implemented by `job_seconds()` in `runners.py`.
- `--machine horeka2`: defaults to `command-templates/horeka2-OpenMPI.txt` (OpenMPI 5), one template for threaded and unthreaded runs, since a job groups all `threads_per_rank` values: `OMP_NUM_THREADS=<threads_per_rank> OMP_PLACES=cores OMP_PROC_BIND=close`, then `mpirun -n <mpi_ranks> --map-by ppr:<ranks_per_node>:node:PE=<threads_per_rank> --bind-to core`, so each rank owns `threads_per_rank` cores and nodes fill in order. `sbatch-templates/horeka2.txt` deliberately omits `--ntasks`, so every node gets `ntasks_per_node` slots even for partial runs: with `--ntasks=<cores>` Slurm spreads a partial job evenly (288 tasks on 2 nodes = 144 slots each), PRRTE then rejects a ppr above a node's slot count, and `:OVERSUBSCRIBE` would make the overfull node's ranks yield when idle (measured on horeka2). It also exports `SLURM_EXPORT_ENV=ALL`, because `--export=NONE` otherwise makes mpirun's srun-launched daemons start without modules on other nodes.
- `threads_option_name` (suite top level, optional): name of a binary option that receives each run's `threads_per_rank` (e.g. `threads` -> `--threads "4"`), for binaries that take their thread count on the command line instead of from `OMP_NUM_THREADS`. Added in `BaseRunner.make_cmd_for_config()`; a config that sets the same key raises a `ValueError`. Rank binding stays the command template's job (e.g. OpenMPI `--map-by ...:PE=<threads_per_rank> --bind-to core` gives each rank a mask of `threads_per_rank` cores), and threads of any library inherit that mask.
- `--input-filter`: only generate jobs for inputs whose `.name`/`.short_name` (or, for bare file-path inputs, the string itself) contains one of the given substrings (case-insensitive, OR'd across multiple values)
- `--config-index`: only generate jobs for configs at these 0-based indices, matching the `idx` field written to the suite's `config.json`
- `--config-filter`: only generate jobs for configs matching all given `key=value` pairs (e.g. `--config-filter variant=bfs1`); values are compared as strings. Combines with `--config-index` (both must pass)
- `--runs-file FILE`: only generate the runs listed in FILE, one job name per line as kaval writes it into job files and logs (`<suite>-in<i>_<input>-r<ranks>-t<threads>-c<config>-s<seed>`), optionally followed by a per-run time limit (`parse_time_limit` formats; overrides `-t` and the suite's `time_limit`). For reruns of single (input, cores, config) points that the cross-product filters above cannot pick out. Each run uses the core count in its name (`--cores`/`--min-cores`/`--max-cores` ignored); the other filters still apply. The suite part may be the suite's own name or its `--name`/`--prefix`/`--suffix` name; names of suites not on the command line are ignored, listed runs a suite does not generate are reported on stderr. Works with `--pack-jobs` (packed job limit = sum of the runs' limits). Implemented by `parse_runs_file()`/`runs_of_suite()` in `runners.py`, applied in `SBatchRunner.collect_jobs()` and `SharedMemoryRunner.execute()`

No automated test suite exists. Use the example suite to verify behavior. `examples/test-app` is a stand-in bash "binary" (echoes its args and writes a minimal JSON result); point `BUILD_DIR` at its parent so the suite's `executable: test-app` resolves:
```bash
BUILD_DIR=examples uv run python3 run-experiments.py test --machine shared --search-dirs examples/suites --output-dir /tmp/kaval_test
```

## Architecture

### Entry point
`run-experiments.py` — parses CLI args, resolves suite files, instantiates the right runner, and drives execution.

### Core modules

**`expcore.py`** — experiment model:
- `ExperimentSuite` — loads and validates a `.suite.yaml` file
- `KaGenGraph`, `GenericInstance` — input abstractions (KaGen-generated/file-based, or a generic pass-through of arbitrary CLI params for any other binary, e.g. a string generator)
- `CLIArgumentType` — enum controlling how arguments are passed to the binary (`FLAGS`, `POSITIONAL`, `POSITIONAL_LIST`, `FLAG_LIST`)
- Parameter expansion: YAML config lists are exploded into individual runs via cartesian product

**`runners.py`** — execution backends:
- `BaseRunner` — shared logic (directory management, command building, deduplication via JSON state files)
- `SharedMemoryRunner` — executes directly via subprocess on the local machine
- `SBatchRunner` (abstract) → `SuperMUCRunner`, `HorekaRunner`, `GenericDistributedMemoryRunner` — generate and submit SLURM job scripts; each specialization knows its cluster's node size and scheduler quirks
- `get_runner()` — factory that selects the backend from `--machine`

**`slugify.py`** — converts arbitrary strings to filesystem-safe slugs used in output directory naming.

### Templates
- `command-templates/` — shell snippets for how the binary is invoked (MPI flavors, binding strategies)
- `sbatch-templates/` — SLURM job script skeletons per cluster

### Suite YAML format
See `examples/suites/test.suite.yaml` for a working example. Top-level keys include `executable`, `cores`, `seeds`, `graphs` (or `inputs` — an alias; kaval is used for non-graph experiments too, e.g. string sorting, where `inputs` reads more naturally), and `configurations`. Configurations support weak-scaling via `weak_scaling_graphs`.

Each `graphs`/`inputs` entry picks a generator via `generator: kagen | generic`. `generic` (`dummy` also still accepted, as a legacy alias) passes its remaining keys straight through as CLI params to `executable` — the mechanism for any generator that isn't KaGen (e.g. a colleague's string generator), not a placeholder despite the old name. See `examples/suites/generic-input.suite.yaml` for the `inputs:`/`generic` spelling.

A `generic` entry's `.short_name` (used for job/output naming, see below) is normally its full `.name` — the required `name:` plus every other key/value exploded and slugified, which gets unwieldy once a generator takes many params. Set `short_name:` to override it with a fixed, readable string instead; `.name` (the dedup/time-limit key) is untouched, and uniqueness across exploded param combinations still comes from the `in{N}_` input-index prefix in job/output names, not from `short_name` itself, so reusing one `short_name` across several exploded variants of the same entry is safe.

**Environment variables in `generic` params** — values are passed to the binary in double quotes, so by default `$VAR`/`${VAR}` is expanded by the shell at run time (on the compute node for SLURM jobs). That is what runtime-only variables like `$TMPDIR` or `$SLURM_JOB_ID` need, but an unset variable silently becomes an empty string. List params in `expand_env:` (e.g. `expand_env: [input-dir]`) to expand them when the suite loads instead, through the same `expand_env_vars_or_raise` as `root`: an unset variable makes the suite unavailable rather than reaching a job script. `.name`/`.short_name` are built from the unexpanded values, so names stay the same across machines; only `GenericInstance.args()` sees the expanded ones (`cli_params`). `expand_env` is popped before `explode()` (its list names params, it is not a sweep), naming a param the entry doesn't have raises a `ValueError`, and it is rejected on `kagen` entries, which use `root`. In YAML flow lists, quote such values (`["${DATA}/a", "${DATA}/b"]`). See `examples/suites/generic-expand-env.suite.yaml`.

### Reusable instance sets
To avoid repeating the same inputs across suites, define them once in a `*.instances.yaml` file (auto-discovered in `--search-dirs`, alongside `.suite.yaml` files). Each such file has a top-level `name` and a `graphs`/`inputs` list in the same format as a suite's. A suite pulls a set in via an `import` entry in its own `graphs`/`inputs` list, and can mix imported sets with inline graphs:

```yaml
# common.instances.yaml
name: common-graphs
graphs:
  - generator: kagen
    type: rgg2d
    N: [20, 22]
```
```yaml
# my.suite.yaml
graphs:
  - import: common-graphs   # splices in every graph from the set
  - generator: kagen        # inline graphs may be mixed in
    type: rgg2d
    N: 24
```

Imports are transitive: an instance set may itself `import` another set, resolved recursively. Unknown or circular imports raise a `ValueError`.

**Modifying an imported set (`with:`)** — an import entry may carry a `with:` mapping whose keys are merged into every resolved graph before it is built, so a set can be reused with a tweak instead of being duplicated. Keys override existing ones; values may be lists to explode; the modification applies through transitive imports, and on conflict the use-site (outer) `with:` wins:

```yaml
# reuse a whole set but permute every graph
graphs:
  - import: synthetic-large
    with:
      permute: True        # merged into each graph as a KaGen flag
```

A `with:` on a bare-string file input can't be applied — it is logged and the input passes through unmodified.

**Deduplication** — after all imports and modifications resolve, the input list is de-duplicated by graph name (first occurrence kept, order preserved), so diamond imports (two sets importing a common set) or an inline graph that duplicates an imported one don't produce repeated runs. Dropped names are logged.

**File-graph registry (`graph_name` / `root`)** — real, on-disk graphs (parhip/metis/etc.) need no dedicated abstraction: they're ordinary `generator: kagen, type: file` (or `type: partitioned_file`) entries, so the import/`with:`/dedup pipeline above applies to them unchanged. `KaGenGraph` accepts two extra sugar params for this case:

- `graph_name` — a friendly handle used as the file-identifying part of both `.name` (the dedup/time-limit key) and `.short_name` (output-directory naming), instead of the raw `filename`. Without it, every `type: file` graph's `short_name` collapses to the literal string `file`, colliding across any suite with multiple real-world graphs.
- `root` — an optional directory prefix. When `filename` is relative, it's joined onto `root` when the command is built, not when the YAML is parsed — so `root` remains a normal, overridable param through `with:`. `root` also expands `$VAR`/`${VAR}` references, so a checked-in registry works unmodified across clusters that each set the referenced variable (e.g. `GRAPH_ROOT`) via their existing environment setup, mirroring how `BUILD_DIR` locates the executable per-machine. An unset variable never ends up as a literal `$GRAPH_ROOT` in a generated sbatch script: `expand_env_vars_or_raise` raises `UnresolvedEnvVarError`, and `load_suites()` (run-experiments.py) records such a suite as unavailable instead of aborting. Other suites in the search dirs still load (e.g. a generated-graph suite on a cluster without the graph root); `--list` shows the unavailable ones with the reason, running all suites skips them with a note on stderr, and naming one explicitly exits with the error.

A `*.instances.yaml` file may also set a top-level `root:`, applied as a default to every `generator: kagen` entry in that file that has a `filename` and doesn't already set its own `root` — so a registry of many file-based graphs doesn't need `root` repeated on each one. It's skipped for `import` entries and non-file graphs mixed into the same file, so those never inherit a root/env-var requirement they don't need; an entry's own `root`, or a `with: {root: ...}` override at the import site, still wins over the file-level default. Implemented in `expcore.apply_default_root()`, applied in `load_instance_sets()`.

```yaml
# real-world.instances.yaml
name: real-world-graphs
root: ${GRAPH_ROOT}   # default for every graph below that doesn't set its own root
graphs:
  - generator: kagen
    type: file
    graph_name: example-graph
    filename: example-graph.graph
```
```yaml
# my.suite.yaml
graphs:
  - import: real-world-graphs
    with:
      root: /scratch/other-graphs   # override for one run, beats the file-level default
```

See `examples/suites/common.instances.yaml`, `examples/suites/real-world.instances.yaml`, and `examples/suites/import.suite.yaml`. Parsing lives in `expcore.load_instance_sets()` (discovery) and `expcore.parse_graph_list()` (expansion, incl. imports and `with:` overrides); dedup is `expcore.dedup_inputs()`, applied in `load_suite_from_yaml()`.
