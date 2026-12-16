#!/bin/env python

# MIT License
#
# Copyright (c) 2020-2024 Tim Niklas Uhl
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

from runners import *
import expcore
from expcore import parse_time_limit
import argparse, os, sys
import yaml
from pathlib import Path


def _suite_name(path):
    """The suite's name from its YAML (as load_suite_from_yaml reads it), else the file name."""
    try:
        with open(path) as f:
            name = (yaml.safe_load(f) or {}).get("name")
    except Exception:
        name = None
    return name or os.path.basename(path).removesuffix(".suite.yaml")


def load_suites(suite_files, search_paths):
    """Load the suites; returns (suites, unavailable). A suite whose inputs reference an unset environment variable
    (e.g. the root of a file-based instance set on another machine) is not an error while loading: it lands in
    `unavailable` (name -> message), and only using it fails."""
    instance_sets = expcore.load_instance_sets(search_paths)
    suites = {}
    unavailable = {}

    def load(path):
        try:
            suite = expcore.load_suite_from_yaml(path, instance_sets)
        except expcore.UnresolvedEnvVarError as e:
            unavailable[_suite_name(path)] = str(e)
            return
        suites[suite.name] = suite

    for path in suite_files:
        load(path)
    for path in search_paths:
        if not path:
            continue
        for file in os.listdir(path):
            if file.endswith(".suite.yaml"):
                load(os.path.join(path, file))
    return suites, unavailable


def main():
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    parser.add_argument(
        "suite",
        nargs="*",
        help="Name(s) of the experiment suite for which job files will be generated.",
    )

    default_search_dirs = os.environ.get(
        "SUITE_SEARCH_PATH", default=os.getcwd()
    ).split(":")
    default_search_dirs.append(os.path.dirname(__file__))
    parser.add_argument("--search-dirs", nargs="*", default=default_search_dirs)
    parser.add_argument("--suite-files", nargs="*", default=[])

    parser.add_argument("--output-dir")
    default_experiment_data_dir = os.environ.get(
        "EXPERIMENT_DATA_DIR", Path(os.getcwd()) / "experiment_data"
    )
    parser.add_argument(
        "--experiment-data-dir",
        default=default_experiment_data_dir,
        help="Directory in which all relevant generated data (jobfiles and outputs) are stored.",
    )
    parser.add_argument(
        "--sbatch-template",
        help="The path to the sbatch template to be used. The template likely needs to be adapted for each execution platform.",
    )
    parser.add_argument(
        "--command-template",
        help="The path to the command template to be used. The template likely needs to be adapted for each mpi implementation/single-threaded vs. multithreaded execution.",
    )
    parser.add_argument(
        "--module-config",
        help="Name of module config which should be loaded before the job is executed using module load <config>.",
    )
    parser.add_argument(
        "--module-restore-cmd",
        default="module restore",
        help="Provide a command to restore the module config.",
    )

    parser.add_argument("--list", action="store_true")

    parser.add_argument("--job-output-dir")

    default_machine_type = os.environ.get("MACHINE", "generic-job-file")
    parser.add_argument(
        "--machine",
        choices=["shared", "horeka", "horeka2", "supermuc", "lichtenberg", "generic-job-file"],
        default=default_machine_type,
    )
    parser.add_argument(
        "--tasks-per-node", default=os.environ.get("TASKS_PER_NODE", None), type=int
    )
    parser.add_argument("--max-cores", default=None, type=int, help="Upper bound on core counts; overrides suite max_cores (default 8000)")
    parser.add_argument("--min-cores", default=None, type=int, help="Lower bound on core counts; overrides suite min_cores (default 1)")
    parser.add_argument("--cores", nargs="*", help="Override suite ncores with an explicit list of core counts or a special keyword: 'pow2' for powers of two (1,2,4,...), 'sqr' for square numbers (1,4,9,16,...), 'sqr-pow2' for powers of two that are also squares (1,4,16,64,...), 'node-size-pow2' for powers-of-two multiples of tasks_per_node, 'node-size-pow2-sqr' for the largest square that fits in each of those")
    parser.add_argument(
        "--input-filter",
        nargs="*",
        help="Only generate jobs for inputs whose name or short (output-directory) name "
        "contains one of these substrings (case-insensitive).",
    )
    parser.add_argument(
        "--config-index",
        nargs="*",
        type=int,
        help="Only generate jobs for configs at these 0-based indices, matching the "
        "'idx' field written to the suite's config.json.",
    )
    parser.add_argument(
        "--config-filter",
        nargs="*",
        help="Only generate jobs for configs matching all given key=value pairs "
        "(e.g. --config-filter variant=bfs1 boost=True); values are compared as strings.",
    )
    parser.add_argument(
        "--runs-file",
        help="Only generate these runs: a file with one job name per line as kaval writes it into the job "
        "files and logs (<suite>-in<i>_<input>-r<ranks>-t<threads>-c<config>-s<seed>), optionally followed by "
        "that run's time limit (overrides -t and the suite's). Each run uses its own core count; --cores, "
        "--min-cores and --max-cores are ignored. The other filters still apply. The suite part of a name may be "
        "the suite's own name or the one --name/--prefix/--suffix give it. Runs of suites not given are "
        "ignored; listed runs the suite does not generate are reported.",
    )
    parser.add_argument(
        "-t", "--time-limit",
        default=parse_time_limit(os.environ["TIME_LIMIT"]) if "TIME_LIMIT" in os.environ else None,
        type=parse_time_limit,
        help="Time limit per job. Accepts minutes (number), 'H:MM', 'H:MM:SS', 'D-HH:MM:SS', or suffix style like '1h30m'.",
    )

    parser.add_argument("--test", action="store_true")

    parser.add_argument(
        "--omit-output-path",
        action="store_true",
        help="Do not pass specific json output path parameter to the executable",
    )

    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Cleans the experiment data directory before starting the experiment"
    )
    parser.add_argument(
        "--copy-binary",
        action="store_true",
        help="Copy the suite's executable into <experiment-dir>/bin and point all "
        "generated commands/job files at the copy, so later rebuilds of the "
        "binary don't change what the generated jobs execute."
    )
    parser.add_argument(
        "--no-date-suffix",
        action="store_true",
        help="Do not append a date suffix to the experiment data and output directories"
    )
    parser.add_argument(
        "--no-job-grouping",
        action="store_true",
        help="Do not group multiple configs/seeds/thread-counts for the same input "
        "and core count into a single sbatch job file. Instead, generate one job "
        "file per mpiexec invocation. Only affects SLURM machine types."
    )
    parser.add_argument(
        "--pack-jobs",
        action="store_true",
        help="Pack the runs of all given suites into as few job files as possible: "
        "runs are grouped by node count across suites and inputs, and each group is "
        "split by --max-job-time. Outputs still go to each suite's own directory; "
        "job files and logs go to <experiment-data-dir>/<pack-name>. SLURM machine types only."
    )
    parser.add_argument(
        "--max-job-time",
        type=parse_time_limit,
        help="With --pack-jobs: upper bound on a packed job's time limit (sum of its "
        "runs' time limits). Same formats as --time-limit. Unbounded if not given."
    )
    parser.add_argument(
        "--pack-name",
        default="packed",
        help="With --pack-jobs: directory and job name for the packed jobs "
        "(--prefix/--suffix and the date suffix apply).",
    )
    parser.add_argument(
        "--name",
        help="Override the directory name for the suite. Errors if multiple suites would produce the same name.",
    )
    parser.add_argument(
        "--prefix",
        help="Prepend PREFIX_ to each suite's directory name.",
    )
    parser.add_argument(
        "--suffix",
        help="Append _SUFFIX to each suite's directory name (inserted before the date).",
    )

    args = parser.parse_args()
    if args.config_filter:
        for item in args.config_filter:
            if "=" not in item:
                sys.exit(f"Error: --config-filter entries must be key=value, got {item!r}")
    if args.pack_jobs and args.machine == "shared":
        sys.exit("Error: --pack-jobs only applies to SLURM machine types")
    if args.pack_jobs and args.no_job_grouping:
        sys.exit("Error: --pack-jobs and --no-job-grouping are mutually exclusive")
    suites, unavailable = load_suites(args.suite_files, args.search_dirs)

    for suitename in args.suite:
        if suitename in unavailable:
            sys.exit(f"Error: suite {suitename!r} cannot be loaded: {unavailable[suitename]}")

    if args.list:
        for name in suites.keys():
            print(name)
        for name, reason in unavailable.items():
            print(f"{name} (unavailable: {reason})")
        sys.exit(0)

    if not args.suite:
        args.suite = list(suites.keys())
        for name, reason in unavailable.items():
            print(f"Skipping suite {name!r}: {reason}", file=sys.stderr)

    def effective_name(suite_name):
        if args.name:
            return args.name
        name = suite_name
        if args.prefix:
            name = args.prefix + "_" + name
        if args.suffix:
            name = name + "_" + args.suffix
        return name

    active_suites = [s for s in args.suite if suites.get(s)]
    names = [effective_name(s) for s in active_suites]
    seen, dupes = set(), set()
    for n in names:
        (dupes if n in seen else seen).add(n)
    if dupes:
        sys.exit(f"Error: --name/--prefix/--suffix would produce duplicate directory names: {sorted(dupes)}")

    runs = []
    for suitename in active_suites:
        suite = suites.get(suitename)
        if args.input_filter or args.config_index or args.config_filter:
            index_filter = set(args.config_index) if args.config_index else None
            kv_filter = parse_config_filter(args.config_filter)
            matched_inputs = sum(
                1 for inp in suite.inputs if input_matches_filter(inp, args.input_filter)
            )
            matched_configs = sum(
                1
                for i, c in enumerate(suite.configs)
                if config_matches_filter(i, c, index_filter, kv_filter)
            )
            print(
                f"{suitename}: filters match {matched_inputs}/{len(suite.inputs)} inputs, "
                f"{matched_configs}/{len(suite.configs)} configs"
            )
        runner = get_runner(args, suite, name_override=effective_name(suitename))
        if args.pack_jobs:
            runs.append((runner, suite))
        else:
            runner.execute(suite)

    if args.pack_jobs and runs:
        pack_name = args.pack_name
        if args.prefix:
            pack_name = args.prefix + "_" + pack_name
        if args.suffix:
            pack_name = pack_name + "_" + args.suffix
        if not args.no_date_suffix:
            pack_name = pack_name + "_" + date.today().strftime("%y_%m_%d")
        pack_dir = Path(args.experiment_data_dir) / pack_name
        if args.fresh and pack_dir.exists():
            shutil.rmtree(pack_dir)
        job_dir = (
            Path(args.job_output_dir) / pack_name if args.job_output_dir else pack_dir / "jobfiles"
        )
        pack_jobs(runs, job_dir, pack_dir / "output", pack_name, args.max_job_time)


if __name__ == "__main__":
    main()
