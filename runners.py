# MIT License
#
# Copyright (c) 2020-2023 Tim Niklas Uhl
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

from expcore import ExperimentSuite, parse_time_limit
import expcore
from pathlib import Path
import subprocess, sys, json, os, re, shlex
import math as m
from string import Template
import time
from datetime import date
import copy
import shutil

def format_duration(seconds):
    days, remainder = divmod(seconds, 3600*24)
    hours, remainder = divmod(remainder, 3600)
    minutes, seconds = divmod(remainder, 60)

    formatted = f"{days}-{hours:02}:{minutes:02}:{seconds:02}"
    return formatted


class BaseRunner:
    def __init__(
        self,
        suite_name,
        output_path_option_name,
        experiment_data_directory,
        machine,
        output_directory,
        command_template,
        omit_output_path=False,
        omit_seed=False,
        fresh=False,
        date_suffix=True,
    ):
        if date_suffix:
            scoped_name = suite_name + "_" + date.today().strftime("%y_%m_%d")
        else:
            scoped_name = suite_name
        self.scoped_name = scoped_name
        self.experiment_data_directory = Path(experiment_data_directory) / scoped_name
        if self.experiment_data_directory.exists() and not self.experiment_data_directory.is_dir():
            raise RuntimeError(f"Path exists but is not a directory: {self.experiment_data_directory}")
        if fresh:
            if self.experiment_data_directory.exists():
                shutil.rmtree(self.experiment_data_directory)
            else:
                print(f"Warning: --fresh specified but directory does not exist: {self.experiment_data_directory}")
        self.experiment_data_directory.mkdir(exist_ok=True, parents=True)
        self.machine = machine
        self.output_directory = (
            Path(output_directory) / scoped_name
            if output_directory
            else (self.experiment_data_directory / "output")
        )
        self.output_directory.mkdir(exist_ok=True, parents=True)
        if not command_template:
            command_template = self.default_command_template()
        self.command_template = command_template
        self.omit_output_path = omit_output_path
        self.omit_seed = omit_seed
        self.tasks_per_node = None
        self.suite_name = suite_name
        self.output_path_option_name = output_path_option_name
        # Absolute path to a copied executable to invoke instead of the one under
        # BUILD_DIR; set by prepare_binary() when --copy-binary is used, else None.
        self.binary_override_path = None

    def prepare_binary(self, suite: ExperimentSuite):
        """Snapshot the suite's executable into the experiment directory.

        The resolved executable is copied into ``<experiment-dir>/bin`` and
        :attr:`binary_override_path` is set to that copy, so every generated
        command/job file invokes the copied binary rather than the (possibly
        later rebuilt) one under ``BUILD_DIR``. Called from :func:`get_runner`
        only when ``--copy-binary`` is given; a no-op if the suite has no
        executable.
        """
        if not suite.executable:
            return
        source = expcore.resolve_executable(suite.executable)
        if not source.exists():
            raise RuntimeError(
                f"--copy-binary: executable not found at {source}. "
                "Is BUILD_DIR set correctly and the binary built?"
            )
        bin_dir = self.experiment_data_directory / "bin"
        bin_dir.mkdir(parents=True, exist_ok=True)
        dest = bin_dir / source.name
        shutil.copy2(source, dest)  # copy2 preserves the executable bit
        self.binary_override_path = str(dest.resolve())
        print(f"Copied binary {source} -> {self.binary_override_path}")

    def dump_config(self, experiment_suite: ExperimentSuite):
        with open(self.output_directory / "config.json", "w") as file:
            configs = copy.deepcopy(experiment_suite.configs)
            for i, c in enumerate(configs):
                c["idx"] = i
            json.dump(configs, file, indent=4)

    def extract_env(self, config):
        """Pop the reserved env key off a config and render it as a shell prefix.

        Returns an empty string when no environment variables are set.
        """
        env = config.pop(expcore.ENV_KEY, {})
        return " ".join(f"{key}={shlex.quote(str(val))}" for key, val in env.items())

    def make_cmd_for_config(
        self,
        suite: ExperimentSuite,
        input,
        config_job_name,
        config_index,
        mpi_ranks,
        threads_per_rank,
        seed,
        config,
    ):
        json_output_prefix_path = self.output_directory / config_job_name
        config = config.copy()
        env_variables = self.extract_env(config)
        if not self.omit_output_path:
            config[self.output_path_option_name] = str(json_output_prefix_path)
        if not self.omit_seed:
            config["seed"] = seed
        if suite.threads_option_name:
            if suite.threads_option_name in config:
                raise ValueError(
                    f"Config {config_index} sets '{suite.threads_option_name}', which is the "
                    "suite's threads_option_name and gets filled from threads_per_rank."
                )
            config[suite.threads_option_name] = threads_per_rank
        cmd = expcore.command(
            suite.executable,
            ".",
            input,
            mpi_ranks,
            threads_per_rank,
            escape=True,
            binary_override_path=self.binary_override_path,
            **config,
        )
        return cmd, env_variables

    def execute(self, experiment_suite: ExperimentSuite):
        raise NotImplementedError("Please implement this method.")

    def default_command_template(self):
        raise RuntimeError("No default for command template, please provide one")

    def config_name(
        self, iinput: int, input, mpi_ranks=None, threads=None, iconfig=None, cores=None, seed=None
    ):
        if isinstance(input, expcore.InputGraph):
            input_name = input.short_name
        else:
            input_name = str(input)
        config = f"in{iinput}_{input_name}"
        if cores:
            config += f"-p{cores}"
        else:
            config += f"-r{mpi_ranks}"
            if threads:
                config += f"-t{threads}"
            if iconfig is not None:
                config += f"-c{iconfig}"
            if seed is not None:
                config += f"-s{seed}"
        return config

    def jobname(
        self, iinput: int, input, mpi_ranks=None, threads=None, iconfig=None, cores=None, seed=None
    ):
        config_name = self.config_name(
            iinput, input, mpi_ranks, threads, iconfig, cores, seed
        )
        return f"{self.suite_name}-{config_name}"


sbatch_template_dir = Path(__file__).parent / "sbatch-templates"
command_template_dir = Path(__file__).parent / "command-templates"


class SharedMemoryRunner(BaseRunner):

    def default_command_template(self):
        return command_template_dir / "command_template_shared.txt"

    def __init__(
        self,
        suite_name,
        output_path_option_name,
        max_cores: int,
        experiment_data_directory,
        output_directory,
        command_template,
        omit_output_path,
        omit_seed,
        fresh,
        date_suffix=True,
    ):
        BaseRunner.__init__(
            self,
            suite_name,
            output_path_option_name,
            experiment_data_directory,
            "shared",
            output_directory,
            command_template,
            omit_output_path,
            omit_seed,
            fresh,
            date_suffix,
        )
        self.max_cores = max_cores
        self.failed = 0
        self.total_jobs = 0

    def execute(self, experiment_suite: ExperimentSuite):
        print(f"Running suite {experiment_suite.name} ...")
        self.dump_config(experiment_suite)
        with open(self.command_template) as template_file:
            command_template = template_file.read()
        command_template = Template(command_template)
        # Determine core list with overrides and bounds
        min_cores = getattr(self, "min_cores", DEFAULT_MIN_CORES)
        max_cores = getattr(self, "max_cores", DEFAULT_MAX_CORES)
        cores_list = getattr(self, "override_cores", None)
        if cores_list is None:
            tpn = experiment_suite.tasks_per_node or getattr(self, "tasks_per_node", None)
            cores_list = _expand_cores_tokens(
                experiment_suite.cores, min_cores, max_cores, tpn
            )
        input_filter = getattr(self, "input_filter", None)
        config_index_filter = getattr(self, "config_index_filter", None)
        config_filter = getattr(self, "config_filter", None)
        runs = getattr(self, "runs", None)
        if runs is not None:
            # --runs-file: exactly the listed runs, at their own core counts (no --cores / --min/--max-cores)
            runs = runs_of_suite(runs, {self.suite_name, experiment_suite.name})
            cores_list = sorted({cores for _, cores, _ in runs.values()})
        generated = []
        for iinput, input in enumerate(experiment_suite.inputs):
            if not input_matches_filter(input, input_filter):
                continue
            for ncores in cores_list:
                if runs is None and (ncores < min_cores or ncores > max_cores):
                    continue
                if not experiment_suite.input_allows_cores(getattr(input, "name", str(input)), ncores):
                    continue
                for seed in experiment_suite.seeds:
                    for threads_per_rank in experiment_suite.threads_per_rank:
                        for i, config in enumerate(experiment_suite.configs):
                            if not config_matches_filter(i, config, config_index_filter, config_filter):
                                continue
                            local_config = config.copy()
                            mpi_ranks = ncores // threads_per_rank

                            config_job_name = self.config_name(
                                iinput, input, mpi_ranks, threads_per_rank, i, seed=seed
                            )
                            if runs is not None:
                                run_part = f"-{config_job_name}"
                                if run_part not in runs:
                                    continue
                                generated.append(run_part)
                            json_output_prefix_path = (
                                self.output_directory / f"{config_job_name}_timer.json"
                            )
                            local_config["json_output_path"] = str(json_output_prefix_path)
                            log_path = self.output_directory / f"{config_job_name}-log.txt"
                            err_path = (
                                self.output_directory / f"{config_job_name}-error-log.txt"
                            )

                            cmd, env_variables = self.make_cmd_for_config(
                                experiment_suite,
                                input,
                                config_job_name,
                                i,
                                mpi_ranks,
                                threads_per_rank,
                                seed,
                                config,
                            )
                            cmd_string = command_template.substitute(
                                cmd=" ".join(cmd), mpi_ranks=mpi_ranks, threads_per_rank=threads_per_rank,
                                env=env_variables,
                            )
                            print(
                                f"Running config {i} on {input.name} using {mpi_ranks} ranks and {threads_per_rank} threads per rank ... ",
                            )
                            print(cmd_string, end="")
                            sys.stdout.flush()
                            with open(log_path, "w") as log_file:
                                with open(err_path, "w") as err_file:
                                    ret = subprocess.run(
                                        cmd_string,
                                        stdout=log_file,
                                        stderr=err_file,
                                        shell=True,
                                    )
                            if ret.returncode == 0:
                                print("finished.")
                            else:
                                self.failed += 1
                                print("failed.")
                            self.total_jobs += 1
        if runs is not None:
            warn_unmatched_runs(self.suite_name, runs, generated)
        print(
            f"Finished suite {experiment_suite.name}. Output files in {self.output_directory}"
        )
        print(f"Summary: {self.failed} out of {self.total_jobs} failed.")


class SBatchRunner(BaseRunner):

    def default_sbatch_template(self):
        raise RuntimeError("No default for command template, please provide one")

    def __init__(
        self,
        suite_name,
        output_path_option_name,
        experiment_data_directory,
        machine,
        output_directory,
        job_output_directory,
        sbatch_template,
        command_template,
        module_config,
        module_restore_cmd,
        time_limit,
        use_test_partition=False,
        omit_output_path=False,
        omit_seed=False,
        fresh=False,
        date_suffix=True,
        group_configs=True,
    ):
        BaseRunner.__init__(
            self,
            suite_name,
            output_path_option_name,
            experiment_data_directory,
            machine,
            output_directory,
            command_template,
            omit_output_path,
            omit_seed,
            fresh,
            date_suffix,
        )
        self.job_output_directory = (
            Path(job_output_directory) / self.scoped_name
            if job_output_directory
            else (self.experiment_data_directory / "jobfiles")
        )
        self.job_output_directory.mkdir(exist_ok=True, parents=True)

        self.module_config = module_config
        self.module_restore_cmd = module_restore_cmd
        self.time_limit = time_limit
        self.use_test_partition = use_test_partition
        # When True (default), every config/seed/thread combination for a given
        # (input, ncores) is packed into a single job file as multiple mpiexec
        # invocations. When False, each combination gets its own job file with
        # exactly one mpiexec invocation.
        self.group_configs = group_configs
        if not sbatch_template:
            sbatch_template = self.default_sbatch_template()
        self.sbatch_template = sbatch_template

    def module_setup(self):
        if self.module_config:
            return f"{self.module_restore_cmd} {self.module_config}"
        return "# no specific module setup given"

    def collect_jobs(self, experiment_suite: ExperimentSuite):
        """Build the job units for a suite without writing anything.

        Returns a list of ``(name, instance_name, base_subs, commands)``, one per
        (input, ncores), where ``commands`` is a list of
        ``(config_jobname, cmd_string, time_limit)``.
        """
        project = os.environ.get("PROJECT", "PROJECT_NOT_SET")
        with open(self.command_template) as template_file:
            command_template = template_file.read()
        command_template = Template(command_template)
        # Determine core list with overrides and bounds
        min_cores = getattr(self, "min_cores", DEFAULT_MIN_CORES)
        max_cores = getattr(self, "max_cores", DEFAULT_MAX_CORES)
        cores_list = getattr(self, "override_cores", None)
        if cores_list is None:
            tpn = experiment_suite.tasks_per_node or getattr(self, "tasks_per_node", None)
            cores_list = _expand_cores_tokens(
                experiment_suite.cores, min_cores, max_cores, tpn
            )
        input_filter = getattr(self, "input_filter", None)
        config_index_filter = getattr(self, "config_index_filter", None)
        config_filter = getattr(self, "config_filter", None)
        runs = getattr(self, "runs", None)
        if runs is not None:
            # --runs-file: exactly the listed runs, at their own core counts (no --cores / --min/--max-cores)
            runs = runs_of_suite(runs, {self.suite_name, experiment_suite.name})
            cores_list = sorted({cores for _, cores, _ in runs.values()})
        generated = []
        units = []
        for iinput, input in enumerate(experiment_suite.inputs):
            if not input_matches_filter(input, input_filter):
                continue
            for ncores in cores_list:
                if runs is None and (ncores < min_cores or ncores > max_cores):
                    continue
                if not experiment_suite.input_allows_cores(getattr(input, "name", str(input)), ncores):
                    continue
                if experiment_suite.tasks_per_node:
                    tasks_per_node = experiment_suite.tasks_per_node
                else:
                    tasks_per_node = self.tasks_per_node

                base_subs = {}
                nodes = self.required_nodes(ncores, tasks_per_node)
                base_subs["nodes"] = nodes
                base_subs["ntasks"] = ncores
                base_subs["ntasks_per_node"] = tasks_per_node
                base_subs["job_queue"] = self.get_queue(
                    ncores, tasks_per_node, self.use_test_partition
                )
                base_subs["islands"] = self.required_islands(nodes)
                base_subs["account"] = project
                base_subs["module_setup"] = self.module_setup()
                base_subs["job_time_limit"] = experiment_suite.get_input_job_time_limit(
                    input.name, ncores
                )
                commands = []
                for threads_per_rank in experiment_suite.threads_per_rank:
                    mpi_ranks = ncores // threads_per_rank
                    ranks_per_node = tasks_per_node // threads_per_rank
                    for i, config in enumerate(experiment_suite.configs):
                        if not config_matches_filter(i, config, config_index_filter, config_filter):
                            continue
                        for seed in experiment_suite.seeds:
                            if self.time_limit is not None:
                                job_time_limit = self.time_limit
                            else:
                                job_time_limit = experiment_suite.get_input_time_limit(
                                    input.name, ncores
                                )
                            config_jobname = self.jobname(
                                iinput, input, mpi_ranks, threads_per_rank, i, seed=seed
                            )
                            if runs is not None:
                                run_part = config_jobname[len(self.suite_name):]
                                if run_part not in runs:
                                    continue
                                generated.append(run_part)
                                if runs[run_part][2] is not None:
                                    job_time_limit = runs[run_part][2]
                            cmd, env_variables = self.make_cmd_for_config(
                                experiment_suite,
                                input,
                                config_jobname,
                                i,
                                mpi_ranks,
                                threads_per_rank,
                                seed,
                                config,
                            )
                            cmd_string = command_template.substitute(
                                cmd=" ".join(cmd),
                                jobname=config_jobname,
                                mpi_ranks=mpi_ranks,
                                threads_per_rank=threads_per_rank,
                                ranks_per_node=ranks_per_node,
                                timeout=job_time_limit,
                                env=env_variables,
                            )
                            commands.append((config_jobname, cmd_string, job_time_limit))
                if commands:
                    units.append(
                        (
                            self.jobname(iinput, input, cores=ncores),
                            self.config_name(iinput, input, cores=ncores),
                            base_subs,
                            commands,
                        )
                    )
        if runs is not None:
            warn_unmatched_runs(self.suite_name, runs, generated)
        return units

    def write_job(
        self, template, job_dir, log_dir, job_name, log_name, base_subs, commands, seconds=None
    ):
        subs = dict(base_subs)
        subs["output_log"] = str(log_dir / f"{log_name}-log.txt")
        subs["error_output_log"] = str(log_dir / f"{log_name}-err.txt")
        subs["job_name"] = job_name
        subs["commands"] = "\n".join(cmd for _, cmd, _ in commands)
        if seconds is None:
            seconds = job_seconds([(base_subs, c) for c in commands])
        subs["time_string"] = time.strftime(format_duration(seconds=seconds))
        with open(job_dir / job_name, "w+") as job:
            job.write(template.substitute(subs))

    def execute(self, experiment_suite: ExperimentSuite):
        self.dump_config(experiment_suite)
        with open(self.sbatch_template) as template_file:
            template = Template(template_file.read())
        njobs = 0
        for name, instance_name, base_subs, commands in self.collect_jobs(experiment_suite):
            if self.group_configs:
                self.write_job(
                    template, self.job_output_directory, self.output_directory,
                    name, instance_name, base_subs, commands,
                )
                njobs += 1
            else:
                for command in commands:
                    config_jobname = command[0]
                    self.write_job(
                        template, self.job_output_directory, self.output_directory,
                        config_jobname, config_jobname, base_subs, [command],
                    )
                    njobs += 1
        print(f"Created {njobs} job files in directory {self.job_output_directory}.")

    def required_nodes(self, cores, tasks_per_node):
        return int(max(int(m.ceil(float(cores) / tasks_per_node)), 1))

    def get_queue(self, cores, tasks_per_node, use_test_partition):
        raise NotImplementedError("Please implement this method.")

    def required_islands(self, nodes):
        raise NotImplementedError("Please implement this method.")


class SuperMUCRunner(SBatchRunner):

    def default_command_template(self):
        return command_template_dir / "command_template_intel.txt"

    def default_sbatch_template(self):
        return sbatch_template_dir / "supermuc.txt"

    def __init__(
        self,
        suite_name,
        output_path_option_name,
        experiment_data_directory,
        machine,
        output_directory,
        job_output_directory,
        sbatch_template,
        command_template,
        module_config,
        module_restore_cmd,
        tasks_per_node,
        time_limit,
        use_test_partition=False,
        omit_output_path=False,
        omit_seed=False,
        fresh=False,
        date_suffix=True,
        group_configs=True,
    ):
        SBatchRunner.__init__(
            self,
            suite_name,
            output_path_option_name,
            experiment_data_directory,
            machine,
            output_directory,
            job_output_directory,
            sbatch_template,
            command_template,
            module_config,
            module_restore_cmd,
            time_limit,
            use_test_partition,
            omit_output_path,
            omit_seed,
            fresh,
            date_suffix,
            group_configs,
        )
        self.tasks_per_node = tasks_per_node if tasks_per_node is not None else 48

    def get_queue(self, cores, tasks_per_node, use_test_partition):
        nodes = self.required_nodes(cores, tasks_per_node)
        if nodes <= 16:
            return "test" if use_test_partition else "micro"
        elif nodes <= 768:
            return "general"
        else:
            return "large"

    def required_islands(self, nodes):
        if nodes > 768:
            return 2
        else:
            return 1


class HorekaRunner(SBatchRunner):

    def default_sbatch_template(self):
        return sbatch_template_dir / "horeka.txt"

    def __init__(
        self,
        suite_name,
        output_path_option_name,
        experiment_data_directory,
        machine,
        output_directory,
        job_output_directory,
        sbatch_template,
        command_template,
        module_config,
        module_restore_cmd,
        tasks_per_node,
        time_limit,
        use_test_partition=False,
        omit_output_path=False,
        omit_seed=False,
        fresh=False,
        date_suffix=True,
        group_configs=True,
    ):
        SBatchRunner.__init__(
            self,
            suite_name,
            output_path_option_name,
            experiment_data_directory,
            machine,
            output_directory,
            job_output_directory,
            sbatch_template,
            command_template,
            module_config,
            module_restore_cmd,
            time_limit,
            use_test_partition,
            omit_output_path,
            omit_seed,
            fresh,
            date_suffix,
            group_configs,
        )
        self.tasks_per_node = tasks_per_node if tasks_per_node is not None else 76

    def get_queue(self, cores, tasks_per_node, use_test_partition):
        nodes = self.required_nodes(cores, tasks_per_node)
        if nodes <= 12:
            return "dev_cpuonly" if use_test_partition else "cpuonly"
        elif nodes <= 192:
            return "cpuonly"
        else:
            return ValueError("Cannot use more than 192 compute nodes on HoreKa!")

    def required_islands(self, nodes):
        return 1

class Horeka2Runner(SBatchRunner):

    def default_command_template(self):
        return command_template_dir / "horeka2-OpenMPI.txt"

    def default_sbatch_template(self):
        return sbatch_template_dir / "horeka2.txt"

    def __init__(
        self,
        suite_name,
        output_path_option_name,
        experiment_data_directory,
        machine,
        output_directory,
        job_output_directory,
        sbatch_template,
        command_template,
        module_config,
        module_restore_cmd,
        tasks_per_node,
        time_limit,
        use_test_partition=False,
        omit_output_path=False,
        omit_seed=False,
        fresh=False,
        date_suffix=True,
        group_configs=True,
    ):
        SBatchRunner.__init__(
            self,
            suite_name,
            output_path_option_name,
            experiment_data_directory,
            machine,
            output_directory,
            job_output_directory,
            sbatch_template,
            command_template,
            module_config,
            module_restore_cmd,
            time_limit,
            use_test_partition,
            omit_output_path,
            omit_seed,
            fresh,
            date_suffix,
            group_configs,
        )
        self.tasks_per_node = tasks_per_node if tasks_per_node is not None else 192

    def get_queue(self, cores, tasks_per_node, use_test_partition):
        nodes = self.required_nodes(cores, tasks_per_node)
        if nodes <= 2:
            return "dev-cpu" if use_test_partition else "cpu"
        elif nodes <= 161:
            return "cpu"
        else:
            return ValueError("Cannot use more than 161 compute nodes on HoreKa!")

    def required_islands(self, nodes):
        return 1


class GenericDistributedMemoryRunner(SBatchRunner):
    def default_command_template(self):
        return command_template_dir / "command_template_generic.txt"

    def default_sbatch_template(self):
        return sbatch_template_dir / "generic_job_files.txt"

    def __init__(
        self,
        suite_name,
        output_path_option_name,
        experiment_data_directory,
        machine,
        output_directory,
        job_output_directory,
        sbatch_template,
        command_template,
        module_config,
        module_restore_cmd,
        tasks_per_node,
        time_limit,
        use_test_partition=False,
        omit_output_path=False,
        omit_seed=False,
        fresh=False,
        date_suffix=True,
        group_configs=True,
    ):
        SBatchRunner.__init__(
            self,
            suite_name,
            output_path_option_name,
            experiment_data_directory,
            machine,
            output_directory,
            job_output_directory,
            sbatch_template,
            command_template,
            module_config,
            module_restore_cmd,
            time_limit,
            use_test_partition,
            omit_output_path,
            omit_seed,
            fresh,
            date_suffix,
            group_configs,
        )
        self.tasks_per_node = tasks_per_node if tasks_per_node is not None else 1

    def get_queue(self, cores, tasks_per_node, use_test_partition):
        return "generic_partition"

    def required_islands(self, nodes):
        return 1


PACK_KEYS = ("nodes", "ntasks_per_node", "job_queue", "islands", "account", "module_setup")


def job_seconds(entries):
    """Time limit of a job running ``entries``, a list of ``(base_subs, command)``.

    Commands of one (input, ncores) unit share their ``base_subs``; each unit adds the
    sum of its commands' time limits, capped by its ``job_time_limit`` if set.
    """
    units = {}
    for base_subs, command in entries:
        unit = units.setdefault(id(base_subs), [base_subs.get("job_time_limit"), 0])
        unit[1] += command[2]
    return sum(total if limit is None else min(limit, total) for limit, total in units.values())


def pack_jobs(runs, job_dir, log_dir, pack_name, max_job_time=None):
    """Pack the commands of several suites into as few job files as possible.

    ``runs`` is a list of ``(runner, suite)`` pairs sharing one sbatch template.
    Commands are grouped by node count (plus queue, islands, ...), regardless of
    suite or input, and each group is split into jobs of at most
    ``max_job_time`` seconds (summed per-command time limits). Each command
    keeps the output path of its own suite.
    """
    with open(runs[0][0].sbatch_template) as template_file:
        template = Template(template_file.read())
    groups = {}
    for runner, suite in runs:
        runner.dump_config(suite)
        for _, _, base_subs, commands in runner.collect_jobs(suite):
            key = tuple(base_subs[k] for k in PACK_KEYS)
            groups.setdefault(key, []).extend((base_subs, c) for c in commands)

    job_dir.mkdir(exist_ok=True, parents=True)
    log_dir.mkdir(exist_ok=True, parents=True)
    names = {}
    njobs = 0
    for key in sorted(groups, key=lambda k: k[0]):
        bins = [[]]
        for entry in groups[key]:
            t = job_seconds(bins[-1] + [entry])
            if bins[-1] and max_job_time is not None and t > max_job_time:
                bins.append([])
            bins[-1].append(entry)
        nodes = key[0]
        for entries in bins:
            names[nodes] = names.get(nodes, 0) + 1
            name = f"{pack_name}-n{nodes}-{names[nodes]}"
            base_subs = dict(zip(PACK_KEYS, key))
            base_subs["ntasks"] = max(s["ntasks"] for s, _ in entries)
            commands = [c for _, c in entries]
            seconds = job_seconds(entries)
            runs[0][0].write_job(
                template, job_dir, log_dir, name, name, base_subs, commands, seconds
            )
            njobs += 1
            print(f"{name}: {len(commands)} runs, {format_duration(seconds)}")
    print(f"Created {njobs} packed job files in directory {job_dir}.")


def parse_runs_file(path):
    """Read a --runs-file: one run per line, its job name as kaval writes it into the job files and logs
    (``<suite>-in<i>_<input>-r<ranks>-t<threads>-c<config>-s<seed>``), optionally followed by a per-run time
    limit in any format ``parse_time_limit`` accepts. Blank lines and ``#`` comments are skipped.
    Returns ``{name: seconds or None}``."""
    runs = {}
    with open(path) as f:
        for lineno, line in enumerate(f, 1):
            fields = line.split("#", 1)[0].split()
            if not fields:
                continue
            if len(fields) > 2:
                raise ValueError(f"{path}:{lineno}: expected '<run name> [time limit]', got {line.strip()!r}")
            runs[fields[0]] = parse_time_limit(fields[1]) if len(fields) == 2 else None
    return runs


_RUN_NAME = re.compile(r"-in\d+_.*-r(\d+)-t(\d+)-c\d+(?:-s\d+)?")


def runs_of_suite(runs, suite_names):
    """The entries of a parsed --runs-file that belong to a suite known under ``suite_names`` (its own name
    and the one --name/--prefix/--suffix give its jobs): ``{run part: (name, cores, limit)}``, keyed by the
    part after the suite name (``-in<i>_...``). A name belongs to the suite if it is ``<suite name>-in<i>_...``,
    so suites whose names prefix each other (``foo`` and ``foo-bar``) do not take each other's runs."""
    own = {}
    for name, limit in runs.items():
        for suite_name in suite_names:
            if name.startswith(suite_name) and (m := _RUN_NAME.fullmatch(name[len(suite_name):])):
                own[name[len(suite_name):]] = (name, int(m[1]) * int(m[2]), limit)
    return own


def warn_unmatched_runs(suite_name, runs, generated):
    missing = sorted(name for part, (name, _, _) in runs.items() if part not in set(generated))
    if missing:
        print(f"Warning: {len(missing)} run(s) of {suite_name} in --runs-file match no run of the suite "
              f"(input, config or seed index changed, or excluded by another filter):", file=sys.stderr)
        for name in missing:
            print(f"  {name}", file=sys.stderr)


def input_matches_filter(input, patterns):
    """True if `input` should be kept under an --input-filter substring list.

    Matches case-insensitively against both `.name` and `.short_name` for an
    InputGraph, or against the bare string for a plain file-path input. An
    empty/None pattern list matches everything.
    """
    if not patterns:
        return True
    if isinstance(input, expcore.InputGraph):
        haystacks = [input.name, input.short_name]
    else:
        haystacks = [str(input)]
    haystacks = [h.lower() for h in haystacks]
    return any(pattern.lower() in haystack for pattern in patterns for haystack in haystacks)


def config_matches_filter(index, config, index_filter, kv_filter):
    """True if config `config` (at 0-based `index`) survives --config-index/--config-filter.

    `index_filter` is a container of indices to keep (None means all indices
    match). `kv_filter` is a dict of key -> expected-value-as-string; a config
    must contain every key with a matching (stringified) value. Both filters
    must pass; either being falsy/None means that filter is not applied.
    """
    if index_filter is not None and index not in index_filter:
        return False
    if kv_filter:
        for key, expected in kv_filter.items():
            actual = config.get(key)
            if isinstance(actual, dict) and "type" in actual and "value" in actual:
                actual = actual["value"]
            if str(actual) != expected:
                return False
    return True


def parse_config_filter(pairs):
    """Parse ``--config-filter key=value ...`` CLI tokens into a dict, or None."""
    if not pairs:
        return None
    result = {}
    for pair in pairs:
        key, _, value = pair.partition("=")
        result[key] = value
    return result


def _expand_cores_tokens(tokens, min_cores, max_cores, tasks_per_node=None):
    """Expand a list of ncores tokens into a concrete list of core counts.

    A single special keyword ('pow2', 'sqr', 'sqr-pow2', 'node-size-pow2',
    'node-size-pow2-sqr') is expanded against the given bounds; otherwise the tokens are treated as an
    explicit list of integers. Shared by the --cores CLI override and the
    suite's ncores field so both accept the same keywords. A bare keyword
    (e.g. ncores: sqr-pow2) is accepted as well as a single-element list.
    """
    if isinstance(tokens, str):
        tokens = [tokens]
    if len(tokens) == 1 and isinstance(tokens[0], str):
        token = tokens[0]
        if token == "pow2":
            lst, val = [], 1
            while val <= max_cores:
                if val >= min_cores:
                    lst.append(val)
                val *= 2
            return lst
        if token == "sqr":
            lst, i = [], 1
            while i * i <= max_cores:
                val = i * i
                if val >= min_cores:
                    lst.append(val)
                i += 1
            return lst
        if token == "sqr-pow2":
            lst, val = [], 1
            while val <= max_cores:
                if val >= min_cores:
                    lst.append(val)
                val *= 4
            return lst
        if token in ("node-size-pow2", "node-size-pow2-sqr"):
            if not tasks_per_node:
                raise SystemExit(f"'{token}' ncores requires --tasks-per-node or suite.tasks_per_node to be set")
            lst, val = [], int(tasks_per_node)
            while val <= max_cores:
                # node-size-pow2-sqr: the largest square that fits in the allocation (codes that need a square
                # process count); the bounds apply to the result, as for every keyword
                cores = m.isqrt(val) ** 2 if token == "node-size-pow2-sqr" else val
                if cores >= min_cores:
                    lst.append(cores)
                val *= 2
            return lst
    return [int(c) for c in tokens]


DEFAULT_MIN_CORES = 1
DEFAULT_MAX_CORES = 8000


def _resolve_cores_bounds(args, suite):
    """Resolve effective (min_cores, max_cores) with CLI > suite > default precedence."""
    min_cores = getattr(args, "min_cores", None)
    if min_cores is None:
        min_cores = getattr(suite, "min_cores", None)
    if min_cores is None:
        min_cores = DEFAULT_MIN_CORES
    max_cores = getattr(args, "max_cores", None)
    if max_cores is None:
        max_cores = getattr(suite, "max_cores", None)
    if max_cores is None:
        max_cores = DEFAULT_MAX_CORES
    return min_cores, max_cores


def _expand_cores_override(args, suite, machine_tasks_per_node=None):
    """Expand --cores tokens into a concrete list, or return None to use suite cores.

    Tasks per node: the suite's, else --tasks-per-node, else the machine's default (as for the suite's ncores)."""
    if not getattr(args, "cores", None):
        return None
    min_cores, max_cores = _resolve_cores_bounds(args, suite)
    tpn = (
        (suite.tasks_per_node if getattr(suite, "tasks_per_node", None) else None)
        or getattr(args, "tasks_per_node", None)
        or machine_tasks_per_node
    )
    return _expand_cores_tokens(args.cores, min_cores, max_cores, tpn)


def get_runner(args, suite, name_override=None):
    # print("type: ", suite.suite_type)
    suite_name = name_override or suite.name
    date_suffix = not getattr(args, "no_date_suffix", False)
    group_configs = not getattr(args, "no_job_grouping", False)
    min_cores, max_cores = _resolve_cores_bounds(args, suite)
    if args.machine == "shared":
        runner = SharedMemoryRunner(
            suite_name,
            suite.output_path_option_name,
            max_cores,
            args.experiment_data_dir,
            args.output_dir,
            args.command_template,
            args.omit_output_path,
            suite.omit_seed,
            args.fresh,
            date_suffix,
        )
        runner.max_cores = max_cores
        runner.min_cores = min_cores
        runner.override_cores = _expand_cores_override(args, suite, getattr(runner, "tasks_per_node", None))
        runner.input_filter = getattr(args, "input_filter", None)
        runner.config_index_filter = set(args.config_index) if getattr(args, "config_index", None) else None
        runner.config_filter = parse_config_filter(getattr(args, "config_filter", None))
        runner.runs = parse_runs_file(args.runs_file) if getattr(args, "runs_file", None) else None
        if getattr(args, "copy_binary", False):
            runner.prepare_binary(suite)
        return runner

    elif args.machine in "supermuc":
        runner = SuperMUCRunner(
            suite_name,
            suite.output_path_option_name,
            args.experiment_data_dir,
            args.machine,
            args.output_dir,
            args.job_output_dir,
            args.sbatch_template,
            args.command_template,
            args.module_config,
            args.module_restore_cmd,
            args.tasks_per_node,
            args.time_limit,
            args.test,
            args.omit_output_path,
            suite.omit_seed,
            args.fresh,
            date_suffix,
            group_configs,
        )
    elif args.machine in "horeka":
        runner = HorekaRunner(
            suite_name,
            suite.output_path_option_name,
            args.experiment_data_dir,
            args.machine,
            args.output_dir,
            args.job_output_dir,
            args.sbatch_template,
            args.command_template,
            args.module_config,
            args.module_restore_cmd,
            args.tasks_per_node,
            args.time_limit,
            args.test,
            args.omit_output_path,
            suite.omit_seed,
            args.fresh,
            date_suffix,
            group_configs,
        )
    elif args.machine in "horeka2":
        runner = Horeka2Runner(
            suite_name,
            suite.output_path_option_name,
            args.experiment_data_dir,
            args.machine,
            args.output_dir,
            args.job_output_dir,
            args.sbatch_template,
            args.command_template,
            args.module_config,
            args.module_restore_cmd,
            args.tasks_per_node,
            args.time_limit,
            args.test,
            args.omit_output_path,
            suite.omit_seed,
            args.fresh,
            date_suffix,
            group_configs,
        )
    elif args.machine == "generic-job-file":
        runner = GenericDistributedMemoryRunner(
            suite_name,
            suite.output_path_option_name,
            args.experiment_data_dir,
            args.machine,
            args.output_dir,
            args.job_output_dir,
            args.sbatch_template,
            args.command_template,
            args.module_config,
            args.module_restore_cmd,
            args.tasks_per_node,
            args.time_limit,
            args.test,
            args.omit_output_path,
            suite.omit_seed,
            args.fresh,
            date_suffix,
            group_configs,
        )
    else:
        exit("Unknown machine type: " + args.machine)

    runner.max_cores = max_cores
    runner.min_cores = min_cores
    runner.override_cores = _expand_cores_override(args, suite, getattr(runner, "tasks_per_node", None))
    runner.input_filter = getattr(args, "input_filter", None)
    runner.config_index_filter = set(args.config_index) if getattr(args, "config_index", None) else None
    runner.config_filter = parse_config_filter(getattr(args, "config_filter", None))
    runner.runs = parse_runs_file(args.runs_file) if getattr(args, "runs_file", None) else None
    if getattr(args, "copy_binary", False):
        runner.prepare_binary(suite)
    return runner
