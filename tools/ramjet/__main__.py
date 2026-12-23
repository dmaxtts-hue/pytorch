"""Build this worktree on Modal to run commands, tests, or a scheduling benchmark."""

import argparse
import contextlib
import fcntl
import json
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import modal

from tools.ramjet import (
    build,
    common,
    lineage,
    progress,
    recipe,
    run,
    stress,
    sync,
    test,
    times,
)
from tools.ramjet.logger import detail_level, LEVEL_NAMES, log, setup_logger


PROG = "python -m tools.ramjet"
RUN_USAGE = f"{PROG} [OPTIONS] run COMMAND [ARGS...]"
TEST_USAGE = (
    f"{PROG} [OPTIONS] test [--list] [--max-containers N] PATH... [-- PYTEST_ARGS...]"
)
STRESS_USAGE = f"{PROG} [OPTIONS] stress [--round N]"


def parse_args(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    """ramjet's options, and what goes on as given: run's command, or the pytest
    arguments after test's --. Without a subcommand, prints the help and exits."""
    split = argv.index("--") if "--" in argv else len(argv)
    usage = f"{RUN_USAGE}\n       {TEST_USAGE}\n       {STRESS_USAGE}"
    parser = argparse.ArgumentParser(prog=PROG, usage=usage)
    # Named and given as modal shell takes them
    runner_group = parser.add_argument_group(
        "runner (the sandbox run's COMMAND runs in, or each of test's containers)"
    )
    runner_group.add_argument(
        "--gpu",
        type=str.upper,  # as Modal does
        choices=run.GPU_CHOICES,
        help="GPUs as Modal names them, with :N for N of them (default: none)",
    )
    runner_group.add_argument(
        "--cpu",
        type=int,
        choices=run.CPU_CHOICES,
        help=f"physical cores (default: {run.CORES_PER_GPU} per GPU, "
        f"or {run.CORES_PER_GPU} without one; for test, sized to the GPU)",
    )
    runner_group.add_argument(
        "--memory",
        type=int,
        choices=run.MEMORY_CHOICES,
        help=f"memory in MiB (default: {run.MIB_PER_CORE} per core; "
        f"for test, {test.MIB_PER_CORE})",
    )
    build_group = parser.add_argument_group("build")
    # What these two can be is CI's to say, at the upstream commit your branch is
    # based on: main checks them once it has that commit
    build_group.add_argument(
        "--build-cuda",
        metavar="VERSION",
        help="the CUDA version to build with, of those CI has an image for (default: "
        "that of PyTorch's default wheel)",
    )
    build_group.add_argument(
        "--build-force",
        action="store_true",
        help="build now, even if nothing the build reads has changed",
    )
    parser.add_argument(
        "--python-version",
        metavar="VERSION",
        help="the Python version of the builder and the runner, of those PyTorch "
        "ships wheels for (default: CI's image's)",
    )
    parser.add_argument(
        "--log-level",
        choices=LEVEL_NAMES,
        default="info",
        help="the least severe messages to show (default: %(default)s)",
    )
    commands = parser.add_subparsers(dest="subcommand", title="subcommands")
    run_parser = commands.add_parser(
        "run",
        usage=RUN_USAGE,
        help="run COMMAND in a sandbox of this size",
        description="Run COMMAND in a sandbox sized by --gpu, --cpu and --memory, in "
        "the directory you run ramjet from. ramjet's options go before run; what "
        "follows it is the command, as given: pytest test/test_nn.py -k linear, or "
        "bash -c '...' for pipes and &&. The command gets no terminal and no input, "
        "and ramjet exits with its exit code. The sandbox stays warm for your next "
        "run.",
    )
    run_parser.add_argument(
        "command",
        nargs=argparse.REMAINDER,
        metavar="COMMAND",
        help="the command and its arguments",
    )
    test_parser = commands.add_parser(
        "test",
        usage=TEST_USAGE,
        help="run the tests under each PATH that run_test.py runs",
        description="Collect each test file under the PATHs in a container sized by "
        "--gpu, --cpu and --memory. Cut the tests into single-process shards by Modal's "
        "times, and run them through run_test.py across containers, with as many "
        "concurrent shards per container as its cores, its memory and its GPU's "
        "memory fit. The run's result is one JSON document on stdout, with each test "
        "that fails, and the exit code is 1 if any does, or if something a PATH names "
        "could not be listed: a test that its file lacks, or a file that run_test.py "
        "doesn't run in the container. PYTEST_ARGS go to the "
        "collection and to every test file, so -- -k linear runs fewer tests. On GPU "
        "runs, ramjet defaults PYTORCH_TESTING_DEVICE_ONLY_FOR=cuda for files and "
        "directories, and PYTORCH_TEST_EXCLUDE_HW_CLASSIFICATION=GENERIC for "
        "directories, to match CUDA CI (set either to '' to override; explicit :: "
        "node ids get neither default). When a file also runs whole and its listing "
        "holds a test that a node id names, that test runs once, under the file's "
        "defaults. Your PYTORCH_* and TORCH* variables go to the containers: with "
        "PYTORCH_TEST_WITH_SLOW=1 the slow tests run too.",
    )
    test_parser.add_argument(
        "--list",
        action="store_true",
        help="print the shards and their tests on stdout, as one JSON document, and "
        "run nothing",
    )
    test_parser.add_argument(
        "--max-containers",
        type=int,
        metavar="N",
        help="override automatic sizing with a total container limit across pools "
        "(0 for unbounded)",
    )
    test_parser.add_argument(
        "--no-periodic",
        action="store_true",
        help="exclude tests marked @periodic or @periodic(hours=24)",
    )
    test_parser.add_argument(
        "paths",
        nargs="+",
        metavar="PATH",
        help="a test file, a directory of them, or a node id such as "
        "test/test_nn.py::TestNN or test/test_nn.py::TestNN::test_linear, "
        "that run_test.py runs (fully qualified tests skip collection)",
    )
    stress_parser = commands.add_parser(
        "stress",
        usage=STRESS_USAGE,
        help="benchmark test scheduling on CPU and L4 by default",
        description="Benchmark CPU and L4 in parallel by default. "
        "Use --gpu L4 or --gpu A10 to select one GPU. "
        "Use --cpu or --memory without --gpu for CPU only. Stress ignores local "
        "build and test environment overrides. The summary reports wall time "
        "and estimated cost per run, plus the total including builds.",
    )
    stress_parser.add_argument(
        "--round",
        dest="rounds",
        type=int,
        default=4,
        metavar="N",
        help="total runs per machine (default %(default)s). The first run is cold "
        "and the rest are warm. Use 1 for a cold run only.",
    )
    options, rest = parser.parse_args(argv[:split]), argv[split + 1 :]
    if options.subcommand is None:
        parser.print_help(sys.stderr)
        sys.exit(2)
    if options.subcommand == "run":
        # A -- right after run ends ramjet's options; a later one is the command's
        command = vars(options).pop("command")
        rest = command + argv[split:] if command else rest
        if not rest:
            run_parser.error("the command to run goes after run")
    elif options.subcommand == "test":
        if options.max_containers is not None and options.max_containers < 0:
            test_parser.error("--max-containers must be 0 (unbounded) or more")
    elif options.subcommand == "stress":
        if options.rounds < 1:
            stress_parser.error("--round must be at least 1")
        if options.gpu not in (None, "L4", "A10"):
            stress_parser.error("stress supports only --gpu L4 or --gpu A10")
        if split < len(argv):
            stress_parser.error("stress takes no pytest arguments")
    return options, rest


def image_for(
    commit: str,
    ramjet_dir: Path,
    ci: build.CI,
    cuda: str,
    python: str | None,
    config: dict[str, str],
    force: bool = False,
) -> tuple[lineage.Build, build.Usage, str]:
    """The build image to run the commit on, the builder's resource usage (zero for a
    reused build), and its toolchain ID. Python None is CI's image's own."""
    ci_image = ci.images[cuda]
    python = python or ci_image.python
    toolchain = build.toolchain_id(ci_image, python)
    key = lineage.key(f"{ci.registry}:{toolchain}", config, recipe.DIGEST)
    record, scratch = ramjet_dir / f"{key}.json.gz", ramjet_dir / "build.inputs"
    found = lineage.read(record)
    now = time.time()
    last = lineage.usable(found, now)
    head = common.git("rev-parse", f"{commit}^")  # the snapshot's parent
    log.debug("snapshot %.7s on HEAD %.7s", commit, head)
    changes: dict[str, str] | None = None
    if last is None or not sync.has_commit(last.commit):
        why = "no build image for this build config"
        if last is not None:  # by git: only the last commit sent has a ref
            why = "git pruned the commit of the last build"
        elif found is not None:
            why = "last build image expired"
        log.warning("building cold pytorch: %s", why)
        # CI publishes its images for main's .ci/docker, not for your edits to it
        start, ref = build.toolchain(ci, ci_image, python)
        since = ci.base
    else:
        # In use: cleaners of /tmp delete files by when they were last written
        record.touch()
        changes = sync.diff(last.commit, commit)
        used = lineage.read_by_build(changes, last.inputs, config)
        reason = "no changes since last build"
        if used:
            more = f" and {len(used) - 1} more" if len(used) > 1 else ""
            reason = f"build affected by {used[0]}{more}"
        elif lineage.due(last, now):
            days = int((now - last.taken) // (24 * 3600))
            reason = f"renewing {days}-day-old image before it expires"
        elif force:
            reason = "forced by --build-force"
        elif changes:
            some = common.count(len(changes), "changed file")
            reason = f"build not affected by {some}"
        if not (used or lineage.due(last, now) or force):
            log.log(detail_level.get(), "not building pytorch: %s", reason)
            return last, build.Usage(), toolchain
        log.info("building pytorch: %s", reason)
        start, since, ref = modal.Image.from_id(last.image_id), last.commit, last.base

    # Your worktree goes as one commit on what the builder has
    sent = sync.transport(commit, since)
    bundle = sync.bundle(sent, since, ramjet_dir)
    image_id, usage, inputs = build.build(start, bundle, config, scratch, changes)
    # The record follows its image: a build that fails leaves the last one whole
    built = lineage.Build(image_id, sent, time.time(), inputs, ref)
    lineage.write(record, built)
    log.debug("saved build image %s", image_id)
    return built, usage, toolchain


def main() -> int:
    setup_logger()  # first: reading the options can fail
    options, arguments = parse_args(sys.argv[1:])
    log.setLevel(LEVEL_NAMES[options.log_level])
    stressing = options.subcommand == "stress"
    user_config = {} if stressing else lineage.build_config(os.environ)

    def plan(
        commit: str, ramjet_dir: Path, targets: Sequence[run.Resources]
    ) -> stress.Prepare:
        """Check --build-cuda, --python-version and every target against what CI
        says at the upstream commit that the snapshot is based on, before any
        build. Returns what gets a target its build image."""
        ci = build.facts(sync.merge_base(commit), ramjet_dir)
        cuda, python = options.build_cuda, options.python_version
        cuda = ci.stable_cuda if cuda is None else cuda
        if cuda not in ci.images:
            has = cuda, ci.base, ", ".join(ci.images)
            log.error("no CI image for --build-cuda %s at %.7s, which has %s", *has)
            sys.exit(1)
        if python is not None and python not in ci.pythons:
            has = python, ci.base, ", ".join(ci.pythons)
            log.error("no --python-version %s at %.7s, which has %s", *has)
            sys.exit(1)
        configs = {}
        for resources in targets:
            gpu = resources.gpu
            config = {**build.default_config(ci, cuda, gpu, user_config), **user_config}
            if gpu is not None:
                if "TORCH_CUDA_ARCH_LIST" not in user_config:
                    run.check_archs(gpu, build.official_archs(ci, cuda))
                if config.get("USE_CUDA") != "0" and "TORCH_CUDA_ARCH_LIST" in config:
                    run.check_archs(gpu, config["TORCH_CUDA_ARCH_LIST"])
            configs[resources] = config

        def prepare(
            resources: run.Resources,
        ) -> tuple[lineage.Build, build.Usage, str]:
            config = configs[resources]
            image, usage, toolchain = image_for(
                commit, ramjet_dir, ci, cuda, python, config, options.build_force
            )
            return image, usage, lineage.key(toolchain, config)

        return prepare

    if stressing:
        return stress.benchmark(options, plan)
    testing = options.subcommand == "test"
    if testing:
        test.check_env(os.environ)
    # Before any build, and where you are: a path run_test.py doesn't run fails fast
    asked = test.resolve(options.paths) if testing else []
    size = test.resources if testing else run.resources
    resources = size(options.gpu, options.cpu, options.memory)
    # Fail before building if Modal's rate card lacks the requested GPU.
    rates = modal.Workspace.from_context().billing.rates()
    idle = run.idle_timeout(resources, rates)
    root = common.repo_root()
    cwd = Path.cwd().resolve().relative_to(root)  # the command's, under /pytorch
    os.chdir(root)
    ramjet_dir = common.ramjet_dir()
    with build.locked(ramjet_dir):
        commit = sync.snapshot_tree()
        image, usage, build_key = plan(commit, ramjet_dir, [resources])(resources)
    if testing:
        rate = run.hourly_rate(resources, rates, kind="")
        meter = progress.Meter(resources.gpu, rate, build.cost(usage, rates))
        made = test.Run(
            meter, lambda told: print(json.dumps(told, indent=2), flush=True)
        )
        try:
            return test.run_tests(
                made,
                image,
                commit,
                resources,
                asked,
                arguments,
                ramjet_dir,
                os.environ,
                options.list,
                build_key=build_key,
                max_containers=options.max_containers,
                no_periodic=options.no_periodic,
            )
        finally:  # also on Ctrl-C, of the test files that were done
            if (timings := made.timings) and (full := timings.full(made.verdicts)):
                with contextlib.suppress(KeyboardInterrupt):  # it ends the save alone
                    times.save(timings.machine, timings.settings, full)
    # The warm runner of this size
    gpu, cpu, memory = resources
    saved = ramjet_dir / f"runner-{gpu or 'no-gpu'}-{cpu}-{memory}.json"
    with open(saved.with_suffix(".lock"), "w") as busy:
        try:
            fcntl.flock(busy, fcntl.LOCK_EX | fcntl.LOCK_NB)
            keep = True
        except BlockingIOError:
            keep = False
        if keep:
            runner, synced, reused = run.warm(image, resources, idle, saved)
        else:
            if note := run.noted(saved):
                log.warning("warm sandbox %s is busy", note["sandbox"])
            else:
                log.warning("warm sandbox is busy")
            runner, synced = run.start(image, resources, idle), image.commit
            reused = False
        run.show(runner.object_id, reused, resources, run.hourly_rate(resources, rates))
        try:
            run.sync_files(runner, synced, commit, ramjet_dir)
            if keep:
                run.remember(saved, runner, image, commit)
            code = run.execute(runner, arguments, str(cwd))
        finally:
            if not keep:
                runner.terminate()
    log.debug("%s exited %d", arguments[0], code)
    return code


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(common.INTERRUPTED)
    except modal.exception.Error as error:  # ramjet logs its own errors and exits
        log.error("%s", error)
        sys.exit(1)
