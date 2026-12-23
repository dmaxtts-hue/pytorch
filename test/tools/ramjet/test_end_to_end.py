# Owner(s): ["module: ci"]

"""ramjet as you run it, in a small repository with PyTorch's own run_test.py, against a
Modal that is this machine: local_modal/modal.py. What it says is what these tests expect,
so a change of that shows here as you would see it. EXPECTTEST_ACCEPT=1 writes it anew."""

import contextlib
import gzip
import itertools
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from textwrap import dedent, indent
from typing import Any

import pytest

import torch
from torch.testing._internal.common_utils import (
    check_if_enable,
    HardwareClassification,
    IS_LINUX,
    IS_S390X,
    run_tests,
    TEST_WITH_ASAN,
    TestCase,
)


# With ASan, importing torch takes too long. On s390x run_test.py runs no distributed
# test, and on ROCm no more files at once than there are GPUs
gloo = torch.distributed.is_available() and torch.distributed.is_gloo_available()
other = IS_S390X or TEST_WITH_ASAN or torch.version.hip
if not IS_LINUX or other or not gloo:
    if __name__ == "__main__":
        sys.exit(0)
    raise unittest.SkipTest("no container can be a process of this build")

import fcntl


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[2]
sys.path[:0] = [str(HERE / "local_modal"), str(SOURCE)]

from tools.ramjet import build, stress


# What ramjet and run_test.py need of the repository
NEEDED = """tools/__init__.py tools/ramjet tools/stats tools/testing test/run_test.py
    test/conftest.py test/pytest_shard_custom.py test/slow_tests.json .ci/docker .ci/wheel
    .ci/pytorch/common_utils.sh .github/workflows/docker-builds.yml pytest.ini
    .github/scripts/generate_binary_build_matrix.py"""
HEAD = """\
import atexit, os, signal, subprocess, sys, time, unittest
from pathlib import Path
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import *
"""
TAIL = """
if __name__ == "__main__":
    run_tests()
"""


def script(name: str, body: str, after: str = "") -> str:
    """A test file with one class."""
    tests = indent(dedent(body).strip(), "    ")
    return f"{HEAD}\nclass {name}(TestCase):\n{tests}\n{after}\n{TAIL}"


SMALL = script("TestSmall", "def test_a(self): pass\ndef test_b(self): pass")
# A test file for each way that a test, a file or a process can end
FILES = {
    "test/test_fine.py": script(
        "TestFine",
        """
        def test_pass(self): pass

        @unittest.skip("not here")
        def test_skip(self): pass

        @unittest.expectedFailure
        def test_xfail(self): self.fail("as expected")

        @slowTest
        def test_slow(self): pass

        @parametrize("name", ["a::b", "plain"], name_fn=lambda name: name)
        def test_named(self, name): pass
        """,
        """instantiate_parametrized_tests(TestFine)
globals()["test_top::level"] = lambda: None""",
    ),
    "test/nn/test_fails.py": script(
        "TestFails",
        """
        def test_fails(self): self.fail("one")

        def test_later(self): pass
        """,
    ),
    "test/nn/test_setup.py": script(
        "TestSetup",
        """
        def setUp(self): raise RuntimeError("no fixture")

        def test_error(self): pass
        """,
    ),
    "test/nn/test_xpass.py": script(
        "TestXpass",
        """
        @unittest.expectedFailure
        def test_xpass(self): pass
        """,
    ),
    "test/nn/test_flaky.py": script(
        "TestFlaky",
        """
        def test_flaky(self):
            mark = Path("flaky.mark")
            again, _ = mark.exists(), mark.touch()
            self.assertTrue(again, "the first time")
        """,
    ),
    "test/nn/test_crash.py": script(
        "TestCrash",
        """
        def test_a(self): pass

        def test_crash(self): os.kill(os.getpid(), signal.SIGSEGV)

        def test_z(self): pass
        """,
    ),
    "test/nn/test_import.py": "import no_such_module\n",
    "test/nn/test_serial.py": script(
        "TestSerial",
        """
        @serialTest()
        def test_alone(self): self.assertNotIn("NUM_PARALLEL_PROCS", os.environ)

        def test_shared(self): self.assertIn("NUM_PARALLEL_PROCS", os.environ)
        """,
    ),
    # run_test.py runs each test of a file with this name in a process of its own
    "test/test_cuda_primary_ctx.py": script(
        "TestEach",
        """
        def test_one(self): self.assertNotIn("EXIT", os.environ)

        def test_two(self): self.fail("two")

        def test_exit(self):
            os.environ["EXIT"] = "9"
            atexit.register(os._exit, 9)
        """,
    ),
    # ... and this one with every backend
    "test/distributed/test_distributed_spawn.py": SMALL,
    "test/test_device.py": script(
        "TestDevice",
        """
        def test_dev(self, device):
            self.assertEqual(device, "cpu")
            alone = "PYTORCH_ALONE" in os.environ
            self.assertEqual(hasattr(self, "test_other_cpu"), not alone)

        def test_other(self, device): pass
        """,
        # Asked for the one test of the second class, the file makes none for the first
        """instantiate_device_type_tests(TestDevice, globals())
class TestLate(globals().get("TestDeviceCPU", object)): pass""",
    ),
    # pytest's own kinds of tests. One name in it is of several
    "test/test_many.py": f"""{HEAD}
import pytest

@pytest.mark.parametrize("n", [1, 2])
def test_many(n): pass

@pytest.fixture
def broken(): raise RuntimeError("no fixture")

def test_broken(broken): pass

@pytest.mark.xfail(strict=False)
def test_better(): pass

@pytest.mark.periodic
def test_often(): pass
{TAIL}""",
    "test/nn/test_silent.py": "starts = 'no pytest'\n",
    "torch/csrc/built.cpp": "int built;\n",
}
HANGS = {
    "test/nn/test_hang.py": script(
        "TestHang",
        """
        def test_a(self): pass

        def test_hang(self):  # and leaves a daemon
            os.system("setsid sleep 600 & echo $! > daemon")
            time.sleep(600)

        def test_z(self):
            daemon = Path("/proc", Path("daemon").read_text().strip(), "cmdline")
            self.assertFalse(daemon.exists() and daemon.read_text())
        """,
    ),
    # Its test passes, and its process then fails
    "test/nn/test_exit.py": script(
        "TestExit", "def test_pass(self): atexit.register(os._exit, 9)"
    ),
    # Its test crashes, and the process that is to try it again never gets to pytest
    "test/test_late.py": script(
        "TestLate",
        """
        def test_crash(self):
            Path("late.mark").touch()
            os.kill(os.getpid(), signal.SIGSEGV)
        """,
        "if Path('late.mark').exists(): time.sleep(600)",
    ),
}
# A test that outlasts its shard, and a slow one that leaves processes behind: a child
# with neither the launch's session nor its environment, and two orphans in the session of
# a helper that has ended, one of them without that environment
LONG = script(
    "TestLong",
    """
    def test_a(self): Path("began").touch()

    @slowTest
    def test_child(self):
        wait = [sys.executable, "-c", "import time; time.sleep(600)", os.getcwd()]
        subprocess.Popen(wait, env={}, start_new_session=True)
        other = ["/bin/sh", "-c", '("$@" &); (env -i "$@" &)', "sh", *wait]
        subprocess.Popen(other, start_new_session=True)

    def test_long(self): time.sleep(600)

    def test_z(self): pass
    """,
)
# A test that takes its container with it
GONE = script(
    "TestGone",
    'def test_gone(self): os.kill(int(os.environ["LOCAL_PID"]), signal.SIGKILL)',
)
BENCHMARK = [f"test/{name}.py" for name in stress.FILES]


class Place:
    """A small repository, and a Modal of its own."""

    def __init__(self, where: Path, files: dict[str, str], **limits: int) -> None:
        self.where, self.root = where, where / "repo"
        for name in NEEDED.split():
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            copy = shutil.copytree if (SOURCE / name).is_dir() else shutil.copy
            copy(SOURCE / name, self.root / name)
        for name, text in files.items():
            self.write(name, text)
        # Nothing of a CI job's settings or of yours: both change what a run does
        own = ("PATH", "HOME", "USER", "LOGNAME", "LD_LIBRARY_PATH")
        self.env = {name: os.environ[name] for name in own if name in os.environ}
        limits = {"TELL_SECONDS": 1, "CALL_FILES": 4, **limits}
        self.env |= {
            "LOCAL_MODAL": str(where / "modal"),
            "LOCAL_UPSTREAM": f"file://{where}/upstream",
            "LOCAL_BUILD_READ": "torch/csrc/built.cpp",
            "LOCAL_LIMITS": json.dumps(limits),
            "PYTHONPATH": f"{HERE}/local_modal:{self.root}",
            "PYTHONDONTWRITEBYTECODE": "1",
            "TMPDIR": str(where / "tmp"),
            "https_proxy": "http://127.0.0.1:9",  # nothing here may ask the internet
        }
        # As CI's user, who has no name for git to commit under
        for who in ("AUTHOR", "COMMITTER"):
            self.env |= {f"GIT_{who}_NAME": "t", f"GIT_{who}_EMAIL": "t@example.com"}
        self.env |= {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
        (where / "tmp").mkdir(exist_ok=True)
        self.git("init", "-q", "-b", "main")
        self.git("add", "-A", "-f")
        self.git("commit", "-q", "-m", "upstream")
        served = "--bare", "-c", "uploadpack.allowFilter=true"
        self.git("clone", "-q", *served, ".", str(where / "upstream"))
        self.git("remote", "add", "origin", "https://github.com/pytorch/pytorch.git")
        self.git("update-ref", "refs/remotes/origin/main", "HEAD")

    def git(self, *args: str) -> str:
        where = {"cwd": self.root, "env": self.env}
        pipes = {"capture_output": True, "text": True}
        return subprocess.run(["git", *args], check=True, **where, **pipes).stdout

    def write(self, name: str, text: str) -> None:
        (self.root / name).parent.mkdir(parents=True, exist_ok=True)
        (self.root / name).write_text(text)

    def ramjet(self, *args: str, cwd: str = "", stop: str = "", **env: str) -> str:
        """What ramjet says: its log, its document or its command's output, and its exit
        code. With stop, it gets a Ctrl-C once there is a file of that name."""
        command = [sys.executable, "-m", "tools.ramjet", *args]
        where = {"cwd": self.root / cwd, "env": {**self.env, **env}}
        pipes = {"stdout": subprocess.PIPE, "stderr": subprocess.PIPE, "text": True}
        with subprocess.Popen(command, **where, **pipes) as process:
            while stop and process.poll() is None:
                if list(self.where.glob(stop)):
                    time.sleep(1)  # for what it does right after that
                    process.send_signal(signal.SIGINT)
                    break
                time.sleep(0.2)
            out, log = process.communicate()
        if out.startswith("{"):
            self.document = json.loads(out)
            out = "".join(self.rows(self.document))
        shown = f"$ ramjet {' '.join(args)}\n{log}{out}"
        return self.plain(f"{shown}exit {process.returncode}\n")

    def processes(self) -> list[bytes]:
        """The commands that still run here, though they had five seconds to end."""
        mine = str(self.where).encode()
        for _ in range(51):
            left = []
            for path in Path("/proc").glob("[0-9]*/environ"):
                with contextlib.suppress(OSError):
                    command = path.with_name("cmdline").read_bytes()
                    if mine in path.read_bytes() or mine in command:
                        left.append(command)
            if not left:
                break
            time.sleep(0.1)
        return left

    def on_terminal(self, *args: str) -> str:
        """What a terminal shows that ramjet runs on, one drawing after the other."""
        import pty
        import termios

        ours, its = pty.openpty()
        termios.tcsetwinsize(its, (24, 100))
        command, got = [sys.executable, "-m", "tools.ramjet", *args], b""
        where = {"cwd": self.root, "env": {**self.env, "TERM": "xterm"}}
        with subprocess.Popen(command, **where, stdout=its, stderr=its):
            os.close(its)
            with contextlib.suppress(OSError):  # when nothing has it open any more
                while part := os.read(ours, 4096):
                    got += part
        os.close(ours)
        return re.sub(r"\033\[[\d;?]*[a-zA-Z]", "", got.decode())

    def rows(self, document: dict[str, Any]) -> list[str]:
        """A document in brief: a list's items each on a line, without what is empty."""
        rows = []
        for name, value in document.items():
            if name == "outcomes":
                value = {k: v for k, v in value.items() if v}
            if name.endswith("cost_usd"):  # rounded to 0 or not; the log has it
                value = "unknown" if value is None else None
            if value and isinstance(value, list):
                rows += [f"{name}: {json.dumps(item)}\n" for item in value]
            elif value:
                rows.append(f"{name}: {json.dumps(value)}\n")
        return rows

    def plain(self, text: str) -> str:
        """The text without what differs from run to run: times, ids and the order in
        which shards come back."""
        for pattern, plain in (
            (r"\033\[[\d;]*m", ""),
            (" [\u2022\u2013] ", ", "),
            (re.escape(str(self.where)), "..."),
            (r"/tmp/ramjet-[^/]+/repo-\w+", ""),
            (r"\b(sb|im|ta)-[0-9a-f]{12}\b", r"\1"),
            (r"test-\d{8}-\d{6}-\w{8}|stress-\w{8}", "run"),
            (r"\b[0-9a-f]{40}\b|(?<=at )[0-9a-f]{7}\b", "<commit>"),
            (r'(seconds"?|cost_usd"?|hourly_rate_usd"?): [\d.e-]+', r"\1: <n>"),
            (r"(shard[-\" :]+)\d+", r"\1<n>"),
            (r"\b\d+ (s|min)\b|\dm \d\ds", "<t>"),
            (r"(?<=which has ).*", "<versions>"),
            (r"\$[\d.]+", "$<n>"),
            (r"ramjet \d\d:\d\d:\d\d +", ""),
            (r"(?m)^info   (collecting|testing|no container).*\n", ""),
            (r"(?m) +$", ""),
        ):
            text = re.sub(pattern, plain, text)
        one = r"(?:error|warn) (?:failed|flaky|missing|shard).*\n(?:error(?:   .*)?\n)*"
        by_name = lambda found: "".join(sorted(re.findall(one, found[0])))  # noqa: E731
        return re.sub(f"(?:{one})+", by_name, text)


# Each test is a dozen processes that import torch, and CI has other files beside it
POOL = ThreadPoolExecutor(max(len(os.sched_getaffinity(0)) // 2, 1))


PICKED: list[str] = []  # the tests that pytest has picked, if it runs them


@pytest.fixture(autouse=True, scope="module")
def picked(request: Any) -> None:
    PICKED[:] = [item.name for item in request.session.items]


def together(cls: type[TestCase]) -> type[TestCase]:
    """Run the tests of a class at once, as far as the cores go: those that pytest has
    picked, or that the command line names. One after the other with unittest's -k, with
    EXPECTTEST_ACCEPT, which edits this file, and in each process of pytest-xdist."""
    names = [name for name in vars(cls) if name.startswith("test_")]
    asked = [n for n in names if any(re.search(rf"\b{n}$", arg) for arg in sys.argv)]
    some = any(arg.startswith("-k") for arg in sys.argv)
    single = not {"EXPECTTEST_ACCEPT", "PYTEST_XDIST_WORKER"}.isdisjoint(os.environ)
    bodies = {name: getattr(cls, name) for name in names}
    started: dict[str, Any] = {}

    def run(self: Any, name: str) -> None:
        check_if_enable(cls(name))  # CI may have disabled it, which only its setUp says
        bodies[name](self)

    def result(name: str) -> Callable[[Any], None]:
        def test(self: Any) -> None:
            rest = PICKED or ([] if some else asked or names)
            for each in (name, *([] if single else rest)):
                if each in bodies and each not in started:
                    started[each] = POOL.submit(run, self, each)
            first, started[name] = started[name], None
            # If this is not the first time, pytest runs it again in this process
            first.result() if first else run(self, name)

        test.__doc__ = bodies[name].__doc__
        return test

    for name in names:
        setattr(cls, name, result(name))
    return cls


@together
class TestRamjet(TestCase):
    hw_classification = HardwareClassification.GENERIC
    maxDiff = None

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        # A shell has Ctrl-C ignored in what it starts in the background, and so would ramjet
        signal.signal(signal.SIGINT, signal.default_int_handler)

    @classmethod
    def tearDownClass(cls) -> None:
        # What nothing waits for, as when a test that failed is tried again
        POOL.shutdown(cancel_futures=True)
        super().tearDownClass()

    def place(self, files: dict[str, str], **limits: int) -> Place:
        where = tempfile.TemporaryDirectory()
        self.addClassCleanup(where.cleanup)
        return Place(Path(where.name).resolve(), files, **limits)

    def test_directory(self) -> None:
        """A directory with every way for a test, a file and a process to end."""
        place = self.place(FILES)
        place.env["LOCAL_OLD_SDK"] = "1"  # which limits containers by another call
        self.assertExpectedInline(
            place.ramjet("test", "test/"),
            """\
$ ramjet test test/
warn building cold pytorch: no build image for this build config
info builder: saving the build image
error collecting test/nn/test_import.py failed: python exited with 1
Traceback (most recent call last):
  File ".../modal/ta/pytorch/test/nn/test_import.py", line 1, in <module>
    import no_such_module
ModuleNotFoundError: No module named 'no_such_module'
info left out 1 file that run_test.py doesn't run on a CPU container
error failed: test/nn/test_crash.py::TestCrash::test_crash
error   exit code -11 (SIGSEGV)
error failed: test/nn/test_fails.py::TestFails::test_fails
error   AssertionError: one
error failed: test/nn/test_setup.py::TestSetup::test_error
error   RuntimeError: no fixture
error failed: test/nn/test_xpass.py::TestXpass::test_xpass
error   Unexpected success
error failed: test/test_cuda_primary_ctx.py::TestEach::test_two
error   AssertionError: two
error failed: test/test_many.py::test_better
error
error failed: test/test_many.py::test_broken
error   RuntimeError: no fixture
warn flaky: test/nn/test_flaky.py::TestFlaky::test_flaky
info ~$<n> for 27 tests in <t>:
                      18 passed, 1 flaky, 1 xfailed
                      4 FAILED, 1 ERROR, 1 CRASHED, 1 XPASSED
                 Logs .../run
                Modal https://modal.example/ap-1
exit_code: 1
tests: 27
seconds: <n>
outcomes: {"passed": 18, "flaky": 1, "xfailed": 1, "failed": 4, "error": 1, "crashed": 1, "xpassed": 1}
failures: {"nodeid": "test/test_cuda_primary_ctx.py::TestEach::test_two", "outcome": "failed", "message": "AssertionError: two", "log": ".../run/shard-<n>.log"}
failures: {"nodeid": "test/nn/test_fails.py::TestFails::test_fails", "outcome": "failed", "message": "AssertionError: one", "log": ".../run/shard-<n>.log"}
failures: {"nodeid": "test/test_many.py::test_broken", "outcome": "error", "message": "RuntimeError: no fixture", "log": ".../run/shard-<n>.log"}
failures: {"nodeid": "test/test_many.py::test_better", "outcome": "xpassed", "message": "", "log": ".../run/shard-<n>.log"}
failures: {"nodeid": "test/nn/test_crash.py::TestCrash::test_crash", "outcome": "crashed", "message": "exit code -11 (SIGSEGV)", "log": ".../run/shard-<n>.log"}
failures: {"nodeid": "test/nn/test_setup.py::TestSetup::test_error", "outcome": "failed", "message": "RuntimeError: no fixture", "log": ".../run/shard-<n>.log"}
failures: {"nodeid": "test/nn/test_xpass.py::TestXpass::test_xpass", "outcome": "failed", "message": "Unexpected success", "log": ".../run/shard-<n>.log"}
flaky: "test/nn/test_flaky.py::TestFlaky::test_flaky"
not_collected: {"target": "test/nn/test_import.py", "status": "failed", "reason": "python exited with 1", "diagnostic": "Traceback (most recent call last):\\n  File \\".../modal/ta/pytorch/test/nn/test_import.py\\", line 1, in <module>\\n    import no_such_module\\nModuleNotFoundError: No module named 'no_such_module'\\n"}
excluded: {"file": "test/distributed/test_distributed_spawn.py", "reason": "run_test.py runs it with test_distributed, which ramjet can't"}
logs: ".../run"
modal: "https://modal.example/ap-1"
exit 1
""",
        )
        self.assertEqual(
            " ".join(place.document),
            "exit_code tests seconds cost_usd cost_incomplete build_cost_usd outcomes "
            "failures flaky shard_errors not_collected excluded logs modal",
        )

    def test_names(self) -> None:
        """Tests by name run without a listing, but for one that can be several. One of a
        device that is all there is to run is all that its file makes, if that has it."""
        place = self.place(FILES)
        fine = "test/test_fine.py::TestFine"
        flaky = "test/nn/test_flaky.py::TestFlaky::test_flaky"
        device = "test/test_device.py::TestDeviceCPU"
        names = f"{device}::test_dev_cpu", f"{device}::test_other_cpu", flaky
        names += (
            f"{fine}::test_pass",
            f"{fine}::test_absent",
            "test/test_many.py::test_many",
        )
        said = place.ramjet("test", *names)
        self.assertExpectedInline(
            said,
            """\
$ ramjet test test/test_device.py::TestDeviceCPU::test_dev_cpu test/test_device.py::TestDeviceCPU::test_other_cpu test/nn/test_flaky.py::TestFlaky::test_flaky test/test_fine.py::TestFine::test_pass test/test_fine.py::TestFine::test_absent test/test_many.py::test_many
warn building cold pytorch: no build image for this build config
info builder: saving the build image
error missing: test/test_fine.py::TestFine::test_absent
error   no test has this name
warn flaky: test/nn/test_flaky.py::TestFlaky::test_flaky
info ~$<n> for 6 tests in <t>:
                      5 passed, 1 flaky
                 Logs .../run
                Modal https://modal.example/ap-1
exit_code: 1
tests: 6
seconds: <n>
outcomes: {"passed": 5, "flaky": 1}
flaky: "test/nn/test_flaky.py::TestFlaky::test_flaky"
not_collected: {"target": "test/test_fine.py::TestFine::test_absent", "status": "missing", "reason": "no test has this name", "diagnostic": ""}
logs: ".../run"
modal: "https://modal.example/ap-1"
exit 1
""",
        )
        said = place.ramjet(
            "test", "test/test_cuda_primary_ctx.py::TestEach::test_exit"
        )
        self.assertExpectedInline(
            said,
            """\
$ ramjet test test/test_cuda_primary_ctx.py::TestEach::test_exit
info not building pytorch: no changes since last build
error shard <n>: test_cuda_primary_ctx failed, and no test of it failed, see .../run/shard-<n>.log
info ~$<n> for 1 test in <t>:
                      1 passed
                      1 SHARD ERROR
                 Logs .../run
                Modal https://modal.example/ap-1
exit_code: 1
tests: 1
seconds: <n>
outcomes: {"passed": 1}
shard_errors: {"shard": <n>, "reason": "failed_file", "exit_code": 1, "file": "test_cuda_primary_ctx", "message": "test_cuda_primary_ctx failed, and no test of it failed", "log": ".../run/shard-<n>.log"}
logs: ".../run"
modal: "https://modal.example/ap-1"
exit 1
""",
        )
        said = place.ramjet("test", "test/test_device.py::TestLate::test_dev_cpu")
        self.assertExpectedInline(
            said,
            """\
$ ramjet test test/test_device.py::TestLate::test_dev_cpu
info not building pytorch: no changes since last build
info ~$<n> for 1 test in <t>:
                      1 passed
                 Logs .../run
                Modal https://modal.example/ap-1
tests: 1
seconds: <n>
outcomes: {"passed": 1}
logs: ".../run"
modal: "https://modal.example/ap-1"
exit 0
""",
        )
        # You may move the file away while a build runs
        place.write("torch/csrc/built.cpp", "int again;\n")
        away = {"LOCAL_GONE": str(place.root / "test/test_device.py")}
        alone = f"{device}::test_dev_cpu"
        self.assertIn("exit 0", place.ramjet("test", alone, PYTORCH_ALONE="1", **away))
        # Repeated on request, it may not fail once
        again = "--", "--flake-finder", "--flake-runs=2"
        self.assertExpectedInline(
            place.ramjet("test", flaky, *again),
            """\
$ ramjet test test/nn/test_flaky.py::TestFlaky::test_flaky -- --flake-finder --flake-runs=2
info not building pytorch: build not affected by 1 changed file
error failed: test/nn/test_flaky.py::TestFlaky::test_flaky
error   AssertionError: False is not true : the first time
info ~$<n> for 1 test in <t>:
                      1 FAILED
                 Logs .../run
                Modal https://modal.example/ap-1
exit_code: 1
tests: 1
seconds: <n>
outcomes: {"failed": 1}
failures: {"nodeid": "test/nn/test_flaky.py::TestFlaky::test_flaky", "outcome": "failed", "message": "AssertionError: False is not true : the first time", "log": ".../run/shard-<n>.log"}
logs: ".../run"
modal: "https://modal.example/ap-1"
exit 1
""",
        )
        # The process of a test runs that one alone, whatever else you hand pytest
        each = "test_cuda_primary_ctx.py"
        place.ramjet("test", f"test/{each}", "--", f"{each}::TestEach::test_one")
        self.assertEqual(place.document["outcomes"]["passed"], 2)
        # A file that can't be imported without its other tests gets them all, but one that
        # dies does not get to start again
        tests = "def test_one(self, device): pass\ndef test_two(self, device): pass"
        make = "instantiate_device_type_tests(TestNeeds, globals())"
        dies = "if not Path('died').exists(): Path('died').touch(); os.kill(os.getpid(), 9)"
        for after, end in (("TestNeedsCPU.test_two_cpu", "0"), (dies, "1")):
            needs = script("TestNeeds", tests, f"{make}\n{after}")
            place.write("test/test_needs.py", needs)
            one = place.ramjet("test", "test/test_needs.py::TestNeedsCPU::test_one_cpu")
            self.assertIn(f"\nexit {end}\n", one)

    def test_backends(self) -> None:
        """In a file that run_test.py runs on each distributed backend, a test that fails on
        one has failed, though it is then skipped there and passes on the next. A name that
        the first one has no test for may be one of the next, where the file breaks. A test
        that one has and never runs did not run. One that it lacks runs once on another."""
        once = """
        def test_once(self):
            mark = Path(os.environ["BACKEND"])
            if mark.exists(): self.skipTest("the second time")
            mark.touch()
            self.assertNotEqual(mark, Path("test"))

        def test_twice(self): pass

        if os.environ.get("BACKEND") == "gloo":
            def test_gloo(self): pass
        elif os.environ.get("BACKEND") == "test":  # some builds have more than these two
            def test_other(self): Path("other").touch(exist_ok=False)
        """
        ends = """import os, pytest
def end(when):
    if f"{os.environ['BACKEND']} {when}" == os.environ.get("PYTORCH_ENDS"): pytest.exit("early", 0)
def pytest_configure(): end("at once")
def pytest_collectstart(): end("as it collects")
def pytest_runtestloop(): end("before its tests")"""
        breaks = "assert os.environ['BACKEND'] != 'gloo'"
        spawn = "test/distributed/test_distributed_spawn.py"
        other = "test/distributed/algorithms/quantization/test_quantization.py"
        fine = script("TestFirst", "def test_a(self): pass", breaks)
        files = {spawn: script("TestOnce", once), other: fine}
        place = self.place({**files, "test/distributed/conftest.py": ends})
        names = f"{other}::TestFirst::test_a", f"{other}::TestGloo::test_a"
        said = place.ramjet("test", f"{spawn}::TestOnce::test_once", *names)
        self.assertIn('\noutcomes: {"failed": 1, "not_run": 2}\n', said)
        self.assertIn("\nexit 1\n", said)
        # With the backend on which pytest ends early, and when
        for name, early in (
            ("twice", "gloo at once"),
            ("twice", "gloo as it collects"),
            ("gloo", "gloo before its tests"),
            ("other", ""),
        ):
            name = f"{spawn}::TestOnce::test_{name}"
            said = place.ramjet("test", name, PYTORCH_ENDS=early)
            how, code = ("not_run", 1) if early else ("passed", 0)
            self.assertIn(f'\noutcomes: {{"{how}": 1}}\n', said)
            self.assertIn(f"\nexit {code}\n", said)
            self.assertNotIn("Modal lost", said)
        # ramjet can't run such a file whole
        said = place.ramjet("test", "--list", spawn)
        self.assertIn('"status": "excluded"', said)
        self.assertIn("\nexit 1\n", said)

    def test_lists(self) -> None:
        """--list says what would run: of a class, a filter, a file and a name in it."""
        ends = "import pytest\ndef pytest_collection_modifyitems(): pytest.exit('x', 0)"
        early = {"test/early/conftest.py": ends, "test/early/test_early.py": SMALL}
        place, fine = self.place(FILES | early), "test/test_fine.py"
        said = place.ramjet(
            "test", "--list", f"{fine}::TestFine", "test/nn/test_serial.py"
        )
        self.assertExpectedInline(
            said,
            """\
$ ramjet test --list test/test_fine.py::TestFine test/nn/test_serial.py
warn building cold pytorch: no build image for this build config
info builder: saving the build image
tests: 6
seconds: <n>
estimate: {"seconds": <n>, "cost_usd": <n>, "containers": 2}
shards: {"seconds": <n>, "pool": "pool", "collected": true, "tests": ["test/test_fine.py::TestFine::test_named_a::b", "test/test_fine.py::TestFine::test_named_plain", "test/test_fine.py::TestFine::test_pass", "test/test_fine.py::TestFine::test_xfail", "test/nn/test_serial.py::TestSerial::test_shared"]}
shards: {"seconds": <n>, "pool": "solo", "collected": true, "tests": ["test/nn/test_serial.py::TestSerial::test_alone"]}
modal: "https://modal.example/ap-1"
exit 0
""",
        )
        names = f"{fine}::TestFine::test_pass", f"{fine}::TestFine::test_absent"
        names += ("test/nn/test_silent.py::TestSilent::test_pass",)
        said = place.ramjet("test", "--list", fine, *names, "--", "-k", "pass or xfail")
        self.assertExpectedInline(
            said,
            """\
$ ramjet test --list test/test_fine.py test/test_fine.py::TestFine::test_pass test/test_fine.py::TestFine::test_absent test/nn/test_silent.py::TestSilent::test_pass -- -k pass or xfail
info not building pytorch: no changes since last build
error collecting test/nn/test_silent.py::TestSilent::test_pass failed: could not be checked: it started no pytest
error collecting test/test_fine.py::TestFine::test_absent failed: no test has this name
exit_code: 1
tests: 2
seconds: <n>
estimate: {"seconds": <n>, "cost_usd": <n>, "containers": 1}
shards: {"seconds": <n>, "pool": "pool", "collected": true, "tests": ["test/test_fine.py::TestFine::test_pass", "test/test_fine.py::TestFine::test_xfail"]}
not_collected: {"target": "test/nn/test_silent.py::TestSilent::test_pass", "status": "unchecked", "reason": "could not be checked: it started no pytest", "diagnostic": ""}
not_collected: {"target": "test/test_fine.py::TestFine::test_absent", "status": "missing", "reason": "no test has this name", "diagnostic": ""}
modal: "https://modal.example/ap-1"
exit 1
""",
        )
        # Each test then gets a process of its own, which has the listing's options too
        said = place.ramjet(
            "test", "--list", "--no-periodic", "test/test_many.py", "--", "--subprocess"
        )
        self.assertExpectedInline(
            said,
            """\
$ ramjet test --list --no-periodic test/test_many.py -- --subprocess
info not building pytorch: no changes since last build
tests: 4
seconds: <n>
estimate: {"seconds": <n>, "cost_usd": <n>, "containers": 1}
shards: {"seconds": <n>, "pool": "pool", "collected": true, "tests": ["test/test_many.py::test_many[1]", "test/test_many.py::test_many[2]", "test/test_many.py::test_broken", "test/test_many.py::test_better"]}
modal: "https://modal.example/ap-1"
exit 0
""",
        )
        # Your arguments can make pytest name the file's tests otherwise, or list others,
        # but a test more changes nothing. And a hook can end it early, as if all were well
        early, other = "test/early/test_early.py", "--pytest-single-test=test_many.py"
        device, late = "test/test_device.py", "test_device.py::TestLate::test_dev_cpu"
        for end, path, *more in (
            (1, fine, "-c/dev/null"),
            (1, fine, other),
            (1, early),
            (0, f"{device}::TestDeviceCPU", late),
        ):
            said = place.ramjet("test", "--list", path, "--", *more)
            self.assertIn(f"\nexit {end}\n", said)
        named = f"{device}::TestDeviceCPU::test_dev_cpu"
        said = place.ramjet("--gpu", "L4", "test", "--list", device, named, "test/nn")
        self.assertExpectedInline(
            said,
            """\
$ ramjet --gpu L4 test --list test/test_device.py test/test_device.py::TestDeviceCPU::test_dev_cpu test/nn
warn building cold pytorch: no build image for this build config
info builder: saving the build image
info env: PYTORCH_TESTING_DEVICE_ONLY_FOR=cuda
                           PYTORCH_TEST_EXCLUDE_HW_CLASSIFICATION=GENERIC
error collecting test/nn/test_import.py failed: python exited with 1
Traceback (most recent call last):
  File ".../modal/ta/pytorch/test/nn/test_import.py", line 1, in <module>
    import no_such_module
ModuleNotFoundError: No module named 'no_such_module'
exit_code: 1
tests: 11
seconds: <n>
estimate: {"seconds": <n>, "cost_usd": <n>, "containers": 2}
shards: {"seconds": <n>, "pool": "pool", "collected": true, "tests": ["test/nn/test_crash.py::TestCrash::test_a", "test/nn/test_crash.py::TestCrash::test_crash", "test/nn/test_crash.py::TestCrash::test_z", "test/nn/test_fails.py::TestFails::test_fails", "test/nn/test_fails.py::TestFails::test_later", "test/nn/test_flaky.py::TestFlaky::test_flaky"]}
shards: {"seconds": <n>, "pool": "pool", "collected": true, "tests": ["test/nn/test_serial.py::TestSerial::test_shared", "test/nn/test_setup.py::TestSetup::test_error", "test/nn/test_xpass.py::TestXpass::test_xpass"]}
shards: {"seconds": <n>, "pool": "solo", "collected": true, "tests": ["test/nn/test_serial.py::TestSerial::test_alone"]}
shards: {"seconds": <n>, "pool": "pool", "collected": true, "tests": ["test/test_device.py::TestDeviceCPU::test_dev_cpu"]}
not_collected: {"target": "test/nn/test_import.py", "status": "failed", "reason": "python exited with 1", "diagnostic": "Traceback (most recent call last):\\n  File \\".../modal/ta/pytorch/test/nn/test_import.py\\", line 1, in <module>\\n    import no_such_module\\nModuleNotFoundError: No module named 'no_such_module'\\n"}
modal: "https://modal.example/ap-1"
exit 1
""",
        )
        # With --subprocess nothing but ramjet says that pytest knows no such option, or
        # that a class of the file can't be collected
        unused = "\n    @pytest.mark.parametrize('n', [1])\n    def test_b(self): pass"
        half = script("TestHalf", "def test_a(self): pass", f"class TestBad:{unused}")
        place.write("test/test_half.py", f"import pytest\n{half}")
        for path, *wrong in ((fine, "--max-fail=1"), ("test/test_half.py",)):
            said = place.ramjet("test", "--list", path, "--", "--subprocess", *wrong)
            self.assertIn("\nexit 1\n", said)

    def test_worktree(self) -> None:
        """Edits, new files and deletions reach the containers, but not the commits that
        led to them. A file that the build reads builds."""
        place = self.place({**FILES, "test/note.txt": "old\n"})
        place.write(".git/info/exclude", "*.mine\n")
        place.write("test/password.mine", "")  # not sent, or ramjet would say so
        # What the first of two commits adds, the second takes back
        place.write("test/mistake.txt", "a password\n")
        yours = []
        for change in (["add"], ["rm", "-q"]):
            place.git(*change, "test/mistake.txt")
            place.git("commit", "-q", "-m", "yours")
            yours.append(place.git("rev-parse", "HEAD"))
        yours.append(place.git("rev-parse", "HEAD^:test/mistake.txt"))
        show = "bash", "-c", "cat test/note.txt; ls test/test_fine.py; exit 3"
        self.assertExpectedInline(
            place.ramjet("run", *show),
            """\
$ ramjet run bash -c cat test/note.txt; ls test/test_fine.py; exit 3
warn building cold pytorch: no build image for this build config
info builder: saving the build image
info sandbox sb (new): $<n>/h, no GPU, 8 cores, 64 GiB
old
test/test_fine.py
exit 3
""",
        )
        place.write("test/note.txt", "edited\n")
        (place.root / "test/test_fine.py").unlink()
        self.assertExpectedInline(
            place.ramjet("run", *show),
            """\
$ ramjet run bash -c cat test/note.txt; ls test/test_fine.py; exit 3
info not building pytorch: build not affected by 2 changed files
info sandbox sb (warm): $<n>/h, no GPU, 8 cores, 64 GiB
edited
ls: cannot access 'test/test_fine.py': No such file or directory
exit 3
""",
        )
        (lock,) = place.where.glob("tmp/ramjet-*/*/runner-no-gpu-*.lock")
        with open(lock) as busy:
            fcntl.flock(busy, fcntl.LOCK_EX)
            self.assertExpectedInline(
                place.ramjet("run", "true"),
                """\
$ ramjet run true
info not building pytorch: build not affected by 2 changed files
warn warm sandbox sb is busy
info sandbox sb (new): $<n>/h, no GPU, 8 cores, 64 GiB
exit 0
""",
            )

        def up() -> list[Path]:
            boxes = [box for box in place.where.glob("modal/sb-*") if box.is_dir()]
            return [box for box in boxes if not (box / "ended").exists()]

        (warm,) = up()
        (warm / "ended").touch()
        self.assertIn("sandbox sb (new)", place.ramjet("run", "true"))
        sees = """
        def test_edit(self): self.assertEqual(Path("note.txt").read_text(), "edited\\n")

        def test_gone(self): self.assertFalse(Path("test_fine.py").exists())
        """
        place.write("test/nn/test_new.py", script("TestNew", sees))
        said = place.ramjet("test", "test/nn/test_new.py")
        self.assertExpectedInline(
            said,
            """\
$ ramjet test test/nn/test_new.py
info including 1 untracked file(s): test/nn/test_new.py
info not building pytorch: build not affected by 3 changed files
info ~$<n> for 2 tests in <t>:
                      2 passed
                 Logs .../run
                Modal https://modal.example/ap-1
tests: 2
seconds: <n>
outcomes: {"passed": 2}
logs: ".../run"
modal: "https://modal.example/ap-1"
exit 0
""",
        )
        place.write("torch/csrc/built.cpp", "int changed;\n")
        said = place.ramjet("run", "cat", "../../torch/csrc/built.cpp", cwd="test/nn")
        self.assertExpectedInline(
            said,
            """\
$ ramjet run cat ../../torch/csrc/built.cpp
info including 1 untracked file(s): test/nn/test_new.py
info building pytorch: build affected by torch/csrc/built.cpp
info builder: saving the build image
info sandbox sb (new): $<n>/h, no GPU, 8 cores, 64 GiB
int changed;
exit 0
""",
        )
        self.assertEqual(len(up()), 1)  # the one with the older build has ended
        clones = [*place.where.glob("modal/im-*/pytorch")]
        self.assertGreater(len(clones), 1)
        for clone, name in itertools.product(clones, yours):
            with self.assertRaises(subprocess.CalledProcessError):
                place.git("-C", str(clone), "cat-file", "-e", name.strip())
        # A builder starts small, and everything ends by itself
        self.assertExpectedInline(
            (place.where / "modal/asked").read_text(),
            """\
sandbox cpu=(8, 64) memory=(32768, 344064) timeout=14400
sandbox cpu=8 idle_timeout=300 memory=65536 timeout=86400
sandbox cpu=8 idle_timeout=300 memory=65536 timeout=86400
sandbox cpu=8 idle_timeout=300 memory=65536 timeout=86400
class cpu=8 memory=32768 scaledown_window=15 timeout=3000
class cpu=8 memory=32768 scaledown_window=15 timeout=3000
sandbox cpu=(4, 64) memory=(8192, 344064) timeout=14400
sandbox cpu=8 idle_timeout=300 memory=65536 timeout=86400
""",
        )

    def test_refusals(self) -> None:
        """What ramjet refuses before it asks Modal for anything."""
        place = self.place({"test/test_small.py": SMALL})
        said = [
            place.ramjet("test", "test/no_such.py"),
            place.ramjet("test", "test/conftest.py"),
            place.ramjet("test", "test/test_small.py::"),
            place.ramjet("test", "test/test_small.py", PYTORCH_COLLECT_EXPECT="1"),
            place.ramjet("--build-cuda", "1.0", "run", "true"),
            place.ramjet("--python-version", "2.7", "run", "true"),
            place.ramjet("--gpu", "H100", "run", "true"),
            place.ramjet("--gpu", "L4", "run", "true", TORCH_CUDA_ARCH_LIST="7.5"),
            place.ramjet("--log-level", "error", "--gpu", "T4", "run", "true"),
        ]
        place.git("remote", "set-url", "origin", "https://github.com/me/pytorch")
        said.append(place.ramjet("run", "true"))
        place.write("test/.env", "secret\n")
        said.append(place.ramjet("run", "true"))
        self.assertExpectedInline(
            "".join(said),
            """\
$ ramjet test test/no_such.py
error test/no_such.py is not a test file or directory that run_test.py runs
error with pytest instead: python -m tools.ramjet run pytest test/no_such.py
exit 1
$ ramjet test test/conftest.py
error test/conftest.py is not a test file or directory that run_test.py runs
error with pytest instead: python -m tools.ramjet run pytest test/conftest.py
exit 1
$ ramjet test test/test_small.py::
error test/test_small.py:: names no test after '::'
exit 1
$ ramjet test test/test_small.py
error ramjet test can't run with PYTORCH_COLLECT_EXPECT=1: a failing test would pass, as the new expectation
exit 1
$ ramjet --build-cuda 1.0 run true
error no CI image for --build-cuda 1.0 at <commit>, which has <versions>
exit 1
$ ramjet --python-version 2.7 run true
error no --python-version 2.7 at <commit>, which has <versions>
exit 1
$ ramjet --gpu H100 run true
error Modal's rate card has no GPU named h100
exit 1
$ ramjet --gpu L4 run true
error a build for 7.5 can't run on L4, sm_89
error pick another --build-cuda or TORCH_CUDA_ARCH_LIST
exit 1
$ ramjet --log-level error --gpu T4 run true
exit 0
$ ramjet run true
error no git remote points at github.com/pytorch/pytorch
exit 1
$ ramjet run true
error refusing to sync untracked secret file(s) to Modal: test/.env (remove them or add them to .gitignore)
exit 1
""",
        )

    def test_history(self) -> None:
        """A run knows how long the tests of a file took in the one before it, on the same
        kind of machine and with the same settings. On a terminal it shows how far it is."""
        # What the file starts as it is listed ends with that. The kernel cuts its name
        # after 15 bytes, here in the middle of a character
        starts = """left, name = Path("left"), "a" * 14 + chr(233)
if "--collect-only" in sys.argv:
    os.symlink("/bin/sleep", name)
    process = subprocess.Popen([f"./{name}", "600"], start_new_session=True)
    left.write_text(f"{process.pid}")"""
        tests = """
        def test_a(self): time.sleep(8)

        def test_b(self):
            process = Path("/proc", left.read_text(), "cmdline")
            self.assertFalse(process.exists() and process.read_text())
        """
        slow = script("TestSlow", tests, starts)
        place = self.place({"test/test_slow.py": slow, "test/test_small.py": SMALL})

        def estimate(*options: str, **env: str) -> int:
            place.ramjet(*options, "test", "--list", "test/test_slow.py", **env)
            return place.document["estimate"]["seconds"]

        first = estimate()
        shown = place.on_terminal("test", "test/test_slow.py")
        for row in (
            r"collecting 0% . 0/1 file . 1/1 container . 0:\d\d",
            r"testing 0% . 0/2 tests . 1/1 container . 0:\d\d",
            r" CPU \(1\.1\) 0:\d\d \[0/2\] test_slow\.py::TestSlow::test_a",
            r"2 passed",
        ):
            self.assertTrue(re.search(row, shown), row)
        (kept,) = place.where.rglob("ramjet-timings/**/*.json.gz")
        saved = json.loads(gzip.decompress(kept.read_bytes()))
        self.assertEqual(saved["user"], {"name": "someone", "id": "us-1"})
        passed = [*saved["passed_ms"]]
        self.assertEqual(passed, ["TestSlow::test_a", "TestSlow::test_b"])
        place.ramjet("test", "test/test_slow.py", "--", "--setup-only")
        self.assertEqual(place.document["outcomes"]["skipped"], 2)  # pytest calls none
        self.assertLess(first + 1, estimate())
        without = {"PYTORCH_TEST_EXCLUDE_HW_CLASSIFICATION": "GENERIC"}
        self.assertLess(first + 1, estimate(**without))  # as in a directory on a GPU
        self.assertEqual(first, estimate("--cpu", "4"))
        self.assertEqual(first, estimate(PYTORCH_TEST_WITH_SLOW="1"))
        # So does a test that you name, alone and beside a file, which is listed
        small, named = "test/test_small.py", "test/test_slow.py::TestSlow::test_a"
        for paths in ([named], [small, named]):
            place.ramjet("test", "--list", *paths)
            self.assertLess(first + 1, place.document["estimate"]["seconds"])
        # A run of a class adds nothing, nor does one with a filter
        for some in ([f"{small}::TestSmall"], [small, "--", "-vk", "TestSmall"]):
            place.ramjet("test", *some)
            self.assertEqual(place.document["outcomes"]["passed"], 2)
        self.assertEqual([*place.where.rglob("ramjet-timings/**/*.json.gz")], [kept])

    def test_hang(self) -> None:
        """A test that hangs is ended, and so is a file that never does, or never starts."""
        place = self.place(HANGS, TEST_TIMEOUT_SECONDS=20)
        # More MiB than its container asks for, and nearly all of its GPU's
        place.env |= {"LOCAL_IN_USE": "40960", "LOCAL_GPU_MIB": "22000"}
        late = "test/test_late.py::TestLate::test_crash"
        self.assertExpectedInline(
            place.ramjet("--gpu", "L4", "test", "test/nn", late),
            """\
$ ramjet --gpu L4 test test/nn test/test_late.py::TestLate::test_crash
warn building cold pytorch: no build image for this build config
info builder: saving the build image
info env: PYTORCH_TESTING_DEVICE_ONLY_FOR=cuda
                           PYTORCH_TEST_EXCLUDE_HW_CLASSIFICATION=GENERIC
error failed: test/nn/test_hang.py::TestHang::test_hang
error   timed out after 20s
error failed: test/test_late.py::TestLate::test_crash
error   exit code -11 (SIGSEGV)
error shard <n>: nothing moved for 20s in nn/test_exit, see .../run/shard-<n>.log
error shard <n>: nothing moved for 20s in test_late, see .../run/shard-<n>.log
warn 2 shards used more than a container's 16 GiB of memory
                      shard <n> the most, 40.0 GiB: see --memory
warn 2 shards used more than a container's 20.7 GiB of GPU memory
                      shard <n> the most, 21.5 GiB: see --cpu
info ~$<n> for 5 tests in <t>:
                      3 passed
                      1 CRASHED, 1 TIMED OUT, 2 SHARD ERRORS
                 Logs .../run
                Modal https://modal.example/ap-1
exit_code: 1
tests: 5
seconds: <n>
outcomes: {"passed": 3, "crashed": 1, "timed_out": 1}
failures: {"nodeid": "test/nn/test_hang.py::TestHang::test_hang", "outcome": "timed_out", "message": "timed out after 20s", "log": ".../run/shard-<n>.log"}
failures: {"nodeid": "test/test_late.py::TestLate::test_crash", "outcome": "crashed", "message": "exit code -11 (SIGSEGV)", "log": ".../run/shard-<n>.log"}
shard_errors: {"shard": <n>, "reason": "stalled", "exit_code": null, "file": "nn/test_exit", "message": "nothing moved for 20s in nn/test_exit", "log": ".../run/shard-<n>.log"}
shard_errors: {"shard": <n>, "reason": "stalled", "exit_code": null, "file": "test_late", "message": "nothing moved for 20s in test_late", "log": ".../run/shard-<n>.log"}
logs: ".../run"
modal: "https://modal.example/ap-1"
exit 1
""",
        )

        logs = place.where.glob("tmp/ramjet-*/*/test-*/shard-*.log")
        said = (
            "[ramjet] timed out after 20s: test/nn/test_hang.py::TestHang::test_hang\n"
        )
        self.assertIn(said, "".join(path.read_text() for path in logs))

    def test_limit(self) -> None:
        """A shard that is out of time is ended, with every process that it started, and
        what it did since the last look at it still counts."""
        limits = {"SLOW_GIVE_UP_SECONDS": 40, "TELL_SECONDS": 60}
        place = self.place({"test/test_long.py": LONG}, **limits)
        self.assertExpectedInline(
            place.ramjet("test", "test/test_long.py", PYTORCH_TEST_WITH_SLOW="1"),
            """\
$ ramjet test test/test_long.py
warn building cold pytorch: no build image for this build config
info builder: saving the build image
info env: PYTORCH_TEST_WITH_SLOW=1
error shard <n>: 2 tests didn't run, see .../run/shard-<n>.log
error shard <n>: ended at the shard's limit of 40s, see .../run/shard-<n>.log
info ~$<n> for 4 tests in <t>:
                      2 passed
                      2 NOT RUN, 1 SHARD ERROR
                 Logs .../run
                Modal https://modal.example/ap-1
exit_code: 1
tests: 4
seconds: <n>
outcomes: {"passed": 2, "not_run": 2}
failures: {"nodeid": "test/test_long.py::TestLong::test_long", "outcome": "not_run", "message": "its shard was ended at its limit of 40s", "log": ".../run/shard-<n>.log"}
failures: {"nodeid": "test/test_long.py::TestLong::test_z", "outcome": "not_run", "message": "its shard was ended at its limit of 40s", "log": ".../run/shard-<n>.log"}
shard_errors: {"shard": <n>, "reason": "gave_up", "exit_code": null, "file": null, "message": "ended at the shard's limit of 40s", "log": ".../run/shard-<n>.log"}
logs: ".../run"
modal: "https://modal.example/ap-1"
exit 1
""",
        )
        self.assertEqual(place.processes(), [])

    def test_lost_container(self) -> None:
        """A container that dies loses its shard, and not the run."""
        place = self.place({"test/test_gone.py": GONE, "test/test_small.py": SMALL})
        names = (
            "test/test_gone.py::TestGone::test_gone",
            "test/test_small.py::TestSmall::test_a",
        )
        self.assertExpectedInline(
            place.ramjet("test", *names),
            """\
$ ramjet test test/test_gone.py::TestGone::test_gone test/test_small.py::TestSmall::test_a
warn building cold pytorch: no build image for this build config
info builder: saving the build image
error Modal lost a shard: Error('the container died')
info ~$<n> for 2 tests in <t>:
                      1 passed
                      1 NOT RUN
                 Logs .../run
                Modal https://modal.example/ap-1
exit_code: 1
tests: 2
seconds: <n>
outcomes: {"passed": 1, "not_run": 1}
failures: {"nodeid": "test/test_gone.py::TestGone::test_gone", "outcome": "not_run", "message": "its shard did not come back", "log": null}
logs: ".../run"
modal: "https://modal.example/ap-1"
exit 1
""",
        )
        # One that dies as it lists a file fails the run, though the rest passes
        kill = "os.kill(int(os.environ['LOCAL_PID']), signal.SIGKILL)"
        place.write("test/test_lost.py", f"{HEAD}\n{kill}\n{TAIL}")
        said = place.ramjet("test", "test/test_lost.py", names[1])
        self.assertIn('"status": "lost"', said)
        self.assertIn('\noutcomes: {"passed": 1}\n', said)
        self.assertIn("\nexit 1\n", said)

    def test_max_containers(self) -> None:
        """With one container, tests that must run alone take turns with the others."""
        both = "@serialTest()\ndef test_alone(self): time.sleep(5)\n"
        both += "def test_shared(self): time.sleep(5)"
        place = self.place({"test/test_both.py": script("TestBoth", both)})
        place.ramjet("test", "--max-containers", "1", "test/test_both.py")
        logs = Path(place.document["logs"])
        self.assertTrue([*logs.glob("shard-1.notes.jsonl")])
        said = "".join(path.read_text() for path in logs.glob("reports/*.jsonl"))
        rows = [json.loads(line) for line in said.splitlines()]
        ran = sorted((r["started_at"], r["ended_at"]) for r in rows if "ended_at" in r)
        self.assertLess(ran[0][1], ran[1][0])
        # Modal gets the limit for both kinds of containers, and then the share of each
        place.ramjet("test", "--max-containers", "2", "test/test_both.py")
        asked = (place.where / "modal/asked").read_text()
        limits = re.findall(r"^(\w+).* max_containers=(\w+)", asked, re.MULTILINE)
        once, twice = [("class", "1")] * 2, [("class", "2")] * 2 + [("limit", "1")] * 2
        self.assertEqual(limits, once + twice)

    def test_interrupt(self) -> None:
        """Ctrl-C ends a run with what is known by then, and a command with all that it
        started."""
        place = self.place({"test/test_long.py": LONG, "test/test_small.py": SMALL})
        names = "test/test_long.py::TestLong::test_long", "test/test_small.py"
        said = place.ramjet("test", *names, stop="tmp/*/*/test-*/shard-*.log")
        self.assertExpectedInline(
            said,
            """\
$ ramjet test test/test_long.py::TestLong::test_long test/test_small.py
warn building cold pytorch: no build image for this build config
info builder: saving the build image
warn stopped by Ctrl-C: 1 of 3 tests did not run
info ~$<n> for 2 tests in <t>:
                      2 passed
                 Logs .../run
                Modal https://modal.example/ap-1
exit_code: 130
tests: 2
seconds: <n>
outcomes: {"passed": 2}
logs: ".../run"
modal: "https://modal.example/ap-1"
exit 130
""",
        )
        (kept,) = place.where.rglob("ramjet-timings/**/*.json.gz")
        self.assertIn("/test_small/", str(kept))  # the file that was done
        waits = "bash", "-c", "trap 'echo stopped' INT; touch began; sleep 60"
        said = place.ramjet("run", *waits, stop="modal/sb-*/root/pytorch/began")
        self.assertIn("\nstopped\n", said)
        self.assertEqual(place.processes(), [])

    def test_builds(self) -> None:
        """What a build starts from: the last one, or CI's image."""
        built, says = "torch/csrc/built.cpp", ".github/workflows/docker-builds.yml"
        # As before CI had a registry that only main writes
        older = (SOURCE / says).read_text() + f"# {build.SENT_TO_REGISTRY}"
        place = self.place({built: "int a;", says: older})

        def older(days: int) -> dict[str, Any]:
            """The worktree's build, made so many days older."""
            [path] = place.where.glob("tmp/*/*/*.json.gz")
            record = json.loads(gzip.decompress(path.read_bytes()))
            record["taken"] -= 24 * 3600 * days
            path.write_bytes(gzip.compress(json.dumps(record).encode()))
            return record

        said = ["The first\n", place.ramjet("run", "true")]
        (home,) = place.where.glob("tmp/ramjet-*")
        self.assertEqual(home.stat().st_mode & 0o777, 0o700)  # your source is in there
        self.assertTrue(older(days=26)["base"].startswith(build.REGISTRY))
        said += ["26 days later\n", place.ramjet("run", "true")]
        older(days=31)
        said += ["31 days later\n", place.ramjet("run", "true")]
        place.write(built, "int mine;")
        said += ["With an edit\n", place.ramjet("run", "true")]
        # One that fails runs nothing, and the next starts from the last that did not
        place.write(built, "int wrong")
        wrong = place.ramjet("run", "true", LOCAL_BUILD="echo no such type; false")
        end = r"no such type\nerror builder: .* failed; full log in .*\nexit 1\n$"
        self.assertRegex(wrong, end)
        place.write(built, "int right;")
        said += ["Mended\n", place.ramjet("run", "true")]
        said += ["Forced\n", place.ramjet("--build-force", "run", "true")]
        said += ["For a GPU\n", place.ramjet("--gpu", "L4", "run", "true", USE_MKL="0")]
        recipe = "tools/ramjet/recipe.py"
        place.write(recipe, (place.root / recipe).read_text() + "# another\n")
        said += ["With another recipe\n", place.ramjet("run", "true")]
        self.assertExpectedInline(
            "".join(said),
            """\
The first
$ ramjet run true
warn building cold pytorch: no build image for this build config
info builder: saving the build image
info sandbox sb (new): $<n>/h, no GPU, 8 cores, 64 GiB
exit 0
26 days later
$ ramjet run true
info building pytorch: renewing 26-day-old image before it expires
info builder: saving the build image
info sandbox sb (new): $<n>/h, no GPU, 8 cores, 64 GiB
exit 0
31 days later
$ ramjet run true
warn building cold pytorch: last build image expired
info builder: saving the build image
info sandbox sb (new): $<n>/h, no GPU, 8 cores, 64 GiB
exit 0
With an edit
$ ramjet run true
info building pytorch: build affected by torch/csrc/built.cpp
info builder: saving the build image
info sandbox sb (new): $<n>/h, no GPU, 8 cores, 64 GiB
exit 0
Mended
$ ramjet run true
info building pytorch: build affected by torch/csrc/built.cpp
info builder: saving the build image
info sandbox sb (new): $<n>/h, no GPU, 8 cores, 64 GiB
exit 0
Forced
$ ramjet --build-force run true
info building pytorch: forced by --build-force
info builder: saving the build image
info sandbox sb (new): $<n>/h, no GPU, 8 cores, 64 GiB
exit 0
For a GPU
$ ramjet --gpu L4 run true
warn building cold pytorch: no build image for this build config
info builder: saving the build image
info sandbox sb (new): $<n>/h, L4, 8 cores, 64 GiB
exit 0
With another recipe
$ ramjet run true
warn building cold pytorch: no build image for this build config
info builder: saving the build image
info sandbox sb (new): $<n>/h, no GPU, 8 cores, 64 GiB
exit 0
""",
        )
        self.assertIn("gpu=L4", (place.where / "modal/asked").read_text())

    def test_stress(self) -> None:
        """The benchmark runs its files cold and then warm, on both machines."""
        place = self.place(dict.fromkeys(BENCHMARK, SMALL))
        self.assertExpectedInline(
            place.ramjet("stress", "--round", "2"),
            """\
$ ramjet stress --round 2
warn using fallback estimates for missing CI file times on CPU, L4
warn building cold pytorch: no build image for this build config
info builder: saving the build image
warn building cold pytorch: no build image for this build config
info builder: saving the build image
info testing cold on: CPU, L4
info testing 1/1 warm on: CPU, L4
info stress results, ~$<n> total ($<n> tests + $<n> builds)
                  CPU  8 cores, 32 GiB, 16 tests
                       Cold    <t>  $<n>
                       Warm    <t>  $<n>

                   L4  4 cores, 16 GiB, 16 tests
                       Cold    <t>  $<n>
                       Warm    <t>  $<n>

               Report  .../run/report.json
exit 0
""",
        )
        (path,) = place.where.glob("tmp/ramjet-*/*/stress-*/report.json")
        report = json.loads(path.read_text())
        self.assertTrue(report["complete"])
        machines = report["machines"].values()
        costs = [row["cost_usd"] for each in machines for row in each["trials"]]
        costs += [each["build_cost_usd"] for each in machines]
        self.assertAlmostEqual(report["total_cost_usd"], sum(costs))
        for name in ("CPU", "L4"):
            machine = report["machines"][name]
            self.assertTrue(machine["image_base"].startswith(build.TRUSTED))
            trials = machine["trials"]
            seen = [
                (row["phase"], row["timing_hits"], row["outcomes"]) for row in trials
            ]
            tests = {**dict.fromkeys(seen[0][2], 0), "passed": 16}
            self.assertEqual(seen, [("cold", 0, tests), ("warm", 16, tests)])

    def test_stress_interrupt(self) -> None:
        """Ctrl-C ends the benchmark on both machines."""
        place = self.place(dict.fromkeys(BENCHMARK, LONG))
        said = place.ramjet("stress", stop="modal/ta-*/pytorch/test/began")
        self.assertIn("info stress report .../run/report.json\nexit 130\n", said)
        self.assertEqual(place.processes(), [])
        (path,) = place.where.glob("tmp/ramjet-*/*/stress-*/report.json")
        report = json.loads(path.read_text())
        self.assertGreater(report["interrupted_cost_usd"], 0)
        self.assertGreater(report["total_cost_usd"], report["interrupted_cost_usd"])


if __name__ == "__main__":
    run_tests()
