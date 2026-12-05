# SPDX-License-Identifier: Apache-2.0
"""Profile the incident CuPy import with cold and warm test-owned files."""

import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

IMPORT = """
import faulthandler
import resource
from time import monotonic
faulthandler.dump_traceback_later(8, repeat=True)
started = monotonic()
before = resource.getrusage(resource.RUSAGE_SELF)
import cupy
after = resource.getrusage(resource.RUSAGE_SELF)
faulthandler.cancel_dump_traceback_later()
print(f"import_seconds={monotonic()-started:.6f} "
      f"major_faults={after.ru_majflt-before.ru_majflt} "
      f"minor_faults={after.ru_minflt-before.ru_minflt} "
      f"cupy={cupy.__version__} path={cupy.__file__}", flush=True)
"""


def package_copy(name, target):
    spec = importlib.util.find_spec(name)
    package = Path(spec.origin).parent
    shutil.copytree(package, target / name)
    libraries = package.parent / f"{name}.libs"
    if libraries.is_dir():
        shutil.copytree(libraries, target / libraries.name)


def evict_copied_files(files, synchronize):
    for path in files:
        with path.open("rb") as source:
            if synchronize:
                os.fsync(source.fileno())
            os.posix_fadvise(source.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def run_import(target, repetition, state):
    profile = Path(f"cupy-import-{repetition}-{state}.log")
    environment = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(
            filter(None, (str(target), os.environ.get("PYTHONPATH")))
        ),
        CUPY_DEBUG_LIBRARY_LOAD="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    with profile.open("w") as errors:
        result = subprocess.run(
            [sys.executable, "-X", "importtime", "-c", IMPORT],
            env=environment,
            stdout=subprocess.PIPE,
            stderr=errors,
            text=True,
            timeout=30,
            check=True,
        )
    if str(target / "cupy") not in result.stdout:
        raise RuntimeError(
            f"CuPy import did not use the test-owned copy: {result.stdout}"
        )
    print(f"CUPY_PROFILE repetition={repetition} state={state} {result.stdout.strip()}")


def main():
    with TemporaryDirectory(prefix="cupy-import-probe-") as temporary:
        directory = Path(temporary)
        for name in ("cupy", "cupyx", "cupy_backends", "numpy"):
            package_copy(name, directory)
        files = [p for p in directory.rglob("*") if p.is_file() and not p.is_symlink()]
        print(
            f"files={len(files)} bytes={sum(p.stat().st_size for p in files)}",
            flush=True,
        )
        for repetition in range(1, 9):
            evict_copied_files(files, synchronize=repetition == 1)
            run_import(directory, repetition, "cold")
            run_import(directory, repetition, "warm")


if __name__ == "__main__":
    main()
