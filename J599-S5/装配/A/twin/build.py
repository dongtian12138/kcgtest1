"""Build the two translation units without rewriting sources or importing a simulator service."""

import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from functools import cache
from pathlib import Path

import mujoco as mj

from .data import HOME

SRC = HOME / "physics"
SDK = Path(mj.__file__).resolve().parent
LIB = SDK / "libmujoco.so.3.3.7"
UNITS = {"prefix": ["transit.cpp"], "entry": ["insert.cpp", "dispatch.cpp"]}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@cache
def compile_unit(stage):
    compiler = shutil.which(os.environ.get("CXX", "g++"))
    if (
        not compiler
        or mj.__version__ != "3.3.7"
        or sys.platform != "linux"
        or sys.byteorder != "little"
    ):
        raise RuntimeError("需要小端 Linux、C++17 和 MuJoCo 3.3.7")
    units = [SRC / k for k in UNITS[stage]]
    cmd = [
        compiler,
        "-std=c++17",
        "-O3",
        "-fno-fast-math",
        "-fPIC",
        "-shared", "-fno-gnu-unique", "-Wl,-Bsymbolic",
        "-Wall",
        "-Wextra",
        "-Wpedantic",
        "-I" + str(SDK / "include"),
    ]
    mask = [
        Path(__file__),
        LIB,
        *units,
        *sorted(SRC.glob("*.hpp")),
        *sorted((HOME / "control").glob("*.hpp")),
        *sorted((SDK / "include/mujoco").glob("*.h")),
    ]
    stamp = hashlib.sha256(subprocess.check_output([compiler, "--version"]))
    stamp.update(repr(cmd).encode())
    for f in mask:
        stamp.update(f.name.encode())
        stamp.update(bytes.fromhex(sha(f)))
    work = HOME / "bin"
    lib = work / (stage + "-" + stamp.hexdigest()[:24] + ".so")
    if not lib.is_file():
        work.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            dest = Path(tmp) / "new.so"
            subprocess.run([*cmd, *units, LIB, "-Wl,-rpath," + str(SDK), "-o", dest], check=True)
            os.replace(dest, lib)
    return lib
