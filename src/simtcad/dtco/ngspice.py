"""Batch-mode ngspice runner and wrdata parser for SimTCAD DTCO."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Sequence

import numpy as np


@dataclass
class NgspiceRunResult:
    """Result of a single ngspice batch-mode execution."""

    returncode: int
    stdout: str
    stderr: str
    data: dict[str, np.ndarray]


def find_ngspice(executable: str = "ngspice") -> str | None:
    """Return full path to ngspice executable if installed, else None."""
    return shutil.which(executable)


def ngspice_version(executable: str = "ngspice") -> str:
    """Return the ngspice version banner line."""
    exe = find_ngspice(executable)
    if exe is None:
        raise FileNotFoundError("ngspice executable not found on PATH")
    proc = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=10)
    for line in (proc.stdout + "\n" + proc.stderr).splitlines():
        if "ngspice-" in line.lower():
            return line.strip().lstrip("* ").strip()
    return proc.stdout.strip().splitlines()[0] if proc.stdout.strip() else "unknown"


def parse_wrdata(path: Path) -> np.ndarray:
    """Load an ngspice wrdata ASCII table into a 2D float64 numpy array."""
    rows: list[list[float]] = []
    with path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            s = raw.strip()
            if not s or s.startswith("#") or s.startswith("*"):
                continue
            parts = s.split()
            try:
                rows.append([float(x) for x in parts])
            except ValueError:
                continue
    if not rows:
        return np.empty((0, 0), dtype=np.float64)
    return np.asarray(rows, dtype=np.float64)


def run_ngspice_batch(
    netlist: str,
    output_files: Sequence[str] = (),
    timeout_s: float = 30.0,
    executable: str = "ngspice",
) -> NgspiceRunResult:
    """Execute a SPICE netlist with ngspice in batch mode and load wrdata files."""
    exe = find_ngspice(executable)
    if exe is None:
        raise FileNotFoundError("ngspice executable not found on PATH")

    with tempfile.TemporaryDirectory(prefix="simtcad_ngspice_") as tmp:
        tmp_path = Path(tmp)
        cir_path = tmp_path / "sim.cir"
        cir_path.write_text(netlist, encoding="utf-8")
        env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        proc = subprocess.run(
            [exe, "-b", str(cir_path)],
            cwd=str(tmp_path),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        data: dict[str, np.ndarray] = {}
        for name in output_files:
            fpath = tmp_path / name
            if fpath.exists():
                data[name] = parse_wrdata(fpath)
            else:
                data[name] = np.empty((0, 0), dtype=np.float64)

    return NgspiceRunResult(
        returncode=proc.returncode,
        stdout=proc.stdout,
        stderr=proc.stderr,
        data=data,
    )
