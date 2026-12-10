"""C backend of the exact layered first-arrival forward (bayes1d/_fa.c), loaded with ctypes.

Same algorithm, tolerances and tie rule as `bayes1d.forward.first_arrival` (numpy); about 10x faster on the syn50
pick set. Added for B2a (a 20-30 level tempering ladder multiplies the forward calls by the number of levels).
Equality with the numpy code is a unit test (tests/test_cforward.py); the forward check against exact and independent
codes is tools/fwdcheck250.py.

The shared library is compiled on first use with the system gcc (-O2, no fast-math) into bayes1d/_cbuild/ (not in
git), named by the sha256 of the source, so a changed source is never served by a stale binary. Build it once before
starting parallel processes: `python -m bayes1d.cforward` prints the path and the source hash.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
from pathlib import Path

import numpy as np

SRC = Path(__file__).with_name("_fa.c")
BUILD = Path(__file__).with_name("_cbuild")
CFLAGS = ["-O2", "-fPIC", "-shared", "-fno-fast-math"]
_lib = None
_info = {}


def source_sha256():
    return hashlib.sha256(SRC.read_bytes()).hexdigest()


def build(force=False):
    """Compile _fa.c (atomic rename, safe if several processes race) and return the library path."""
    h = source_sha256()
    so = BUILD / f"_fa_{h[:16]}.so"
    if so.exists() and not force:
        return so
    BUILD.mkdir(exist_ok=True)
    tmp = BUILD / f".tmp_{os.getpid()}_{h[:8]}.so"
    subprocess.run(["gcc", *CFLAGS, "-o", str(tmp), str(SRC), "-lm"], check=True)
    os.replace(tmp, so)
    return so


def _load():
    global _lib
    if _lib is None:
        so = build()
        lib = ctypes.CDLL(str(so))
        dp = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        ip = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
        lib.first_arrival_c.argtypes = [ctypes.c_int, dp, dp, ctypes.c_int, dp, dp, dp, ctypes.c_double,
                                        ctypes.c_int, dp]
        lib.first_arrival_c.restype = ctypes.c_int
        lib.first_arrival_ps.argtypes = [ctypes.c_int, dp, dp, dp, ctypes.c_int, dp, dp, ip, ctypes.c_double,
                                         ctypes.c_int, dp]
        lib.first_arrival_ps.restype = ctypes.c_int
        _lib = lib
        gcc = subprocess.run(["gcc", "--version"], capture_output=True, text=True).stdout.splitlines()[0]
        _info.update(library=str(so), source=str(SRC), source_sha256=source_sha256(), cflags=" ".join(CFLAGS),
                     compiler=gcc)
    return _lib


def info():
    _load()
    return dict(_info)


def first_arrival_c(b, v, D, zs, zr, tol_km=1e-7, max_iter=60):
    """First-arrival time (s); same signature and result as bayes1d.forward.first_arrival (without return_kind)."""
    b = np.ascontiguousarray(b, dtype=np.float64)
    v = np.ascontiguousarray(v, dtype=np.float64)
    if b.ndim != 1 or b.shape != v.shape or np.any(np.diff(b) <= 0):
        raise ValueError("layer tops must be strictly increasing and match the velocities")
    if np.any(v <= 0):
        raise ValueError("velocities must be positive")
    D, zs, zr = np.broadcast_arrays(np.asarray(D, float), np.asarray(zs, float), np.asarray(zr, float))
    D = np.ascontiguousarray(np.abs(D.ravel()), dtype=np.float64)
    zs = zs.ravel()
    zr = zr.ravel()
    z1 = np.ascontiguousarray(np.minimum(zs, zr), dtype=np.float64)
    z2 = np.ascontiguousarray(np.maximum(zs, zr), dtype=np.float64)
    T = np.empty(D.size)
    rc = _load().first_arrival_c(int(b.size), b, v, int(D.size), D, z1, z2, float(tol_km), int(max_iter), T)
    if rc == 2:
        raise ValueError("more than 64 layers")
    if rc != 0:
        raise RuntimeError(f"first_arrival_c: Newton did not converge for {int(np.isnan(T).sum())} paths")
    return T


def first_arrival_ps(b, vp, vs, D, zs, phase, tol_km=1e-7, max_iter=60):
    """P and S first arrivals of a pick set in one call, receiver at depth 0 of the column (the sampler's
    geometry): phase 0 uses vp, 1 uses vs. Same times as first_arrival(b, v, D, zs, 0.0) per phase.
    D, zs: float64 C-contiguous; phase: int32 C-contiguous (the caller prepares them once)."""
    b = np.ascontiguousarray(b, dtype=np.float64)
    vp = np.ascontiguousarray(vp, dtype=np.float64)
    vs = np.ascontiguousarray(vs, dtype=np.float64)
    if b.ndim != 1 or b.shape != vp.shape or b.shape != vs.shape or np.any(np.diff(b) <= 0):
        raise ValueError("layer tops must be strictly increasing and match the velocities")
    if np.any(vp <= 0) or np.any(vs <= 0):
        raise ValueError("velocities must be positive")
    T = np.empty(D.size)
    rc = _load().first_arrival_ps(int(b.size), b, vp, vs, int(D.size), D, zs, phase, float(tol_km), int(max_iter), T)
    if rc == 2:
        raise ValueError("more than 64 layers")
    if rc != 0:
        raise RuntimeError(f"first_arrival_ps: Newton did not converge for {int(np.isnan(T).sum())} paths")
    return T


if __name__ == "__main__":
    import json
    print(json.dumps(dict(build=str(build()), **info()), indent=1))
