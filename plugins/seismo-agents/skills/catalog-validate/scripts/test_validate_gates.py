"""Planted-truth self-test of every validate_gates.py command (skill catalog-validate)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _module():
    spec = importlib.util.spec_from_file_location("validate_gates", HERE / "validate_gates.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_selftest_passes(tmp_path, capsys):
    rc = _module().selftest(keep=str(tmp_path / "examples"))
    out = capsys.readouterr().out
    assert rc == 0, out
    assert '"pass"' in out
