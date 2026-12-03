"""Unit tests for clean_app.py's source, locale, stub, map, test, arch, and
macOS Mach-O stripping cleanups."""

from pathlib import Path
import importlib.util
import shutil
import subprocess
import sys

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "utils/clean_app.py"


@pytest.fixture(scope="module")
def clean_app():
    spec = importlib.util.spec_from_file_location("clean_app", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write(path, data=b"x" * 16):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def test_remove_package_tests_handles_case_tables_and_sample_data(clean_app, tmp_path):
    sp = tmp_path
    _write(sp / "tables/__init__.py", b"from .tests import print_versions, test\n")
    tables_kept = [
        _write(sp / "tables/tests/__init__.py"),
        _write(sp / "tables/tests/common.py"),
        _write(sp / "tables/tests/test_suite.py"),
    ]
    removed = [
        _write(sp / "tables/tests/test_tables.py"),
        _write(sp / "tables/tests/indexes.h5"),
        _write(sp / "Cython/Compiler/Tests/test_expr.py"),
        _write(sp / "matplotlib/mpl-data/sample_data/data.csv"),
        _write(sp / "jsonschema/benchmarks/bench.py"),
    ]
    cx_test = _write(sp / "chimerax/test/__init__.py")

    clean_app.remove_package_tests(str(sp))

    assert all(p.exists() for p in tables_kept)
    assert cx_test.exists()
    assert all(not p.exists() for p in removed)
