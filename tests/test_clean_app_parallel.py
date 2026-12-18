"""clean_app.py runs its removals at once where they touch different parts of
the application, and prunes PySide6 at the end of the build."""

from pathlib import Path
import importlib.util
import subprocess
import threading
import time

import pytest

_ROOT = Path(__file__).resolve().parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def clean_app():
    return _load("clean_app", _ROOT / "utils/clean_app.py")


@pytest.fixture
def prune_pyside6():
    return _load("prune_pyside6", _ROOT / "prereqs/pips/prune_pyside6.py")


def _record_steps(clean_app, monkeypatch, prune_ok=True, repack_ok=True):
    events = []
    lock = threading.Lock()

    def step(name, result=None, wait=0):
        def run(*args):
            with lock:
                events.append(("start", name))
            time.sleep(wait)
            with lock:
                events.append(("end", name))
            return result

        return run

    for name in ("remove_tkinter",
                 "remove_babel_locales", "remove_sphinx_locales",
                 "remove_typeshed_stubs", "remove_unused_pyopengl"):
        monkeypatch.setattr(clean_app, name, step(name, wait=0.05))
    monkeypatch.setattr(clean_app, "prune_pyside6",
                        step("prune_pyside6", prune_ok, wait=0.05))
    monkeypatch.setattr(clean_app, "repack_parmed",
                        step("repack_parmed", repack_ok, wait=0.05))
    # strip_debug_info too: on Linux it really strips whatever is at the path,
    # and in the Flatpak build /app is the app running the tests
    for name in ("remove_package_tests", "remove_compiled_sources",
                 "remove_source_maps", "remove_pycache",
                 "remove_foreign_binaries",
                 "thin_macos_binaries", "remove_wrong_arch_macos_libs",
                 "remove_wrong_arch_windows_libs",
                 "strip_debug_info", "strip_macos_binaries",
                 "strip_windows_binaries",
                 "remove_windows_debug_symbols"):
        monkeypatch.setattr(clean_app, name, step(name))
    monkeypatch.setattr(clean_app, "remove_debugpy_windows_helpers", lambda _: None)
    return events


def test_removals_run_at_once_then_the_whole_tree_steps(clean_app, monkeypatch,
                                                        tmp_path):
    # Simulate a small CI runner (e.g. 3-core macOS) where default max_workers
    # would otherwise be smaller than the number of parallel cleanup steps.
    monkeypatch.setattr("os.cpu_count", lambda: 2)
    if hasattr(clean_app.os, "process_cpu_count"):
        monkeypatch.setattr("os.process_cpu_count", lambda: 2)
    events = _record_steps(clean_app, monkeypatch)
    assert clean_app.clean_app(str(tmp_path), repack=True) is True
    first = {"prune_pyside6", "repack_parmed",
             "remove_tkinter", "remove_babel_locales", "remove_sphinx_locales",
             "remove_typeshed_stubs", "remove_unused_pyopengl"}
    # All of the first steps start before any of them ends
    first_end = min(i for i, (kind, name) in enumerate(events)
                    if kind == "end" and name in first)
    assert {name for kind, name in events[:first_end]} == first
    # Whole-tree site-packages walkers like remove_package_tests wait until
    # the targeted parallel removals have all finished
    pkg_tests = events.index(("start", "remove_package_tests"))
    ended_before_pkg_tests = {name for kind, name in events[:pkg_tests]
                              if kind == "end"}
    assert first <= ended_before_pkg_tests
    # remove_pycache starts after they have all ended
    pycache = events.index(("start", "remove_pycache"))
    ended_before_pycache = {name for kind, name in events[:pycache]
                            if kind == "end"}
    assert first <= ended_before_pycache
    assert {"remove_package_tests", "remove_compiled_sources",
            "remove_source_maps"} <= ended_before_pycache
    # and the binary steps after it
    later = [name for kind, name in events[pycache + 1:] if kind == "start"]
    assert "remove_foreign_binaries" in later


@pytest.mark.parametrize("prune_ok,repack_ok", [(False, True), (True, False)])
def test_failed_cleanup_fails_clean_app(clean_app, monkeypatch, tmp_path, prune_ok, repack_ok):
    _record_steps(clean_app, monkeypatch, prune_ok, repack_ok)
    assert clean_app.clean_app(str(tmp_path), repack=True) is False


def test_parmed_is_only_repacked_on_request(clean_app, monkeypatch, tmp_path):
    events = _record_steps(clean_app, monkeypatch, repack_ok=False)
    assert clean_app.clean_app(str(tmp_path)) is True
    assert ("start", "repack_parmed") not in events


@pytest.mark.parametrize("system,keep_debug_info,removed", [
    ("win32", False, True),
    ("win32", True, False),
    ("linux", False, False),
    ("darwin", False, False),
])
def test_windows_symbol_cleanup_respects_platform_and_debug_flag(
        clean_app, monkeypatch, tmp_path, system, keep_debug_info, removed):
    events = _record_steps(clean_app, monkeypatch)
    monkeypatch.setattr(clean_app.sysconfig, "get_path", lambda _: str(tmp_path))
    monkeypatch.setattr(clean_app.sys, "platform", system)
    assert clean_app.clean_app(str(tmp_path), keep_debug_info) is True
    assert (("start", "remove_windows_debug_symbols") in events) is removed
    assert (("start", "strip_windows_binaries") in events) is removed
    assert (("start", "remove_wrong_arch_windows_libs") in events) is (system == "win32")


@pytest.mark.parametrize("system", ["linux", "win32", "darwin"])
def test_debugpy_attach_cleanup(clean_app, tmp_path, monkeypatch, system):
    remove_helpers = clean_app.remove_debugpy_windows_helpers
    _record_steps(clean_app, monkeypatch)
    monkeypatch.setattr(clean_app, "remove_debugpy_windows_helpers", remove_helpers)
    monkeypatch.setattr(clean_app.sysconfig, "get_path", lambda _: str(tmp_path))
    monkeypatch.setattr(clean_app.sys, "platform", system)
    attach = tmp_path / "debugpy/_vendored/pydevd/pydevd_attach_to_process"
    helpers = ["winappdbg/process.py", "windows/attach.cpp"]
    keep = ["attach_linux_amd64.so", "add_code_to_python_process.py",
            "linux_and_mac/attach.cpp", "common/hello.h"]
    for name in helpers + keep:
        path = attach / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    for _ in range(2):
        assert clean_app.clean_app(str(tmp_path))
        assert all((attach / name).exists() == (system == "win32") for name in helpers)
        assert all((attach / name).exists() for name in keep)


@pytest.mark.parametrize("system,keep_debug_info,stripped", [
    ("darwin", False, True),
    ("darwin", True, False),
    ("linux", False, False),
    ("win32", False, False),
])
def test_macos_strip_respects_platform_and_debug_flag(
        clean_app, monkeypatch, tmp_path, system, keep_debug_info, stripped):
    events = _record_steps(clean_app, monkeypatch)
    monkeypatch.setattr(clean_app.sysconfig, "get_path", lambda _: str(tmp_path))
    monkeypatch.setattr(clean_app.sys, "platform", system)
    assert clean_app.clean_app(str(tmp_path), keep_debug_info) is True
    assert (("start", "strip_macos_binaries") in events) is stripped


def test_remove_windows_debug_symbols_keeps_molecular_pdbs(clean_app, tmp_path):
    symbol_data = b"Microsoft C/C++ MSF 7.00\r\n\x1aDS\x00\x00\x00" + bytes(64)
    symbols = []
    for name in ("bin/DLLs/_ssl.pdb", "bin/Lib/site-packages/debugpy/helper.PDB",
                 "bin/Lib/venv/scripts/nt/venvlauncher.pdb"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(symbol_data)
        symbols.append(path)
    keep = {
        "molecule.pdb": b"HEADER    PROTEIN\nATOM      1  N   ALA A   1\n",
        "MODEL.PDB": b"MODEL        1\nENDMDL\n",
        "empty.pdb": b"",
        "text.pdb": b"Microsoft C/C++ documentation\n",
        "other.dat": symbol_data,
    }
    for name, data in keep.items():
        (tmp_path / name).write_bytes(data)

    assert clean_app.remove_windows_debug_symbols(str(tmp_path)) \
        == len(symbols) * len(symbol_data)
    assert all(not path.exists() for path in symbols)
    for name, data in keep.items():
        assert (tmp_path / name).read_bytes() == data


def test_prune_pyside6_runs_the_prereqs_script(clean_app, tmp_path):
    # Without PySide6 the script succeeds without removing anything
    assert clean_app.prune_pyside6(str(tmp_path)) is True


def test_is_fat_macho_of_a_removed_file(clean_app, tmp_path):
    assert clean_app.is_fat_macho(str(tmp_path / "removed")) is False


def test_thin_macos_binaries_thins_each_universal_binary(clean_app, tmp_path,
                                                         monkeypatch):
    fat = b"\xca\xfe\xba\xbe" + bytes(96)
    paths = []
    for i in range(5):
        path = tmp_path / f"lib{i}.dylib"
        path.write_bytes(fat)
        paths.append(path)
    (tmp_path / "thin.dylib").write_bytes(b"\xcf\xfa\xed\xfe" + bytes(96))

    def run(cmd, **kw):
        if cmd[:2] == ["lipo", "-archs"]:
            return subprocess.CompletedProcess(cmd, 0, "x86_64 arm64\n", "")
        if cmd[:2] == ["lipo", "-thin"]:
            Path(cmd[cmd.index("-output") + 1]).write_bytes(b"thin")
            return subprocess.CompletedProcess(cmd, 0)
        raise AssertionError(cmd)

    monkeypatch.setattr(clean_app.subprocess, "run", run)
    freed = clean_app.thin_macos_binaries(str(tmp_path), "arm64")
    assert freed == 5 * (len(fat) - len(b"thin"))
    assert all(path.read_bytes() == b"thin" for path in paths)
    assert not list(tmp_path.glob("*.thin"))


def test_check_libs_checks_every_binary(prune_pyside6, tmp_path, monkeypatch):
    macho = b"\xcf\xfa\xed\xfe" + bytes(12)
    for name in ("a.so", "b.so", "sub/c.so"):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(macho)
    (tmp_path / "readme.txt").write_text("not a binary")
    monkeypatch.setattr(prune_pyside6, "linked_qt_libs",
                        lambda path: {"Core", "Pdf"} if path.endswith("c.so")
                        else {"Core"})
    assert prune_pyside6.check_libs(str(tmp_path), {"Pdf"}) == {
        str(Path("sub/c.so")): {"Pdf"}
    }
