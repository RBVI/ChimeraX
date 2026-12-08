"""Regression tests for toolshed manager copy, import_bundle return, and keyword parsing."""

import importlib.util
from pathlib import Path
import sys
import types


def _load_toolshed_modules():
    try:
        from chimerax.core import toolshed
        from chimerax.core.toolshed import installed

        return toolshed, installed
    except ImportError:
        core_src = Path(__file__).parents[1] / "src"
        pkg_name = "_chimerax_core_toolshed_test_pkg"
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(core_src)]
        sys.modules[pkg_name] = pkg

        ts_name = f"{pkg_name}.toolshed"
        ts_spec = importlib.util.spec_from_file_location(
            ts_name,
            core_src / "toolshed" / "__init__.py",
            submodule_search_locations=[str(core_src / "toolshed")],
        )
        ts_mod = importlib.util.module_from_spec(ts_spec)
        sys.modules[ts_name] = ts_mod
        ts_spec.loader.exec_module(ts_mod)

        inst_name = f"{ts_name}.installed"
        inst_spec = importlib.util.spec_from_file_location(
            inst_name, core_src / "toolshed" / "installed.py"
        )
        inst_mod = importlib.util.module_from_spec(inst_spec)
        sys.modules[inst_name] = inst_mod
        inst_spec.loader.exec_module(inst_mod)
        return ts_mod, inst_mod


def test_init_bundle_manager_does_not_mutate_bundle_managers():
    toolshed_mod, _ = _load_toolshed_modules()

    class _FakeBundleInfo:
        name = "FakeBundle"
        inits = {}

        def __init__(self):
            self.managers = {
                "gui_mgr": {"guiOnly": "true", "autostart": "true"},
                "manual_mgr": {"autostart": "false"},
            }
            self.initialized = []

        def init_manager(self, session, mgr, **kw):
            self.initialized.append((mgr, kw))

    class _FakeSession:
        ui = types.SimpleNamespace(is_gui=False)

    ts = object.__new__(toolshed_mod.Toolshed)
    bi = _FakeBundleInfo()

    ts._init_bundle_manager(_FakeSession(), bi, set(), set(), [])

    assert bi.initialized == []
    assert bi.managers["gui_mgr"] == {"guiOnly": "true", "autostart": "true"}
    assert bi.managers["manual_mgr"] == {"autostart": "false"}


def test_import_bundle_returns_module(monkeypatch):
    toolshed_mod, _ = _load_toolshed_modules()
    sentinel = types.ModuleType("fake_bundle_mod")

    fake_utils = types.ModuleType("chimerax.toolshed_utils")
    fake_utils._import_bundle = lambda ts, name, logger, install, session: sentinel
    chimerax_pkg = sys.modules.get("chimerax")
    if chimerax_pkg is None:
        chimerax_pkg = types.ModuleType("chimerax")
        chimerax_pkg.__path__ = []
        monkeypatch.setitem(sys.modules, "chimerax", chimerax_pkg)
    monkeypatch.setitem(sys.modules, "chimerax.toolshed_utils", fake_utils)

    ts = object.__new__(toolshed_mod.Toolshed)
    assert ts.import_bundle("FakeBundle", None) is sentinel


def test_extract_extra_keywords_handles_one_two_and_three_parts(capsys):
    _, installed_mod = _load_toolshed_modules()
    parsed = installed_mod._extract_extra_keywords("flag, count:Int, name:The name:String")

    assert parsed == {
        "flag": ("no description", "String"),
        "count": ("no description", "Int"),
        "name": ("The name", "String"),
    }
    assert capsys.readouterr().out == ""
