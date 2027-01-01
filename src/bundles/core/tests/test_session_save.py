"""Regression tests for _UniqueName state reset/lookup and stream-based session.save()."""

import importlib.util
import io
from pathlib import Path
import sys
import types

import pytest


def _load_session_module():
    try:
        from chimerax.core import session

        return session
    except ImportError:
        core_src = Path(__file__).parents[1] / "src"
        pkg_name = "_chimerax_core_session_test_pkg"
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(core_src)]
        sys.modules[pkg_name] = pkg

        for name in ("errors", "state"):
            spec = importlib.util.spec_from_file_location(
                f"{pkg_name}.{name}", core_src / f"{name}.py"
            )
            mod = importlib.util.module_from_spec(spec)
            sys.modules[f"{pkg_name}.{name}"] = mod
            spec.loader.exec_module(mod)

        # Stub utils.can_set_file_icon so session.save() can be tested without C/OS deps
        utils_mod = types.ModuleType(f"{pkg_name}.utils")
        utils_mod.can_set_file_icon = lambda: False
        sys.modules[f"{pkg_name}.utils"] = utils_mod

        spec = importlib.util.spec_from_file_location(
            f"{pkg_name}.session", core_src / "session.py"
        )
        mod = importlib.util.module_from_spec(spec)
        sys.modules[f"{pkg_name}.session"] = mod
        spec.loader.exec_module(mod)
        return mod


def test_unique_name_reset_clears_bundle_infos():
    session_mod = _load_session_module()
    uname_cls = session_mod._UniqueName
    uname_cls.reset()
    uname_cls._bundle_infos.add("fake-bundle-info")
    assert uname_cls._bundle_infos

    uname_cls.reset()
    assert uname_cls._bundle_infos == set()


def test_unique_name_obj_returns_registered_object():
    session_mod = _load_session_module()
    uname_cls = session_mod._UniqueName
    uname_cls.reset()
    sentinel = object()
    uid = ("test", 1)
    uname_cls.add(uid, sentinel)

    assert uname_cls(uid).obj() is sentinel


def test_save_to_stream_does_not_raise_unbound_local():
    session_mod = _load_session_module()
    saved_targets = []

    class _FakeSession:
        def __init__(self):
            self.session_file_path = None

        def save(self, output, version=3, include_maps=False):
            saved_targets.append((output, version, include_maps))

    stream = io.BytesIO()
    fake = _FakeSession()
    session_mod.save(fake, stream)

    assert saved_targets == [(stream, 3, False)]
    assert not stream.closed


def test_save_unknown_compression_raises_value_error(tmp_path):
    session_mod = _load_session_module()

    class _FakeSession:
        session_file_path = None

    with pytest.raises(ValueError, match="unknown compression type"):
        session_mod.save(_FakeSession(), str(tmp_path / "out.cxs"), compress="bogus")
