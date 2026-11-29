import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


@pytest.mark.skipif(sys.platform == "win32", reason="macOS signing uses POSIX tools")
def test_regenerated_bytecode_removed_before_signing(tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[1] / "utils/build/macos/notarize.py"
    spec = importlib.util.spec_from_file_location("notarize", path)
    signing = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "lief", SimpleNamespace())
    spec.loader.exec_module(signing)

    app = tmp_path / "ChimeraX Daily.app"
    package = app / "Contents/lib/package"
    cache = package / "__pycache__"
    cache.mkdir(parents=True)
    (cache / "module.cpython-314.pyc").touch()
    source = package / "module.py"
    source.touch()
    outside = tmp_path / "other" / "__pycache__"
    outside.mkdir(parents=True)
    (package / "linked").symlink_to(outside.parent, target_is_directory=True)

    calls = []

    def sign_internals(defaults):
        assert not cache.exists()
        assert source.exists()
        assert outside.exists()
        calls.append("internals")

    monkeypatch.setattr(signing, "sign_internals", sign_internals)
    monkeypatch.setattr(signing, "sign", lambda defaults, paths: calls.append(paths))
    monkeypatch.setattr(signing, "keychain_unlock", lambda defaults: None)
    monkeypatch.setattr(signing, "keychain_lock", lambda defaults: None)
    signing.sign_binaries(SimpleNamespace(app_path=str(app)))
    assert calls == ["internals", [str(app)]]
