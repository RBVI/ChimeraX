from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
CLEAN = 'from utils.clean_app import remove_pycache; remove_pycache("ChimeraX.app")'


@pytest.mark.skipif(sys.platform == "win32", reason="macOS packaging uses directory symlinks")
def test_packaging_removes_regenerated_cache(tmp_path, monkeypatch):
    package = tmp_path / "ChimeraX.app/Contents/lib/package"
    cache = package / "__pycache__"
    cache.mkdir(parents=True)
    (cache / "module.cpython-314.pyc").touch()
    source = package / "module.py"
    source.touch()
    outside = tmp_path / "other"
    outside.mkdir()
    alias = package.parent / "__pycache__"
    alias.symlink_to(outside, target_is_directory=True)
    monkeypatch.setenv("PYTHONPATH", str(ROOT))
    subprocess.run([sys.executable, "-B", "-c", CLEAN], cwd=tmp_path, check=True)
    assert not cache.exists()
    assert source.exists()
    assert alias.is_symlink() and outside.exists()


@pytest.mark.parametrize("workflow,after,before", [
    ("mac_arm_build", "make report-coverage", "notarize.py sign"),
    ("mac_intel_build", "make report-coverage", "notarize.py sign"),
    ("mac_universal_build", "make_universal.py", "notarize.py sign"),
    ("package-size", "make report-coverage", " -m dmgbuild"),
])
def test_clean_staged_app_before_packaging(workflow, after, before):
    source = (ROOT / ".github/workflows" / (workflow + ".yml")).read_text()
    assert source.index(after) < source.index(CLEAN) < source.index(before)
