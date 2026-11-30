from pathlib import Path
import shutil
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
    ("package-size", "make report-coverage", " -m dmgbuild"),
])
def test_clean_staged_app_before_packaging(workflow, after, before):
    source = (ROOT / ".github/workflows" / (workflow + ".yml")).read_text()
    assert source.index(after) < source.index(CLEAN) < source.index(before)


@pytest.mark.parametrize("machine", ["arm64", "x86_64"])
def test_macos_build_architecture(machine):
    make = shutil.which("gmake") or shutil.which("make")
    if not make:
        pytest.skip("GNU make is required")
    result = subprocess.run(
        [make, "--no-print-directory", "-f", "-", "platform", "TOP=.",
         "OS=Darwin", f"MACHINE={machine}", "MACOSX_DEPLOYMENT_TARGET=13.0"],
        cwd=ROOT, input="include mk/os.make\nplatform:\n\t@echo $(OSARCH) $(BIN_PLATFORM)\n",
        capture_output=True, text=True,
    )
    if machine == "arm64":
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == "DarwinArm64 macosx_13_0_arm64"
    else:
        assert result.returncode != 0
        assert "macOS builds require arm64" in result.stderr
