from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile

import pytest


@pytest.mark.parametrize("manifest", ["xml", "toml"])
def test_debug_executable_wheel(tmp_path, manifest):
    source = Path(__file__).resolve().parents[2] / "test"
    for path in ("src/__init__.py", "src/test.py", "exectest/exectest.cpp"):
        destination = tmp_path / path
        destination.parent.mkdir(exist_ok=True)
        shutil.copyfile(source / path, destination)
    if manifest == "xml":
        shutil.copyfile(source / "bundle_info.xml", tmp_path / "bundle_info.xml")
    else:
        shutil.copyfile(Path(__file__).parent / "toml/test_executable.toml", tmp_path / "pyproject.toml")

    subprocess.run([sys.executable, "-I", "-m", "chimerax.bundle_builder", "--build", "."],
                   cwd=tmp_path, check=True)
    wheel, = (tmp_path / "dist").glob("*.whl")
    with ZipFile(wheel) as archive:
        assert archive.read("chimerax/test/test.py") == (source / "src/test.py").read_bytes()
        binary = Path(archive.extract("chimerax/test/bin/exectest.exe", tmp_path))
    binary.chmod(0o755)
    result = subprocess.run([binary], check=True, capture_output=True, text=True)
    assert result.stdout.strip() == "hello world"
