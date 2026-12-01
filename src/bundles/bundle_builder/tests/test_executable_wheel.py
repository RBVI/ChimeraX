from email.parser import BytesParser
from pathlib import Path
import shutil
import subprocess
import sys
from xml.etree import ElementTree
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
        for module in ("__init__.py", "test.py"):
            assert archive.read(f"chimerax/test/{module}") == (source / "src" / module).read_bytes()
        metadata_path, = (name for name in archive.namelist() if name.endswith(".dist-info/METADATA"))
        metadata = BytesParser().parsebytes(archive.read(metadata_path))
        commands = {c for c in metadata.get_all("Classifier", []) if c.startswith("ChimeraX :: Command ::")}
        manifest_root = ElementTree.parse(source / "bundle_info.xml")
        expected_commands = {f"ChimeraX :: {c.text}" for c in manifest_root.findall(".//ChimeraXClassifier")
                             if c.text.startswith("Command ::")}
        assert commands == expected_commands
        binary = Path(archive.extract("chimerax/test/bin/exectest.exe", tmp_path))
    binary.chmod(0o755)
    result = subprocess.run([binary], check=True, capture_output=True, text=True)
    assert result.stdout.strip() == "hello world"


@pytest.mark.parametrize("toml", [False, True], ids=["xml", "toml"])
@pytest.mark.parametrize("system,version", [("linux", ""), ("win32", ""), ("darwin", "10.14"), ("darwin", "11.0")])
def test_executable_link_flags(monkeypatch, toml, system, version):
    import os
    import platform
    import sysconfig
    from unittest.mock import Mock
    from chimerax.bundle_builder import bundle_builder, bundle_builder_toml

    monkeypatch.setattr(sys, "platform", system)
    monkeypatch.setattr(platform, "mac_ver", lambda: (version, (), ""))
    monkeypatch.setattr(sysconfig, "get_platform", lambda: "macosx-universal2")
    exe = (bundle_builder_toml._CExecutable("demo.exe", {}) if toml else
           bundle_builder._CExecutable("demo.exe", "tools", None))
    compiler = Mock()
    args = ["existing"]
    monkeypatch.setattr(exe, "compile_objects", Mock(return_value=(compiler, ["demo.o"], args)))
    assert exe.compile(None, [], debug=True) is compiler.executable_filename.return_value
    expected = ["existing"]
    if system == "linux":
        expected.append("-Wl,-rpath,$ORIGIN" + ("" if toml else "/tools"))
    elif system == "darwin":
        expected.append("-Wl,-rpath,@loader_path")
        if toml and version == "11.0":
            expected.extend(["-arch", "arm64", "-arch", "x86_64"])
    compiler.link_executable.assert_called_once_with(
        ["demo.o"], "demo" if system == "win32" else "demo.exe",
        output_dir="src/bin" if toml else os.path.join("src", "tools"),
        extra_preargs=expected, target_lang=exe.target_lang, debug=True,
    )
