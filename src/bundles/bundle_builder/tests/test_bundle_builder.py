import importlib.metadata
import os
import tempfile
from xml.etree import ElementTree

import pytest
from chimerax.bundle_builder import (
    BundleBuilder,
    BundleBuilderTOML,
    bundle_builder_toml,
)

# Minimal pyproject.toml content for testing
MINIMAL_PYPROJECT_TOML = """
[build-system]
requires = ["setuptools", "ChimeraX-BundleBuilder"]
build-backend = "chimerax.bundle_builder.cx_pep517"

[project]
name = "ChimeraX-TestBundle"
license = { text = "Free for non-commercial use" }
authors = [{name = "Test", email = "test@test.com"}]
description = "Test bundle"
dependencies = ["ChimeraX-Core ~=1.0"]
dynamic = ["classifiers", "requires-python", "version"]

[project.urls]
Home = "https://example.com"

[tool.chimerax]
min-session-version = 1
max-session-version = 1
categories = ["General"]
classifiers = ["Development Status :: 2 - Pre-Alpha"]
"""

@pytest.mark.parametrize("kind", ["wheel", "editable", "sdist"])
def test_backend_delivers_requested_archive(temp_bundle, tmp_path, kind):
    from pathlib import Path
    import subprocess
    import sys
    import tarfile
    import zipfile

    directory, _ = temp_bundle
    dist = Path(directory) / "dist"
    dist.mkdir()
    for name in ("previous.whl", "previous.tar.gz", "previous.zip"):
        (dist / name).write_bytes(b"unrelated archive")
    output = tmp_path / "frontend"
    output.mkdir()
    script = ("from chimerax.bundle_builder import cx_pep517 as backend\n"
              "from pathlib import Path\nimport sys\n"
              "name = getattr(backend, 'build_' + sys.argv[1])(sys.argv[2])\n"
              "Path('result.txt').write_text(name)")
    subprocess.run([sys.executable, "-I", "-c", script, kind, str(output)], cwd=directory, check=True)
    archive, = output.iterdir()
    assert archive.name == (Path(directory) / "result.txt").read_text()
    if kind == "sdist":
        if zipfile.is_zipfile(archive):
            with zipfile.ZipFile(archive) as zipped:
                paths = zipped.namelist()
        else:
            with tarfile.open(archive) as tar:
                paths = tar.getnames()
        assert any(path.endswith("/pyproject.toml") for path in paths)
    else:
        with zipfile.ZipFile(archive) as wheel:
            assert any(path.endswith(".dist-info/WHEEL") for path in wheel.namelist())
            assert any(path.endswith(".pth") for path in wheel.namelist()) == (kind == "editable")


MINIMAL_INIT_PY = '''
__version__ = "1.0.0"
'''


@pytest.mark.parametrize("fetch_table", [False, True], ids=["opener-list", "single-fetch-table"])
def test_toml_format_providers(temp_bundle, fetch_table):
    from pathlib import Path

    directory, manifest = temp_bundle
    with Path(manifest).open("a") as f:
        f.write("""
[tool.chimerax.data-format.Example]
suffixes = [".ex"]
save = { is-default = false }
[[tool.chimerax.data-format.Example.open]]
type = "fetch"
name = "remote"
[[tool.chimerax.data-format.Example.open]]
want-path = true
""")
        if fetch_table:
            f.write('\n[tool.chimerax.data-format.Second.open]\ntype = "fetch"\nname = "second-fetch"\n')
        f.write('\n[tool.chimerax.toolbar.Empty]\n')
    data = bundle_builder_toml.read_toml(manifest)
    bundle = BundleBuilderTOML(MockLogger(), data, bundle_path=directory)
    again = BundleBuilderTOML(MockLogger(), data, bundle_path=directory)
    assert again.classifiers == bundle.classifiers
    assert [tab.name for tab in bundle.toolbars] == ["tab-empty"]
    if fetch_table:
        second = bundle.format_readers[-1]
        assert second.name == "second-fetch" and second.attrs["format_name"] == "Second"
    fetch, read = bundle.format_readers[:2]
    assert fetch.name == "remote" and fetch.attrs["format_name"] == "Example"
    assert read.name == "Example" and read.attrs["want-path"]
    assert str(bundle.format_savers[0]) == "ChimeraX :: Provider :: Example :: save command :: is_default:false :: compression_okay:true"


class MockLogger:
    """Mock logger for testing."""
    def info(self, msg):
        pass

    def warning(self, msg):
        pass

    def error(self, msg):
        pass


@pytest.fixture
def temp_bundle():
    """Create a temporary bundle directory with minimal pyproject.toml."""
    with tempfile.TemporaryDirectory() as tmpdir:
        bundle_dir = os.path.join(tmpdir, "test_bundle")
        src_dir = os.path.join(bundle_dir, "src")
        os.makedirs(src_dir)

        # Write pyproject.toml
        toml_path = os.path.join(bundle_dir, "pyproject.toml")
        with open(toml_path, "w") as f:
            f.write(MINIMAL_PYPROJECT_TOML)

        # Write src/__init__.py with version
        init_path = os.path.join(src_dir, "__init__.py")
        with open(init_path, "w") as f:
            f.write(MINIMAL_INIT_PY)

        yield bundle_dir, toml_path


def test_platform_package_and_extra_files_in_wheel(temp_bundle):
    from pathlib import Path
    import subprocess
    import sys
    from zipfile import ZipFile

    bundle_dir, manifest = map(Path, temp_bundle)
    with manifest.open("a") as f:
        print('[tool.chimerax.package-data]\n"src/assets/" = ["base.txt"]', file=f)
        print(f'[tool.chimerax.package-data.platform.{sys.platform}]\n"src/assets/" = ["local.txt"]', file=f)
        print('[tool.chimerax.extra-files]\n"src/assets/" = ["external/common.txt"]', file=f)
        print(f'[tool.chimerax.extra-files.platform.{sys.platform}]\n"src/assets/" = ["external/extra.txt"]', file=f)
        print('[tool.chimerax.extra-files.platform.other]\n"src/assets/" = ["external/skipped.txt"]', file=f)
    for path in ("src/assets/base.txt", "src/assets/local.txt", "external/extra.txt", "external/common.txt", "external/skipped.txt"):
        source = bundle_dir / path
        source.parent.mkdir(exist_ok=True)
        source.write_text(path)
    subprocess.run([sys.executable, "-I", "-m", "chimerax.bundle_builder", "--build", "."], cwd=bundle_dir, check=True)
    wheel, = (bundle_dir / "dist").glob("*.whl")
    with ZipFile(wheel) as archive:
        texts = {name.split("/")[-1]: archive.read(name).decode() for name in archive.namelist()
                 if name.endswith(".txt") and ".dist-info/" not in name}
    assert texts == {"base.txt": "src/assets/base.txt", "local.txt": "src/assets/local.txt",
                     "extra.txt": "external/extra.txt", "common.txt": "external/common.txt"}


def test_from_path_uses_bundle_path_not_cwd(temp_bundle):
    """Test that Bundle.from_path uses the specified bundle path, not os.getcwd().

    This is a regression test for GitHub issue #212 where editable installs
    would use the wrong path because Bundle.__init__ was using os.getcwd()
    instead of the actual bundle path passed to from_path.
    """
    from chimerax.bundle_builder import BundleBuilderTOML

    bundle_dir, _ = temp_bundle
    logger = MockLogger()

    # Save original cwd
    original_cwd = os.getcwd()

    try:
        # Change to a different directory (temp directory root)
        different_dir = os.path.dirname(bundle_dir)
        os.chdir(different_dir)

        # Create bundle from path - this should use bundle_dir, not cwd
        bundle = BundleBuilderTOML.from_path(logger, bundle_dir)

        # The bundle path should be the bundle_dir, not the current working directory
        # Use realpath to handle macOS /var -> /private/var symlink
        assert os.path.realpath(bundle.path) == os.path.realpath(bundle_dir), (
            f"Bundle.path should be '{bundle_dir}' but got '{bundle.path}'. "
            f"Current working directory was '{os.getcwd()}'"
        )
    finally:
        os.chdir(original_cwd)


def test_from_toml_file_uses_bundle_path_not_cwd(temp_bundle):
    """Test that Bundle.from_toml_file uses the toml file's directory, not os.getcwd()."""
    from chimerax.bundle_builder import BundleBuilderTOML

    bundle_dir, toml_path = temp_bundle
    logger = MockLogger()

    # Save original cwd
    original_cwd = os.getcwd()

    try:
        # Change to a different directory
        different_dir = os.path.dirname(bundle_dir)
        os.chdir(different_dir)

        # Create bundle from toml file path
        bundle = BundleBuilderTOML.from_toml_file(logger, toml_path)

        # The bundle path should be the directory containing pyproject.toml
        # Use realpath to handle macOS /var -> /private/var symlink
        assert os.path.realpath(bundle.path) == os.path.realpath(bundle_dir), (
            f"Bundle.path should be '{bundle_dir}' but got '{bundle.path}'. "
            f"Current working directory was '{os.getcwd()}'"
        )
    finally:
        os.chdir(original_cwd)


def test_bundle_path_is_absolute(temp_bundle):
    """Test that Bundle.path is always an absolute path."""
    from chimerax.bundle_builder import BundleBuilderTOML

    bundle_dir, _ = temp_bundle
    logger = MockLogger()

    # Save original cwd
    original_cwd = os.getcwd()

    try:
        # Change to parent of bundle dir
        parent_dir = os.path.dirname(bundle_dir)
        os.chdir(parent_dir)

        # Use relative path to create bundle
        rel_path = os.path.basename(bundle_dir)
        bundle = BundleBuilderTOML.from_path(logger, rel_path)

        # The bundle path should be absolute
        assert os.path.isabs(bundle.path), (
            f"Bundle.path should be absolute but got '{bundle.path}'"
        )
        # Use realpath to handle macOS /var -> /private/var symlink
        assert os.path.realpath(bundle.path) == os.path.realpath(bundle_dir)
    finally:
        os.chdir(original_cwd)


def test_toml_core_build_requirement_accepts_prerelease(temp_bundle, monkeypatch):
    bundle_dir, _ = temp_bundle
    bundle = BundleBuilderTOML.from_path(MockLogger(), bundle_dir)
    bundle.bundle_info["build-system"]["requires"] = ["ChimeraX-Core>=1"]
    monkeypatch.setattr(bundle_builder_toml, "version", lambda _: "1.1rc1")

    bundle._check_build_requires()


def test_xml_core_build_requirement_accepts_prerelease(monkeypatch):
    xml = ElementTree.fromstring(
        '<BundleInfo><Dependencies><Dependency name="ChimeraX-Core" '
        'version=">=1" build="true" /></Dependencies></BundleInfo>'
    )
    builder = BundleBuilder.__new__(BundleBuilder)
    builder.check_build_dependencies = True
    builder._used_elements = set()
    builder._platform_names = ()
    monkeypatch.setattr(importlib.metadata, "version", lambda _: "1.1rc1")

    builder._get_dependencies(xml)
    assert builder.dependencies == ["ChimeraX-Core >=1"]


def test_toml_classifier_quoting():
    assert bundle_builder_toml.quote_if_necessary("") == '""'
    assert bundle_builder_toml.quote_if_necessary("a b") == '"a b"'
    assert bundle_builder_toml.quote_if_necessary("a,b", {",": ":"}) == '"a:b"'
