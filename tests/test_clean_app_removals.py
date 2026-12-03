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


def test_remove_compiled_sources(clean_app, tmp_path):
    sp = tmp_path
    removed = [
        _write(sp / "fontTools/misc/bezierTools.c"),
        _write(sp / "cftime/_cftime.c"),
        _write(sp / "cftime/_cftime.pyx"),
        _write(sp / "line_profiler/_line_profiler.cpp"),
        _write(sp / "lxml/etree.pyx"),
        _write(sp / "lxml/parser.pxi"),
        _write(sp / "debugpy/_vendored/pydevd/_pydevd_frame_eval/pydevd_frame_evaluator.c"),
        _write(sp / "debugpy/_vendored/pydevd/_pydevd_frame_eval/pydevd_frame_evaluator.template.pyx"),
    ]
    kept = [
        _write(sp / "fontTools/misc/bezierTools.cpython-314-darwin.so"),
        _write(sp / "cftime/_cftime.cpython-314-darwin.so"),
        _write(sp / "line_profiler/_line_profiler.cpython-314-darwin.so"),
        _write(sp / "lxml/etree.cpython-314-darwin.so"),
        _write(sp / "blosc2/matmul_kernels.c"),
        _write(sp / "numpy/_core/include/numpy/__multiarray_api.c"),
        _write(sp / "Cython/Utility/ObjectHandling.c"),
        _write(sp / "chimerax/atomic/cymol.pyx"),
        _write(sp / "chimerax/atomic/cymol.cpython-314-darwin.so"),
    ]

    freed = clean_app.remove_compiled_sources(str(sp))

    assert freed == 16 * len(removed)
    assert all(not p.exists() for p in removed)
    assert all(p.exists() for p in kept)
    assert clean_app.remove_compiled_sources(str(sp)) == 0


def test_remove_sphinx_locales(clean_app, tmp_path):
    sp = tmp_path
    removed = [
        _write(sp / "sphinx/locale/fr/LC_MESSAGES/sphinx.mo"),
        _write(sp / "sphinx/locale/fr/LC_MESSAGES/sphinx.po"),
        _write(sp / "sphinx/locale/en_GB/LC_MESSAGES/sphinx.po"),
        _write(sp / "sphinx/locale/sphinx.pot"),
        _write(sp / "sphinx/locale/.tx/config"),
        _write(sp / "sphinxcontrib/htmlhelp/locales/de/LC_MESSAGES/msg.mo"),
        _write(sp / "sphinxcontrib/htmlhelp/locales/en/LC_MESSAGES/msg.po"),
        _write(sp / "pydata_sphinx_theme/locale/ja/LC_MESSAGES/sphinx.mo"),
        _write(sp / "pydata_sphinx_theme/locale/sphinx.pot"),
        _write(sp / "sphinx/search/non-minified-js/french-stemmer.js"),
        _write(sp / "sphinx/search/minified-js/german-stemmer.js"),
    ]
    kept = [
        _write(sp / "sphinx/locale/__init__.py"),
        _write(sp / "sphinx/locale/en_GB/LC_MESSAGES/sphinx.mo"),
        _write(sp / "sphinxcontrib/htmlhelp/locales/en/LC_MESSAGES/msg.mo"),
        _write(sp / "pydata_sphinx_theme/locale/en/LC_MESSAGES/sphinx.mo"),
        _write(sp / "sphinx/search/non-minified-js/base-stemmer.js"),
        _write(sp / "sphinx/search/non-minified-js/english-stemmer.js"),
        _write(sp / "sphinx/search/minified-js/base-stemmer.js"),
        _write(sp / "sphinx/search/minified-js/english-stemmer.js"),
    ]

    freed = clean_app.remove_sphinx_locales(str(sp))

    assert freed == 16 * len(removed)
    assert all(not p.exists() for p in removed)
    assert all(p.exists() for p in kept)
    assert clean_app.remove_sphinx_locales(str(sp)) == 0


def test_remove_typeshed_stubs_and_django_stubs(clean_app, tmp_path):
    sp = tmp_path
    _write(sp / "requests/__init__.py")
    _write(sp / "foo/__init__.py")
    stubs = sp / "jedi/third_party/typeshed/stubs"
    kept = [
        _write(stubs / "requests/requests/__init__.pyi"),
        _write(stubs / "foo/foo-stubs/__init__.pyi"),
        _write(sp / "jedi/third_party/typeshed/stdlib/os/__init__.pyi"),
    ]
    removed = [
        _write(stubs / "pywin32/win32/win32api.pyi"),
        _write(stubs / "pywin32/METADATA.toml"),
        _write(stubs / "decoy/@tests/requests.txt"),
        _write(sp / "jedi/third_party/django-stubs/django-stubs/__init__.pyi"),
    ]

    freed = clean_app.remove_typeshed_stubs(str(sp))

    assert freed == 16 * len(removed)
    assert all(p.exists() for p in kept)
    assert all(not p.exists() for p in removed)
    assert clean_app.remove_typeshed_stubs(str(sp)) == 0


def test_remove_source_maps(clean_app, tmp_path):
    removed = [
        _write(tmp_path / "share/docs/devel/_static/scripts/bootstrap.js.map"),
        _write(tmp_path / "lib/pydata_sphinx_theme/theme.css.map"),
    ]
    kept = [
        _write(tmp_path / "share/docs/devel/_static/scripts/bootstrap.js"),
        _write(tmp_path / "lib/data/density.map"),
    ]

    freed = clean_app.remove_source_maps(str(tmp_path))

    assert freed == 16 * len(removed)
    assert all(not p.exists() for p in removed)
    assert all(p.exists() for p in kept)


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


def test_thin_macos_binaries_drops_32bit_slice_from_rosetta_lib(
        clean_app, tmp_path, monkeypatch):
    fat = b"\xca\xfe\xba\xbe" + (2).to_bytes(4, "big") + bytes(92)
    lib = _write(tmp_path / "lib/libgcc_s.1.dylib", fat)
    calls = []

    def run(cmd, **kw):
        calls.append(cmd)
        if cmd[:2] == ["lipo", "-archs"]:
            return subprocess.CompletedProcess(cmd, 0, "x86_64 i386\n", "")
        if cmd[:2] == ["lipo", "-thin"]:
            assert cmd[2] == "x86_64"
            Path(cmd[cmd.index("-output") + 1]).write_bytes(b"thin64")
            return subprocess.CompletedProcess(cmd, 0)
        raise AssertionError(cmd)

    monkeypatch.setattr(clean_app.subprocess, "run", run)
    freed = clean_app.thin_macos_binaries(str(tmp_path), "arm64")

    assert freed == len(fat) - len(b"thin64")
    assert lib.read_bytes() == b"thin64"


def test_remove_wrong_arch_macos_libs(clean_app, tmp_path, monkeypatch):
    macho = b"\xcf\xfa\xed\xfe" + bytes(60)
    wrong = _write(tmp_path / "openvr/libopenvr_api_32.dylib", macho)
    right = _write(tmp_path / "numpy/_core/ext.so", macho)

    def run(cmd, **kw):
        if cmd[:2] == ["lipo", "-archs"]:
            arch = "x86_64\n" if cmd[2].endswith("libopenvr_api_32.dylib") else "arm64\n"
            return subprocess.CompletedProcess(cmd, 0, arch, "")
        raise AssertionError(cmd)

    monkeypatch.setattr(clean_app.subprocess, "run", run)
    freed = clean_app.remove_wrong_arch_macos_libs(str(tmp_path), "arm64")

    assert freed == len(macho)
    assert not wrong.exists()
    assert right.exists()


@pytest.mark.skipif(
    sys.platform != "darwin" or shutil.which("cc") is None,
    reason="needs macOS and a C compiler",
)
def test_strip_macos_binaries_preserves_exports_and_signatures(clean_app, tmp_path):
    # Generate enough local symbols to shrink by more than a 16 KB Mach-O page
    helpers = "\n".join(
        f"static int local_helper_{i}(int x) {{ return x + {i}; }}"
        for i in range(400)
    )
    calls = " + ".join(f"local_helper_{i}(x)" for i in range(400))
    src = _write(
        tmp_path / "lib.c",
        (f"{helpers}\nint exported(int x) {{ return {calls}; }}\n").encode(),
    )
    app = tmp_path / "app"
    lib_linker = app / "lib/liblinker.dylib"
    lib_adhoc = app / "lib/libadhoc.dylib"
    lib_linker.parent.mkdir(parents=True)
    subprocess.run(["cc", "-O0", "-dynamiclib", str(src), "-o", str(lib_linker)],
                   check=True)
    shutil.copy2(lib_linker, lib_adhoc)
    subprocess.run(["codesign", "-f", "-s", "-", str(lib_adhoc)],
                   check=True, capture_output=True)

    freed = clean_app.strip_macos_binaries(str(app))
    assert freed > 0
    for lib in (lib_linker, lib_adhoc):
        syms = subprocess.run(["nm", str(lib)], capture_output=True, text=True,
                              check=True).stdout
        assert "local_helper_0" not in syms
        assert "_exported" in syms
        assert subprocess.run(["codesign", "-v", str(lib)],
                              capture_output=True).returncode == 0
        assert not (lib.parent / (lib.name + clean_app.STRIP_SUFFIX)).exists()
