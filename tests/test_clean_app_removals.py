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
    # Apple's linker ad-hoc signs arm64 binaries automatically, but leaves
    # x86_64 binaries unsigned; preserve whichever state each library had.
    was_signed = {
        lib: subprocess.run(["codesign", "-v", str(lib)],
                            capture_output=True).returncode == 0
        for lib in (lib_linker, lib_adhoc)
    }
    assert was_signed[lib_adhoc]

    freed = clean_app.strip_macos_binaries(str(app))
    assert freed > 0
    for lib in (lib_linker, lib_adhoc):
        syms = subprocess.run(["nm", str(lib)], capture_output=True, text=True,
                              check=True).stdout
        assert "local_helper_0" not in syms
        assert "_exported" in syms
        if was_signed[lib]:
            assert subprocess.run(["codesign", "-v", str(lib)],
                                  capture_output=True).returncode == 0
        else:
            assert clean_app._codesign_kind(str(lib)) == "unsigned"
        assert not (lib.parent / (lib.name + clean_app.STRIP_SUFFIX)).exists()


def _make_pe(machine=0x8664, pe32_plus=True, signed=False, num_symbols=0,
             section_names=(), section_specs=(), import_dir=(0, 0),
             iat_dir=(0, 0), payload=b""):
    import struct

    dos = bytearray(64)
    dos[:2] = b"MZ"
    struct.pack_into("<I", dos, 60, 64)

    opt_size = 240 if pe32_plus else 224
    opt = bytearray(opt_size)
    struct.pack_into("<H", opt, 0, 0x20B if pe32_plus else 0x10B)
    rva_off, dd_off = (108, 112) if pe32_plus else (92, 96)
    struct.pack_into("<I", opt, rva_off, 16)
    if import_dir != (0, 0):
        struct.pack_into("<II", opt, dd_off + 8, *import_dir)
    if signed:
        struct.pack_into("<II", opt, dd_off + 32, 0x1000, 256)
    if iat_dir != (0, 0):
        struct.pack_into("<II", opt, dd_off + 96, *iat_dir)

    specs = list(section_specs) + [
        (name, 0, 0, 0, 0) for name in section_names
    ]
    strtab = bytearray(4)
    sec_table = bytearray()
    for name, vsize, va, rsize, characteristics in specs:
        sec = bytearray(40)
        if len(name) <= 8:
            sec[:len(name)] = name
        else:
            off = len(strtab)
            strtab.extend(name + b"\x00")
            ref = f"/{off}".encode()
            sec[:len(ref)] = ref
        struct.pack_into("<III", sec, 8, vsize, va, rsize)
        struct.pack_into("<I", sec, 36, characteristics)
        sec_table.extend(sec)

    body_start = 64 + 4 + 20 + opt_size + len(sec_table)
    has_strtab = len(strtab) > 4
    symtab_offset = body_start + len(payload) if (num_symbols or has_strtab) else 0
    coff = struct.pack(
        "<HHIIIHH",
        machine,
        len(specs),
        0,
        symtab_offset,
        num_symbols,
        opt_size,
        0x2002,
    )
    tail = payload
    if symtab_offset:
        tail += bytes(num_symbols * 18)
        struct.pack_into("<I", strtab, 0, len(strtab))
        tail += bytes(strtab)
    return bytes(dos) + b"PE\0\0" + coff + bytes(opt) + bytes(sec_table) + tail


def test_pe_info_detects_machine_signatures_and_debug_symbols(clean_app, tmp_path):
    x64_clean = _write(tmp_path / "clean.dll", _make_pe(0x8664))
    x86_signed = _write(tmp_path / "signed.dll", _make_pe(0x014C, pe32_plus=False, signed=True))
    x64_symtab = _write(tmp_path / "symtab.dll", _make_pe(0x8664, num_symbols=10))
    x64_dwarf = _write(tmp_path / "dwarf.dll", _make_pe(0x8664, section_names=(b".text", b".debug_info")))
    arm64_short = _write(tmp_path / "short.dll", _make_pe(0xAA64, section_names=(b".stab",)))
    not_pe = _write(tmp_path / "readme.txt", b"hello world")

    assert clean_app.pe_info(str(x64_clean)) == (0x8664, False, False)
    assert clean_app.pe_info(str(x86_signed)) == (0x014C, True, False)
    assert clean_app.pe_info(str(x64_symtab)) == (0x8664, False, True)
    assert clean_app.pe_info(str(x64_dwarf)) == (0x8664, False, True)
    assert clean_app.pe_info(str(arm64_short)) == (0xAA64, False, True)
    assert clean_app.pe_info(str(not_pe)) is None


def test_remove_wrong_arch_windows_libs(clean_app, tmp_path):
    sp = tmp_path
    x86_dll = _write(sp / "openvr/win32/openvr_api.dll", _make_pe(0x014C, pe32_plus=False))
    arm_pyd = _write(sp / "pkg/ext_arm64.pyd", _make_pe(0xAA64))
    x64_dll = _write(sp / "openvr/win64/openvr_api.dll", _make_pe(0x8664))
    x86_exe = _write(sp / "pip/_vendor/distlib/t32.exe", _make_pe(0x014C, pe32_plus=False))

    freed = clean_app.remove_wrong_arch_windows_libs(str(sp), "AMD64")

    assert freed == len(_make_pe(0x014C, pe32_plus=False)) + len(_make_pe(0xAA64))
    assert not x86_dll.exists()
    assert not (sp / "openvr/win32").exists()
    assert not arm_pyd.exists()
    assert x64_dll.exists()
    assert x86_exe.exists()


def test_strip_windows_binaries_skips_signed_and_handles_locks(
        clean_app, tmp_path, monkeypatch):
    import os

    stripped_bytes = _make_pe(0x8664)
    unstripped_bytes = _make_pe(0x8664, num_symbols=8, payload=b"S" * 128)
    signed_bytes = _make_pe(0x8664, signed=True, num_symbols=8, payload=b"S" * 128)

    target = _write(tmp_path / "lib/openblas.dll", unstripped_bytes)
    hardlink = tmp_path / "lib/openblas_copy.dll"
    os.link(target, hardlink)
    locked = _write(tmp_path / "bin/locked.dll", unstripped_bytes)
    signed = _write(tmp_path / "bin/signed.dll", signed_bytes)
    clean = _write(tmp_path / "bin/clean.dll", stripped_bytes)

    stripped_paths = []

    def fake_run(cmd, **kw):
        assert cmd[1] == "--strip-unneeded"
        copy = Path(cmd[2])
        stripped_paths.append(copy.name)
        copy.write_bytes(stripped_bytes)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    real_replace = os.replace

    def fake_replace(src, dst):
        if Path(dst) == locked:
            raise PermissionError("file in use")
        return real_replace(src, dst)

    monkeypatch.setenv("STRIP", "/fake/strip")
    monkeypatch.setattr(clean_app.subprocess, "run", fake_run)
    monkeypatch.setattr(clean_app.os, "replace", fake_replace)

    freed = clean_app.strip_windows_binaries(str(tmp_path))

    assert freed == len(unstripped_bytes) - len(stripped_bytes)
    assert target.read_bytes() == stripped_bytes
    assert os.path.samefile(target, hardlink)
    assert locked.read_bytes() == unstripped_bytes
    assert signed.read_bytes() == signed_bytes
    assert clean.read_bytes() == stripped_bytes
    # Hard-linked openblas.dll / openblas_copy.dll must only be stripped once,
    # regardless of which name os.walk() visits first.
    assert len(stripped_paths) == 2
    assert "locked.dll" + clean_app.STRIP_SUFFIX in stripped_paths
    other = [p for p in stripped_paths if p != "locked.dll" + clean_app.STRIP_SUFFIX]
    assert other[0] in {
        "openblas.dll" + clean_app.STRIP_SUFFIX,
        "openblas_copy.dll" + clean_app.STRIP_SUFFIX,
    }
    assert not list(tmp_path.rglob("*" + clean_app.STRIP_SUFFIX))


def test_strip_windows_binaries_no_strip_tool(clean_app, tmp_path, monkeypatch):
    monkeypatch.delenv("STRIP", raising=False)
    monkeypatch.setattr(clean_app.shutil, "which", lambda _: None)
    lib = _write(tmp_path / "a.dll", _make_pe(0x8664, num_symbols=4))
    assert clean_app.strip_windows_binaries(str(tmp_path)) == 0
    assert lib.exists()


def test_strip_windows_binaries_skips_cygwin_and_readonly_idata(
        clean_app, tmp_path, monkeypatch):
    writable_idata = (b".idata", 0x1000, 0x2000, 0x1000, 0xC0000040)
    readonly_idata = (b".idata", 0x1000, 0x2000, 0x1000, 0x40000040)

    cygwin_bytes = _make_pe(
        0x8664,
        num_symbols=8,
        section_specs=[writable_idata, (b".cygwin_dll_common", 0x100, 0x3000, 0x100, 0xD0000040)],
        import_dir=(0x2000, 0x400),
        payload=b"C" * 128,
    )
    no_iat_bytes = _make_pe(
        0x8664,
        num_symbols=8,
        section_specs=[writable_idata],
        import_dir=(0x2000, 0x400),
        payload=b"N" * 128,
    )
    no_iat_stripped = _make_pe(
        0x8664,
        section_specs=[readonly_idata],
        import_dir=(0x2000, 0x400),
    )
    with_iat_bytes = _make_pe(
        0x8664,
        num_symbols=8,
        section_specs=[writable_idata],
        import_dir=(0x2000, 0x400),
        iat_dir=(0x2100, 0x100),
        payload=b"W" * 128,
    )
    with_iat_stripped = _make_pe(
        0x8664,
        section_specs=[readonly_idata],
        import_dir=(0x2000, 0x400),
        iat_dir=(0x2100, 0x100),
    )

    cygwin = _write(tmp_path / "amber20/bin/cygwin1.dll", cygwin_bytes)
    no_iat = _write(tmp_path / "bin/no_iat.dll", no_iat_bytes)
    with_iat = _write(tmp_path / "bin/with_iat.exe", with_iat_bytes)

    assert clean_app.pe_is_cygwin_runtime(str(cygwin))
    assert not clean_app.pe_is_cygwin_runtime(str(no_iat))
    assert clean_app.pe_imports_writable(str(no_iat))

    stripped_names = []

    def fake_run(cmd, **kw):
        copy = Path(cmd[2])
        stripped_names.append(copy.name)
        if copy.name.startswith("no_iat.dll"):
            copy.write_bytes(no_iat_stripped)
        elif copy.name.startswith("with_iat.exe"):
            copy.write_bytes(with_iat_stripped)
        else:
            raise AssertionError(f"unexpected strip target: {copy}")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setenv("STRIP", "/fake/strip")
    monkeypatch.setattr(clean_app.subprocess, "run", fake_run)

    freed = clean_app.strip_windows_binaries(str(tmp_path))

    # cygwin1.dll is skipped before invoking strip; no_iat.dll is kept
    # unstripped because strip made .idata read-only with no IAT directory;
    # with_iat.exe has an IAT directory so stripping it succeeds.
    assert cygwin.read_bytes() == cygwin_bytes
    assert no_iat.read_bytes() == no_iat_bytes
    assert with_iat.read_bytes() == with_iat_stripped
    assert freed == len(with_iat_bytes) - len(with_iat_stripped)
    assert sorted(stripped_names) == [
        "no_iat.dll" + clean_app.STRIP_SUFFIX,
        "with_iat.exe" + clean_app.STRIP_SUFFIX,
    ]
    assert not list(tmp_path.rglob("*" + clean_app.STRIP_SUFFIX))


def test_remove_tkinter_matches_tcl9_windows_dll(clean_app, tmp_path):
    dlls = tmp_path / "DLLs"
    tk9 = _write(dlls / "tcl9tk90.dll")
    tcl9 = _write(dlls / "tcl90.dll")
    keep = _write(dlls / "libssl-3.dll")

    freed = clean_app.remove_tkinter(str(tmp_path), str(tmp_path / "Lib"), str(tmp_path / "Scripts"))

    assert freed == 32
    assert not tk9.exists()
    assert not tcl9.exists()
    assert keep.exists()
