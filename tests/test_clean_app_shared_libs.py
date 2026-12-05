"""Tests for clean_app.deduplicate_shared_libraries()."""

import importlib.util
import os
import pathlib
import shutil
import subprocess
import sys

import pytest

_CLEAN_APP = pathlib.Path(__file__).resolve().parents[1] / "utils" / "clean_app.py"


@pytest.fixture(scope="module")
def clean_app():
    spec = importlib.util.spec_from_file_location("clean_app", _CLEAN_APP)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _compile_so(src_path, out_path, *, soname=None, extra_args=()):
    cmd = ["cc", "-shared", "-fPIC", "-o", str(out_path), str(src_path)]
    if soname:
        cmd.append(f"-Wl,-soname,{soname}")
    cmd.extend(extra_args)
    subprocess.run(cmd, check=True)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX relative symlinks")
def test_exact_identical_libraries_deduplicated_and_idempotent(clean_app, tmp_path):
    a_dir = tmp_path / "numpy.libs"
    b_dir = tmp_path / "scipy.libs"
    a_dir.mkdir()
    b_dir.mkdir()
    payload = b"\x7fELF" + b"identical-library-bytes" * 100
    a_lib = a_dir / "libgfortran-040039e1-0352e75f.so.5.0.0"
    b_lib = b_dir / "libgfortran-040039e1-0352e75f.so.5.0.0"
    a_lib.write_bytes(payload)
    b_lib.write_bytes(payload)

    freed = clean_app.deduplicate_shared_libraries(str(tmp_path), system="linux")

    assert freed == len(payload)
    assert not a_lib.is_symlink()
    assert b_lib.is_symlink()
    assert os.readlink(b_lib) == "../numpy.libs/libgfortran-040039e1-0352e75f.so.5.0.0"
    assert b_lib.read_bytes() == payload
    # Second run is a no-op
    assert clean_app.deduplicate_shared_libraries(str(tmp_path), system="linux") == 0


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX relative symlinks")
def test_exact_dedup_succeeds_without_readelf_or_otool(
    clean_app, tmp_path, monkeypatch
):
    """Exact byte-identical deduplication must not require platform binary
    inspection tools (e.g. running the Linux case on a macOS runner)."""
    a_dir = tmp_path / "numpy.libs"
    b_dir = tmp_path / "scipy.libs"
    a_dir.mkdir()
    b_dir.mkdir()
    payload = b"\x7fELF" + b"identical-library-bytes" * 50
    (a_dir / "libfoo-11111111.so.1").write_bytes(payload)
    b_lib = b_dir / "libfoo-11111111.so.1"
    b_lib.write_bytes(payload)

    def missing_tool(*args, **kwargs):
        raise FileNotFoundError(args[0][0])

    monkeypatch.setattr(clean_app.subprocess, "run", missing_tool)
    monkeypatch.setattr(clean_app.shutil, "which", lambda _: None)

    assert clean_app.deduplicate_shared_libraries(str(tmp_path), system="linux") == len(payload)
    assert b_lib.is_symlink()


def test_windows_is_noop(clean_app, tmp_path):
    a_dir = tmp_path / "a.libs"
    b_dir = tmp_path / "b.libs"
    a_dir.mkdir()
    b_dir.mkdir()
    (a_dir / "foo.dll").write_bytes(b"MZ" + b"\x00" * 100)
    (b_dir / "foo.dll").write_bytes(b"MZ" + b"\x00" * 100)

    assert clean_app.deduplicate_shared_libraries(str(tmp_path), system="win32") == 0
    assert not (a_dir / "foo.dll").is_symlink()
    assert not (b_dir / "foo.dll").is_symlink()


@pytest.mark.skipif(
    sys.platform != "linux"
    or not all(shutil.which(t) for t in ("cc", "readelf", "nm")),
    reason="needs Linux ELF toolchain",
)
def test_cross_build_shared_lib_with_transitive_dep_loads_both_orders(
    clean_app, tmp_path
):
    """A vetted library with a strict symbol superset and a sibling dependency
    replaces the smaller copy via relative symlinks, and consumers from both
    packages load and execute cleanly in either import order."""
    a_pkg = tmp_path / "pkg_a"
    a_libs = tmp_path / "pkg_a.libs"
    b_pkg = tmp_path / "imagecodecs"
    b_libs = tmp_path / "imagecodecs.libs"
    for d in (a_pkg, a_libs, b_pkg, b_libs):
        d.mkdir()

    # Sibling helper only in imagecodecs.libs (mirrors libaom for libavif)
    helper_c = tmp_path / "helper.c"
    helper_c.write_text("int helper_mul(int x) { return x * 7; }\n")
    helper_so = b_libs / "libhelper-aaaaaaaa.so.1.0.0"
    _compile_so(helper_c, helper_so, soname=helper_so.name)

    # imagecodecs.libs superset libzstd (links $ORIGIN/libhelper)
    b_zstd_c = tmp_path / "b_zstd.c"
    b_zstd_c.write_text(
        "int helper_mul(int x);\n"
        "int zstd_common(int x) { return helper_mul(x) + 1; }\n"
        "int zstd_extra(int x) { return x + 42; }\n"
    )
    b_zstd_so = b_libs / "libzstd-bbbbbbbb.so.1.5.7"
    _compile_so(
        b_zstd_c, b_zstd_so, soname=b_zstd_so.name,
        extra_args=(
            f"-L{b_libs}", f"-l:{helper_so.name}",
            "-Wl,-rpath,$ORIGIN", "-Wl,--disable-new-dtags",
        ),
    )

    # pkg_a.libs subset libzstd (same stem + exact version, different hash)
    a_zstd_c = tmp_path / "a_zstd.c"
    a_zstd_c.write_text("int zstd_common(int x) { return x * 7 + 1; }\n")
    a_zstd_so = a_libs / "libzstd-11111111.so.1.5.7"
    _compile_so(a_zstd_c, a_zstd_so, soname=a_zstd_so.name)

    # Consumer extension in pkg_a linking pkg_a.libs/libzstd-11111111.so.1.5.7
    a_ext_c = tmp_path / "a_ext.c"
    a_ext_c.write_text(
        "int zstd_common(int x);\n"
        "int call_a(int x) { return zstd_common(x); }\n"
    )
    a_ext_so = a_pkg / "_ext.so"
    _compile_so(
        a_ext_c, a_ext_so,
        extra_args=(
            f"-L{a_libs}", f"-l:{a_zstd_so.name}",
            "-Wl,-rpath,$ORIGIN/../pkg_a.libs", "-Wl,--disable-new-dtags",
        ),
    )

    # Consumer extension in imagecodecs linking imagecodecs.libs/libzstd-bbbbbbbb.so.1.5.7
    b_ext_c = tmp_path / "b_ext.c"
    b_ext_c.write_text(
        "int zstd_common(int x);\n"
        "int zstd_extra(int x);\n"
        "int call_b(int x) { return zstd_common(x) + zstd_extra(x); }\n"
    )
    b_ext_so = b_pkg / "_ext.so"
    _compile_so(
        b_ext_c, b_ext_so,
        extra_args=(
            f"-L{b_libs}", f"-l:{b_zstd_so.name}",
            "-Wl,-rpath,$ORIGIN/../imagecodecs.libs", "-Wl,--disable-new-dtags",
        ),
    )

    orig_size = a_zstd_so.stat().st_size
    freed = clean_app.deduplicate_shared_libraries(str(tmp_path), system="linux")

    assert freed == orig_size
    assert a_zstd_so.is_symlink()
    assert not b_zstd_so.is_symlink()
    assert os.readlink(a_zstd_so) == "../imagecodecs.libs/libzstd-bbbbbbbb.so.1.5.7"
    # Transitive sibling helper is exposed in pkg_a.libs so $ORIGIN finds it
    a_helper = a_libs / helper_so.name
    assert a_helper.is_symlink()
    assert os.readlink(a_helper) == f"../imagecodecs.libs/{helper_so.name}"

    # Verify both extensions load and work in BOTH load orders
    runner = (
        "import ctypes, sys\n"
        "p1, p2, first = sys.argv[1], sys.argv[2], sys.argv[3]\n"
        "if first == 'a':\n"
        "    la, lb = ctypes.CDLL(p1), ctypes.CDLL(p2)\n"
        "else:\n"
        "    lb, la = ctypes.CDLL(p2), ctypes.CDLL(p1)\n"
        "assert la.call_a(3) == 22\n"
        "assert lb.call_b(3) == 67\n"
    )
    for first in ("a", "b"):
        subprocess.run(
            [sys.executable, "-c", runner, str(a_ext_so), str(b_ext_so), first],
            check=True,
        )


@pytest.mark.skipif(
    sys.platform != "linux"
    or not all(shutil.which(t) for t in ("cc", "readelf", "nm")),
    reason="needs Linux ELF toolchain",
)
def test_refuses_when_consumer_symbol_missing(clean_app, tmp_path):
    a_pkg = tmp_path / "pkg_a"
    a_libs = tmp_path / "pkg_a.libs"
    b_libs = tmp_path / "imagecodecs.libs"
    for d in (a_pkg, a_libs, b_libs):
        d.mkdir()

    a_c = tmp_path / "a.c"
    a_c.write_text("int common(void) { return 1; }\nint only_a(void) { return 2; }\n")
    a_so = a_libs / "libzstd-11111111.so.1.5.7"
    _compile_so(a_c, a_so, soname=a_so.name)

    b_c = tmp_path / "b.c"
    b_c.write_text(
        "int common(void) { return 1; }\n"
        "int extra1(void) { return 3; }\n"
        "int extra2(void) { return 4; }\n"
    )
    b_so = b_libs / "libzstd-bbbbbbbb.so.1.5.7"
    _compile_so(b_c, b_so, soname=b_so.name)

    ext_c = tmp_path / "ext.c"
    ext_c.write_text("int only_a(void);\nint f(void) { return only_a(); }\n")
    _compile_so(
        ext_c, a_pkg / "_ext.so",
        extra_args=(f"-L{a_libs}", f"-l:{a_so.name}", "-Wl,-rpath,$ORIGIN/../pkg_a.libs"),
    )

    assert clean_app.deduplicate_shared_libraries(str(tmp_path), system="linux") == 0
    assert not a_so.is_symlink()
    assert not b_so.is_symlink()


@pytest.mark.skipif(
    sys.platform != "linux"
    or not all(shutil.which(t) for t in ("cc", "readelf", "nm")),
    reason="needs Linux ELF toolchain",
)
def test_refuses_version_mismatch_and_non_allowlisted_and_verneed(clean_app, tmp_path):
    a_pkg = tmp_path / "pkg_a"
    a_libs = tmp_path / "pkg_a.libs"
    b_libs = tmp_path / "imagecodecs.libs"
    for d in (a_pkg, a_libs, b_libs):
        d.mkdir()

    # 1. Version mismatch in allowlisted stem (1.5.6 vs 1.5.7)
    src1 = tmp_path / "s1.c"
    src1.write_text("int f1(void) { return 1; }\n")
    src2 = tmp_path / "s2.c"
    src2.write_text("int f1(void) { return 2; }\n")
    v1 = a_libs / "libzstd-11111111.so.1.5.6"
    v2 = b_libs / "libzstd-22222222.so.1.5.7"
    _compile_so(src1, v1, soname=v1.name)
    _compile_so(src2, v2, soname=v2.name)

    # 2. Non-allowlisted stem with different builds (e.g. libhdf5)
    h1 = a_libs / "libhdf5-11111111.so.310.5.1"
    h2 = b_libs / "libhdf5-22222222.so.310.5.1"
    _compile_so(src1, h1, soname=h1.name)
    _compile_so(src2, h2, soname=h2.name)

    # 3. Allowlisted stem + same version, but consumer has ELF VERNEED on a's SONAME
    vscript = tmp_path / "ver.map"
    vscript.write_text("VER_1 { global: vfn; local: *; };\n")
    vc1 = tmp_path / "vc1.c"
    vc1.write_text("int vfn(void) { return 10; }\n")
    vc2 = tmp_path / "vc2.c"
    vc2.write_text("int vfn(void) { return 10; }\nint extra(void) { return 20; }\n")
    va = a_libs / "liblcms2-11111111.so.2.0.19"
    vb = b_libs / "liblcms2-22222222.so.2.0.19"
    _compile_so(vc1, va, soname=va.name, extra_args=(f"-Wl,--version-script={vscript}",))
    _compile_so(vc2, vb, soname=vb.name, extra_args=(f"-Wl,--version-script={vscript}",))
    ext_c = tmp_path / "vext.c"
    ext_c.write_text("int vfn(void);\nint call_v(void) { return vfn(); }\n")
    _compile_so(
        ext_c, a_pkg / "_vext.so",
        extra_args=(f"-L{a_libs}", f"-l:{va.name}", "-Wl,-rpath,$ORIGIN/../pkg_a.libs"),
    )

    assert clean_app.deduplicate_shared_libraries(str(tmp_path), system="linux") == 0
    for lib in (v1, v2, h1, h2, va, vb):
        assert not lib.is_symlink()


@pytest.mark.skipif(
    sys.platform != "linux"
    or not all(shutil.which(t) for t in ("cc", "readelf", "nm")),
    reason="needs Linux ELF toolchain",
)
def test_refuses_conflicting_transitive_sibling_abi(clean_app, tmp_path):
    """Refuse to share a library whose transitive sibling dependency conflicts
    with a different version of the same stem already in the target dir
    (e.g. libjpeg.so.8 vs libjpeg.so.62)."""
    a_libs = tmp_path / "pkg_a.libs"
    b_libs = tmp_path / "imagecodecs.libs"
    a_libs.mkdir()
    b_libs.mkdir()

    j_c = tmp_path / "j.c"
    j_c.write_text("int jfn(void) { return 1; }\n")
    j62 = a_libs / "libjpeg-11111111.so.62.4.0"
    j8 = b_libs / "libjpeg-22222222.so.8.3.2"
    _compile_so(j_c, j62, soname=j62.name)
    _compile_so(j_c, j8, soname=j8.name)

    a_c = tmp_path / "a.c"
    a_c.write_text("int common(void) { return 1; }\n")
    a_so = a_libs / "libavif-11111111.so.16.4.2"
    _compile_so(a_c, a_so, soname=a_so.name)

    b_c = tmp_path / "b.c"
    b_c.write_text("int jfn(void);\nint common(void) { return jfn(); }\nint extra(void) { return 2; }\n")
    b_so = b_libs / "libavif-22222222.so.16.4.2"
    _compile_so(
        b_c, b_so, soname=b_so.name,
        extra_args=(f"-L{b_libs}", f"-l:{j8.name}", "-Wl,-rpath,$ORIGIN"),
    )

    assert clean_app.deduplicate_shared_libraries(str(tmp_path), system="linux") == 0
    assert not a_so.is_symlink()
    assert not b_so.is_symlink()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX relative symlinks")
def test_macos_dylibs_deduplication_and_deterministic_keeper(
    clean_app, tmp_path, monkeypatch
):
    pil_dylibs = tmp_path / "PIL" / ".dylibs"
    ic_dylibs = tmp_path / "imagecodecs" / ".dylibs"
    pil_dylibs.mkdir(parents=True)
    ic_dylibs.mkdir(parents=True)
    macho = b"\xcf\xfa\xed\xfe" + bytes(64)

    pil_avif = pil_dylibs / "libavif.16.4.2.dylib"
    ic_avif = ic_dylibs / "libavif.16.4.2.dylib"
    ic_aom = ic_dylibs / "libaom.3.14.1.dylib"
    pil_ext = tmp_path / "PIL" / "_avif.cpython-314-darwin.so"
    pil_avif.write_bytes(macho + b"pil" * 50)
    ic_avif.write_bytes(macho + b"ic" * 20)
    ic_aom.write_bytes(macho + b"aom" * 10)
    pil_ext.write_bytes(macho)

    monkeypatch.setattr(clean_app.shutil, "which", lambda t: f"/usr/bin/{t}")

    def fake_needed(path, system):
        name = os.path.basename(path)
        if name == "_avif.cpython-314-darwin.so":
            return ["libavif.16.4.2.dylib"]
        if path == str(ic_avif):
            return ["libaom.3.14.1.dylib"]
        return []

    def fake_defs(path, system):
        if path == str(pil_avif):
            return {"_avifDecoderCreate", "_avifEncoderCreate"}
        if path == str(ic_avif):
            return {"_avifDecoderCreate", "_avifEncoderCreate", "_avifExtra"}
        return set()

    def fake_undefs(path, system):
        if path == str(pil_ext):
            return {"_avifDecoderCreate", "_avifEncoderCreate"}
        return set()

    monkeypatch.setattr(clean_app, "_lib_needed", fake_needed)
    monkeypatch.setattr(clean_app, "_lib_defined_symbols", fake_defs)
    monkeypatch.setattr(clean_app, "_lib_undefined_symbols", fake_undefs)

    expected = pil_avif.stat().st_size
    freed = clean_app.deduplicate_shared_libraries(str(tmp_path), system="darwin")

    assert freed == expected
    assert pil_avif.is_symlink()
    assert not ic_avif.is_symlink()
    assert os.readlink(pil_avif) == "../../imagecodecs/.dylibs/libavif.16.4.2.dylib"
    assert (pil_dylibs / "libaom.3.14.1.dylib").is_symlink()
    assert os.readlink(pil_dylibs / "libaom.3.14.1.dylib") == "../../imagecodecs/.dylibs/libaom.3.14.1.dylib"
