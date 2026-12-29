#
# vi:set expandtab shiftwidth=4:
#
# Post-install cleanup up of application directory
#
import sys
import os
import platform
import re
import shutil
import struct
import subprocess
import sysconfig
from concurrent.futures import ThreadPoolExecutor


def clean_app(chimerax_root, keep_debug_info=False, repack=False):
    """Clean application tree for distribution

    Returns whether it succeeded: prune_pyside6 fails if a Qt binding or
    library it removed turns out to be used, and repack_parmed fails if a
    new ParmEd loads its templates differently.

    Recompressing ParmEd's templates is slow and only shrinks the
    distributed app, so it runs only when 'repack' is true (CI builds).
    """
    site_packages = sysconfig.get_path("purelib")
    # Each of these touches a distinct part of the tree, so they run at once.
    # Size the pool explicitly so all 7 steps run concurrently even on small
    # runners where ThreadPoolExecutor's default (cpu_count + 4) is smaller.
    with ThreadPoolExecutor(max_workers=7) as pool:
        pruned = pool.submit(prune_pyside6, site_packages)
        repacked = pool.submit(repack_parmed, site_packages) if repack else None
        steps = [
            pool.submit(remove_tkinter, sys.base_prefix,
                        sysconfig.get_path("stdlib"),
                        sysconfig.get_path("scripts")),
            pool.submit(remove_babel_locales, site_packages),
            pool.submit(remove_sphinx_locales, site_packages),
            pool.submit(remove_typeshed_stubs, site_packages),
            pool.submit(remove_unused_pyopengl, site_packages),
        ]
        for step in steps:
            step.result()
        ok = pruned.result()
        if repacked is not None:
            ok = repacked.result() and ok
    if sys.platform != "win32":
        remove_debugpy_windows_helpers(site_packages)
    # These walk site-packages or the whole app tree, so they wait for the
    # targeted removals above (e.g., remove_package_tests would otherwise
    # race with remove_typeshed_stubs deleting jedi's stubs).
    remove_package_tests(site_packages)
    remove_compiled_sources(site_packages)
    remove_source_maps(chimerax_root)
    remove_pycache(chimerax_root)
    with ThreadPoolExecutor() as pool:
        steps = [pool.submit(remove_foreign_binaries, chimerax_root,
                             sys.platform, platform.machine())]
        if sys.platform == "darwin":
            # On macOS, remove_foreign_binaries only removes files that are
            # not Mach-O, and these are only Mach-O
            steps.append(pool.submit(thin_macos_binaries, chimerax_root,
                                     platform.machine()))
        for step in steps:
            step.result()
    if sys.platform == "darwin":
        remove_wrong_arch_macos_libs(site_packages, platform.machine())
    if sys.platform == "win32":
        remove_wrong_arch_windows_libs(site_packages, platform.machine())
    # The binary scanner opens PDBs too; Windows cannot delete them while
    # another thread has them open.
    if sys.platform == "win32" and not keep_debug_info:
        remove_windows_debug_symbols(chimerax_root)
        strip_windows_binaries(chimerax_root)
    # After remove_foreign_binaries, so other platforms' ELF files are gone
    if sys.platform == "linux" and not keep_debug_info:
        strip_debug_info(chimerax_root)
    if sys.platform == "darwin" and not keep_debug_info:
        strip_macos_binaries(chimerax_root)
    return ok
    # TODO: figure this out
    #   removing scripts makes multiple "make installs" without
    #   a "make clean" inbetween fail and removes scripts that
    #   would be needed for developers to make documentation
    # remove_scripts(chimerax_root)


def prune_pyside6(site_packages):
    """Remove the Qt modules, tools and data ChimeraX does not use, with
    prereqs/pips/prune_pyside6.py, returning whether it succeeded

    It runs here rather than when PySide6 is installed, since nothing that
    runs before the end of the build depends on it.
    """
    import importlib.util

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        os.pardir, "prereqs", "pips", "prune_pyside6.py")
    spec = importlib.util.spec_from_file_location("prune_pyside6", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.prune(site_packages)


def repack_parmed(site_packages):
    """Recompress ParmEd's CCD residue templates with
    prereqs/pips/repack_parmed.py, returning whether it succeeded
    """
    import importlib.util

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        os.pardir, "prereqs", "pips", "repack_parmed.py")
    spec = importlib.util.spec_from_file_location("repack_parmed", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.repack(site_packages)


def remove_debugpy_windows_helpers(site_packages):
    attach = os.path.join(site_packages, "debugpy", "_vendored", "pydevd",
                          "pydevd_attach_to_process")
    for name in ("winappdbg", "windows"):
        path = os.path.join(attach, name)
        if os.path.isdir(path):
            shutil.rmtree(path)


def remove_pycache(chimerax_root):
    """remove unwanted __pycache__ directories"""
    for root, dirs, _ in os.walk(chimerax_root):
        if "__pycache__" in dirs:
            dirs.remove("__pycache__")
            path = os.path.join(root, "__pycache__")
            if not os.path.islink(path):
                shutil.rmtree(path)



TEST_DIRS = ("tests", "test")
# tables/__init__.py imports print_versions and test from tables.tests;
# keep only the minimal modules needed for that import to succeed.
TABLES_TEST_KEEP = {"__init__.py", "common.py", "test_suite.py"}
EXTRA_TEST_DATA_DIRS = (
    os.path.join("matplotlib", "mpl-data", "sample_data"),
    os.path.join("jsonschema", "benchmarks"),
)


def imported_at_load(package_dir, name):
    """Check whether a module in package_dir imports its 'name' subpackage
    at the top level (e.g., tables/__init__.py imports tables.tests)"""
    pattern = re.compile(r"^(from \.%s\b|from \. import .*\b%s\b)" % (name, name),
                         re.MULTILINE)
    for fn in os.listdir(package_dir):
        if not fn.endswith(".py"):
            continue
        with open(os.path.join(package_dir, fn), encoding="utf-8",
                  errors="replace") as f:
            if pattern.search(f.read()):
                return True
    return False


def has_stubs(path):
    """Type stubs (e.g., jedi's typeshed copy of django.test) describe real
    modules and are not tests"""
    return any(fn.endswith(".pyi") for fn in os.listdir(path))


def _remove_tree_or_file(path):
    """Remove a file, symlink, or directory tree, returning bytes freed."""
    freed = 0
    if os.path.islink(path) or os.path.isfile(path):
        freed += os.lstat(path).st_size
        os.remove(path)
    elif os.path.isdir(path):
        for root, _, files in os.walk(path):
            for fn in files:
                fp = os.path.join(root, fn)
                freed += os.lstat(fp).st_size
        shutil.rmtree(path)
    return freed


def remove_package_tests(site_packages):
    """Remove third-party packages' test suites, sample data, and benchmarks"""
    test_dirs = []
    for root, dirs, files in os.walk(site_packages):
        if root == site_packages and "chimerax" in dirs:
            # ChimeraX bundles, including chimerax.test, are not third-party
            dirs.remove("chimerax")
        for name in list(dirs):
            if name.lower() not in TEST_DIRS:
                continue
            dirs.remove(name)
            path = os.path.join(root, name)
            if os.path.islink(path) or imported_at_load(root, name) \
                    or has_stubs(path):
                continue
            test_dirs.append(path)
    for d in test_dirs:
        shutil.rmtree(d)
    # Trim tables/tests test modules and fixtures while keeping what
    # tables/__init__.py imports at load time.
    tables_tests = os.path.join(site_packages, "tables", "tests")
    if os.path.isdir(tables_tests) and not os.path.islink(tables_tests):
        for fn in os.listdir(tables_tests):
            if fn in TABLES_TEST_KEEP:
                continue
            _remove_tree_or_file(os.path.join(tables_tests, fn))
    for rel in EXTRA_TEST_DATA_DIRS:
        path = os.path.join(site_packages, rel)
        if os.path.isdir(path) and not os.path.islink(path):
            shutil.rmtree(path)
            test_dirs.append(path)
    return test_dirs


# The standard library's Tk GUI modules
TK_MODULES = ("tkinter", "idlelib", "turtledemo", "turtle.py")
# _tkinter extension module, in lib-dynload or (Windows) DLLs
TK_EXTENSION = re.compile(r"_tkinter\b.*\.(so|pyd)$")
# Tcl/Tk libraries and script directories: libtcl9.0.dylib, libtcl9tk9.0.dylib,
# tcl9.0, tk9.0, itcl4.3.8, thread3.0.6 (macOS, Linux) and tcl86t.dll,
# tk86t.dll (Windows, whose scripts are all in a tcl directory)
TCL_LIBS = re.compile(r"(lib)?(tcl|tk|itcl|thread|tdbc\w*)\d.*")
TCL_DLLS = re.compile(r"(tcl\d+)?(tcl|tk)\d+t?\.dll", re.IGNORECASE)


def remove_tkinter(prefix, stdlib, scripts):
    """Remove tkinter, IDLE, turtle and the Tcl/Tk they use

    ChimeraX's GUI is Qt.  The Tk dialogs left in Segger are from Chimera
    and are never shown.
    """
    paths = [os.path.join(stdlib, name) for name in TK_MODULES]
    for d in (os.path.join(stdlib, "lib-dynload"), os.path.join(prefix, "DLLs")):
        if os.path.isdir(d):
            paths.extend(os.path.join(d, fn) for fn in os.listdir(d)
                         if TK_EXTENSION.match(fn) or TCL_DLLS.fullmatch(fn))
    lib = os.path.join(prefix, "lib")
    if os.path.isdir(lib):
        paths.extend(os.path.join(lib, fn) for fn in os.listdir(lib)
                     if TCL_LIBS.fullmatch(fn))
    paths.append(os.path.join(prefix, "tcl"))
    if os.path.isdir(scripts):
        paths.extend(os.path.join(scripts, fn) for fn in os.listdir(scripts)
                     if fn.startswith("idle"))
    freed = 0
    for path in paths:
        if os.path.islink(path) or os.path.isfile(path):
            freed += os.lstat(path).st_size
            os.remove(path)
        elif os.path.isdir(path):
            for root, _, files in os.walk(path):
                freed += sum(os.lstat(os.path.join(root, fn)).st_size
                             for fn in files)
            shutil.rmtree(path)
    print(f"clean_app: removed {freed / 1e6:.0f} MB of tkinter and Tcl/Tk")
    return freed


# Babel's CLDR data for English and the root locale it inherits from
BABEL_KEEP_LOCALES = re.compile(r"(root|en|en_\w+)\.dat")


def remove_babel_locales(site_packages):
    """Remove Babel's locale data for languages other than English

    Only Sphinx uses Babel, to build ChimeraX's and some Toolshed bundles'
    (e.g., ISOLDE's) English documentation.  The other ~1000 locales are 29 MB.
    """
    locale_dir = os.path.join(site_packages, "babel", "locale-data")
    if not os.path.isdir(locale_dir):
        return 0
    freed = 0
    for fn in os.listdir(locale_dir):
        if not fn.endswith(".dat") or BABEL_KEEP_LOCALES.fullmatch(fn):
            continue
        path = os.path.join(locale_dir, fn)
        freed += os.lstat(path).st_size
        os.remove(path)
    print(f"clean_app: removed {freed / 1e6:.0f} MB of Babel locale data")
    return freed


SPHINX_KEEP_LOCALE_DIR = re.compile(r"en(_\w+)?")
SPHINX_KEEP_STEMMERS = {"base-stemmer.js", "english-stemmer.js"}


def remove_sphinx_locales(site_packages):
    """Remove non-English locales, gettext .po/.pot sources, and non-English
    search stemmers from Sphinx, sphinxcontrib, and pydata_sphinx_theme."""
    locale_dirs = [
        os.path.join(site_packages, "sphinx", "locale"),
        os.path.join(site_packages, "pydata_sphinx_theme", "locale"),
    ]
    sphinxcontrib = os.path.join(site_packages, "sphinxcontrib")
    if os.path.isdir(sphinxcontrib) and not os.path.islink(sphinxcontrib):
        for fn in os.listdir(sphinxcontrib):
            sub = os.path.join(sphinxcontrib, fn)
            if not os.path.isdir(sub) or os.path.islink(sub):
                continue
            for loc_name in ("locale", "locales"):
                loc = os.path.join(sub, loc_name)
                if os.path.isdir(loc) and not os.path.islink(loc):
                    locale_dirs.append(loc)

    freed = 0
    for loc_dir in locale_dirs:
        if not os.path.isdir(loc_dir) or os.path.islink(loc_dir):
            continue
        for entry in os.listdir(loc_dir):
            path = os.path.join(loc_dir, entry)
            if os.path.islink(path):
                continue
            if os.path.isdir(path):
                if entry == "__pycache__":
                    continue
                if SPHINX_KEEP_LOCALE_DIR.fullmatch(entry):
                    # Keep compiled .mo for English, drop gettext .po/.pot sources
                    for root, _, files in os.walk(path):
                        for fn in files:
                            if fn.endswith((".po", ".pot")):
                                freed += _remove_tree_or_file(
                                    os.path.join(root, fn))
                elif entry == ".tx" or os.path.isdir(
                        os.path.join(path, "LC_MESSAGES")):
                    freed += _remove_tree_or_file(path)
            elif entry.endswith((".po", ".pot")):
                freed += _remove_tree_or_file(path)

    for js_dir_name in ("non-minified-js", "minified-js"):
        js_dir = os.path.join(site_packages, "sphinx", "search", js_dir_name)
        if not os.path.isdir(js_dir) or os.path.islink(js_dir):
            continue
        for fn in os.listdir(js_dir):
            if fn.endswith(".js") and fn not in SPHINX_KEEP_STEMMERS:
                freed += _remove_tree_or_file(os.path.join(js_dir, fn))

    print(f"clean_app: removed {freed / 1e6:.2f} MB of Sphinx locale data")
    return freed


def _installed_top_level_names(site_packages):
    """Return top-level package/module names installed in site_packages."""
    names = set()
    if not os.path.isdir(site_packages):
        return names
    for fn in os.listdir(site_packages):
        if fn.endswith((".dist-info", ".egg-info")) or fn == "__pycache__":
            continue
        path = os.path.join(site_packages, fn)
        if os.path.isdir(path):
            names.add(fn)
        elif fn.endswith((".py", ".so", ".pyd")):
            names.add(fn.split(".", 1)[0])
    return names


def remove_typeshed_stubs(site_packages):
    """Remove jedi's typeshed stubs for third-party packages not installed
    in ChimeraX, and django-stubs when django is absent."""
    third_party = os.path.join(site_packages, "jedi", "third_party")
    if not os.path.isdir(third_party) or os.path.islink(third_party):
        return 0
    installed = _installed_top_level_names(site_packages)
    freed = 0
    stubs_dir = os.path.join(third_party, "typeshed", "stubs")
    if os.path.isdir(stubs_dir) and not os.path.islink(stubs_dir):
        for dist in os.listdir(stubs_dir):
            dist_path = os.path.join(stubs_dir, dist)
            if not os.path.isdir(dist_path) or os.path.islink(dist_path):
                continue
            provided = set()
            for entry in os.listdir(dist_path):
                if entry == "METADATA.toml" or entry.startswith("@"):
                    continue
                mod = entry[:-4] if entry.endswith(".pyi") else entry
                if mod.endswith("-stubs"):
                    mod = mod[:-6]
                if mod:
                    provided.add(mod)
            if not (provided & installed):
                freed += _remove_tree_or_file(dist_path)

    django_stubs = os.path.join(third_party, "django-stubs")
    if "django" not in installed and os.path.isdir(django_stubs) \
            and not os.path.islink(django_stubs):
        freed += _remove_tree_or_file(django_stubs)

    print(f"clean_app: removed {freed / 1e6:.2f} MB of unused jedi stubs")
    return freed


COMPILED_SOURCE_EXTS = (".c", ".cpp", ".cc", ".cxx", ".pyx")


def remove_compiled_sources(site_packages):
    """Remove C/C++/Cython source files in third-party packages that already
    have a matching compiled extension alongside them."""
    if not os.path.isdir(site_packages):
        return 0
    freed = 0
    for root, dirs, files in os.walk(site_packages):
        if root == site_packages:
            # Keep ChimeraX bundles and Cython's own code-generation templates
            for skip in ("chimerax", "Cython"):
                if skip in dirs:
                    dirs.remove(skip)
        # Never strip header/include trees (e.g. numpy/_core/include)
        for skip in ("include", "includes"):
            if skip in dirs:
                dirs.remove(skip)
        ext_stems = {fn.split(".", 1)[0] for fn in files
                     if fn.endswith((".so", ".pyd"))}
        if not ext_stems:
            continue
        for fn in files:
            if not fn.endswith(COMPILED_SOURCE_EXTS):
                continue
            stem = os.path.splitext(fn)[0]
            if stem in ext_stems:
                path = os.path.join(root, fn)
                if not os.path.islink(path):
                    freed += _remove_tree_or_file(path)

    # lxml ships .pxi include fragments only used to compile etree/objectify
    lxml_dir = os.path.join(site_packages, "lxml")
    if os.path.isdir(lxml_dir) and not os.path.islink(lxml_dir):
        lxml_files = os.listdir(lxml_dir)
        if any(fn.startswith("etree.") and fn.endswith((".so", ".pyd"))
               for fn in lxml_files):
            for fn in lxml_files:
                if fn.endswith(".pxi"):
                    path = os.path.join(lxml_dir, fn)
                    if not os.path.islink(path):
                        freed += _remove_tree_or_file(path)

    # debugpy's legacy CPython <3.11 frame evaluator sources (uncompiled on 3.11+)
    frame_eval = os.path.join(site_packages, "debugpy", "_vendored", "pydevd",
                              "_pydevd_frame_eval")
    if os.path.isdir(frame_eval) and not os.path.islink(frame_eval):
        for fn in ("pydevd_frame_evaluator.c",
                   "pydevd_frame_evaluator.template.pyx"):
            path = os.path.join(frame_eval, fn)
            if os.path.isfile(path) and not os.path.islink(path):
                freed += _remove_tree_or_file(path)

    print(f"clean_app: removed {freed / 1e6:.2f} MB of compiled C/Cython sources")
    return freed


def remove_source_maps(chimerax_root):
    """Remove JavaScript and CSS source maps (.js.map, .css.map)."""
    freed = 0
    for root, _, files in os.walk(chimerax_root):
        for fn in files:
            if fn.endswith((".js.map", ".css.map")):
                path = os.path.join(root, fn)
                if not os.path.islink(path):
                    freed += _remove_tree_or_file(path)
    print(f"clean_app: removed {freed / 1e6:.2f} MB of CSS/JS source maps")
    return freed


# ChimeraX uses desktop OpenGL with Qt (or EGL for Linux offscreen rendering),
# rather than OpenGL ES, GLUT, GLE's extrusion API, or Tk's Togl widget.
UNUSED_OPENGL_APIS = ("AGL", "GLE", "GLES1", "GLES2", "GLES3", "GLUT", "Tk")
# Keep ARB and KHR: OpenGL.GL's core version modules and shader helpers
# import them internally.  Keep EXT too: openvr's actors use its anisotropic
# texture filtering constants.  These other extension families are unused.
UNUSED_OPENGL_EXTENSIONS = (
    "AMD", "ANGLE", "APPLE", "ARM", "ATI", "DFX", "DMP", "FJ", "GREMEDY",
    "HP", "IBM", "IMG", "INGR", "INTEL", "MESA", "MESAX", "NV", "NVX",
    "OES", "OML", "OVR", "PGI", "QCOM", "REND", "S3", "SGI", "SGIS",
    "SGIX", "SUN", "SUNX", "VIV", "WIN",
)
UNUSED_OPENGL_DLL = re.compile(r"(freeglut|glut|opengle|gle)\d.*\.dll",
                              re.IGNORECASE)


def remove_unused_pyopengl(site_packages):
    """Remove unused PyOpenGL APIs and their matching raw bindings.

    Preserve GLU (error strings), WGL (Windows vsync and OpenXR), GLX
    (Linux OpenXR), EGL, OSMesa, all platform loaders and array handlers,
    and OpenGL_accelerate.  This trims distribution size, without changing
    the OpenGL.GL imports that determine startup time and memory use.
    """
    opengl = os.path.join(site_packages, "OpenGL")
    if not os.path.isdir(opengl) or os.path.islink(opengl):
        return 0
    paths = []
    for base in (opengl, os.path.join(opengl, "raw")):
        if os.path.islink(base):
            continue
        paths.extend(os.path.join(base, name) for name in UNUSED_OPENGL_APIS)
        gl = os.path.join(base, "GL")
        if not os.path.islink(gl):
            paths.extend(os.path.join(gl, name)
                         for name in UNUSED_OPENGL_EXTENSIONS)
    # The wheel includes Windows GLE/GLUT libraries.  Keep their licenses,
    # and leave any unrelated libraries alone.
    dlls = os.path.join(opengl, "DLLS")
    if os.path.isdir(dlls) and not os.path.islink(dlls):
        paths.extend(os.path.join(dlls, fn) for fn in os.listdir(dlls)
                     if UNUSED_OPENGL_DLL.fullmatch(fn))
    freed = 0
    for path in paths:
        if os.path.islink(path) or os.path.isfile(path):
            freed += os.lstat(path).st_size
            os.remove(path)
        elif os.path.isdir(path):
            for root, _, files in os.walk(path):
                freed += sum(os.lstat(os.path.join(root, fn)).st_size
                             for fn in files)
            shutil.rmtree(path)
    print(f"clean_app: removed {freed / 1e6:.2f} MB of unused PyOpenGL APIs")
    return freed


ELF_MAGIC = b"\x7fELF"
MACHO_MAGICS = (b"\xfe\xed\xfa\xce", b"\xfe\xed\xfa\xcf",
                b"\xce\xfa\xed\xfe", b"\xcf\xfa\xed\xfe")
FAT_MACHO_MAGICS = (b"\xca\xfe\xba\xbe", b"\xca\xfe\xba\xbf")
# ELF e_machine values for the architectures ChimeraX is built for
ELF_MACHINES = {"x86_64": 62, "amd64": 62, "aarch64": 183, "arm64": 183}
# PE COFF Machine values for the architectures ChimeraX is built for
PE_MACHINES = {"x86_64": 0x8664, "amd64": 0x8664,
               "arm64": 0xAA64, "aarch64": 0xAA64}
PE_DEBUG_SECTIONS = (b".debug", b".zdebug", b".stab")
# Cygwin/MSYS runtime DLLs (e.g. cygwin1.dll) use custom section layouts and
# alignments that GNU strip alters, breaking initialization (0xC0000142).
PE_SKIP_STRIP_SECTIONS = (b".cygheap", b".cygwin_dll_common")
IMAGE_SCN_MEM_WRITE = 0x80000000


def _read_pe_headers(f):
    """Parse DOS, COFF, Optional, and Section headers from an open PE file.

    Returns (machine, is_signed, symtab_offset, num_symbols, data_dirs, sections)
    where data_dirs is a list of (rva, size) tuples and sections is a list of
    (name, vsize, va, rsize, characteristics), or None if not a valid PE file.
    """
    dos = f.read(64)
    if len(dos) < 64 or not dos.startswith(b"MZ"):
        return None
    pe_offset = int.from_bytes(dos[60:64], "little")
    f.seek(pe_offset)
    if f.read(4) != b"PE\0\0":
        return None
    coff = f.read(20)
    if len(coff) < 20:
        return None
    machine, num_sections, _, symtab_offset, num_symbols, \
        opt_size, _ = struct.unpack("<HHIIIHH", coff)
    opt = f.read(opt_size)
    if len(opt) < opt_size:
        return None
    data_dirs = []
    if opt_size >= 2:
        magic, = struct.unpack_from("<H", opt, 0)
        if magic == 0x10B:      # PE32
            rva_off, dd_off = 92, 96
        elif magic == 0x20B:    # PE32+
            rva_off, dd_off = 108, 112
        else:
            rva_off = dd_off = None
        if dd_off is not None and opt_size >= dd_off:
            num_rva, = struct.unpack_from("<I", opt, rva_off)
            max_rva = min(num_rva, (opt_size - dd_off) // 8)
            for i in range(max_rva):
                data_dirs.append(struct.unpack_from("<II", opt, dd_off + i * 8))
    is_signed = len(data_dirs) > 4 and data_dirs[4][1] > 0
    sec_table = f.read(num_sections * 40) if num_sections > 0 else b""
    if len(sec_table) < num_sections * 40:
        return None
    strtab_offset = symtab_offset + num_symbols * 18 if symtab_offset else 0
    sections = []
    for i in range(num_sections):
        entry = sec_table[i * 40:(i + 1) * 40]
        name = entry[:8].rstrip(b"\x00")
        vsize, va, rsize = struct.unpack_from("<III", entry, 8)
        characteristics, = struct.unpack_from("<I", entry, 36)
        if name.startswith(b"/") and strtab_offset:
            try:
                off = int(name[1:])
            except ValueError:
                pass
            else:
                f.seek(strtab_offset + off)
                name = f.read(32).split(b"\x00", 1)[0]
        sections.append((name, vsize, va, rsize, characteristics))
    return (machine, is_signed, symtab_offset, num_symbols, data_dirs, sections)


def pe_info(path):
    """Return (machine, is_signed, has_symbols_or_debug) for a PE binary,
    or None if path is not a valid PE file."""
    try:
        with open(path, "rb") as f:
            parsed = _read_pe_headers(f)
            if parsed is None:
                return None
            machine, is_signed, symtab_offset, num_symbols, _, sections = parsed
            has_symbols_or_debug = (symtab_offset != 0 and num_symbols > 0) or any(
                name.startswith(PE_DEBUG_SECTIONS) for name, *_ in sections
            )
            return (machine, is_signed, has_symbols_or_debug)
    except OSError:
        return None


def pe_is_cygwin_runtime(path):
    """Whether path is a Cygwin/MSYS runtime DLL that must not be stripped."""
    try:
        with open(path, "rb") as f:
            parsed = _read_pe_headers(f)
            if parsed is None:
                return False
            _, _, _, _, _, sections = parsed
            return any(name in PE_SKIP_STRIP_SECTIONS for name, *_ in sections)
    except OSError:
        return False


def pe_imports_writable(path):
    """Whether the Windows loader can snap this PE binary's imports.

    When a PE binary has an Import Directory (entry 1) but no separate IAT
    Data Directory (entry 12), the loader does not temporarily VirtualProtect
    the IAT and relies on the section containing the imports (typically .idata)
    being writable.  GNU strip clears IMAGE_SCN_MEM_WRITE on .idata, which
    causes DLL initialization to fail with STATUS_DLL_INIT_FAILED (0xC0000142).
    """
    try:
        with open(path, "rb") as f:
            parsed = _read_pe_headers(f)
            if parsed is None:
                return False
            _, _, _, _, data_dirs, sections = parsed
            if len(data_dirs) <= 1:
                return True
            imp_rva, imp_size = data_dirs[1]
            if imp_rva == 0 or imp_size == 0:
                return True
            iat_size = data_dirs[12][1] if len(data_dirs) > 12 else 0
            if iat_size > 0:
                return True
            for _, vsize, va, rsize, characteristics in sections:
                span = max(vsize, rsize)
                if va <= imp_rva < va + span:
                    return bool(characteristics & IMAGE_SCN_MEM_WRITE)
            return False
    except OSError:
        return False


PDB_MAGIC = b"Microsoft C/C++ MSF 7.00\r\n\x1aDS\x00\x00\x00"


def remove_windows_debug_symbols(chimerax_root):
    """Remove binary PDB debug symbols, keeping molecular PDB data files."""
    freed = 0
    for root, dirs, files in os.walk(chimerax_root):
        for fn in files:
            if not fn.lower().endswith(".pdb"):
                continue
            path = os.path.join(root, fn)
            if os.path.islink(path):
                continue
            with open(path, "rb") as f:
                if f.read(len(PDB_MAGIC)) != PDB_MAGIC:
                    continue
            freed += os.path.getsize(path)
            os.remove(path)
    print(f"clean_app: removed {freed / 1e6:.0f} MB of Windows debug symbols")
    return freed


def binary_format(path):
    """Return ("elf", is_64bit, e_machine), ("macho",), ("pe",) or None"""
    try:
        with open(path, "rb") as f:
            header = f.read(64)
            if header.startswith(ELF_MAGIC) and len(header) >= 20:
                order = "little" if header[5] == 1 else "big"
                return ("elf", header[4] == 2,
                        int.from_bytes(header[18:20], order))
            if header[:4] in MACHO_MAGICS:
                return ("macho",)
            # Java class files share the fat Mach-O magic number, but their
            # next four bytes are a version >= 45 instead of an arch count
            if header[:4] in FAT_MACHO_MAGICS \
                    and 0 < int.from_bytes(header[4:8], "big") < 45:
                return ("macho",)
            if header.startswith(b"MZ") and len(header) == 64:
                f.seek(int.from_bytes(header[60:64], "little"))
                if f.read(4) == b"PE\0\0":
                    return ("pe",)
    except OSError:
        pass
    return None


def is_foreign_binary(fmt, system, machine):
    """Check whether a binary_format() result cannot run on this platform"""
    if fmt is None:
        return False
    kind = fmt[0]
    if system == "darwin":
        # thin_macos_binaries() handles other architectures' Mach-O code
        return kind != "macho"
    if system == "win32":
        # Other architectures' PE files include launchers that setuptools
        # and pip pick from at run time, so keep them
        return kind != "pe"
    if kind != "elf":
        return True
    _, is_64bit, e_machine = fmt
    host_machine = ELF_MACHINES.get(machine.lower())
    return not is_64bit or (host_machine is not None
                            and e_machine != host_machine)


def remove_foreign_binaries(chimerax_root, system, machine):
    """Remove executables and libraries built for other platforms

    Wheels like PyOpenGL, openvr, pyopenxr and ChimeraX's own looking_glass
    ship every platform's libraries (and pip and setuptools ship Windows
    launchers), but only the current platform's can load.  Directories
    left empty are removed too.
    """
    freed = 0
    emptied = set()
    for root, dirs, files in os.walk(chimerax_root):
        for fn in files:
            path = os.path.join(root, fn)
            if os.path.islink(path):
                continue
            if is_foreign_binary(binary_format(path), system, machine):
                freed += os.lstat(path).st_size
                os.remove(path)
                emptied.add(root)
    # Deepest first, so a parent is only checked after its children
    for d in sorted(emptied, key=len, reverse=True):
        while d != chimerax_root and os.path.isdir(d) and not os.listdir(d):
            os.rmdir(d)
            d = os.path.dirname(d)
    print(f"clean_app: removed {freed / 1e6:.0f} MB of other platforms' binaries")
    return freed


def is_fat_macho(path):
    """Check for a universal binary's magic number (also used by Java class
    files, so confirm with lipo)"""
    try:
        with open(path, "rb") as f:
            return f.read(4) in (b"\xca\xfe\xba\xbe", b"\xca\xfe\xba\xbf")
    except OSError:
        # Such as a file remove_foreign_binaries has removed meanwhile
        return False


def thin_macos_binaries(chimerax_root, arch):
    """Remove other architectures from universal binaries

    The Intel and Arm builds are merged into a universal application later,
    so each build only needs its own architecture.  Wheels like PySide6's
    are universal2, which roughly doubles their size.
    """
    paths = []
    for root, dirs, files in os.walk(chimerax_root):
        for fn in files:
            path = os.path.join(root, fn)
            if not os.path.islink(path) and is_fat_macho(path):
                paths.append(path)

    def thin(path):
        """Return the number of bytes freed"""
        result = subprocess.run(["lipo", "-archs", path],
                                capture_output=True, text=True)
        if result.returncode != 0:
            return 0
        archs = result.stdout.split()
        if arch in archs:
            target_arch = arch
        elif "x86_64" in archs and len(archs) > 1:
            # Rosetta helper libraries (e.g. libgcc_s.1.dylib for amber20)
            # may still carry dead 32-bit i386 slices alongside x86_64
            target_arch = "x86_64"
        else:
            print(f"clean_app: no {arch} code in {path}", file=sys.__stderr__)
            return 0
        size = os.path.getsize(path)
        thin_path = path + ".thin"
        subprocess.run(["lipo", "-thin", target_arch, path, "-output", thin_path],
                       check=True)
        shutil.copymode(path, thin_path)
        os.replace(thin_path, path)
        return size - os.path.getsize(path)

    # Two lipo runs per binary, one binary per CPU at a time
    with ThreadPoolExecutor(max_workers=os.cpu_count()) as pool:
        freed = sum(pool.map(thin, paths))
    print(f"clean_app: removed {freed / 1e6:.0f} MB of non-{arch} code")
    return freed


def remove_wrong_arch_macos_libs(site_packages, arch):
    """Remove Mach-O shared libraries in site-packages that lack code for
    this architecture (e.g. x86_64-only dylibs in an arm64 build).

    Standalone executables/libs outside site-packages (such as Rosetta
    amber20 under Contents/bin and Contents/lib) are left untouched, because
    they run in their own process; Python extensions/dylibs in site-packages
    cannot be dlopen'd into a host-architecture Python process.
    """
    if not os.path.isdir(site_packages):
        return 0
    candidates = []
    for root, _, files in os.walk(site_packages):
        for fn in files:
            if not fn.endswith((".dylib", ".so")):
                continue
            path = os.path.join(root, fn)
            if os.path.islink(path):
                continue
            fmt = binary_format(path)
            if fmt is not None and fmt[0] == "macho":
                candidates.append(path)

    def check_and_remove(path):
        result = subprocess.run(["lipo", "-archs", path],
                                capture_output=True, text=True)
        if result.returncode != 0:
            return 0
        archs = result.stdout.split()
        if arch in archs:
            return 0
        size = os.lstat(path).st_size
        os.remove(path)
        return size

    with ThreadPoolExecutor(max_workers=os.cpu_count() or 1) as pool:
        freed = sum(pool.map(check_and_remove, candidates))
    print(f"clean_app: removed {freed / 1e6:.2f} MB of wrong-arch macOS libraries")
    return freed


def remove_wrong_arch_windows_libs(site_packages, machine):
    """Remove PE shared libraries (.dll, .pyd) in site-packages built for a
    different architecture (e.g. 32-bit x86 or ARM64 DLLs in an x86-64 build).

    Executables (.exe) such as pip and setuptools launchers and standalone
    tools outside site-packages are left untouched; DLLs and Python extensions
    of another architecture cannot be loaded into the host Python process.
    """
    host_machine = PE_MACHINES.get(machine.lower())
    if host_machine is None or not os.path.isdir(site_packages):
        return 0
    freed = 0
    emptied = set()
    for root, _, files in os.walk(site_packages):
        for fn in files:
            if not fn.lower().endswith((".dll", ".pyd")):
                continue
            path = os.path.join(root, fn)
            if os.path.islink(path):
                continue
            info = pe_info(path)
            if info is None or info[0] == host_machine:
                continue
            freed += os.lstat(path).st_size
            os.remove(path)
            emptied.add(root)
    for d in sorted(emptied, key=len, reverse=True):
        while d != site_packages and os.path.isdir(d) and not os.listdir(d):
            os.rmdir(d)
            d = os.path.dirname(d)
    print(f"clean_app: removed {freed / 1e6:.2f} MB of wrong-arch Windows libraries")
    return freed


def elf_files(chimerax_root):
    """Return the ELF files under chimerax_root, as a list of each file's
    hard links"""
    links = {}
    for root, dirs, files in os.walk(chimerax_root):
        for fn in files:
            path = os.path.join(root, fn)
            if os.path.islink(path):
                continue
            fmt = binary_format(path)
            if fmt is None or fmt[0] != "elf":
                continue
            st = os.stat(path)
            links.setdefault((st.st_dev, st.st_ino), []).append(path)
    return list(links.values())


STRIP_SUFFIX = ".clean_app-strip"
PT_LOAD = 1


def load_segments_aligned(path):
    """Whether each PT_LOAD segment of an ELF file is one the dynamic loader
    accepts, its address and file offset agreeing modulo its alignment

    glibc refuses anything else with "ELF load command address/offset not
    properly aligned".
    """
    with open(path, "rb") as f:
        header = f.read(64)
        if not header.startswith(ELF_MAGIC) or len(header) < 52:
            return False
        is_64bit = header[4] == 2
        order = "<" if header[5] == 1 else ">"
        if is_64bit:
            if len(header) < 64:
                return False
            phoff, = struct.unpack_from(order + "Q", header, 32)
            phentsize, phnum = struct.unpack_from(order + "HH", header, 54)
            # p_type, p_flags, p_offset, p_vaddr, p_paddr, p_filesz,
            # p_memsz, p_align
            fields, offset, vaddr, align = order + "IIQQQQQQ", 2, 3, 7
        else:
            phoff, = struct.unpack_from(order + "I", header, 28)
            phentsize, phnum = struct.unpack_from(order + "HH", header, 42)
            # p_type, p_offset, p_vaddr, p_paddr, p_filesz, p_memsz,
            # p_flags, p_align
            fields, offset, vaddr, align = order + "IIIIIIII", 1, 2, 7
        size = struct.calcsize(fields)
        elf_type, = struct.unpack_from(order + "H", header, 16)
        if elf_type == 1 and phnum == 0:  # ET_REL
            return True
        if phentsize < size:
            return False
        f.seek(phoff)
        table = f.read(phentsize * phnum)
    if len(table) < phentsize * phnum:
        return False
    for i in range(phnum):
        ph = struct.unpack_from(fields, table, i * phentsize)
        if ph[0] == PT_LOAD and ph[align] > 1 \
                and (ph[vaddr] - ph[offset]) % ph[align] != 0:
            return False
    return True


def strip_debug_info(chimerax_root):
    """Remove debug information and unneeded symbols from Linux ELF binaries

    Wheels from PyPI ship with debug info and local symbol tables, and
    ChimeraX's own code may have been compiled with them.  --strip-unneeded
    removes debug sections and static symbols not needed for relocation while
    keeping dynamic/exported symbols (.dynsym) intact so dynamic linking and
    dlsym work (matching strip -x on macOS).  Debug builds (DEBUG=1) keep it.

    This runs in the app's own Python, which has many of these libraries
    mapped, and strip (binutils 2.36 and later) rewrites a file in place,
    which crashes the process with SIGBUS or SIGSEGV.  So copies are stripped
    and renamed over the originals, leaving the mapped files untouched.

    Older strip (binutils 2.35 on RHEL 9) misplaces the segments of some
    libraries that auditwheel has rewritten with patchelf, such as numpy's
    OpenBLAS, and the loader then refuses them.  A copy whose segments the
    loader would refuse is thrown away, keeping the original.

    $STRIP, if set, is the strip to run instead of the one on $PATH.  CI uses
    it to run a newer one from gcc-toolset-15-binutils on Rocky.
    """
    strip = os.environ.get("STRIP") or "strip"
    groups = elf_files(chimerax_root)
    paths = [links[0] for links in groups]
    before = sum(os.path.getsize(p) for p in paths)
    batches = [groups[i:i + 32] for i in range(0, len(groups), 32)]

    def strip_batch(batch):
        copies = []
        for links in batch:
            copy = links[0] + STRIP_SUFFIX
            shutil.copy2(links[0], copy)
            copies.append(copy)
        result = subprocess.run([strip, "--strip-unneeded"] + copies,
                                capture_output=True, text=True)
        # strip goes on to the other files after one it can't handle,
        # leaving that copy as it was
        if result.returncode != 0:
            print(f"clean_app: {result.stderr.strip()}", file=sys.__stderr__)
        kept = []
        for links, copy in zip(batch, copies):
            if not load_segments_aligned(copy):
                os.remove(copy)
                kept.append(links[0])
                continue
            os.replace(copy, links[0])
            for link in links[1:]:
                os.link(links[0], link + STRIP_SUFFIX)
                os.replace(link + STRIP_SUFFIX, link)
        return kept

    with ThreadPoolExecutor(max_workers=os.cpu_count() or 1) as pool:
        kept = [path for batch_kept in pool.map(strip_batch, batches)
                for path in batch_kept]
    for path in kept:
        print(f"clean_app: strip misaligned {path}, kept it unstripped",
              file=sys.__stderr__)
    freed = before - sum(os.path.getsize(p) for p in paths)
    print(f"clean_app: removed {freed / 1e6:.0f} MB of debug info and unneeded symbols")
    return freed


def macho_files(chimerax_root):
    """Return Mach-O files under chimerax_root, grouped by hard links."""
    links = {}
    for root, _, files in os.walk(chimerax_root):
        for fn in files:
            path = os.path.join(root, fn)
            if os.path.islink(path):
                continue
            fmt = binary_format(path)
            if fmt is None or fmt[0] != "macho":
                continue
            st = os.stat(path)
            links.setdefault((st.st_dev, st.st_ino), []).append(path)
    return list(links.values())


def _codesign_kind(path):
    """Classify a Mach-O binary's signature: 'unsigned', 'linker-signed',
    'adhoc', 'bundle', or 'certificate'."""
    res = subprocess.run(["codesign", "-dv", path],
                         capture_output=True, text=True)
    if res.returncode != 0:
        return "unsigned"
    info = res.stderr
    if "Sealed Resources version=" in info or "bundle with Mach-O" in info:
        return "bundle"
    if "linker-signed" in info:
        return "linker-signed"
    if "Signature=adhoc" in info:
        return "adhoc"
    return "certificate"


def strip_macos_binaries(chimerax_root):
    """Strip local and debug symbols from macOS Mach-O binaries with strip -x.

    Global/exported symbols remain intact so dynamic linking works.  Copies
    are stripped and atomically renamed into place to avoid modifying mapped
    libraries (such as libpython) in place.  Ad-hoc signatures invalidated by
    strip are re-signed ad-hoc so local Apple Silicon runs stay valid; sealed
    bundles and certificate-signed binaries are left untouched.
    """
    groups = macho_files(chimerax_root)

    def strip_one(links):
        path = links[0]
        kind = _codesign_kind(path)
        if kind in ("bundle", "certificate"):
            return 0
        before = os.path.getsize(path)
        copy = path + STRIP_SUFFIX
        shutil.copy2(path, copy)
        try:
            res = subprocess.run(["strip", "-x", copy],
                                 capture_output=True, text=True)
            if res.returncode != 0:
                os.remove(copy)
                return 0
            after = os.path.getsize(copy)
            if after >= before:
                os.remove(copy)
                return 0
            if kind in ("linker-signed", "adhoc"):
                valid = subprocess.run(["codesign", "-v", copy],
                                       capture_output=True)
                if valid.returncode != 0:
                    resign = subprocess.run(["codesign", "-f", "-s", "-", copy],
                                            capture_output=True, text=True)
                    if resign.returncode != 0:
                        os.remove(copy)
                        return 0
            os.replace(copy, path)
            for link in links[1:]:
                os.link(path, link + STRIP_SUFFIX)
                os.replace(link + STRIP_SUFFIX, link)
            return before - os.path.getsize(path)
        except OSError:
            if os.path.exists(copy):
                os.remove(copy)
            return 0

    with ThreadPoolExecutor(max_workers=os.cpu_count() or 1) as pool:
        freed = sum(pool.map(strip_one, groups))
    print(f"clean_app: removed {freed / 1e6:.2f} MB of macOS local symbols")
    return freed


def pe_files(chimerax_root):
    """Return unsigned PE binaries with embedded symbols or debug sections
    under chimerax_root, grouped by hard links."""
    links = {}
    for root, _, files in os.walk(chimerax_root):
        for fn in files:
            if not fn.lower().endswith((".dll", ".pyd", ".exe")):
                continue
            path = os.path.join(root, fn)
            if os.path.islink(path):
                continue
            info = pe_info(path)
            if info is None:
                continue
            _, is_signed, has_symbols_or_debug = info
            if is_signed or not has_symbols_or_debug or pe_is_cygwin_runtime(path):
                continue
            st = os.stat(path)
            links.setdefault((st.st_dev, st.st_ino), []).append(path)
    return list(links.values())


def strip_windows_binaries(chimerax_root):
    """Strip embedded COFF symbols and DWARF debug info from unsigned Windows
    PE binaries (such as MinGW-compiled wheels, AmberTools, and ffmpeg).

    Authenticode-signed binaries and binaries without embedded symbols are left
    untouched.  Copies are stripped and atomically renamed into place, keeping
    the original if a DLL is locked by the running Python process or if strip
    fails.  $STRIP overrides the strip binary on $PATH.
    """
    strip = os.environ.get("STRIP") or shutil.which("strip")
    if not strip:
        print("clean_app: strip not found, skipping Windows PE stripping")
        return 0
    groups = pe_files(chimerax_root)

    def strip_one(links):
        path = links[0]
        before = os.path.getsize(path)
        copy = path + STRIP_SUFFIX
        shutil.copy2(path, copy)
        try:
            res = subprocess.run([strip, "--strip-unneeded", copy],
                                 capture_output=True, text=True)
            if res.returncode != 0:
                os.remove(copy)
                return 0
            after = os.path.getsize(copy)
            if after >= before or pe_info(copy) is None:
                os.remove(copy)
                return 0
            if not pe_imports_writable(copy):
                os.remove(copy)
                print(f"clean_app: strip made imports read-only in {path}, "
                      "kept it unstripped", file=sys.__stderr__)
                return 0
            os.replace(copy, path)
            for link in links[1:]:
                os.link(path, link + STRIP_SUFFIX)
                os.replace(link + STRIP_SUFFIX, link)
            return before - os.path.getsize(path)
        except OSError:
            if os.path.exists(copy):
                os.remove(copy)
            return 0

    with ThreadPoolExecutor(max_workers=os.cpu_count() or 1) as pool:
        freed = sum(pool.map(strip_one, groups))
    print(f"clean_app: removed {freed / 1e6:.2f} MB of Windows PE debug info and symbols")
    return freed


def remove_scripts(chimerax_root):
    """remove script's whose interpreter is not a system binary
    (eg., Python scripts with paths to "nonexisting" python)
    """
    # cleanup -- remove python shell scripts
    if sys.platform.startswith('win'):
        shutil.rmtree(f'{chimerax_root}/bin/Scripts')
    else:
        for fn in os.listdir(f'{chimerax_root}/bin'):
            filename = f'{chimerax_root}/bin/{fn}'
            if not os.path.isfile(filename):
                continue
            with open(filename, 'rb') as f:
                header = f.read(64)
            if header[0:2] != b'#!':
                continue
            program = header[2:].lstrip()
            if program.startswith(b'/bin/') or \
                    program.startswith(b'/usr/bin/'):
                continue
            os.remove(filename)


if __name__ == "__main__":
    bin_dir = os.path.dirname(sys.executable)
    if os.path.basename(bin_dir) != 'bin':
        print("Must be called as CHIMERAX/bin/python", file=sys.__stderr__)
        raise SystemExit(1)
    ok = clean_app(os.path.dirname(bin_dir),
                   keep_debug_info="--keep-debug-info" in sys.argv[1:],
                   repack="--repack-parmed" in sys.argv[1:])
    raise SystemExit(0 if ok else 1)
