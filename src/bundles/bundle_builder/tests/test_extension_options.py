import sys
from pathlib import Path
from xml.etree.ElementTree import fromstring

import pytest


@pytest.mark.parametrize("toml", [False, True], ids=["xml", "toml"])
def test_extension_options(toml, tmp_path, monkeypatch):
    from chimerax.bundle_builder import bundle_builder as xml_builder, bundle_builder_toml

    monkeypatch.chdir(tmp_path)
    (tmp_path / "mesh.cpp").touch()
    if toml:
        module = bundle_builder_toml._CModule("mesh", {
            "sources": ["mesh.cpp"], "define-macros": ["FLAG", "VALUE=42"],
            "undef-macros": ["OLD"], "extra-link-args": ["custom"],
            "include-dirs": ["inc"], "optional": True,
        })
    else:
        builder = object.__new__(xml_builder.BundleBuilder)
        builder._used_elements = set()
        builder._platform_names = []
        builder.limited_api = None
        module = xml_builder._CModule("mesh", False, False, 0, 1, "custom_lib", None)
        builder._add_c_options(module, fromstring(
            "<CModule><SourceFile>mesh.cpp</SourceFile><IncludeDir>inc</IncludeDir>"
            "<Define>FLAG</Define><Define>VALUE=42</Define><Undefine>OLD</Undefine>"
            "<LinkArgument>custom</LinkArgument><Define platform='unused'>SKIP</Define></CModule>"
        ))
    ext = module.ext_mod(None, "example", [])
    assert ext.name == "example.mesh"
    assert ext.sources == ["mesh.cpp"]
    assert ext.include_dirs[-1] == "inc"
    assert ext.define_macros == [
        ("FLAG", None), ("VALUE", "42"), ("OLD",),
        ("MAJOR_VERSION", 1 if toml else 0), ("MINOR_VERSION", 0 if toml else 1),
    ]
    assert bool(ext.optional) == toml
    assert "custom" in ext.extra_link_args
    if sys.platform in ("linux", "darwin"):
        origin = "$ORIGIN" if sys.platform == "linux" else "@loader_path"
        assert ext.extra_link_args[-1] == f"-Wl,-rpath,{origin}/{'lib' if toml else 'custom_lib'}"
    module.requires.append("absent")
    assert module.ext_mod(None, "example", []) is None


@pytest.mark.parametrize("toml", [False, True], ids=["xml", "toml"])
@pytest.mark.parametrize("platform", ["darwin", "win32", "linux"])
def test_repeat_native_compile_options(toml, platform, tmp_path, monkeypatch):
    from chimerax.bundle_builder import _native_build, bundle_builder as xml, bundle_builder_toml

    monkeypatch.setattr(sys, "platform", platform)
    if toml:
        target = bundle_builder_toml._CModule("mesh", {"uses-openmp": True})
    else:
        target = xml._CModule("mesh", False, True, 1, 0, None, None)
    target.library_dirs.append(str(tmp_path))
    (tmp_path / "mesh.lib").touch()
    target.libraries.append("mesh")
    target.frameworks.append("Metal")
    monkeypatch.setattr(_native_build, "_find_openmp_mac", lambda: ("omp-include", "omp-lib"))
    options = target._compile_options(None, [])
    includes, lib_dirs, macros, links, libs, flags = options
    if platform == "darwin":
        assert "omp-include" in includes
        assert ("omp-lib" if toml else str(Path("src", "lib"))) in lib_dirs
        assert libs == ["mesh", "omp"]
        assert links[:2] == ["-framework", "Metal"]
        assert flags[-2:] == ["-Xpreprocessor", "-fopenmp"]
    elif platform == "win32":
        assert libs == (["mesh"] if toml else ["libmesh"])
        assert flags[-1] == "/openmp"
    else:
        assert flags[-1] == links[-1] == "-fopenmp"
    macros.append(("TEST_ONLY", 1))
    assert target.macros == []
    assert target.libraries == ["mesh"]
    assert target._compile_options(None, [])[3:] == options[3:]


def test_repair_uses_library_module_directories(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from chimerax.bundle_builder import bundle_builder_toml as backend
    import os

    provider = str(tmp_path / "provider")
    monkeypatch.setitem(sys.modules, "library_provider", SimpleNamespace(get_lib=lambda: provider))
    module = backend._CModule("mesh", {"library-modules": ["library_provider"]})
    module._compile_options(None, [])
    assert module.library_dirs == []
    builder = object.__new__(backend.Bundle)
    builder.c_modules, builder.c_libraries = [module], []
    wheel = tmp_path / "native.whl"
    wheel.touch()

    def repair(args, *, env, **kw):
        assert provider in env["LD_LIBRARY_PATH"].split(os.pathsep)
        stage = Path(args[args.index("--wheel-dir") + 1])
        (stage / "repaired.whl").touch()

    monkeypatch.setattr(backend.subprocess, "run", repair)
    assert Path(builder._repair_wheel(str(wheel))).name == "repaired.whl"


def test_copy_openmp_library_resigns_after_install_name_tool(tmp_path, monkeypatch):
    import shutil
    import subprocess
    from types import SimpleNamespace
    from chimerax.bundle_builder import _native_build

    monkeypatch.chdir(tmp_path)
    src_lib = tmp_path / "omp" / "lib"
    src_lib.mkdir(parents=True)
    src_dylib = src_lib / "libomp.dylib"
    src_dylib.write_bytes(b"fake-dylib")
    src_dylib.chmod(0o444)

    monkeypatch.setattr(_native_build, "_find_openmp_mac", lambda: (str(tmp_path / "omp" / "include"), str(src_lib)))
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda args, **kw: calls.append((args, kw)))

    builder = SimpleNamespace(package="chimerax.map", setup_arguments={"package_data": {}})
    _native_build._copy_openmp_library(builder, shutil.copy2)

    dest = str(Path("src", "lib", "libomp.dylib"))
    assert Path(dest).exists()
    assert calls == [
        (["install_name_tool", "-id", "@rpath/libomp.dylib", dest], {"check": True}),
        (["codesign", "--force", "--sign", "-", dest], {"check": True}),
    ]
    assert builder.setup_arguments["package_data"]["chimerax.map"] == ["lib/libomp.dylib"]
