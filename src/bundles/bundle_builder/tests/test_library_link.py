import os
import sys
from unittest.mock import Mock

import pytest


@pytest.mark.parametrize("toml", [False, True], ids=["xml", "toml"])
@pytest.mark.parametrize("platform", ["darwin", "linux", "win32"])
def test_shared_library_link(monkeypatch, toml, platform):
    from chimerax.bundle_builder import bundle_builder, bundle_builder_toml

    monkeypatch.setattr(sys, "platform", platform)
    if toml:
        lib = bundle_builder_toml._CLibrary("sample", {})
    else:
        lib = bundle_builder._CLibrary("sample", False, False, False, "lib", None)
    compiler = Mock()
    compiler.library_filename.side_effect = lambda name, lib_type: name + "." + lib_type
    compiler.shared_object_filename.side_effect = lambda name: name + ".dll"
    compiler.linker_so = ["cc", "-bundle"]
    compiler.linker_so_cxx = ["c++", "-bundle"]
    args = ["preexisting"]
    name = lib.link(compiler, ["file.o"], args, debug=True)
    if platform == "darwin":
        assert name == "sample.dylib"
        assert compiler.linker_so == ["cc", "-dynamiclib"]
        assert compiler.linker_so_cxx == ["c++", "-dynamiclib"]
        expected = ["-Wl,-rpath,@loader_path", "-Wl,-install_name,@rpath/sample.dylib"]
    elif platform == "win32":
        assert name == "libsample.dll"
        expected = ["/LIBPATH:libsample.static"]
    else:
        assert name == "sample.shared"
        expected = ["-Wl,-rpath,$ORIGIN" + ("" if toml else "/lib")]
    assert args == ["preexisting", *expected]
    compiler.link_shared_object.assert_called_once_with(
        ["file.o"], name, output_dir="src/lib" if toml else os.path.join("src", "lib"), extra_preargs=args,
        target_lang=lib.target_lang, debug=True,
    )


@pytest.mark.parametrize("static", [False, True])
def test_toml_clean_uses_linked_filename(tmp_path, static):
    from distutils.ccompiler import new_compiler
    from chimerax.bundle_builder import bundle_builder_toml as backend

    target = backend._CLibrary("sample", {"static": static})
    folder = tmp_path / "src" / "lib"
    folder.mkdir(parents=True)
    compiler = new_compiler()
    name = "libsample" if sys.platform == "win32" else "sample"
    if static:
        output = compiler.library_filename(name, lib_type="static")
    elif sys.platform == "win32":
        output = compiler.shared_object_filename(name)
    else:
        output = compiler.library_filename(name, lib_type="dylib" if sys.platform == "darwin" else "shared")
    (folder / output).touch()
    neighbor = folder / ("sample.so" if sys.platform == "linux" else "unrelated.data")
    neighbor.touch()
    bundle = Mock(path=tmp_path, c_libraries=[target])
    backend.Bundle._remove_libraries(bundle)
    backend.Bundle._remove_libraries(bundle)
    assert list(folder.iterdir()) == [neighbor]
