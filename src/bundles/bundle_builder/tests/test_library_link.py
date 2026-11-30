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
