from pathlib import Path

import pytest
from chimerax.bundle_builder import bundle_builder, bundle_builder_toml


@pytest.mark.parametrize("toml", [False, True], ids=["xml", "toml"])
def test_mixed_library_objects(tmp_path, monkeypatch, toml):
    monkeypatch.chdir(tmp_path)
    Path("part.c").write_text("#ifndef DYNAMIC_LIBRARY\n#error missing macro\n#endif\nint f(void){return 7;}\n")
    Path("other.cpp").write_text('extern "C" int f(void); int g(){return f();}\n')
    sources = ["part.c", "other.cpp"]
    if toml:
        lib = bundle_builder_toml._CLibrary("mixed", {"sources": sources})
    else:
        lib = bundle_builder._CLibrary("mixed", False, False, False, "", None)
        lib.source_files = sources
    _, objects, _ = lib.compile_objects(None, [], static=False, debug=False)
    assert lib.target_lang == "c++"
    assert [Path(obj).stem for obj in objects] == ["part", "other"]
    assert all(Path(obj).is_file() for obj in objects)
