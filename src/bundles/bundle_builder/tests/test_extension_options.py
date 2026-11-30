import sys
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
