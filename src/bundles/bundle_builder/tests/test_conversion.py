import importlib.metadata
from pathlib import Path

import pytest

from chimerax.bundle_builder import __version__, xml_to_toml


fixtures = Path(__file__).parent


@pytest.mark.parametrize("bundle", """
    alignment_algs arrays atom_search atomic atomic_lib chem_group connect_structure coulombic
    dssp geometry graphics map mask mlp mmcif mmtf morph nucleotides pdb pdb_lib preset_mgr
    realsense save_command segment shortcuts stl struct_measure surface toolbar webcam
""".split())
def test_xml_to_toml(bundle, monkeypatch):
    source = fixtures / "xml" / f"{bundle}.xml"
    # These golden manifests describe the build dependencies available when they were captured.
    numpy_version = "2.0.0"
    monkeypatch.setattr(importlib.metadata, "requires", lambda _: [f"numpy=={numpy_version}"])
    installed_version = importlib.metadata.version
    monkeypatch.setattr(importlib.metadata, "version", lambda name:
                        "14.0" if name == "ChimeraX-AtomicLibrary" else installed_version(name))
    expected = (fixtures / "toml" / f"{bundle}.toml").read_text()
    expected = expected.replace("CURRENT_NUMPY_VERSION", numpy_version)
    expected = expected.replace("CURRENT_BUNDLE_BUILDER_VERSION", __version__)
    assert xml_to_toml(str(source), quiet=True).strip() == expected.strip()


def test_converter_preserves_platform_specific_build_arguments(tmp_path):
    import tomllib
    from xml.etree import ElementTree

    manifest = ElementTree.parse(fixtures / "xml" / "arrays.xml")
    module = manifest.find("CModule")
    for tag, platform, value in (("CompileArgument", "windows", "/Od"),
                                 ("CompileArgument", "win32", "/Zi"),
                                 ("Define", "macos", "OSX"),
                                 ("LinkArgument", "linux", "-pthread")):
        ElementTree.SubElement(module, tag, platform=platform).text = value
    source = tmp_path / "bundle_info.xml"
    manifest.write(source)

    tables = tomllib.loads(xml_to_toml(str(source), quiet=True))
    extension = tables["tool"]["chimerax"]["extension"]["_arrays"]
    assert extension["win32"]["extra-compile-args"] == ["/Od", "/Zi"]
    assert extension["mac"]["define-macros"] == ["OSX"]
    assert extension["linux"]["extra-link-args"] == ["-pthread"]
    assert "extra-compile-args" not in extension


def test_converter_quotes_names_and_preserves_build_inputs(tmp_path):
    import tomllib
    from xml.etree import ElementTree as ET

    manifest = ET.parse(fixtures / "xml" / "arrays.xml")
    ET.SubElement(manifest.find("Classifiers"), "ChimeraXClassifier").text = (
        """Tool :: Match→Align :: Sequence :: Try "Tom's tool" """)
    manifest.find("CModule").set("usesOpenMP", "true")
    deps = ET.SubElement(manifest.getroot(), "Dependencies")
    ET.SubElement(deps, "Dependency",
                  name="Unavailable-Test-Dependency", version=">=1", build="true")
    group = manifest.find("DataFiles")
    if group is None:
        group = ET.SubElement(manifest.getroot(), "DataFiles")
    ET.SubElement(group, "DataFile").text = "v1.0/LICENSE"
    path = tmp_path / "bundle_info.xml"
    manifest.write(path)

    doc = tomllib.loads(xml_to_toml(str(path), quiet=True))
    cx = doc["tool"]["chimerax"]
    assert cx["tool"]["Match→Align"]["description"] == 'Try "Tom\'s tool"'
    assert cx["extension"]["_arrays"]["uses-openmp"] is True
    assert "LICENSE" in cx["package-data"]["src/v1.0"]
    assert "Unavailable-Test-Dependency >=1" in doc["build-system"]["requires"]
