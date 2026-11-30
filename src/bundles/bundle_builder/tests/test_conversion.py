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
