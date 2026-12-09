import pytest


@pytest.mark.parametrize("kind", ["IncludeDir", "LibraryDir"])
def test_single_native_directory(tmp_path, monkeypatch, kind):
    from chimerax.bundle_builder.bundle_builder import _CompiledCode

    name = "test_native_" + kind.lower()
    package = tmp_path / name
    directory = package / "native"
    directory.mkdir(parents=True)
    (package / "__init__.py").touch()
    metadata = tmp_path / f"{name}-1.0.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {name}\nVersion: 1.0\n"
        f"Classifier: ChimeraX :: Bundle :: Utility :: 1,1 :: {name} ::  :: \n"
        f"Classifier: ChimeraX :: {kind} :: native\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    code = _CompiledCode("sample", False, False, "", None)
    expected = (str(directory), None) if kind == "IncludeDir" else (None, str(directory))
    assert code._get_bundle_dirs(None, name) == expected
