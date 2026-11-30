import os
import sys

import pytest
import setuptools


@pytest.mark.parametrize("toml", [False, True])
def test_setup_invocation(tmp_path, monkeypatch, toml):
    from chimerax.bundle_builder import BundleBuilder, BundleBuilderTOML

    builder = object.__new__(BundleBuilderTOML if toml else BundleBuilder)
    builder.path = str(tmp_path)
    builder.package = "demo"
    builder.packages = [("demo", "src")] if toml else []
    builder.setup_arguments = {"name": "demo"}
    (tmp_path / "src" / "sub").mkdir(parents=True)
    (tmp_path / "src" / "sub" / "__init__.py").touch()
    argv, cwd = sys.argv, os.getcwd()

    def setup(**kwargs):
        assert sys.argv == ["setup.py", "bdist_wheel"]
        assert os.getcwd() == str(tmp_path)
        assert kwargs["packages"] == ["demo", "demo.sub"]
        assert kwargs["package_dir"] == {"demo": "src"}
        assert kwargs.get("include_package_data") is (False if toml else None)
        return "distribution"

    monkeypatch.setattr(setuptools, "setup", setup)
    assert builder._run_setup(["bdist_wheel"]) == ("distribution", True)
    for error in (SystemExit(1), ValueError("invalid setup")):
        def fail(error=error, **kwargs):
            raise error
        monkeypatch.setattr(setuptools, "setup", fail)
        if toml and isinstance(error, ValueError):
            with pytest.raises(ValueError, match="invalid setup"):
                builder._run_setup(["bdist_wheel"])
        else:
            assert builder._run_setup(["bdist_wheel"]) == (None, False)
        assert sys.argv is argv
        assert os.getcwd() == cwd
    assert builder.setup_arguments == {"name": "demo"}
