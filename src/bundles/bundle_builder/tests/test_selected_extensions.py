from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from chimerax.bundle_builder import BundleBuilder, BundleBuilderTOML


@pytest.mark.parametrize("builder", [BundleBuilder, BundleBuilderTOML])
def test_build_optional_extension(builder):
    optional = SimpleNamespace(name="optional", ext_mod=Mock(return_value=None))
    saved = {}
    bundle = SimpleNamespace(name="example", version="1", c_modules=[optional],
                             package="example", module_name="example", setup_arguments=saved,
                             logger=None, _clear_distutils_cache=Mock())

    def fail_setup(args):
        assert args[-1] == "--debug"
        assert bundle.setup_arguments["ext_modules"] == []
        return None, False

    bundle._run_setup = fail_setup
    with pytest.raises(ValueError, match="no such extension: missing"):
        builder.build_extensions(bundle, ["missing"])
    with pytest.raises(RuntimeError, match="Building extensions failed: optional"):
        builder.build_extensions(bundle, ["optional"], debug=True)
    optional.ext_mod.assert_called_once_with(None, "example", [])
    assert bundle.setup_arguments is saved
