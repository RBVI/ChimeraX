"""Regression tests for cli.Limited postcondition with zero bounds."""

import importlib.util
from pathlib import Path
import sys
import types


def _load_cli_limited():
    try:
        from chimerax.core.commands.cli import Limited

        return Limited
    except ImportError:
        core_src = Path(__file__).parents[1] / "src"
        pkg_name = "_chimerax_core_cli_test_pkg"
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(core_src)]
        sys.modules[pkg_name] = pkg

        cmd_pkg_name = f"{pkg_name}.commands"
        cmd_pkg = types.ModuleType(cmd_pkg_name)
        cmd_pkg.__path__ = [str(core_src / "commands")]
        sys.modules[cmd_pkg_name] = cmd_pkg

        for name in ("errors", "state"):
            path = core_src / f"{name}.py"
            if path.exists():
                spec = importlib.util.spec_from_file_location(f"{pkg_name}.{name}", path)
                mod = importlib.util.module_from_spec(spec)
                sys.modules[f"{pkg_name}.{name}"] = mod
                spec.loader.exec_module(mod)

        cli_spec = importlib.util.spec_from_file_location(
            f"{cmd_pkg_name}.cli", core_src / "commands" / "cli.py"
        )
        cli_mod = importlib.util.module_from_spec(cli_spec)
        sys.modules[f"{cmd_pkg_name}.cli"] = cli_mod
        cli_spec.loader.exec_module(cli_mod)
        return cli_mod.Limited


def test_limited_enforces_zero_min_and_zero_max():
    Limited = _load_cli_limited()

    non_negative = Limited("count", min=0)
    assert non_negative.check({"count": 0}) is True
    assert non_negative.check({"count": 5}) is True
    assert non_negative.check({"count": -1}) is False
    assert "greater than or equal to 0" in non_negative.error_message()

    non_positive = Limited("delta", max=0)
    assert non_positive.check({"delta": 0}) is True
    assert non_positive.check({"delta": -2}) is True
    assert non_positive.check({"delta": 1}) is False
    assert "less than or equal to 0" in non_positive.error_message()

    unit_range = Limited("alpha", min=0, max=1)
    assert unit_range.check({"alpha": -0.1}) is False
    assert unit_range.check({"alpha": 0.0}) is True
    assert unit_range.check({"alpha": 1.0}) is True
    assert unit_range.check({"alpha": 1.1}) is False
    assert "greater than or equal to 0 and less than or equal to 1" in unit_range.error_message()

    neg_range = Limited("temp", min=-10, max=0)
    assert neg_range.check({"temp": 1}) is False
    assert neg_range.check({"temp": 0}) is True
    assert neg_range.check({"temp": -11}) is False
    assert "greater than or equal to -10 and less than or equal to 0" in neg_range.error_message()
