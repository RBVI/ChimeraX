from pathlib import Path
import subprocess
import sys

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "utils/ci/package_size.py"


@pytest.mark.parametrize("merge, expected", [
    (5, "+1.00 | +25.00%"),
    (3, "-1.00 | -25.00%"),
    (4, "+0.00 | +0.00%"),
    (0, None),
])
def test_package_size_summary(tmp_path, merge, expected):
    for runner in ("ubuntu-24.04", "macos-15"):
        for revision, mib in (("base", 4), ("merge", merge)):
            directory = tmp_path / f"size-{runner}-{revision}"
            directory.mkdir()
            (directory / "package-bytes").write_text(f"{mib * 1024 ** 2}\n")
    result = subprocess.run([sys.executable, SCRIPT, tmp_path], capture_output=True, text=True)
    if expected is None:
        assert result.returncode != 0
    else:
        assert result.returncode == 0, result.stderr
        assert result.stdout.count(expected) == 2
