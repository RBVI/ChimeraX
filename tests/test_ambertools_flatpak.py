"""Check which prebuilt AmberTools archive Flatpak builds fetch."""

from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.mark.parametrize("release", ["24.08", "26.08"])
@pytest.mark.parametrize("arch, suffix", [("LinuxArm64", "-arm"), ("Linux64", "")])
def test_flatpak_ambertools_archive(tmp_path, release, arch, suffix):
    make = shutil.which("gmake") or shutil.which("make")
    if make is None:
        pytest.skip("GNU make is not installed")

    root = Path(__file__).resolve().parents[1]
    shutil.copyfile(root / "prereqs/ambertools/Makefile", tmp_path / "Makefile")
    (tmp_path / "mk").mkdir()
    (tmp_path / "mk/config.make").write_text(
        "app_bindir = app/bin\n"
        "FETCH_PREREQ_TO = fetch $(2)\n"
    )
    result = subprocess.run(
        [make, "-n", "TOP=.", "OS=Linux", f"OSARCH={arch}",
         f"DISTRO_VER={release}", f"FLATPAK_DIST={release}", "app-install"],
        cwd=tmp_path, check=True, capture_output=True, text=True,
    )

    archive = f"ambertools-24-Linux{suffix}-Freedesktop-24.tar.bz2"
    assert f"fetch /ambertools/{archive}" in result.stdout.splitlines()
