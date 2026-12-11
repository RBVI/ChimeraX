from pathlib import Path
import re
import subprocess


ROOT = Path(__file__).resolve().parents[1]


def test_consolidated_cache_derives_pinned_versions_from_makefiles():
    cache_action = (ROOT / "utils/ci/consolidated_cache/action.yml").read_text()
    assert not re.search(r"ffmpeg-\d", cache_action)
    assert not re.search(r"cxservices-\d", cache_action)
    assert not re.search(r"LookingGlassCoreSDK-\d", cache_action)
    for makefile, var in (
        ("prereqs/ffmpeg/Makefile", "FFMPEG_VERSION"),
        ("prereqs/pips/Makefile", "CXSERVICES_VER"),
        ("src/bundles/looking_glass/Makefile", "HOLOPLAYCORE_VERSION"),
    ):
        assert makefile in cache_action
        assert f'$1 == "{var}"' in cache_action
        value = subprocess.check_output(
            ["awk", f'$1 == "{var}" {{ print $3; exit }}', str(ROOT / makefile)],
            text=True,
        ).strip()
        assert value, f"Failed to parse {var} from {makefile}"
    fetch_ffmpeg = cache_action.split("name: Fetch ffmpeg", 1)[1].split("    - name:", 1)[0]
    assert "--fail" in fetch_ffmpeg
    assert "${FFMPEG_BIN}" in fetch_ffmpeg
