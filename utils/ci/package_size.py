"""Write the package-size workflow's comparison table to standard output."""

from pathlib import Path
import sys


PACKAGES = (
    ("ubuntu-24.04", "Ubuntu 24.04 x86-64 .deb"),
    ("macos-15", "macOS arm64 .dmg (unsigned)"),
    ("windows-2022", "Windows x86-64 .exe (unsigned)"),
)


def report(directory):
    print("| Package | Base (MiB) | PR merge (MiB) | Change (MiB) | Change (%) |")
    print("| --- | ---: | ---: | ---: | ---: |")
    measured = 0
    for runner, package in PACKAGES:
        paths = tuple(directory / f"size-{runner}-{revision}" / "package-bytes"
                      for revision in ("base", "merge"))
        if not any(path.exists() for path in paths):
            continue
        base, merge = (int(path.read_text()) for path in paths)
        if min(base, merge) <= 0:
            raise ValueError(f"Empty {package} installer")
        mib = 1024 ** 2
        delta = merge - base
        print(f"| {package} | {base / mib:,.2f} | {merge / mib:,.2f} "
              f"| {delta / mib:+,.2f} | {100 * delta / base:+.2f}% |")
        measured += 1
    if measured == 0:
        raise ValueError(f"No installer measurements found in {directory}")


if __name__ == "__main__":
    report(Path(sys.argv[1]))
