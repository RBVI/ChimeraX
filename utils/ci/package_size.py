"""Write the package-size workflow's comparison table to standard output."""

from pathlib import Path
import sys


def report(directory):
    print("| Package | Base (MiB) | PR merge (MiB) | Change (MiB) | Change (%) |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for runner, package in (("ubuntu-24.04", "Ubuntu 24.04 x86-64 .deb"),
                            ("macos-15", "macOS arm64 .dmg (unsigned)")):
        base, merge = (
            int((directory / f"size-{runner}-{revision}" / "package-bytes").read_text())
            for revision in ("base", "merge")
        )
        if min(base, merge) <= 0:
            raise ValueError(f"Empty {package} installer")
        mib = 1024 ** 2
        delta = merge - base
        print(f"| {package} | {base / mib:,.2f} | {merge / mib:,.2f} "
              f"| {delta / mib:+,.2f} | {100 * delta / base:+.2f}% |")


if __name__ == "__main__":
    report(Path(sys.argv[1]))
