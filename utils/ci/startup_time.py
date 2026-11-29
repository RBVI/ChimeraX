"""Measure warm GUI startup or compare measurements from the two PR builds."""

import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
import time


SAMPLES = 5
TIMEOUT = 180


def measure(executable):
    executable = executable.resolve(strict=True)
    samples = []
    with TemporaryDirectory() as tmp:
        marker = Path(tmp) / "ready"
        env = dict(os.environ, HOME=tmp, CHIMERAX_CI_READY=str(marker))
        for launch in range(SAMPLES + 2):
            if launch == SAMPLES + 1:
                env["CHIMERAX_CI_PROFILE"] = str(Path("startup.prof").resolve())
            marker.unlink(missing_ok=True)
            start = time.monotonic_ns()
            subprocess.run([executable, "--exit"], env=env, timeout=TIMEOUT, check=True)
            elapsed = int(marker.read_text()) - start
            if elapsed <= 0:
                raise ValueError("GUI ready timestamp preceded process launch")
            if 1 <= launch <= SAMPLES:
                samples.append(elapsed)
    Path("samples.json").write_text(json.dumps(samples) + "\n")


def median_ms(directory, runner, revision):
    path = directory / f"startup-times-{runner}-{revision}" / "samples.json"
    with path.open("rb") as stream:
        data = stream.read(1025)
    if len(data) > 1024:
        raise ValueError(f"Oversized measurement in {path}")
    samples = json.loads(data)
    if (not isinstance(samples, list) or len(samples) != SAMPLES
            or not all(type(ns) is int and 0 < ns <= TIMEOUT * 10**9 for ns in samples)):
        raise ValueError(f"Expected {SAMPLES} elapsed times in nanoseconds in {path}")
    return median(samples) / 1_000_000


def report(directory):
    print("Median time from launch to the GUI ready event over five warm starts. "
          "Each revision runs on a separate hosted runner. Positive changes are slower.\n")
    print("| Runner | Base (ms) | PR merge (ms) | Change (ms) | Change (%) |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for runner in ("ubuntu-24.04", "macos-15"):
        base, merge = (median_ms(directory, runner, rev) for rev in ("base", "merge"))
        delta = merge - base
        print(f"| {runner} | {base:,.1f} | {merge:,.1f} | {delta:+,.1f} | {100 * delta / base:+.2f}% |")
    print("\nEach startup-profile artifact contains Python cProfile data from a separate launch.")


if __name__ == "__main__":
    if sys.argv[1] == "publish":
        from publish_package_size import publish

        publish(report, marker="<!-- chimerax-gui-startup -->", title="GUI startup time",
                workflow="GUI startup")
    elif sys.argv[1] == "measure":
        measure(Path(sys.argv[2]))
    elif sys.argv[1] == "report":
        report(Path(sys.argv[2]))
    else:
        sys.exit("Expected measure, report, or publish")
