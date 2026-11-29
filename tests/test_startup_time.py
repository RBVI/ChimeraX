import json
from pathlib import Path

import pytest


@pytest.fixture
def startup(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "utils/ci"))
    import startup_time

    return startup_time


def test_measure_excludes_warmup_profile_and_shutdown(startup, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    launches = []
    clock = iter(range(0, 70_000, 10_000))
    monkeypatch.setattr(startup.time, "monotonic_ns", lambda: next(clock))

    def launch(args, *, env, timeout, check):
        i = len(launches)
        marker = Path(env["CHIMERAX_CI_READY"])
        assert not marker.exists()
        marker.write_text(str(i * 10_000 + i + 1))
        launches.append("CHIMERAX_CI_PROFILE" in env)

    monkeypatch.setattr(startup.subprocess, "run", launch)
    startup.measure(Path(__file__))
    assert launches == [False] * 6 + [True]
    assert json.loads(Path("samples.json").read_text()) == [2, 3, 4, 5, 6]


def test_report_uses_medians(startup, tmp_path, capsys):
    for runner in ("ubuntu-24.04", "macos-15"):
        for revision, factor in (("base", 1), ("merge", 2)):
            path = tmp_path / f"startup-times-{runner}-{revision}"
            path.mkdir()
            samples = [ms * factor * 1_000_000 for ms in (8, 4, 1, 2, 100)]
            (path / "samples.json").write_text(json.dumps(samples))
    startup.report(tmp_path)
    assert capsys.readouterr().out.count("| 4.0 | 8.0 | +4.0 | +100.00% |") == 2


@pytest.mark.parametrize("samples", [[1] * 4, [0] * 5, [True] * 5, ["text"] * 5, [10**15] * 5])
def test_reject_invalid_artifact(startup, tmp_path, samples):
    path = tmp_path / "startup-times-ubuntu-24.04-base"
    path.mkdir()
    (path / "samples.json").write_text(json.dumps(samples))
    with pytest.raises(ValueError):
        startup.median_ms(tmp_path, "ubuntu-24.04", "base")


def test_publish_startup_without_package_size_label(startup, tmp_path, monkeypatch):
    from unittest.mock import Mock
    import runpy
    import sys
    import publish_package_size as publisher

    monkeypatch.chdir(tmp_path)
    run = {"head_sha": "abcdef1", "head_branch": "topic", "html_url": "run-url",
           "head_repository": {"id": 2, "owner": {"login": "author"}}}
    event = tmp_path / "event.json"
    event.write_text(json.dumps({"workflow_run": run}))
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(event))
    monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
    pr = {"number": 42, "state": "open", "base": {"ref": "develop"},
          "head": {"sha": "abcdef1", "repo": {"id": 2}}, "labels": []}
    for runner in ("ubuntu-24.04", "macos-15"):
        for revision in ("base", "merge"):
            path = tmp_path / "measurements" / f"startup-times-{runner}-{revision}"
            path.mkdir(parents=True)
            (path / "samples.json").write_text(json.dumps([1000] * 5))
    comments = [[{"id": i, "user": {"login": "github-actions[bot]"}, "body": marker + "\nold"}
                 for i, marker in enumerate([publisher.COMMENT_MARKER, "<!-- chimerax-gui-startup -->"])]]
    gh = Mock()
    gh.check_output.side_effect = [json.dumps([pr]), json.dumps(pr), json.dumps(comments)]
    monkeypatch.setattr(publisher, "subprocess", gh)
    monkeypatch.setattr(sys, "argv", [startup.__file__, "publish"])
    runpy.run_path(startup.__file__, run_name="__main__")
    args = gh.run.call_args
    assert args.args[0][3:5] == ["PATCH", "repos/owner/repo/issues/comments/1"]
    assert "### GUI startup time" in json.loads(args.kwargs["input"])["body"]


@pytest.mark.parametrize("failed_launch", [0, 1])
def test_optional_gui_skips_only_failed_warmup(startup, tmp_path, monkeypatch, failed_launch):
    monkeypatch.chdir(tmp_path)
    launches = 0

    def launch(args, *, env, timeout, check):
        nonlocal launches
        if launches == failed_launch:
            raise startup.subprocess.CalledProcessError(1, args)
        launches += 1
        Path(env["CHIMERAX_CI_READY"]).write_text(str(startup.time.monotonic_ns()))

    monkeypatch.setattr(startup.subprocess, "run", launch)
    if failed_launch:
        with pytest.raises(startup.subprocess.CalledProcessError):
            startup.measure(Path(__file__), optional_gui=True)
    else:
        startup.measure(Path(__file__), optional_gui=True)
        assert json.loads(Path("samples.json").read_text()) is None


def test_report_partial_ubuntu(startup, tmp_path, capsys):
    for runner in ("ubuntu-24.04", "macos-15"):
        for revision in ("base", "merge"):
            path = tmp_path / f"startup-times-{runner}-{revision}"
            path.mkdir()
            samples = None if (runner, revision) == ("ubuntu-24.04", "merge") else [1_000_000] * 5
            (path / "samples.json").write_text(json.dumps(samples))
    startup.report(tmp_path)
    table = capsys.readouterr().out
    assert "| ubuntu-24.04 | 1.0 | GUI unavailable | — | — |" in table
    assert "| macos-15 | 1.0 | 1.0 | +0.0 | +0.00% |" in table
