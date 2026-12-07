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
    for runner in ("ubuntu-24.04", "macos-15", "windows-2022"):
        for revision, mib in (("base", 4), ("merge", merge)):
            directory = tmp_path / f"size-{runner}-{revision}"
            directory.mkdir()
            (directory / "package-bytes").write_text(f"{mib * 1024 ** 2}\n")
    result = subprocess.run([sys.executable, SCRIPT, tmp_path], capture_output=True, text=True)
    if expected is None:
        assert result.returncode != 0
    else:
        assert result.returncode == 0, result.stderr
        assert result.stdout.count(expected) == 3


def test_package_size_skips_unmeasured_platform_but_rejects_partial(tmp_path):
    for runner in ("ubuntu-24.04", "macos-15"):
        for revision in ("base", "merge"):
            directory = tmp_path / f"size-{runner}-{revision}"
            directory.mkdir()
            (directory / "package-bytes").write_text(f"{4 * 1024 ** 2}\n")
    result = subprocess.run([sys.executable, SCRIPT, tmp_path], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "Windows x86-64" not in result.stdout
    assert result.stdout.count("+0.00%") == 2

    partial = tmp_path / "size-windows-2022-base"
    partial.mkdir()
    (partial / "package-bytes").write_text(f"{4 * 1024 ** 2}\n")
    result = subprocess.run([sys.executable, SCRIPT, tmp_path], capture_output=True, text=True)
    assert result.returncode != 0


def test_package_size_windows_workflow_is_unsigned_and_reported():
    root = SCRIPT.parents[2]
    workflow = (root / ".github/workflows/package-size.yml").read_text()
    assert "  measure-windows:" in workflow
    assert "needs: [measure-ubuntu, measure-macos, measure-windows]" in workflow
    assert "utils/build/windows/chimerax.iss.in" in workflow
    assert '"CODESIGN" not in line' in workflow
    assert "size-windows-2022-${{ matrix.revision }}" in workflow


def test_refresh_only_package_size_bot_comment(monkeypatch):
    import json
    from unittest.mock import Mock

    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    import publish_package_size as publisher

    marker = publisher.COMMENT_MARKER
    run = {"head_sha": "1234567890", "html_url": "run-url"}
    human = {"id": 1, "user": {"login": "author"}, "body": marker + "\nquoted"}
    bot = {"id": 2, "user": {"login": "github-actions[bot]"}, "body": marker + "\nold"}
    gh = Mock()
    gh.check_output.return_value = json.dumps([[human], [bot]])
    monkeypatch.setattr(publisher, "subprocess", gh)
    publisher.publish_comment("repos/owner/repo", 42, "new table", run)
    args = gh.run.call_args
    assert args.args[0][3:5] == ["PATCH", "repos/owner/repo/issues/comments/2"]
    body = json.loads(args.kwargs["input"])["body"]
    assert "new table" in body
    gh.reset_mock()
    gh.check_output.return_value = json.dumps([[human, dict(bot, body=body)]])
    publisher.publish_comment("repos/owner/repo", 42, "new table", run)
    gh.run.assert_not_called()


@pytest.mark.parametrize("head, published", [("abcdef1", True), ("newhead", False)])
def test_publish_for_current_pr(tmp_path, monkeypatch, head, published):
    import json
    from unittest.mock import Mock

    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    import publish_package_size as publisher

    monkeypatch.chdir(tmp_path)
    run = {"head_sha": "abcdef1", "head_branch": "topic", "html_url": "run-url",
           "head_repository": {"id": 2, "owner": {"login": "contributor"}}}
    event = tmp_path / "event.json"
    event.write_text(json.dumps({"workflow_run": run}))
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(event))
    monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
    pr = {"number": 42, "state": "open", "base": {"ref": "develop"},
          "head": {"sha": head, "repo": {"id": 2}}, "labels": [{"name": "package-size"}],
          "body": "Author's description"}
    for runner in ("ubuntu-24.04", "macos-15", "windows-2022"):
        for revision in ("base", "merge"):
            path = tmp_path / "measurements" / f"size-{runner}-{revision}"
            path.mkdir(parents=True)
            (path / "package-bytes").write_text("1048576")
    gh = Mock()
    gh.check_output.side_effect = [json.dumps([pr]), json.dumps(pr), "[[]]"]
    monkeypatch.setattr(publisher, "subprocess", gh)
    publisher.main()
    assert gh.run.called == published
    if published:
        assert gh.run.call_args.args[0][3:5] == ["POST", "repos/owner/repo/issues/42/comments"]
        body = json.loads(gh.run.call_args.kwargs["input"])["body"]
        assert body.startswith(publisher.COMMENT_MARKER)
        assert body.count("+0.00%") == 3
