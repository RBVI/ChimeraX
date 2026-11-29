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


def test_refresh_pr_description(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    from publish_package_size import update_body

    run = {"head_sha": "1234567890", "html_url": "https://github.com/example/run"}
    original = "Author's description"
    first = update_body(original, "first table", run) + "\n\nReview notes"
    updated = update_body(first, "new table", run)
    assert updated == first.replace("first table", "new table")
    assert update_body(updated, "new table", run) == updated
    assert update_body("", "new table", run).startswith("<!-- package-size:start -->")
    with pytest.raises(ValueError):
        update_body(first.replace("<!-- package-size:end -->", ""), "new table", run)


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
    for runner in ("ubuntu-24.04", "macos-15"):
        for revision in ("base", "merge"):
            path = tmp_path / "measurements" / f"size-{runner}-{revision}"
            path.mkdir(parents=True)
            (path / "package-bytes").write_text("1048576")
    gh = Mock()
    gh.check_output.side_effect = [json.dumps([pr]), json.dumps(pr)]
    monkeypatch.setattr(publisher, "subprocess", gh)
    publisher.main()
    assert gh.run.called == published
    if published:
        assert "repos/owner/repo/pulls/42" in gh.run.call_args.args[0]
        body = json.loads(gh.run.call_args.kwargs["input"])["body"]
        assert body.startswith(pr["body"])
        assert body.count("+0.00%") == 2
