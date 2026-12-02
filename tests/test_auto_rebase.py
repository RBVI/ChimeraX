import importlib.util
from pathlib import Path
from unittest.mock import Mock

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "utils/ci/auto_rebase.py"


@pytest.fixture
def worker():
    spec = importlib.util.spec_from_file_location("auto_rebase", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("state,base,repo,label,behind,calls", [
    ("open", "develop", "owner/repo", "auto-rebase", 2, 3),
    ("open", "develop", "owner/repo", "auto-rebase", 0, 2),
    ("open", "release/v1.13", "owner/repo", "auto-rebase", 2, 1),
    ("open", "develop", "fork/repo", "auto-rebase", 2, 1),
    ("closed", "develop", "owner/repo", "auto-rebase", 2, 1),
    ("open", "develop", "owner/repo", "other", 2, 1),
])
def test_rebase(worker, monkeypatch, state, base, repo, label, behind, calls):
    pr = {"state": state, "node_id": "id", "base": {"ref": base, "sha": "base"},
          "head": {"repo": {"full_name": repo}, "sha": "tip"}, "labels": [{"name": label}]}
    api = Mock(side_effect=[pr, {"behind_by": behind}, {}])
    monkeypatch.setattr(worker, "api", api)
    worker.rebase("owner/repo", 1)
    assert api.call_count == calls
    if calls == 3:
        args = api.call_args.args
        assert "expectedHeadOid: $head" in args[2] and "updateMethod: REBASE" in args[2]
        assert "head=tip" in args and "id=id" in args


def test_failure_does_not_skip_other_prs(worker, tmp_path, monkeypatch):
    monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
    monkeypatch.delenv("PR_NUMBER", raising=False)
    summary = tmp_path / "summary"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    pages = [[{"number": 1, "pull_request": {}}, {"number": 2}],
             [{"number": 3, "pull_request": {}}]]
    monkeypatch.setattr(worker, "api", Mock(return_value=pages))
    rebase = Mock(side_effect=[worker.subprocess.CalledProcessError(1, "gh"), None])
    monkeypatch.setattr(worker, "rebase", rebase)
    assert worker.main()
    assert [call.args[1] for call in rebase.call_args_list] == [1, 3]
    assert "https://github.com/owner/repo/pull/1" in summary.read_text()
