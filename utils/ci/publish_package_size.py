"""Publish the completed workflow's installer measurements in the PR description."""

from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import subprocess

from package_size import report


def update_body(body, table, run):
    start = "<!-- package-size:start -->"
    end = "<!-- package-size:end -->"
    source = f"[Package size run for `{run['head_sha'][:7]}`]({run['html_url']})"
    section = f"{start}\n### Installer sizes\n\n{table.rstrip()}\n\n{source}\n{end}"
    if start not in body and end not in body:
        return body + ("\n\n" if body else "") + section
    if body.count(start) != 1 or body.count(end) != 1 or body.index(start) > body.index(end):
        raise ValueError("Ambiguous package-size markers in the PR description")
    return body[:body.index(start)] + section + body[body.index(end) + len(end):]


def main():
    run = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())["workflow_run"]
    endpoint = f"repos/{os.environ['GITHUB_REPOSITORY']}/pulls"
    head = f"{run['head_repository']['owner']['login']}:{run['head_branch']}"
    pulls = json.loads(subprocess.check_output([
        "gh", "api", "--method", "GET", endpoint, "-f", f"head={head}", "-f", "base=develop",
    ]))
    for candidate in pulls:
        url = f"{endpoint}/{candidate['number']}"
        pr = json.loads(subprocess.check_output(["gh", "api", url]))
        if (pr["state"] != "open" or pr["base"]["ref"] != "develop"
                or pr["head"]["sha"] != run["head_sha"]
                or pr["head"]["repo"]["id"] != run["head_repository"]["id"]
                or "package-size" not in {label["name"] for label in pr["labels"]}):
            continue
        table = StringIO()
        with redirect_stdout(table):
            report(Path("measurements"))
        body = update_body(pr["body"] or "", table.getvalue(), run)
        if body != pr["body"]:
            subprocess.run(["gh", "api", "--method", "PATCH", url, "--input", "-", "--silent"],
                           input=json.dumps({"body": body}), text=True, check=True)


if __name__ == "__main__":
    main()
