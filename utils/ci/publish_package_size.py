"""Publish the completed workflow's installer measurements in a PR comment."""

from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import subprocess

from package_size import report


COMMENT_MARKER = "<!-- chimerax-package-size -->"


def publish_comment(repository, number, table, run, *, marker=COMMENT_MARKER,
                    title="Installer sizes", workflow="Package size"):
    source = f"[{workflow} run for `{run['head_sha'][:7]}`]({run['html_url']})"
    body = f"{marker}\n### {title}\n\n{table.rstrip()}\n\n{source}"
    url = f"{repository}/issues/{number}/comments"
    pages = json.loads(subprocess.check_output(["gh", "api", "--paginate", "--slurp", url]))
    method = "POST"
    comments = (comment for page in pages for comment in page)
    for comment in comments:
        if (comment["user"]["login"] == "github-actions[bot]"
                and comment["body"].startswith(marker + "\n")):
            if comment["body"] == body:
                return
            method = "PATCH"
            url = f"{repository}/issues/comments/{comment['id']}"
            break
    subprocess.run(["gh", "api", "--method", method, url, "--input", "-", "--silent"],
                   input=json.dumps({"body": body}), text=True, check=True)


def publish(report, *, label=None, **comment_options):
    run = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())["workflow_run"]
    repository = f"repos/{os.environ['GITHUB_REPOSITORY']}"
    endpoint = f"{repository}/pulls"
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
                or (label and label not in {item["name"] for item in pr["labels"]})):
            continue
        table = StringIO()
        with redirect_stdout(table):
            report(Path("measurements"))
        publish_comment(repository, pr["number"], table.getvalue(), run, **comment_options)


def main():
    publish(report, label="package-size")


if __name__ == "__main__":
    main()
