"""Rebase opted-in pull requests using GitHub's server-side branch update."""

import json
import os
import subprocess
import sys


def api(*args):
    return json.loads(subprocess.check_output(["gh", "api", *args]))


def rebase(repo, number):
    pr = api(f"repos/{repo}/pulls/{number}")
    if (pr["state"] != "open" or pr["base"]["ref"] != "develop"
            or (pr["head"]["repo"] or {}).get("full_name") != repo
            or not any(label["name"] == "auto-rebase" for label in pr["labels"])):
        return
    base, head = pr["base"]["sha"], pr["head"]["sha"]
    comparison = api(f"repos/{repo}/compare/{base}...{head}?per_page=1")
    if not comparison["behind_by"]:
        return
    api("graphql", "-f", """query=mutation($id: ID!, $head: GitObjectID!) {
      updatePullRequestBranch(input: {
        pullRequestId: $id, expectedHeadOid: $head, updateMethod: REBASE
      }) { pullRequest { number } }
    }""", "-f", f"id={pr['node_id']}", "-f", f"head={head}")
    print(f"Requested rebase of #{number} onto develop.")


def main():
    repo = os.environ["GITHUB_REPOSITORY"]
    if number := os.environ.get("PR_NUMBER"):
        numbers = [int(number)]
    else:
        pages = api("--paginate", "--slurp",
                    f"repos/{repo}/issues?state=open&labels=auto-rebase&per_page=100")
        numbers = [item["number"] for page in pages for item in page if "pull_request" in item]
    failed = []
    for number in numbers:
        try:
            rebase(repo, number)
        except subprocess.CalledProcessError:
            print(f"::error::Auto-rebase failed for PR #{number}. See GitHub's error above.")
            failed.append(number)
    if failed:
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as summary:
            for number in failed:
                print(f"- [PR #{number}](https://github.com/{repo}/pull/{number}) needs attention.",
                      file=summary)
    return bool(failed)


if __name__ == "__main__":
    sys.exit(main())
