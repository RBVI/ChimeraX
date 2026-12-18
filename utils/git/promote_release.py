"""Promote an exact ChimeraX release snapshot to origin/master."""

import argparse
import re
import subprocess


def git(*args, stdin=None):
    return subprocess.run(
        ["git", *args], input=stdin, stdout=subprocess.PIPE, text=True, check=True
    ).stdout.strip()


def promote(tag, branch, push):
    master_ref = "refs/heads/master"
    tag_ref = f"refs/tags/{tag}"
    git("fetch", "--no-tags", "--atomic", "origin",
        f"+{master_ref}:refs/remotes/origin/master",
        f"+refs/heads/{branch}:refs/remotes/origin/{branch}")
    master = git("rev-parse", "refs/remotes/origin/master")
    release = git("rev-parse", f"refs/remotes/origin/{branch}")
    if git("ls-remote", "--refs", "origin", tag_ref) or git("tag", "--list", tag):
        raise SystemExit(f"Tag {tag} already exists locally or on origin.")

    makefile = git("show", f"{release}:src/bundles/core/Makefile")
    version = re.search(r"^BUNDLE_VERSION\s*=\s*(\S+)", makefile, re.MULTILINE)
    if not version or version[1] != tag[1:]:
        raise SystemExit(f"Core BUNDLE_VERSION on {branch} does not match {tag}.")
    if git("merge-base", master, release) == release:
        raise SystemExit(f"origin/master already contains {release}.")

    print(f"origin/master {master} <- origin/{branch} {release} ({tag})")
    print(git("diff", "--shortstat", master, release) or "Identical trees")
    if not push:
        print("Preview only. Add --push to publish.")
        return

    # Use the source tree verbatim, including deletions, without touching the index.
    tree = git("rev-parse", f"{release}^{{tree}}")
    commit = git("commit-tree", tree, "-p", master, "-p", release,
                 "-m", f"Merge branch '{branch}'")
    # Keep the tag unreferenced locally until the atomic push succeeds.
    annotated = git("mktag", stdin=(
        f"object {commit}\ntype commit\ntag {tag}\n"
        f"tagger {git('var', 'GIT_COMMITTER_IDENT')}\n\nChimeraX {tag[1:]} release\n"
    ))
    git("push", "--atomic", "--no-follow-tags",
        f"--force-with-lease={master_ref}:{master}", f"--force-with-lease={tag_ref}:",
        "origin", f"{commit}:{master_ref}", f"{annotated}:{tag_ref}")
    print(f"Published {tag} at {commit}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", help="Release tag, e.g. v1.13")
    parser.add_argument("--branch", help="Source branch (default release/<tag>)")
    parser.add_argument("--push", action="store_true", help="Publish to origin")
    args = parser.parse_args()
    if not re.fullmatch(r"v[0-9]+\.[0-9]+(?:\.[0-9]+)?", args.tag):
        parser.error("expected vMAJOR.MINOR or vMAJOR.MINOR.PATCH")
    branch = args.branch or f"release/{args.tag}"
    if not re.fullmatch(r"release/v?[0-9]+\.[0-9]+(?:\.[0-9]+)?", branch):
        parser.error("expected a versioned release branch")
    try:
        promote(args.tag, branch, args.push)
    except subprocess.CalledProcessError as error:
        raise SystemExit(f"git {error.cmd[1]} failed") from None


if __name__ == "__main__":
    main()
