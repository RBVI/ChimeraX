#!/usr/bin/env python3
"""Fail when a bundle changed between two revisions without a version bump.

The comparison runs from the merge base of BASE and HEAD to HEAD, so a branch
or push needs one bump per changed bundle no matter how many commits it holds.
"""

import argparse
import re
import subprocess
import sys
import tomllib
from pathlib import PurePosixPath

BUNDLES_DIR = "src/bundles"
CONFIG_NAMES = ("pyproject.toml", "bundle_info.xml.in", "bundle_info.xml")
# Core's version is derived from the build by mkbuildinfo.
EXEMPT_BUNDLES = {"src/bundles/core"}
# Tests are not part of the built wheel.
UNSHIPPED_DIRS = {"tests"}

XML_VERSION = re.compile(r"<BundleInfo\b[^>]*?\bversion\s*=\s*[\"']([^\"']+)[\"']", re.S)
# Quotes are optional: animations assigns a bare number.
INIT_VERSION = re.compile(r"^__version__\s*=\s*[\"']?([^\"'\s#]+)", re.M)


def git(*args, cwd=None):
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout


def bundle_configs(rev, cwd=None):
    """Map each bundle root at rev (None=staged index, 'WORKTREE'=disk) to config names."""
    roots = {}
    if rev is None:
        listing = git("ls-files", "--cached", "-z", "--", BUNDLES_DIR, cwd=cwd)
    elif rev == "WORKTREE":
        listing = git(
            "ls-files", "--cached", "--others", "--exclude-standard", "-z", "--", BUNDLES_DIR,
            cwd=cwd,
        )
    else:
        listing = git("ls-tree", "-r", "--name-only", "-z", rev, "--", BUNDLES_DIR, cwd=cwd)
    for name in listing.split("\0"):
        if not name:
            continue
        path = PurePosixPath(name)
        if path.name not in CONFIG_NAMES:
            continue
        inside = path.parent.relative_to(BUNDLES_DIR).parts
        # Bundles under a tests directory are fixtures of the enclosing bundle.
        if not inside or UNSHIPPED_DIRS.intersection(inside):
            continue
        roots.setdefault(str(path.parent), set()).add(path.name)
    return roots


def owning_bundle(path, roots):
    for parent in PurePosixPath(path).parents:
        if str(parent) in roots:
            return str(parent)
    return None


def read_version_info(rev, root, config_names, cwd=None):
    """Return (version, relative_path) for a bundle at rev (None=index, 'WORKTREE'=disk)."""
    from pathlib import Path

    prefix = "" if rev is None else rev
    base_dir = Path(cwd) if cwd is not None else Path.cwd()

    def show(name):
        if rev == "WORKTREE":
            return (base_dir / root / name).read_text(encoding="utf-8")
        return git("show", f"{prefix}:{root}/{name}", cwd=cwd)

    if "pyproject.toml" in config_names:
        config = tomllib.loads(show("pyproject.toml"))
        version = config.get("project", {}).get("version")
        if version:
            return version, f"{root}/pyproject.toml"
        attr = (
            config.get("tool", {}).get("setuptools", {}).get("dynamic", {})
            .get("version", {}).get("attr")
        )
        if attr:
            module = attr.rpartition(".")[0].replace(".", "/")
            init_rel = f"{module}/__init__.py"
            match = INIT_VERSION.search(show(init_rel))
            if match:
                return match.group(1), f"{root}/{init_rel}"
    for name in CONFIG_NAMES[1:]:
        if name in config_names:
            match = XML_VERSION.search(show(name))
            if match:
                return match.group(1), f"{root}/{name}"
    return None, None


def read_version(rev, root, config_names, cwd=None):
    return read_version_info(rev, root, config_names, cwd=cwd)[0]


def _find_unbumped(base_rev, new_rev, changed_listing, cwd=None):
    old_roots = bundle_configs(base_rev, cwd)
    new_roots = bundle_configs(new_rev, cwd)
    bundles = set()
    for name in filter(None, changed_listing.split("\0")):
        root = owning_bundle(name, new_roots)
        if root is None or root in EXEMPT_BUNDLES or root not in old_roots:
            continue
        if PurePosixPath(name).relative_to(root).parts[0] in UNSHIPPED_DIRS:
            continue
        bundles.add(root)
    failures = {}
    locations = {}
    for root in sorted(bundles):
        old, _ = read_version_info(base_rev, root, old_roots[root], cwd)
        new, loc = read_version_info(new_rev, root, new_roots[root], cwd)
        if new is None or new == old:
            failures[root] = new
            if loc:
                locations[root] = loc
    return failures, locations


def unbumped_bundles(base, head="HEAD", cwd=None):
    """Return {bundle root: version} for changed bundles whose version did not."""
    base = git("merge-base", base, head, cwd=cwd).strip()
    changed = git(
        "diff", "--name-only", "--no-renames", "-z", base, head, "--", BUNDLES_DIR,
        cwd=cwd,
    )
    failures, _ = _find_unbumped(base, head, changed, cwd=cwd)
    return failures


def unbumped_staged_bundles(cwd=None):
    """Return {bundle root: version} for staged bundle changes without a version bump."""
    changed = git(
        "diff", "--cached", "--name-only", "--no-renames", "-z", "--", BUNDLES_DIR,
        cwd=cwd,
    )
    failures, _ = _find_unbumped("HEAD", None, changed, cwd=cwd)
    return failures


def unbumped_worktree_bundles(base="origin/develop", cwd=None):
    """Return {bundle root: version} for uncommitted + committed bundle edits vs base."""
    merge_base = git("merge-base", base, "HEAD", cwd=cwd).strip()
    changed = git(
        "diff", "--name-only", "--no-renames", "-z", merge_base, "--", BUNDLES_DIR,
        cwd=cwd,
    )
    untracked = git(
        "ls-files", "--others", "--exclude-standard", "-z", "--", BUNDLES_DIR,
        cwd=cwd,
    )
    failures, _ = _find_unbumped(merge_base, "WORKTREE", changed + untracked, cwd=cwd)
    return failures


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", default="origin/develop",
                        help="revision to compare against (default: %(default)s)")
    parser.add_argument("--head", default="HEAD",
                        help="revision to check (default: %(default)s)")
    parser.add_argument("--staged", action="store_true",
                        help="check staged index changes against HEAD")
    parser.add_argument("--working-tree", action="store_true",
                        help="check working-tree and committed changes against --base")
    args = parser.parse_args(argv)
    if args.staged:
        changed = git(
            "diff", "--cached", "--name-only", "--no-renames", "-z", "--", BUNDLES_DIR,
        )
        failures, locations = _find_unbumped("HEAD", None, changed)
        label = "HEAD"
    elif args.working_tree:
        base = git("merge-base", args.base, "HEAD").strip()
        changed = git(
            "diff", "--name-only", "--no-renames", "-z", base, "--", BUNDLES_DIR,
        )
        untracked = git(
            "ls-files", "--others", "--exclude-standard", "-z", "--", BUNDLES_DIR,
        )
        failures, locations = _find_unbumped(base, "WORKTREE", changed + untracked)
        label = args.base
    else:
        base = git("merge-base", args.base, args.head).strip()
        changed = git(
            "diff", "--name-only", "--no-renames", "-z", base, args.head, "--", BUNDLES_DIR,
        )
        failures, locations = _find_unbumped(base, args.head, changed)
        label = args.base
    for root, version in failures.items():
        if version is None:
            print(f"{root}: could not determine the bundle version")
        else:
            where = f" (bump in {locations[root]})" if root in locations else ""
            print(f"{root}: changed since {label} but the version is still {version}{where}")
    if failures:
        print("Bump the version of each bundle listed above.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
