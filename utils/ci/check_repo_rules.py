#!/usr/bin/env python3
"""Enforce repository policy rules on commits, suppressions, and new bundles.

Rules enforced here replace prose instructions in AGENTS.md:
- No AI agent attribution/co-author trailers in commit messages.
- No bare `# noqa` suppressions; every added `# noqa: CODE` must name specific
  rule code(s) and include an explanation reason.
- Newly added bundles under src/bundles/ must use pyproject.toml rather than
  legacy bundle_info.xml.
"""

import argparse
import ast
import io
import re
import subprocess
import sys
import tokenize
from pathlib import Path, PurePosixPath

BUNDLES_DIR = "src/bundles"
CONFIG_NAMES = ("pyproject.toml", "bundle_info.xml.in", "bundle_info.xml")
UNSHIPPED_DIRS = {"tests"}

AGENT_TRAILER_RE = re.compile(
    r"^\s*(?:co-authored-by|signed-off-by|authored-by|assisted-by)\s*:"
    r".*(?:\b(?:claude|anthropic|openai|chatgpt|codex|gemini|antigravity|"
    r"copilot|cursoragent|windsurf|devin|aider)\b"
    r"|cursor\s*<"
    r"|noreply@(?:anthropic|openai|google)\.com)",
    re.IGNORECASE,
)

AGENT_GENERATED_RE = re.compile(
    r"^\s*(?:[\U0001F916]\s*)?generated\s+(?:with|by)\b"
    r".*\b(?:claude|anthropic|openai|chatgpt|codex|gemini|antigravity|"
    r"copilot|cursor|windsurf|devin|aider|ai)\b",
    re.IGNORECASE,
)

NOQA_RE = re.compile(r"(?:^|\s)#\s*noqa\b(.*)$", re.IGNORECASE)
NOQA_CODES_RE = re.compile(
    r"^\s*:\s*([A-Z]+[0-9]+(?:\s*,\s*[A-Z]+[0-9]+)*)(.*)$"
)
HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")


def git(*args, cwd=None):
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout


def check_commit_message(message):
    """Return offending lines if message attributes an AI agent."""
    violations = []
    for line in message.splitlines():
        if line.lstrip().startswith("#"):
            continue
        if AGENT_TRAILER_RE.search(line) or AGENT_GENERATED_RE.search(line):
            violations.append(line.strip())
    return violations


def check_commits(base, head="HEAD", cwd=None):
    """Return {sha: [offending lines]} for commits in merge-base(base, head)..head."""
    merge_base = git("merge-base", base, head, cwd=cwd).strip()
    raw = git(
        "log", "--format=%H%x1f%B%x1e", f"{merge_base}..{head}", cwd=cwd
    )
    failures = {}
    for record in raw.split("\x1e"):
        record = record.strip("\n")
        if not record:
            continue
        sha, _, body = record.partition("\x1f")
        bad = check_commit_message(body)
        if bad:
            failures[sha] = bad
    return failures


def check_noqa_source(source, changed_lines=None):
    """Return list of (lineno, reason, text) for invalid `# noqa` comments."""
    violations = []
    try:
        tokens = tokenize.generate_tokens(io.StringIO(source).readline)
        for tok_type, tok_str, (lineno, _), _, _ in tokens:
            if tok_type != tokenize.COMMENT:
                continue
            if changed_lines is not None and lineno not in changed_lines:
                continue
            match = NOQA_RE.search(tok_str)
            if not match:
                continue
            rest = match.group(1)
            codes_match = NOQA_CODES_RE.match(rest)
            if not codes_match:
                violations.append((
                    lineno,
                    "bare `# noqa` suppression; specify rule code(s) and a reason",
                    tok_str.strip(),
                ))
                continue
            reason_tail = codes_match.group(2)
            # Strip leading separators like `--`, `#`, `:`, `-` before checking for words.
            explanation = re.sub(r"^[\s#:\-–—()]+", "", reason_tail).strip()
            if not re.search(r"[A-Za-z0-9]", explanation):
                violations.append((
                    lineno,
                    f"`# noqa: {codes_match.group(1)}` is missing an explanation reason",
                    tok_str.strip(),
                ))
    except tokenize.TokenError:
        pass
    return violations


def _added_python_lines_from_diff(diff_text):
    """Parse `git diff -U0` output into {posix_path: set(1-based line numbers)}."""
    added = {}
    current_path = None
    cur_line = 0
    for line in diff_text.splitlines():
        if line.startswith("+++ b/"):
            candidate = line[6:]
            current_path = candidate if candidate.endswith(".py") else None
        elif line.startswith("+++ "):
            current_path = None
        elif current_path is not None and line.startswith("@@ "):
            m = HUNK_RE.match(line)
            if m:
                cur_line = int(m.group(1))
        elif current_path is not None and line.startswith("+") and not line.startswith("+++"):
            added.setdefault(current_path, set()).add(cur_line)
            cur_line += 1
    return added


def check_noqa_diff(base, head="HEAD", staged=False, cwd=None):
    """Check newly added/modified Python lines for valid `# noqa` suppressions."""
    if staged:
        diff_text = git("diff", "--cached", "-U0", "--no-renames", "--", "*.py", cwd=cwd)
        prefix = ""
    else:
        merge_base = git("merge-base", base, head, cwd=cwd).strip()
        diff_text = git(
            "diff", "-U0", "--no-renames", merge_base, head, "--", "*.py", cwd=cwd
        )
        prefix = head
    added_by_file = _added_python_lines_from_diff(diff_text)
    failures = {}
    for rel_path, lines in sorted(added_by_file.items()):
        source = git("show", f"{prefix}:{rel_path}", cwd=cwd)
        bad = check_noqa_source(source, changed_lines=lines)
        if bad:
            failures[rel_path] = bad
    return failures


def _bundle_configs(rev, cwd=None):
    roots = {}
    listing = git("ls-tree", "-r", "--name-only", "-z", rev, "--", BUNDLES_DIR, cwd=cwd)
    for name in listing.split("\0"):
        if not name:
            continue
        path = PurePosixPath(name)
        if path.name not in CONFIG_NAMES:
            continue
        inside = path.parent.relative_to(BUNDLES_DIR).parts
        if not inside or UNSHIPPED_DIRS.intersection(inside):
            continue
        roots.setdefault(str(path.parent), set()).add(path.name)
    return roots


def check_slice_annotations_source(source, changed_lines=None):
    """Return list of (lineno, reason) for slice-subscripted type annotations (e.g. dict[str:str])."""
    violations = []
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return violations
    for node in ast.walk(tree):
        annos = []
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for arg in node.args.posonlyargs + node.args.args + node.args.kwonlyargs:
                if arg.annotation is not None:
                    annos.append(arg.annotation)
            if node.args.vararg and node.args.vararg.annotation is not None:
                annos.append(node.args.vararg.annotation)
            if node.args.kwarg and node.args.kwarg.annotation is not None:
                annos.append(node.args.kwarg.annotation)
            if node.returns is not None:
                annos.append(node.returns)
        elif isinstance(node, ast.AnnAssign) and node.annotation is not None:
            annos.append(node.annotation)
        for anno in annos:
            for sub in ast.walk(anno):
                if isinstance(sub, ast.Slice):
                    lineno = getattr(sub, "lineno", getattr(anno, "lineno", 0))
                    if changed_lines is None or lineno in changed_lines:
                        violations.append((
                            lineno,
                            "invalid slice syntax in type annotation (use comma, e.g. dict[str, str])",
                        ))
                    break
    return sorted(set(violations))


def check_annotations_diff(base, head="HEAD", staged=False, cwd=None):
    """Check added/modified Python lines for invalid slice type annotations."""
    if staged:
        diff_text = git("diff", "--cached", "-U0", "--no-renames", "--", "*.py", cwd=cwd)
        prefix = ""
    else:
        merge_base = git("merge-base", base, head, cwd=cwd).strip()
        diff_text = git(
            "diff", "-U0", "--no-renames", merge_base, head, "--", "*.py", cwd=cwd
        )
        prefix = head
    added_by_file = _added_python_lines_from_diff(diff_text)
    failures = {}
    for rel_path, lines in sorted(added_by_file.items()):
        source = git("show", f"{prefix}:{rel_path}", cwd=cwd)
        bad = check_slice_annotations_source(source, changed_lines=lines)
        if bad:
            failures[rel_path] = bad
    return failures


def check_new_bundles(base, head="HEAD", cwd=None):
    """Return {bundle_root: sorted config names} for new bundles lacking pyproject.toml."""
    merge_base = git("merge-base", base, head, cwd=cwd).strip()
    old_roots = _bundle_configs(merge_base, cwd=cwd)
    new_roots = _bundle_configs(head, cwd=cwd)
    failures = {}
    for root in sorted(set(new_roots) - set(old_roots)):
        if "pyproject.toml" not in new_roots[root]:
            failures[root] = sorted(new_roots[root])
    return failures


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", default="origin/develop",
                        help="revision to compare against (default: %(default)s)")
    parser.add_argument("--head", default="HEAD",
                        help="revision to check (default: %(default)s)")
    parser.add_argument("--commits", action="store_true",
                        help="reject AI agent attribution in commit messages")
    parser.add_argument("--commit-msg-file", type=Path,
                        help="check a single commit message file (for commit-msg hook)")
    parser.add_argument("--noqa", action="store_true",
                        help="check added/modified Python lines for bare or unexplained # noqa")
    parser.add_argument("--staged", action="store_true",
                        help="with --noqa, inspect staged changes instead of base..head")
    parser.add_argument("--files", nargs="*", type=Path,
                        help="with --noqa, inspect these Python files directly")
    parser.add_argument("--new-bundles", action="store_true",
                        help="require newly added bundles to use pyproject.toml")
    parser.add_argument("--annotations", action="store_true",
                        help="reject invalid slice syntax in type annotations (e.g. dict[str:str])")
    parser.add_argument("--all", action="store_true",
                        help="run --commits, --noqa, --annotations, and --new-bundles")
    args = parser.parse_args(argv)

    if args.all:
        args.commits = True
        args.noqa = True
        args.annotations = True
        args.new_bundles = True

    failed = False

    if args.commit_msg_file is not None:
        bad = check_commit_message(args.commit_msg_file.read_text(encoding="utf-8"))
        if bad:
            failed = True
            print("Commit message must not include AI agent attribution:")
            for line in bad:
                print(f"  {line}")

    if args.commits:
        for sha, lines in check_commits(args.base, args.head).items():
            failed = True
            print(f"{sha[:10]}: commit message includes AI agent attribution:")
            for line in lines:
                print(f"  {line}")

    if args.noqa:
        if args.files:
            for path in args.files:
                bad = check_noqa_source(path.read_text(encoding="utf-8"))
                for lineno, msg, text in bad:
                    failed = True
                    print(f"{path}:{lineno}: {msg}: {text}")
        else:
            for rel_path, items in check_noqa_diff(
                args.base, args.head, staged=args.staged
            ).items():
                for lineno, msg, text in items:
                    failed = True
                    print(f"{rel_path}:{lineno}: {msg}: {text}")

    if args.annotations:
        if args.files:
            for path in args.files:
                for lineno, msg in check_slice_annotations_source(
                    path.read_text(encoding="utf-8")
                ):
                    failed = True
                    print(f"{path}:{lineno}: {msg}")
        else:
            for rel_path, items in check_annotations_diff(
                args.base, args.head, staged=args.staged
            ).items():
                for lineno, msg in items:
                    failed = True
                    print(f"{rel_path}:{lineno}: {msg}")

    if args.new_bundles:
        for root, configs in check_new_bundles(args.base, args.head).items():
            failed = True
            print(
                f"{root}: new bundle uses {', '.join(configs)}; "
                "new bundles must use pyproject.toml"
            )

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
