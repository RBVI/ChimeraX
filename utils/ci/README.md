This folder contains "composite" workflows for various GitHub Actions workflows. Unfortunately,
each composite workflow must go into its own folder.

It also contains scripts that are only used for CI.

## Backporting a fix

Merge the fix into `develop` with a label named `backport:<release branch>`.
For example, `backport:release/v1.13` opens a review PR against `release/v1.13`.
For 1.14, create the `release/v1.14` branch and its matching label. Each release
label selects one target. You can also add a label after merging, or retry by
running **Backport to release branches** from Actions with the original PR number.

The backport uses `git cherry-pick -x` and posts the outcome on the original PR.
If a cherry-pick conflicts, use the instructions there to finish it manually.
The repository must allow GitHub Actions to create pull requests. CI on a PR
opened with the repository token may require a maintainer's approval.
