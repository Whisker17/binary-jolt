"""Run diff-scoped quick lints against the old tree of an existing branch."""

import argparse
import base64
import os
from pathlib import Path
import re
import subprocess
import sys

from scripts.check_file_sizes import UPSTREAM, upstream_paths


ALL_FILES = "all"
SHA = re.compile(r"[0-9a-f]{40}")
FEAT = "refs/remotes/origin/feat/binary-jolt"
CHECKPOINT = "ci/line-cap-checkpoint.sha"
CHECKPOINT_REF = "refs/remotes/origin/ci/line-cap-checkpoint"


def git(*args: str, data: bytes | None = None, env: dict[str, str] | None = None,
        check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args], input=data, capture_output=True, env=env, check=check,
    )


def exact_commit(sha: str) -> bool:
    commit = git("rev-parse", "--verify", f"{sha}^{{commit}}", check=False)
    return (
        commit.returncode == 0 and commit.stdout.strip() == sha.encode()
        and git("cat-file", "-e", f"{sha}^{{tree}}", check=False).returncode == 0
    )


def resolve(before: str) -> str:
    if exact_commit(before):
        return before
    env = os.environ.copy()
    config = []
    if token := env.pop("PUSH_LINTS_TOKEN", ""):
        url = env["GITHUB_SERVER_URL"].rstrip("/")
        auth = base64.b64encode(f"x-access-token:{token}".encode()).decode()
        env["PUSH_LINTS_AUTH"] = f"Authorization: basic {auth}"
        config = ["--config-env", f"http.{url}/.extraheader=PUSH_LINTS_AUTH"]
    git(*config, "fetch", "--no-tags", "--no-recurse-submodules", "origin", before,
        check=False, env=env)
    if exact_commit(before):
        return before
    print(f"::warning::Could not resolve push before {before}. Checking all files.",
          file=sys.stderr)
    return ALL_FILES


def make_tree(entries: bytes) -> str:
    return git("mktree", data=entries).stdout.strip().decode()


def size_baseline(report: bool) -> str:
    head = git("rev-parse", "HEAD").stdout.strip().decode()
    common = git("merge-base", "HEAD", FEAT, check=False)
    merge_base = common.stdout.strip().decode()
    if common.returncode or merge_base == head:
        reference = FEAT
        commit_id = b""
        # A fetched feat tip that descends from HEAD can inherit HEAD's inventory.
        if common.returncode == 1:
            feat = git("rev-parse", "--verify", f"{FEAT}^{{commit}}", check=False)
            if not feat.returncode:
                commit_id = feat.stdout
        if not commit_id:
            reference = f"{CHECKPOINT_REF}:{CHECKPOINT}"
            checkpoint = git("show", reference, check=False)
            if not checkpoint.returncode:
                commit_id = checkpoint.stdout
        independent = commit_id.decode(errors="replace").strip()
        if SHA.fullmatch(independent) and exact_commit(independent):
            baseline = git("ls-tree", "--object-only", independent, "--", UPSTREAM).stdout
            if baseline and baseline == git("ls-tree", "--object-only", head, "--", UPSTREAM).stdout:
                return make_tree(b"")
            reason = f"The inventory differs from independent commit {independent}."
        else:
            reason = f"No independent inventory base is available from {reference}."
        before = os.environ.get("QUICK_LINTS_BASE", "")
        tip = f"the previous tip {before}" if before else "the previous tip"
        feat_base = "is unavailable" if common.returncode else "is HEAD"
        raise ValueError(
            f"{UPSTREAM}: inventory provenance failure: {tip} is unavailable and the merge base "
            f"with origin/feat/binary-jolt {feat_base}. {reason} "
            "Fetch the previous tip and rerun the line-cap check."
        )

    inventory = Path(UPSTREAM)
    entry = git("ls-tree", merge_base, "--", UPSTREAM).stdout
    if entry != git("ls-tree", "HEAD", "--", UPSTREAM).stdout:
        upstream_paths(Path.cwd(), changed_since=merge_base, report=report and bool(entry))
    if not entry:
        return make_tree(b"")
    metadata, _, _ = entry.partition(b"\t")
    directory = make_tree(metadata + f"\t{inventory.name}\n".encode())
    return make_tree(f"040000 tree {directory}\t{inventory.parent}\n".encode())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("resolve", "style", "sizes"))
    parser.add_argument("base")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if not SHA.fullmatch(args.base) and not (args.base == ALL_FILES and args.command != "resolve"):
        parser.error("expected a full commit SHA or a resolved all-files baseline")
    if args.report and args.command != "sizes":
        parser.error("--report requires sizes")

    if args.command == "resolve":
        print(resolve(args.base))
        return 0
    base = args.base
    inventory_failed = False
    if args.command == "style":
        script = "check_style_invariants.py"
        if base == ALL_FILES:
            base = make_tree(b"")
    else:
        script = "check_file_sizes.py"
        if base == ALL_FILES:
            try:
                base = size_baseline(args.report)
            except (OSError, subprocess.CalledProcessError, ValueError) as error:
                print(f"File sizes: {error}", file=sys.stderr)
                inventory_failed = True
                base = make_tree(b"")
    checker = Path(__file__).resolve().parents[1] / script
    command = [sys.executable, "-B", str(checker), "--base-tree", base]
    if args.report:
        command.append("--report")
    result = subprocess.run(command).returncode
    return result or int(inventory_failed and not args.report)


if __name__ == "__main__":
    sys.exit(main())
