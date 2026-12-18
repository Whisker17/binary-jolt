#!/usr/bin/env bash
# Generates, or with --check compares, the Lean fixtures in BinaryJoltQed/fixtures/ of this
# repository, from the Rust crates of the same repository. Run it by its path in the checkout.
set -euo pipefail
# Only `--check` is an option; anything else, an empty argument included, exits before Cargo
# runs or a file is written.
if [ "$#" -eq 0 ]; then
  locked=""
elif [ "$#" -eq 1 ] && [ "$1" = "--check" ]; then
  locked="--locked" # a check never updates the generator's lockfile
else
  echo "usage: fixtures.sh [--check]" >&2
  exit 2
fi
# The invocation checkout is the one whose BinaryJoltQed/scripts/fixtures/ holds this script, as
# invoked. Before Cargo reads anything, every input must be a regular file or a directory, from
# the checkout down: the directories to this script, the script itself, the generator's manifest,
# lockfile and sources, and every entry under the local inputs. A symbolic link there
# could make Cargo compile files from outside the checkout, so none is allowed. In `--check` mode
# before building, and in write mode before running the generator, the wrapper verifies via
# `scripts/locked_jolt.py` that the workspace and generator lockfiles pin the same upstream Jolt
# revision. The binary refuses to run unless it was compiled from this checkout, and `--check`
# compares every committed fixture's `family` and `fixtures` values and their SHA-256 content hash
# against freshly generated values. For whir/ it also checks the complete rendered bytes.
here=$(cd -L -- "$(dirname -- "$0")" && pwd -L)
suffix=/BinaryJoltQed/scripts/fixtures
case "$here" in
  *"$suffix") top=${here%"$suffix"} ;;
  *)
    echo "FAIL: run fixtures.sh from BinaryJoltQed/scripts/fixtures/ of a checkout" >&2
    exit 1
    ;;
esac
refuse() {
  echo "FAIL: $1" >&2
  exit 1
}
for dir in scripts BinaryJoltQed BinaryJoltQed/scripts "${suffix#/}" "${suffix#/}/generator" \
  "${suffix#/}/generator/src"; do
  { [ -d "$top/$dir" ] && [ ! -L "$top/$dir" ]; } || refuse "$top/$dir is not a directory"
done
for file in BinaryJoltQed/scripts/python311.sh "${suffix#/}/$(basename -- "$0")" "${suffix#/}/generator/Cargo.toml" \
  "${suffix#/}/generator/Cargo.lock"; do
  { [ -f "$top/$file" ] && [ ! -L "$top/$file" ]; } || refuse "$top/$file is not a regular file"
done
for input in crates Cargo.toml Cargo.lock scripts/locked_jolt.py "${suffix#/}"; do
  odd=$(find -P "$top/$input" -path "$top$suffix/generator/target" -prune -o \
    ! -type f ! -type d -print -quit)
  [ -z "$odd" ] || refuse "$odd is a symbolic link or special file; the inputs hold none"
done
checkout=$(cd -P -- "$top" && pwd -P)
if [ "$(git -C "$checkout" rev-parse --show-toplevel)" != "$checkout" ]; then
  echo "FAIL: $top is not the top of a git checkout" >&2
  exit 1
fi
generator="$checkout$suffix/generator"
check_jolt_pin() {
  { [ -f "$checkout/Cargo.lock" ] && [ ! -L "$checkout/Cargo.lock" ]; } ||
    refuse "$checkout/Cargo.lock is not a regular file"
  { [ -f "$generator/Cargo.lock" ] && [ ! -L "$generator/Cargo.lock" ]; } ||
    refuse "$generator/Cargo.lock is not a regular file"
  bash "$checkout/BinaryJoltQed/scripts/python311.sh" -B - "$checkout" "$generator" <<'PY'
import importlib.util
from pathlib import Path
import sys

checkout = Path(sys.argv[1])
generator = Path(sys.argv[2])
resolver = checkout / "scripts" / "locked_jolt.py"
spec = importlib.util.spec_from_file_location("locked_jolt", resolver)
if spec is None or spec.loader is None:
    sys.exit(f"FAIL: cannot load {resolver}")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
try:
    workspace_rev = module.locked_revision(checkout / "Cargo.toml")
    generator_rev = module.locked_revision(generator / "Cargo.toml")
except (OSError, ValueError, KeyError) as error:
    sys.exit(f"FAIL: cannot resolve locked Jolt revision: {error}")
if workspace_rev != generator_rev:
    sys.exit(
        "FAIL: workspace Cargo.lock pins Jolt revision "
        f"{workspace_rev}, but {generator / 'Cargo.lock'} pins {generator_rev}"
    )
PY
}
if [ -n "$locked" ]; then
  check_jolt_pin
fi
cd "$generator"
# Run the binary Cargo reports building, wherever CARGO_TARGET_DIR or a Cargo config puts it.
# A JSON parser reads the path, so that quotes and backslashes in it are decoded.
bin=$(cargo build --release -q $locked --manifest-path "$generator/Cargo.toml" \
  --message-format=json-render-diagnostics |
  python3 -B -c '
import json, sys
found = ""
for line in sys.stdin:
    message = json.loads(line)
    if message.get("reason") == "compiler-artifact" and message["target"]["name"] == "bjq-fixtures":
        found = message.get("executable") or found
print(found)
')
if [ -z "$bin" ] || [ ! -x "$bin" ]; then
  echo "FAIL: cargo did not report the bjq-fixtures executable" >&2
  exit 1
fi
if [ -z "$locked" ]; then
  check_jolt_pin
fi
BJQ_FIXTURES_CHECKOUT="$checkout" exec "$bin" "$@"
