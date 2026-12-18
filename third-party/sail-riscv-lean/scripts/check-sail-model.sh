#!/usr/bin/env bash
# Adapted from LayerZero-Labs/jolt-qed at 063f99a9bee4, scripts/check-sail-model.sh.
# Licensed under the Apache License, Version 2.0 (LICENSE-APACHE at the repository root).
# Changes: paths for this package and the BinaryJoltQed workspace; the runtime
# check reads this package's lakefile; the tree check also compares with the tree
# jolt-qed checks in ([jolt_qed] in PROVENANCE.toml); the memory-region check reads
# BinaryJoltQed/BinaryJoltQed/Hart/Platform.lean without its comments, requires each
# definition once with exactly the expected list or record of literals, and checks
# the configuration's keys, bit widths and JSON types; each patch list must be
# present, nonempty, as long as its digest list and inside this package, and its
# paths may contain spaces; SAIL_RISCV_URL can name the sail-riscv clone to fetch
# from; the header states a cost bound.
#
# Check that the trusted generated model (LeanRV64D/ and LeanRV64D.lean) is
# exactly what the pinned generator produces from the pinned inputs.
#
# Every pin, patch, configuration and module selection is read from
# sail-import/PROVENANCE.toml. The script fetches the Sail compiler and the
# sail-riscv model at their pinned commits, checks every recorded digest,
# applies the recorded patches, builds Sail with opam, runs
# scripts/regen-sail-model.sh, and fails unless the result is byte-for-byte
# identical to the checked-in tree. With SAIL_BIN set it does not fetch, patch or
# build the compiler.
#
# Usage:
#   scripts/check-sail-model.sh WORK_DIR
#   scripts/check-sail-model.sh --inputs-only
#
# --inputs-only runs only the checks that need no download or build: the Lean
# runtime pin, the tree digest, the jolt-qed tree digest, the digests of the
# inputs kept in this repository, and the memory regions.
#
# Cost: --inputs-only reads the checked-in tree (about 3.4 MB in 115 files) three
# times, for two tree digests and one copy, plus a few small files. A full run
# adds a shallow fetch of sail-riscv, one run of scripts/regen-sail-model.sh and
# two more passes over the tree, and, unless SAIL_BIN is set, a shallow fetch of
# the Sail compiler and an opam build of it; the Sail build and the generation
# dominate.
#
# Needs git, python3 (3.11 or later), z3 and an initialised opam switch that can
# build Sail. Set SAIL_BIN to an absolute path to skip building Sail; that binary
# must already be the pinned commit with the pinned patches applied. Set
# SAIL_RISCV_URL to fetch the sail-riscv model from another clone, such as a local
# one; the script still checks out and verifies the pinned commit.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PROVENANCE="$ROOT/sail-import/PROVENANCE.toml"
# The Lake workspace that requires this package by path.
WORKSPACE="$(cd "$ROOT/../../BinaryJoltQed" && pwd)"
PLATFORM="$WORKSPACE/BinaryJoltQed/Hart/Platform.lean"
usage="usage: check-sail-model.sh WORK_DIR | --inputs-only"
work="${1:?$usage}"
inputs_only=false
if [[ "$work" == --inputs-only ]]; then
  inputs_only=true
else
  mkdir -p "$work"
  work="$(cd "$work" && pwd)"
fi

fail() { echo "check-sail-model: $*" >&2; exit 1; }

# Print a PROVENANCE.toml field (dotted key); list values print one per line.
# A string value, or a list entry, that contains a newline is rejected, since it
# would print as more than one entry.
field() {
  python3 - "$PROVENANCE" "$1" <<'EOF'
import sys, tomllib
value = tomllib.load(open(sys.argv[1], "rb"))
for key in sys.argv[2].split("."):
    value = value[key]
entries = value if isinstance(value, list) else [value]
if not all(isinstance(e, str) and "\n" not in e for e in entries):
    sys.exit(f"check-sail-model: {sys.argv[2]} in PROVENANCE.toml is not one-line strings")
print("\n".join(entries))
EOF
}

sha256() {
  if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1
}

check_sha() {
  local got
  got="$(sha256 "$1")"
  [[ "$got" == "$2" ]] || fail "$1 has sha256 $got; PROVENANCE.toml records $2"
}

# Check each file listed under KEY against the digest at the same position in
# SHA_KEY, and set CHECKED to the absolute paths. Both lists must be nonempty and
# of equal length, and each entry a relative path inside this package. The paths
# pass through one per line, so a path may contain spaces.
checked_files() {
  local listing line
  listing="$(python3 - "$PROVENANCE" "$ROOT" "$1" "$2" <<'EOF'
import hashlib, os, sys, tomllib

provenance, root, key, sha_key = sys.argv[1:]

def lookup(dotted):
    value = tomllib.load(open(provenance, "rb"))
    for part in dotted.split("."):
        if not isinstance(value, dict) or part not in value:
            sys.exit(f"check-sail-model: PROVENANCE.toml has no field {dotted}")
        value = value[part]
    if not (isinstance(value, list) and value and
            all(isinstance(v, str) and v and "\n" not in v for v in value)):
        sys.exit(f"check-sail-model: {dotted} in PROVENANCE.toml is not a nonempty list "
                 "of one-line strings")
    return value

files, shas = lookup(key), lookup(sha_key)
if len(files) != len(shas):
    sys.exit(f"check-sail-model: {key} and {sha_key} have different lengths")
for name, want in zip(files, shas):
    if os.path.isabs(name) or ".." in name.split("/"):
        sys.exit(f"check-sail-model: {key} lists {name!r}, which is not inside the package")
    path = os.path.join(root, name)
    try:
        got = hashlib.sha256(open(path, "rb").read()).hexdigest()
    except OSError as error:
        sys.exit(f"check-sail-model: {path}: {error.strerror}")
    if got != want:
        sys.exit(f"check-sail-model: {path} has sha256 {got}; PROVENANCE.toml records {want}")
    print(path)
EOF
)" || exit 1
  CHECKED=()
  while IFS= read -r line; do CHECKED+=("$line"); done <<< "$listing"
}

fetch_commit() {
  local dir="$1" url="$2" commit="$3"
  rm -rf "$dir"
  git init -q "$dir"
  git -C "$dir" fetch -q --depth 1 "$url" "$commit"
  git -C "$dir" checkout -q FETCH_HEAD
  [[ "$(git -C "$dir" rev-parse HEAD)" == "$commit" ]] || fail "$url did not check out $commit"
}

# The digest recorded in [output]: sha256 over the `sha256sum`-style lines of
# LeanRV64D/**/*.lean (C-locale order) followed by LeanRV64D.lean.
tree_sha256() {
  (
    cd "$1"
    find LeanRV64D -name '*.lean' -print0 | LC_ALL=C sort -z | while IFS= read -r -d '' file; do
      echo "$(sha256 "$file")  $file"
    done
    echo "$(sha256 LeanRV64D.lean)  LeanRV64D.lean"
  ) | if command -v sha256sum >/dev/null; then sha256sum; else shasum -a 256; fi | cut -d' ' -f1
}

# 0. The generated model runs against the Lean Sail runtime that Lake fetches.
# PROVENANCE.toml records the runtime it was generated for. This package's
# lakefile.toml and the workspace's lake-manifest.json must name exactly that
# repository, tag and commit, and so must the workspace's lakefile.toml if it
# requires Sail itself.
python3 - "$PROVENANCE" "$WORKSPACE/lake-manifest.json" "$ROOT/lakefile.toml" \
  "$WORKSPACE/lakefile.toml" <<'EOF' ||
import json, sys, tomllib

provenance, manifest_path, lakefile_path, workspace_lakefile_path = sys.argv[1:]
runtime = tomllib.load(open(provenance, "rb"))["runtime"]
packages = [p for p in json.load(open(manifest_path))["packages"] if p["name"] == "Sail"]

def sail_requires(path):
    return [r for r in tomllib.load(open(path, "rb")).get("require", []) if r.get("name") == "Sail"]

requires = sail_requires(lakefile_path)
workspace_requires = sail_requires(workspace_lakefile_path)
problems = []
if len(packages) != 1:
    problems.append(f"lake-manifest.json has {len(packages)} packages named Sail, expected 1")
if len(requires) != 1:
    problems.append(f"lakefile.toml has {len(requires)} requires named Sail, expected 1")
if len(workspace_requires) > 1:
    problems.append(f"the workspace lakefile.toml has {len(workspace_requires)} requires named Sail")
if not problems:
    package = packages[0]
    checks = [
        ("lake-manifest.json", "url", package.get("url"), runtime["repository"]),
        ("lake-manifest.json", "inputRev", package.get("inputRev"), runtime["tag"]),
        ("lake-manifest.json", "rev", package.get("rev"), runtime["commit"]),
    ]
    for where, require in [("lakefile.toml", requires[0])] + [
            ("the workspace lakefile.toml", r) for r in workspace_requires]:
        checks += [
            (where, "git", require.get("git"), runtime["repository"]),
            (where, "rev", require.get("rev"), runtime["tag"]),
        ]
    for where, key, value, want in checks:
        if value != want:
            problems.append(f"{where} has Sail {key} {value!r}; [runtime] in "
                            f"sail-import/PROVENANCE.toml records {want!r}")
for problem in problems:
    print(f"check-sail-model: runtime: {problem}", file=sys.stderr)
if problems:
    sys.exit(1)
print(f"check-sail-model: the Lean Sail runtime is {runtime['repository']} "
      f"{runtime['tag']} ({runtime['commit'][:12]}), as PROVENANCE.toml records")
EOF
  fail "the Lean Sail runtime differs from [runtime] in PROVENANCE.toml"

# 1. The checked-in tree must match the recorded digest.
recorded="$(field output.tree_sha256)"
actual="$(tree_sha256 "$ROOT")"
[[ "$actual" == "$recorded" ]] ||
  fail "checked-in model has tree digest $actual; PROVENANCE.toml records $recorded"

# 1b. Undo the differences from jolt-qed in reverse order. Strip a/ and the
# source directory (handwritten_support or LeanRV64D) from each patch path.
checked_files jolt_qed.tree_patches jolt_qed.tree_patch_sha256
jolt_qed_tree="$(mktemp -d)"
trap 'rm -rf "$jolt_qed_tree"' EXIT
cp -R "$ROOT/LeanRV64D" "$ROOT/LeanRV64D.lean" "$jolt_qed_tree/"
for ((i=${#CHECKED[@]}-1; i>=0; i--)); do
  patch -s -f -R -p2 -d "$jolt_qed_tree/LeanRV64D" < "${CHECKED[i]}" ||
    fail "${CHECKED[i]} does not reverse on the generated tree"
done
[[ "$(tree_sha256 "$jolt_qed_tree")" == "$(field jolt_qed.tree_sha256)" ]] ||
  fail "the tree with [jolt_qed].tree_patches reversed differs from jolt-qed's"

# 2. Inputs kept in this repository.
checked_files compiler.patches compiler.patch_sha256
compiler_patches=("${CHECKED[@]}")
checked_files model.patches model.patch_sha256
model_patches=("${CHECKED[@]}")
check_sha "$ROOT/$(field config.upstream)" "$(field config.upstream_sha256)"
config="$ROOT/$(field config.used)"
check_sha "$config" "$(field config.used_sha256)"

# 2b. The memory regions of the configuration are the ones the Lean side uses.
# The Lean side takes its regions from `platformPma` in
# BinaryJoltQed/BinaryJoltQed/Hart/Platform.lean, not from the configuration, so
# the two must agree on every field. The configuration's `//` header lines are
# stripped before parsing; every key must appear once, base and size must be
# 64-bit hexadecimal values, and each attribute must have its JSON type. On the
# Lean side, comments are stripped first, each definition must appear once at the
# start of a line, and its body, up to the next line that starts in column 0,
# must be exactly the expected list or record: one literal per field, in the
# order of the file, and nothing else.
if ! python3 - "$config" "$PLATFORM" <<'EOF'
import json, re, sys

config_path, lean_path = sys.argv[1], sys.argv[2]
BOOLEAN = [
    "cacheable", "coherent", "executable", "readable", "writable",
    "read_idempotent", "write_idempotent",
]
ENUM = ["misaligned_fault", "atomic_support", "reservability"]
TAIL = ["supports_cbo_zero", "supports_pte_read", "supports_pte_write"]
ATTRIBUTES = BOOLEAN + ENUM + TAIL

def problem(message):
    print(f"check-sail-model: memory regions: {message}", file=sys.stderr)
    sys.exit(1)

def unique_keys(pairs):
    keys = [k for k, _ in pairs]
    duplicates = sorted({k for k in keys if keys.count(k) > 1})
    if duplicates:
        problem(f"the configuration repeats the keys {duplicates}")
    return dict(pairs)

text = open(config_path).read()
stripped = "\n".join(l for l in text.splitlines() if not l.lstrip().startswith("//"))
json_regions = json.loads(stripped, object_pairs_hook=unique_keys)["memory"]["regions"]

def expect_keys(where, value, keys):
    if not isinstance(value, dict) or sorted(value) != sorted(keys):
        got = sorted(value) if isinstance(value, dict) else type(value).__name__
        problem(f"{where} has keys {got}, expected {sorted(keys)}")

def address(where, value):
    expect_keys(where, value, ["len", "value"])
    if type(value["len"]) is not int or value["len"] != 64:
        problem(f"{where}.len is {value['len']!r}, expected 64")
    if not isinstance(value["value"], str) or not re.fullmatch(r"0x[0-9A-Fa-f]+", value["value"]):
        problem(f"{where}.value is {value['value']!r}, expected a hexadecimal string")
    number = int(value["value"], 16)
    if number >= 2 ** 64:
        problem(f"{where}.value {value['value']} does not fit in 64 bits")
    return number

def boolean(where, value):
    if type(value) is not bool:
        problem(f"{where} is {value!r}, expected a JSON boolean")
    return "true" if value else "false"

def from_json(index, region):
    where = f"configuration region {index}"
    expect_keys(where, region, ["base", "size", "attributes", "include_in_device_tree"])
    expect_keys(f"{where}.attributes", region["attributes"], ATTRIBUTES)
    fields = {"base": address(f"{where}.base", region["base"]),
              "size": address(f"{where}.size", region["size"])}
    for key in ATTRIBUTES:
        value = region["attributes"][key]
        if key in ENUM:
            if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z_]\w*", value):
                problem(f"{where}.attributes.{key} is {value!r}, expected a constructor name")
            fields[key] = "." + value
        else:
            fields[key] = boolean(f"{where}.attributes.{key}", value)
    fields["include_in_device_tree"] = boolean(
        f"{where}.include_in_device_tree", region["include_in_device_tree"])
    return fields

def strip_comments(source):
    """Lean source with `--` and nested `/- -/` comments removed, newlines kept."""
    out, i, depth = [], 0, 0
    while i < len(source):
        if depth == 0 and source[i] == '"':
            j = i + 1
            while j < len(source) and source[j] != '"':
                j += 2 if source[j] == "\\" else 1
            out.append(source[i:j + 1])
            i = j + 1
        elif source.startswith("/-", i):
            depth, i = depth + 1, i + 2
        elif depth > 0 and source.startswith("-/", i):
            depth, i = depth - 1, i + 2
        elif depth > 0:
            out.append("\n" if source[i] == "\n" else "")
            i += 1
        elif source.startswith("--", i):
            end = source.find("\n", i)
            i = len(source) if end < 0 else end
        else:
            out.append(source[i])
            i += 1
    if depth:
        problem("Platform.lean has an unterminated block comment")
    return "".join(out)

lean = strip_comments(open(lean_path).read())

def body_tokens(name, type_):
    """The tokens of the one definition `def name : type_ :=`."""
    heads = list(re.finditer(r"(?m)^[^\S\n]*(?:\S+[^\S\n]+)*(?:def|abbrev)\s+" + re.escape(name)
                             + r"(?![\w.'!?])", lean))
    if len(heads) != 1:
        problem(f"Platform.lean defines {name} {len(heads)} times, expected once")
    head = re.compile(r"def " + re.escape(name) + r" : " + re.escape(type_) + r" :=")
    start = heads[0].start()
    m = head.match(lean, start)
    if m is None:
        problem(f"Platform.lean does not define {name} as `def {name} : {type_} :=`")
    end = re.compile(r"(?m)^\S").search(lean, m.end())
    body = lean[m.end():end.start() if end else len(lean)]
    return re.findall(r"[{}\[\],]|:=|[^\s{}\[\],:]+|:", body)

def lean_region(name):
    tokens = body_tokens(name, "PMA_Region")
    expected = (["{", "base", ":=", None, "size", ":=", None, "attributes", ":=", "{"]
                + [t for key in ATTRIBUTES for t in (key, ":=", None)]
                + ["}", "include_in_device_tree", ":=", None, "}"])
    if len(tokens) != len(expected) or any(
            e is not None and t != e for t, e in zip(tokens, expected)):
        problem(f"{name} is not a record that sets base, size, the attributes "
                f"{', '.join(ATTRIBUTES)} and include_in_device_tree, in that order, "
                f"each to a single literal: {' '.join(tokens)}")
    values = [t for t, e in zip(tokens, expected) if e is None]
    fields = {}
    for key, value in zip(["base", "size"], values[:2]):
        m = re.fullmatch(r"(0x[0-9A-Fa-f]+)#64", value)
        if m is None:
            problem(f"{name} sets {key} to `{value}`, expected a literal `0x...#64`")
        fields[key] = int(m.group(1), 16)
    for key, value in zip(ATTRIBUTES + ["include_in_device_tree"], values[2:]):
        pattern = r"\.[A-Za-z_]\w*" if key in ENUM else r"true|false"
        if not re.fullmatch(pattern, value):
            problem(f"{name} sets {key} to `{value}`, which is not a single literal")
        fields[key] = value
    return fields

tokens = body_tokens("platformPma", "List PMA_Region")
if len(tokens) < 3 or tokens[0] != "[" or tokens[-1] != "]" or tokens[2:-1:2] != [","] * (
        len(tokens) // 2 - 1) or len(tokens) % 2 == 0:
    problem(f"platformPma is not a list literal of region names: {' '.join(tokens)}")
names = tokens[1:-1:2]
if not all(re.fullmatch(r"[A-Za-z_]\w*", n) for n in names):
    problem(f"platformPma is not a list literal of region names: {' '.join(tokens)}")
if len(names) != len(json_regions):
    problem(f"configuration has {len(json_regions)} regions, platformPma has {len(names)} ({', '.join(names)})")
for index, (name, region) in enumerate(zip(names, json_regions)):
    want, got = from_json(index, region), lean_region(name)
    for key in ["base", "size"] + ATTRIBUTES + ["include_in_device_tree"]:
        if want[key] != got[key]:
            shown = lambda v: hex(v) if isinstance(v, int) else v
            problem(f"region {index} ({name}): {key} is {shown(want[key])} in the configuration "
                    f"but {shown(got[key])} in Platform.lean")
print(f"check-sail-model: memory regions of the configuration match platformPma ({', '.join(names)})")
EOF
then
  echo FAIL
  fail "the configuration's memory regions differ from Hart/Platform.lean"
fi

if $inputs_only; then
  echo "check-sail-model: the pinned inputs and the tree digest match PROVENANCE.toml"
  exit 0
fi

# 3. The Sail compiler.
if [[ -z "${SAIL_BIN:-}" ]]; then
  sail_src="$work/sail"
  fetch_commit "$sail_src" "$(field compiler.repository)" "$(field compiler.commit)"
  for patch in "${compiler_patches[@]}"; do git -C "$sail_src" apply "$patch"; done
  (
    cd "$sail_src"
    opam install -y --deps-only .
    opam exec -- dune build --release
    opam exec -- dune install --release --prefix "$work/sail-install"
  )
  SAIL_BIN="$work/sail-install/bin/sail"
fi
version="$("$SAIL_BIN" --version)"
[[ "$version" == *"$(field compiler.version)"* ]] ||
  fail "Sail reports '$version'; PROVENANCE.toml records version $(field compiler.version)"

# 4. The sail-riscv model.
riscv="$work/sail-riscv"
fetch_commit "$riscv" "${SAIL_RISCV_URL:-$(field model.repository)}" "$(field model.commit)"
check_sha "$riscv/model/riscv.sail_project" "$(field model.project_file_sha256)"
for patch in "${model_patches[@]}"; do git -C "$riscv" apply "$patch"; done

# 5. Regenerate and compare.
out="$work/out"
rm -rf "$out"
SAIL_CONFIG="$config" "$ROOT/scripts/regen-sail-model.sh" \
  "$SAIL_BIN" "$riscv" "$out" $(field modules.selected) > "$work/regen.log" 2>&1 ||
  { tail -50 "$work/regen.log" >&2; fail "regeneration failed"; }

# LeanRV64D/LICENSE is the only checked-in file the generator does not write.
generated="$out/Lean_RV64D"
if ! diff -rq -x LICENSE "$generated/LeanRV64D" "$ROOT/LeanRV64D" ||
   ! diff -q "$generated/LeanRV64D.lean" "$ROOT/LeanRV64D.lean"; then
  fail "the checked-in model differs from the regenerated one (listed above)"
fi
[[ "$(tree_sha256 "$generated")" == "$recorded" ]] || fail "regenerated tree digest differs"
echo "check-sail-model: LeanRV64D matches the pinned generator output ($recorded)"
