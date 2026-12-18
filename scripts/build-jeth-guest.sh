#!/usr/bin/env bash
set -euo pipefail

revision=453ba68ee98c78e88f3d7b243487ac518ab3e154
usage() {
    cat >&2 <<EOF
usage: $0 [--keccak] [--source REPOSITORY | --worktree WORKTREE --expected-sha256 HASH] OUTPUT_ELF
       $0 --block --worktree LOCAL_JETH --checkout BUILD_CHECKOUT OUTPUT_ELF
       $0 --xbigint --worktree WORKTREE --expected-sha256 HASH OUTPUT_ELF

--keccak builds the custom-0 Keccak guest. --xbigint builds the custom-0 Keccak
guest with secp256k1 on the Xbigint MULMOD and INVMOD words, from a worktree
whose tree equals jeth revision $revision. The Xbigint ELF depends on
the absolute checkout path: Cargo hashes the path of the guest's [patch] vendor
crates into their symbol names, which changes the layout. One commit built at
two paths gives two different ELFs, so no hash is pinned for --xbigint; pass
the hash of a reference build made at the same WORKTREE path.

--block builds the block guest pinned by jeth-guest/block.lock.json. It checks
the exact clean commit and the block memory layout against the lock, then runs
the guest's own build entry, which uses clang and llvm-ar from PATH. Cargo
includes local package paths in crate identities, so the ELF depends on the
absolute path it is built at: the script clones LOCAL_JETH to BUILD_CHECKOUT and
builds there. The lock pins the sha256 of the BUILD_CHECKOUT path that produced
the pinned ELF. BUILD_CHECKOUT must be absolute and absent before the build, and
its parent must already exist.

Cargo builds in a temporary directory beside OUTPUT_ELF, not in the caller's
CARGO_TARGET_DIR or build directory, and the script deletes it on exit.
The staging path must not contain { or }, which Cargo expands as templates.
OUTPUT_ELF must not be a directory or a symlink to one. It is replaced only
after the new ELF matches the expected digest.
EOF
    exit 2
}

block=false
build_checkout=
keccak=false
xbigint=false
source_repository=
source_worktree=
worktree_sha256=
while [[ ${1:-} == --* ]]; do
    case $1 in
        --block) block=true; shift ;;
        --checkout)
            build_checkout=${2:?--checkout requires a directory}
            shift 2
            ;;
        --keccak) keccak=true; shift ;;
        --xbigint) keccak=true; xbigint=true; shift ;;
        --expected-sha256)
            worktree_sha256=${2:?--expected-sha256 requires a digest}
            shift 2
            ;;
        --worktree)
            source_worktree=${2:?--worktree requires a directory}
            shift 2
            ;;
        --source)
            if (( $# < 2 )); then
                echo "--source requires a repository" >&2
                exit 2
            fi
            source_repository=$2
            shift 2
            ;;
        *) echo "unknown option: $1" >&2; usage ;;
    esac
done
if (( $# != 1 )); then
    usage
fi
if $block && { $keccak || [[ -z $source_worktree || -z $build_checkout || -n $worktree_sha256 || -n $source_repository ]]; }; then
    usage
fi
if ! $block && [[ -n $build_checkout ]]; then
    usage
fi
if $xbigint && [[ -z $source_worktree || -z $worktree_sha256 ]]; then
    echo "--xbigint requires --worktree and --expected-sha256: its ELF depends on the checkout path" >&2
    exit 2
fi
if [[ -n $worktree_sha256 && ( -z $source_worktree || ! $worktree_sha256 =~ ^[0-9a-f]{64}$ ) ]]; then
    echo "--expected-sha256 requires --worktree and a 64-character lowercase hex digest" >&2
    exit 2
fi
if [[ -n $source_repository && -n $source_worktree ]]; then
    echo "--source and --worktree are mutually exclusive" >&2
    exit 2
fi
guest_output=$1
if [[ $guest_output != /* ]]; then
    guest_output=$(pwd -P)/$guest_output
fi
if [[ -d $guest_output ]]; then
    echo "OUTPUT_ELF is a directory or a symlink to one: $guest_output" >&2
    exit 2
fi
export CARGO_INCREMENTAL=0
# Inspecting a caller's worktree must not refresh its index.
export GIT_OPTIONAL_LOCKS=0
repository=https://github.com/a16z/jeth.git
guest_checkout=/tmp/jeth-rv64-guest
expected_sha256=673203f7f619fd2e6bd9fe094d8a433c09e0802ba38dd59d3eae346de7d455d0
if $keccak; then
    expected_sha256=a4384f733c2bfd4ab2a86b078c468b1eff9a2bf0356cacd3a74ac29d8394d666
fi
expected_sha256=${worktree_sha256:-$expected_sha256}

if $block; then
    jolt_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
    pins=$(python3 - "$jolt_root/scripts/jeth-guest/block.lock.json" <<'PYLOCK'
import json
import re
import sys

with open(sys.argv[1]) as stream:
    lock = json.load(stream)
if lock["recipe"] != "jeth/scripts/build-jeth-guest.sh --layout (v1)":
    sys.exit("unknown block guest build recipe")
for field, size in (("jeth_sha", 40), ("layout_sha256", 64), ("elf_sha256", 64), ("checkout_sha256", 64)):
    if not re.fullmatch(f"[0-9a-f]{{{size}}}", lock[field]):
        sys.exit(f"invalid block guest {field}")
print(lock["jeth_sha"], lock["layout_sha256"], lock["elf_sha256"], lock["checkout_sha256"])
PYLOCK
)
    read -r revision layout_sha256 expected_sha256 checkout_sha256 <<< "$pins"
fi

mkdir -p -- "$(dirname -- "$guest_output")"
if [[ -n $source_worktree ]]; then
    guest_checkout=$(cd -- "$source_worktree" && pwd -P)
    if $block; then
        if [[ $(git -C "$guest_checkout" rev-parse HEAD) != "$revision" ]]; then
            echo "block guest jeth HEAD does not match $revision" >&2
            exit 1
        fi
    else
        git -C "$guest_checkout" diff --quiet "$revision" HEAD --
    fi
elif [[ -L $guest_checkout || -L $guest_checkout/.git ]]; then
    echo "fixed guest checkout must not be a symlink: $guest_checkout" >&2
    exit 1
fi
if [[ -z $source_worktree && ! -e $guest_checkout ]]; then
    if [[ -n $source_repository ]]; then
        git clone --no-hardlinks -- "$source_repository" "$guest_checkout"
        git -C "$guest_checkout" remote set-url origin "$repository"
    else
        git clone --depth=1 "$repository" "$guest_checkout"
    fi
fi
if [[ -z $source_worktree ]] && { [[ ! -d $guest_checkout/.git ]] ||
    [[ $(git -C "$guest_checkout" config --get remote.origin.url) != "$repository" ]]; }; then
    echo "unexpected repository at fixed guest checkout: $guest_checkout" >&2
    exit 1
fi
if $block; then
    guest_status=$(git -C "$guest_checkout" status --porcelain --untracked-files=all --ignore-submodules=none)
else
    guest_status=$(git -C "$guest_checkout" status --porcelain)
fi
if [[ -n $guest_status ]]; then
    echo "guest checkout has local changes: $guest_checkout" >&2
    exit 1
fi
if [[ -z $source_worktree ]]; then
    git -C "$guest_checkout" fetch --depth=1 -- "${source_repository:-origin}" "$revision"
    git -C "$guest_checkout" checkout --quiet --detach "$revision"
    test "$(git -C "$guest_checkout" rev-parse HEAD)" = "$revision"
fi
if $block; then
    canonical=$build_checkout
    [[ $canonical == /* ]] || { echo "--checkout must be an absolute path" >&2; exit 2; }
    canonical_parent=$(cd -- "$(dirname -- "$canonical")" && pwd -P)
    canonical=$canonical_parent/$(basename -- "$canonical")
    actual_checkout=$(printf '%s' "$canonical" | shasum -a 256)
    if [[ ${actual_checkout%% *} != "$checkout_sha256" ]]; then
        echo "the lock pins a different physical build path than $canonical" >&2
        exit 1
    fi
fi
build_dir=$(mktemp -d "$(dirname -- "$guest_output")/.$(basename -- "$guest_output").build.XXXXXX")
trap 'rm -rf -- "$build_dir"' EXIT
if [[ $build_dir == *'{'* || $build_dir == *'}'* ]]; then
    echo "staging path must not contain { or }: Cargo expands them as templates: $build_dir" >&2
    exit 2
fi
if ! $block; then
    jolt_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
    JETH_GUEST_LAYOUT=$(cd -- "$jolt_root" && cargo run --locked --quiet \
        -p binary-jolt-recursion --bin ethblock_memory)
    export JETH_GUEST_LAYOUT
fi
export CARGO_TARGET_DIR=$build_dir/target
# Cargo writes intermediates to build.build-dir, which the caller's environment
# or Cargo configuration may place outside the stage.
export CARGO_BUILD_BUILD_DIR=$CARGO_TARGET_DIR
staged_output=$build_dir/guest.elf
if $block; then
    (cd -- "$jolt_root" && cargo run --locked --quiet -p binary-jolt-recursion --bin ethblock_memory) > "$build_dir/layout.json"
    actual_layout=$(shasum -a 256 < "$build_dir/layout.json")
    if [[ ${actual_layout%% *} != "$layout_sha256" ]]; then
        echo "block guest layout checksum mismatch" >&2
        exit 1
    fi
    mkdir -- "$canonical"
    trap 'rm -rf -- "$canonical" "$build_dir"' EXIT
    git clone --quiet --no-hardlinks --no-checkout -- "$guest_checkout" "$canonical"
    git -C "$canonical" checkout --quiet --detach "$revision"
    TMPDIR="$build_dir" bash "$canonical/scripts/build-jeth-guest.sh" --layout "$build_dir/layout.json" "$staged_output"
else
    cd -P -- "$guest_checkout/crates/rv64-guest"
    if $xbigint; then
        bash build.sh --custom0-keccak --xbigint "$staged_output"
    elif $keccak; then
        bash build.sh --custom0-keccak "$staged_output"
    else
        bash build.sh "$staged_output"
    fi
fi
actual_sha256=$(shasum -a 256 < "$staged_output")
actual_sha256=${actual_sha256%% *}
if [[ $actual_sha256 != "$expected_sha256" ]]; then
    echo "guest ELF checksum mismatch: expected $expected_sha256, got $actual_sha256" >&2
    exit 1
fi
if [[ -d $guest_output ]]; then
    echo "OUTPUT_ELF became a directory or a symlink to one during the build: $guest_output" >&2
    exit 1
fi
# mv moves a file into a directory destination, and mv -T is GNU-only.
# rename(2) acts on the exact path: it replaces a file or symlink there (never
# a symlink's target) and fails with EISDIR on a directory, so it cannot write
# inside one. The staged file is in a directory beside OUTPUT_ELF, so the rename
# stays on one file system. Perl is already required by shasum. Remaining race:
# a directory created at OUTPUT_ELF after the check above makes the rename fail
# with Perl's error instead of the message above.
perl -e 'rename $ARGV[0], $ARGV[1] or die "cannot rename $ARGV[0] to $ARGV[1]: $!\n"' \
    -- "$staged_output" "$guest_output"
printf '%s  %s\n' "$actual_sha256" "$guest_output"
