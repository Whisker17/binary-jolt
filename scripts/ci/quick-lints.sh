#!/usr/bin/env bash
set -euo pipefail

base=${QUICK_LINTS_BASE:-origin/feat/binary-jolt}
head=${QUICK_LINTS_HEAD:-}
push_base=${QUICK_LINTS_PUSH_BASE:-}

run_check() {
    local name=$1 status
    shift
    printf '\n==> %s\n' "$name"
    "$@" || {
        status=$?
        printf 'FAILED: %s (exit %s)\n' "$name" "$status" >&2
        return "$status"
    }
}

check_file_sizes() {
    run_check 'File size report' python3 -B scripts/check_file_sizes.py --base "$base" --report
    run_check 'File layout' python3 -B scripts/check_file_sizes.py --layout --all
}

check_pr_diff() (
    repo=$PWD
    temp_dir=$(mktemp -d)
    checkout=$temp_dir/head
    # The full checkout of GitHub's test merge includes the PR head and base.
    git worktree add --quiet --detach "$checkout" "$head"
    trap 'git -C "$repo" worktree remove "$checkout"; rmdir "$temp_dir"' EXIT
    cd "$checkout"
    run_check 'PR style invariants' python3 -B "$repo/scripts/ci/check_pr_style.py" "$base"
    check_file_sizes
)

# The crate's Plonky3 MIT notice and its licence texts must ship with it.
check_keccak_f_licences() {
    local name
    for name in THIRD_PARTY_NOTICES.md LICENSE-MIT LICENSE-APACHE; do
        [[ -f crates/binary-jolt-keccak-f/$name ]] || {
            echo "missing crates/binary-jolt-keccak-f/$name" >&2
            return 1
        }
    done
}

check_binary_sumcheck_encoding() {
    local provider_status=0 schedule_status=0
    local paths=('crates/binary-jolt-*/**/*.rs' 'BinaryJoltQed/scripts/fixtures/generator/**/*.rs')
    git grep -nE '(^|[^[:alnum:]_])append_compressed_round([^[:alnum:]_]|$)' -- "${paths[@]}" || provider_status=$?
    git grep -nE 'DegreeSchedule::(uniform|batched)([^[:alnum:]_]|$)' -- "${paths[@]}" \
        ':!crates/binary-jolt-transcript/src/sumcheck.rs' || schedule_status=$?
    if [[ "$provider_status" == 0 || "$schedule_status" == 0 ]]; then
        echo "Use the binary-jolt-transcript sumcheck constructors and scheduled-width absorption." >&2
        return 1
    fi
    [[ "$provider_status" == 1 && "$schedule_status" == 1 ]]
}

if [[ -n "$push_base" ]]; then
    status=0
    run_check 'Style invariants' python3 -B -m scripts.ci.push_lints style "$push_base" || status=$?
    run_check 'File size report' python3 -B -m scripts.ci.push_lints sizes "$push_base" --report || status=$?
    run_check 'File layout' python3 -B scripts/check_file_sizes.py --layout --all || status=$?
    (( status == 0 )) || exit "$status"
elif [[ -n "$head" ]]; then
    run_check 'Style invariants' python3 -B scripts/check_style_invariants.py
    check_pr_diff
else
    run_check 'Style invariants' python3 -B scripts/check_style_invariants.py --base "$base"
    check_file_sizes
fi
run_check 'Binary sumcheck round encoding' check_binary_sumcheck_encoding
run_check 'Rust formatting' cargo fmt --all --check
run_check 'TOML formatting' taplo fmt --check
run_check 'Unused dependencies' cargo machete
run_check 'Unused dependencies with metadata' cargo machete --with-metadata
run_check 'Keccak verifier-only dependency graph' python3 -B crates/binary-jolt-keccak/tests/check_verify_only.py
run_check 'Keccak-f licence files' check_keccak_f_licences
run_check 'Specs index' python3 -B scripts/check_specs_index.py
run_check 'Specs index checker tests' python3 -B -m unittest scripts.tests.test_check_specs_index -v
run_check 'Rust-read spec paths' python3 -B -m unittest scripts.tests.test_rust_spec_paths scripts.ci.test_binary_jolt_changes -v
run_check 'Lean generator freshness' cargo nextest run -p binary-jolt-lean-gen --cargo-quiet
run_check 'Grinding ledger' python3 -B scripts/binary_jolt_grinding_ledger.py --check
run_check 'File size checker tests' python3 -B -m unittest scripts.tests.test_check_file_sizes -v
run_check 'Doc citations' python3 -B scripts/check_doc_citations.py
run_check 'Doc citation checker tests' python3 -B -m unittest scripts.tests.test_check_doc_citations -v
run_check 'Census site resolver' python3 -B crates/binary-jolt-keccak/rv-census/test/sites_test.py -v
run_check 'Census guest build recorder' python3 -B crates/binary-jolt-keccak/rv-census/test/record_test.py -v
run_check 'Census guest closure' python3 -B crates/binary-jolt-keccak/rv-census/test/closure_test.py -v
run_check 'Binary Jolt book' python3 -B scripts/ci/check_docs_book.py --no-fragment-checks
run_check 'Binary Jolt book checker tests' python3 -B -m unittest scripts.tests.test_check_docs_book -v
