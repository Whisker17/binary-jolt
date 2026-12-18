#!/usr/bin/env bash
# Host setup: CUDA 13.4, cargo-nextest with wrapper support, Python 3,
# and Compute Sanitizer. The Linux process census uses ptrace lifecycle
# events and requires permission to trace descendants.
set -euo pipefail

fail() { echo "ERROR: $*" >&2; exit 1; }
usage() { fail "usage: $0 build <out-dir> | $0 run <out-dir> [--sanitizer-scope {full|changed}] [--scope-base <ref>]"; }
[[ $# -ge 2 && ( $1 == build || $1 == run ) ]] || usage
mode=$1
out_dir=$2
shift 2
sanitizer_scope=${NATIVE_SANITIZER_SCOPE-full}
scope_base=${NATIVE_SANITIZER_SCOPE_BASE-}
[[ $mode == run || $# == 0 ]] || usage
while [[ $# -gt 0 ]]; do
    case $1 in
        --sanitizer-scope|--scope-base)
            [[ $# -ge 2 && -n $2 && $2 != --* ]] || fail "$1 requires a value"
            if [[ $1 == --sanitizer-scope ]]; then
                sanitizer_scope=$2
            else
                scope_base=$2
            fi
            shift 2
            ;;
        *) fail "unknown option: $1" ;;
    esac
done
NATIVE_TEST_THREADS=${NATIVE_TEST_THREADS:-4}
[[ $NATIVE_TEST_THREADS =~ ^[1-9][0-9]*$ ]] || fail 'NATIVE_TEST_THREADS must be a positive integer'
NATIVE_SANITIZER_MAX_PARALLEL_TOOLS=${NATIVE_SANITIZER_MAX_PARALLEL_TOOLS-1}
[[ $NATIVE_SANITIZER_MAX_PARALLEL_TOOLS =~ ^[1-9][0-9]*$ ]] || fail 'NATIVE_SANITIZER_MAX_PARALLEL_TOOLS must be a positive integer'
NATIVE_SANITIZER_THREADS=${NATIVE_SANITIZER_THREADS:-}
[[ -z $NATIVE_SANITIZER_THREADS || $NATIVE_SANITIZER_THREADS =~ ^[1-9][0-9]*$ ]] || fail 'NATIVE_SANITIZER_THREADS must be a positive integer'
export NATIVE_SANITIZER_THREADS NATIVE_SANITIZER_MAX_PARALLEL_TOOLS
unset NATIVE_SANITIZER NATIVE_SANITIZER_LOG NATIVE_SANITIZER_SCOPE_FILE

export BINARY_JOLT_DIGEST=${BINARY_JOLT_DIGEST:-sha3}
[[ "$BINARY_JOLT_DIGEST" == sha3 ]] || fail "CUDA qualification fixtures require BINARY_JOLT_DIGEST=sha3"
out=$(python3 -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "$out_dir")
cd "$(dirname "${BASH_SOURCE[0]}")/.."
checkout=$(pwd -P)
commit=$(git rev-parse HEAD)
check_checkout() {
    [[ $(git rev-parse HEAD) == "$commit" ]] || fail 'commit changed during qualification'
    local status
    status=$(git status --porcelain --untracked-files=normal)
    [[ -z $status ]] || fail 'native qualification requires a clean checkout'
}
check_checkout
[[ $(uname -s) == Linux ]] || fail 'native qualification requires Linux'
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-13.4}
export PATH="$CUDA_HOME/bin:$PATH"
toolkit=$("$CUDA_HOME/bin/nvcc" --version)
[[ $toolkit == *'release 13.4,'* ]] || fail 'CUDA toolkit 13.4 required'
printf 'Checkout commit: %s\nToolkit:\n%s\n' "$commit" "$toolkit"
nextest_version=$(cargo nextest --version)
printf '%s\n' "$nextest_version"
inventory="$checkout/scripts/binary-jolt-cuda-inventory.py"
selected_tools=$(python3 "$inventory" sanitizer-tools "${NATIVE_SANITIZERS-memcheck racecheck initcheck synccheck}")
sanitizers=()
while IFS= read -r tool; do sanitizers+=("$tool"); done <<< "$selected_tools"
skipped_tools=()
for tool in memcheck racecheck initcheck synccheck; do
    [[ " ${sanitizers[*]} " == *" $tool "* ]] || skipped_tools+=("$tool")
done
digest_contract=$(python3 "$inventory" digest-contract "$BINARY_JOLT_DIGEST")
export BINARY_JOLT_DIGEST_CONTRACT="$digest_contract"
feature_set() { python3 -c 'import json,os,sys; print(json.loads(os.environ["BINARY_JOLT_DIGEST_CONTRACT"])["features"][sys.argv[1]])' "$1"; }
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
if [[ $mode == run ]]; then
    python3 "$inventory" sanitizer-scope "$sanitizer_scope" "$scope_base" > "$scratch/sanitizer-scope.json"
fi
python3 "$inventory" ci-coverage "$checkout/.github/workflows/binary-jolt-cuda.yml" > /dev/null
# Each package archive is extracted once, after its digest is final or verified. Listings and runs
# reuse the extracted binaries and nextest metadata instead of unpacking the archive again.
extract_archive() {
    local dir="$scratch/extracted-$1" start=$SECONDS
    mkdir "$dir"
    cargo nextest list --archive-file "$out/$1.tar.zst" --extract-to "$dir" --workspace-remap "$checkout" \
        --list-type binaries-only --message-format json > "$dir.json"
    python3 "$inventory" remap-libdirs "$dir/target/nextest/binaries-metadata.json"
    printf 'Extracted %s.tar.zst in %ss\n' "$1" "$((SECONDS - start))"
}
archive_reuse() {  # sets the caller's `reuse`; callers add --workspace-remap themselves
    local metadata="$scratch/extracted-$1/target/nextest"
    [[ -f $metadata/binaries-metadata.json ]] || fail "archive $1 was not extracted"
    reuse=(--cargo-metadata "$metadata/cargo-metadata.json" --binaries-metadata "$metadata/binaries-metadata.json"
        --target-dir-remap "$scratch/extracted-$1/target")
}
list_archive() {
    local -a reuse
    archive_reuse "$1"
    cargo nextest list "${reuse[@]}" --workspace-remap "$checkout" \
        --profile default --run-ignored "$3" --message-format json "${@:4}" > "$2"
}

if [[ $mode == build ]]; then
    [[ $out != "$checkout" && $out != "$checkout/"* ]] || fail 'archive output must be outside the checkout'
    mkdir -p "$out"
    for file in manifest.json cuda.tar.zst recursion.tar.zst prover.tar.zst pcs.tar.zst kernels.tar.zst trace.tar.zst opening-discovery.json cuda-discovery.json recursion-discovery.json pipeline-prover-discovery.json hosted-pipeline-prover-discovery.json pipeline-pcs-discovery.json pipeline-kernels-discovery.json pipeline-trace-discovery.json inventory-tests.log binary-jolt-cuda-smoke.sh; do
        [[ ! -e $out/$file ]] || fail "output already exists: $out/$file"
    done
    install -m 0755 "$checkout/scripts/binary-jolt-cuda-smoke.sh" "$out/binary-jolt-cuda-smoke.sh"
    export BINARY_JOLT_NVCC_CACHE=${BINARY_JOLT_NVCC_CACHE:-${CARGO_TARGET_DIR:-$checkout/target}/binary-jolt-nvcc-cache}
    rustc_version=$(rustc -vV)
    host=$(printf '%s\n' "$rustc_version" | sed -n 's/^host: //p')
    [[ -n $host ]] || fail 'cannot determine Rust host'
    cargo nextest archive --cargo-profile ci --locked --profile default --target "$host" -p binary-jolt-cuda --features "$(feature_set cuda)" --archive-file "$out/cuda.tar.zst"
    cargo nextest archive --cargo-profile ci --locked --profile default --target "$host" -p binary-jolt-recursion --lib --features "$(feature_set recursion)" --archive-file "$out/recursion.tar.zst"
    # The CPU prover archive serves the hosted pipeline-prover discoveries; no native suite runs it.
    cargo nextest archive --cargo-profile ci --locked --profile default --target "$host" -p binary-jolt-prover --features "$(feature_set prover)" --archive-file "$out/prover.tar.zst"
    cargo nextest archive --cargo-profile ci --locked --profile default --target "$host" -p binary-jolt-pcs --lib --features "$(feature_set pcs)" --archive-file "$out/pcs.tar.zst"
    cargo nextest archive --cargo-profile ci --locked --profile default --target "$host" -p binary-jolt-kernels --lib --features "$(feature_set kernels)" --archive-file "$out/kernels.tar.zst"
    cargo nextest archive --cargo-profile ci --locked --profile default --target "$host" -p binary-jolt-trace --lib --test programs --features "$(feature_set trace)" --archive-file "$out/trace.tar.zst"
    for archive in cuda recursion prover pcs kernels trace; do
        extract_archive "$archive"
    done
    for archive in prover pcs kernels trace; do
        selection=$(python3 "$inventory" selection "pipeline-$archive")
        list_archive "$archive" "$scratch/pipeline-$archive-list.json" default -E "$selection"
        python3 "$inventory" discover "$scratch/pipeline-$archive-list.json" "pipeline-$archive" > "$out/pipeline-$archive-discovery.json"
    done
    list_archive cuda "$scratch/cuda-list.json" only -E "$(python3 "$inventory" selection native-cuda)"
    python3 "$inventory" discover "$scratch/cuda-list.json" cuda > "$out/cuda-discovery.json"
    list_archive recursion "$scratch/recursion-list.json" only -E "$(python3 "$inventory" selection recursion)"
    python3 "$inventory" discover "$scratch/recursion-list.json" recursion > "$out/recursion-discovery.json"
    selection=$(python3 "$inventory" selection hosted-pipeline-prover)
    list_archive prover "$scratch/hosted-pipeline-prover-list.json" default -E "$selection"
    python3 "$inventory" discover "$scratch/hosted-pipeline-prover-list.json" hosted-pipeline-prover > "$out/hosted-pipeline-prover-discovery.json"
    mkdir "$scratch/opening"
    list_archive cuda "$scratch/opening/cuda-discovery.json" all
    python3 scripts/binary-jolt-opening-inventory.py --cuda "$scratch/opening/cuda-discovery.json" --output "$out/opening-discovery.json"
    python3 -m unittest scripts.tests.test_binary_jolt_cuda_inventory -v > "$out/inventory-tests.log" 2>&1
    check_checkout
    python3 - "$out" "$commit" "$toolkit" "$rustc_version" "$host" "$nextest_version" "$inventory" <<'PY'
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

out = Path(sys.argv[1])
spec = importlib.util.spec_from_file_location("inventory", sys.argv[7])
inventory = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inventory)
profiles = dict(test_archives="ci")
names = inventory.package_artifacts(profiles)
digests = {}
for name in names:
    digest = hashlib.sha256()
    with (out / name).open("rb") as archive:
        for chunk in iter(lambda: archive.read(1024 * 1024), b""):
            digest.update(chunk)
    digests[name] = digest.hexdigest()
flag_names = ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "CARGO_BUILD_RUSTFLAGS",
              "CARGO_TARGET_" + sys.argv[5].upper().replace("-", "_") + "_RUSTFLAGS")
contract = json.loads(os.environ["BINARY_JOLT_DIGEST_CONTRACT"])
manifest = dict(schema=7, digest=contract["digest"], transcript_version=contract["transcript_version"], format_epoch=contract["format_epoch"],
                commitment_digest=contract["commitment_digest"], protocol_identity=contract["protocol_identity"], commit=sys.argv[2], toolkit=sys.argv[3], rustc=sys.argv[4],
                target=sys.argv[5], nextest=sys.argv[6],
                profiles=profiles, locked=True,
                features=contract["features"],
                rustflags_environment={name: os.environ.get(name) for name in flag_names},
                artifacts=digests)
with (out / "manifest.json").open("x") as output:
    json.dump(manifest, output, indent=2)
    output.write("\n")
PY
    printf 'Native package ready: %s (commit %s)\n' "$out" "$commit"
    exit 0
fi

host=$(python3 - "$out" "$commit" "$inventory" <<'PY'
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys

out = Path(sys.argv[1])
manifest = json.loads((out / "manifest.json").read_text())
contract = json.loads(os.environ["BINARY_JOLT_DIGEST_CONTRACT"])
if type(manifest.get("format_epoch")) is not int or any(manifest.get(key) != contract[key] for key in ("digest", "format_epoch", "transcript_version", "commitment_digest", "protocol_identity")):
    sys.exit("manifest digest or protocol identity mismatch")
if manifest["schema"] != 7 or manifest["commit"] != sys.argv[2]:
    sys.exit("manifest schema or checkout commit mismatch")
if "release 13.4," not in manifest["toolkit"] or not manifest["rustc"] or not manifest["nextest"]:
    sys.exit("missing or incompatible build provenance")
if not re.fullmatch(r"[a-zA-Z0-9_-]+", manifest["target"]):
    sys.exit("invalid archive target")
spec = importlib.util.spec_from_file_location("inventory", sys.argv[3])
inventory = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inventory)
try:
    expected_names = inventory.package_artifacts(manifest["profiles"])
except ValueError as error:
    sys.exit(str(error))
if manifest["locked"] is not True or manifest["features"] != contract["features"] or not isinstance(manifest["rustflags_environment"], dict):
    sys.exit("invalid package build profile contract")
flag_names = {"RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "CARGO_BUILD_RUSTFLAGS",
              "CARGO_TARGET_" + manifest["target"].upper().replace("-", "_") + "_RUSTFLAGS"}
if set(manifest["rustflags_environment"]) != flag_names or any(
    value is not None and not isinstance(value, str)
    for value in manifest["rustflags_environment"].values()
):
    sys.exit("missing or invalid CPU/compiler flag provenance")
if set(manifest["artifacts"]) != set(expected_names):
    sys.exit("manifest must contain exactly the native archives and discovery records")
for name, expected in manifest["artifacts"].items():
    digest = hashlib.sha256()
    with (out / name).open("rb") as archive:
        for chunk in iter(lambda: archive.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        sys.exit(f"artifact digest mismatch: {name}")
print("Verified native package manifest:\n" + json.dumps(manifest, indent=2), file=sys.stderr)
print(manifest["target"])
PY
)
[[ $host == "$(uname -m)-"* && $host == *-linux-* ]] || fail 'archive target does not match this Linux host'
device=${NATIVE_GPU:-0}
nvidia-smi -i "$device" --query-gpu=uuid,name,driver_version,compute_cap --format=csv
capability=$(nvidia-smi -i "$device" --query-gpu=compute_cap --format=csv,noheader,nounits | tr -d ' \t\r')
case $capability in
    10.0) sass_arch=sm_100 ;;
    12.0|12.1) sass_arch=sm_120 ;;
    *) fail "selected device must be sm_100, sm_120, or sm_121 (got compute_cap ${capability:-unknown})" ;;
esac
export CUDA_VISIBLE_DEVICES
CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$device" --query-gpu=uuid --format=csv,noheader)
[[ $CUDA_VISIBLE_DEVICES == GPU-* && $CUDA_VISIBLE_DEVICES != *$'\n'* ]] || fail 'expected exactly one GPU'
compute-sanitizer --version

results="$out/results-$(date -u +%Y%m%dT%H%M%SZ)-$$"
mkdir "$results"
cp "$scratch/sanitizer-scope.json" "$results/sanitizer-scope.json"
python3 - "$results/manifest.json" "$commit" "$capability" "$sass_arch" "$CUDA_VISIBLE_DEVICES" <<'PYDEVICE'
import json
from pathlib import Path
import sys

Path(sys.argv[1]).write_text(json.dumps({
    "commit": sys.argv[2],
    "compute_cap": sys.argv[3],
    "sass_arch": sys.argv[4],
    "gpu_uuid": sys.argv[5],
}, indent=2) + "\n")
PYDEVICE
extract_archive cuda
extract_archive recursion
# Full archive discovery pins the slice-A delta before any proof or sanitizer runs.
mkdir "$results/opening"
list_archive cuda "$results/opening/cuda-discovery.json" all
python3 scripts/binary-jolt-opening-inventory.py --cuda "$results/opening/cuda-discovery.json" --output "$results/opening-discovery.json"
cmp "$results/opening-discovery.json" "$out/opening-discovery.json" || fail 'opening archive discovery differs from build inventory'
cat > "$scratch/runner" <<'RUNNER'
#!/usr/bin/env bash
set -euo pipefail
exec python3 "$NATIVE_INVENTORY" sanitized-test "$@"
RUNNER
chmod +x "$scratch/runner"
# Nextest accepts experimental wrapper scripts only from a repository config.
python3 - "$scratch" "$checkout" <<'PYCONFIG'
import importlib.util
import json
from pathlib import Path
import sys

scratch = Path(sys.argv[1])
base = (Path(sys.argv[2]) / ".config/nextest.toml").read_text()
spec = importlib.util.spec_from_file_location("inventory", Path(sys.argv[2]) / "scripts/binary-jolt-cuda-inventory.py")
inventory = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inventory)
exclusive = "test(/" + inventory.EXCLUSIVE_TEST + "/)"
# The cases that stay long under a sanitizer start first, so none of them starts last and sets the tool's tail.
long = " | ".join("test(=" + name + ")" for name in (
    "keccak_gkr::tests::cuda_gkr_matches_cpu_bounded_sanitizer",
    "keccak_gkr::tests::cuda_witness_openings_sanitizer",
    "backend::bitz::tests::device_m_bitz_session_matches_cpu_public_sanitizer",
    "backend::bitz::tests::device_m_bitz_session_matches_cpu_committed_sanitizer",
))
(scratch / "native.toml").write_text(
    base + '\n'
    '[[profile.default.overrides]]\nfilter = ' + json.dumps(exclusive) + '\n'
    'threads-required = "num-test-threads"\n'
)
(scratch / "nextest.toml").write_text(
    'experimental = ["wrapper-scripts"]\n'
    + base
    + '\n[test-groups.native-exclusive]\nmax-threads = 1\n'
    '[[profile.default.overrides]]\nfilter = ' + json.dumps(long) + '\npriority = 100\n'
    '[[profile.default.overrides]]\nfilter = ' + json.dumps(exclusive) + '\n'
    'test-group = "native-exclusive"\nthreads-required = "num-test-threads"\n'
    '[scripts.wrapper.sanitizer]\n'
    'command = ' + json.dumps([str(scratch / "runner")]) + '\n'
    'target-runner = "ignore"\n'
    '[[profile.default.scripts]]\n'
    'filter = "all()"\n'
    'run-wrapper = "sanitizer"\n'
)
PYCONFIG

# Whole-device cases have serial groups and a cross-tool exclusive device lock.
common=(--workspace-remap "$checkout" --no-tests=fail --retries 0)
failed_suites=()
run_checked() {
    local archive=$1 label=$2 config=$3 required=$4
    shift 4
    local threads=$NATIVE_TEST_THREADS
    [[ $config != "$scratch/nextest.toml" ]] || threads=$NATIVE_SANITIZER_THREADS
    local ignored=only
    list_archive "$archive" "$results/$label-list.json" "$ignored" --config-file "$config" "$@" || return 1
    python3 "$inventory" discover "$results/$label-list.json" "$required" > "$results/$label-discovery.json" || return 1
    if [[ $label == native-* ]]; then
        local inventory_name=$archive
        cmp "$results/$label-discovery.json" "$out/$inventory_name-discovery.json" || fail 'archive discovery differs from build inventory'
    fi
    local run_config="$scratch/$label-run.toml"
    cp "$config" "$run_config"
    python3 - "$run_config" "$results/$label.xml" <<'PYJUNIT'
import json
from pathlib import Path
import sys

with Path(sys.argv[1]).open("a") as config:
    config.write('\n[profile.default.junit]\npath = ' + json.dumps(sys.argv[2]) + '\n')
PYJUNIT
    if [[ $label != native-* ]]; then
        # Bound every sanitizer case with its tool's hang timeout. A hung case is recorded as a
        # timeout while --no-fail-fast still runs and records the rest of the selection.
        printf '\n[profile.default]\nslow-timeout = %s\n' "$(python3 "$inventory" slow-timeout "${label%%-*}")" >> "$run_config"
        export NATIVE_SANITIZER_LOG="$results/$label-wrapper.log"
    fi
    local status=0
    local -a reuse
    archive_reuse "$archive"
    cargo nextest run "${reuse[@]}" "${common[@]}" --no-fail-fast \
        --profile default --test-threads "$threads" --run-ignored "$ignored" --config-file "$run_config" "$@" || status=$?
    local evidence_status=0
    python3 "$inventory" executed "$results/$label-discovery.json" "$results/$label.xml" > "$results/$label-status.json" || evidence_status=$?
    local wrapper_status=0
    if [[ $label != native-* ]]; then
        python3 "$inventory" wrapped "$results/$label-discovery.json" "$NATIVE_SANITIZER_LOG" || wrapper_status=$?
    fi
    python3 - "$results/$label-status.json" "$status" "$wrapper_status" <<'PYSTATUS'
import json
from pathlib import Path
import sys

path = Path(sys.argv[1])
status = json.loads(path.read_text())
status["nextest_exit"] = int(sys.argv[2])
status["wrapper_exit"] = int(sys.argv[3])
if status.get("timed_out"):
    status["status"] = "timeout"
elif status["nextest_exit"] != 0 or status["wrapper_exit"] != 0:
    status["status"] = "failed"
path.write_text(json.dumps(status, indent=2) + "\n")
PYSTATUS
    cat "$results/$label-status.json"
    if [[ $status != 0 || $evidence_status != 0 || $wrapper_status != 0 ]]; then
        failed_suites+=("$label")
        printf 'ERROR: %s failed; evidence: %s\n' "$label" "$results" >&2
        return 1
    fi
}
run_checked cuda native-cuda "$scratch/native.toml" cuda -E "$(python3 "$inventory" selection native-cuda)" || fail "plain suite native-cuda failed; evidence: $results"
run_checked recursion native-recursion "$scratch/native.toml" recursion -E "$(python3 "$inventory" selection recursion)" || fail "plain suite native-recursion failed; evidence: $results"

cuda_cases=(
    # The register read-check and value-evaluation engines against the host driver.
    'binary(=binary_jolt_cuda) & test(=device::schedule::registers::tests::device::device_read_check_matches_the_host)'
    'binary(=binary_jolt_cuda) & test(=device::schedule::registers::tests::device::device_value_evaluation_matches_the_host)'
)
cuda_subset=''
for selection in "${cuda_cases[@]}"; do
    cuda_subset+="${cuda_subset:+ | }($selection)"
done
if [[ ${#failed_suites[@]} != 0 ]]; then
    printf 'Failed plain suites: %s\n' "${failed_suites[@]}" >&2
    fail "plain qualification failed before sanitizers; evidence: $results"
fi

# Each child owns its configs, JUnit files, wrapper log and process session.
{
    printf '#!/usr/bin/env bash\nset -euo pipefail\n'
    declare -p out checkout commit inventory scratch results common failed_suites NATIVE_TEST_THREADS cuda_subset
    declare -f fail archive_reuse list_archive run_checked
    cat <<'SANITIZER'
sanitizer=$1
printf '\nSanitizer: %s (commit %s)\n' "$sanitizer" "$commit"
export NATIVE_SANITIZER=$sanitizer
export NATIVE_INVENTORY=$inventory
export NATIVE_SANITIZER_LOCK="$scratch/device.lock"
export NATIVE_SANITIZER_LOG="$results/$sanitizer-wrapper.log"
sanitizer_mode="bounded-cuda-$sanitizer"
sanitizer_filter=$(python3 "$inventory" sanitizer-selection "$sanitizer_mode" "$cuda_subset")
run_checked cuda "$sanitizer-cuda" "$scratch/nextest.toml" "$sanitizer_mode" -E "$sanitizer_filter"
run_checked recursion "$sanitizer-recursion" "$scratch/nextest.toml" recursion -E "$(python3 "$inventory" selection recursion)"
SANITIZER
} > "$scratch/sanitizer-tool.sh"
NATIVE_SANITIZER_SCOPE_FILE="$results/sanitizer-scope.json" \
    python3 "$inventory" run-sanitizers "$scratch/sanitizer-tool.sh" "$results" "${sanitizers[@]}" || fail "native sanitizer gate failed; evidence: $results"
python3 "$checkout/scripts/cuda_inventory/sanitizer_timings.py" "$results" "${sanitizers[@]}" \
    || fail "invalid native sanitizer timings; evidence: $results"

check_checkout
if [[ ${#failed_suites[@]} != 0 ]]; then
    printf 'Failed native suites or instrumentation: %s\n' "${failed_suites[@]}" >&2
    fail "native CUDA gate failed; execution evidence: $results"
fi
printf '\nNative CUDA gate passed: %s; sanitizers: %s; skipped: %s; execution evidence: %s\n' "$commit" "${sanitizers[*]}" "${skipped_tools[*]:-none}" "$results"
