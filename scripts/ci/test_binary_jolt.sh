#!/usr/bin/env bash
set -euo pipefail
metadata=$(cargo metadata --format-version=1 --no-deps --locked)
package_rows=$(python3 -c '
import json
import sys

metadata = json.load(sys.stdin)
members = set(metadata["workspace_members"])
packages = []
for package in metadata["packages"]:
    name = package["name"]
    if package["id"] in members and name.startswith("binary-jolt-"):
        features = sorted({"arch", "test-codecs", "test-utils"} & package["features"].keys())
        packages.append(name + "\t" + ",".join(features))
if not packages:
    sys.exit("no local Binary Jolt consumer packages in Cargo metadata")
print(*sorted(packages), sep="\n")
' <<< "$metadata")
pkgs=$(cut -f1 <<< "$package_rows" | tr '\n' ' ')
echo "Found crates: $pkgs"

features_of() {
  awk -F '\t' -v name="$1" '$1 == name { print $2 }' <<< "$package_rows"
}

case "$LANE" in
  pcs-portable)
    cargo nextest run -p binary-jolt-pcs --features test-utils --no-tests=pass
    ;;
  transcript-portable)
    cargo nextest run -p binary-jolt-transcript --features test-utils --cargo-quiet
    ;;
  transcript-optional-backends)
    cargo nextest run -p binary-jolt-transcript --cargo-quiet --features arch,keccak-precompile,test-codecs,test-utils \
      --features jolt-transcript/blake2-inline,jolt-transcript/prover-coins,jolt-transcript/solinas,jolt-transcript/transcript-poseidon
    ;;
  transcript-sha3)
    cargo nextest run -p binary-jolt-transcript --cargo-quiet --features test-codecs,test-utils \
      --features jolt-transcript/solinas,jolt-transcript/transcript-blake2b,jolt-transcript/transcript-poseidon
    ;;
  transcript-sequential)
    cargo nextest run -p binary-jolt-transcript --cargo-quiet --features prover-grinding,test-codecs,jolt-transcript/solinas
    ;;
  kernels)
    features=$(features_of binary-jolt-kernels)
    cargo nextest run -p binary-jolt-kernels ${features:+--features "$features"}
    # nextest skips doctests; the round engine's compile_fail examples pin
    # its call-authority and member-identity boundaries.
    cargo test --doc -p binary-jolt-kernels ${features:+--features "$features"}
    ;;
  others-arith|others-pcs|others-rest)
    for pkg in $pkgs; do
      case "$pkg" in binary-jolt-prover | binary-jolt-kernels | binary-jolt-cuda) continue ;; esac
      args=(nextest run -p "$pkg")
      # Each crate belongs to exactly one lane; others-rest takes every
      # crate the other two do not name, so a new crate is still tested.
      case "$LANE:$pkg" in
        others-rest:binary-jolt-bench-prod) args+=(--no-tests=pass) ;;
        # The shared guest memory layout has no unit tests.
        others-rest:binary-jolt-census-layout) args+=(--no-tests=pass) ;;
        # Probe kernels only; the package has no test targets.
        others-rest:binary-jolt-cuda-test-probes) continue ;;
        others-arith:binary-jolt-arith | others-pcs:binary-jolt-pcs) ;;
        others-rest:binary-jolt-arith | others-rest:binary-jolt-pcs) continue ;;
        others-rest:*) ;;
        *) continue ;;
      esac
      features=$(features_of "$pkg")
      if [ -n "$features" ]; then
        args+=(--features "$features")
      fi
      # About 5 minutes of this lane. Pushes, the nightly run and pull
      # requests that can reach it (see scripts/ci/skip_scope.py) run it.
      if [ "$pkg" = binary-jolt-arith ] && [ "$CENSUS_CHANGED" = false ]; then
        args+=(-E 'not test(=matches_reference_on_census_dense_and_price_variations)')
      fi
      cargo "${args[@]}"
    done
    if [ "$LANE" = others-rest ]; then
      # nextest skips doctests; the runtime field's compile_fail examples
      # pin that residues of different proof primes cannot mix.
      cargo test --doc -p binary-jolt-integer
      # The verifier's compile_fail examples pin the admitted-input pairing API.
      cargo test --doc -p binary-jolt-verifier
    fi
    ;;
  *)
    echo "Unknown Binary Jolt test lane: $LANE" >&2
    exit 1
    ;;
esac
