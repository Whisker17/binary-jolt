#!/usr/bin/env bash
# Prepare an isolated upstream workspace for provider-owned Cargo targets.
set -euo pipefail
destination=${1:?usage: checkout-jolt.sh <destination>}
script_dir=$(cd "$(dirname "$0")" && pwd)
resolver="$script_dir/../locked_jolt.py"
if ! source=$(python3 "$resolver" 2>/dev/null); then
    cargo fetch --locked >&2
    source=$(python3 "$resolver")
fi
revision=$(git -C "$source" rev-parse HEAD)
git clone --quiet --shared --no-checkout -- "$source" "$destination"
git -C "$destination" checkout --quiet --detach "$revision"
