#!/usr/bin/env bash
# Print packages selected from the locked Binary Jolt graph, one per line.
set -euo pipefail
python3 "$(dirname "$0")/modular_test_inventory.py" packages "$@"
