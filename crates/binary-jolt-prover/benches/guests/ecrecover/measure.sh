#!/usr/bin/env bash
set -euo pipefail

lock_command=${1:?"usage: measure.sh LOCK_COMMAND EXAMPLE_BINARY ARTIFACT_DIRECTORY"}
sample=${2:?"expected the prebuilt ecrecover_measure binary"}
artifacts=${3:?"expected the directory with both prebuilt guest ELFs"}
export RAYON_NUM_THREADS=4
export BENCHLOCK_NEED_GIB=${BENCHLOCK_NEED_GIB:-32}

for pair in {1..7}; do
    deadline=$((SECONDS + 600))
    while pgrep -x rustc >/dev/null && (( SECONDS < deadline )); do
        sleep 2
    done
    "$lock_command" --wait-quiet -- bash -euc '
        printf "pair=%s\n" "$1"
        shift
        for arm in software precompile; do
            case "$arm" in
                software) elf=rv64im ;;
                precompile) elf=xbigint ;;
            esac
            if pgrep -x rustc >/dev/null; then compiling=True; else compiling=False; fi
            printf "arm=%s compiling=%s load=%s\n" "$arm" "$compiling" "$(sysctl -n vm.loadavg)"
            "$1" prove "$arm" "$2/ecrecover-$elf.elf"
        done
    ' ecrecover-pair "$pair" "$sample" "$artifacts"
done
