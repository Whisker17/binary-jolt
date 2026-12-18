#!/usr/bin/env bash
# Usage: prune_caches.sh PREFIX...
#
# Deletes every saved cache on this run's ref whose key starts with PREFIX, except the newest.
# A rust-cache key ends in a hash of the lockfiles, so each dependency change saves a new entry
# beside the old one, and the stale entries count against the repository's 10 GB quota until
# GitHub evicts them.
set -euo pipefail

for prefix in "$@"; do
  gh cache list --ref "$GITHUB_REF" --key "$prefix" --sort created_at --order desc --limit 100 \
    --json id,key --jq '.[1:][] | "\(.id) \(.key)"' |
    while read -r id key; do
      echo "Deleting $key"
      gh cache delete "$id"
    done
done
