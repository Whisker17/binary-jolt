#!/usr/bin/env bash
# The locked Jolt resolver needs tomllib. On macOS the system python3 can
# precede a newer installation on PATH.
set -eu
while IFS= read -r python <&3; do
  if "$python" -c 'import sys; sys.exit(sys.version_info < (3, 11))'; then
    exec "$python" "$@"
  fi
done 3< <(type -ap python3)
echo 'The QED tools require Python 3.11 or newer on PATH.' >&2
exit 1
