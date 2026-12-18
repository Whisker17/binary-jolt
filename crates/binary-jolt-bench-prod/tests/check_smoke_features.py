"""Check Cargo's compiler-artifact JSON from the default real_programs build."""

import json
import sys
from pathlib import Path


def main(build_log):
    crates = set()
    for line in build_log:
        if not line.startswith("{"):
            continue
        artifact = json.loads(line)
        if artifact["reason"] != "compiler-artifact":
            continue
        package = Path(artifact["manifest_path"]).parent.name
        if not (package.startswith("binary-jolt-") or package == "tracer"):
            continue
        crates.add(package)
        if "test-utils" in artifact["features"]:
            raise SystemExit(f"default smoke resolves {package}/test-utils")
    required = {"binary-jolt-bench-prod", "binary-jolt-prover", "tracer"}
    if missing := required - crates:
        raise SystemExit(f"missing build artifacts for {', '.join(sorted(missing))}")
    print(f"default smoke: no test-utils across {len(crates)} binary-jolt and tracer crates")


if __name__ == "__main__":
    with open(sys.argv[1]) as build_log:
        main(build_log)
