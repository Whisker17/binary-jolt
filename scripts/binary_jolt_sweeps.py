"""Exchange exact planner inputs and results with the Rust fixture generators."""

import json
import os
import platform
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def sweep(name):
    if os.environ.get("BINARY_JOLT_SWEEP_STDIN") == name:
        return json.load(sys.stdin)
    target = Path(os.environ.get("CARGO_TARGET_DIR") or ROOT / "target").resolve()
    command = ["cargo", "run", "--locked", "--quiet", "--profile", "ci",
               "-p", "binary-jolt-planner", "--features", "test-utils",
               "--bin", "regen_sweeps", "--", name]
    env = dict(os.environ, CARGO_TARGET_DIR=str(target / "scratch/binary-jolt-cpu/target"))
    if platform.machine().lower() in ("x86_64", "amd64"):
        flags = env.get("RUSTFLAGS", "-D warnings")
        features = "-C target-feature=+avx2,+pclmulqdq"
        if features not in flags:
            env["RUSTFLAGS"] = f"{flags} {features}".strip()
    result = subprocess.run(command, cwd=ROOT, stdout=subprocess.PIPE, check=True, env=env)
    return json.loads(result.stdout)


if __name__ == "__main__":
    if sys.argv[1] == "bitz":
        import binary_jolt_bitz_planner_vectors as generator
    else:
        import binary_jolt_transcript_policy as generator
    print(json.dumps(generator.sweep_inputs(), separators=(",", ":")))
