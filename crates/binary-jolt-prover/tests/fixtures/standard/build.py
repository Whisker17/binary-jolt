"""Rebuild SDK guests with an RV64I-only compiler and sysroot."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[5]
OUT = Path(__file__).resolve().parent
FEATURES = "-m,-a,-c,-zmmul,-zca,-zaamo,-zalrsc,-f,-d,-zicsr"
GUESTS = {
    "fibonacci": (8192, 32768, None),
    "sha2-chain": (8192, 32768, None),
    "sha3-chain": (8192, 32768, None),
    "btreemap": (10000, 10000000, None),
    "collatz": (8192, 32768, "collatz_convergence_range"),
    "alloc": (8192, 32768, None),
    "memory-ops": (8192, 65536, "memory_ops"),
    "software-sha2-chain": (8192, 32768, None),
    "software-sha3-chain": (8192, 32768, None),
}
DEFAULT_GUESTS = tuple(name for name in GUESTS if not name.startswith("software-"))
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output-dir", type=Path, default=OUT)
parser.add_argument("guests", nargs="*", choices=tuple(GUESTS))
args = parser.parse_args()
TARGET = Path(os.environ["CARGO_TARGET_DIR"]).resolve()
output = args.output_dir.resolve()
output.mkdir(parents=True, exist_ok=True)
upstream = Path(subprocess.check_output(
    ["python3", "-B", str(ROOT / "scripts/locked_jolt.py")],
    cwd=ROOT, text=True,
).strip())

for name in args.guests or DEFAULT_GUESTS:
    stack, heap, function = GUESTS[name]
    if shutil.disk_usage(TARGET).free < 8 * 1024**3:
        raise SystemExit("fewer than 8 GiB free; refusing to build")
    package = f"{name}-guest"
    project = upstream if name in DEFAULT_GUESTS else ROOT
    env = os.environ.copy()
    env["CARGO_TARGET_DIR"] = str(TARGET)
    env.pop("JOLT_FUNC_NAME", None)
    env.pop("JOLT_BACKTRACE", None)
    env.pop("RUSTFLAGS", None)
    env.pop("CARGO_ENCODED_RUSTFLAGS", None)
    if function:
        env["JOLT_FUNC_NAME"] = function
    subprocess.run(
        ["cargo", "run", "--locked", "--manifest-path", str(upstream / "Cargo.toml"),
         "-p", "jolt", "--bin", "jolt", "--", "build",
         "-p", package, "--backtrace", "off", "--stack-size", str(stack),
         "--heap-size", str(heap), "--", "--release", "--offline", "--locked",
         "--features", "guest", "--target-dir", str(TARGET)],
        cwd=project, env=env, check=True,
    )
    profile = TARGET / "riscv64imac-unknown-none-elf/release"
    fingerprints = list((profile / ".fingerprint").glob(f"{package}-*/bin-{package}.json"))
    linker_flag = f"link-arg=-T{profile / 'zeroos' / package / 'linker.ld'}"
    candidates = [json.loads(path.read_text())["rustflags"] for path in fingerprints]
    candidates = [flags for flags in candidates
                  if linker_flag in flags and not any("target-feature" in flag for flag in flags)]
    if not candidates or any(flags != candidates[0] for flags in candidates):
        raise SystemExit(f"{name}: ambiguous normal CLI build flags")
    flags = candidates[0].copy()
    flags += ["-C", f"target-feature={FEATURES}"]
    if name == "software-sha2-chain":
        flags += ["--cfg", 'sha2_backend="soft"']
    env["CARGO_ENCODED_RUSTFLAGS"] = "\x1f".join(flags)
    env["RUSTC_BOOTSTRAP"] = "1"
    env["CARGO_UNSTABLE_TRIM_PATHS"] = "true"
    env["CARGO_PROFILE_RELEASE_TRIM_PATHS"] = "all"
    subprocess.run(
        ["cargo", "build", "--release", "--offline", "--locked", "-p", package,
         "--features", "guest", "--target", "riscv64imac-unknown-none-elf",
         "-Z", "build-std=core,alloc"], cwd=project, env=env, check=True,
    )
    elf = output / f"{name}.elf"
    subprocess.run(
        ["llvm-objcopy", "--remove-section=.comment", str(profile / package), str(elf)],
        check=True,
    )
    elf.chmod(0o644)
    if b"/Users/" in elf.read_bytes() or b"/home/" in elf.read_bytes():
        elf.unlink()
        raise SystemExit(f"{name}: untrimmed local path")
    if elf.stat().st_size >= 200 * 1024:
        elf.unlink()
        raise SystemExit(f"{name}: ELF exceeds fixture limit; use build-time input")
    print(f"{name}: {elf.stat().st_size} bytes", flush=True)
