#!/usr/bin/env python3
"""Build Jolt's ECDSA guests for Binary Jolt, with Xbigint shims for Jolt's inline crates."""

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import struct
import subprocess
import sys
from typing import Optional

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
JOLT = "708e6a0519e372065b0f504e31c85fb7fe5b5bba"
NULLSTAR = "c59748f7ee489a53310342262fda3e296020a484"
FIXTURES = "tests/fixtures/jolt-guests"
TARGET = "riscv64imac-unknown-none-elf"
RV64IM = ["-C", "target-feature=+m,-a,-c,-zca,-zaamo,-zalrsc,-f,-d,-zicsr"]
ADVICE = ("trusted_advice.bin", "untrusted_advice.bin")
# Marks a folder this script created, so a rerun may replace it.
OWNER = ".ecdsa-guest-build"
SHIM_MANIFEST = """[package]
name = "jolt-inlines-{curve}"
version = "0.1.0"
edition = "2021"
publish = false

[features]
# Jolt's host crates enable this feature; the shim has no host part.
host = []

[dependencies]
binary-jolt-secp256k1 = {{ path = {path}, features = ["xbigint"] }}
jolt-platform.workspace = true
"""


@dataclass(frozen=True)
class Guest:
    example: str
    function: str
    # Nullstar's fixture directory. A batch guest has none: it is built from
    # Jolt's unmodified example for Nullstar too, with this fixture's memory.
    fixture: str
    batch: bool = False
    # Binary Jolt's stack in bytes, when the fixture's is too small for
    # `binary_jolt_secp256k1::verify`. Nullstar keeps the fixture's.
    stack_size: Optional[int] = None


GUESTS = {
    "ecdsa-secp256k1": Guest("secp256k1-ecdsa-verify", "secp256k1_ecdsa_verify",
                             "secp256k1-ecdsa-verify", stack_size=16384),
    "ecdsa-p256": Guest("p256-ecdsa-verify", "p256_ecdsa_verify", "p256-ecdsa-verify"),
    "ecdsa-secp256k1-batch": Guest("secp256k1-ecdsa-verify", "verify_batch",
                                   "secp256k1-ecdsa-verify", batch=True, stack_size=16384),
}


def output(*args, **kwargs):
    return subprocess.check_output(args, text=True, **kwargs).strip()


def git_show(repo, revision, path):
    return subprocess.check_output(["git", "-C", repo, "show", f"{revision}:{path}"])


def source_revision():
    """The Binary Jolt commit, or `BINARY_JOLT_REVISION` for a tree without Git data."""
    result = subprocess.run(["git", "-C", ROOT, "describe", "--always", "--dirty", "--abbrev=40"],
                            capture_output=True, text=True, check=False)
    if result.returncode == 0:
        return result.stdout.strip()
    return os.environ.get("BINARY_JOLT_REVISION")


def fresh(path):
    """An empty folder at `path`, replacing only a folder this script created."""
    if path.exists() or path.is_symlink():
        if not (path / OWNER).is_file():
            raise SystemExit(f"{path} exists and this script did not create it")
        shutil.rmtree(path)
    path.mkdir(parents=True)
    (path / OWNER).write_text("Created by scripts/perf/ecdsa_guest/build.py.\n")
    return path


def overlaps(a, b):
    return a == b or a in b.parents or b in a.parents


def extract(jolt, tree):
    archive = subprocess.check_output(["git", "-C", jolt, "archive", JOLT])
    subprocess.run(["tar", "-xf", "-"], cwd=fresh(tree), input=archive, check=True)
    return tree


def shim_tree(jolt, build):
    """The Jolt commit with its two ECDSA inline crates replaced by the shims."""
    tree = extract(jolt, build / "jolt-shim")
    path = json.dumps(str(ROOT / "crates/binary-jolt-secp256k1"))
    for curve in ("p256", "secp256k1"):
        crate = tree / "jolt-inlines" / curve
        shutil.rmtree(crate)
        (crate / "src").mkdir(parents=True)
        (crate / "Cargo.toml").write_text(SHIM_MANIFEST.format(curve=curve, path=path))
        shutil.copyfile(HERE / "shims" / f"{curve}.rs", crate / "src/lib.rs")
    return tree


def build_cli(jolt, env):
    """The CLI of the pinned commit, built from the unmodified checkout."""
    subprocess.run(["cargo", "build", "--locked", "-p", "jolt", "--bin", "jolt"],
                   cwd=jolt, env=env, check=True)
    # Cargo resolves a relative target folder against its working folder.
    return jolt / env.get("CARGO_TARGET_DIR", "target") / "debug/jolt"


def features(guest):
    return "guest,batch-bench" if guest.batch else "guest"


def zeroos_build(cli, tree, guest, memory, target_dir, env):
    """Run the CLI as Jolt's host SDK does; return the RV64IMAC ELF and its ZeroOS flags."""
    package = f"{guest.example}-guest"
    profile = target_dir / TARGET / "release"
    # A build with other memory sizes leaves fingerprints with other ZeroOS flags.
    for stale in (profile / ".fingerprint").glob(f"{package}-*"):
        shutil.rmtree(stale)
    subprocess.run([cli, "build", "-p", package, "--backtrace", "off",
                    "--stack-size", str(memory["stack_size"]),
                    "--heap-size", str(memory["heap_size"]),
                    "--", "--release", "--target-dir", target_dir, "--features", features(guest)],
                   cwd=tree, env=env, check=True)
    linker = f"link-arg=-T{profile / 'zeroos' / package / 'linker.ld'}"
    fingerprints = (profile / ".fingerprint").glob(f"{package}-*/bin-{package}.json")
    candidates = {tuple(json.loads(p.read_text())["rustflags"]) for p in fingerprints}
    normal = [flags for flags in candidates
              if linker in flags and not any("target-feature" in flag for flag in flags)]
    if len(normal) != 1:
        raise ValueError(f"Expected one set of ZeroOS flags, found {normal}")
    if "-Cpasses=lower-atomic" not in normal[0]:
        raise ValueError("Expected the pinned Jolt CLI to lower guest atomics")
    return (profile / package).read_bytes(), package, list(normal[0])


def link(tree, guest, package, flags, target_dir, env):
    """Rebuild the guest, core and alloc for RV64IM with the ZeroOS flags."""
    env = dict(env, CARGO_ENCODED_RUSTFLAGS="\x1f".join(flags), RUSTC_BOOTSTRAP="1",
               CARGO_UNSTABLE_TRIM_PATHS="true", CARGO_PROFILE_RELEASE_TRIM_PATHS="all")
    command = ["cargo", "build", "--release", "-p", package, "--features", features(guest),
               "--target", TARGET, "--target-dir", str(target_dir), "-Z", "build-std=core,alloc"]
    subprocess.run(command, cwd=tree, env=env, check=True)
    data = (target_dir / TARGET / "release" / package).read_bytes()
    if data[:6] != b"\x7fELF\x02\x01" or struct.unpack_from("<H", data, 18)[0] != 243:
        raise ValueError(f"{package} is not a little-endian RISC-V ELF64")
    if struct.unpack_from("<I", data, 48)[0] & 1:
        raise ValueError(f"{package} sets the RVC flag")
    return data, command


def layout_helper(build, env):
    """Compile layout.rs against the Binary Jolt crates that preprocess a guest."""
    host = dict(env, CARGO_TARGET_DIR=str(build / "host"))
    flags = ["-C", "target-feature=+avx2,+pclmulqdq"] if platform.machine() == "x86_64" else []
    host["RUSTFLAGS"] = " ".join(flags)
    # The trace crate brings the ELF loader and verifier, and the planner brings serde_json.
    messages = output("cargo", "build", "--locked", "--release", "--lib",
                      "-p", "binary-jolt-trace", "-p", "binary-jolt-planner",
                      "--message-format=json-render-diagnostics", cwd=ROOT, env=host)
    libraries = {}
    for line in messages.splitlines():
        artifact = json.loads(line)
        for path in artifact.get("filenames", []):
            if path.endswith(".rlib"):
                libraries[artifact["target"]["name"]] = Path(path)
    helper = build / "ecdsa-layout"
    deps = libraries["binary_jolt_isa"].parent
    args = ["rustc", "--edition=2021", HERE / "layout.rs", "-o", helper,
            "-L", f"dependency={deps}", *flags]
    for name in ("binary_jolt_arith", "binary_jolt_trace", "binary_jolt_verifier",
                 "binary_jolt_isa", "common", "object", "serde_json"):
        args.extend(["--extern", f"{name}={libraries[name]}"])
    subprocess.run(args, cwd=ROOT, env=host, check=True)
    return helper


def relink(tree, guest, package, flags, target_dir, env, helper, program):
    """Link twice: the second link starts the stack where committed mode puts it.

    In committed mode the prover pads the program image to a power of two words and
    places its stack above that, while ZeroOS starts the stack right after `.bss`. A
    guest whose stack or heap crosses the padded end then writes into the prover's
    stack canary. Both links name one script, so the guest compiles once.
    """
    original = target_dir / TARGET / "release" / "zeroos" / package / "linker.ld"
    script = original.read_text()
    marker = "__stack_bottom = .;"
    if script.count(marker) != 1:
        raise ValueError(f"Expected one stack placement in {original}")
    linker = original.with_name("ecdsa-layout.ld")
    linker.write_text(script)
    flags = list(flags)
    flags[flags.index(f"link-arg=-T{original}")] = f"link-arg=-T{linker}"
    elf = target_dir / TARGET / "release" / package
    link(tree, guest, package, flags, target_dir, env)
    first = json.loads(output(helper, elf, input=program.decode()))
    end = first["padded_stack_end"]
    linker.write_text(script.replace(marker, f". = MAX(., {end:#x});\n    {marker}"))
    for source in (tree / "examples" / guest.example / "guest").rglob("*.rs"):
        source.touch()
    data, command = link(tree, guest, package, flags, target_dir, env)
    final = json.loads(output(helper, elf, input=program.decode()))
    for key in ("first_word", "last_word", "padded_stack_end"):
        if final[key] != first[key]:
            raise ValueError(f"{package}: {key} moved from {first[key]:#x} to {final[key]:#x}")
    for symbol, expected in (("stack_bottom", end), ("stack_top", final["host_stack_top"]),
                             ("heap_start", final["host_stack_top"]),
                             ("heap_end", final["host_heap_end"])):
        if final[symbol] != expected:
            raise ValueError(f"{package}: __{symbol}={final[symbol]:#x}, expected {expected:#x}")
    return data, command, flags, final


def batch_count(text):
    count = int(text)
    if not 1 <= count <= 2**32 - 1:
        raise argparse.ArgumentTypeError("the guest takes a u32 count of at least 1")
    return count


def varint(value):
    """Postcard's unsigned LEB128 encoding of an integer argument."""
    out = bytearray()
    while True:
        byte, value = value & 0x7F, value >> 7
        out.append(byte | (0x80 if value else 0))
        if not value:
            return bytes(out)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def write(dest, files):
    for name, data in files.items():
        (dest / name).parent.mkdir(parents=True, exist_ok=True)
        (dest / name).write_bytes(data)
    return {name: sha256(data) for name, data in files.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jolt", type=Path, required=True,
                        help=f"clean Jolt checkout at {JOLT[:8]}")
    parser.add_argument("--nullstar", type=Path, required=True,
                        help=f"Nullstar repository containing {NULLSTAR[:7]}")
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--guest", action="append", choices=GUESTS)
    parser.add_argument("--batch-count", type=batch_count, action="append",
                        help="signature count of a batch input (default 1 and 16)")
    args = parser.parse_args()
    jolt = args.jolt.resolve()
    build = args.build_dir.resolve()
    out = args.out.resolve()
    nullstar_repo = args.nullstar.resolve()
    for folder in (build, out):
        # Build output may live inside this repository, but not around it.
        if any(overlaps(folder, tree) for tree in (jolt, nullstar_repo)) or (
                folder == ROOT or folder in ROOT.parents):
            raise SystemExit(f"{folder} overlaps a source tree")
    if output("git", "-C", jolt, "rev-parse", "HEAD") != JOLT:
        raise ValueError(f"{jolt} is not at Jolt {JOLT}")
    if output("git", "-C", jolt, "status", "--porcelain", "--untracked-files=no"):
        raise ValueError(f"{jolt} has local changes")

    env = dict(os.environ, RUSTUP_TOOLCHAIN="1.99.1")
    for key in ("JOLT_BACKTRACE", "RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "RUSTC_BOOTSTRAP"):
        env.pop(key, None)
    cli = build_cli(jolt, env)
    helper = layout_helper(build, env)
    shims = shim_tree(jolt, build)
    names = args.guest or list(GUESTS)
    original = extract(jolt, build / "jolt") if any(GUESTS[n].batch for n in names) else None
    rustc = output("rustc", "--version", env=env)

    for name in names:
        guest = GUESTS[name]
        fixture = f"{FIXTURES}/{guest.fixture}"
        program = git_show(args.nullstar, NULLSTAR, f"{fixture}/program.json")
        memory = json.loads(program)["mem_conf"]
        bj_program = program
        if guest.stack_size is not None:
            config = json.loads(program)
            config["mem_conf"]["stack_size"] = guest.stack_size
            bj_program = (json.dumps(config, indent=2) + "\n").encode()
        guest_env = dict(env, JOLT_FUNC_NAME=guest.function)
        target_dir = build / "target" / name
        _, package, flags = zeroos_build(cli, shims, guest, json.loads(bj_program)["mem_conf"],
                                         target_dir, guest_env)
        elf, command, flags, layout = relink(shims, guest, package, flags + RV64IM, target_dir,
                                             guest_env, helper, bj_program)

        signature = git_show(args.nullstar, NULLSTAR, f"{fixture}/fixture/input.bin")
        if guest.batch:
            nullstar_elf, _, _ = zeroos_build(cli, original, guest, memory,
                                              build / "target" / f"{name}-jolt", guest_env)
            inputs = {}
            for count in args.batch_count or [1, 16]:
                inputs[f"n{count}/input.bin"] = varint(count) + signature
                inputs |= {f"n{count}/{file}": b"" for file in ADVICE}
            nullstar = {"program.elf": nullstar_elf, "program.json": program}
        else:
            inputs = {"fixture/input.bin": signature, **{f"fixture/{f}": b"" for f in ADVICE}}
            nullstar_elf = git_show(args.nullstar, NULLSTAR, f"{fixture}/program.elf")
            nullstar = {"program.elf": nullstar_elf, "program.json": program, **inputs}

        dest = fresh(out / name)
        # Each guest function returns `()`, which postcard writes as no bytes.
        files = {"program.elf": elf, "program.json": bj_program, "expected.bin": b"", **inputs}
        record = {
            "guest": name,
            "jolt_commit": JOLT,
            "jolt_example": f"examples/{guest.example}/guest",
            "jolt_function": guest.function,
            "features": features(guest),
            "nullstar_commit": NULLSTAR,
            "nullstar_fixture": fixture,
            "nullstar_elf": ("built from the unmodified Jolt example" if guest.batch
                             else "the fixture's program.elf"),
            "binary_jolt_revision": source_revision(),
            "rustc": rustc,
            "stack_size": json.loads(bj_program)["mem_conf"]["stack_size"],
            "build_command": [Path(sys.argv[0]).name, *sys.argv[1:]],
            "link_command": [f"JOLT_FUNC_NAME={guest.function}", *command],
            "rustflags": flags,
            "layout": layout,
            "sha256": write(dest, files),
            "nullstar_sha256": write(dest / "nullstar", nullstar),
        }
        (dest / "build.json").write_text(json.dumps(record, indent=2) + "\n")
        print(f"{name}: {dest / 'program.elf'} {record['sha256']['program.elf']}")


if __name__ == "__main__":
    main()
