#!/usr/bin/env python3
"""Build Jolt's example guests for the evaluation's comparisons with Nullstar.

`build` compiles each variant from Jolt's examples at the commit Nullstar's
fixtures use. `fixture` writes the input and the expected output of one count.
"""

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
JOLT = "708e6a0519e372065b0f504e31c85fb7fe5b5bba"
NULLSTAR = "c59748f7ee489a53310342262fda3e296020a484"
TARGET = "riscv64imac-unknown-none-elf"
IO = 4096
OWNER = ".eval-guests-build"
PLATFORM = re.compile(r'name = "jolt-platform"\nversion = "[^"]+"\n'
                      r'source = "git\+https://github\.com/a16z/jolt\?[^#"]*#([0-9a-f]{40})"')
PLATFORM_FILES = ("keccak.rs", "keccak/hash.rs")
COMMAND = ("python3 -B scripts/perf/eval_guests/build.py build --jolt <jolt-repo> "
           "--build-dir <build-dir> --out <out> --variant {name}")
ISA = {
    "rv64imac": [],
    "rv64im": ["-C", "target-feature=+m,-a,-c,-zca,-zaamo,-zalrsc,-f,-d,-zicsr"],
    "rv64i": ["-C", "target-feature=-m,-a,-c,-zmmul,-zca,-zaamo,-zalrsc,-f,-d,-zicsr"],
}


@dataclass(frozen=True)
class Variant:
    example: str
    function: str
    isa: str
    kind: str
    description: str
    patched: bool = True
    xkeccak: bool = False
    new_dependency: bool = False
    stack: int = 4096
    heap: int = 32768


VARIANTS = {
    "sha3-chain": Variant("sha3-chain", "sha3_chain", "rv64imac", "keccak256",
                          "Unchanged example (Jolt's Keccak-256 inline); equals Nullstar's fixture",
                          patched=False),
    "sha3-chain-xkeccak": Variant("sha3-chain", "sha3_chain", "rv64im", "keccak256",
                                  "Keccak-256 through Binary Jolt's Xkeccak sponge", xkeccak=True),
    "fibonacci-u64": Variant("fibonacci", "fib", "rv64i", "fibonacci",
                             "64-bit wrapping addition, without the cycle-tracking markers"),
    "software-sha3-chain-rv64im": Variant("sha3-chain", "sha3_chain", "rv64im", "keccak256",
                                          "RustCrypto sha3 0.12.0 Keccak256",
                                          new_dependency=True),
    "btreemap-rv64im": Variant("btreemap", "btreemap", "rv64im", "btreemap",
                               "Unchanged example", patched=False, stack=10000, heap=10_000_000),
}
CALLS = {
    "keccak256": "sha3_chain({start}, {count})",
    "fibonacci": "fib({count})",
    "btreemap": "btreemap({count})",
}


def output(*args, **kwargs):
    return subprocess.check_output(args, text=True, **kwargs).strip()


def touch_tree(path):
    # git archive stamps files with the commit time. Restored sources would
    # otherwise look older than the previous variant's build outputs.
    for file in path.rglob("*"):
        if file.is_file():
            os.utime(file)


def packages(lock):
    names = [line for line in lock.splitlines() if line.startswith(("name = ", 'version = "'))]
    return sorted(zip(names[::2], names[1::2]))


def normal_flags(profile, package):
    linker = f"link-arg=-T{profile / 'zeroos' / package / 'linker.ld'}"
    fingerprints = (profile / ".fingerprint").glob(f"{package}-*/bin-{package}.json")
    # The shared target directory keeps fingerprints of earlier builds: take the newest.
    candidates = sorted(((p.stat().st_mtime, json.loads(p.read_text())["rustflags"])
                         for p in fingerprints), reverse=True)
    normal = [flags for _, flags in candidates
              if linker in flags and not any("target-feature" in flag for flag in flags)]
    if not normal or 'zeroos_backtrace="off"' not in normal[0]:
        raise ValueError(f"{package}: no ZeroOS flags from a `--backtrace off` build")
    return normal[0]


def platform_revision():
    revisions = PLATFORM.findall((ROOT / "Cargo.lock").read_text())
    if len(revisions) != 1:
        raise ValueError("Binary Jolt's Cargo.lock must pin one jolt-platform revision")
    return revisions[0]


def build_variant(name, project, archive, platform_files, cli, target, env):
    variant = VARIANTS[name]
    example = project / "examples" / variant.example
    # Restore every example a variant patches, so no earlier patch stays in the workspace.
    examples = sorted({f"examples/{v.example}" for v in VARIANTS.values()})
    for path in examples:
        shutil.rmtree(project / path)
    subprocess.run(["tar", "-xf", "-", *examples, "Cargo.lock"],
                   cwd=project, input=archive, check=True)
    if variant.patched:
        subprocess.run(["patch", "-p1", "-F", "0", "-i", HERE / f"{name}.diff"],
                       cwd=project, check=True)
    if variant.xkeccak:
        for file, data in platform_files.items():
            dest = example / "guest/src" / file
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
    touch_tree(example)

    package = f"{variant.example}-guest"
    lock = (project / "Cargo.lock").read_text()
    resolve = ["--offline"] if variant.new_dependency else ["--locked"]
    env = dict(env, JOLT_FUNC_NAME=variant.function)
    # Jolt's host passes `--backtrace off` unless a test asks for backtraces.
    subprocess.run([cli, "build", "-p", package, "--backtrace", "off",
                    "--stack-size", str(variant.stack), "--heap-size", str(variant.heap),
                    "--", "--release", *resolve,
                    "--features", "guest"], cwd=project, env=env, check=True)
    if packages((project / "Cargo.lock").read_text()) != packages(lock):
        raise ValueError(f"{name}: the build changed the packages in Jolt's Cargo.lock")

    profile = target / TARGET / "release"
    flags = normal_flags(profile, package)
    if variant.isa != "rv64imac":
        if "-Cpasses=lower-atomic" not in flags:
            raise ValueError("expected the Jolt CLI to lower guest atomics")
        flags += ISA[variant.isa]
        rebuild = dict(env, CARGO_ENCODED_RUSTFLAGS="\x1f".join(flags), RUSTC_BOOTSTRAP="1",
                       CARGO_UNSTABLE_TRIM_PATHS="true", CARGO_PROFILE_RELEASE_TRIM_PATHS="all")
        subprocess.run(["cargo", "build", "--release", *resolve, "-p", package,
                        "--features", "guest", "--target", TARGET,
                        "-Z", "build-std=core,alloc"], cwd=project, env=rebuild, check=True)
    return profile / package, flags


def check_elf(data, variant):
    if data[:6] != b"\x7fELF\x02\x01" or struct.unpack_from("<H", data, 18)[0] != 243:
        raise ValueError("not a little-endian RISC-V ELF64")
    e_flags, = struct.unpack_from("<I", data, 48)
    if variant.isa != "rv64imac" and e_flags & 1:
        raise ValueError("the RVC flag is set")
    return e_flags


def segments(data):
    phoff, = struct.unpack_from("<Q", data, 32)
    size, count = struct.unpack_from("<HH", data, 54)
    loads = []
    for header in range(phoff, phoff + size * count, size):
        kind, _, offset, vaddr, _, filesz = struct.unpack_from("<IIQQQQ", data, header)
        if kind == 1:
            loads.append((vaddr, data[offset:offset + filesz]))
    return loads


def save(name, elf, flags, out, rustc, shipped, platform):
    variant = VARIANTS[name]
    data = elf.read_bytes()
    e_flags = check_elf(data, variant)
    digest = hashlib.sha256(data).hexdigest()
    dest = out / name
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "program.elf").write_bytes(data)
    conf = dict(heap_size=variant.heap, max_input_size=IO, max_output_size=IO,
                max_trusted_advice_size=IO, max_untrusted_advice_size=IO,
                stack_size=variant.stack)
    program = {
        "j4h": {"args": CALLS[variant.kind].format(start="[5; 32]", count="N"), "entry": name,
                "source": f"jolt examples at {JOLT[:8]}, binary-jolt scripts/perf/eval_guests"},
        "mem_conf": conf,
    }
    (dest / "program.json").write_text(json.dumps(program, indent=2) + "\n")
    record = dict(variant=name, sha256=digest, description=variant.description,
                  example=f"examples/{variant.example}", function=variant.function,
                  isa=variant.isa, kind=variant.kind, jolt_commit=JOLT, rustc=rustc,
                  rustflags=flags, e_flags=e_flags, command=COMMAND.format(name=name))
    if variant.xkeccak:
        record.update(platform_commit=platform,
                      platform_files=[f"jolt-platform/src/{file}" for file in PLATFORM_FILES])
    if name == "sha3-chain" and shipped:
        record.update(nullstar_fixture_sha256=hashlib.sha256(shipped).hexdigest(),
                      matches_nullstar=data == shipped,
                      loadable_segments_match_nullstar=segments(data) == segments(shipped))
    (dest / "build.json").write_text(json.dumps(record, indent=2) + "\n")
    print(name, digest, flush=True)


def build(args):
    build_dir = args.build_dir.resolve()
    build_dir.mkdir(parents=True, exist_ok=True)
    target = build_dir / "target"
    names = args.variant or list(VARIANTS)
    archive = subprocess.check_output(["git", "-C", args.jolt, "archive", JOLT])
    platform, platform_files = None, {}
    if any(VARIANTS[name].xkeccak for name in names):
        platform = platform_revision()
        platform_files = {file: subprocess.check_output(
            ["git", "-C", args.jolt, "show", f"{platform}:jolt-platform/src/{file}"])
            for file in PLATFORM_FILES}
    shipped = None
    if args.nullstar:
        fixture = f"{NULLSTAR}:tests/fixtures/jolt-guests/sha3-chain/program.elf"
        shipped = subprocess.check_output(["git", "-C", args.nullstar, "show", fixture])
    project = build_dir / "jolt"
    if project.exists():
        if not (project / OWNER).is_file():
            raise SystemExit(f"{project} exists and this script did not create it")
        shutil.rmtree(project)
    project.mkdir()
    (project / OWNER).write_text("Created by scripts/perf/eval_guests/build.py.\n")
    subprocess.run(["tar", "-xf", "-"], cwd=project, input=archive, check=True)
    touch_tree(project)
    toolchain = next(line.split('"')[1] for line in
                     (project / "rust-toolchain.toml").read_text().splitlines()
                     if line.startswith("channel"))
    env = dict(os.environ, RUSTUP_TOOLCHAIN=toolchain, CARGO_TARGET_DIR=str(target))
    for key in ("JOLT_BACKTRACE", "JOLT_FUNC_NAME", "RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS",
                "RUSTC_BOOTSTRAP"):
        env.pop(key, None)
    rustc = output("rustc", "--version", env=env, cwd=project)
    subprocess.run(["cargo", "build", "--locked", "-p", "jolt", "--bin", "jolt"],
                   cwd=project, env=env, check=True)
    cli = target / "debug/jolt"
    failed = []
    for name in names:
        try:
            elf, flags = build_variant(name, project, archive, platform_files, cli, target, env)
            save(name, elf, flags, args.out.resolve(), rustc, shipped, platform)
        except (subprocess.CalledProcessError, ValueError) as error:
            print(f"{name}: {error}", file=sys.stderr, flush=True)
            failed.append(name)
    if failed:
        raise SystemExit(f"failed variants: {', '.join(failed)}")


def rol(value, shift):
    return ((value << shift) | (value >> (64 - shift))) & (2**64 - 1) if shift else value


def keccak_f(state):
    lanes = [[state[x + 5 * y] for y in range(5)] for x in range(5)]
    lfsr = 1
    for _ in range(24):
        c = [lanes[x][0] ^ lanes[x][1] ^ lanes[x][2] ^ lanes[x][3] ^ lanes[x][4] for x in range(5)]
        d = [c[(x + 4) % 5] ^ rol(c[(x + 1) % 5], 1) for x in range(5)]
        lanes = [[lanes[x][y] ^ d[x] for y in range(5)] for x in range(5)]
        x, y = 1, 0
        current = lanes[x][y]
        for t in range(24):
            x, y = y, (2 * x + 3 * y) % 5
            current, lanes[x][y] = lanes[x][y], rol(current, (t + 1) * (t + 2) // 2 % 64)
        for y in range(5):
            row = [lanes[x][y] for x in range(5)]
            for x in range(5):
                lanes[x][y] = row[x] ^ (~row[(x + 1) % 5] & row[(x + 2) % 5])
        for j in range(7):
            lfsr = ((lfsr << 1) ^ ((lfsr >> 7) * 0x71)) % 256
            if lfsr & 2:
                lanes[0][0] ^= 1 << ((1 << j) - 1)
    return [lanes[x][y] for y in range(5) for x in range(5)]


def keccak256(message, domain=0x01):
    padded = bytearray(message) + bytes([domain]) + bytes(-(len(message) + 1) % 136)
    padded[-1] |= 0x80
    state = [0] * 25
    for start in range(0, len(padded), 136):
        block = struct.unpack_from("<17Q", padded, start)
        state = keccak_f([lane ^ word for lane, word in zip(state, block)] + state[17:])
    return struct.pack("<4Q", *state[:4])


def wyhash64(x):
    for _ in range(2):
        x ^= x >> 32
        x = x * 0xD6E8FEB86659FD93 % 2**64
    return x


def btreemap(n):
    entries, keys = {}, [wyhash64(i) for i in range(n)]
    for i, key in enumerate(keys):
        entries[key] = i
    for key in keys[:n // 4]:
        entries.pop(key, None)
    for i in range(n // 2):
        entries[wyhash64((i + 2 * n) % 2**32)] = (i + n) % 2**32
    total = 0
    if entries:
        low, high = min(entries), max(entries)
        start = low + (high - low) // 4
        end = start + (high - low) // 4
        total = sum(value for key, value in entries.items() if start <= key < end) % 2**64
    return len(entries) + total


def u32(text):
    value = int(text)
    if not 0 <= value < 2**32:
        raise argparse.ArgumentTypeError("the guests take a u32 count")
    return value


def varint(value):
    out = bytearray()
    while True:
        byte, value = value & 0x7F, value >> 7
        out.append(byte | (0x80 if value else 0))
        if not value:
            return bytes(out)


def fixture(args):
    kind = json.loads((args.dir / "build.json").read_text())["kind"]
    count = args.count
    start = bytes.fromhex(args.start)
    shown = f"[{start[0]}; 32]" if len(set(start)) == 1 else "0x" + start.hex()
    record = dict(count=count, call=CALLS[kind].format(start=shown, count=count))
    if kind == "fibonacci":
        if count == 0:
            raise SystemExit("fibonacci-u64 returns 1 for COUNT 0, not F(0); use COUNT >= 1")
        a, b = 0, 1
        for _ in range(1, count):
            a, b = b, (a + b) % 2**64
        data, result = varint(count), varint(b)
    elif kind == "btreemap":
        data, result = varint(count), varint(btreemap(count))
    else:
        if len(start) != 32:
            raise ValueError("--start takes 32 bytes")
        result = start
        for _ in range(count):
            result = keccak256(result)
        data = start + varint(count)
        record.update(start=start.hex())
    directory = args.dir / (args.into or f"n{count}")
    directory.mkdir(exist_ok=True)
    (directory / "input.bin").write_bytes(data)
    for name in ("trusted_advice.bin", "untrusted_advice.bin"):
        (directory / name).write_bytes(b"")
    (directory / "expected.bin").write_bytes(result)
    record.update(expected=result.hex())
    (directory / "fixture.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    compile_ = commands.add_parser("build", help="compile guest variants")
    compile_.add_argument("--jolt", type=Path, required=True,
                          help="a Git repository that contains Jolt commit " + JOLT[:8])
    compile_.add_argument("--build-dir", type=Path, required=True)
    compile_.add_argument("--out", type=Path, required=True)
    compile_.add_argument("--nullstar", type=Path,
                          help="a Nullstar repository, to compare the unchanged sha3-chain")
    compile_.add_argument("--variant", choices=VARIANTS, action="append")
    write = commands.add_parser("fixture", help="write the input and expected output of a count")
    write.add_argument("dir", type=Path, help="a variant directory that `build` wrote")
    write.add_argument("count", type=u32)
    write.add_argument("--start", default="05" * 32,
                       help="the chains' 32-byte start value in hex (default: 32 bytes of 5)")
    write.add_argument("--into", help="the subdirectory of DIR to write (default: nCOUNT)")
    args = parser.parse_args()
    if keccak256(b"").hex() != "c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470":
        raise AssertionError("Keccak-256 self-check failed")
    if args.command == "build":
        build(args)
    else:
        fixture(args)


if __name__ == "__main__":
    main()
