#!/usr/bin/env python3
"""Build Nullstar's recover-ecdsa guest with Nullstar's dumper, as shipped and for RV64IM."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess

NULLSTAR = "c59748f7ee489a53310342262fda3e296020a484"
JOLT = "708e6a0519e372065b0f504e31c85fb7fe5b5bba"
ENTRY = "recover-ecdsa"
FIXTURE = f"tests/fixtures/jolt-guests/{ENTRY}"
FILES = ("program.elf", "program.json", "fixture/input.bin",
         "fixture/trusted_advice.bin", "fixture/untrusted_advice.bin")
RV64IM = {
    # ZeroOS appends this variable to the guest's rustc flags.
    # After code that never returns, LLVM places a trap. Without C that trap is the
    # 32-bit unimp, which encodes a write to the cycle CSR that Jolt's tracer rejects.
    "ZEROOS_GUEST_RUSTFLAGS": "-Ctarget-feature=+m,-a,-c,-zca,-zaamo,-zalrsc,-f,-d,-zicsr "
                              "-Ztrap-unreachable=no",
    # Rebuild core and alloc, whose riscv64imac builds use A and C. Cargo reads
    # this only where ZeroOS sets RUSTC_BOOTSTRAP: the guest build.
    "CARGO_UNSTABLE_BUILD_STD": "core,alloc",
    # cc-rs places these after its own -march=rv64imac.
    "CFLAGS_riscv64imac_unknown_none_elf": "-march=rv64im -mabi=lp64",
}
VARIANTS = {
    "nullstar": "Nullstar's fixture build, RV64IMAC",
    "rv64im": "The same build with A and C disabled in the guest, core, alloc and libsecp256k1, "
              "and each VirtualHostIO replaced with nop",
}
# Jolt's VirtualHostIO sends cycle-tracking markers and prints to the host. It writes no
# register or memory, and Binary Jolt does not decode it.
HOST_IO = 0x0000_205B
NOP = 0x0000_0013
JOLT_SUCCESS = 0x0000_305B
# RISC-V's custom-0 to custom-3 opcodes. Jolt decodes inline instructions in the first two and
# its virtual instructions in the third.
CUSTOM_OPCODES = (0x0B, 0x2B, 0x5B, 0x7B)
OWNER = ".recover-ecdsa-build"
# The signing key of examples/recover-ecdsa/src/main.rs.
SECRET_KEY = bytes([59, 148, 11, 85, 134, 130, 61, 253, 2, 174, 59, 70, 27, 180, 51, 107,
                    94, 203, 174, 253, 102, 39, 170, 146, 46, 252, 4, 143, 236, 12, 136, 28])
P = 2**256 - 2**32 - 977
N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
G = (0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798,
     0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8)


def output(*args, **kwargs):
    return subprocess.check_output(args, text=True, **kwargs).strip()


def add(a, b):
    if a is None or b is None:
        return b if a is None else a
    if a[0] == b[0] and (a[1] + b[1]) % P == 0:
        return None
    if a == b:
        slope = 3 * a[0] * a[0] * pow(2 * a[1], -1, P)
    else:
        slope = (b[1] - a[1]) * pow(b[0] - a[0], -1, P)
    x = (slope * slope - a[0] - b[0]) % P
    return x, (slope * (a[0] - x) - a[1]) % P


def mul(k, point):
    result = None
    for bit in bin(k % N)[2:]:
        result = add(result, result)
        if bit == "1":
            result = add(result, point)
    return result


def expected_output(data):
    """Recover the key from the postcard input and return its postcard encoding."""
    if len(data) != 98 or data[0] != 65:
        raise ValueError("expected a 65-byte signature and a 32-byte message")
    r, s = int.from_bytes(data[1:33], "big"), int.from_bytes(data[33:65], "big")
    v, z = data[65], int.from_bytes(data[66:], "big")
    x = r + (N if v & 2 else 0)
    y = pow(x**3 + 7, (P + 1) // 4, P)
    if (y * y - x**3 - 7) % P:
        raise ValueError("r is not the x-coordinate of a curve point")
    if y & 1 != v & 1:
        y = P - y
    inverse = pow(r, -1, N)
    key = add(mul(s * inverse, (x, y)), mul(-z * inverse, G))
    if key != mul(int.from_bytes(SECRET_KEY, "big"), G):
        raise ValueError("the input does not recover the example's key")
    # secp256k1's PublicKey serializes as a tuple of its 33 compressed bytes.
    return bytes([2 + (key[1] & 1)]) + key[0].to_bytes(32, "big")


def sections(data):
    """Yield each section header's type, flags, address, file offset and size."""
    shoff, = struct.unpack_from("<Q", data, 40)
    size, count = struct.unpack_from("<HH", data, 58)
    for index in range(count):
        kind, = struct.unpack_from("<I", data, shoff + index * size + 4)
        yield (kind, *struct.unpack_from("<QQQQ", data, shoff + index * size + 8))


def loaded(data):
    """The sections the program loads, without symbols or debug information."""
    return [(address, length, kind, b"" if kind == 8 else data[offset:offset + length])
            for kind, flags, address, offset, length in sections(data) if flags & 2]


def code(data):
    """Yield the address, file offset and value of each word in executable sections."""
    for kind, flags, address, offset, length in sections(data):
        if kind == 1 and flags & 4:
            if address % 4 or offset % 4 or length % 4:
                raise ValueError(f"executable section at {address:#x} ({length} bytes) "
                                 "is not made of aligned 4-byte words")
            for index in range(0, length, 4):
                yield address + index, offset + index, struct.unpack_from("<I", data, offset + index)[0]


def check_rv64im(data):
    """Reject compressed, AMO and custom-opcode instructions other than `jolt.success`."""
    e_flags, = struct.unpack_from("<I", data, 48)
    compressed, amo, custom = 0, 0, []
    for address, _, word in code(data):
        # Zero is the illegal instruction that pads code.
        compressed += word != 0 and word & 3 != 3
        amo += word & 0x7F == 0x2F
        if word & 0x7F in CUSTOM_OPCODES and word != JOLT_SUCCESS:
            custom.append(hex(address))
    if e_flags & 1 or compressed or amo or custom:
        raise ValueError(f"rv64im: RVC flag {e_flags & 1}, {compressed} compressed and {amo} AMO "
                         f"instructions, custom-opcode instructions at {custom}")


def replace_host_io(path):
    """Replace each VirtualHostIO with nop, check the result, and return the addresses replaced."""
    data = bytearray(path.read_bytes())
    sites = [(address, offset) for address, offset, word in code(data) if word == HOST_IO]
    for _, offset in sites:
        struct.pack_into("<I", data, offset, NOP)
    check_rv64im(data)
    path.write_bytes(data)
    return [hex(address) for address, _ in sites]


def check(entry, variant, shipped, allow_divergent):
    data = (entry / "program.elf").read_bytes()
    if data[:6] != b"\x7fELF\x02\x01" or struct.unpack_from("<H", data, 18)[0] != 243:
        raise ValueError(f"{entry} is not a little-endian RISC-V ELF64")
    for name in FILES[1:]:
        if (entry / name).read_bytes() != shipped[name]:
            raise ValueError(f"{variant}: {name} differs from the fixture")
    if variant == "nullstar" and loaded(data) != loaded(shipped["program.elf"]) and not allow_divergent:
        raise ValueError("the as-shipped build loads other bytes than Nullstar's fixture; "
                         "pass --allow-divergent-shipped to keep it")
    return struct.unpack_from("<I", data, 48)[0]


def fresh(path):
    """An empty folder at `path`, replacing only a folder this script created."""
    if path.exists() or path.is_symlink():
        if not (path / OWNER).is_file():
            raise SystemExit(f"{path} exists and this script did not create it")
        shutil.rmtree(path)
    path.mkdir(parents=True)
    (path / OWNER).write_text("Created by scripts/perf/recover_ecdsa/build.py.\n")
    return path


def overlaps(a, b):
    return a == b or a in b.parents or b in a.parents


def save(entry, dest, variant, e_flags, shipped, record):
    (dest / "fixture").mkdir()
    for name in FILES:
        shutil.copyfile(entry / name, dest / name)
    if variant == "rv64im":
        record = dict(record, jolt_elf_sha256=hashlib.sha256((dest / "program.elf").read_bytes())
                      .hexdigest(), host_io_replaced=replace_host_io(dest / "program.elf"))
    expected = expected_output((dest / "fixture/input.bin").read_bytes())
    (dest / "expected.bin").write_bytes(expected)
    sums = {name: hashlib.sha256((dest / name).read_bytes()).hexdigest()
            for name in (*FILES, "expected.bin")}
    record = dict(record, variant=variant, description=VARIANTS[variant], e_flags=e_flags,
                  env=RV64IM if variant == "rv64im" else {}, sha256=sums)
    if variant == "nullstar":
        digest = hashlib.sha256(shipped["program.elf"]).hexdigest()
        record.update(shipped_sha256=digest, matches_shipped=sums["program.elf"] == digest,
                      loads_as_shipped=loaded((dest / "program.elf").read_bytes())
                      == loaded(shipped["program.elf"]))
    (dest / "build.json").write_text(json.dumps(record, indent=2) + "\n")
    print(variant, sums["program.elf"], "output", expected.hex(), flush=True)


def checkout(repo, commit, dest):
    """Clone `repo` at `commit` into `dest`, which must not exist."""
    subprocess.run(["git", "clone", "--quiet", "--shared", "--no-checkout", repo, dest], check=True)
    subprocess.run(["git", "-C", dest, "checkout", "--quiet", "--detach", commit], check=True)
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nullstar", type=Path, required=True,
                        help="a Nullstar repository that contains the pinned commit")
    parser.add_argument("--jolt", type=Path, required=True,
                        help="a Jolt repository, or Cargo's Git database, that contains the pin")
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variant", choices=VARIANTS, action="append")
    parser.add_argument("--allow-divergent-shipped", action="store_true",
                        help="keep an as-shipped build that loads other bytes than the fixture")
    args = parser.parse_args()
    build, out = args.build_dir.resolve(), args.out.resolve()
    for source, target in ((args.nullstar.resolve(), build), (args.nullstar.resolve(), out),
                           (args.jolt.resolve(), build), (args.jolt.resolve(), out), (build, out)):
        if overlaps(source, target):
            raise SystemExit(f"{source} overlaps {target}")
    build.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    nullstar = checkout(args.nullstar.resolve(), NULLSTAR, fresh(build / "nullstar") / "repo")
    jolt = checkout(args.jolt.resolve(), JOLT, fresh(build / "jolt") / "repo")
    shipped = {name: subprocess.check_output(["git", "-C", nullstar, "show", f"HEAD:{FIXTURE}/{name}"])
               for name in FILES}
    env = dict(os.environ, SETS="nostd")
    env.setdefault("CARGO_TARGET_DIR", str(build / "target"))
    for key in ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "RUSTC_BOOTSTRAP", "JOLT_BACKTRACE", *RV64IM):
        env.pop(key, None)
    toolchain = re.search(r'channel = "(.*)"', (jolt / "rust-toolchain.toml").read_text())[1]
    compiler = env.get("CC_riscv64imac_unknown_none_elf") or min(
        map(str, Path(env.get("JOLT_GUESTS_HOME", Path.home())).glob(".zeroos/musl/bin/riscv64*-gcc")),
        default=None)
    if compiler is None:
        raise ValueError("no RISC-V C compiler: set CC_riscv64imac_unknown_none_elf")
    record = dict(nullstar_commit=NULLSTAR, jolt_commit=JOLT,
                  rustc=output("rustc", "--version", env=dict(env, RUSTUP_TOOLCHAIN=toolchain)),
                  cc=output(compiler, "--version").splitlines()[0],
                  command=f"SETS=nostd tools/jolt-examples/dump.sh <jolt> <build> <out> {ENTRY}")
    work, exports = fresh(build / "dump"), fresh(build / "export")
    for variant in VARIANTS:
        if args.variant and variant not in args.variant:
            continue
        # A fresh guest target directory, so no artifact of the other variant links in.
        shutil.rmtree(work / "tmp", ignore_errors=True)
        export = exports / variant
        extra = RV64IM if variant == "rv64im" else {}
        subprocess.run(["bash", nullstar / "tools/jolt-examples/dump.sh", jolt, work, export, ENTRY],
                       env=dict(env, **extra), check=True)
        e_flags = check(export / ENTRY, variant, shipped, args.allow_divergent_shipped)
        save(export / ENTRY, fresh(out / variant), variant, e_flags, shipped, record)


if __name__ == "__main__":
    main()
