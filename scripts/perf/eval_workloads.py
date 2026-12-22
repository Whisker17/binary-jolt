#!/usr/bin/env python3
"""Build the guests of the paired runs and the workload list that eval_pairs.py reads.

    python3 scripts/perf/eval_workloads.py spec
    python3 scripts/perf/eval_workloads.py guests NULLSTAR OUT

`spec` rewrites scripts/perf/eval_workloads.json, with paths under `$EVAL_GUESTS`. `guests`
writes the guest directories into OUT, the directory to pass as `$EVAL_GUESTS`, from this
checkout and a LayerZero-Labs/nullstar checkout at c59748f, except the `ecdsa-*` directories,
which scripts/perf/ecdsa_guest/build.py writes, and `recover-ecdsa`, which
scripts/perf/recover_ecdsa/build.py writes when given `--out $EVAL_GUESTS/recover-ecdsa`. The
ecrecover scaling rows use floor_scorecard's built-in `ecrecover-xbigint` workload, which needs
no guest directory. Every directory holds `program.elf` and `program.json`. A guest that
`module_bench GUEST - --program` runs also has `fixture/`, and a workload with an input has `nN/`
with its own input files.

Each workload states how its result is checked (`outputs`):
- `{"expected": HEX}`: every sample prints HEX, up to trailing zero bytes. The chain digests
  and the Fibonacci number below are computed here, independently of both systems.
- `"same"`: both systems print the same bytes, up to trailing zero bytes; mul-chain also
  halts with EBREAK instead of a result if its final products are wrong.
- The ECDSA guests print nothing (`{"expected": ""}`): a signature that fails verification
  stops the guest, so no proof exists.
- ecrecover prints the recovered public key, and the batched ecrecover-xbigint guest a digest of
  the recovered keys. The expected values come from the batch's secret keys on the host
  (recover_ecdsa/build.py and the ecrecover guest's `batch` module), not from either system.
- `"self-checked"`: Nullstar's Keccak table modes (`--shout`, `--checked-stores`) compare the
  chain's digest themselves; eval_pairs.py admits this policy only for those Nullstar-only
  workloads.
"""

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
SPEC = HERE / "eval_workloads.json"
FIXTURES = ROOT / "crates/binary-jolt-prover/tests/fixtures/standard"
sys.path.insert(0, str(HERE / "nullstar"))

SEED = bytes([5]) * 32
# Jolt's default MemoryConfig, which the guests of its sha2-chain and sha3-chain examples use.
JOLT_DEFAULT = {"heap_size": 32768, "stack_size": 8192, "max_input_size": 4096,
                "max_output_size": 4096, "max_trusted_advice_size": 4096,
                "max_untrusted_advice_size": 4096}
BTREEMAP = {"heap_size": 10_000_000, "stack_size": 10_000, "max_input_size": 4096,
            "max_output_size": 4096, "max_trusted_advice_size": 4096,
            "max_untrusted_advice_size": 4096}
# Nullstar's published mul-chain benchmark (2^25 - 8 steps) was removed after this commit.
MUL_CHAIN_COMMIT = "8b57719"
# Hashes per chain: SHA-256 takes 3,575 cycles per hash plus 349, so n fills 2^k cycles.
SHA2_SCALING = {16: 18, 17: 36, 18: 73, 19: 146, 20: 293, 21: 586, 22: 1173, 23: 2346,
                24: 4692, 25: 9385, 26: 18771}
# Hashes per chain on sha3-chain-xkeccak: 51 cycles per hash, plus 313, plus 5 per byte of the
# count's varint after the first.
SHA3X_SCALING = {16: 1278, 17: 2563, 18: 5133, 19: 10273, 20: 20553, 21: 41114, 22: 82234,
                 23: 164476, 24: 328958, 25: 657923, 26: 1315853}
SCALING = range(16, 27)
# Recoveries per ecrecover-xbigint batch by log size: the most whose trace fits 2^k cycles.
# Release admission covers Xbigint traces through 2^22; one recovery takes about 186,000 cycles.
# The guest prints Keccak-256 of the count (u64, little-endian) and the 64-byte keys in order.
ECRECOVER_SCALING = {
    18: (1, "35c06dd320842f41eb892b4f71675d85ed480705d18fa672ccea77f8c15fb4ca"),
    19: (2, "96d42d4f4b15562cf266e0ccca2f0eeec8f054bf70332b9253ca23ba82439a44"),
    20: (5, "c04d21fc5b3a4625f8f745bd120d5906a113bc7174cddfb5bf2df1f22a255e30"),
    21: (10, "83ae72e5312e8e5094ba09a21fb7dcec6577f8a0ccd29f8df5dad63a51434fd5"),
    22: (21, "6c77860ff8c1b2ee32508a8690f4b7587a9f475a65a13713ee8a6cac4b31bd60"),
}
# recover-ecdsa's fixture key, compressed.
ECRECOVER_KEY = "021d152307c6b72b0ed0418b0e70cd80e7f5295b8d86f5722d3f5213fbd2394f36"
# Guests that scripts/perf/eval_guests/build.py builds and this checkout holds.
JOLT_EXAMPLES = ("fibonacci-u64", "sha3-chain-xkeccak")

RC = [0x0000000000000001, 0x0000000000008082, 0x800000000000808A, 0x8000000080008000,
      0x000000000000808B, 0x0000000080000001, 0x8000000080008081, 0x8000000000008009,
      0x000000000000008A, 0x0000000000000088, 0x0000000080008009, 0x000000008000000A,
      0x000000008000808B, 0x800000000000008B, 0x8000000000008089, 0x8000000000008003,
      0x8000000000008002, 0x8000000000000080, 0x000000000000800A, 0x800000008000000A,
      0x8000000080008081, 0x8000000000008080, 0x0000000080000001, 0x8000000080008008]
ROTATIONS = [[0, 36, 3, 41, 18], [1, 44, 10, 45, 2], [62, 6, 43, 15, 61], [28, 55, 25, 21, 56],
             [27, 20, 39, 8, 14]]
MASK = (1 << 64) - 1


def rotate(x, n):
    return ((x << n) | (x >> (64 - n))) & MASK if n else x


def keccak_f(a):
    for rc in RC:
        c = [a[x][0] ^ a[x][1] ^ a[x][2] ^ a[x][3] ^ a[x][4] for x in range(5)]
        d = [c[(x - 1) % 5] ^ rotate(c[(x + 1) % 5], 1) for x in range(5)]
        b = [[0] * 5 for _ in range(5)]
        for x in range(5):
            for y in range(5):
                b[y][(2 * x + 3 * y) % 5] = rotate(a[x][y] ^ d[x], ROTATIONS[x][y])
        a = [[b[x][y] ^ (~b[(x + 1) % 5][y] & b[(x + 2) % 5][y]) for y in range(5)] for x in range(5)]
        a[0][0] ^= rc
    return a


def keccak256(data):
    """Keccak-256 with the original padding, as Ethereum and the guests' `sha3` crate use it."""
    rate = 136
    padded = bytearray(data) + b"\x01"
    padded += b"\x00" * (-len(padded) % rate)
    padded[-1] |= 0x80
    a = [[0] * 5 for _ in range(5)]
    for start in range(0, len(padded), rate):
        for j in range(rate // 8):
            a[j % 5][j // 5] ^= int.from_bytes(padded[start + 8 * j:start + 8 * j + 8], "little")
        a = keccak_f(a)
    return b"".join(a[j % 5][j // 5].to_bytes(8, "little") for j in range(4))


def chain(step, n):
    return chains(step, [n])[n]


def chains(step, counts):
    """The digest after each of `counts` steps from SEED, in one pass."""
    digest, done, out = SEED, 0, {}
    for n in sorted(set(counts)):
        for _ in range(n - done):
            digest = step(digest)
        done, out[n] = n, digest.hex()
    return out


def fibonacci(n):
    """fib(n) mod 2^64 with fib(1) = fib(2) = 1, as the guest returns it for n >= 1 (postcard: a
    varint)."""
    a, b = 0, 1
    for _ in range(n):
        a, b = b, (a + b) & MASK
    return varint(a).hex()


def sha256(data):
    return hashlib.sha256(data).digest()


def varint(n):
    out = bytearray()
    while True:
        byte, n = n & 0x7F, n >> 7
        out.append(byte | (0x80 if n else 0))
        if not n:
            return bytes(out)


def program(guest, nullstar_mode="--program", arg="-", config=None, decode=None, inputs=None,
            nullstar_elf=None):
    """A workload on one guest directory; `inputs` names its input directory.

    `nullstar_mode=None` leaves Nullstar out, for a guest with an instruction it lacks.
    `nullstar_elf` names a subdirectory with Nullstar's own build of the same source."""
    g = f"$EVAL_GUESTS/{guest}"
    if inputs is not None:
        arg = f"{g}/{inputs}"
    workload = {}
    if nullstar_mode is not None:
        n = g if nullstar_elf is None else f"{g}/{nullstar_elf}"
        workload["nullstar"] = {"guest": n, "arg": arg, "mode": nullstar_mode}
    if config:
        bj = ["--elf", f"{g}/program.elf"]
        if inputs is not None:
            bj += ["--input", f"{g}/{inputs}/input.bin"]
        bj += ["--mem-json", f"{g}/program.json", "--config", config, "--decode", decode]
        workload["bj"] = bj
    return workload


def workloads():
    sha2 = lambda n: {"expected": chain(sha256, n)}
    sha3 = lambda n: {"expected": chain(keccak256, n)}
    sha3x = chains(keccak256, [*SHA3X_SCALING.values(), 6532])
    xkeccak = lambda n: program("sha3-chain-xkeccak", None, config="rv64im-zicclsm-xkeccak",
                                decode="data-holes", inputs=f"n{n}")
    ecdsa = lambda guest, inputs: program(guest, config="rv64im-zicclsm-xkeccak-xbigint",
                                          decode="data-holes", inputs=inputs,
                                          nullstar_elf="nullstar")
    rows = [
        {"name": "mul-chain", **program("mul-chain", config="rv64im", decode="strict"),
         "outputs": "same"},
        {"name": "fibonacci-838815",
         **program("fibonacci-u64", config="rv64i", decode="data-holes", inputs="n838815"),
         "outputs": {"expected": fibonacci(838_815)}},
        {"name": "sha3x-chain-6532", **xkeccak(6532), "outputs": {"expected": sha3x[6532]}},
        {"name": "ecdsa-secp256k1", **ecdsa("ecdsa-secp256k1", "fixture"),
         "outputs": {"expected": ""}},
        {"name": "ecdsa-p256", **ecdsa("ecdsa-p256", "fixture"), "outputs": {"expected": ""}},
        {"name": "ecdsa-secp256k1-batch-16", **ecdsa("ecdsa-secp256k1-batch", "n16"),
         "outputs": {"expected": ""}},
        {"name": "ecrecover", **program("recover-ecdsa/rv64im", config="rv64im-zicclsm-xkeccak",
                                        decode="data-holes", inputs="fixture"),
         "outputs": {"expected": ECRECOVER_KEY}},
        {"name": "btreemap-rv64i-10000",
         **program("btreemap", config="rv64i", decode="data-holes", inputs="n10000"),
         "outputs": "same"},
        {"name": "software-sha2-chain-1173",
         **program("software-sha2-chain", config="rv64i", decode="data-holes", inputs="n1173"),
         "outputs": sha2(1173)},
        {"name": "software-sha3-chain-274",
         **program("software-sha3-chain", config="rv64i", decode="data-holes", inputs="n274"),
         "outputs": sha3(274)},
        {"name": "sha3-chain-inline-1318", **program("nullstar-sha3-inline", inputs="n1318"),
         "outputs": sha3(1318)},
        {"name": "keccak-table-shout-104857",
         **program("nullstar-keccak-table/h104857", "--shout", "104857"), "outputs": "self-checked"},
        {"name": "keccak-table-checked-64527",
         **program("nullstar-keccak-table/h64527", "--checked-stores", "64527"),
         "outputs": "self-checked"},
    ]
    for k in SCALING:
        n = SHA2_SCALING[k]
        rows.append({"name": f"sha2-scaling-{k}",
                     **program("software-sha2-chain", config="rv64i", decode="data-holes",
                               inputs=f"n{n}"),
                     "outputs": sha2(n)})
    for k in SCALING:
        n = SHA3X_SCALING[k]
        rows.append({"name": f"sha3x-scaling-{k}", **xkeccak(n), "outputs": {"expected": sha3x[n]}})
    for k, (n, keys) in ECRECOVER_SCALING.items():
        rows.append({"name": f"ecrecover-scaling-{k}",
                     "bj": ["--workload", "ecrecover-xbigint", "--iterations", str(n),
                            "--config", "rv64im-xbigint", "--decode", "strict"],
                     "outputs": {"expected": keys}})
    for k in SCALING:
        rows.append({"name": f"mul-scaling-{k}",
                     **program(f"mul-chain-scaling/k{k}", config="rv64im", decode="strict"),
                     "outputs": "same"})
    return rows


def write_guest(out, elf, mem_conf, inputs=(), fixture_input=None):
    """`fixture_input` is the input of `module_bench GUEST - --program`, for guests run that way."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "program.elf").write_bytes(elf)
    (out / "program.json").write_text(json.dumps({"mem_conf": mem_conf}) + "\n")
    fixture = [] if fixture_input is None else [("fixture", fixture_input)]
    for directory, data in [*fixture, *inputs]:
        (out / directory).mkdir(exist_ok=True)
        (out / directory / "input.bin").write_bytes(data)
        for name in ("trusted_advice.bin", "untrusted_advice.bin"):
            (out / directory / name).write_bytes(b"")


def guests(nullstar, out):
    import mul_chain

    elf = subprocess.check_output(["git", "-C", nullstar, "show",
                                   f"{MUL_CHAIN_COMMIT}:tests/fixtures/benchmarks/mul-chain.elf"])
    write_guest(out / "mul-chain", elf, mul_chain.memory_config(nullstar), fixture_input=b"")
    for k in SCALING:
        mul_chain.write(nullstar, k, out / f"mul-chain-scaling/k{k}")
    write_guest(out / "btreemap", (FIXTURES / "btreemap.elf").read_bytes(), BTREEMAP,
                [("n10000", varint(10_000))], varint(50))
    chains = {"software-sha2-chain": sorted({1173, *SHA2_SCALING.values()}),
              "software-sha3-chain": [274]}
    for name, counts in chains.items():
        write_guest(out / name, (FIXTURES / f"{name}.elf").read_bytes(), JOLT_DEFAULT,
                    [(f"n{n}", SEED + varint(n)) for n in counts])
    inline = nullstar / "tests/fixtures/jolt-guests/sha3-chain"
    write_guest(out / "nullstar-sha3-inline", (inline / "program.elf").read_bytes(),
                json.loads((inline / "program.json").read_text())["mem_conf"],
                [("n1318", SEED + varint(1318))])
    for name in JOLT_EXAMPLES:
        stage_example(HERE / "eval_guests" / name, out / name)
    for hashes in (104_857, 64_527):
        target = out / f"nullstar-keccak-table/h{hashes}"
        if target.exists():
            shutil.rmtree(target)
        subprocess.run([sys.executable, nullstar / "tools/fixture-guests/asm/gen_keccak_shout.py",
                        target, "--hashes", str(hashes)], check=True)


def is_within(path, directory):
    """Whether `path` or one of its existing ancestors is `directory`, compared as files on disk."""
    return directory.exists() and any(p.exists() and p.samefile(directory)
                                      for q in (path.absolute(), path.resolve()) for p in (q, *q.parents))


def stage_example(source, target):
    """Copy a committed guest over `target`, keeping any other fixtures already there."""
    committed = HERE / "eval_guests"
    # A bind mount of a committed guest has no committed directory among its ancestors.
    guarded = [committed, *(d for d in committed.rglob("*") if d.is_dir() and not d.is_symlink())]
    if is_within(committed, target) or any(is_within(target, d) for d in guarded):
        sys.exit(f"{target} overlaps the committed guests in {committed}")
    # copytree recreates symlinks and fails on one that exists; `fixture` is the only one.
    link = target / "fixture"
    if link.is_symlink():
        link.unlink()
    shutil.copytree(source, target, symlinks=True, dirs_exist_ok=True)


def main():
    if sys.argv[1:] == ["spec"]:
        SPEC.write_text(json.dumps(workloads(), indent=2) + "\n")
    elif len(sys.argv) == 4 and sys.argv[1] == "guests":
        guests(Path(sys.argv[2]).resolve(), Path(sys.argv[3]))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
