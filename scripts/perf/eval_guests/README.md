# Evaluation guests for the Nullstar comparison

`build.py` compiles the guest programs that the paper's evaluation runs on
Binary Jolt and Nullstar. It starts from Jolt's `examples/` at `708e6a05`,
the commit that Nullstar's Jolt-guest fixtures use, and applies the `.diff`
files in this folder. It also writes the input and expected output for an
iteration count.

| Variant | Example | ISA | Change |
| --- | --- | --- | --- |
| `sha3-chain` | `sha3-chain` | RV64IMAC | None. |
| `sha3-chain-xkeccak` | `sha3-chain` | RV64IM | Keccak-256 through Binary Jolt's Xkeccak sponge. |
| `fibonacci-u64` | `fibonacci` | RV64I | 64-bit wrapping addition. The cycle-tracking markers are removed. |
| `software-sha3-chain-rv64im` | `sha3-chain` | RV64IM | RustCrypto `sha3` 0.12.0 `Keccak256`. |
| `btreemap-rv64im` | `btreemap` | RV64IM | None. |

The unchanged `sha3-chain` checks the build against Nullstar's fixture ELF:
its loadable segments are byte-identical, and `build.json` records the
comparison. It is not a workload.

## Committed guests

Each workload has a folder here with the outputs of `build` and `fixture`:
`program.elf`, `program.json`, `build.json` and one `nCOUNT/` folder per
input. `fixture` links to the input whose trace pads to 2^22 cycles.

| Guest | `--config` | Nullstar | Cycles | Counts |
| --- | --- | --- | --- | --- |
| `sha3-chain-xkeccak` | `rv64im-zicclsm-xkeccak` | No | 313 + 51 per hash + 5 per extra count byte | 2^16 to 2^26: 1278, 2563, 5133, 10273, 20553, 41114, 82234, 164476, 328958, 657923, 1315853 |
| `fibonacci-u64` | `rv64i` | Yes | About 5 per iteration | 2^22: 838815 |
| `btreemap-rv64im` | `rv64im` | Yes | 4,192,927 at n = 6237 | 2^22: 6237; 2^24: 22997 |
| `software-sha3-chain-rv64im` | `rv64im` | Yes | 362 + 6719 per hash + 5 per extra count byte | 2^22: 624 |

The input encodes the count as a varint, and each byte after the first costs 5
cycles to decode. Nullstar counts one more step than Binary Jolt counts cycles
on the same ELF, so each count pads to the same power of two on both systems.
A trace of the guest measured each count and the count after it, except the
`software-sha3-chain-rv64im` count, which the linear cost gives.
`sha3-chain-xkeccak/n64-zero` starts the chain from 32 zero bytes, as
Nullstar's Keccak table guest does.

## Build

Run from the Binary Jolt root with Python 3.9+, Git, tar, patch and rustup.
Install Rust 1.99.1 with `rust-src` and the `riscv64imac-unknown-none-elf`
target. `--jolt` takes any Git repository that contains Jolt commit
`708e6a05` and, for `sha3-chain-xkeccak`, the `jolt-platform` revision that
Binary Jolt's `Cargo.lock` pins, such as a clone of `a16z/jolt` or Cargo's Git
database for it.
`software-sha3-chain-rv64im` builds offline: run `cargo fetch --locked` once
in a Jolt checkout at `708e6a05`, whose lockfile already lists `sha3`.

```sh
python3 -B scripts/perf/eval_guests/build.py build --jolt ~/jolt \
  --build-dir ~/eval/guest-build --out ~/eval/guests --nullstar ~/nullstar
```

The script extracts Jolt at `708e6a05` into `<build-dir>/jolt`, which it
marks as its own and refuses to replace otherwise, builds the
Jolt CLI there, and builds each guest with `jolt build --backtrace off`, as
Jolt's host and Nullstar's fixture generator do. The stack and heap are 4 KiB
and 32 KiB, except for `btreemap-rv64im`, which keeps the sizes its
`#[jolt::provable]` attribute declares. For the RV64IM and RV64I variants the
script then rebuilds the guest, `core` and `alloc` with the CLI's ZeroOS
linker flags and the variant's target features. The CLI's `lower-atomic` pass
turns atomic operations into ordinary ones, which relies on the VM running one
thread. Repeat `--variant NAME` to build a subset.

Each variant writes `<out>/<variant>/`:

- `program.elf`;
- `program.json`, the memory configuration in the form Nullstar's `load_guest`
  reads;
- `build.json`, with the SHA-256, the Jolt revisions, compiler flags and
  build command.

## Inputs

```sh
python3 -B scripts/perf/eval_guests/build.py fixture ~/eval/guests/sha3-chain-xkeccak 1000
```

`fixture DIR COUNT` writes `input.bin`, empty `trusted_advice.bin` and
`untrusted_advice.bin`, `expected.bin` and `fixture.json` into `DIR/nCOUNT/`,
or into `DIR/NAME/` with `--into NAME`. The chains take `(START, COUNT)` and
return the final 32-byte digest; `--start HEX` sets the 32-byte start value,
which defaults to `[5u8; 32]`. `fibonacci-u64` takes `COUNT` of at least 1
and returns F(COUNT) mod 2^64, and `btreemap-rv64im` takes `n`. Counts are
`u32`. The script computes each
expected output itself, with its own Keccak-256 and a model of the BTreeMap
example.

## Run

Binary Jolt, with the `--config` from the table above:

```sh
floor_scorecard --elf DIR/program.elf --input DIR/nCOUNT/input.bin \
  --expected DIR/nCOUNT/expected.bin --mem-json DIR/program.json \
  --config rv64im-zicclsm-xkeccak --decode data-holes
```

The SDK's startup code contains CSR instructions that never execute;
`--decode data-holes` accepts them.

Nullstar reads the same directories: `e2e_bench --guest DIR --fixture DIR/nCOUNT`.

## Changes to the examples

The examples are Jolt's
[`sha3-chain`](https://github.com/a16z/jolt/blob/708e6a0519e372065b0f504e31c85fb7fe5b5bba/examples/sha3-chain/guest/src/lib.rs#L3-L10),
[`fibonacci`](https://github.com/a16z/jolt/blob/708e6a0519e372065b0f504e31c85fb7fe5b5bba/examples/fibonacci/guest/src/lib.rs#L4-L19) and
[`btreemap`](https://github.com/a16z/jolt/blob/708e6a0519e372065b0f504e31c85fb7fe5b5bba/examples/btreemap/guest/src/lib.rs#L13-L51) at `708e6a05`.

`sha3-chain-xkeccak` copies `keccak.rs` and `keccak/hash.rs` from the
`jolt-platform` revision in Binary Jolt's `Cargo.lock` (`853ab604` when this
was written) into the guest. On RISC-V the chain calls their
[`keccak256`](https://github.com/a16z/jolt/blob/853ab6046d25580d841d7cd7e934d0b0322ebd94/jolt-platform/src/keccak/hash.rs#L338-L341), whose
[`Intrinsics`](https://github.com/a16z/jolt/blob/853ab6046d25580d841d7cd7e934d0b0322ebd94/jolt-platform/src/keccak/hash.rs#L37-L62) issue Xkeccak's
[`keccakf`](https://github.com/a16z/jolt/blob/853ab6046d25580d841d7cd7e934d0b0322ebd94/jolt-platform/src/keccak.rs#L22-L30) and [`keccakf_xor`](https://github.com/a16z/jolt/blob/853ab6046d25580d841d7cd7e934d0b0322ebd94/jolt-platform/src/keccak.rs#L33-L47). The host build keeps
Jolt's `Keccak256::digest`.

`software-sha3-chain-rv64im` replaces Jolt's Keccak-256 inline with RustCrypto
`sha3`, at the versions Jolt's lockfile pins (`sha3` 0.12.0, `keccak` 0.2.0).

`fibonacci-u64` drops `start_cycle_tracking` and `end_cycle_tracking`. Each
emits a host I/O instruction that Binary Jolt rejects in every configuration.
