# Nullstar Reth block guest

Run from the Binary Jolt root with Python 3.11+, Git, tar, patch and rustup.
Install Rust 1.99.1 with `rust-src` and the `riscv64imac-unknown-none-elf` target.
Fetch Binary Jolt's pinned Jolt checkout with `cargo fetch --locked` if
`python3 -B scripts/locked_jolt.py` cannot find it.

```sh
base=$HOME/eth
export CARGO_TARGET_DIR="$base/target-guest"
python3 -B scripts/perf/reth_guest/build.py \
  --nullstar "$base/nullstar" --build-dir "$base/guest-build" --out "$base/guest-out"
```

The script extracts the guest from Nullstar commit `c59748f` with `git archive`.
Use separate build and output directories outside both checkouts. Cargo caches
the CLI and guest builds under the build directory. Each variant produces
`<out>/<variant>/program.elf` and `build.json`. Repeat `--variant NAME` to
select a subset. Every invocation first builds the unmodified guest with
`JOLT_FUNC_NAME=verify_block` and the CLI from the guest's locked SDK revision.

| Variant | Keccak-256 implementation |
| --- | --- |
| `nullstar` | Original RV64IMAC build. The manifest compares its SHA-256 with the fixture ELF in the same commit. |
| `xkeccak` | Replace the Jolt inline in `trie::hash` with Binary Jolt's Xkeccak sponge. |
| `software` | Use Alloy's software `keccak256` on every target. |
| `xkeccak-all` | Apply `xkeccak.diff` and then `xkeccak-all.diff`. Enable Alloy's `native-keccak` feature and export `native_keccak256` for its one-shot calls. Alloy's streaming API is separate. |

The Xkeccak builds copy `keccak.rs` and `keccak/hash.rs` from the locked
Jolt platform into the temporary guest so only the original SDK supplies
the runtime. The three RV64IM builds reuse the ZeroOS linker flags and
rebuild core and alloc with the same target features as the guest. LLVM's
`lower-atomic` pass converts atomic operations such as Arc reference count
updates to ordinary operations. This relies on the VM's single thread of
execution. The script rejects RV64IM ELFs with the RVC flag set.

## Committed image layout

ZeroOS normally places the stack canary just past `.bss`. In committed mode,
Binary Jolt reserves a power-of-two region starting at the first nonzero
image word. If that region extends into the guest heap, an ordinary heap
write can hit the host's canary.

For each RV64IM variant, `layout.rs` preprocesses the first ELF with the
fixture's `mem_conf`, obtains the verifier's image geometry, and computes
the driver's stack boundary. Both links use one copy of the ZeroOS script,
so Cargo compiles the guest with the same flags both times. For the second
link the copy advances the location counter to that boundary before placing
`__stack_bottom`. The build checks both image bounds again and compares
the final stack and heap symbols with the host layout. The `layout` object
in `build.json` records byte addresses and the first and last nonzero word
indices relative to the host's lowest address.

Nullstar derives its stack position from the end of `.bss`, as ZeroOS
does, so it cannot run the relinked ELF. Each RV64IM variant therefore
also keeps the first link as `program-standard.elf`, recorded as
`standard_sha256`. The two ELFs share one compilation and differ only in
the stack and heap addresses. Pass `program-standard.elf` to Nullstar
when both systems prove the same variant.

## Check a block

Build the driver in the Binary Jolt root and run it with the original
fixture memory settings and input. Postcard
encodes the tuple of three fixed byte arrays as 96 consecutive bytes.

```sh
if [ "$(uname -m)" = x86_64 ]; then
  export RUSTFLAGS="-C target-feature=+avx2,+pclmulqdq"
fi
cargo build --release --locked -p binary-jolt-prover \
  --features arch,test-utils,profiling --example floor_scorecard
fixtures="$base/nullstar/tests/fixtures/reth-mainnet"
block=26439257
variant=xkeccak
mkdir -p "$base/smoke"
expected="$base/smoke/expected-$block.bin"
python3 - "$fixtures/$block/block.json" "$expected" <<'PY'
import json, sys
from pathlib import Path
block = json.loads(Path(sys.argv[1]).read_text())
fields = ("block_hash", "state_root", "receipts_root")
values = [bytes.fromhex(block[key].removeprefix("0x")) for key in fields]
assert all(len(value) == 32 for value in values)
Path(sys.argv[2]).write_bytes(b"".join(values))
PY
"$CARGO_TARGET_DIR/release/examples/floor_scorecard" \
  --elf "$base/guest-out/$variant/program.elf" --input "$fixtures/$block/input.bin" \
  --mem-json "$fixtures/program.json" --config rv64im-zicclsm-xkeccak \
  --decode data-holes --threads 16 --expected "$expected" \
  > "$base/smoke/$variant-$block.json"
```
