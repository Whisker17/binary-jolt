# Jolt ECDSA guests on Xbigint

`build.py` builds Jolt's `secp256k1-ecdsa-verify` and `p256-ecdsa-verify`
examples (Jolt commit `708e6a05`) as RV64IM ELFs for Binary Jolt. Nullstar
proves the same examples as its fixtures `tests/fixtures/jolt-guests/*` at
commit `c59748f`, with Jolt's inline instructions. Here the guest source is
unchanged and two shim crates replace `jolt-inlines-secp256k1` and
`jolt-inlines-p256`:

- `shims/secp256k1.rs` and `shims/p256.rs` keep the API that the guests call
  (`from_u64_arr`, `ecdsa_verify` and `UnwrapOrSpoilProof`) and reject the
  same inputs as Jolt's crates.
- They verify with `binary-jolt-secp256k1` on the Xbigint `MULMOD` and
  `INVMOD` instructions: slots 0 and 1 for secp256k1, slots 2 and 3 for P-256.
- `UnwrapOrSpoilProof` comes from Jolt's platform crate. Its spoil
  instruction is not a Binary Jolt instruction, so with `--decode data-holes`
  a guest that reaches it stops the trace, and no proof exists.

## Build

Run from the Binary Jolt root with Python 3.9+, Git, tar and rustup. Install Rust
1.99.1 with `rust-src` and the `riscv64imac-unknown-none-elf` target. Pass a
clean Jolt checkout at `708e6a05`, such as Cargo's checkout of that revision
under `$CARGO_HOME/git/checkouts`, and a Nullstar repository that contains
`c59748f`.

```sh
CARGO_TARGET_DIR="$HOME/ecdsa/target-cli" python3 -B scripts/perf/ecdsa_guest/build.py \
  --jolt "$JOLT" --nullstar "$NULLSTAR" \
  --build-dir "$HOME/ecdsa/build" --out "$HOME/ecdsa/guests"
```

The build and output folders must not overlap the Jolt or Nullstar checkout
or contain this repository. The script marks each folder it extracts or writes
with `.ecdsa-guest-build` and replaces an existing folder only when it carries
that mark.

`CARGO_TARGET_DIR` holds the Jolt CLI build. The script extracts the Jolt commit
twice under the build directory, once with the shims and once unmodified, and
builds each guest in its own target directory there. It runs the CLI as
Jolt's host does (the fixture's stack and heap sizes, `--backtrace off`),
reads the ZeroOS flags from Cargo's fingerprints, and links again for RV64IM
with `core` and `alloc` rebuilt.

In committed mode the prover pads the program image to a power of two words
and places its stack canary above that, while ZeroOS starts the stack right
after `.bss`. The script therefore links each RV64IM ELF twice. `layout.rs`
preprocesses the first link with the fixture's `mem_conf` and reports where
the prover's stack starts; the second link starts `__stack_bottom` there. The
script checks that the image did not move and that the stack and heap symbols
match the prover's layout, and records the result as `layout` in `build.json`.
Nullstar runs its own ELF, so this affects only Binary Jolt's.

| Guest | Function | Nullstar ELF |
| --- | --- | --- |
| `ecdsa-secp256k1` | `secp256k1_ecdsa_verify` | the fixture's `program.elf` |
| `ecdsa-p256` | `p256_ecdsa_verify` | the fixture's `program.elf` |
| `ecdsa-secp256k1-batch` | `verify_batch` (`batch-bench`) | the unmodified example, built by the script |

Each guest directory holds Binary Jolt's `program.elf`, the fixture's
`program.json` (with a 16 KiB stack for the secp256k1 guests, because
`binary_jolt_secp256k1::verify` needs more than the fixture's 4 KiB), an empty `expected.bin` (the functions return `()`) and
`build.json`, which records the commands, flags and SHA-256 sums. The
`nullstar/` subdirectory holds Nullstar's ELF and the unchanged `program.json`. The single-signature guests
take the fixture's `fixture/input.bin`. The batch guest takes `nK/input.bin`,
the count `K` followed by the fixture's signature; repeat `--batch-count K` to
choose the counts (default 1 and 16).

## Check a guest

```sh
if [ "$(uname -m)" = x86_64 ]; then
  export RUSTFLAGS="-C target-feature=+avx2,+pclmulqdq"
fi
cargo build --release --locked -p binary-jolt-prover \
  --features arch,test-utils,profiling --example floor_scorecard
guest="$HOME/ecdsa/guests/ecdsa-p256"
target/release/examples/floor_scorecard \
  --elf "$guest/program.elf" --input "$guest/fixture/input.bin" \
  --mem-json "$guest/program.json" --config rv64im-zicclsm-xkeccak-xbigint \
  --decode data-holes --expected "$guest/expected.bin"
```

The driver fails if the guest panics or its output differs from
`expected.bin`. Proving these guests under release admission with
`--admission release` requires the driver change in a16z/binary-jolt#1468.
The soundness certificate covers the driver's benchmark row only for
configurations without Xbigint, so with that change the driver registers the
configuration's certified fixture row, which admits traces through log T 22.
