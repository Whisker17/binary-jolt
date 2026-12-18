These bare Rust programs use assembly startup, their own linker script and
volatile I/O, with no SDK runtime. `guests.rs` loads the committed `input-loop`,
`byte-checksum`, and `recursion` ELFs from
`crates/binary-jolt-prover/tests/fixtures/real/` and checks each complete ELF under
Strict. Tests need no guest toolchain or nested Cargo build. The ELFs are built
from these sources with Rust 1.99.1, opt-level 2, LTO and aborting panics; the
copy and strip steps that refresh the committed files are in
`crates/binary-jolt-prover/tests/fixtures/real/README.md`. The build step:

```sh
CARGO_TARGET_DIR=target/rv64i-fixtures RUSTFLAGS='-C target-feature=-m,-a,-c,-zmmul,-zca,-zaamo,-zalrsc' cargo build --locked --manifest-path crates/binary-jolt-trace/tests/fixtures/Cargo.toml --release --bins --target riscv64imac-unknown-none-elf
```

`-m,-a,-c` disable multiplication/division, atomics and compressed instructions;
their independently enabled subsets need `-zmmul,-zca,-zaamo,-zalrsc` as well.
The source avoids arithmetic/runtime calls from precompiled M/C libraries;
volatile accumulation prevents multiplication lowering, and terminal Rust loops
avoid the unreachable trap following `asm!(..., options(noreturn))`.

```sh
cargo nextest run -p binary-jolt-trace --features test-utils --cargo-quiet -E 'binary(guests)'
```

The binary multiply fixtures use the same startup, I/O and build command:

| Guest | Required add-ons | Computation |
| --- | --- | --- |
| `carryless-multiply` | `zbc` | All three carry-less flavours |
| `gf128-multiply` | `xgf128` | All three register-pair flavours |
| `binary-multiply` | `zbc,xgf128` | Both families, every flavour |
| `binary-multiply-m` | `m,zbc,xgf128` | Both families, plus `MUL` and `DIV` |
| `software-carryless-multiply` | none | The first guest's computation using RV64I |
| `software-gf128-multiply` | none | The second guest's computation using RV64I |

The `.insn` directives emit the specified words even when compiler target
features disable these extensions. Pair operands use the nonzero even register
pairs `a0/a1`, `a2/a3` and `a4/a5`. Every fixture reads one public `u64` and
writes one public `u64` before it ends at `jolt.success`.

The Keccak fixtures use the same RV64I build command and startup:

| Guest | Required add-ons | Computation |
| --- | --- | --- |
| `keccak` | `xkeccak` | All four flavours; XOR of the first result word from the permutation/XOR sequence and both 64-byte hashes |
| `keccak-permutations` | `xkeccak` | Public input is a permutation count; output is lane 0 of an initially zero state after that many permutations |
| `software-keccak-permutations` | none | The same permutation loop using scalar RV64I operations |
| `keccak-hash` | `xkeccak` | SHA3-256 and legacy Keccak-256 node, leaf and rate-boundary hashes through the shared platform sponge |

The `keccak-hash` guest selects its operation with the public input: 0 and 1
hash a 64-byte node with SHA3-256 and legacy Keccak-256; 2 and 3 hash a 512-byte
leaf. Inputs 4–8 select SHA3 byte lengths 135, 136, 137, 0 and 272; inputs 9–11
select legacy Keccak byte lengths 135, 136 and 137. The byte cases use an
unaligned source. The guest writes a checksum of all four digest lanes.
`binary-jolt-prover`'s `e2e` Keccak hash tests (`tests/e2e/keccak/hash.rs`) compare all 32 digest bytes from the
recorded final call against independent hash implementations, inspect the
actual call buffers and instruction counts, and prove node and leaf hashes
in public and committed modes.

The guest workspace takes `jolt-platform::keccak` from its locked Jolt revision. The exact
`.word` encodings use implicit `a0/a1/a2` pointers and retain assembly memory
effects. Array references provide aligned buffers. The instruction snapshots
inputs before writes; the safe wrappers use Rust references, while tracer tests
exercise arbitrary aligned overlapping pointers directly.

The two permutation guests' output words must match for the same public count,
including count zero. These guests require the K5 source decoder and tracer;
production Keccak proofs additionally require K6.

The committed Keccak `.elf` fixtures are the four release guests built with the flags
above and Rust 1.99.1. Their integration tests check all four implicit ABIs and both permutation loops
against frozen reference outputs. Refresh it by copying the completed binary:

```sh
for guest in keccak keccak-permutations software-keccak-permutations keccak-hash; do
    cp "target/rv64i-fixtures/riscv64imac-unknown-none-elf/release/$guest" "crates/binary-jolt-trace/tests/fixtures/$guest.elf"
done
```

The permutation fixtures initialize buffers through `keccak_buffers::filled`.
The hash fixture uses volatile source-buffer stores and its own volatile-byte
RV64I `memcpy` for compiler-generated state and tail copies. These copies count
toward its instruction and memory census. Precompiled RV64IMAC memory helpers
introduce compressed instructions into these RV64I guests, so buffer handling
must avoid linking them.
