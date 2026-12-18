# RV64 std field contract

This standalone harness compiles shared workloads natively and with the custom
RV64IM `zkvm` std target. It checks frozen polynomial-basis vectors, field laws,
word products, accumulator add/merge/reduce, scalar parity, and the four register
aliases in the platform contract. The host executes the compiled ELFs through the
production emulator and adapter. No ELF is checked in. The reviewed trap-site
baseline in `runtime-traps.json` is shared by the pinned Rust 1.99.1 Linux and ARM
macOS builds. Version 2 records the number of traps for each demangled function
and instruction word in `sites`, sorted by function then word. The tool strips
the trailing Rust symbol hash when it identifies a function. The build script
also trims source paths. Cargo's path-dependent crate metadata still prevents
whole-ELF reproducibility.

The guest reuses the census single-hart std runtime by path. Its target declares
`singlethread: true` for Rust 1.99.1. It imports transport bounds and runtime
services, without importing a census proof format or verifier. Its 40-byte input
contains two little-endian field elements and a mode. The shared `Workload` codec
assigns these modes:

| Mode | Workload |
| --- | --- |
| 0 | Combined jolt-algebra library operations |
| 1 | Direct primitive and alias cases, including Horner with a nonzero addend |
| 2–6 | Transport control, multiply, square, word multiply, accumulate and reduce |
| 7 | GKR public field multiplication, square and algebraic identities |
| 8 | Nonallocating Fq modulus lease |
| 9 | GKR field accumulator add, merge and cancellation |
| 10 | Canonical allocating runtime services |

Unknown modes and feature-disabled workloads terminate with failure. Mode one
returns nine ABI results, including a four-term dot product and its tail case. Modes two
through six are the `Operation` discriminants and share a single-operation
function. Accumulation starts with the left operand, adds its product with the
right operand, and reduces. The control and operation modes return one field
value through the same transport.

Mode seven uses the GKR crate's public `F128`. Mode nine uses the same
`F128Accumulator` as the GKR prover. The local `prover` feature enables
mode nine. The guest forwards `xgf128` to both field consumers and keeps
the GKR crate's verifier-only configuration. The guest never installs an entropy tape. An unexpected entropy
request aborts execution.

Run these commands sequentially from the repository root. Install Rust 1.99.1's
`rust-src` component first. Use one target directory for all commands. The
inventory command needs an LLVM objdump; the example uses Homebrew's copy.

```sh
export CARGO_TARGET_DIR="$PWD/target/gf128"
export CARGO_BUILD_JOBS=2 RAYON_NUM_THREADS=2
bash crates/binary-jolt-trace/tests/gf128/build-guest.sh accelerated
bash crates/binary-jolt-trace/tests/gf128/build-guest.sh software
bash crates/binary-jolt-trace/tests/gf128/build-guest.sh runtime
python3 crates/binary-jolt-trace/tests/gf128/inventory-runtime.py \
  "$CARGO_TARGET_DIR/gf128-contract-runtime.elf" \
  --objdump /opt/homebrew/opt/llvm/bin/llvm-objdump \
  --check-baseline crates/binary-jolt-trace/tests/gf128/runtime-traps.json \
  --write-manifest "$CARGO_TARGET_DIR/gf128-runtime-traps.json"
export GF128_ACCELERATED_ELF="$CARGO_TARGET_DIR/gf128-contract-accelerated.elf"
export GF128_SOFTWARE_ELF="$CARGO_TARGET_DIR/gf128-contract-software.elf"
export GF128_RUNTIME_ELF="$CARGO_TARGET_DIR/gf128-contract-runtime.elf"
export GF128_RUNTIME_MANIFEST="$CARGO_TARGET_DIR/gf128-runtime-traps.json"
cargo nextest run --manifest-path crates/binary-jolt-trace/tests/gf128/Cargo.toml \
  --cargo-quiet --success-output immediate
cargo clippy --manifest-path crates/binary-jolt-trace/tests/gf128/Cargo.toml \
  --all-targets -- -D warnings
```

On another host, pass its LLVM objdump path. Rust 1.99.1's `llvm-tools` component
installs the tool at `$(rustc --print target-libdir)/../bin/llvm-objdump`.
The inventory command compares trap counts by function and instruction word
before writing the execution manifest. It reports added and removed entries and
changed counts. A trap can move within the same function without changing the
baseline. CI checks the committed baseline. To prepare an update, run the
inventory command with `--write-baseline CANDIDATE` in place of
`--check-baseline`, then inspect the changed entries, containing functions, and
pinned build configuration before replacing the committed file.
`--write-manifest` records the ELF SHA256 and each trap's absolute address and
function-relative offset. Missing artifacts fail the tests.

The strict field artifacts decode every text word and execute with the strict
decoder. Every Xgf128 word must fail decoding with the family disabled. The
combined jolt-algebra workload must execute FMUL128 and FMACC128, with zero
FHORNER128. Isolated multiply, square and word multiplication each execute
exactly one FMUL128; accumulation executes exactly one FMACC128. Both control
traces execute zero custom instructions. The separate direct-ABI trace must
execute exactly two FMUL128, two FMACC128 and three FHORNER128 calls. Direct
calls cannot satisfy the library count assertions. The GKR public workload
must execute FMUL128; its field accumulator must execute FMACC128. Every
software trace and the software ELF contain zero Xgf128 instructions.

Each vector prints static and dynamic opcode counts and unpadded adapter cycles.
The isolated operation measurements also print matching control cycles and the
signed difference. Whole-program cycles include startup, dispatch, operand
setup, transport and termination. Subtracting control still includes differences
in dispatch and operand setup; it is not isolated instruction latency. No cycle
cost is apportioned from the combined workload. Pair instructions contribute two
adapter rows; opcode counts include only the aligned source row. These are
small-workload measurements, not full-verifier or prover benchmarks.

The merged harness produced these adapter-cycle measurements with Rust 1.99.1.
All three frozen input vectors produced identical counts and cycles. Controls
measured 44 accelerated cycles and 60 software cycles.

| Operation | FMUL / FMACC / FHORNER | Accelerated total | Software total | Accelerated minus control | Software minus control |
| --- | --- | ---: | ---: | ---: | ---: |
| Multiply | 1 / 0 / 0 | 48 | 2613 | 4 | 2553 |
| Square | 1 / 0 / 0 | 48 | 174 | 4 | 114 |
| Word multiply | 1 / 0 / 0 | 48 | 1572 | 4 | 1512 |
| Accumulate and reduce | 0 / 1 / 0 | 50 | 2614 | 6 | 2554 |

The combined jolt-algebra workload measured 583 accelerated and 39548 software
cycles, executing 14 FMUL128, 2 FMACC128 and zero FHORNER128 calls.

The separate `runtime` build enables the guest package's `runtime-contract`
feature and normal verifier dependencies. Mode ten initializes the canonical
snapshot session, folds 8192 packed bytecode rows through `packed_columns`, and
multiplies residues through the context-free operator under its Fq lease. It
checks the frozen native transcript challenges, mathematical results, zero
entropy bytes without an installed tape, and Rayon's one-worker current-thread
fallback. It reserves 2 MiB of heap; strict primitive builds retain 64 KiB.

The allocating artifact contains compiler UNIMP abort instructions, so its test
uses the census tool's existing experimental `DataHoles` policy. Field and lease
executions retain strict admission. The runtime test binds the whole ELF SHA256
and exact ordered omitted-PC inventory, requires every omitted word to be
`0xc0001073`, and rejects an ELF changed after manifest generation. Before
generating that manifest, CI compares the ELF's normalized sites with the committed
baseline. A reached hole fails with `PcOutsideProgram`; it cannot produce success. This manifest is not a deployed
verifier identity. This test qualifies service calls only. Complete-proof guest
transport, setup authentication, receipts, admission and accepted/rejected proof
execution belong to the RV verifier census in `crates/binary-jolt-keccak/rv-census`.
