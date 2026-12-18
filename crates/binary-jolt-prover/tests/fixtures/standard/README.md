# SDK guest compatibility fixtures

The original sources are the `examples/{name}/guest` directories of the Jolt
revision pinned in `Cargo.lock`; `scripts/locked_jolt.py` finds that revision among
Cargo's git checkouts. These fixtures preserve their SDK startup, allocator, Postcard I/O and termination.
They contain unsupported runtime CSR instructions; they are not RV64I-only ELFs.
Strict-decoding tests pin that limitation. `DataHoles` is an existing decoder
mode for unexecuted text; it does not legalize executing an unsupported word.

Run `python3 crates/binary-jolt-prover/tests/fixtures/standard/build.py` from the
repository root with `CARGO_TARGET_DIR` set to the shared build directory and
`cargo` and LLVM's `llvm-objcopy` on `PATH`. The script runs the `jolt` CLI from
the pinned checkout and refuses to build with less than 8 GiB free in the
build directory. The installed Rust toolchain
needs its `rust-src` component and RISC-V target. Builds are locked and offline.
The script retains the normal benchmark build's linker and compiler flags,
then rebuilds the guest and `core,alloc,compiler_builtins` with M/A/C/F/D and
related extensions disabled. This second build is necessary because the Jolt
CLI replaces environmental `RUSTFLAGS`. Only `.comment` metadata is removed;
code and source remain unchanged. The build trims local paths, and the script
rejects an ELF that still contains one. Each ELF must be smaller than 200 KiB.

The SDK ends a successful run at `jolt.success` and a panic at `ebreak`, the
two halts that end a Binary Jolt proof.

BTreeMap uses its declared stack and heap sizes. Collatz selects the existing
`collatz_convergence_range` entry point, and memory-ops selects `memory_ops`, the
example's original entry point. The other fixtures use an 8 KiB stack and their declared heap size.

The `software-sha2-chain` and `software-sha3-chain` directories contain additional
SDK guests with the same public inputs and chain semantics as the corresponding
examples. Their dependencies are RustCrypto `sha2` and `sha3` with default
features disabled, without Jolt compression inlines. The SHA-2 build explicitly
selects `sha2_backend="soft"`; the SHA-3 chain uses Keccak-256 to match the example.
They preserve the SDK I/O, allocator and termination conventions, including the
same unexecuted runtime CSR limitation.

Pass fixture names to build only those guests, for example:

```sh
python3 crates/binary-jolt-prover/tests/fixtures/standard/build.py software-sha2-chain software-sha3-chain
```

With no arguments, the script rebuilds the seven original example fixtures.
