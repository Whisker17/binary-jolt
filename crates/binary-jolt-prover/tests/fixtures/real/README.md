The main bare guest corpus is built from
`crates/binary-jolt-trace/tests/fixtures`, using its linker script and assembly
startup. They execute their public input and output stores themselves and end
at `jolt.success`; the proof tests do not modify their trace or final RAM. Committing the small
ELFs lets nextest run without a cross compiler or nested Cargo invocations.

Rebuild from the repository root, with the existing `CARGO_TARGET_DIR` set:

```sh
RUSTFLAGS='-C target-feature=-m,-a,-c,-zmmul,-zca,-zaamo,-zalrsc' cargo build --manifest-path crates/binary-jolt-trace/tests/fixtures/Cargo.toml --release --bins --target riscv64imac-unknown-none-elf
for guest in input-loop byte-checksum recursion carryless-multiply gf128-multiply binary-multiply binary-multiply-m software-carryless-multiply software-gf128-multiply \
    binperf-{carryless,horner,inner,mixed}{,-software,-control}; do
    cp "$CARGO_TARGET_DIR/riscv64imac-unknown-none-elf/release/$guest" "crates/binary-jolt-prover/tests/fixtures/real/$guest.elf"
    llvm-objcopy --remove-section=.comment "crates/binary-jolt-prover/tests/fixtures/real/$guest.elf"
done
```

The source fixture's release profile uses optimization level 2, LTO, one
codegen unit and aborting panics. The checked literals are input 7 → output 21
for `input-loop`, input 0 → output 2016 for `byte-checksum`, and input 6 → output
22 for `recursion`.

`real_program_corpus<S>` accepts a factory for the prover and verifier setups.
The tests instantiate `TransparentBits` and `WhirBits`; a commitment integration can add its
own instantiation without changing ELF tracing or witness construction.

The binary multiply guests and their required configurations are listed in
[`binary-jolt-trace/tests/fixtures/README.md`](../../../../binary-jolt-trace/tests/fixtures/README.md).
The compiled-Rust corpus in `tests/e2e/binary_multiply/mod.rs` proves the six additional
ELFs through the source emulator. For public input 7, `carryless-multiply` and
its RV64I software counterpart return `0x8000000000000003`; the pair, combined
and pair-software guests return `0xa3a`.
The same file proves the twelve `binperf-*` guests: the `carryless`, `horner`,
`inner` and `mixed` workloads, each with an RV64I `-software` twin that returns
the same output and a `-control` variant that skips the binary multiplications.

`signed-div-loop.elf` is the input-loop recurrence with a signed division in its
accumulator update. The prover's resident scale tests use it with `input-loop`
as the control. Assemble it from `signed-div-loop.S`:

```sh
clang --target=riscv64-unknown-elf -march=rv64im -mabi=lp64 -nostdlib --ld-path="$(command -v ld.lld)" \
  -Wl,--nmagic,--no-relax,-Ttext=0x80000000 crates/binary-jolt-prover/tests/fixtures/real/signed-div-loop.S \
  -o crates/binary-jolt-prover/tests/fixtures/real/signed-div-loop.elf
```

`ecrecover-xbigint.elf` uses the recovery guest under `benches/guests/ecrecover`.
The continuation test recovers the signer key of the Solidity `ecrecover`
example, checks the key's address and compares the guest's output digest with
the host's.
Rebuild with the repository's Rust toolchain, `rust-src` and a clang that
supports RISC-V. Set `CLANG` to that compiler if needed. The fixture used
rustc 1.99.1 and Ubuntu clang 18.1.3.

```sh
out="$CARGO_TARGET_DIR/ecrecover-artifacts"
bash crates/binary-jolt-prover/benches/guests/ecrecover/build.sh "$out"
cp "$out/ecrecover-xbigint.elf" crates/binary-jolt-prover/tests/fixtures/real/ecrecover-xbigint.elf
chmod 644 crates/binary-jolt-prover/tests/fixtures/real/ecrecover-xbigint.elf
shasum -a 256 crates/binary-jolt-prover/tests/fixtures/real/ecrecover-xbigint.elf
```

The fixture's SHA-256 is `014af115df0902db0a107d2866d62dd72556e260f71a09be54073f2aba16e786`.
