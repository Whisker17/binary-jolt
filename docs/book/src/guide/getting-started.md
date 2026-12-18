# Getting started

This chapter builds Binary Jolt from source, proves and verifies a guest program, and outlines the
calls a host program makes. Binary Jolt is a set of Rust library crates, not a command-line tool or
an SDK: a host program loads a guest ELF, runs it, proves the run and verifies the proof by calling
the `binary-jolt-*` crates.

## Prerequisites

- **`rustup`.** The repository pins its Rust toolchain and the RISC-V targets in
  `rust-toolchain.toml`, and `rustup` installs them on the first Cargo command.
- **Network access on the first build.** The workspace depends on crates from
  [a16z/jolt](https://github.com/a16z/jolt) at the revision that `Cargo.lock` pins.
- **On x86-64, a CPU with AVX2 and PCLMULQDQ.** Multiplication in \\(\mathbb{F}\_{2^{128}}\\) uses
  carry-less multiply instructions. Apple silicon needs no extra flags.
- **`cargo-nextest`**, to run the tests.
- **Linux, an NVIDIA GPU and CUDA 13.3 or newer**, only for the CUDA prover.

The CPU prover runs on macOS and Linux. Its memory use grows roughly in proportion to the trace
length.

## Build

```sh
git clone https://github.com/a16z/binary-jolt.git
cd binary-jolt
export RUSTFLAGS="-C target-feature=+avx2,+pclmulqdq"   # x86-64 only
cargo build --locked --release -p binary-jolt-prover -p binary-jolt-verifier
```

Set the same `RUSTFLAGS` for every Cargo command in this book when you build on x86-64.

## Prove and verify a guest

The benchmark harness is the quickest end-to-end run:

```sh
cargo bench --locked -p binary-jolt-bench-prod --bench real_programs
```

By default it proves a small RV64I loop as a public program, with a trace of \\(2^6\\) cycles, on
one thread, with a shipped registration row admitted under the `release` policy. Each sample runs in
a fresh process. It decodes the ELF, runs the guest, checks the guest's output, proves the run,
decodes the proof bytes and verifies them. It then prints the time of each step, the peak memory and
the proof size.

A larger run proves a chain of SHA-256 hashes, computed in software, over \\(2^{20}\\) cycles on
eight threads:

```sh
cargo bench --locked -p binary-jolt-bench-prod --bench real_programs -- \
  --profile rv64i-public --log-t 20 --threads 8
```

[Benchmarks](benchmarks.md) lists the other profiles and options.

## The host flow

A host program makes the same calls as the harness, in this order.

1. **Admit a registration row.** The host passes the row's bytes and a `DescriptorPolicy` to
   `Admission`. The row fixes the ISA configuration, the program mode, the hash suite and the
   allowed sizes. Every prover and verifier object built afterwards carries this row.
2. **Decode the guest ELF** under the row's ISA configuration. This gives the bytecode, the initial
   memory image and the entry PC.
3. **Build the prover's preprocessing** (`ProverPreprocessing`) for the program under the row. For a
   committed program, this step commits the program once.
4. **Run the guest** on its inputs and any advice. The run gives the execution trace and the public
   `Statement`: the memory layout, the inputs, the outputs and the panic flag.
5. **Prove.** The host builds the witness from the trace, and `prove` returns the proof bytes.
6. **Verify.** The verifier builds its own `VerifierPreprocessing` and `Statement` from data it
   trusts, and `verify` checks the proof bytes against them.

[Configurations and proof profiles](configurations.md) explains each choice and what the verifier
must hold. [Guests and the ISA](guests.md) explains how to write and build a guest.

## Cargo features

- `test-utils` compiles test fixtures, extra benchmark rows and the `experimental` descriptor
  policy, which admits rows that no soundness analysis covers. Never enable it in a verifier that
  you rely on.
- `trace-timing` records the prover's spans for profiling.
- `cuda`, on `binary-jolt-cuda`, builds the CUDA kernels and the device runtime.

## Run the tests

```sh
cargo nextest run --locked -p binary-jolt-verifier --features test-utils
```

The prover's suite (`-p binary-jolt-prover --features test-utils`) proves many programs and takes a
long time on a laptop. Select tests with a filter expression, such as `-E 'test(/name/)'`.

## Build the CUDA prover

The CUDA prover needs Linux and CUDA 13.3 or newer, the first release with the carry-less
multiply-add instruction it uses. It runs on GPUs of compute capability 8.9 (RTX 4090), 10.0 (B200)
and 12.x (RTX 5090, RTX PRO 6000, GB10).

```sh
cargo build --locked --release -p binary-jolt-cuda --features cuda
```

A proof from the GPU is byte for byte the proof the CPU prover would produce. Before any device
work, the CUDA prover checks that one of its plans admits the statement, and a refusal names the
missing capability. [CUDA backend](../implementation/cuda.md) describes the design.

## In the code

The `binary-jolt-bench-prod` crate is the maintained example of the host flow. The prover's entry
points are `prove` and `ProverPreprocessing` in `binary-jolt-prover`. The verifier's are `verify`,
`VerifierPreprocessing` and `Statement` in `binary-jolt-verifier`, whose `admission` module holds
the shipped registration rows and the descriptor policies.
