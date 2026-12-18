# binary-jolt-cuda

The CUDA prover for Binary Jolt. It runs the prover on an NVIDIA GPU and produces the same proof
bytes as the CPU prover. The book's [CUDA backend](../../docs/book/src/implementation/cuda.md)
chapter describes what runs on the device, the supported configurations, and the device memory plan.

## Requirements

- Linux and a CUDA toolkit of release 13.3 or newer, the first release with the carry-less
  multiply-add instruction that the field kernels use.
- One of the qualified devices: the B200 (`sm_100`), the RTX 5090 and RTX PRO 6000 (`sm_120`), or
  the GB10 (`sm_121`).

Without the `cuda` feature, the crate builds without a CUDA toolkit and exposes the same types,
and opening a device reports that no device exists.

## Build

```sh
cargo build --locked --release -p binary-jolt-cuda --features cuda
```

By default the build compiles kernel images for `sm_89`, `sm_100` and `sm_120`, plus PTX for
`compute_100` and `compute_120`, which also covers `sm_121`. To build fewer images, set
`BINARY_JOLT_CUDA_ARCHS` to a comma-separated subset of `sm_89`, `sm_100` and `sm_120`, for
example `BINARY_JOLT_CUDA_ARCHS=sm_120`. The backend refuses a GPU whose compute capability has
no image in the build.

## Supported configurations

The CUDA prover does not yet cover every configuration. It proves the production configuration
and several smaller ones, and it refuses an unsupported configuration before doing any device
work. The refusal names the missing capability.

## Tests and examples

The `conformance` and `bench` test targets need the `cuda` feature and a GPU:

```sh
cargo nextest run --locked -p binary-jolt-cuda --features cuda,test-utils
```

The `gpu_stage_audit` example plans the device memory for large proofs and times paired CPU and
GPU proofs stage by stage. Its `--budget-only` mode needs no GPU:

```sh
cargo run --locked --release -p binary-jolt-cuda --example gpu_stage_audit \
  --features test-utils -- --budget-only
```

The header of `examples/gpu_stage_audit/main.rs` lists its other modes.
