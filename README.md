# Binary Jolt

Binary Jolt is a post-quantum proof system for 64-bit RISC-V programs. It proves that an RV64I
program ran from its public input to its public output, with optional RISC-V extensions (such as M
for integer multiplication, division and remainder, and Zicclsm for misaligned memory access) and
precompiles (such as binary-field multiplication, hashing and modular arithmetic). The prover works
over the binary field F<sub>2<sup>128</sup></sub> and currently commits with the hash-based
[WHIR](https://eprint.iacr.org/2024/1586) polynomial commitment scheme, which assumes only a
standard hash function (SHA3-256 or Keccak-256).

Binary Jolt starts from [Magnetar](https://eprint.iacr.org/2026/2423), a zkVM by Srinath Setty at
Microsoft Research that originally supported RV64I and shares design principles with
[Jolt](https://github.com/a16z/jolt). Like Magnetar, Binary Jolt proves instruction execution
mostly with constraints over a binary field, not with lookups as Jolt does. Binary Jolt refines
Magnetar's RV64I design and adds new techniques for integer arithmetic (building on
[BitZ](https://eprint.iacr.org/2026/2141)), efficient precompiles and continuations.

**Binary Jolt proofs are not zero-knowledge.** A proof can reveal information about the execution
beyond its public input and output, so do not use Binary Jolt to prove computations on secret
data.

> [!WARNING]
> Binary Jolt is research code and has not been audited. The formal verification does not cover
> the Rust verifier. Do not use Binary Jolt to secure real value.

## Highlights

- **The full 64-bit RISC-V target:** RV64I with up to six add-ons: M, Zicclsm (misaligned loads
  and stores), Zbc (carry-less multiplication), and custom precompiles for
  F<sub>2<sup>128</sup></sub> multiplication, Keccak and SHA3 hashing, and 256-bit modular
  arithmetic for secp256k1, P-256 and BN254.
- **One cycle per instruction,** including every precompile call. The 64 constraints of a cycle,
  one per bit position, check every RV64I instruction. A precompile call adds one record to its
  family's table, and the record reads and writes blocks of consecutive RAM words in the call's
  cycle through [vectorized memory ports](docs/book/src/04-families.md#port-calls). With ports, a
  Keccak-f permutation, a 256-bit modular multiplication and a misaligned access each take one
  cycle.
- **Integer arithmetic in a binary field** with multi-level BitZ, a refinement of
  [BitZ](https://eprint.iacr.org/2026/2141). It checks the integer equations of RV64M and of the
  256-bit modular precompiles modulo a random prime, with proofs polylogarithmic in the witness
  size.
- **Keccak by GKR:** a single GKR checks all the Keccak-f permutations in a proof. It adapts
  [leanVM's Keccak GKR](https://github.com/leanEthereum/leanVM/tree/5bd58de304ed6b4525a59ebdcee6a79f19d83dff/crates/keccak_gkr).
- **Continuations** that split a long execution into chunk proofs checked against one statement.
- **A CUDA prover** for NVIDIA GPUs, next to the multithreaded CPU prover.

## Documentation

- **Paper:** *Binary Jolt: Fast Post-Quantum Proofs for RISC-V over Binary Fields*.
- **Book:** the [Binary Jolt book](docs/book/src/SUMMARY.md) specifies the protocol and the
  verifier. Its guide starts at [Getting started](docs/book/src/guide/getting-started.md) and
  shows how to write a guest in [Guests and the ISA](docs/book/src/guide/guests.md).
- **API documentation:** `cargo doc --no-deps -p binary-jolt-prover -p binary-jolt-verifier --open`.

## Quick start

You need Linux or macOS, [rustup](https://rustup.rs/) (the first Cargo command installs the
pinned toolchain), network access to GitHub, and [cargo-nextest](https://nexte.st/) for the tests.
On x86-64, set `RUSTFLAGS="-C target-feature=+avx2,+pclmulqdq"` before any Cargo command.

Build the prover, then prove and verify a small RV64I guest end to end with the benchmark harness:

```sh
git clone https://github.com/a16z/binary-jolt.git
cd binary-jolt
cargo build --locked -p binary-jolt-prover
cargo bench --locked -p binary-jolt-bench-prod --bench real_programs
```

The harness prints the time and memory of each step. [Benchmarks](docs/book/src/guide/benchmarks.md)
lists larger workloads, and [`binary-jolt-cuda`](crates/binary-jolt-cuda/README.md) explains GPU
proving. Run the tests with at least 8 GB of memory:

```sh
cargo nextest run --locked -p binary-jolt-verifier --features test-utils
cargo nextest run --locked -p binary-jolt-prover --features test-utils
```

## Security and formal verification

The verifier trusts its preprocessing and the caller's statement, and treats every proof byte as
untrusted ([threat model](docs/book/src/00-scope.md)). The [`BinaryJoltQed`](BinaryJoltQed/)
Lean 4 development proves that the RV64I constraints refine the
[Sail RISC-V model](third-party/sail-riscv-lean/) and states the protocol's knowledge soundness
over ideal commitments. [Formal verification](docs/book/src/security/formal-verification.md) lists
each result, its assumptions and the proofs that are still owed, and
[Soundness](docs/book/src/07-soundness.md) gives the security levels.

To report a vulnerability, follow [SECURITY.md](SECURITY.md).

## Citing Binary Jolt

```bibtex
@misc{binary-jolt,
  author = {Quang Dao and Alberto Centelles and Michael Zhu and Markos Georghiades and
            Andrew Tretyakov and Alexander Frolov and Justin Thaler},
  title  = {Binary {Jolt}: Fast Post-Quantum Proofs for {RISC-V} over Binary Fields},
  year   = {2026}
}
```

## Contributing

[CONTRIBUTING.md](CONTRIBUTING.md) describes the repository layout, the workflow and the checks.

## Acknowledgements

Binary Jolt builds on [Magnetar](https://eprint.iacr.org/2026/2423),
[Jolt](https://github.com/a16z/jolt), [BitZ](https://eprint.iacr.org/2026/2141),
[Twist and Shout](https://eprint.iacr.org/2025/105) and
[WHIR](https://eprint.iacr.org/2024/1586).
It adapts code from [leanVM](https://github.com/leanEthereum/leanVM), [flock](https://github.com/succinctlabs/flock),
[bolt-rs](https://github.com/bcc-research/bolt-rs) and [Plonky3](https://github.com/Plonky3/Plonky3),
and proofs from [jolt-qed](https://github.com/LayerZero-Labs/jolt-qed).
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) lists the adapted code and its licences.

## License

Binary Jolt is licensed under either of the [MIT License](LICENSE-MIT) or the
[Apache License, Version 2.0](LICENSE-APACHE), at your option. Copyright (c) a16z.
`BinaryJoltQed/BinaryJoltQed/Hart/` and `BinaryJoltQed/BinaryJoltQed/Refinement/M.lean` are under
the Apache License, Version 2.0, only.

## Disclaimer

_This code is being provided as is. No guarantee, representation or warranty is being made, express or implied, as to the safety or correctness of the code. It has not been audited and as such there can be no assurance it will work as intended, and users may experience delays, failures, errors, omissions or loss of transmitted information. Nothing in this repo should be construed as investment advice or legal advice for any particular facts or circumstances and is not meant to replace competent counsel. It is strongly advised for you to contact a reputable attorney in your jurisdiction for any questions or concerns with respect thereto. a16z is not liable for any use of the foregoing, and users should proceed with caution and use at their own risk. See a16z.com/disclosures for more info._
