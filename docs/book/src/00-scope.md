# Introduction

Binary Jolt is a zkVM for 64-bit RISC-V. A prover runs a guest program, an RV64I ELF that may also
use up to six add-on extensions, and produces a proof that the run halted with the claimed public
output.

Binary Jolt works over the binary field \\(\mathbb{F}\_{2^{128}}\\) and commits with the WHIR
polynomial commitment scheme. Its only cryptographic primitive is the Keccak-f[1600] permutation:
Merkle trees hash with SHA3-256 or Keccak-256, and the Fiat–Shamir transcript is a Keccak duplex
sponge. Because it relies on a hash function alone, Binary Jolt is a candidate for post-quantum
security.

This book describes [Epoch 1](08-formats.md), the first public format. The verifier checks
record declarations and supports [virtual operands](04-families.md) for M, Xgf128, Zbc,
Xkeccak, Xbigint and straddling loads and stores.

## Design in brief

Binary Jolt follows Jolt. It proves one trace ordered by time, checks registers, RAM and bytecode
reads with the Twist and Shout memory arguments, and links its tables with sum-checks instead of a
multiset bus. The soundness error of each link therefore grows only with the logarithms of the trace
and table sizes. The design rests on one rule: the prover commits a value only if no other committed
data determine it. Every other value is *virtual*, and one more sum-check reduces a claim about it
to claims about the data that determine it.

Over the binary field, bitwise instructions become simple relations on bits. One-hot vectors are
cheap to commit, and Keccak, built from the same bitwise operations, is cheap to prove. The whole
system, recursion included, can therefore rest on a standard hash.

- **One cycle per instruction.** Every RV64I instruction takes one cycle of 64 constraint rows, one
  per bit position. The adder commits no carries: the carries of \\(L + R = S\\) are the bits of
  \\(L \oplus R \oplus S\\).
- **Precompiles that commit only what is missing.** A precompile call takes one cycle plus one
  record in its family's table, and the record copies no operand that the trace or RAM holds.
- **Vectorized memory ports.** A record can read or write a block of consecutive RAM words in the
  cycle of its call. With ports, a Keccak-f permutation, a 256-bit modular multiplication and a
  misaligned access each take one cycle.
- **Multi-level BitZ.** Integer equations, such as those of RV64M, are checked modulo a random prime
  in the exponent of a generator of \\(\mathbb{F}\_{2^{128}}^\times\\), with proofs polylogarithmic
  in the witness size. Multi-level BitZ refines [BitZ](https://eprint.iacr.org/2026/2141).

## What a proof establishes

An accepted proof establishes an execution relation. The program that the verifier holds, started at
its entry PC on the statement's public input and on some advice, halts within \\(T = 2^t\\) cycles.
It halts at `jolt.success` if the statement's panic flag is 0, or at `EBREAK` if the flag is 1, and
at that halt the output region holds the statement's outputs. The prover declares the trace length,
the RAM size and each precompile table's capacity, and the verifier checks them against its admitted
registration row.

A continuation cuts a long run into chunks between any two cycles. Each chunk proof establishes the
relation for its chunk, from an incoming state that a committed RAM snapshot links to the previous
chunk. The verifier checks every chunk proof and the joins between them, or one proof of a recursion
tree that aggregated them ([Continuations and recursion](06-continuations.md)).

## Trust and threat model

The verifier trusts three inputs that it builds itself:

- An `Admission` of one registration row under a `DescriptorPolicy`. The row fixes the shape of
  every proof, from the hash suite and the ISA configuration to the allowed sizes.
- A `VerifierPreprocessing`: the program in the clear, or a `ProgramKey` that the verifier, or a
  pipeline it trusts, derived from the program.
- A `Statement`: the memory layout, the public inputs, the claimed outputs and the panic flag, and
  for a chunk, its continuation data.

The prover is the adversary. It chooses every proof byte, the untrusted advice and the declared
sizes, and it may evaluate the hash function as often as its budget allows, including to grind
proof-of-work nonces. Because the relation requires only that the advice fit its region, a guest
must check every property of the advice that it relies on.

## Security

Binary Jolt targets 128 bits of provable security. No level relies on a proximity-gap conjecture,
because WHIR runs in the Johnson regime. Where a round of the interactive protocol has a soundness
error above \\(2^{-128}\\), the prover must first find a proof-of-work nonce, which lowers the
success probability of each attempt to at most \\(2^{-128}\\). The protocol is therefore 128-bit
round-by-round knowledge sound. In the non-interactive proof, each hash query adds at most
\\(2^{-128}\\) to an adversary's success probability. Under the stricter average-case measure,
collisions of the 256-bit Merkle hash limit the certified level to 127.133 bits. Flat continuations
of up to \\(2^{20}\\) chunks keep the level of a single proof.

These levels hold against classical adversaries, in a model with independent ideal oracles for the
sponge permutation and the Merkle hash. [Soundness parameters](07-soundness.md) gives the model, the
error terms and the certified sizes, and [Soundness proofs](security/proofs.md) states the theorems.

## Scope

The implementation covers RV64I with any subset of the add-ons M, Zicclsm, Zbc, Xgf128, Xkeccak and
Xbigint, public and committed programs, untrusted advice, single proofs and flat continuations. It
ships a multi-threaded CPU prover, a CUDA prover and a standalone verifier. Some features of the
paper are missing or limited:

| Item | Status |
| --- | --- |
| Zero knowledge | Not implemented: a proof can reveal information about the trace and the advice ([Zero knowledge](future/zero-knowledge.md)) |
| Atomic, compressed, floating-point, CSR and privileged instructions | Not supported ([Atomic, compressed and system instructions](future/isa.md)) |
| Trusted advice | Not implemented |
| Recursive aggregation | Experimental, sound only under a heuristic instantiation of the hash functions, with no certified level |
| GPU proving | One GPU per proof, with the same proof bytes as the CPU prover ([CUDA backend](implementation/cuda.md)) |
| Formal verification | Lean states round-by-round knowledge soundness of the PIOP for RV64IM\_Zicclsm against the Sail RISC-V model, with every proof complete. For Zicclsm, the Lean model commits the straddle words, which the Rust protocol reads virtually ([Formal verification](security/formal-verification.md)) |

## How this book is organized

**Using Binary Jolt** covers building, guests, proof profiles and benchmarks. **Protocol** explains
the verifier, from the architecture to the proof and key formats. **Security** gives the soundness
parameters, the theorems and the Lean development. **Implementation** describes the crates, the
prover, tracing, the CUDA backend and the planners. **Future work** collects the designs not yet
implemented, and the appendices hold reference tables, the design decisions, proof supplements and
the [notation](appendix/notation.md).

To use Binary Jolt, continue with [Getting started](guide/getting-started.md). To audit or
reimplement a verifier, read [Architecture](protocol/architecture.md), then the Protocol and
Security parts in order.

Points and indices are least-significant-bit first, and sum-checks bind variables from low to high.
The book states theorems that the Binary Jolt paper proves and cites the paper's sections by name.
Where the book and the code disagree, the code is authoritative.
