# Roadmap

Binary Jolt proves RV64I programs with up to six add-ons (M, Zicclsm, Zbc, Xgf128, Xkeccak and
Xbigint), and it splits long executions into chunks whose proofs the verifier checks one by one
([Configurations and proof profiles](../guide/configurations.md),
[Continuations and recursion](../06-continuations.md)). Four directions would extend what a
guest can run, what a proof hides, which hash functions are cheap to prove and how many proofs
one proof can replace. Each of the next four chapters takes one direction, giving its rationale
and design decisions before the proposed design. [Other open items](open-items.md) collects the
smaller directions.

## Four directions

### Atomic, compressed and system instructions

Stock RISC-V toolchains and the upstream Jolt guest runtime emit atomic memory operations (RV64A),
compressed instructions (Zca), machine-mode CSR accesses (Zicsr) and the ECALL and MRET
instructions of a trap path. Binary Jolt rejects all of them, so guests must be built without
them, and stock binaries and the upstream runtime cannot be proved. The proposed design keeps one
cycle per instruction. Each atomic or CSR instruction becomes one row with a record in a new
read-modify-write family, and ECALL and MRET become native rows checked by a new trap family. Both
families reach memory through the single-cycle ports that the precompile families use, and the
machine-mode registers live in a page of RAM below the guest's memory. Compressed instructions run
on a halfword bytecode grid that only programs with compressed code use. An empty family adds no
header bytes, so a program that uses none of these instructions should pay little, though no cost is
measured yet. [Atomic, compressed and system instructions](isa.md) gives the design.

### Zero knowledge

Binary Jolt proofs are not zero knowledge: their sum-check messages, claimed evaluations, opened
Merkle leaves and several header fields depend on the execution and the untrusted advice. The
proposed mode reveals only the public statement and the proof's shape, at an estimated 1.5% to 4%
more proof bytes. It combines the ZK sum-check and ZK WHIR of Chiesa, Fenzi and Weissenberg, the
trace-based ZK bit packing of Frigo and shelat and the pads of MORPS, and adds integer pads for
BitZ's prime-field arithmetic. Characteristic 2 rules out some masks designed for prime fields, so
the choice of constructions matters. [Zero knowledge](zero-knowledge.md) gives the design.

### More precompiles

Keccak-f[1600] is the only hash function that Binary Jolt proves natively
([Precompile families](../04-families.md)). SLH-DSA with SHA-2, the SHRINCS signature proposed for
Bitcoin, the Bonsai signature proposed for Zcash and the EVM's SHA-256 and BLAKE2b precompiles all
need other hash functions, which a guest computes in software at thousands of cycles per
compression: one SLH-DSA-SHA2-128s verification spends about 7.0 million cycles on compressions.
The proposal adds precompiles for SHA-256, SHA-512, BLAKE2s, BLAKE2b and BLAKE3, each proved by its
own GKR circuit over the 128-bit binary field. For SHA-256 this commits about 130 times fewer
bits than software. It needs a GKR prover and verifier for general layered binary circuits.
SHA-256 comes first, then BLAKE2s and BLAKE2b. The chapter also proposes two Keccak flavours that
serve as a truncated-hash instruction for hash chains. [More precompiles](precompiles.md) gives
the design.

### Recursion and signature aggregation

A flat continuation's bundle grows linearly with the execution. Recursion replaces it with one root
proof: a Node guest runs the Binary Jolt verifier on child proofs, and a tree of Node proofs ends
in one root. An experimental CPU prover and root verifier exist, but the release admits flat
continuations only, and no recursive security level is certified. The proposed work closes the
soundness obligations, sets one measured row budget per child, makes the guest verifier cheaper
and adds a fixed-shape codec with a two-digest statement. The same machinery aggregates
hash-based signatures such as leanXMSS and leanSPHINCS, with the signatures as untrusted advice
and the sorted claim list as the statement. [Recursion and signature aggregation](recursion.md)
gives the design.

## Status

A **proposed design** has its decisions and details written and is ready to implement once its
dependencies land. A **sketch** has a known approach and main costs, but its design or proof is
incomplete. An **idea** has a rationale and no design. The verifier accepts one format at a time,
so items marked "format change" ship together in a new format version
([Formats and epochs](../08-formats.md)).

| Item | Status | Depends on | Chapter |
|---|---|---|---|
| Port extensions and a system page in RAM | Proposed design | Format change | [ISA](isa.md) |
| Atomic and CSR instructions through a read-modify-write family | Proposed design | Port extensions, system page | [ISA](isa.md) |
| ECALL and MRET as native trap rows | Proposed design | Port extensions, system page | [ISA](isa.md) |
| Compressed instructions on a halfword grid | Proposed design | Format change | [ISA](isa.md) |
| Zero-knowledge proofs | Sketch | Format change | [Zero knowledge](zero-knowledge.md) |
| A GKR prover and verifier for layered binary circuits | Sketch | None | [Precompiles](precompiles.md) |
| SHA-256, BLAKE2s and BLAKE2b compressions | Proposed design | Layered-circuit GKR, new add-on bits | [Precompiles](precompiles.md) |
| SHA-512 and BLAKE3 compressions | Proposed design | SHA-256 and BLAKE2s circuits | [Precompiles](precompiles.md) |
| Two Keccak flavours, including a truncated-hash instruction | Proposed design | Format change | [Precompiles](precompiles.md) |
| Keccak flavours with 2-word outputs or output feedback | Sketch | The one-block flavour, packing of unequal Keccak partitions | [Precompiles](precompiles.md) |
| Recursion soundness obligations and guest conformance | Sketch | None | [Recursion](recursion.md) |
| One child budget, enforced by a profiling job | Proposed design | A profile of the current guest | [Recursion](recursion.md) |
| Cheaper guest verification | Sketch | None | [Recursion](recursion.md) |
| A fixed-shape codec and a two-digest statement | Proposed design | None | [Recursion](recursion.md) |
| Recursion on by default | Sketch | The obligations, certified flat profiles, a verifier-work certificate | [Recursion](recursion.md) |
| Chunk proving on the GPU in recursive runs | Sketch | None | [Recursion](recursion.md) |
| Wrapping, mixed children and streaming | Idea | One child budget | [Recursion](recursion.md) |
| Signature aggregation trees | Sketch | Recursion on by default | [Recursion](recursion.md) |
| New Xbigint operations, variable moduli and a 384-bit tier | Sketch | Format change | [Other](open-items.md) |
| BitZ planner gates | Sketch | None | [Other](open-items.md) |
| Device proving of the remaining configurations | Sketch | None | [Other](open-items.md) |
| Segment expansion on the GPU | Proposed design | None | [Other](open-items.md) |
| Memory tiers, a router-entry cap and several GPUs | Sketch | None | [Other](open-items.md) |
| Keccak tables that are not a power of two | Idea | Format change | [Other](open-items.md) |
| Porting the Lean development to the current format, and Lean proofs of paper results | Sketch | None | [Other](open-items.md) |
| Extending the executable Lean verifier, and differential testing | Proposed design | None | [Other](open-items.md) |
| Soundness model extensions and production-row inputs | Sketch | None | [Other](open-items.md) |
| Smaller format changes for prover cost | Sketch or idea | Format change | [Other](open-items.md) |
| Measurements that calibrate the cost models | Sketch | None | [Other](open-items.md) |
