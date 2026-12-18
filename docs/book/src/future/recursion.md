# Recursion and signature aggregation

A flat continuation gives the verifier one proof per chunk and one snapshot certificate per cut,
so the bundle it checks grows linearly with the execution. Recursion removes that growth: a Node
guest runs the Binary Jolt verifier on child proofs, and a tree of Node proofs ends in one root
proof whose size does not depend on the number of chunks. The same machinery aggregates many
hash-based signatures into one proof.

An experimental prover handles executions of 2 to 256 chunks, and its root verifier refuses
unless the caller selects an experimental recursion policy
([Continuations and recursion](../06-continuations.md) describes the Node guest). The release
admits flat continuations only, and no recursive security level is certified.

## Why recursion

At \\(T = 2^{26}\\) a chunk proof is 683,304 bytes (measured), and each certificate adds roughly
0.2 to 0.5 MB. Flat verification costs about 4.4 ms per chunk plus one certificate check per cut.

| Execution | Chunks | Flat bundle | Flat verification |
|---|---:|---|---|
| \\(2^{29}\\) cycles | 8 | about 8.1 MB (projected) | about 45 ms (projected) |
| \\(2^{46}\\) cycles, the admitted maximum | \\(2^{20}\\) | about 1 TB (derived) | over 75 minutes (derived) |

A recursive root is one proof of at most \\(2^{26}\\) rows, whatever the chunk count, and the
prover can drop chunk proofs once a leaf has verified them.

Hash-based signatures are the conservative post-quantum choice, but a leanXMSS signature is 1,894
bytes and needs 112 Keccak-f[1600] calls to verify, and a leanSPHINCS signature is 5,646 bytes and
needs 829. Drake, Khovratovich, Kudinov and Wagner propose hash-based multi-signatures for
post-quantum Ethereum whose aggregate is a succinct proof
([ePrint 2025/055](https://eprint.iacr.org/2025/055),
[ePrint 2025/1332](https://eprint.iacr.org/2025/1332)), and
[leanVM](https://github.com/leanEthereum/leanVM) is a zkVM built for that task. A large set of
signatures needs a tree of proofs. Binary Jolt's leaf guests already verify leanXMSS, leanSPHINCS
and SLH-DSA, with one cycle per Keccak permutation.

## Design decisions

The design follows the paper's sections "Recursive aggregation" and "The verifier as a guest
program".

### The verifier runs as an ordinary guest

The Node is a RISC-V program that runs the native Rust verifier, with its hashing and field
arithmetic on single-cycle precompiles ([Precompile families](../04-families.md)). Running the same
code keeps one verifier, and guest conformance reduces to showing that the compiled guest enforces
the native checks. The cost is RISC-V overhead: in an earlier profile, only 13% of a large child's
rows went to the cryptographic core. SP1's compiled recursion machine, OpenVM's fixed verifier
circuits and MORPS's verifier tape each add a second verifier that must match the native one. If
the overhead cannot fit the child budget, a compiled verifier is the main fallback.

### One Node program, with its key in the context

A program cannot contain its own key, since the key is a digest of the program. Every Node
therefore reads the Node key from its public context and verifies child Nodes under that key. All
Nodes of one run share the context

\\[
\Gamma = (k_{\mathrm{prog}}, k_{\mathrm{node}}, \mathsf{io}, N, N_{\max}, \mathsf{prof}):
\\]

the proven program's key, the Node key, the memory layout and public input and output, the chunk
count and horizon, and the profile. The native root verifier rebuilds the context from trusted keys
and checks one Node proof against it. One key serves every depth and tree shape, where separate
leaf and join programs would double what the root pins.

### Interval receipts with ports

A Node outputs a receipt \\((\Gamma, [i, j], \beta_{\mathrm L}, \beta_{\mathrm R})\\): chunks
\\(i\\) to \\(j\\) pass every check of the flat verifier. Each port holds the machine state and
snapshot identity at its cut, or marks genesis or completion. A leaf verifies its chunks and every
certificate it touches. A join only requires each child's right port to equal the next child's left
port. Each certificate is therefore verified once. The paper's lemma "Receipts compose" proves this
composition.

### Any tree shape

The verifier accepts any ordered tree whose leaves cover consecutive runs of chunks and whose
internal Nodes have at least two children, and the soundness argument does not depend on the
shape.

| System | Leaf | Internal fan-in | The recursive verifier runs as |
|---|---|---|---|
| RISC Zero | one segment | 2 | a recursion circuit |
| SP1 Hypercube | one shard | up to 4 | compiled operations |
| OpenVM 2 | 4 application proofs | 3 | fixed verifier circuits |
| leanVM | raw signatures | up to 16, mixed with signatures | its aggregation program |
| Binary Jolt | 1 to 12 chunks | 2 to 4 | the native verifier as a guest |

### The security assumption

The flat theorems model Keccak-f[1600] as an ideal oracle, but a Node evaluates the concrete
permutation. The paper's assumption "Instantiated knowledge soundness" says that knowledge
soundness survives instantiating the oracles. Its theorem "Recursive aggregation" then bounds the
probability that the root accepts a false statement by

\\[
(2N - 1) \varepsilon_{\mathrm{ks}}(t') + \varepsilon_{\mathrm{flat}}(t') + \varepsilon_{\mathrm{key}}(t'), \qquad t' = t + (2N - 1) p,
\\]

with \\(\varepsilon_{\mathrm{ks}}\\) the extraction error of one Node proof,
\\(\varepsilon_{\mathrm{key}}\\) the probability that two programs share a key and \\(p\\) the
extractor's overhead per Node. The factor \\(2N - 1\\) costs up to 21 bits at \\(N = 2^{20}\\). SP1,
RISC Zero and OpenVM state assumptions of the same kind. The flat levels also treat the transcript
permutation and the Merkle hash as independent oracles, while the code computes both from one
permutation. The transfer to one permutation needs a certificate bounding the verifier's
permutation calls, and no admitted row has one yet ([Soundness proofs](../security/proofs.md)).

### Derived shapes and certificates

The Node derives each chunk's layout and BitZ schedules from public parameters, as the native
verifier does, so one Node key verifies every admitted chunk with no worst-case padding. For the
BitZ prime, the Node checks a Pocklington–Lehmer certificate from advice instead of 70
Miller–Rabin rounds per candidate, and draws every candidate in the native order, so it accepts
exactly when the native verifier does. The rule is to take advice only where a cheap check implies
the native result.

### One Node configuration and signatures as advice

The Node row uses a committed program, SHA3-256 Merkle trees and all six add-ons, so one Node key
covers every instruction the guest might execute. The CUDA backend proves this configuration
entirely on the device, and the recursion prover can prove Nodes with it.

The aggregation statement is a strictly sorted list of claims, each a public key and a message,
and the signatures are untrusted advice, as in leanVM. The verifier reads 72 bytes per claim
instead of every signature, which would be 3.4 MB for 1,300 leanXMSS signatures.

## Proposed work

### One child budget and cheaper guest verification

The code bounds children by two hand-set row costs, while an earlier profile measured a block chunk
at \\(\log T = 26\\) as a leaf child at 54.2M rows, ten times the base cost. The proposal replaces
both with one budget of 7,864,320 rows per child, so that
\\((2^{26} - 2^{22}) / 7{,}864{,}320 = 8\\) children of either kind fit in a Node, and adds a CI job
that fails when a child in a fixed corpus exceeds it.

In the earlier profile, shape derivation took 51% of a large child's rows and terminal weights 26%.
Reusing a derived shape cuts decoding a sibling child to about 0.4M rows. A canonicity certificate
for placement would replace the guest's search with a check, as the prime certificate did, which
saved 0.78M to 0.83M rows per child.

### A fixed-shape codec and a two-digest statement

The Node reads children in the native wire format, and its framed context is capped at 32 KiB, so
programs with larger public input and output cannot be recursed. The proposed codec gives the
guest word-aligned input of fixed shape, converted by an untrusted host. The guest checks exact
length and canonical values, and the transcript absorbs decoded values, never input bytes. The public statement becomes two
digests, of the statement and of the verifier key, which the guest recomputes from their fields.

### Closing the soundness obligations

Recursion stays off by default until these close: snapshot, PAD and cut conformance on every
admitted profile; unique parsing of session identifiers; complete pricing of every front-end phase
and resource; published leaf and Node profiles with the work model and extraction caps; and guest
conformance. Guest conformance needs evidence that every accepting path of the pinned guest
enforces the native checks, a decoder from each accepted child to an accepted flat proof, and
negative tests. A Lean model of the guest would be the strongest evidence
([Formal verification](../security/formal-verification.md)).

The lemma "Joint outgoing coordinate" charges a round of degree \\(d\\) at most \\(d/2^{128}\\) at
the sum-check coordinates that a chunk's outgoing memory checks share with its snapshot handoff. It
covers the current memory update, which adds every family's port writes:

\\[
D_j = \widetilde{\mathrm{RamRa}}(a, j) u_j + \sum_P A_P(a, b, j), \qquad u_j = \mathrm{Store}(j) \widetilde{\mathrm{Inc}}(b, j),
\\]

where \\(A_P\\) is the write of port family \\(P\\), plus a protected-value correction. The
outgoing residual stays affine in every address and bit coordinate.

### Wrapping, GPU proving and streaming

- **A one-chunk wrapper** could re-prove a proof under another hash suite or shrink the root. A
  pairing-based wrap would give up post-quantum security, so this design does not propose one.
- **GPU proving** covers Node proofs only: the recursion prover still proves the chunk proofs of a
  recursive run on the CPU.
- **Mixed children** would let a Node verify chunks and Node proofs together, and streaming would
  fold each leaf into the root as chunks finish.

### Signature aggregation

An aggregation tree reuses the Node with a different statement. The existing aggregation guest is
the leaf. An aggregation Node verifies child proofs, reads their claims from advice, merges the
sorted lists, rejects duplicates and outputs the digest of the merged list. A flat digest costs
about \\(72/136 \approx 0.53\\) permutations per claim per level, under 0.5% of one leanXMSS
verification, and the verifier computes it without knowing the tree.

## Costs

A tree over 256 chunks, with \\(b\\) chunks per leaf and arity \\(k\\), needs (derived):

| Leaf size \\(b\\) | Arity \\(k\\) | Leaf Nodes | Internal Nodes | Node proofs per chunk |
|---:|---:|---:|---:|---:|
| 2 (large chunks, current costs) | 4 | 128 | 43 | 0.67 |
| 12 (small chunks) | 4 | 22 | 9 | 0.12 |
| 8 (proposed budget) | 8 | 32 | 5 | 0.14 |

If a Node proof costs about as much as a chunk proof, the child budget decides whether recursion
adds two thirds or one seventh to the proving work of large chunks.

| Scheme | Keccak-f calls per signature | Cycles per signature | Signatures per \\(2^{26}\\)-row proof |
|---|---:|---:|---:|
| leanXMSS | 112.5 | 6,000 | about 11,000 |
| leanSPHINCS | 829.5 | 35,200 | about 1,900 |
| SLH-DSA-SHAKE-128s | 2,193 | 77,600 | about 860 |
| SLH-DSA-SHA2-128s | none | over 7.0M | at most 9 |

Signatures per proof are upper bounds from rows alone. leanVM merges two 1,300-signature leaves in
0.155 s into a 321.6 KiB proof on an M4 Max, and Binary Jolt's aggregation leaf is 15 to 23 times
slower than leanVM's ([Benchmarks](../guide/benchmarks.md)).

## Open questions

- The real child cost, since the code's constants and the earlier profile differ tenfold.
- Whether applications accept a minimum leaf size, which would lower the extraction loss.
- How recursion composes with zero-knowledge chunk proofs ([Zero knowledge](zero-knowledge.md)).
