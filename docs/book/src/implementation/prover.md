# Prover kernels and adapters

Most of the prover's time goes into sum-checks over tables of bits. The prover keeps those bits
packed in machine words until a round needs field elements, and it takes every formula from the
verifier crate, so a prover change cannot silently change the protocol. This chapter describes
how `binary-jolt-prover` and `binary-jolt-kernels` are organized, which optimizations matter, and
how the output stays deterministic.

## Layers

The prover splits each batch of sum-checks into four layers.

- **Relations.** `binary-jolt-verifier` defines each batch's members, claims, points, degrees and
  transcript order ([PIOP relations and constraint system](../protocol/piop.md)). The prover
  imports these definitions and never restates them.
- **Stage driver.** The driver runs one batch. It prepares each member, runs the batched
  sum-check, publishes the outputs, and compares the final claim with the value the verifier's
  formula predicts. A kernel bug therefore surfaces as a prover error, not as a proof the
  verifier later rejects.
- **Adapters.** An adapter, one per member, implements upstream Jolt's kernel-preparation trait. It
  reads the witness and the proof state and builds a core at the dimensions and points of the
  verifier's relation instance.
- **Cores.** A core in `binary-jolt-kernels` computes round messages from packed tables and
  returns the member's final values. It knows tables and points, not relations.

A separate trait, `ProvingBackend`, decides where each batch runs. Its default methods run the
CPU stages, and a device backend overrides the batches it implements
([CUDA backend](cuda.md)).

## Proof flow

A call to `prove` follows the verifier's stage order
([Layout and stage order](../05-layout.md)), since both sides derive their challenges from one
transcript. It binds the proof preamble and commits the table `Bits` with WHIR. It proves the
Keccak permutations with GKR and the integer records with BitZ, then runs the core batches.
Finally it folds the sheets of `Bits` into one claim and opens it with WHIR, jointly with the
static program table when the program is committed. Each round's coefficients and each grinding
nonce go to the output stream as the batch runs.

## The packed witness

The witness has two parts. The committed table `Bits` has one 256-bit row, four 64-bit words, per
cycle in each sheet. The replay columns hold words that only the prover reads: the source register values, the
destination value before the write, the RAM doubleword read, the next program counter, and the
increment, which is the XOR of the old and new value of the register or RAM word written. Zicclsm
adds two delayed words. A packed digit word per cycle holds the small indices: address chunks,
position digits, the instruction variant, the flags and the register numbers.

Every witness constructor replays the execution from its initial state and compares each
cycle's facts with the replayed registers and RAM. The first difference is a typed error naming
the cycle, the field and both values. The replay runs in parallel yet matches a sequential replay,
including which error it reports. A first pass summarizes each block of cycles as the XOR of the
increments it applies to each register and RAM word. A serial pass over the summaries gives each
block its entry state, and a parallel pass replays every block from that state, checks it and
writes its rows. The witness does not check the instruction constraints or the public outputs.
The proof does.

## Sum-check in characteristic 2

Every core binds the lowest variable first and returns the round polynomial in monomial
coefficients. Characteristic 2 rules out evaluating at the integers \\(0, 1, 2, \dots\\), so the
cores evaluate at the nodes \\(0, 1, X, X+1, X^2, \dots\\) of \\(\mathbb{F}\_{2^{128}}\\) and convert
with fixed interpolation matrices, with no inversion at run time. Binding a pair of table entries
\\((a, b)\\) at \\(r\\) costs one multiplication: \\(a + r(a + b)\\).

## Optimizations that matter

**Bits become field elements late.** A core sums out the bit and position variables before any
cycle variable, so its first dense table has one field element per cycle, not one per bit. The
outer core runs the row rounds of the Spartan zero-check on packed lane words: early rounds
accumulate byte or nibble buckets and later rounds use window lifts. Only the cycle rounds run on
dense field tables. Digit columns stay as small indices and are read through lazily folded one-hot
tables from upstream Jolt.

**Lifts replace multiplications.** Many claims need \\(\mathrm{lift}(W, p) = \sum_{i<64} W_i \\,
\mathrm{eq}(p, i)\\), an \\(\mathbb{F}\_2\\)-linear map applied to a 64-bit word \\(W\\). The kernels
evaluate it with one table lookup per byte of \\(W\\) and XORs, instead of 64 field
multiplications. The increment lift \\(U_j = \mathrm{lift}(\mathrm{Inc}\_j, r_{\mathrm{bit}})\\)
feeds the memory cores.

**Buckets.** Many passes add each cycle's weight into a bucket indexed by a byte or nibble of
packed data, then contract the buckets once per block. The work per cycle is one field addition
per byte or nibble, whatever its bits are.

**Scatter by destination.** A pass that adds cycle weights into bytecode rows partitions the
cycles by destination row range. Each worker writes one range, so no worker needs a private copy
of the row table.

**Memory checking without \\(K \cdot T\\) tables.** The register and RAM read cores bind address
variables before cycle variables. They write the value at address \\(k\\) and cycle \\(j\\) as the
initial value plus the earlier increments to \\(k\\), and never build the full address-by-cycle
table.

**Split equality tables.** Cycle rounds with an equality factor use Gruen's split form: the core
keeps two equality tables over half the cycle variables each and multiplies by the factor last.

**Fused cycle walk.** When the bytecode product, the RAM product and the one-hot mirror test use
compatible digits, the prover proves all three in one pass over the cycles per round.

**Column pass.** The final reduction needs the 256 column values
\\(C[y] = \sum_j \mathrm{eq}(r, j)\\,\mathrm{Bits}[y, j]\\). The column pass computes them from byte
buckets and two half-size equality tables. Continuation snapshots reuse it.

## Sharing work across batches

Batches pass tables to each other through the proof state, and each shared table has one producer
and one consumer. For example, `router.cycles` publishes the increment lift that the memory
batches consume. A consumer checks that the table was built at its own point. If the producer did
not run, the consumer builds the table itself, so a missing producer costs time but never changes
the proof. Precompile members join the core batches through per-batch queues, which fix their
transcript order.

## Determinism and memory

The proof bytes do not depend on the number of threads. Cycle ranges split at fixed points that
ignore the thread count. Partial sums combine by XOR, which is associative and commutative.
Grinding returns the least valid nonce.

Scratch memory is bounded per worker: each worker borrows at most one scratch array, and the
arrays merge by a tree of XORs. Large tables are freed on a background thread, so that freeing
one does not stall the next batch.

## Commitment, Keccak and BitZ provers

`binary-jolt-pcs` is the WHIR prover. It encodes `Bits` with an additive NTT that reads the rows
in order, without a transposition, and builds Merkle trees with the proof's hash suite. The first
opening round reads rows in their four-word form through \\(\mathbb{F}\_2\\)-linear lookup tables
instead of converting them to field elements. The query weights for the next level come from the
transposed transform. [Commitment](../02-commitment.md) specifies the scheme.

The WHIR commitment and verifier adapt code from
[leanVM](https://github.com/leanEthereum/leanVM), which credits flock-core and bolt-rs, and the
SIMD Keccak-f[1600] kernels adapt code from [Plonky3](https://github.com/Plonky3/Plonky3), both
under the MIT license. Each crate's third-party notices list the sources.

The Keccak GKR prover lives in `binary-jolt-keccak-gkr`. The BitZ prover lives in
`binary-jolt-prover` and runs before the core batches ([BitZ](../protocol/bitz.md)).

## Testing

Each core is tested on seeded synthetic traces against a dense oracle of its sum, which shares no
code with the packed cores. The prover's tests prove and verify end to end, compare golden proof
bytes, and tamper with proofs to check that the verifier rejects them.

## In the code

In `binary-jolt-prover`, the `prover` module holds `prove` and the placement trait
`ProvingBackend`, the `plane` module holds the witness `BinaryJoltWitness`, and the `backend`
module holds the adapter registry `BinaryJoltBackend`. The cores are in `binary-jolt-kernels`,
and the WHIR prover is `binary-jolt-pcs`.
