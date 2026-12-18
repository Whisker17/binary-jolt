# Other open items

This chapter collects the future work outside the four main directions of the
[Roadmap](roadmap.md): extensions of BitZ and Xbigint, prover and GPU work, formal verification,
open protocol and soundness questions, and the measurements that the cost models still need.
Items that change proof or key bytes ship together in a new format version
([Formats and epochs](../08-formats.md)).

## BitZ and Xbigint

Xbigint proves MULMOD and INVMOD over five fixed 256-bit primes: the base and scalar fields of
secp256k1 and P-256 and the base field of BN254 ([Precompile families](../04-families.md)). BitZ
proves each as one integer equation, \\(AB = Qp + R\\) or \\(WB - 1 = Qp\\), with a slack word that
keeps the output canonical ([BitZ integer arithmetic](../protocol/bitz.md)).

- **New operations.** Candidates are in-place addition and subtraction with carry, ADDMOD and
  SUBMOD, scaling by a register, wide multiplication, modular fused multiply-add, a canonical
  square root and comparisons. Each needs its own instruction word, port order and relation. An
  operation that writes a register must bind its value to the proved result.
- **Variable moduli.** A caller would pass operand and modulus addresses in a descriptor in
  memory, read through a register-rooted port and checked against the addresses the data ports
  already commit. No descriptor word is then committed, at the price of two more degrees in that
  caller's port forms.
- **Wider integers.** BLS12-381 needs a 384-bit tier, and its extension fields need bounded
  quadratic equations over arrays of coordinates, with residual bounds of about 544 bits for the
  256-bit tier and 800 for the 384-bit tier. MODEXP for RSA-style moduli is a later tier. A
  big-integer register file would commit only each operation's output and advice, but needs its
  own memory argument and cut rule.
- **Cheaper encodings.** Direct modular division halves the division advice but needs a proof
  that the divisor is nonzero modulo \\(p\\). Canonical outputs through the existing comparator
  would replace the 256-bit slack word with two small digits. Each waits for measurements.
- **Planner gates.** The BitZ planner prices the auxiliary opening with a stand-in rather than an
  admitted schedule, caps the auxiliary rate at \\(2^{-8}\\) although rates \\(2^{-9}\\) and
  \\(2^{-10}\\) have checked schedules, and lacks operation and allocation counters for the
  prover's kernels ([Planners](../implementation/planners.md)).
- **M ranks longer than the trace.** Placement refuses a capacity vector whose M ranks exceed the
  cycle count, so rounding each class up its capacity ladder can refuse a run that would fit. Ranks
  split into windows of at most \\(T\\) would remove this limit.

## Prover and GPU

The CUDA backend proves single proofs, continuations and Node proofs entirely on the device, and
it refuses a statement that none of its plans admits ([CUDA backend](../implementation/cuda.md)).

- **Device parity.** Configurations and record families that no full device plan admits yet run
  at least partly on the CPU.
- **Segment expansion on the GPU.** The tracer runs the guest once on a serial scout and then
  expands segments in parallel on the CPU. A GPU backend would replay one segment per warp into
  shared-memory tiles and must write the same bytes as the CPU backend on a differential test of
  every opcode.
- **Memory tiers.** The device has one memory budget, sized for an RTX 5090. Tiers would let a
  smaller GPU prove smaller chunks, and a device ledger would overlap certificate work with the
  active chunk.
- **A router-entry cap.** A cap on router entries per chunk would bound the device's router
  arena directly, where the trace and BitZ sizes allow up to 7.2 GiB.
- **Several GPUs or concurrent sessions** need a divided device arena.
- **Chunk proofs of recursion on the GPU.** The recursion prover can prove Node proofs on the GPU,
  but it proves the chunk proofs of a recursive run on the CPU
  ([Recursion and signature aggregation](recursion.md)).
- **CPU prover work.** A lane evaluator that computes only the outer sum-check's inputs, a cheaper
  Keccak port reduction and witness encoding, and Keccak tables that are not a power of two. In one
  run, 44% of the Keccak records for 1,300 leanXMSS signatures were padding.

## Formal verification

The Lean development states completeness, round-by-round knowledge soundness and a path-error
bound for RV64I, RV64IM and their Zicclsm variants over ideal commitments, with a halting run of
the Sail RISC-V model as the witness ([Formal verification](../security/formal-verification.md)).

- **Porting to the current format.** The Lean model and the executable Lean verifier follow a
  different format version from the Rust verifier: their straddle records commit the two RAM words
  that a misaligned access touches, while the Rust verifier reads those words virtually. Porting
  both to the current format and its virtual straddle reads remains. No proof is owed, and the
  soundness theorem assumes a published bound on primes in an interval.
- **The executable verifier.** It covers public RV64I proofs without advice or hosted families,
  with a transparent opening in place of WHIR. Lean proves the WHIR verifier's kernels, Merkle check
  and wire format correct, but not yet the opening check that combines them. Extending the
  executable verifier to advice, record placement, the BitZ layout, integer placement and the WHIR
  opening remains.
- **Results proved on paper.** The precompile families of the full configuration, the WHIR opening
  with list decoding, the composition with the opening, Fiat–Shamir with grinding and flat
  continuations are proved by hand. Lean does not prove that the Node guest implements the
  recursion theorem's node algorithm, or that the Rust code implements the Lean protocols.
- **The Rust–Lean link.** CI regenerates Lean tables from Rust, compares fixtures and route
  tensors, and checks citations. These are tests on chosen inputs. Planned differential tests
  would run both verifiers on valid and mutated proofs and require the same verdict and first
  rejection reason.
- **The Sail link.** The relations define the initial Sail state from the admitted statement, whose
  program digest binds the entry PC. Lean proves that this state represents the machine's initial
  state and that every Sail run that fits the statement and its header has an honest table. The
  definition builds the state directly because Sail's own initialization fails an assertion under
  the pinned selection of model modules. A planned update to a later Sail model includes checking
  whether the theorems can then start from Sail's own initialization.
- **The fold-round bound.** The Johnson analysis uses a bound proved in leanVM's Lean development,
  whose statement has not been matched term by term to the lemma it supports.

## Protocol and soundness

The paper's theorem "Knowledge soundness" bounds the error of one proof by
\\(\eta (t_\psi + t_S) + F_V + \delta\\), where \\(\eta\\) is the largest per-query error after
grinding, \\(F_V\\) the completion error and \\(\delta\\) the collision term for the duplex
permutation \\(\psi\\) and the tree hash \\(S\\) ([Soundness parameters](../07-soundness.md),
[Soundness proofs](../security/proofs.md)).

- **Quantum adversaries.** The quantum versions of the ideal models are not treated.
- **Adaptively chosen programs.** Binding the program and key digests adds a term of order
  \\(t_D^2 / 2^{257}\\) for \\(t_D\\) digest evaluations, and an adversarial key means the static
  commitment need not hold a codeword.
- **One permutation.** The theorem treats \\(\psi\\) and \\(S\\) as independent, while the code
  computes both from one Keccak-f permutation. A separation proof exists for one verifier, but
  gives a level only with a certificate that the verifier's and setup's hash blocks fit its
  budget. No admitted domain has one, and the static setup tree alone exceeds \\(2^{30}\\) blocks at
  the largest static size.
- **Inputs for the production rows.** The squeeze-block bound, the number of squeeze phases, the
  absorbed bytes, the hash-query count and \\(F_V\\) are not yet fixed for the production rows,
  and the continuation completion floor needs its endpoint inequalities proved.
- **Trusted advice** would need a setup model with access to the advice commitment.
- **Opening schedules.** The schedule search covers only a registered grid, and no rule bounds a
  proof's total grinding time.
- **Lockstep chunk groups,** chunks that share challenges, would pay off only for memory
  footprints near \\(2^{28}\\) words. The variant has no design.

Several smaller changes would also change the format:

| Change | Effect |
|---|---|
| Bind the outer sum-check's cycle variables first | cheaper row rounds |
| A univariate skip in the outer sum-check | about equal prover time, 187 more field elements, so not recommended as is |
| Degree-aware pointer allocation and one-bit pointer tails | smaller M placements, if a better cost model confirms the gain |
| A joint degree rule for port products | a global degree cap of 14, with wider pointer digits |
| One concatenated Keccak GKR domain | a domain sized by the sum of the partitions, not twice the larger |
| Compacting retired wire identifiers | dense numbering |

## Measurements

Several cost models rest on estimates. The missing measurements are WHIR commit, open and verify
times with kernel unit prices and memory peaks; prover time, memory and verifier time for the
selected schedules; the CPU and device time of the BitZ prime grinding, up to 22 bits; the prover
cost of the M classes and hosted families; a fresh run of the signature benchmarks with signatures
as untrusted advice; and the overhead of certified capacity profiles against exact capacities.
