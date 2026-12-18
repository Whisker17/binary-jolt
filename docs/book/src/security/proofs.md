# Soundness proofs

This chapter lists the soundness results of Binary Jolt, the assumptions each one needs, and where
each is proved. It contains no proofs. The paper's section "Security Analysis and Formal
Verification" proves the main chain. [Appendix D](../appendix/proof-supplements.md) proves the
statements that the paper does not contain or that the code makes differently. [Formal
verification](formal-verification.md) describes the part that Lean checks. [Soundness
parameters](../07-soundness.md) gives the threat model, the notation (\\(\varepsilon_j\\),
\\(g_j\\), \\(\eta\\), \\(F_V\\), \\(\delta\\)) and the levels.

## One proof

Three theorems, each building on the one before, bound the soundness of a single proof:

| Result | Paper | What it adds |
| --- | --- | --- |
| Theorem "The PIOP" | "The interactive protocol" | Over ideal commitments, completeness and round-by-round knowledge soundness with the error of each challenge |
| Theorem "The protocol with openings" | "The interactive protocol" | The WHIR openings replace the ideal commitments, and the extractor decodes the committed words round by round |
| Theorem "Knowledge soundness" | "Non-interactive knowledge soundness" | Fiat–Shamir with grinding: the bound \\(\eta (t_\psi + t_S) + F_V + \delta\\) |

**The PIOP.** The paper's argument is round-by-round: a transcript is *doomed* if some claim that
the verifier has yet to check is false, and each challenge ends doom with probability at most its
error. The protocol is perfectly complete, except with probability \\(12 \cdot 2^{-256}\\) per chunk
when the Keccak family is configured. Each extension adds its claims to the same argument:

- the precompile link and the memory ports: the lemmas "Link identities" and "Atomic projection of
  vectorized port calls" in the section "Precompile Design and Native Binary-Field Precompiles";
- the Keccak GKR, in the subsection "The Keccak GKR", which also derives the completeness error;
- RV64M and Xbigint: "Bad primes", "Correctness from the checks" and "Correctness of Xbigint" in the
  section "Integer Arithmetic: RV64M and Big-Integer Modular Arithmetic";
- committed programs, in the subsection "Committed bytecode": the verifier computes the PC on every
  row as a public function of its index, so the bytecode identity is the same as in public mode.

**The openings.** The section "The Polynomial Commitment Scheme" proves "Round-by-round soundness of
the opening" from the lemmas "Bridge", "Mutual correlated agreement", "Projection", "Johnson fold
round", "Samples" and "Positions and batching". The extractor comes from "Extraction from an
opening" and "Extraction from a slice join", and "Multi-table and two-request openings" covers a
committed program's static table and the snapshot certificates. The theorem holds for every schedule
that the planner certificate accepts. The certificate recomputes the hypotheses of every level in
exact arithmetic: the geometry, the list sizes, the combiner witness of each Johnson round, and each
phase's error after grinding.

**Fiat–Shamir.** The theorem "Knowledge soundness" models Keccak-f[1600] as an ideal permutation and
the Merkle hash as an independent random function. It assumes that the verifier recovers each phase
and its prefix independently of the phase's fresh bytes. The verifier meets this by computing every
phase, its challenge groups and its grinding bits from the statement and the admitted schedule
before it reads the proof body. The proof also needs the proof bytes to parse in exactly one way,
which the format gives ([Formats and epochs](../08-formats.md)).

**Adaptive declarations.** When the adversary chooses the parameter set, the theorem takes every
count, \\(\eta\\) and \\(F_V\\) as maxima over those the verifier accepts. Declared record
capacities follow the same rule: the prover binds its declaration before any challenge depends on
it, so a retried declaration costs queries that \\(\eta \cdot t\\) already counts. The planner
certifies each family cell under this rule.

## Results in Appendix D

The appendix proves the following, each for the form that the code uses:

- **Phase loss.** A phase that draws several challenge groups after one grinding site has error at
  most its loss over \\(2^{128}\\), where the loss is the largest summed loss of the groups that
  enter one relation. The paper uses the rule; the appendix states its conditions.
- **Opening details.** The affine-combiner bound of "Mutual correlated agreement" at the free
  threshold the planner records; the face batching of the static table, \\(128/2^{128}\\) for two
  faces and \\(127/2^{128}\\) for one; and the first-phase bounds of the two-request snapshot
  certificate.
- **Families.** Register-pair \\(\mathbb F_{2^{128}}\\) arithmetic, which the paper defines but does
  not prove correct.
- **BitZ.** Pricing a normalized equality-factored round at its quotient degree; challenges over
  \\(\mathbb F_q\\) that are not exactly uniform; the caps of the prime sampler, which affect only
  completeness and fail an honest run with probability at most \\(2^{-128}\\); shared draws across
  levels of multi-level BitZ; and one prologue draw for all comparisons and sign extensions.
- **Continuations.** The pad suffix; the chunk transition from a general initial state; the outgoing
  boundary residuals; the joint outgoing coordinate; the baseline union bound; the whole-run hash
  inventory; and monotonicity of the level in the chunk count.
- **Shared permutation.** The transfer from independent oracles to one Keccak-f permutation.

## Continuations

The theorem "Knowledge soundness of flat continuations" (section "Continuations") proves flat
continuations knowledge sound in the random-permutation model, without recursion. It assumes the
hypotheses of "Knowledge soundness" for every chunk and certificate. Its straight-line extractor
runs the single-proof backward pass on every certificate, which recovers each snapshot, and then on
every chunk. It reads each chunk's states from its `Bits` table, joins them at the cuts, pads the
RAM of every state with zeros to the largest chunk RAM, and repeats the final halt. The flat
verifier accepts while these states are not an execution from genesis with the statement's inputs,
outputs and halt with probability at most
\\((\eta + r\\, e_{\mathrm c})(t_\psi + t_S) + C + \delta_{\mathrm{exec}}\\) ([Soundness
parameters](../07-soundness.md) defines the terms). The theorem charges each adversary query once
and adds the largest completion error of one session, because seals make the set of sessions the
verifier completes depend only on the adversary's queries ([Continuations and
recursion](../06-continuations.md)).

The term \\(r\\, e_{\mathrm c}\\) comes from the sample points of snapshots and advice. A chunk
absorbs a root and its sample answers but not the points, which a separate commitment session
squeezes. The proof draws the points privately and early, keyed by the session kind, the metadata
and the root, and charges each failure to separate once. With \\(r = 3\\), the term is at most
\\(3 \cdot 2^{-176}\\) per query.

The paper reads each chunk as an instance of "The protocol with openings" for a transition from an
arbitrary incoming state, and Appendix D proves that reading and the boundary terms. The
certificate prices the outgoing read rounds of `First` and `Middle` chunks with the lemma "Joint
outgoing coordinate", which holds for the port memory interface as well as the scalar memory
update. The proof also relies on two properties of the transcript
([Transcript](../01-transcript.md)). First, the first phase of every session names its kind, an
execution binds its chunk index and a certificate its cut index. Second, a certificate absorbs both
requests and then both seals, the predecessor's first in each pair.

The hash coefficient depends on \\(r\\), the most Merkle roots whose last byte lies in one rate
block, not on the roots per move. The Merkle term is \\((1.5\\,T_S^2 + T_S M)/2^{256}\\) with
\\(M = r\\,(t_\psi + K) + h\\), and its coefficient is \\(c_r/2^{256}\\), with \\(c_r = 3/2\\) for
\\(r \le 3\\) and \\(r^2/(4r - 6)\\) above. A test of every session kind and continuation role finds
at most three, so \\(r = 3\\) and the certificate's \\(3/2^{257}\\) applies. At \\(r = 4\\) the
level would compute to about 127.10 bits.

## Shared permutation

The deployed system builds the duplex and both Merkle hashes from one Keccak-f[1600] permutation.
Appendix D's transfer theorem bounds the cost of replacing the two independent oracles with it by a
term \\(\Delta\\) that charges four events: the transfer itself, a hit on a reserved capacity, a
collision of session identities and the switch from a random function to a random permutation. The
paper assumes independent oracles and does not contain this step. A numerical level needs a
certified bound on the verifier's direct permutation calls and padded digest blocks for each
verifier domain, which no certificate yet states.

## Recursion

The section "Recursive aggregation" reduces the soundness of a recursive root to two properties:

| Result | Kind | Content |
| --- | --- | --- |
| Lemma "Receipts compose" | Exact | If every node halts successfully on its advice and the root receipt covers all chunks from genesis to the halt, the chunk proofs and certificates in the leaves pass every check of the flat verifier |
| Assumption "Instantiated knowledge soundness" | Heuristic | The bounds of "Knowledge soundness" and "Knowledge soundness of flat continuations" survive instantiation with Keccak-f[1600] and the Merkle hashes, with time counting hash evaluations |
| Theorem "Recursive aggregation" | Conditional | Under the assumption, the root verifier accepts a false statement with probability at most \\((2N - 1)\varepsilon_{\mathrm{ks}}(t') + \varepsilon_{\mathrm{flat}}(t') + \varepsilon_{\mathrm{key}}(t')\\) with \\(t' = t + (2N - 1)p\\) |

The theorem also assumes that two programs rarely share a key and that the node program implements
the node algorithm, which only tests check. The paper names its limits: the assumption is a form of
the Fiat–Shamir heuristic that fails for some protocols whose proven computation evaluates the hash
function, though no such attack on Binary Jolt is known, and the factor \\(2N - 1\\), from
extracting one node at a time, costs up to 21 bits at \\(N = 2^{20}\\). Binary Jolt therefore
certifies no level for recursive roots.

## Coverage

| Result | Proof |
| --- | --- |
| The PIOP for RV64I, RV64IM, RV64I_Zicclsm and RV64IM_Zicclsm over ideal commitments | Lean against Sail, with a Zicclsm model that commits the straddle words ([Formal verification](formal-verification.md)) |
| Precompile families: Zbc, Keccak, \\(\mathbb F_{2^{128}}\\) and big-integer arithmetic | Paper and Appendix D |
| The opening and the protocol with openings | Paper and Appendix D |
| Fiat–Shamir with grinding; flat continuations | Paper and Appendix D |
| Shared permutation | Appendix D, with no level |
| The node program implements the node algorithm | Tested only |
| The Rust verifier implements the protocol | Tested against the executable Lean verifier |
