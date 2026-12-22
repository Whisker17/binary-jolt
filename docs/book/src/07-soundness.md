# Soundness parameters

Every phase of every transcript that a release verifier admits has a per-query error of at most
\\(2^{-128}\\) after grinding, and every admitted single proof reaches at least 127.133 bits of
average-case security. Flat continuations in a certified profile reach the same level. Recursive
roots and the shared Keccak-f permutation have no certified level.
[Soundness proofs](security/proofs.md) says where each result is proved.

## Threat model

**Untrusted.** Every proof byte is adversarial, and so is everything the prover runs, including the
tracer and the CPU and CUDA kernels. A faulty kernel can make an honest prover fail but cannot make
the verifier accept a false statement. Within the admitted row, the prover also chooses the RAM
size, the declared record capacities and integer counts, and every grinding nonce.

**Trusted.** The verifier code, its preprocessing and the admitted descriptor are trusted. The
preprocessing holds the public program or a program key, and a key binds a program only if the
verifier, or a pipeline it trusts, derived the key from that program. A descriptor is trusted only
after admission accepts its bytes. The caller supplies the inputs and outputs that the proof is
checked against.

**Model.** The Fiat–Shamir duplex is a uniformly random permutation \\(\psi\\) on 200-byte states,
with a 128-byte rate and a 72-byte capacity. Merkle trees use an independent random function \\(S\\)
with 256-bit outputs. The adversary is classical and unbounded in computation, and it is measured by
its \\(t_\psi\\) queries to \\(\psi\\) or \\(\psi^{-1}\\) and \\(t_S\\) queries to \\(S\\). It
chooses the statement, the declarations and the parameter set adaptively among those the verifier
accepts. In the deployed system both oracles are built from Keccak-f[1600], so their independence is
an assumption.

**Not covered.** Proofs are not zero knowledge ([Zero knowledge](future/zero-knowledge.md)), and
quantum adversaries are not treated. The program is fixed before the adversary runs. If the
adversary also chose it, the binding of the program and key digests would be a separate obligation.
The levels are lower bounds from the theorems, and no attack is claimed to reach them.

## Security target

The release target has two parts.

- **Per query.** Each hash query adds at most \\(2^{-128}\\) to the adversary's success probability.
  The paper calls this *128-bit security*.
- **Average case.** Following Kudinov, Wagner and Wambsgans, a proof system has \\(\kappa\\) bits of
  security if every adversary that makes \\(Q \le 2^\kappa\\) hash queries succeeds with probability
  at most \\(Q/2^\kappa\\). The release floor is \\(\kappa_{\mathrm{avg}} \ge 127.133\\).

## The bound

The paper's theorem "Knowledge soundness" gives a straight-line extractor \\(\mathcal E\\) that
reads the proof and the record of queries. For an adversary that outputs \\((x, \pi)\\), with
\\(w\\) the output of \\(\mathcal E\\),

\\[
\Pr\bigl[V(x, \pi) = 1 \wedge (x, w) \notin \mathcal R\bigr]
\le \eta \cdot (t_\psi + t_S) + F_V + \delta .
\\]

- **Round errors.** Challenge \\(j\\) has error \\(\varepsilon_j\\): the probability over a uniform
  draw that it takes a doomed transcript to one that is not doomed.
- **Per-query error.** Before challenge \\(j\\) the prover must pass a grinding check of \\(g_j\\)
  bits, so one attempt succeeds with probability at most \\(\eta_j = 2^{-g_j}\varepsilon_j\\), and
  \\(\eta = \max_j \eta_j \le 2^{-128}\\).
- **Completion error.** The verifier's own pass leaves a doomed transcript with probability at most
  \\(F_V = \sum_j \varepsilon_j \prod_{l \ge j} 2^{-g_l}\\): each error is filtered by its own site
  and every later one.
- **Hash term.** Let \\(T_\psi\\) and \\(T_S\\) count the queries of the adversary, the verifier and
  the preprocessing. Let \\(r\\) bound the Merkle roots whose last byte lies in one rate block,
  and let \\(M = r\\,(t_\psi + K) + h\\), where \\(K\\) counts the verifier's rounds and \\(h\\) the
  roots that preprocessing supplies. With \\(N_\psi = T_\psi + (b - 1) M\\) for phases of at most
  \\(b\\) rate blocks,

  \\[
  \delta = \frac{N_\psi^2}{2^{1600}} + \frac{N_\psi (N_\psi + 1)}{2^{576}} +
  \frac{1.5\\, T_S^2 + T_S M}{2^{256}} .
  \\]

When the adversary chooses the parameter set or the declarations, every count, \\(\eta\\) and
\\(F_V\\) is the maximum over those the verifier accepts. The prover binds its declaration before
any challenge depends on it, so repeated declaration trials cost queries that \\(\eta \cdot t\\)
already counts, and the bound has no multiplier for the number of declarations.

**The level.** The planner evaluates the bound as a function of the adversary's queries \\(q\\) and
a bound \\(v\\) on the verifier's hash work:

\\[
B(q) = \eta q + F_V + c\\,(q + v)^2,
\qquad
c = \frac{3}{2^{257}} + \frac{1}{2^{504}} .
\\]

The first part of \\(c\\) is the Merkle term \\(c_r/2^{256}\\), where \\(c_r\\) is the adversary's
best split of its queries between \\(\psi\\) and \\(S\\): \\(c_r = 3/2\\) for \\(r \le 3\\) and
\\(c_r = r^2/(4r - 6)\\) above, which makes the term \\(16/(5 \cdot 2^{257})\\) at \\(r = 4\\). The
second part covers both duplex terms when phases have at most ten blocks, and longer phases use
\\(b^2/2^{511}\\) instead. Because \\(B(q)/q\\) is convex, two endpoint checks decide the level:
\\(Q \cdot B(1) \le 1\\) and \\(B(Q) \le 1\\) give \\(B(q) \le q/Q\\) for every \\(q \le Q\\), and
\\(\kappa_{\mathrm{avg}} = \log_2 Q\\) for the largest such \\(Q\\).

At \\(\eta = 2^{-128}\\), the terms \\(\eta Q\\) and \\(3Q^2/2^{257}\\) sum to about 1 at
\\(Q = 2^{127.133}\\). The collision term of the 256-bit Merkle hash therefore sets the level, which
is insensitive to \\(F_V\\) and \\(v\\) in the certified ranges. Under this bound no proof with a
256-bit Merkle hash reaches 128 average-case bits.

## How the error terms combine

Each challenge's error comes from the Schwartz–Zippel lemma over
\\(\mathbb F = \mathbb F_{2^{128}}\\) or \\(\mathbb F_q\\), or from the opening analysis. The Keccak
GKR draws its product points outside every proper subfield, a set of \\(2^{128} - 2^{64}\\)
elements, and its check against RAM is part of its tables' link point.

| Challenge | Error before grinding |
| --- | --- |
| Sum-check round of degree \\(d\\) | \\(d/2^{128}\\) |
| Zero-check point of \\(v\\) coordinates; batching coefficients | \\(v/2^{128}\\); \\(1/2^{128}\\) |
| Round that also draws a coordinate of a mirror point or of \\(r_3\\) | \\(\max(d, 2)/2^{128}\\) |
| Output point, for RAM exponent \\(a\\); register-read coefficients | \\(a/2^{128}\\); \\(1/2^{128}\\) |
| Family link with \\(2^m\\) records and \\(2^t\\) cycles | \\(\max(m + 1, t)/2^{128}\\) |
| Keccak GKR round of degree \\(d\\); its product point | \\(d/2^{128}\\); \\((d + s)/(2^{128} - 2^{64})\\), \\(s = 1\\) when shared with BitZ |
| BitZ prime; round over \\(\mathbb F_q\\) | \\(\varepsilon_{\mathrm{prime}}\\); \\(d/q\\) |
| Opening phases | paper, "Round-by-round soundness of the opening" |
| Commit samples of a RAM snapshot | \\(e_s \le 2^{-176}\\) |

For a shared table, \\(m\\) is the ceiling of the base-two logarithm of the sum of declared
capacities. M, Xgf128 and Zbc each use one exponent across their instruction classes.
Each Xbigint class has its own exponent. A [linear gather](05-layout.md#virtual-operands-and-memory-ports)
alone costs \\(1/2^{128}\\) before grinding, even when a claim combines several sources.
Its six word-bit rounds have degree 2.

Each binary multiplication family contributes a degree-three product check to the
constraint batch. The verifier checks the committed product term separately in the
reduction batch. This split binds the result even if a prover changes both product
terms by the same field element.

For each binary family the verifier draws an \\(m\\)-coordinate membership point and
five independent coefficients \\(\lambda_c\\) for the two operands, the virtual product
term and the two membership claims. With no intervening prover message these draws
form one phase of loss \\(m+1\\). If slot routing follows directly, the same phase includes
the lane challenges and slot multipliers. The gather then contains products
\\(\alpha\lambda_c\\), raising the bound to \\((m+2)/2^{128}\\). A nonce for the next
binary family or a straddling access separates the earlier gather from slot routing.
The verifier checks at least one grind bit for each binary gather, even when \\(m=0\\),
so a singleton always starts a new phase.

A straddling access uses a record point of dimension \\(m\\) and six more coordinates
for a load or seven for a store. Its value check costs at most \\((m+7)/2^{128}\\).
The verifier charges this point once per occupied load or store family before slot routing.
The last family's three gather coefficients share a squeeze with the slot challenges.
The slot multiplier scales the gather, so their product has degree two. The verifier
charges \\(2/2^{128}\\) for that phase and checks a one-bit nonce after the term values.
When both families are present, the store value-point nonce separates the load gather
from this phase. The load gather alone has loss one.
The levels below apply to the audited routes and do not certify replacement proof bodies.

Phases compose in transcript order. Write a sequence of phases as pairs \\((g_j, \varepsilon_j)\\)
and \\(G(B)\\) for the total grinding of a sequence \\(B\\). Then

\\[
\eta(A \cdot B) = \max(\eta(A), \eta(B)),
\qquad
F_V(A \cdot B) = F_V(A) \cdot 2^{-G(B)} + F_V(B).
\\]

A segment with several realizations, such as a family section whose shape depends on the
declarations, is covered by an envelope with the largest \\(\eta\\) and \\(F_V\\) and the smallest
\\(G\\). The smallest \\(G\\) is the weakest filter that earlier segments can rely on, so the
envelope dominates every realization. For each cell of the soundness certificate (one configuration,
hash suite, program mode and route over a domain of sizes), the planner composes the phases of every
realization from replays of real proofs, rounds \\(F_V\\) up to a multiple of \\(2^{-148}\\),
requires \\(v \le 2^{50}\\), and requires the level to reach 127.133 bits.

## Grinding

**The check.** A site of \\(g\\) bits, \\(1 \le g \le 25\\), reads one 64-bit nonce and rejects it
unless it is below \\(2^{g + 7}\\). The verifier absorbs the nonce, squeezes a check
word, requires its low \\(g\\) bits to be zero, and draws the phase's challenges from the bytes
after it. A zero-bit site reads no bytes. The nonce range makes an honest search fail with
probability about \\(e^{-128}\\).

**Who sets the difficulty.** The verifier fixes every difficulty from the statement and the admitted
schedule, never from the proof. A *forced* site grinds exactly enough to bring its phase to
\\(2^{-128}\\): a phase of loss \\(L\\) over \\(\mathbb F\\) takes \\(\lceil \log_2 L \rceil\\)
bits. A *traded* site, such as an opening site, trades grinding against proof size and verifier
work: the planner chooses its bits under a per-class cap, and the certificate checks
\\(\eta \le 2^{-128}\\). Sites over \\(\mathbb F_q\\) grind from the actual prime.

**The terminal site.** Each closing round of an opening has error \\(2/2^{128}\\) and a one-bit
site. The last closing round of a proof carries a four-bit site instead. Because it follows every
other challenge, it divides every term of \\(F_V\\) by 16.

**Phase loss.** A phase is a run of squeezes after one absorb, and it draws its challenges in
groups. A point of \\(n\\) coordinates has loss \\(n\\), or \\(2n\\) when two error events use it;
jointly drawn linear coefficients have loss 1; one \\(\gamma\\) whose powers weight \\(d + 1\\)
claims has loss \\(d\\). Each group lists the relations it enters, where a relation is a check whose
input claim is fixed before the phase. The loss of the phase is the largest, over its relations, of
the summed losses of the groups that enter that relation, and its error is at most its loss over
\\(2^{128}\\). The lemma "phase loss" in [Appendix D](appendix/proof-supplements.md) proves the rule
and states the conditions each use must meet.

The alternatives were to price each site by hand, which missed family phases that draw several
coordinates, to sum all group losses in a phase, or to take the largest sum over connected groups. A
sum can cross a power of two and add a bit. For a point of 5 coordinates in one relation, a point of
7 in another and a linear group in both, the rule gives loss 8 (3 bits), while both sums give 13 (4
bits). The rule needs no independence between relations. A missing relation in a group's list would
be unsound, while an extra one only raises the loss, and a replay audit checks every squeeze phase
of a proof against the rule.

**Malleability.** The prover returns the least passing nonce, so honest proof bytes are a function
of the statement and the witness. The verifier accepts any passing nonce in range. At most sites a
different nonce changes every later challenge, but the last closing nonce of the proof is followed
only by the last closing challenge and the final check, which an honest closing round passes at
every challenge value. Another passing nonce can replace it without changing another byte. Proof
bytes therefore do not identify a statement, and an application that needs an identifier should
derive it from the statement.

## Levels

| Object | Per query | Average case | Status |
| --- | --- | --- | --- |
| Single proof, public program (\\(v = 2^{21}\\)) | \\(2^{-128}\\) | \\(\ge 127.133\\) | certified |
| Single proof, committed program (\\(v = 2^{30}\\)) | \\(2^{-128}\\) | \\(\ge 127.133\\) | certified |
| Single proof with families (\\(v \le 2^{50}\\)) | \\(2^{-128}\\) | \\(\ge 127.133\\) | certified per cell |
| Flat continuation in a certified profile | \\(2^{-128}\\) | 127.133 | certified |
| Flat continuation under the capped opt-in | \\(2^{-128}\\) | none | not certified |
| Recursive root | none | none | heuristic |
| Shared Keccak-f permutation | none | none | not certified |

**Flat continuations.** The paper's theorem "Knowledge soundness of flat continuations" proves flat
continuations knowledge sound in the model above, without recursion. Its straight-line extractor
runs the single-proof backward pass on every certificate, which recovers each snapshot, and then on
every chunk. It reads each chunk's states from its `Bits` table, joins them at the cuts, pads the
RAM of every state with zeros to the largest chunk RAM, and repeats the final halt. The theorem
charges each adversary query once and bounds the probability that the flat verifier accepts while
the extracted states are not an execution of the statement by

\\[
(\eta + r\\, e_{\mathrm c})\\,(t_\psi + t_S) + C + \delta_{\mathrm{exec}},
\qquad
C = \max_i H_i + (N - 1)\\, e_s + e_{\mathrm{adv}},
\\]

where \\(H_i\\) is the completion error of session \\(i\\) among the \\(N\\) chunks and \\(N - 1\\)
certificates, \\(e_s\\) the sample error of a snapshot, \\(e_{\mathrm{adv}}\\) that of the genesis
advice and \\(e_{\mathrm c} = \max(e_s, e_{\mathrm{adv}})\\). The term \\(\delta_{\mathrm{exec}}\\)
is the single-proof \\(\delta\\) with the counts of all sessions together, plus
\\(N t_\psi / 2^{256}\\) for guessed seals.

The term \\(r\\, e_{\mathrm c}\\) comes from the sample points of snapshots and advice. A chunk
absorbs a root and its sample answers but not the points, which a separate commitment session
squeezes. The proof draws the points privately and early, keyed by the session kind, the metadata
and the root, and charges each failure to separate once. With \\(r = 3\\), the term adds at most
\\(3 \cdot 2^{-176}\\) per query, too little to change the level.

In \\(C\\), the maximum replaces a sum because an escape in one session must also pass the
terminal sites of the others, and the seals keep the verifier's own outputs from choosing which
sessions it completes ([Continuations and recursion](06-continuations.md)). The planner evaluates
the bound at \\(N = 2^{20}\\) for every advised continuation row and every \\(\log T\\) from 1 to 28,
and every quantity grows with \\(N\\). The sealed bound gives 127.133 bits, where a union bound over
all \\(2N - 1\\) sessions would give only 108.999.

The coefficient \\(3/2^{257}\\) holds for the whole run because \\(r = 3\\). A test replays every
session kind and continuation role, with and without advice. It finds at most three roots whose
last bytes lie within 128 bytes of each other, in a `Middle` chunk without advice, and at the
alignment that the duplex uses no rate block holds more than two. With \\(r = 4\\) the sealed level
would compute to about 127.10 bits.

The certificate prices the outgoing read rounds of every chunk except the last by the lemma "Joint
outgoing coordinate". The outgoing residual is affine in every address and bit coordinate, for the
scalar memory update and the memory ports alike, so a round of degree \\(d\\) costs
\\(d/2^{128}\\).

**Shared permutation.** The transfer from independent oracles to one Keccak-f permutation adds a
term \\(\Delta\\) that grows with the verifier's direct permutation calls and padded digest blocks.
No certificate yet bounds those per domain, so no level is certified for this step.

**Recursion.** The paper's theorem "Recursive aggregation" rests on a Fiat–Shamir instantiation
assumption and loses a factor of \\(2N - 1\\), up to 21 bits at \\(N = 2^{20}\\). No level is
certified.

## What release admission requires

Admission is the only way to admit a descriptor, and the release policy runs these checks in order:

1. The descriptor decodes canonically and its fields fall in a defined route
   ([Formats and epochs](08-formats.md)).
2. The soundness certificate covers it. Coverage requires the WHIR backend, trace parameter set 5
   (rate \\(1/2\\), shrink 2) and the current placement rule, and every declaration that the
   descriptor allows must lie inside one certified domain for its configuration, hash suite,
   program mode and route.
3. An advised multi-chunk row must also lie in a certified continuation profile.

Admission is a subset test of the descriptor's fields, never a check of its digest against a list.
The alternatives were a check of each declaration at statement time, a catalogue built from
parameters, and a list of approved digests. The subset test refuses an unsupported descriptor before
the verifier reads any statement, keeps the planner's search over schedules and levels out of the
verifier, and states what was certified in the descriptor's own fields.

The capped continuation opt-in keeps the coverage check but replaces the profile check by a
caller-chosen chunk cap. Its rows keep \\(\eta \le 2^{-128}\\) per phase but have no level for the
whole continuation. An experimental policy, which exists only in test builds, also admits
parameter-valid rows outside the certificate.

## In the code

`binary-jolt-planner` computes everything offline: the opening schedules, the native composition,
the family cells (`certify_cell`) and the continuation profiles, all in exact arithmetic. In
`binary-jolt-verifier`, the `grinding` module builds the phase table and applies the loss rule, and
the `admission` module holds `Admission`, `DescriptorPolicy` and the generated certificate.
`binary-jolt-transcript` implements the grinding check and the prover's nonce search.
