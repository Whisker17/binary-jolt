# Planners

Many proof parameters come from planners, not hand-set constants. An
offline planner runs during development, and its output is checked into the repository as
generated tables that the verifier reads. An online planner runs inside both the prover and the
verifier on public statement data, so both derive the same plan and the proof carries none of it.
[Appendix B](../appendix/planner-tables.md) lists the generated tables.

| Planner | Runs | Decides |
| --- | --- | --- |
| WHIR schedule search | Offline | Level shapes, query counts and grinding for every WHIR opening |
| Committed-mode selection | Offline | How a committed-program proof opens its trace and static program table |
| Release certificates | Offline | Which descriptor rows and continuation profiles admission accepts |
| BitZ planner | Online | BitZ sizes, prime source, grinding, levels and auxiliary rate |
| Layout selection | Online | The committed layout and the placement of precompile families |

A WHIR schedule depends only on the parameter set, the opening's role and its size, so one table
covers every case. Planning offline keeps the search out of the verifier, which only reads the
table, and it lets a separate certificate check every row before release. The BitZ plan and the
layout depend on each statement's record counts, so they run online.

## WHIR schedule search

A WHIR opening needs a schedule: the geometry of each level, the query counts and every grinding
difficulty ([Commitment](../02-commitment.md)). `binary-jolt-planner` plans one row per opening
role and size: the trace for each parameter set, the static program table and the RAM snapshot.
For each row it searches for the schedule with the fewest expected proof bytes, then the fewest
grinding bits, such that every challenge phase has error at most \\(2^{-128}\\) after grinding.

The error of each phase follows the paper's opening lemmas. List sizes come from the Johnson
bound, and each fold round adds the mutual correlated agreement term of Chiesa, Weissenberg, Yogev
and Zheng ("Affine Combiners for Reed-Solomon Proximity Gaps", IACR ePrint 2026/2863), which the
planner evaluates exactly at a witness that the search finds and records. A phase of error
\\(\varepsilon\\) grinds the least \\(g\\) with \\(\varepsilon \cdot 2^{-g} \le 2^{-128}\\).

The planner computes with exact integers and rationals and uses floating point only to propose
starting points, so every machine produces the same tables.

### Cost

The planner models a schedule's expected proof bytes: the opened leaves and their deduplicated
authentication paths, the extra fold elements, the sample answers, the round messages, the final
message and the nonces. The model prices each nonce by a variable-length encoding, while the wire
carries every nonce as one 8-byte word, so modeled bytes rank schedules but are not exact proof
sizes.

### Caps

Every grinding site has a cap. Trace rows cap later levels and small traces more tightly, which
keeps the prover's grinding small.

### Search

The search is a dynamic program over level shapes, from level 0 down to the final message. At
each shape it keeps the best prefix for each query count of the last level, since the next level
must absorb that many claims, and drops any prefix that scores no better than one with fewer
queries. The output manifest records every decision of every row.

## How the output is checked

A certificate rebuilds every manifest row from its recorded decisions, without searching, and
checks it exactly:

- each level's geometry follows from the previous level's;
- every recorded witness meets the hypotheses of the mutual correlated agreement theorem;
- every phase has error at most \\(2^{-128}\\) after its grinding, every site is within its cap,
  and each query count is the least that meets the target;
- every trace row composes with the proof's front end to an average-case security level of at
  least 127.133 bits in both program modes ([Soundness parameters](../07-soundness.md)).

The check mode reruns the search, requires the manifest to match byte for byte, runs the
certificate, and requires the regenerated verifier tables to match the checked-in files. CI runs
this check. The certificate proves feasibility, not that a schedule has the fewest bytes or that
the verifier executes it as modeled.

## Committed-mode selection

A committed-program proof opens the trace and the static program table together, in one of two
forms ([Commitment](../02-commitment.md)). Two recursions run the trace opening and then the
static opening. A slice join merges the two openings at chosen levels and finishes with one tail
opening. For each trace set and pair of sizes, the planner keeps the admitted candidate of either
form with the fewest modeled bytes, then the fewest grinding bits.

## Release certificates

Admission accepts a descriptor only inside a domain of the release soundness certificate. An
offline generator builds that certificate from replays of real proofs, which record every phase
with its error before grinding and the bits applied. The generator rejects any phase whose bits
leave its error above \\(2^{-128}\\), then writes the domains that admission accepts, with a digest
of its inputs. The same inputs also yield the certified continuation profiles
([Continuations and recursion](../06-continuations.md)).

The planners set only the traded grinding sites, whose bits trade against proof size. The
verifier computes every forced site from its loss ([Soundness parameters](../07-soundness.md)).

## BitZ planner

The BitZ planner lives in the verifier crate, and the prover reuses it. From the public
shape of a statement's integer records, it chooses the BitZ sizes, a fixed or sampled prime, the
grinding, the level schedule and the auxiliary commitment rate. It ranks candidates by proof bytes
and verifier work and drops any whose work exceeds the budget. [BitZ](../protocol/bitz.md) states
its rules and [Appendix A](../a-bitz-tables.md) lists its generated constants. Rust tests replay a
Python reference planner's frozen decisions field by field.

### BitZ verifier work model

One work unit is one \\(\mathbb{F}\_{2^{128}}\\) multiplication. The work of a schedule is a
weighted count of binary-field products, \\(\mathbb{F}\_q\\) products, fixed-base exponentiations
and Keccak-f[1600] permutations, with weights from latency-bound measurements on one laptop core.
The default budget is about 1 ms of such work, half that with Xbigint. When the prime is
sampled, the verifier replays the sampler and meters the replay against the planner's allowance,
because the worst case is far above the expected cost.

The unit counts operations rather than time, so it also measures work inside a recursion guest. A
change to the weights changes the planner's output, so it is a new BitZ version.

## Layout selection

The prover and verifier derive the committed layout and family placement from the trace size, the
admitted native layout and the declared record counts. They keep the candidate with the fewest
committed sheets and break ties in a fixed order ([Layout and stage order](../05-layout.md)).

## In the code

The offline planner is `binary-jolt-planner`: its `generate` function runs the search and its
`check` function runs the certificate. The BitZ planner is the `plan` function of the `bitz`
module of `binary-jolt-verifier`, and admission applies the release certificate through
`DescriptorPolicy` in the verifier's `admission` module.
