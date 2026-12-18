# Reading the interactive proof

Start with the three theorems in
[`Piop/Composition/Proofs/Statements.lean`](../BinaryJoltQed/Piop/Composition/Proofs/Statements.lean).
Each proves a proposition with a similar name in
[`Piop/Composition/Statements.lean`](../BinaryJoltQed/Piop/Composition/Statements.lean).
Read the proposition before the proof. In Lean, `theorem t : P := …` says that
`t` proves `P`. A definition of the form `def P : Prop := …` tells you exactly
what that claim means.

| Start at | Unfold | Read for |
|---|---|---|
| `binaryJolt_complete` | `BinaryJoltComplete` | Which honest inputs the verifier accepts with probability one |
| `binaryJolt_rbrKnowledgeSound` | `BinaryJoltRbrKnowledgeSound`, then `BinaryJoltRbrKnowledgeSoundAt` | What the extractor must recover and how a challenge can cause extraction to fail |
| `binaryJolt_pathError_le` | `BinaryJoltPathErrorLe` | How the errors at individual challenges add up on any path |

These names are in `BinaryJoltQed.Piop.Composition`. They concern the
polynomial interactive oracle proof (PIOP) for RV64IM_Zicclsm at format
epoch 5. The Rust verifier implements format epoch 1, which Lean does not yet
model (see the [format caveat](trust.md#the-main-caveats)). The [trust review](trust.md#three-guarantees) states all three
guarantees together. The **configuration mask** selects instruction
extensions. In [`Configuration.mask`](../BinaryJoltQed/Bytecode/Table/Configuration.lean),
bit 0 selects M (integer multiplication, division and remainder)
and bit 1 selects Zicclsm (misaligned data accesses). Mask 3 enables both.
Compare `crates/binary-jolt-arith/src/configuration.rs::Configuration::mask`.
The [configured theorems](../BinaryJoltQed/Piop/Composition/Configured/Proofs/Statements.lean)
have the same names under `Composition.Configured`. They replace the mask
equality with [`InScope`](../BinaryJoltQed/Spec/Defs/Domain.lean), which permits
masks 0–3. The [agreement proofs](../BinaryJoltQed/Piop/Composition/Configured/Proofs/Agreement.lean)
identify the two protocols, challenge distributions and errors at mask 3.

## Proof shape

A [`Shape`](../BinaryJoltQed/Spec/Defs/Instance.lean) fixes the message types for
one interaction. Read its fields in order.

* A **registration** restricts the configuration, sizes and resource limits.
* The trace records the execution cycle by cycle. The trace exponent `logT`
  gives the padded length `2^logT`. RAM holds `2^logKRam` eight-byte words.
  The bytecode exponent `logKBytecode` gives the program table size
  `2^logKBytecode` in rows.
* A **record** stores extra data for an M instruction or an access across
  an eight-byte word boundary. A **reservation** assigns a positive capacity
  to a record type, even if the prover declares zero live records. For M,
  the live count tells how many reserved positions the prover declares in use.
  A **record rank** is a position in the record table. A **digit** is a group
  of bits in an address or index.
* The [placement](../BinaryJoltQed/Spec/Defs/Placement.lean) specifies the
  cells for these records in the committed tables, called sheets. The optional
  plan selects the parameters of BitZ, the protocol for checking integer
  equations for M records.

Compare `crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordEntries`
and `crates/binary-jolt-verifier/src/proof/execution_header.rs::RegisteredHeaderLayout::read`.

## A worked reading of knowledge soundness

Take the statement before `:= by` in the proof file.

```lean
theorem binaryJolt_rbrKnowledgeSound (primeCount : Integer.PublishedPrimeCountBound) :
    BinaryJoltRbrKnowledgeSound
```

The parenthesized argument is a hypothesis. Open
[`PublishedPrimeCountBound`](../BinaryJoltQed/Piop/Integer/Defs/PrimePlan.lean).
A **prime-table rank** indexes one of 12 rows of parameters for prime
sampling. A record rank indexes a slot in the record table.
Each row has five choices of interval. For each pair, count the primes from
`modulusLowAt` inclusive to `modulusHighAt` exclusive. Each count must reach
`publishedPrimeCountFloor` for that pair. Compare the 60 floors with
`crates/binary-jolt-verifier/src/bitz/plan/tables.rs::INTERVALS`.
[Reproducing these constants](trust.md#checking-the-prime-counts) checks the
calculation. Proving all 60 lower bounds is a separate mathematical obligation.
The theorem takes the entire bound even for a shape with a fixed prime.
Neither of the other two theorems takes this argument.

Unfold the two propositions in the middle row of the table.

```lean
def BinaryJoltRbrKnowledgeSound : Prop :=
  ∀ (shape : Shape) (mask : shape.configuration.mask = 3), BinaryJoltRbrKnowledgeSoundAt shape mask

def BinaryJoltRbrKnowledgeSoundAt (shape : Shape) (mask : shape.configuration.mask = 3) : Prop :=
  (binaryJoltReduction shape mask).verifier.rbrKnowledgeSoundness
    (fun input => HaltingSailRun input.1) (fun _ _ _ (_ : Unit) => True)
    (binaryJoltNodeError shape mask)
```

1. Read `∀` as “for every”. Choose any proof shape and supply evidence that
   its mask equals 3. The variable `mask` is that evidence.
2. Take the verifier of `binaryJoltReduction`, the pair of honest prover and
   verifier. The knowledge claim concerns arbitrary prover messages.
3. The first `fun` gives the required input relation. The pair `input` consists
   of a public instance and an empty bundle of input oracles. Its first
   component is `input.1`. The extractor must supply a step count `n` satisfying
   `HaltingSailRun input.1 n`.
4. The second `fun` gives the output relation. Each underscore discards an
   argument. The only output witness has type `Unit`, with one value, `()`.
   `True` imposes no further condition on the output **after acceptance**.
   The verifier can still reject.
5. The last argument gives one error bound per challenge. A **challenge node**
   is a point in the protocol where the verifier draws a random value.
   A vector can be a single draw.

After [building](../README.md), open `BinaryJoltQed/.lake/packages/ArkLib/ArkLib/Interactive/`.
ArkLib is the Lean library that defines security for interactive protocols.
Start at `OracleVerifier.rbrKnowledgeSoundness` in
`Security/RoundByRound/KnowledgeSoundness.lean`. Follow the two rewrites
in [`binaryJolt_rbrKnowledgeSound`](../BinaryJoltQed/Piop/Composition/Proofs/Statements.lean).

1. `Choreo.rbrKnowledgeSoundness_iff_uniformDraw` in `Choreo/Knowledge.lean`
   makes the sampler explicit. The verifier uses `rbrKnowledgeSoundnessUsing`
   with `uniformDraw` on the prescribed challenge type at each node.
2. `OracleVerifier.rbrKnowledgeSoundnessUsing_iff_exists_locallyBounded` in
   `Security/RoundByRound/Extraction.lean` asks for a `KnowledgeStateFunction`
   satisfying `LocallyBounded`. This is an existence claim. It does not
   specify a unique extractor. The proof uses the [state built by
   `extract_run`](#from-arbitrary-sheets-to-a-step-count).

Read the interaction backwards from an accepting transcript. At each prefix
the proof gives a predicate on candidate witnesses. For each move it gives
a map from a later witness to an earlier one. Call a witness valid when it satisfies
the predicate at its own prefix. Acceptance supplies a valid final witness.
At a prover message, mapping a valid witness back always gives a valid one.
At a challenge, call a draw **bad** if *some* valid later witness maps to an
invalid earlier one. For each instance and each prefix up to the draw, the
probability of a bad draw is at most `binaryJoltNodeError` at this node.
The later witness can depend on the draw. At the empty transcript a valid
witness yields the required step count. This definition places no time
bound on extraction. It allows bad draws even on accepting transcripts.

### Uniform draws

Uniformity refers to the verifier's fresh **raw** challenge at that prefix.
A vector draw samples the entire vector uniformly.

* For the binary field the verifier samples from all 2¹²⁸ elements.
* When BitZ samples the prime itself, [`idealInterval`](../BinaryJoltQed/Piop/Composition/Defs/Arithmetic.lean)
  selects the interval. The ideal sampler draws uniformly among its primes.
  A fixed prime needs no such draw.
* For a challenge modulo the selected prime `q`, the verifier draws
  [`WideDraw`](../BinaryJoltQed/Piop/Integer/Defs/Carriers.lean) uniformly from
  the integers in `[0, 2^320)`. Then `decodeWide` takes the remainder modulo
  `q`. The residues generally have unequal probabilities. At most
  `⌈2^320 / q⌉` integers give any one residue. Its probability is therefore
  at most `1/q + 2⁻³²⁰`. Compare [`DecodeWideAtomLe`](../BinaryJoltQed/Piop/Integer/Statements.lean)
  and [its proof](../BinaryJoltQed/Piop/Integer/Proofs/Sampler.lean) with `crates/binary-jolt-integer/src/field.rs::ProofPrime::reduce_le_bytes`.

[Completeness](#the-honest-input) allows any challenge oracle on the
prescribed types. Only the knowledge claim here needs the uniform draws.

## The public input and the run

An [`Instance shape`](../BinaryJoltQed/Spec/Defs/Instance.lean) supplies
a statement, source listing, final program counter (PC) and admission result.
The statement specifies the public program, memory layout, public inputs
and outputs and panic flag. Separate the evidence that the program already
carries from the conditions that the instance must satisfy.

**Before admission**, [`ProgramMetadata`](../BinaryJoltQed/Spec/Defs/Program/Metadata.lean)
requires `1 ≤ logKBytecode ≤ 24` and a four-byte-aligned entry PC.
[`ConfiguredProgram`](../BinaryJoltQed/Spec/Defs/Program.lean) extends it.
Each row array must have the declared length. The PC range must be aligned
and must not wrap. Packed rows must satisfy the configured encoding, every
valid row must be a configured source row and row zero must be valid.
[`ImageOk`](../BinaryJoltQed/Verifier/Types.lean) requires increasing indices,
nonzero words and address and size bounds on the initial memory image.
These proofs accompany the typed program. The digest field alone does not
establish the digest's correctness.

**At the instance level**, check the following four conditions.

* [`admitHeader`](../BinaryJoltQed/Spec/Defs/Admission.lean) must return exactly
  the supplied admission result. This is a noncomputable specification on
  typed data. [`Registration.ValidPublic`](../BinaryJoltQed/Spec/Defs/Domain.lean)
  requires an in-scope configuration for a single public execution, permitted
  sizes and record domains, and limits on address digits, sheets, resources
  and public data. At mask 3 the registration must allow the prover to omit
  any M class or crossing family.
  Admission checks the trace and RAM exponents, record entries and capacities,
  including the total cycle budget. [`admitBase`](../BinaryJoltQed/Spec/Defs/Program.lean)
  checks layout, memory, I/O and final PC. Admission also checks the dimensions,
  statement limits, [BitZ plan](../BinaryJoltQed/Spec/Defs/Plan.lean), placement
  and table geometry. None of this proves that the Rust loader or parser
  produces these typed inputs from raw program, registration or proof bytes.
  Compare `crates/binary-jolt-arith/src/family/capacity.rs::capacity_charge`,
  `crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_selected` and
  `crates/binary-jolt-verifier/src/statement/registration.rs::CheckedInputs::validate_registration_header`.
* The bytecode size exponent agrees with the shape.
* `SourceProgram` requires each listed instruction to produce its stored row.
  Every valid row must have a listed instruction. Compare
  `crates/binary-jolt-arith/src/bytecode/lower.rs::Bytecode::source_row`.
  A no-op row alone cannot distinguish `FENCE` from `LUI x0, 0`, where
  `x0` is the register that always reads zero. Check the four bytes at each
  listed PC in initial RAM. [`SourceDecodes`](../BinaryJoltQed/Refinement/Instructions.lean)
  uses the local decoder except for the private success marker `jolt.success`.
  That marker has no Sail instruction. Preprocessing checks the word directly
  against [`Decode.joltSuccessWord`](../BinaryJoltQed/Hart/Decode.lean), `0x0000305B`.
* [`DigestMatches`](../BinaryJoltQed/Spec/Defs/Program.lean) requires the
  SHA3-256 digest of the public program preimage, including the entry PC.
  Compare `crates/binary-jolt-verifier/src/program.rs::PublicProgram::new`.
  Trusted preprocessing must establish both the listing and digest conditions.

Now read [`Spec/Defs/Relation.lean`](../BinaryJoltQed/Spec/Defs/Relation.lean)
from `HaltingSailRun` back to `SailRelation`. The former adds
`haltPc inst n = inst.finalPc`. The latter bounds the steps by the
padded cycle count (`n ≤ 2 ^ logT`) and requires one sequence of `n + 1`
states satisfying two predicates.

* **`AdmissibleRun`** specifies execution in the RISC-V model written in Sail.
  The initial state `sailInit` has the entry PC, zero integer registers and the
  program image and inputs in RAM. At each of the first `n` states, `FetchesListed`
  requires a four-byte-aligned PC pointing to a listed instruction other than
  `ECALL` (an environment call) or either halt marker. `Retires` requires
  successful retirement for each of those steps. The result `false` from
  [`try_step`](../../third-party/sail-riscv-lean/LeanRV64D/Step.lean) alone
  also permits a trap. Accesses stay inside the RAM window, including both
  words of a crossing access. Each step preserves all protected words.
  At state `n`, `HaltsAs` checks that the four-byte-aligned Sail PC points
  to the listed halt marker, `EBREAK` for panic or `jolt.success` for normal
  termination. The relation requires neither a final Sail fetch nor execution
  of that marker. `OutputsAre` checks the final RAM under the I/O mask.
* **`FitsCapacity`** compares the instruction counts with the record limits.
  Count M instructions with a destination other than `x0` by opcode.
  Each count must fit its declared live count. With a plan, the total
  must fit the plan's slots. Crossing loads and stores must fit their
  separate capacities. M counts may be smaller than declared because
  coverage checks parity. Two extra records for the same cycle add two
  to its count without changing that count modulo two.

### Memory masks

The configuration mask selects instructions. The other two masks select
RAM words. For configured runs, the admitted memory layout determines both.

* The **protection mask** covers words that overlap the code, stack canary,
  input area or either advice region. [`protectedWordsOf`](../BinaryJoltQed/Verifier/Memory.lean)
  clips those regions to RAM and merges the word ranges. A store may write
  the same value. It must preserve every byte of each protected word.
* The **I/O mask** covers the half-open word interval from the remapped
  `inputStart` to the remapped `outputEnd`. [`PublicIo.of`](../BinaryJoltQed/Verifier/Memory.lean)
  uses the full output capacity even for short outputs.
  [`ioMask` and `valIo`](../BinaryJoltQed/Spec/Defs/Program.lean) select
  the words to compare and their expected values. `OutputsAre` requires
  agreement on the input and output bytes, including zero padding and
  zeros elsewhere inside that interval.

In the standalone RV64I results, the caller supplies the public rows,
including `ioMask`, and the protected variants also take a list of protected
word intervals. An all-false `ioMask` makes [`OutputsMatch`](../BinaryJoltQed/Run/State.lean)
vacuously true.

Compare these conditions with Rust at the following points.

| Condition | Rust |
|---|---|
| Both RAM words are accessible | `crates/binary-jolt-tracer/src/source_trace/memory.rs::SourceProgram::memory_access_with_second_word` |
| The final row specifies the selected halt | `crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::check_public_halt` |
| The I/O values include padding | `crates/binary-jolt-verifier/src/statement.rs::CheckedInputs::pack_io` |
| M records cover the required cycles | `crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::check_coverage` |

## The honest input

Return to `BinaryJoltComplete`. In ArkLib's `ArkLib/Interactive/Security/Completeness.lean`,
`OracleReduction.completeness` requires the honest prover and verifier to
agree on an accepted output. The last argument is the completeness error.
It is zero here. Acceptance and agreement therefore have probability one.
This holds for **every** challenge oracle, even one that keeps state between
draws. `Set.univ` allows any successful output.

The input set requires `Nonempty (HonestProverInput input.1.1 input.2)`.
Read [`honestProverInput_iff`](../BinaryJoltQed/Piop/Composition/Proofs/Machine.lean).
It separates the step count from the size of the padded sheets.

1. **Step count.** There must be a number `steps` satisfying `SailRelation`
   for the public instance (`input.1.1`). At that same count,
   [`honestHeader`](../BinaryJoltQed/Spec/Defs/HonestHeader.lean) must give
   exactly the instance's header, including the halt PC and exact M live
   counts. The default rule omits unused types and rounds each positive
   count up separately. For example, nine records require capacity ten.
   Compare `crates/binary-jolt-arith/src/family/capacity.rs::ladder_k` with
   parameter 2. The equivalence also states that the machine reaches the
   selected halt at `steps`. The proof derives this from the Sail relation.
2. **Padded trace.** For the prover's sheets (`input.2`),
   `honestTraceExponent (cycleCount sheets)` must give the header's trace
   exponent. [`HonestTable`](../BinaryJoltQed/Piop/Composition/Defs/Witness.lean)
   has a `steps` parameter, but its only field, `encoding`, does not use it.
   That field requires an honest encoding from the public initial machine
   state over all `2^logT` cycles. The sheets must equal the result of
   placing the rows and records in the admitted cells. Compare
   `crates/binary-jolt-prover/src/plane.rs::BinaryJoltWitness::prepare_with_ram`.

Now follow [`honestTable_of_run`](../BinaryJoltQed/Piop/Composition/Proofs/Machine.lean).
Given the mask-3 run and matching default header, the proof reads the
equality `haltPc inst steps = inst.finalPc` from the header equality.
[`AdmissibleRunIffMachine`](../BinaryJoltQed/Spec/Statements/Machine.lean)
requires that equality to pass from `AdmissibleRun` to the machine's Sail
predicate. [`source_rows_and_code_protected`](../BinaryJoltQed/Spec/Proofs/Machine.lean)
gives agreement between the listing and valid rows in both directions and
protection of the words containing code. With code protection and program
alignment, the proof constructs the machine trace, pads it at halt and
proves both `HonestTable` and the polynomial identities for the constructed
sheets. The theorem does not certify the output of the Rust prover.

[`binaryJolt_complete_of_policy`](../BinaryJoltQed/Piop/Composition/Proofs/PolicyComplete.lean)
also covers a pinned capacity profile with a matching header. A profile
can reserve slots for an unused type. See
`crates/binary-jolt-prover/src/family/capacity.rs::CapacityPolicy::capacity`.

## The verifier and its oracles

In [`Defs/Protocol.lean`](../BinaryJoltQed/Piop/Composition/Defs/Protocol.lean),
follow `binaryJoltReduction` to `binaryJolt`. Its schedule `binaryJoltSpec`
begins with a commitment. The prover supplies all sheets before the first
challenge. The verifier can query them through an **ideal oracle**. It gets
the exact answer determined by the committed data.

* [`Witness`](../BinaryJoltQed/Piop/Composition/Defs/Witness.lean) is
  [`Instance.Sheets`](../BinaryJoltQed/Spec/Defs/Machine.lean), a Boolean table
  indexed by sheet, cycle and one of 256 columns. Rust computes the row count
  in `crates/binary-jolt-verifier/src/verifier/commitments.rs::commitment_geometry`.
* [`witnessInterface`](../BinaryJoltQed/Piop/Composition/Defs/Front.lean)
  takes a column point, a cycle point and a sheet point, in that order.
  It evaluates the unique polynomial over the binary field with 2¹²⁸ elements
  that agrees with the bits on Boolean inputs and has degree at most one
  in each coordinate.
* In the [BitZ exponent argument](../../docs/book/src/protocol/bitz.md#multi-level-bitz-with-parity-crt),
  each level reduces a sum to smaller partial sums. With multiple levels the prover
  [commits a second table](../BinaryJoltQed/Piop/Composition/Defs/Script.lean)
  for the intermediate values after the modular check and before the exponent
  challenges.
  [`payloadInterface`](../BinaryJoltQed/Piop/Integer/Defs/Payload.lean) answers
  queries about individual levels and the packed table from the same bits.
  [`partialQuery`](../BinaryJoltQed/Piop/Composition/Defs/Auxiliary.lean)
  fixes the low seven coordinates for each partial opening.

A **sum-check** reduces a claimed sum over Boolean inputs to a claim about
the polynomial at a sampled point. A **batch** combines checks that share
rounds. After the first commitment, `remaining` runs the batches selected by
[`afterCommit`](../BinaryJoltQed/Piop/Composition/Defs/Batches.lean).
[`headerMoves`](../BinaryJoltQed/Piop/Composition/Defs/Schedule.lean) fixes
their schedule, `remainingSpec`, from the shape. `binaryJoltUniform` supplies
the uniform samplers for knowledge soundness. `binaryJoltDraw` uses these
samplers at each node. If no instance of that shape exists, there
are no further moves. Otherwise
[`afterCommit_follows`](../BinaryJoltQed/Piop/Composition/Proofs/Schedule.lean)
proves that each instance follows this schedule.

### The order of checks

Read [`binaryJoltScript`](../BinaryJoltQed/Piop/Composition/Defs/Script.lean)
alongside Rust's `crates/binary-jolt-verifier/src/verifier.rs::verify_body`.
[`binaryJoltScript_eq`](../BinaryJoltQed/Piop/Composition/Proofs/Script.lean)
proves equality with `binaryJolt`. Each `run` line calls a batch or a sequence of batches.
[`ScriptSteps`](../BinaryJoltQed/Piop/Composition/Defs/ScriptSteps.lean)
gives the individual calls and
[`ScriptClaims`](../BinaryJoltQed/Piop/Composition/Defs/ScriptClaims.lean)
shows which claims the verifier computes from earlier results.

**Coverage** relates the number of M records pointing to each cycle to
that cycle's `ADVICE` flag. [`IntegerIdentities`](../BinaryJoltQed/Piop/Composition/Defs/Witness.lean)
requires odd parity for a flagged cycle and even parity otherwise.
Each live M record must point to a flagged row whose immediate field
encodes the record's operation code. The flag marks a result that needs
a separate arithmetic check. It does not indicate an external advice
input to the program.

1. `afterCommitScript` selects `NoRecords.script` when the header reserves
   no M slots. The verifier still checks crossing accesses and requires zero
   M contribution to coverage. Any M reservation selects `LivePlan.script`,
   even when every live count is zero.
2. With a reservation, the verifier checks arithmetic modulo a prime and
   then the exponent argument. [`fixedSource` and `idealInterval`](../BinaryJoltQed/Piop/Composition/Defs/Arithmetic.lean)
   use a [proved prime](../BinaryJoltQed/Piop/Integer/Proofs/PrimePlan.lean)
   or a uniform draw from a nonempty set of primes. Only `LivePlan.multipleLevels`
   adds the auxiliary commitment between those checks. Rust's bounded sampler
   can exhaust its candidates. The ideal draw cannot.
3. [Spartan](../../docs/book/src/protocol/piop.md#constraint-rows) is the
   outer sum-check that tests the equations for the 64 bit positions of each
   cycle and reduces them to three evaluations. With M reservations the batch
   also includes **sparse terms**, extra sums for selected parts of the
   integer argument such as comparisons and sign extensions.
   [`Registration.script`](../BinaryJoltQed/Piop/Composition/Defs/Script.lean)
   registers M coverage. The verifier groups claims by their source and
   combines them with random weights. The [routers](../../docs/book/src/protocol/piop.md#routers)
   turn claims about the constraint rows into claims about trace columns,
   first over positions within a cycle and then over cycles. The verifier
   checks coverage before drawing weights for record pointers and column reads.
4. The memory batches check reads, values and bytecode. The verifier reduces
   the cycle claims and checks the original opening before any auxiliary
   opening. Extra sheets for records require a column sum-check, independently
   of whether there is a second commitment.

| Protocol stage | Rust functions |
|---|---|
| Commitment and arithmetic | `crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body`, `crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic_stream`, `crates/binary-jolt-verifier/src/bitz/prime/mod.rs::bind_prime`, `crates/binary-jolt-verifier/src/bitz/auxiliary/mod.rs::commit_stream` |
| Outer sum-check and registration | `crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream`, `crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer` |
| Routing and memory | `crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles`, `crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` |
| Cycle reduction and openings | `crates/binary-jolt-verifier/src/verifier/reduce.rs::verify_stream`, `crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` |

### One reserved M rank and no live records

Consider a profile that reserves one position in the M record table but
uses none. The verifier still checks the integer argument.

**Two claims that the verifier computes.** The record table has a single
position. A point selecting it has zero coordinates. [`singleton_dimension`
and `singleton_duplex`](../BinaryJoltQed/Piop/Integer/Bridge/Proofs/Bridge/Erasure.lean)
explain why this membership draw consumes no random coordinates. Open the
[membership definitions](../BinaryJoltQed/Piop/Integer/Bridge/Defs/Coverage.lean).

* `adviceMembershipValue` is the sum of the point's equality weights over
  live ranks. It gives the expected weighted sum of the `ADVICE` flags.
* `immMembershipValue` weights each live rank's operation code by that
  same equality weight. It gives the expected weighted sum of the immediates.

Both sums are zero because there are no live ranks. The prover sends
neither value. The verifier still draws a coefficient for each occurrence of a
claim from the integer checks and one each for `Advice` and `Imm`. It then
combines the claims by source.
Compare `crates/binary-jolt-verifier/src/bitz/bridge/classes.rs::membership_at`
and `crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register`
with the [registration events](executable-layer/mask3-events.md#registration-routers-and-preparation).

**The record report.** Follow [`Registration.bytecode`](../BinaryJoltQed/Piop/Composition/Defs/ScriptSteps.lean) into
[`orderedClaims` and `hostedProtocol`](../BinaryJoltQed/Piop/Memory/Bytecode/Defs/Hosted.lean).
The native bytecode claim comes first in `memory.bytecode`. The M
record check is the first hosted member (an additional check in this
batch), before any checks for crossing loads and stores. [`PositiveBridgeSelection` and `LiveRecordSelection`](../BinaryJoltQed/Piop/Integer/Bridge/ConfiguredStatements.lean)
describe this order and the effect of the reservation. Read
[`positive_bridge_selection` and `live_record_selection`](../BinaryJoltQed/Piop/Integer/Bridge/Proofs/Configured.lean)
for the proofs.

A record points to a cycle. The [pointer certificate](../BinaryJoltQed/Piop/Integer/Bridge/Defs/Certificate.lean)
checks that each digit of the cycle index selects exactly one value and
that unused slots obey the padding rule. Even with zero record rounds,
the verifier draws the member’s mixing coefficient and the prover sends
the [evaluations for `recordMember`](../BinaryJoltQed/Piop/Integer/Bridge/Defs/Records.lean).
They consist of one direct read per digit, one reflected read per digit
wider than one bit, then one padding read. A reflected read uses
the bitwise complement of the digit value in the equality weights.
See `crates/binary-jolt-verifier/src/bitz/bridge/certificate.rs::PointerCertificate::terminal`
and the [bytecode events](executable-layer/mask3-events.md#public-bytecode-and-hosted-records).

At the batch's final point x, [`idleScale`](../BinaryJoltQed/Piop/Hosted/Defs/Summand.lean)
multiplies this member's contribution by the product of 1 − x[j] over
**every** round because the member has no rounds of its own. Compare
`crates/binary-jolt-verifier/src/stages/hosted.rs::HostedRounds::check_terminal`.

For a public program the verifier computes the static columns from the public
bytecode rows at the address point. See
[`configuredColumnTable` and `configuredTerminalValue`](../BinaryJoltQed/Piop/Memory/Bytecode/Defs/Configured.lean).
The verifier reads and absorbs only the address claim for the native check.
The hosted members still have their own outputs.
See `crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::Inputs::reduce_stream`,
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::transcript_outputs`
and `crates/binary-jolt-verifier/src/stages/hosted.rs::append_outputs`.

The [event comparison](executable-layer/mask3-events.md) follows these calls
through Rust. The Lean equality concerns the two Lean scripts.

## From arbitrary sheets to a step count

In [`Proofs/Composition.lean`](../BinaryJoltQed/Piop/Composition/Proofs/Composition.lean),
`remaining_sound` uses three proofs of
[`BatchesSound`](../BinaryJoltQed/Piop/Composition/Configured/Defs/Families.lean).
Each covers the whole verifier after commitment on arbitrary sheets.
If the sheets violate [`identitiesRelation`](../BinaryJoltQed/Piop/Composition/Defs/Witness.lean),
at least one family already fails before the first draw.

* [`base_batches_sound`](../BinaryJoltQed/Piop/Composition/Configured/Proofs/Base/Sound.lean)
  covers the cycle equations, digits with exactly one set bit, entry PC,
  output, protection and halt checks.
* [`m_batches_sound`](../BinaryJoltQed/Piop/Composition/Configured/Proofs/Integer/Sound.lean)
  covers opcode agreement, integer equations and parity of record counts
  at each cycle.
* [`zicclsm_batches_sound`](../BinaryJoltQed/Piop/Composition/Configured/Proofs/Zicclsm.lean)
  connects crossing records to the cycles and both RAM words.

The proof selects a failing family using the sheets fixed before the draw.
That choice lets the proof use a common error bound for a shared challenge.
The verifier does not inspect every sheet or reject early on this basis.

[`extract_witness`](../BinaryJoltQed/Piop/Composition/Proofs/Composition.lean)
constructs a knowledge state whose
`extractAlong` returns `some transcript.1`. The extractor can access the
**entire first oracle message**. The construction reads the committed sheets
directly, beyond the answers to the verifier’s queries.
Then `extract_run` composes this extraction with
[`replay`](../BinaryJoltQed/Piop/Composition/Defs/Witness.lean). Alongside the
local error bound it proves the following equality.

```lean
∀ input transcript,
  state.extractAlong input transcript () = some (replay input.1 transcript.1)
```

This equality holds even on invalid transcripts. Replay scans the trace
reconstructed from the first message for the first halt, including the state
after the last cycle. If there is no halt it returns the trace bound.
[`replay_of_identities`](../BinaryJoltQed/Piop/Composition/Proofs/Machine.lean)
proves that the recovered count satisfies `HaltingSailRun` when the identities
hold. On an accepting path with no bad draw, the backward maps preserve
validity through to the input. A return value alone gives no such guarantee.
The headline proof keeps `state` and `bounded` and drops this equality in
`obtain ⟨state, bounded, _⟩`.

## The error along a path

In `BinaryJoltPathErrorLe`, fix any path through `binaryJoltSpec`, including
one where the prover adapts messages to previous challenges. ArkLib's
`challengeNodesOn` in `ArkLib/Interactive/Security/Implications/RoundByRound.lean`
collects the challenge nodes along that path. The theorem says that the
**path sum** of `binaryJoltNodeError` over these nodes is at most the
**ledger total** [`Ledger.binaryJoltError`](../BinaryJoltQed/Piop/Ledger/Defs.lean)
for the shape.

1. `ScheduleInputs.ofShape` computes the groups of challenges and round
   degrees. A ledger **phase** is a draw or round with a single error charge.
   If the shape has at least one public instance, each path's draws with
   more than one possible outcome correspond in order to all phases of
   `ledger`. Compare
   `crates/binary-jolt-verifier/src/grinding/coverage.rs::PhaseTable::for_checked`
   and `crates/binary-jolt-verifier/src/grinding/phase.rs::loss`.
2. `pathError` sums `Phase.error`. For a polynomial test with degree bound d,
   `Price.error` assigns d / 2¹²⁸ over the binary field. Over a prime field
   with modulus at least L the charge is d × (1/L + 2⁻³²⁰), using the
   [bound on each residue](#uniform-draws). The prime draw itself has
   a separate bound. Divide an
   upper bound on the number of primes that can hide a failed equation
   by the published prime-count floor. Add
   2⁻¹²⁸ for possible composite acceptance, even though the ideal sampler
   returns only primes. Compare
   `crates/binary-jolt-verifier/src/bitz/plan/prime.rs::projection_prime_count`.
3. [`phaseAt`](../BinaryJoltQed/Piop/Composition/Defs/Error.lean) identifies
   deterministic challenges, whose error is zero. For other draws,
   `phasePosition` counts preceding draws with more than one possible value.
   `binaryJoltNodeError` returns the error at that index or infinity if absent.
   For example, a singleton M reservation needs no random membership
   coordinates. The pointer certificate and column reads share one vector
   draw. Compare `crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::rows`.
4. [`phase_correspondence` and `phaseAt_lt`](../BinaryJoltQed/Piop/Composition/Proofs/Position.lean)
   show that the charged draws match the ledger and that no lookup fails.
   [`phaseAt_injective`](../BinaryJoltQed/Piop/Composition/Proofs/Composition.lean) gives distinct positions on one path. Summing those
   nonnegative entries gives at most the total.

If no instance of the shape exists, [`headerMoves`](../BinaryJoltQed/Piop/Composition/Defs/Schedule.lean)
ends the script immediately after the commitment. The path sum is zero.
The ledger still uses the dimensions of the shape. At `logT = 2^128`,
the outer charge `(6 + logT) / 2^128` alone exceeds one. No public
instance exists at that size to which the probability statement could
apply. See the [correspondence conditions](../BinaryJoltQed/Piop/Composition/Defs/Correspondence.lean)
and the empty case of [`phase_correspondence`](../BinaryJoltQed/Piop/Composition/Proofs/Position.lean).

The path inequality needs no number theory about prime counts.
For the probability bound, [`published_single` and `published_multiple`](../BinaryJoltQed/Piop/Composition/Configured/Proofs/Integer/PrimePrice.lean)
use the published counts without changing which primes the verifier can draw.

## Decoded headers and executable proofs

Return to [the theorem file](../BinaryJoltQed/Piop/Composition/Proofs/Statements.lean).
Both corollaries require `registration.configuration.mask = 3`. Distinguish
the following three stages.

1. **Decoded execution.** [`DecodedExecution`](../BinaryJoltQed/Spec/Defs/Header/Decoded.lean)
   carries evidence that the [record block](../BinaryJoltQed/Spec/Full/Defs/Header.lean)
   is valid, uses enabled families and fits the cycle budget. The class
   counts and family exponents must come from that block. This includes
   the fields for Xbigint, a large-integer extension disabled at mask 3.
   The flag `integerPointer` must agree with the presence of an M reservation. Given universal
   knowledge soundness, `soundness_of_proof` specializes it to `Shape.ofProof`
   for any supplied placement and plan. This shape excludes the final PC.
   The specialization does not require admission.
2. **Admitted header.** `soundness_of_admitted_proof` takes the prime-count
   hypothesis directly. It requires a single public execution without external
   advice, successful header admission for the supplied statement, placement
   and plan, matching bytecode and sheet exponents, `SourceProgram` and
   `DigestMatches`. `Instance.ofProof` includes the decoded final PC.
   The theorem identifies the dimensions and gives knowledge soundness for
   `binaryJoltVerifierAt` on that instance. The input relation requires a
   run within the decoded trace and record bounds that ends at the decoded final PC.
3. **Interactive acceptance.** Neither corollary translates the supplied
   proof body to an interactive transcript. If the interactive verifier
   accepts and the path contains no bad draw, the replay guarantee applies.
   The executable [`CoreBatch`](../BinaryJoltQed/Verifier/Stages/Configured.lean)
   uses placeholders outside the RV64I base path. For example,
   [`ArithmeticFrontPlaceholder` and `CoverageRegistrationPlaceholder`](../BinaryJoltQed/Verifier/Stages/Arithmetic.lean)
   record the auxiliary commitment flag and the presence of the membership
   phase, respectively. Neither corollary starts from Rust acceptance.

For the separate RV64I results, read
[`Run/Statements/RV64I.lean`](../BinaryJoltQed/Run/Statements/RV64I.lean).
[`extract_sound`](../BinaryJoltQed/Run/Sound/Sound.lean) starts from ideal
table equations and program and memory premises.
[`honestComplete`](../BinaryJoltQed/Run/Complete/Transfer.lean) starts from
an honest run under the layout, program and output conditions in `HonestPremises`.
[`sailExtractSound`](../BinaryJoltQed/Run/Sail/Lift.lean) requires a
Sail state that [represents](../BinaryJoltQed/Refinement/Relation.lean)
the extracted initial state, including the PC, registers, RAM, code bytes
and platform conditions. For every reachable successful store and every
Sail state representing its starting state, `StoresRefine` requires a Sail
step to a state representing its successor. The
[protected version](../BinaryJoltQed/Run/Sail/ProtectedLift.lean) still
requires the initial representation. It derives store agreement from
the protection equation, protection of code words and a program row
for each instruction. See the [standalone premises](trust.md#standalone-rv64i-premises).

[`Verifier.Chain.verify_sound`](../BinaryJoltQed/Verifier/Chain.lean)
starts from acceptance by the executable **Lean** verifier. It gives seven
batch replays and a transparent opening check.

See the [trust review](trust.md) for the boundary between these proofs and
the Rust implementation, and the [module index](../MODULES.md) for other results.
