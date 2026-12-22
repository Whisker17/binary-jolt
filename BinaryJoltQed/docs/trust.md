# Trust in the epoch-5 interactive proof

Lean proves that an **interactive protocol with ideal oracles** is complete
and knowledge sound for one execution of a public RV64IM_Zicclsm program
(configuration mask 3) on a RISC-V processor specified in Sail. No theorem
starts from “the Rust verifier accepted these bytes”, and no theorem gives
a cryptographic security guarantee for WHIR, Fiat–Shamir or proof-of-work
grinding. The
[glossary](#glossary) defines the technical terms.

## Three guarantees

**Completeness** (`binaryJolt_complete`). Suppose Sail runs the program
from its initial state to the halt that the public panic flag selects
(`jolt.success` normally, `EBREAK` for a panic). Before the halt, every
step fetches a listed instruction, retires without a trap, stays inside the
RAM window and leaves protected memory unchanged. At the halt, memory holds
the declared public outputs. The run fits the declared trace length and
record capacities. Suppose also that the header is the honest header for
that run under the default capacity rule (its final PC is the PC at the
halt and its record capacities follow the default rounding of the actual
counts), and that the prover encodes the run honestly in its tables. Then
the verifier accepts with probability one, however the challenges are
chosen. Honest tables alone do not suffice: a run that ends at the other
halt or with other outputs, or a header that names another final PC, makes
the claim inapplicable.

**Error budget** (`binaryJolt_pathError_le`). Each verifier challenge
carries an error allowance. Along any sequence of messages and challenges,
including one where a cheating prover adapts every message to the earlier
challenges, these allowances add up to at most a fixed total that depends
only on the table sizes and the message schedule. This theorem has no
hypotheses.

**Knowledge soundness** (`binaryJolt_rbrKnowledgeSound`). Assume
`PublishedPrimeCountBound` and uniformly random challenges. Then the
protocol is round-by-round knowledge sound with the allowances above as
per-challenge errors: an extractor works backwards through the transcript,
and each challenge can break extraction with probability at most its
allowance. Whenever the verifier accepts and no challenge broke extraction,
the extractor returns the length of a Sail run of the public program from
its initial state to the declared final program counter (PC). That run
produces the public outputs and fits the declared trace length and record capacities. Lean
gives no bound on the extractor's running time.

## The main caveats

* **Format epoch 5, not epoch 1.** Lean models the protocol and proof
  format of epoch 5. Its `formatEpoch` is 5
  ([`Encode.lean`](../BinaryJoltQed/Verifier/Transcript/Encode.lean)), and
  the [Spec](../BinaryJoltQed/Spec/Full/Defs/) modules state the epoch-5
  header, placement and registrations. The Rust verifier implements format
  epoch 1. Epoch 1 renumbers the format, placement-rule and descriptor
  versions, which changes its session identifiers and registration digests. It
  also changes the checks of crossing loads and stores in mask 3: a crossing
  record commits no old RAM words, and `memory.read` checks those words
  through one folded virtual read target instead of the per-family
  comparison draws and targets that Lean models. The generated tables and
  the [fixtures](executable-layer/validation.md) follow epoch 1.
* **Ideal oracles, not cryptography.** The prover's tables are ideal
  oracles that answer every evaluation query exactly, and the verifier
  draws fresh uniform challenges. Lean proves no security property of WHIR
  (binding or opening), Fiat–Shamir or proof-of-work grinding. The three
  headline theorems use an ideal sampler that always returns a prime, so
  they exclude the aborts and retries of bounded prime sampling. Separate
  results model the bounded sampler:
  [`drawPrime`](../BinaryJoltQed/Piop/Integer/Defs/PrimeSampler.lean)
  follows Rust's candidate loop with its four abort conditions, and
  [`primeSchedule_abort_le` and `honestNonceSearch_failure_lt`](../BinaryJoltQed/Piop/Integer/Proofs/PrimePlan.lean)
  bound the abort probability by 0.2555 and the honest nonce-search
  failure probability below 2⁻¹³⁷. These bounds assume
  `PublishedPrimeCountBound`, uniformly random raw draws and a work
  allowance of at least 34,612 weight units. The nonce bound also needs a
  positive projection grind and assumes that the nonce trials are
  independent, each with its own independent uniform grind check and
  sampler draws ([`HonestNonceSearchFailureLt`](../BinaryJoltQed/Piop/Integer/Statements.lean)
  states the exact experiment); Rust's grind checks are transcript
  dependent. Some Lean results
  do concern these components without giving security: the
  [WHIR stream theorems](../BinaryJoltQed/Verifier/Commitment/Whir/Stream.lean)
  describe how the verifier reads opening bytes, and
  [`grindShape_of_precheck`](../BinaryJoltQed/Verifier/Grinding.lean)
  relates two shape checks on a grinding site.
* **No Rust acceptance theorem.** The theorems start from typed values,
  not proof bytes. Lean neither proves that Rust parses bytes into these
  values nor that Rust computes the same checks. The
  [decoded-proof corollaries](#rust-correspondence-and-its-limits) still
  need an accepting interactive transcript.
* **An explicit number-theory premise.** Knowledge soundness assumes
  `PublishedPrimeCountBound`: 60 lower bounds on the number of primes in
  fixed intervals. Lean does not prove them. The
  [prime-count section](#checking-the-prime-counts) shows how to check the
  published numbers.
* **Trusted preprocessing.** Each instance carries proofs that the source
  instructions agree with the program table and the initial memory, and
  that the program digest is the SHA3-256 hash of the right data. The
  interactive verifier does not check these; whoever builds the instance
  must.
* **Placeholders and stand-ins.** Ideal oracles stand in for WHIR, and an
  ideal sampler that returns only primes stands in for Rust's prime sampler. The
  separate [decoded proof format](#placeholders-in-the-decoded-proof)
  still uses placeholders for extended batches, integer arithmetic,
  coverage, record closing, auxiliary openings, WHIR and Keccak. A few
  [table fields](#placeholders-in-the-decoded-proof) hold dummy values
  that Lean proves do not matter.
* **Narrow scope.** The results cover configuration masks 0–3 (RV64I with
  optional M and Zicclsm) for a single execution of a public program under
  a registration whose continuation scope is `SingleOnly`. In Rust such a
  registration also permits chunk roles when M is enabled; those proofs
  lie outside the theorems. They
  exclude committed programs, continuations, precompiles and the other
  extension families.
* **The Sail model.** The meaning of “a valid run” rests on the
  [Sail modelling choices](#sail-and-the-start-of-execution): the
  processor settings, the initial state, the halt convention and the
  memory map.

## Who must make each assumption true

The tables in the next sections list every assumption with its Lean name.
This summary groups them by who is responsible.

| Responsible party | What it must guarantee | Details |
| --- | --- | --- |
| The verifier's own checks | Admission of the statement and header, record placement and the integer-checking plan. Lean specifies these as functions of typed values. Lean does not yet prove that Rust computes the same functions or parses them from bytes. | [The verifier's own checks](#the-verifiers-own-checks) |
| Trusted preprocessing | The configured program's well-formedness evidence, `SourceProgram` and `ConfiguredProgram.DigestMatches`. A decidable checker could replace these proofs; one is in progress. | [Trusted preprocessing](#trusted-preprocessing) |
| Cryptography | Commitments that bind the prover to its tables and authenticate every answer, and a Fiat–Shamir transform that makes challenges behave like fresh uniform draws. | [Scope and idealizations](#scope-and-idealizations) |
| Number theory | `PublishedPrimeCountBound`. | [Checking the prime counts](#checking-the-prime-counts) |
| The Sail model | Agreement between the translated Sail model, with its settings and patches, and the intended RISC-V machine. | [Sail and the start of execution](#sail-and-the-start-of-execution) |
| The honest prover | A real run and its honest encoding. This matters only for completeness. | [Completeness alone requires an honest trace](#completeness-alone-requires-an-honest-trace) |
| Lean and its libraries | The Lean kernel, three standard axioms, and the definitions in ArkLib, VCVio, Mathlib and the other pinned packages, in particular ArkLib's definition of round-by-round knowledge soundness. | [Kernel and axiom audit](#kernel-and-axiom-audit) |

## Public inputs and explicit assumptions

In this polynomial interactive oracle proof (PIOP), a **shape** fixes
the registration (permitted configurations, sizes and resource limits),
table dimensions, record declarations, placement and
integer-checking plan. These determine the message schedule. An **instance**
adds the public statement, source instructions, final PC and evidence for
the checks below. The statement includes the program, memory layout, inputs,
outputs and panic flag.

The [mask-3 statements](../BinaryJoltQed/Piop/Composition/Statements.lean)
and [proofs](../BinaryJoltQed/Piop/Composition/Proofs/Statements.lean) cover
every shape with mask 3. The
[configured statements](../BinaryJoltQed/Piop/Composition/Configured/Statements.lean)
and [proofs](../BinaryJoltQed/Piop/Composition/Configured/Proofs/Statements.lean)
use the same names and allow masks 0–3. Bit 0 enables integer
multiplication, division and remainder (M). Bit 1 permits misaligned loads
and stores (Zicclsm). The [agreement proofs](../BinaryJoltQed/Piop/Composition/Configured/Proofs/Agreement.lean)
identify both protocols, challenge distributions and errors at mask 3.

In the tables, `Path::decl` gives the module under [the source directory](../BinaryJoltQed/)
and the declaration to inspect. The last column describes possible further
proofs. The [walkthrough](reader-path.md) follows the existing proofs.

### Scope and idealizations

| Requirement in plain words | Lean (`Path::decl`) | Responsible party | Way to remove or weaken it |
| --- | --- | --- | --- |
| All three results quantify over shapes with mask 3. The configured versions allow either bit to be off. | `Spec/Defs/Instance::Shape`, `Bytecode/Table/Configuration::Configuration.mask`, `Spec/Defs/Domain::Configuration.InScope` | Verifier's configuration check | Use the configured results for masks 0–2. Additional instructions need new checks and execution proofs. |
| Before any challenge, the prover fixes all 256-column bit tables (sheets). Every query returns the exact multilinear extension in column, cycle and sheet coordinates. | `Piop/Composition/Defs/Front::witnessInterface` | Ideal oracle. A deployment needs a cryptographic argument. | Prove that a commitment binds the prover to extractable bits and authenticates every answer. |
| For several exponent levels the prover fixes one more bit table after the modular check and before the exponent challenges. Both level queries and full openings use those bits. | `Piop/Composition/Defs/Script::LivePlan.multipleLevels`, `Piop/Integer/Defs/Payload::ExponentSchedule.payloadInterface` | Ideal auxiliary oracle | Prove the same commitment guarantees for the packed table. A single level needs no auxiliary commitment. |
| For knowledge soundness the verifier samples each raw challenge uniformly, including vectors and any sampled prime. | `Piop/Composition/Defs/Protocol::binaryJoltDraw`, `Piop/Composition/Defs/Schedule::modularMoves` | Interactive verifier. A deployment needs a cryptographic argument. | Prove a Fiat–Shamir reduction and account for grinding, sampling failures and retries. |
| Each prime interval contains at least its published number of primes. | `Piop/Integer/Defs/PrimePlan::PublishedPrimeCountBound` | Number theory | Formalize the estimate and rounding, or specialize the proof to the intervals in use. |
| A valid execution means a run of the selected Sail processor from the specified start through the first halt marker. | `Spec/Defs/Relation::AdmissibleRun`, `Spec/Defs/Relation::HaltingSailRun` | Sail model and platform conventions | Justify the [model choices](#sail-and-the-start-of-execution) against the intended machine, including initialization and termination. |
| The kernel must check the proofs against the intended definitions and three standard axioms. | [Package audit](../CheckAxioms.lean), `Piop/Composition/Statements::BinaryJoltComplete`, `Piop/Composition/Statements::BinaryJoltPathErrorLe`, `Piop/Composition/Statements::BinaryJoltRbrKnowledgeSoundAt` | Lean kernel, toolchain and library definitions | [Audit dependencies](#kernel-and-axiom-audit), rebuild from source and independently check the proof terms. |

WHIR authenticates polynomial evaluations. Fiat–Shamir derives challenges
from messages through a duplex sponge, which alternately absorbs data and
produces output. Grinding searches for a nonce that meets a work threshold.
The interactive theorems assume no security property of these mechanisms.
A proof for the deployed protocol would have to justify each substitution.

### Trusted preprocessing

The verifier receives a [configured program](../BinaryJoltQed/Spec/Defs/Program.lean)
with evidence about the rows and image. The caller also supplies
`SourceProgram` and `ConfiguredProgram.DigestMatches` for the same source.
Header admission cannot supply that evidence.
A decidable checker could replace the caller's proofs by computing these
tests on finite program data and proving that success implies each condition.

| Requirement in plain words | Lean (`Path::decl`) | Responsible party | Way to remove or weaken it |
| --- | --- | --- | --- |
| Supply the PC base, entry PC, lowest memory address and program table exponent `b`. Require `1 ≤ b ≤ 28` and a four-byte-aligned entry PC. | `Spec/Defs/Program/Metadata::ProgramMetadata` | Trusted preprocessing | Check the integer bounds and alignment when loading the program. |
| Each row array has `2^b` entries. Row zero is valid. The PC range starts on a four-byte boundary and fits in 64 bits without wrapping. | `Spec/Defs/Program::ConfiguredProgram`, `Protocol/Tables/Defs/Public::PublicRows.PcRangeFits` | Trusted preprocessing | Check array lengths, the first row and the range together. |
| The image lists nonzero words in strictly increasing index order. Word addresses fit in 64 bits and the image exponent is at most 26. For an empty image the lowest address cannot exceed the start of RAM. | `Verifier/Types::ImageOk` | Trusted preprocessing | Use the adjacent-index scan proved equivalent by `Verifier/Types::imageScan_iff`. |
| Invalid rows have zero data fields. Valid rows obey the configuration's rules for instruction selectors, registers, immediates, targets and address windows. | `Protocol/Bytecode::Configured.RowsEncoded` | Trusted preprocessing | Recompute the packed fields and compare every row. |
| Each valid row can come from some instruction under this configuration. Branch and JAL offsets must be even. | `Spec/Defs/Program::ConfiguredSourceRows`, `Run/State::evenOffset` | Trusted preprocessing | Use the decoded instruction as the witness and check its offset and row. |
| Each listed instruction produces the stored valid row at its PC. Conversely every valid row has a listed instruction. | `Spec/Defs/Instance::SourceProgram.lowers`, `Spec/Defs/Instance::SourceProgram.listed` | Trusted preprocessing | Construct the listing from a bounded table and compare in both directions, including gaps. |
| Each listed PC points to four bytes in initial RAM. The word must encode the listed instruction. | `Spec/Defs/Instance::SourceProgram.decodes`, `Refinement/Relation::CodeAt` | Trusted preprocessing | Check the address bounds and decode the bytes at every listed PC. |
| The 32 digest bytes equal SHA3-256 of the public program preimage for this source. | `Spec/Defs/Program::ConfiguredProgram.DigestMatches` | Trusted preprocessing | Recompute the digest and compare bytes, or construct the digest directly. |

The distinction between **some instruction** and **the listed instruction**
matters. `FENCE` and `LUI x0, 0` can produce the same no-op row.
`CodeAt` requires the PC to be at or above the RAM base and `PC + 4 ≤ 2^64`.
The two least significant bits of the little-endian word must both be one.
[`SourceDecodes`](../BinaryJoltQed/Refinement/Instructions.lean) uses the local
decoder for ordinary instructions. It checks the private success word
[`0x0000305B`](../BinaryJoltQed/Hart/Decode.lean) directly because Sail has no
such instruction.

[`ConfiguredProgram.publicPreimage`](../BinaryJoltQed/Spec/Defs/Program.lean)
includes the inner hash of the program rows and image, the metadata
(including the entry PC) and the enabled families. Digest equality implies
neither collision resistance nor correctness of the Rust loader. Compare
`crates/binary-jolt-verifier/src/program.rs::PublicProgram::new`.

### The verifier's own checks

In Lean, the verifier checks admission and computes placement before the
first challenge. Rust performs most of these checks there too, with one
exception described [below the table](#advice-and-protection-checks-in-rust).
Lean specifies [`admitHeader`](../BinaryJoltQed/Spec/Defs/Admission.lean)
as a noncomputable function on typed values. An [`Instance`](../BinaryJoltQed/Spec/Defs/Instance.lean)
contains evidence that the function returns exactly the supplied result.
This leaves two tasks for Rust correspondence. Prove that parsing produces
these values from the bytes, then prove that Rust computes the same checks
and placement.

A record gives extra data for an M instruction or a load or store that
crosses an eight-byte word boundary. **Capacity** reserves slots for a record
type. The **live count** declares how many integer slots are in use.
**Placement** assigns cells in the sheets to records. BitZ checks the
integer equations for M.

| Requirement in plain words | Lean (`Path::decl`) | Responsible party | Way to remove or weaken it |
| --- | --- | --- | --- |
| The registration allows only public programs and has continuation scope `SingleOnly`. Lean admits only the single-execution role. Rust also admits chunk roles under `SingleOnly` when M is enabled, after its continuation admission check; the theorems do not cover them. Size masks, record domains, allowed omissions, digit widths and counts, sheets and resource limits fit the configuration. With M the native columns fit on one sheet. | `Spec/Defs/Domain::Registration.ValidPublic` | Verifier | Derive these restrictions from checked registration bytes and authenticate the registration digest. |
| The trace and RAM exponents lie in range. Record IDs increase strictly and only enabled types occur. Each capacity is positive, fits in 32 bits and respects its limit. Counts fit their capacities. Total capacity fits the padded cycles. | `Spec/Defs/Admission::admitHeader`, `Spec/Defs/Domain::recordsAdmitted` | Verifier | Prove that decoding and checking the record block enforce these bounds. |
| The layout is canonical. The aligned RAM window fits without wrapping and contains the image, code and public I/O. Lean also checks final PC bounds and alignment, advice regions and protected ranges here; Rust checks the last two later. | `Spec/Defs/Program::admitBase` | Verifier | Derive these facts from the corresponding Rust statement checks. |
| The trace exponent matches the header. Table dimensions, public I/O words and untrusted advice size fit the registration. | `Spec/Defs/Admission::dimensionsAdmitted`, `Spec/Defs/Admission::statementCapsAdmitted` | Verifier | Construct the checked dimensions from the header and statement. |
| The integer plan is absent exactly when no M slots are reserved. Otherwise it must match the plan computed from capacities, even with zero live records. | `Spec/Defs/Plan::bitzPlanAdmitted` | Verifier | Derive the plan directly and prove agreement with Rust's selection algorithm. |
| Placement matches the verifier's choice from capacities. The widths fit, the combined row exponent is at most 32 and the aligned rectangles have the right sizes in order, fit outside the native data and do not overlap. | `Spec/Defs/Placement::PlacementAdmitted`, `Spec/Defs/Placement::selectedPlacement` | Verifier | Prove that Rust selects the same rectangles and that successful selection guarantees the layout checks. |
| Sheet and digit limits, committed row sizes, tile counts, expanded coefficients and pointer reads fit the budgets. | `Spec/Defs/Admission::GeometryAdmitted` | Verifier | Certify these bounds when computing placement. |
| Admission succeeds for this exact statement, header, placement and plan. The program exponent also equals the shape's bytecode exponent. | `Spec/Defs/Instance::Instance.accepted`, `Spec/Defs/Instance::Instance.bytecodeExponent` | Verifier | Build the instance from the successful result and take the exponent from its program. |

Compare `crates/binary-jolt-verifier/src/statement/registration.rs::CheckedInputs::admit_registered_header`
and `crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::with_native_entries`.
Admission checks the final PC's location. The execution proof must still
establish that the program halts there.

Rust decides chunk roles in
`crates/binary-jolt-verifier/src/admission/descriptor/route.rs::DescriptorFields::permits_chunk_roles`
and `crates/binary-jolt-verifier/src/admission/descriptor/domain.rs::RegistrationDescriptor::validate_context`.

#### Advice and protection checks in Rust

[`admitBase`](../BinaryJoltQed/Spec/Defs/Program.lean) checks the advice
regions and the protected words during admission, before any challenge,
and rejects with `protectionLayout` or `adviceRegion`. Rust makes the
corresponding checks later, in
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::RamProtection::draw`,
after the native memory-read challenges. It rejects with
`BinaryJoltVerifierError::MemoryLayout` or
`BinaryJoltVerifierError::Advice(AdviceError::Region)`. The
rejection order therefore differs: Rust first draws the earlier challenges,
so a proof that also fails an earlier stage returns that stage's error
instead.

### Completeness alone requires an honest trace

| Requirement in plain words | Lean (`Path::decl`) | Responsible party | Way to remove or weaken it |
| --- | --- | --- | --- |
| One step count gives an admissible Sail run within the trace and record bounds. | `Piop/Composition/Statements::HonestProverInput.run`, `Spec/Defs/Relation::SailRelation` | Honest prover and Sail model | Derive the run from a verified execution. Completeness applies only to true statements. |
| The same step count gives the header's final PC, exact counts of M instructions writing to registers other than `x0` and default capacities for each M class and each crossing family. | `Piop/Composition/Statements::HonestProverInput.header`, `Spec/Defs/HonestHeader::honestHeader` | Honest prover | Use `Piop/Composition/Proofs/PolicyComplete::binaryJolt_complete_of_policy` for a fixed capacity profile. |
| The padded length per sheet is a power of two with the declared exponent. The sheets encode the native rows and both kinds of records at the admitted locations. | `Piop/Composition/Statements::HonestProverInput.traceExponent`, `Piop/Composition/Statements::HonestProverInput.table`, `Piop/Composition/Defs/Witness::HonestTable.encoding` | Honest prover | Construct the sheets from the run and prove the Rust encoder produces them. |

The [default policy](../BinaryJoltQed/Spec/Defs/HonestHeader.lean) omits
unused types and rounds capacities up by a ladder rule (9 becomes 10).
A fixed profile can reserve unused types. It rejects excess counts and use
of an omitted type. The completeness conclusion imposes no further
condition on the output pair.

[`honestProverInput_iff`](../BinaryJoltQed/Piop/Composition/Proofs/Machine.lean)
makes the shared step count explicit. `HonestTable.encoding` never reads
its `steps` parameter. The Sail run determines the halt time. The matching
header gives `haltPc inst steps = inst.finalPc`, which
[`admissibleRun_iff_machine`](../BinaryJoltQed/Spec/Proofs/Machine.lean)
requires in addition to the run.

Lean proves [`validInstance_of_admission` and `source_rows_and_code_protected`](../BinaryJoltQed/Spec/Proofs/Machine.lean)
from the instance, including its preprocessing evidence. These give machine
validity, agreement between rows and instructions in both directions and
protection of every code word. Given a valid configured instance, that
protection and a bounded admissible Sail run,
[`honestPremises_of_sailRun`](../BinaryJoltQed/Machine/Run/Proofs/Statements.lean)
establishes [`HonestPremisesOfSailRun`](../BinaryJoltQed/Machine/Run/Statements.lean).
The machine repeats the halted state through the padded trace, preserving
protected words and satisfying `Constraints.Run.HonestPremises`. For mask 3,
[`honestTable_of_run`](../BinaryJoltQed/Piop/Composition/Proofs/Machine.lean)
constructs tables satisfying the identities from the run and matching default
header. This proof does not certify the Rust prover's tables.

## Rust correspondence and its limits

The Rust entry point is `crates/binary-jolt-verifier/src/verifier/entry.rs::verify`.
The [mask-3 corollaries](../BinaryJoltQed/Piop/Composition/Proofs/Statements.lean)
and their [configured counterparts](../BinaryJoltQed/Piop/Composition/Configured/Proofs/Statements.lean)
start after decoding. They use the header to select the protocol. They
never turn the proof body into an interactive transcript. To conclude
that the extracted step count is valid, one still needs an accepting
interaction without a bad draw.

### Additional premises for decoded proofs

| Requirement in plain words | Lean (`Path::decl`) | Responsible party | Way to remove or weaken it |
| --- | --- | --- | --- |
| The decoded exponents lie in range (trace 1–31, RAM 5–32, bytecode 1–28, trace plus sheet exponent at most 32). Address widths match the base layout. Advice must fit the role and program form. Conditional fields must have the prescribed types. | `Verifier/Dims::Dims`, `Verifier/DecodedProof::DecodedProof` | Decoder and verifier | Derive these properties from a verified parser for the supported executions. |
| One well-formed record block fits the cycle budget and fixes the M and Xbigint counts, the M reservation flag and family exponents. | `Spec/Defs/Header/Decoded::DecodedExecution` | Decoder | Compute the fields directly from the checked block. |
| Given knowledge soundness for all shapes in scope, specialize it to these dimensions and records with any supplied placement and plan. This step needs no admission. | `Piop/Composition/Proofs/Statements::soundness_of_proof` | Caller selects the mask or scope and supplies the general result | Apply `binaryJolt_rbrKnowledgeSound` with the prime-count premise. |
| The admitted result requires the mask or scope, prime-count premise, admission, bytecode equality, listing and digest. Also check public program, single execution, no external advice and equality of the placement and commitment sheet exponents. | `Piop/Composition/Proofs/Statements::soundness_of_admitted_proof`, `Spec/Defs/Header/Decoded::Header.ofProof` | Verifier and trusted preprocessing | Carry the role, program form and advice through decoding. Derive the sheet count from placement and check the program. |

`Header.ofProof` drops the program form, role and advice indices. The admitted
corollary checks them separately, identifies the decoded dimensions with the
admitted ones and ties the interactive claim to the decoded trace bound,
record limits and final PC. Neither corollary authenticates a registration
digest or verifies the proof's commitment scheme.

### Placeholders in the decoded proof

A placeholder records less information than Rust needs to verify a message.
The following gaps concern [`DecodedProof`](../BinaryJoltQed/Verifier/DecodedProof.lean)
and its message types. The [interactive script](../BinaryJoltQed/Piop/Composition/Defs/Script.lean)
defines its own messages and checks.

| Part of the decoded proof | Information still missing |
| --- | --- |
| [`CoreBatch`](../BinaryJoltQed/Verifier/Stages/Configured.lean) | Only a single public RV64I execution with one sheet and no advice uses the base messages. Elsewhere `ExtendedBatchPlaceholder` stores lists of nonces, rounds and values without checking their shapes. `PointNonceAt` permits any 64-bit word off that route. |
| [`ExtendedProgramTableBatch`](../BinaryJoltQed/Verifier/Stages/Memory/HostedRecords.lean) | The decoder must check output widths and message order, including the records that read or update memory through ports. |
| [`UnshapedRounds`](../BinaryJoltQed/Verifier/Stages/Configured.lean) | The type leaves round counts, degrees and nonce list lengths unchecked, including in the [column](../BinaryJoltQed/Verifier/Stages/Reduce/Columns.lean), [image](../BinaryJoltQed/Verifier/Stages/Memory/ImageReduction.lean) and [advice](../BinaryJoltQed/Verifier/Stages/Advice.lean) reductions. |
| [Integer and Keccak messages](../BinaryJoltQed/Verifier/Stages/Arithmetic.lean) | `ArithmeticFrontPlaceholder` stores only the auxiliary commitment flag. `CoverageRegistrationPlaceholder`, `RecordClosingPlaceholder`, `AuxiliaryOpeningPlaceholder` and `KeccakReductionPlaceholder` record only presence. |
| [Commitments and openings](../BinaryJoltQed/Verifier/Commitment/Scheme.lean) | `whirScheme` ignores dimensions in `WhirCommitmentPlaceholder`, `WhirOpeningPlaceholder` and `WhirCommittedOpeningPlaceholder`. Even the transparent test scheme uses `TransparentStaticOpeningPlaceholder` for a committed program. |

Some table fields also have dummy values, for a different reason.
[`laneWitness_placeholders`](../BinaryJoltQed/Protocol/Constraints/Witness.lean)
proves that changing the RV64I row's `exit`, `mode` and `tag` or the history
fields `prevAddress` and `prevFT2` leaves the lane words unchanged.
[`comparisonOf`](../BinaryJoltQed/Piop/Integer/Records/Defs/Sparse.lean)
supplies a default comparison for operations without one.

The [executable Lean verifier](executable-layer.md) covers the separate
one-sheet public RV64I route. [`Chain.verify_sound`](../BinaryJoltQed/Verifier/Chain.lean)
starts from **Lean** acceptance of bytes and establishes decoding, admission,
seven batch replays, completion of the challenge schedule and a transparent
opening check that reveals the table. The [WHIR stream proofs](../BinaryJoltQed/Verifier/Commitment/Whir/Stream.lean)
describe reads of a different format. Neither result transfers the interactive
guarantees to Rust.

The [CI workflow](../../.github/workflows/binary-jolt-qed.yml) compares generated
tables and [fixtures](executable-layer/validation.md) with Rust. The
[citation checker](../scripts/citations/check_citations.py) resolves recognized
references in tracked files and checks ranges where present. It can miss
unrecognized syntax, skips the [adapted Hart files](../BinaryJoltQed/Hart/README.md)
and cannot check a formula against an implementation. The
[event comparison](executable-layer/mask3-events.md) is manual.

### Executable differences by module

Count the comments with `rg -U -c 'Epoch\s+5\s+changes\s+this' BinaryJoltQed/BinaryJoltQed`
at the repository root. There are **14 literal markers**. Two further passages in
`Arithmetic` describe the same boundary without that phrase. The 16 sites below
include overlapping issues and extensions outside mask 3. The separate
[catalogue note about bytecode](executable-layer/epoch5-port.md) concerns
a transcript rule that the executable public verifier already implements.

| Module | Sites | Check against epoch 5 |
| --- | --- | --- |
| [ProofHeader](../BinaryJoltQed/Verifier/ProofHeader.lean) | 7 | Overview, `FamilyExponents`, `FamilyExponents.keccakOccupied`, `FamilyExponents.binaryOccupied`, `ClassCounts`, `ClassCounts.integerLive`, `ClassCounts.bigintLive`. Derive exponents from capacities. Zero live calls do not exclude a reservation. |
| [DecodedProof](../BinaryJoltQed/Verifier/DecodedProof.lean) | 4 | `DecodedProof`, `DecodedProof.familyExponents`, `DecodedProof.classCounts`, `DecodedProof.routerSlots`. Recover projections from the same record block. The gather combines claims by trace source. Check its ordinary output even without ports. Active port providers add one shared memory claim and one increment claim per provider. |
| [Arithmetic](../BinaryJoltQed/Verifier/Stages/Arithmetic.lean) | 2 marked, 2 related | `FrontExtensions.keccakReduction` uses `FamilyExponents.keccakOccupied`. Rust requires the check whenever a partition has capacity. `CoverageRegistrationPlaceholder` records only presence. Check the membership draw and contribution separately. Reserved M ranks require both even at zero live count. |
| [HostedRecords](../BinaryJoltQed/Verifier/Stages/Memory/HostedRecords.lean) | 1 | `ExtendedProgramTableBatch` tests `ClassCounts.bigintLive`. Rust keeps the bridge, ports and opening checks for a reserved Xbigint class even with zero calls. |

The results exclude continuation proofs and committed programs. The
[extension families](../../docs/book/src/04-families.md) outside mask 3
include Zbc for carry-less multiplication, Xgf128 for arithmetic in the binary
field of size 2¹²⁸, Xkeccak for the Keccak permutation and hashing, and Xbigint
for modular multiplication (`MULMOD`) and inversion on 256-bit operands.
A memory port lets a record read or update memory in the cycle of a call.

Compare `crates/binary-jolt-verifier/src/statement.rs::FamilyDescriptor::has_bigint_records`
with `crates/binary-jolt-verifier/src/statement/bigint/ports/tests.rs::bigint_rebind_checks_capacity_and_keeps_the_port_cube`.
The test reserves 18 MULMOD records and includes a live count of zero.
For M, check the [one-rank case](executable-layer/mask3-events.md) and the
[bytecode batch](../BinaryJoltQed/Piop/Integer/Bridge/ConfiguredStatements.lean).

## Sail and the start of execution

The claim starts **after initialization**. Lean proves properties of the
[RISC-V model translated from Sail](../../third-party/sail-riscv-lean/).
Trust in the intended execution requires reviewing the following choices.
The conditions on a run are premises for completeness and conclusions of
successful extraction.

1. **Processor and privilege.** The [selected modules and settings](../../third-party/sail-riscv-lean/sail-import/PROVENANCE.toml)
   give RV64IMAC with Zca, Zicsr and Zbc, machine mode only, no virtual
   memory, no physical memory protection entries and no floating point.
   [`StepInvariant`](../BinaryJoltQed/Hart/Step.lean) requires an active
   processor, readable registers, zero interrupt enables and delegation
   (`mie` and `mideleg`), the compressed-instruction bit set and no expected
   landing pad. Sail dispatches no machine-mode interrupt under this invariant.
2. **Initial state.** [`sailInit`](../BinaryJoltQed/Spec/Defs/Relation.lean)
   sets the entry PC, clears integer registers, installs the platform
   registers and [`resetMisa`](../BinaryJoltQed/Hart/Decode.lean), disables
   the host interface and fills the window with little-endian words from
   the program image XOR the public input. Lean proves
   [`represents_sailInit`](../BinaryJoltQed/Spec/Proofs/Machine.lean) for
   every instance. The caller supplies no initial Sail state. The model
   bypasses `sail_model_init` because `legalize_senvcfg` queries Zicboz and
   Zicbom. The [module selection](../../third-party/sail-riscv-lean/sail-import/PROVENANCE.toml)
   omits their enablement rules and Sail fails an assertion.
3. **Instruction set.** Sail's decoder accepts more than the
   [source language](../BinaryJoltQed/Machine.lean). Before the halt,
   [`FetchesListed`](../BinaryJoltQed/Spec/Defs/Relation.lean) requires a
   listed instruction at a four-byte-aligned PC. It excludes environment
   calls (`ECALL`) and halt markers and permits M only when enabled. The
   language excludes atomics, compressed instructions and control register
   instructions. [`SourceDecodes.sail`](../BinaryJoltQed/Refinement/Instructions.lean)
   relates ordinary source words to Sail under the processor invariant and
   reset ISA register. The local decoder treats FENCE.TSO as a fence.
4. **Memory.** [`platformPma`](../BinaryJoltQed/Hart/Platform.lean) permits
   reads and writes in I/O from `0x40000000` to `0x80000000` exclusive.
   RAM starts there and also permits execution.
   [`WithinWindow`](../BinaryJoltQed/Spec/Defs/Relation.lean) requires each
   entire access to fit the admitted window. [`Window.locate`](../BinaryJoltQed/Machine.lean)
   enforces natural alignment unless Zicclsm is enabled. Sail splits
   misaligned 2-, 4- and 8-byte accesses into bytes in increasing address
   order. The [load](../BinaryJoltQed/Refinement/Load/Execute.lean) and
   [store](../BinaryJoltQed/Refinement/Store/Execute.lean) proofs rely on
   [`memory.misaligned.byte_by_byte`](../../third-party/sail-riscv-lean/sail-import/rv64d_jolt.json).
   Compare [`vmem_read_of_bytes`](../BinaryJoltQed/Hart/Misaligned.lean) and
   [`vmem_write_of_bytes`](../BinaryJoltQed/Hart/MisalignedStore.lean) with
   the [two-word memory argument](arklib-model/mask3-ports.md).
5. **Successful execution.** [`Retires`](../BinaryJoltQed/Spec/Defs/Relation.lean)
   requires the active processor's internal success result as well as
   `try_step` returning `false` with the next state. A trap can also return
   `false`. [`step_refines`](../BinaryJoltQed/Refinement.lean) gives that
   return value and a corresponding successor for the subset `Instr.inS1`
   under its hypotheses. For successful retirement across instruction
   classes see [`SailStepOfExec`](../BinaryJoltQed/Machine/Run/Statements.lean)
   and [`sailStep_of_exec`](../BinaryJoltQed/Machine/Run/Proofs/Statements.lean).
6. **Halt convention.** [`HaltsAs`](../BinaryJoltQed/Spec/Defs/Relation.lean)
   checks an aligned PC pointing to a listed `EBREAK` for panic or
   `jolt.success` for normal termination. Only the preceding instructions
   must retire. Sail need neither fetch nor execute the marker. The run
   may halt exactly at the padded cycle limit.

### Termination and memory masks

Lean's admission derives two memory masks from the public layout. Rust
derives the protected words later, in the memory-read stage
([see above](#advice-and-protection-checks-in-rust)).

* [`protectedWordsOf`](../BinaryJoltQed/Verifier/Memory.lean) clips the code
  extent, stack canary, public input and both advice regions to the window.
  [`KeepsProtected`](../BinaryJoltQed/Spec/Defs/Relation.lean) requires every
  byte of each overlapping eight-byte word to stay unchanged at every step.
  A store can write the same value back.
* [`PublicIo.of`](../BinaryJoltQed/Verifier/Memory.lean) converts `inputStart`
  and `outputEnd` to word indices. [`BaseAdmitted.ioMask`](../BinaryJoltQed/Spec/Defs/Program.lean)
  selects the interval from the first inclusive to the second exclusive.
  `BaseAdmitted.valIo` places the input and output bytes there and fills
  partial words and unused space with zeros. At halt,
  [`OutputsAre`](../BinaryJoltQed/Spec/Defs/Relation.lean) checks all selected
  bytes, including that padding.

### Review of the processor model

Check the [model, compiler and runtime revisions](../../third-party/sail-riscv-lean/sail-import/PROVENANCE.toml)
and [patches](../../third-party/sail-riscv-lean/sail-import/PATCHES.md).
One compiler patch fixes arithmetic precedence. Three model patches adapt
handwritten Lean support, specialize reservations, privilege and memory
rules, and remove unused floating-point axioms and an opaque entropy source.
The generated Zicclsm and Zbc patches let the checker reverse those
differences on a copy. The processor settings themselves affect the proof.
Neither local digest checks nor [full regeneration](sail/design.md)
establish agreement with the instruction set specification.

Compare the [RISC-V ISA manual, v20260120](https://docs.riscv.org/reference/home/)
cited in [Hart/Instruction](../BinaryJoltQed/Hart/Instruction.lean) with
[`Instr` and `exec`](../BinaryJoltQed/Machine.lean). Volume I covers RV32I,
RV64I and M, including sign extension, shifts, division by zero and overflow.
Check loads and stores against Volume I and the physical memory attributes
and misalignment rules in Volume II. Compare machine status, trap handling
and retirement with Volume II as well.

### Standalone RV64I premises

The following hypotheses apply only to the standalone results. The caller
supplies `pub.ioMask` and, for protection, the intervals `ws`. An all-false
I/O mask makes [`OutputsMatch`](../BinaryJoltQed/Run/State.lean) vacuous.

Both [Sail lifts](../BinaryJoltQed/Run/Statements/RV64I.lean) assume `SoundPremises`
over a field of characteristic two with decidable equality and an aligned RAM
window that does not wrap. The caller supplies valid dimensions, encoded rows,
an aligned program without M and the constraint equations at a terminal point
with claimed column values. Both results give a first halt with matching
public outputs. At every prefix through that halt, running Sail from the supplied
state reaches a state representing the extracted machine state.

| Applies to | Additional evidence |
| --- | --- |
| Both | [`Represents`](../BinaryJoltQed/Refinement/Relation.lean) relates the supplied initial Sail state to the extracted initial state. Check PC, nonzero registers, every RAM byte, instruction encodings and intact code, the step invariant, reset ISA register, disabled host interface, platform regions, window lower bound and cleared privilege override (`MPRV`). |
| `sailExtractSound` | `StoresRefine` quantifies over every number of steps from the extracted start. For every reachable successful store step and **every** Sail state representing its source, `try_step` must return `.ok false` with a state representing its successor. |
| `sailExtractSoundProtected` | `ProtectionPremises` supplies the `ProtectedStoresKeep` table equation, protection of every word containing a byte of a valid row and a matching row for every listed instruction. The proof derives `StoresRefine`. |

Standalone soundness needs an instruction for each valid row. Completeness
assumes `Run.HonestPremises`, including aligned data accesses, a layout that
fits one sheet, a nonwrapping aligned PC range, a row for each instruction
and a padded run from the public start to the selected halt, PC and outputs. Protected
completeness also assumes every step preserves the protected words. There is no
whole-run derivation of these standalone completeness premises from a Sail run.
The example [`represents_satisfiable`](../BinaryJoltQed/Refinement/Relation.lean)
gives one pair of matching states. The standalone results neither derive both
sets of premises from one validity check nor exhibit an instance satisfying all
of them together. The configured PIOP covers mask 0 with its own validity check.

[`StaysInside`](../BinaryJoltQed/Refinement/Relation.lean) requires `exec` to
succeed with a listed successor PC. [`step`](../BinaryJoltQed/Machine.lean)
additionally looks up the current instruction and checks both PC alignments.
[`StaysInsideOfSailRetires`](../BinaryJoltQed/Machine/Run/Statements.lean)
derives `StaysInside` given matching states, an aligned listed instruction other
than an environment call or halt, an in-window access, successful retirement
and a listed next Sail PC.

## Extraction and the error bound

The [interactive verifier](../BinaryJoltQed/Piop/Composition/Defs/Protocol.lean)
in `binaryJoltReduction` runs `binaryJolt`. Compare its
[explicit script](../BinaryJoltQed/Piop/Composition/Defs/Script.lean)
with the [Rust events](executable-layer/mask3-events.md) for message order,
weights, rejections and queries. [`partialQuery`](../BinaryJoltQed/Piop/Composition/Defs/Auxiliary.lean)
uses the packed auxiliary table for partial openings. Both ideal oracles
enforce consistency by definition, without authentication paths.

Lean checks [`binaryJoltScript_eq`](../BinaryJoltQed/Piop/Composition/Proofs/Script.lean),
[`base_batches_sound`](../BinaryJoltQed/Piop/Composition/Configured/Proofs/Base/Sound.lean),
[`m_batches_sound`](../BinaryJoltQed/Piop/Composition/Configured/Proofs/Integer/Sound.lean)
and [`replay_of_identities`](../BinaryJoltQed/Piop/Composition/Proofs/Machine.lean).
**Soundness allows arbitrary prover tables.**

### Backward extraction

For every shape, there are validity tests for candidate witnesses at each
transcript prefix and maps that take candidates back across each message.
For each instance and every prefix before a challenge, a **bad draw** lets
*some* valid candidate after the draw map to an invalid candidate before it. The candidate may depend on the draw. A challenge node is
the position of the draw in the protocol tree. One draw can be a whole vector.

The [knowledge theorem](../BinaryJoltQed/Piop/Composition/Statements.lean)
uses ArkLib's `OracleVerifier.rbrKnowledgeSoundness`. Compare
`ArkLib/Interactive/Security/RoundByRound/KnowledgeSoundness.lean` in the
pinned ArkLib package with Benedikt Bünz, Alessandro Chiesa, Giacomo Fenzi
and William Wang, [Linear-Time Accumulation Schemes, Definitions 4.1 and 4.2](https://eprint.iacr.org/2025/753.pdf#page=28).

* ArkLib requires one direction at each endpoint. On acceptance, `extractLeaf`
  maps any valid output witness to a valid final candidate. Here `()` is the
  only value of `Unit` and the output relation is `True`. The **input relation**
  checks the public output bytes. At the empty transcript, `extractRoot` must
  return a valid input witness for a valid candidate. It can return `none`
  for an invalid candidate.
* The intermediate maps act on every candidate. They may change the witness
  even across prover messages, where they must preserve validity backwards.
  Each challenge bound applies to all public statements of that shape.
  ArkLib imposes no extraction time bound and omits the paper's proximity
  parameter (the allowed fraction of oracle positions differing from a valid word).

The headline theorem asserts existence and does not specify a unique
extractor. [`extract_run`](../BinaryJoltQed/Piop/Composition/Proofs/Composition.lean)
also proves for **every** transcript that
`state.extractAlong input transcript () = some (replay input.1 transcript.1)`.
This extractor reads the entire first oracle message, including unqueried
entries. [`replay`](../BinaryJoltQed/Piop/Composition/Defs/Witness.lean)
searches the reconstructed trace through the state after the last cycle.
If it finds no halt, it returns the trace limit. A number alone does not
certify a run.

Acceptance without a bad draw gives a valid step count `n ≤ 2^logT`
satisfying [`HaltingSailRun`](../BinaryJoltQed/Spec/Defs/Relation.lean),
where `logT` is the base-two logarithm of the padded cycle count.
`FitsCapacity` bounds active M instructions (destination other than `x0`)
by the declared live count per class and their total by the plan's slots.
It bounds crossing loads and stores separately. Pairs of duplicate records cancel
in the [M coverage parity check](../BinaryJoltQed/Piop/Composition/Defs/Witness.lean).
Soundness therefore requires upper bounds on active instructions, without
requiring exact counts. See the [worked example](reader-path.md#a-worked-reading-of-knowledge-soundness).

### The path sum and the ledger total

The [ledger](../BinaryJoltQed/Piop/Ledger/Defs.lean) lists allowances in
verifier order. `binaryJoltError` sums them. Each nondeterministic challenge
uses one ledger position for [`binaryJoltNodeError`](../BinaryJoltQed/Piop/Composition/Defs/Error.lean).
Deterministic challenges cost zero. Shared draws count once. For a sampled
prime the ledger includes an extra 2⁻¹²⁸ for a composite candidate even
though the ideal sampler only returns primes. The path theorem gives no
universal numerical security level.

For one example, [`ledger_eq_base`](../BinaryJoltQed/Piop/Ledger/Proofs/Statements.lean)
applies without an integer plan, integer placement, crossing reservations
or growth beyond the native sheets. Let `t`, `a` and `b` be the base-two
logarithms of the padded cycle count, RAM word count and bytecode row count.
[Registration](../BinaryJoltQed/Spec/Defs/Domain.lean) limits them to
`t ≤ 26` and `a, b ≤ 20`. A [digit](../BinaryJoltQed/Protocol/Tables/Layout.lean)
groups consecutive address bits for a lookup. Admission permits at most 12
digits per address. Thus [`degreeFor`](../BinaryJoltQed/Verifier/Stages/Reduce/Cycles.lean)
is at most 13. The [base sum](arklib-model/ledger.md#base-case) is at most
`(70 + 29 × 26 + 4 × 20 + 2 × 20) / 2^128 = 944 / 2^128`.
For shapes with records, sum the [configured allowances](arklib-model/ledger.md#configured-case)
and check how far the result falls below one.

When an instance exists, [`PhaseCorrespondence.ordered`](../BinaryJoltQed/Piop/Composition/Defs/Correspondence.lean)
pairs the nondeterministic challenges on each path with all ledger positions
in order. A shape need not have an instance. In that case
[`headerMoves`](../BinaryJoltQed/Piop/Composition/Defs/Schedule.lean)
ends the protocol after the first commitment. The [path sum is zero](../BinaryJoltQed/Piop/Composition/Proofs/Position.lean)
and the probability claim is vacuous. The ledger can still exceed one.
For example, the type of `Shape.logT` permits 2¹²⁸. The numerator `6 + logT`
of the first outer challenge then exceeds the field size. Admission excludes
such exponents.

## Challenge distributions

Knowledge soundness uses a fresh uniform draw from each raw challenge
space, including the whole vector when a challenge has several coordinates.

* A binary-field coordinate has 2¹²⁸ possible values.
* When BitZ samples its modulus, the ideal draw is uniform over the primes
  in the chosen interval. A fixed modulus needs no such draw. Lean proves
  [`interval_nonempty`](../BinaryJoltQed/Piop/Composition/Proofs/Front.lean)
  by exhibiting a fixed prime in each interval. This suffices to define
  [`idealInterval`](../BinaryJoltQed/Piop/Composition/Defs/Arithmetic.lean)
  for completeness.
* For a wide draw modulo a prime `q`, [`WideDraw` and `decodeWide`](../BinaryJoltQed/Piop/Integer/Defs/Carriers.lean)
  first take a uniform 320-bit integer and then reduce it modulo `q`. Each
  residue has at most `⌈2^320 / q⌉` preimages. Its probability is therefore
  at most `1/q + 2⁻³²⁰`. The residues need not be uniform. This explains the
  extra term in the [error calculation](reader-path.md#the-error-along-a-path).

## Checking the prime counts

[`PublishedPrimeCountBound`](../BinaryJoltQed/Piop/Integer/Defs/PrimePlan.lean)
assumes all 60 lower bounds, even for a subsequent application to a fixed modulus.
For prime-table row `r = 1,…,12` and choice `e = 2,…,6`, set `U = 2^(128−r)`
and `L = eU/8`. The count includes `L` and excludes `U`. Both endpoints are
even and at least `2^114`, hence composite.

To bound the probability that a random prime divides a nonzero error,
divide an upper bound on its prime divisors in the interval by the published
count floor. The calculation uses Bennett, Martin, O’Bryant and Rechnitzer,
[Explicit bounds for primes in arithmetic progressions, Theorem 1.2](https://arxiv.org/pdf/1802.00085#page=5).
For moduli 3 through 100,000 and `x ≥ 8 × 10^9`, the authors bound the sum
of natural logarithms of primes at most `x` in a coprime residue class.
For modulus 4 and either residue 1 or 3, we can use the weaker error bound
`x/(160 ln x)` around `x/2`. Both endpoints meet the threshold.

Add the two bounds at each endpoint. Subtract the upper estimate at `L`
from the lower estimate at `U`. This bounds the log weights in `(L,U]`,
which contains the same primes as `[L,U)`. Each contributes at most `ln U`.
Dividing by that number gives the lower bound

`B = ((U − L) − (U/ln U + L/ln L)/80) / ln U`.

[`prime_count_lower`](../../scripts/binary_jolt_bitz_planner_vectors.py#L94-L97)
evaluates this expression. [`interval_constants`](../../scripts/binary_jolt_bitz_planner_vectors.py#L114-L126)
truncates the positive result and checks it against
[`prime_count_floor`](../../scripts/binary_jolt_bitz_prime.py#L31-L41).
The latter brackets each 80-digit rounded logarithm by the adjacent decimal
values and uses exact fractions thereafter. For a lower bound use the smaller
logs in the subtracted terms and the larger `ln U` as the final divisor.
Reverse those choices for an upper bound. Both bounds must be positive and
truncate to the same integer. Rounding down preserves the lower bound.

From the repository root, compare the output with `publishedPrimeCountFloor`
and `crates/binary-jolt-verifier/src/bitz/plan/tables.rs::INTERVALS`.

```sh
python3 -B - <<'PY'
from scripts import binary_jolt_bitz_prime as primes
from scripts import binary_jolt_bitz_planner_vectors as planner
for row in planner.interval_constants(primes, 12)[1]:
    print([entry[0] for entry in row])
PY
```

Reproducing these numbers checks the arithmetic. Lean does not prove the
analytic estimate or discharge the prime-count hypothesis. It does
[prove primality of the fixed moduli](../BinaryJoltQed/Piop/Integer/Proofs/PrimePlan.lean)
with `prothPrimes_prime`. See [the prime argument](../../docs/book/src/protocol/bitz.md#the-prime)
for how the count bounds the probability of hiding an integer error.

## Kernel and axiom audit

Run the [build and audit](../README.md#check-it-yourself) from a clean checkout. Lean’s
kernel checks that each proof has its declared type. The three standard axioms are
`propext` (equivalent propositions are equal), `Classical.choice` (choose an element of
an inhabited type) and `Quot.sound` (related representatives are equal in the quotient).

[CheckAxioms.lean](../CheckAxioms.lean) imports the [root module](../BinaryJoltQed.lean).
From the repository root run `python3 -B BinaryJoltQed/scripts/gen_index.py --check`
to verify that the root imports every library module. The audit examines retained declarations from those modules,
including the tests. It collects their transitive axioms, rejects other axioms and checks
uses of `sorryAx` against [owed-proofs.txt](../owed-proofs.txt). The checker
accepts proof gaps on this list and tracks declarations that depend on them. It also checks external
implementations and compiler overrides, except for Lean’s generated constructor indices.
Anonymous `example` proofs leave no retained declaration to audit.

Require **0 owed proofs and 0 dependent declarations**. To check the headline theorems
individually, open a scratch Lean file in this package after building it. The first three
queries should each report only the three axioms above.

```lean
import BinaryJoltQed
open BinaryJoltQed.Piop.Composition
#print axioms binaryJolt_complete
#print axioms binaryJolt_pathError_le
#print axioms binaryJolt_rbrKnowledgeSound
#print binaryJolt_rbrKnowledgeSound
```

Read the type in the last output too. A hypothesis appears as an argument or inside a
definition. It need not appear in an axiom list.

### Linter exceptions in Hart

The imported Sail sections contain 13 linter suppressions. Run
`rg -n 'unusedVariables|unusedSimpArgs' BinaryJoltQed/BinaryJoltQed/Hart` from the
repository root to inspect each occurrence. These options disable warnings for unused
variables or unused simplification arguments. They do not change kernel checking.

| File | `unusedVariables` | `unusedSimpArgs` |
| --- | --- | --- |
| [Instruction](../BinaryJoltQed/Hart/Instruction.lean) | 2 | 0 |
| [Memory](../BinaryJoltQed/Hart/Memory.lean) | 3 | 3 |
| [Registers](../BinaryJoltQed/Hart/Registers.lean) | 2 | 1 |
| [State](../BinaryJoltQed/Hart/State.lean) | 2 | 0 |

### Toolchain and dependencies

[lean-toolchain](../lean-toolchain) pins Lean 4.36.0. Each link below points to the exact
`rev` field in [lake-manifest.json](../lake-manifest.json). Check the package URL as
well as the revision. Tags alone do not identify the source that Lake used.

| Dependency | Inspect |
| --- | --- |
| [Mathlib v4.36.0](../lake-manifest.json#L66) | Fields, polynomials and finite sums |
| [ArkLib](../lake-manifest.json#L38) | Oracle protocols, completeness, knowledge states and extraction |
| [VCVio](../lake-manifest.json#L18) | Probabilities, oracle computations and SHA3-256 |
| [CompPoly](../lake-manifest.json#L28) | The concrete binary field with 2¹²⁸ elements |
| [PolyFun](../lake-manifest.json#L8) | The representation of interactive protocols |
| [lean-sail v8](../lake-manifest.json#L56) | The runtime for the extracted RISC-V model |

After the build populates `BinaryJoltQed/.lake/packages`, run the following from
the repository root to display and verify every Git pin, including
transitive dependencies. Inspect any local changes before relying on a matching revision.
The build also relies on the integrity of the toolchain and any precompiled artifacts.
For an independent source build, omit the cache download and rebuild in a fresh checkout.

```sh
(
cd BinaryJoltQed
python3 - <<'PY'
import json, subprocess
for p in json.load(open("lake-manifest.json"))["packages"]:
    if p["type"] != "git":
        continue
    def git(*args):
        return subprocess.check_output(
            ["git", "-C", ".lake/packages/" + p["name"], *args], text=True).strip()
    print(p["name"], p["url"], p["rev"])
    if (git("rev-parse", "HEAD") != p["rev"] or git("remote", "get-url", "origin") != p["url"]):
        raise SystemExit("Check the checkout of " + p["name"])
    if changes := git("status", "--porcelain"):
        print("Review local changes in", p["name"], changes, sep="\n")
PY
)
```

## Glossary

* **Admission** means the checks the verifier runs on the public statement
  and the proof header before the first challenge. It also selects the
  record placement and the integer-checking plan.
* **BitZ** is the subprotocol that checks the integer equations of M
  instructions modulo a prime, which is either fixed or sampled from a
  published interval.
* **Configuration mask** selects the instruction set. Bit 0 enables M
  (integer multiplication, division and remainder) and bit 1 enables
  Zicclsm (misaligned loads and stores). Mask 3 enables both.
* **Header** means the part of the proof read before the first challenge:
  the trace and RAM exponents, the final PC and the record declarations.
* **Ideal oracle** means a table the prover fixes once, which then answers
  every evaluation query exactly. A real deployment replaces it with a
  commitment scheme such as WHIR.
* **Instance** means the public input of one proof: the statement, the
  source instructions, the final PC, and evidence that admission succeeded
  and that preprocessing holds.
* **Ledger** means the list of per-challenge error allowances in verifier
  order. Its sum is the total error.
* **PIOP** (polynomial interactive oracle proof) means an interactive proof
  in which the prover sends polynomials as oracles that the verifier can
  query at chosen points.
* **Round-by-round knowledge soundness** means that an extractor can work
  backwards through any transcript, and each challenge spoils extraction
  with probability at most its own error. The definition is ArkLib's
  variant of Bünz, Chiesa, Fenzi and Wang, Definition 4.2.
* **Sail** is the formal RISC-V specification language. Lean uses a
  translation of the Sail RISC-V model.
* **Shape** means the data that fixes the message schedule: the
  registration, table sizes, record declarations, placement and
  integer-checking plan.
* **Sheet** means one committed table of bits with 256 columns and one row
  per padded cycle. A proof may commit several sheets.
* **Trace** means the sequence of execution cycles, padded at the halt.
  Each native row encodes one cycle before the prover adds extra records.
* **Rank** means a slot in a record table. A reserved rank may be unused.
* **Crossing family** groups loads or stores that span two memory words.
  The verifier reserves space separately for loads and stores.
* **Coverage** relates M records to cycles. Each active M cycle needs an
  odd number of matching records.
* **Advice** means extra data supplied to the execution. A reserved region
  in the memory layout does not imply an external advice proof.
* **Batch** means a group of checks that share protocol rounds.
* **Exponent level** means one stage of BitZ's check of exponentiation.
  With several levels the prover commits to intermediate values.
