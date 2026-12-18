import BinaryJoltQed.Verifier.Commitment.Scheme
import BinaryJoltQed.Verifier.ProofHeader
import BinaryJoltQed.Verifier.Stages.Advice
import BinaryJoltQed.Verifier.Stages.Arithmetic
import BinaryJoltQed.Verifier.Stages.Memory
import BinaryJoltQed.Verifier.Stages.Memory.HostedRecords
import BinaryJoltQed.Verifier.Stages.Memory.ImageReduction
import BinaryJoltQed.Verifier.Stages.Reduce.Columns
import BinaryJoltQed.Verifier.Stages.Router.Slots
import BinaryJoltQed.Verifier.Stages.Snapshot

/-!
# Decoded proofs

A decoded proof contains the prover's messages as typed values,
without the byte encoding. The verifier runs one *composed protocol*: the commitment
to the trace table, a sequence of sub-protocols (mostly Sum-check batches) and the opening of the
commitment. `DecodedProof` is the record of that protocol's prover messages, with one field per
sub-protocol, holding that sub-protocol's own message record, in the order of the protocol's
rounds. A message that passes between sub-protocols, such as a supplied claim or a
proof-of-work nonce for a challenge drawn between two Sum-checks, has its own field at its place
in that order. The intended equivalence pairs each segment with its prover messages in
transcript order. Once each segment has an equivalence, the dependent path split and append
laws combine them. The current placeholders do not yet support this equivalence for extended
proofs.

The type is indexed by three values. The configuration (`Bytecode.Configuration`) says which
instruction extensions the program may use. The dimensions (`Dims`) fix the sizes, the
continuation role, the program form and the advice form. The commitment scheme
(`CommitmentScheme`) gives the types of the commitment and the opening proof. A field that the
protocol sends under a modeled condition uses `When`. If the condition fails, the field has
the one-element type `Unit`. Some schedule-dependent choices still use `Option`.

Lean models the core Sum-check batches on the base path (`Stages.onBasePath`): the base RV64I
configuration, a single proof of a public program without advice and a committed table of one
sheet. Off the base path each core batch holds a placeholder (`Stages.CoreBatch`), and the
messages of some instruction extensions have placeholder types (see `docs/trust.md`). The type does not constrain the
final program counter or any claimed value; the verifier checks those.

## Main definitions

* `pointNonceBound`: the exclusive bound on the proof-of-work nonce for one of the two random
  points that the verifier draws outside Sum-check rounds on the base path.
* `PointNonce`, `PointNonceAt`: such a nonce, bounded on the base path.
* `DecodedProof`: the record of the composed protocol's prover messages.
* `DecodedProof.pointVerifier`: on the base path, the verifier's proof-of-work state for the two
  random-point draws.

## Main results

This module states no theorems.
-/

namespace BinaryJoltQed.Verifier

open Bytecode Grinding Stages Stages.Arithmetic Stages.Memory.HostedRecords

/-- The exclusive upper bound on the proof-of-work nonce that the prover supplies before the
verifier draws the random point at `site`, on the base path. The verifier's draw schedule gives
the point's number of coordinates, which sets the proof-of-work difficulty, and a difficulty of
`bits` bits allows nonces below $2^{\mathrm{bits}+7}$. The bound is zero, allowing no nonce,
when the schedule gives the site no positive difficulty; this does not happen for valid
dimensions, because the point at `.f2` has at least seven coordinates and the point at `.output`
at least five.
`crates/binary-jolt-keccak/src/nonce.rs::GrindBits::nonce_bound` -/
def pointNonceBound (site : TauSite) (dimensions : Dims) : Nat :=
  let plan := nativePlan dimensions.logT dimensions.logKRam
  let difficulty := plan.findSome? fun
    | .point plannedSite length =>
      if plannedSite = site then (bitsFor length).toOption.join else none
    | .registerRead => none
  match difficulty with
  | some grindBits => grindBits.bound
  | none => 0

/-- A proof-of-work nonce for the random point at `site`, below the bound that the dimensions
fix on the base path. -/
abbrev PointNonce (site : TauSite) (dimensions : Dims) : Type :=
  {nonce : UInt64 // nonce.toNat < pointNonceBound site dimensions}

/-- The proof-of-work nonce for the random point at `site`: bounded as `PointNonce` on the base
path, and an unbounded 64-bit word elsewhere, where Lean does not compute the verifier's draw
schedule yet. -/
abbrev PointNonceAt (configuration : Configuration) (dimensions : Dims) (site : TauSite) : Type :=
  CoreBatch configuration dimensions (PointNonce site dimensions) UInt64

/-- A decoded proof stores the prover's messages of the composed protocol in one field
per sub-protocol in the order of the protocol's rounds, at configuration `configuration`,
dimensions `dimensions` and commitment scheme `scheme`. Every Sum-check message carries its own
round nonces, and each modeled round stores all its scheduled coefficients, zeros included,
because the verifier's transcript absorbs them.

The first four fields form the logical proof header. Checking an advised execution also
requires the parameter set from the trace commitment. The decoder must validate the
presence of conditional fields before constructing this value (see `docs/trust.md`).

The header's trace and RAM exponents are the indices `dimensions.logT` and
`dimensions.logKRam`. The decoder must check any registration digest,
repeated class counts and the advice binding before dropping them. For a chunk, it must also
compare the entire advice header with the checked execution in the request. Each proof-of-work
nonce belongs with the challenge it gates.
`crates/binary-jolt-verifier/src/proof/execution_header/stream.rs::ExecutionStream`,
`crates/binary-jolt-verifier/src/verifier.rs::verify_body`. Epoch 5 changes this. See docs/trust.md. -/
structure DecodedProof (configuration : Configuration) (dimensions : Dims)
    (scheme : CommitmentScheme) where
  /-- The program counter that the prover claims after the last cycle, absorbed with the
  statement. Admission, not this type, checks that it is a four-byte-aligned address of a row of
  the padded program table.
  `crates/binary-jolt-verifier/src/proof/execution_header/stream.rs::Header::final_pc` -/
  finalPc : UInt64
  /-- In the epoch-4 header Lean models, the header sends one exponent byte per enabled slot
  counted by exponent. The verifier restores the M and Xbigint zeros and absorbs the expanded
  vector as words in the statement instance. Epoch 5 changes this. See
  docs/trust.md. The epoch-5 header sends canonical record entries, and the
  statement instance absorbs their record words
  (`crates/binary-jolt-verifier/src/transcript.rs::statement_instance`,
  `crates/binary-jolt-verifier/src/transcript.rs::PayloadBuffer::push_records`). Rust derives an
  internal exponent vector from the entries and never reads it from the stream
  (`crates/binary-jolt-verifier/src/proof/execution_header.rs::RegisteredHeaderLayout::read_exponents`). -/
  familyExponents : FamilyExponents configuration
  /-- In the epoch-4 model, the M and Xbigint class counts determine placement. The verifier
  binds them through the placement digest after the statement instance and before the trace root
  (`crates/binary-jolt-verifier/src/bitz/placement.rs::commit_preamble`). Epoch 5 changes this.
  See docs/trust.md. Rust places the records by the declared capacities
  (`crates/binary-jolt-verifier/src/proof/execution_header/stream.rs::NativeExecutionHeader::admit_stream`),
  binds the live counts separately
  (`crates/binary-jolt-verifier/src/proof/execution_header/stream.rs::NativeExecutionHeader::bind_counts`)
  and absorbs both in the statement instance
  (`crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordEntries::statement_words`,
  `crates/binary-jolt-verifier/src/transcript.rs::PayloadBuffer::push_records`). -/
  classCounts : ClassCounts configuration dimensions.logT
  /-- The placement has an M pointer exactly when the record block reserves M ranks.
  The base path has no pointer. Configured executions check this flag against the block.
  `crates/binary-jolt-verifier/src/statement/integer.rs::FamilyDescriptor::has_integer_records` -/
  integerPointer : Bool := false
  /-- Only configurations with M can reserve M ranks.
  `crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer` -/
  pointerEnabled : integerPointer = true → configuration.m = true := by decide
  /-- A standalone advised proof supplies the length, advice commitment and chunk cap. The
  verifier reads the trace parameter set before building the preamble and checking the
  execution binding. It absorbs the execution digest and advice identity before verifying the
  trace commitment.
  `crates/binary-jolt-verifier/src/verifier/commitments.rs::bind_trace` -/
  adviceHeader : When (dimensions.advice == .standalone) Advice.StandaloneHeader
  /-- The commitment to the committed trace table, after the header and before the first
  Sum-check.
  `crates/binary-jolt-verifier/src/commitment.rs::BitsCommitmentScheme::read_stream_commitment` -/
  commitment : scheme.Commitment dimensions
  /-- The initial integer-arithmetic proof and the Keccak reduction, between the commitment
  and the constraint point. `FrontExtensions` describes when each runs.
  `crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body` -/
  frontExtensions : FrontExtensions configuration familyExponents integerPointer
  /-- The nonce for the random point of $6 + \mathrm{logT}$ coordinates at which the first
  core Sum-check checks the execution constraints (draw site `.f2`).
  `crates/binary-jolt-verifier/src/proof/stream.rs::Stream::nonce` -/
  constraintPointNonce : PointNonceAt configuration dimensions .f2
  /-- The first core Sum-check checks the execution constraints over $6 + \mathrm{logT}$
  variables at every constraint row and cycle. It ends in claimed evaluations of $Az$,
  $Bz$ and $Cz$, the products of the three constraint matrices with the witness. After those
  three, its values include BitZ's sparse endpoint values only when the arithmetic front has
  sparse members. The 128 partial sums of the auxiliary table follow only when the front commits
  to an auxiliary table. The batch hosts both.
  `crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream` -/
  spartanOuter : CoreBatch configuration dimensions (SpartanOuter.Msg dimensions.logT)
  /-- The verifier registers membership whenever it has a pointer, including when all
  reserved ranks hold padding.
  `crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
  coverageRegistration : When integerPointer CoverageRegistrationPlaceholder
  /-- The Sum-check over 17 slot variables that reduces $Az$, $Bz$ and $Cz$ to five evaluations,
  one per router, where a router is a column that selects one of several source columns at each
  cycle (`Protocol.Router`). The prover sends one shared evaluation at the end of the initial
  rounds that combine family claims when the verifier groups M claims by trace source, links
  Xbigint records to the trace or reduces Keccak claims. In the epoch-4 model, the link to Xbigint
  supplies the memory target and one increment target per occupied Xbigint class or Keccak
  partition, and in its absence an active Keccak reduction supplies them. Epoch 5 changes this.
  See docs/trust.md. In epoch 5 the prover always sends the native exit
  on the gathered route. Only when at least one port provider is occupied does it also send one
  shared memory target and one increment target per provider. The occupied Xbigint classes come
  before the occupied Keccak partitions
  (`crates/binary-jolt-verifier/src/sumcheck/stream.rs::Channel::reduce_prefix`). An M-only
  gather has no port provider. `crates/binary-jolt-verifier/src/verifier/lanes.rs::CycleSession::port_prefix`
  splits the increments and joins the Xbigint and Keccak prefixes.
  `crates/binary-jolt-verifier/src/bitz/bridge/ports/prefix.rs::PortExit`,
  `crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` -/
  routerSlots : CoreBatch configuration dimensions Router.Slots.Msg
  /-- The Sum-check over the cycle variables that reduces the five router evaluations to
  evaluations at one cycle point. It holds a nonce for the link draws only when that phase
  grinds at positive difficulty. Among its values it holds the M coverage weights only with M
  coverage, the reads only with a read plan, and the Xbigint cycle values only with Xbigint.
  `crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
  routerCycles : CoreBatch configuration dimensions (Router.Cycles.Msg dimensions.logT)
  /-- The verifier closes reserved M ranks even when no record is live. The separate
  Xbigint placeholder still tests its live counts.
  `crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
  recordClosing : When (closesRecords integerPointer classCounts.bigintLive) RecordClosingPlaceholder
  /-- The nonce for the random RAM address of $\mathrm{logKRam}$ coordinates at which the RAM
  read Sum-check checks the public output (draw site `.output`), present exactly when the proof
  hands on no outgoing snapshot: a proof that hands one on has no public output.
  `crates/binary-jolt-verifier/src/proof/stream.rs::Stream::nonce` -/
  outputPointNonce :
    When (!dimensions.role.hasOutput) (PointNonceAt configuration dimensions .output)
  /-- The Sum-check for register and RAM reads, including the public output check only when
  there is no outgoing snapshot. Off the base path it also holds the nonces of the comparison
  and RAM-protection draws that have positive difficulty.
  `crates/binary-jolt-verifier/src/proof/schedule.rs::geometry_for_role`,
  `crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::verify_stream` -/
  memoryRead :
    CoreBatch configuration dimensions (Memory.Read.Msg dimensions.logKRam dimensions.logT)
  /-- The reduction of the initial memory image of a committed program, present exactly for a
  committed program in a proof that starts the execution.
  `crates/binary-jolt-verifier/src/stages/memory/image/verify.rs::verify_stream` -/
  memoryImage :
    When (dimensions.program.isCommitted && !dimensions.role.hasInput)
      Memory.ImageReduction.Message
  /-- The reduction of the advice claims, present exactly for an advised execution in a proof
  that starts it.
  `crates/binary-jolt-verifier/src/advice/reduction.rs::verify_stream` -/
  adviceReduction :
    When (dimensions.advice.isAdvised && !dimensions.role.hasInput) Advice.Reduction
  /-- The continuation snapshot values that the role fixes.
  `crates/binary-jolt-verifier/src/continuation.rs::requests_with` -/
  snapshot : Snapshot.Message dimensions.role
  /-- The Sum-check over the cycle variables that reduces the register and RAM value claims to
  evaluations of the register write address, store flag and increment and of the RAM address
  at one cycle point.
  `crates/binary-jolt-verifier/src/stages/memory/value/verify.rs::verify_stream` -/
  memoryValue : CoreBatch configuration dimensions (Memory.Value.Msg dimensions.logT)
  /-- The program-table Sum-check reduces 15 claims on the base path to one address evaluation.
  A committed program also sends 256 program-column evaluations. Outside the base path this
  batch includes the record checks and memory-access evaluations in `ExtendedProgramTableBatch`.
  `crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::Inputs::reduce_stream`,
  `crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::Inputs::finish_stream` -/
  memoryBytecode :
    CoreBatch configuration dimensions (Memory.Bytecode.Msg dimensions.logKBytecode)
      (ExtendedProgramTableBatch configuration familyExponents classCounts)
  /-- The last Sum-check over cycles sends 256 trace-column evaluations on the base path.
  The selected address partition determines the base degree.
  `crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::verify_stream` -/
  reduceCycles :
    CoreBatch configuration dimensions
      (Reduce.Cycles.ReductionMessage dimensions.logT dimensions.widths)
  /-- The column reduction, present exactly when the committed table has growth sheets.
  `crates/binary-jolt-verifier/src/stages/reduce/cycles/columns.rs::verify_stream` -/
  columns : When (dimensions.logCommittedSheets != 0) Reduce.Columns.Message
  /-- The opening proof of the trace commitment, in the form that the program form selects.
  `crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` -/
  opening : scheme.Opening dimensions
  /-- The opening of BitZ's auxiliary table, present exactly when BitZ's front commits to one.
  `crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` -/
  auxiliaryOpening : When frontExtensions.commitsAuxiliaryTable AuxiliaryOpeningPlaceholder
  /-- The WHIR opening of the advice commitment, present exactly when `adviceReduction` is.
  `crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` -/
  adviceOpening :
    When (dimensions.advice.isAdvised && !dimensions.role.hasInput) WhirOpeningPlaceholder

-- keep: (b) A standalone RV64I proof cannot include any of the three integer segments.
example {dimensions : Dims} {scheme : CommitmentScheme}
    (proof : DecodedProof Configuration.rv64i dimensions scheme) :
    proof.frontExtensions.arithmetic.toOption = none ∧
    proof.coverageRegistration.toOption = none ∧ proof.recordClosing.toOption = none := by
  have off : proof.integerPointer = false := by
    apply Bool.eq_false_iff.mpr
    intro present
    exact Bool.false_ne_true (proof.pointerEnabled present)
  simp [ArithmeticFrontAt.toOption, When.toOption, closesRecords, ClassCounts.bigintLive,
    When.satisfies, Configuration.rv64i, off]

/-- On the base path, the verifier's proof-of-work state for the random-point draws before the
first draw: the nonces in the order of the draws and the draw schedule at these dimensions.
`crates/binary-jolt-verifier/src/grinding/vector.rs::VectorVerifier::planned` -/
def DecodedProof.pointVerifier {configuration : Configuration} {dimensions : Dims}
    {scheme : CommitmentScheme} (proof : DecodedProof configuration dimensions scheme)
    (onBase : onBasePath configuration dimensions = true) : VectorVerifier :=
  let outputNonces := proof.outputPointNonce.toOption.toList.map fun nonce =>
    (CoreBatch.base onBase nonce).val
  { nonces := (CoreBatch.base onBase proof.constraintPointNonce).val :: outputNonces
    plan := nativePlan dimensions.logT dimensions.logKRam }

end BinaryJoltQed.Verifier
