import BinaryJoltQed.Verifier.Admit
import BinaryJoltQed.Verifier.Commitment.Transparent
import BinaryJoltQed.Verifier.ProofForm

/-!
# Proof dimensions

The dimensions of a proof are the base-two logarithms of four sizes: the number of cycles in the
padded execution trace, the number of RAM words, the number of rows in the padded program table
and the number of 256-column sheets of the committed trace table. These sizes and the base
address partition fix the seven core message shapes on the public RV64I path. Extended proofs
also depend on the admitted family placement, program geometry and challenge schedule. The
continuation role, program form and advice form determine which snapshots, image and advice
messages the prover sends.

The proof header allows up to $2^{31}$ cycles and the committed table up to $2^{32}$ rows.
The registration can restrict both sizes. The transparent fixture decoder also checks the
scheme's limit of $2^{20}$ rows because the prover sends the whole table in the opening.

## Main definitions

* `Dims`: the four exponents, each in the range the verifier accepts, the base partition of the
  address bits into chunks, the continuation role, the program form and the advice form.
* `Dims.logCommittedRows`: the base-two logarithm of the number of rows of the committed table.
* `DimsOf statement header dimensions`: the dimensions agree with the program and the proof.
* `Dims.validate`: the dimensions for the transparent RV64I fixture, if both exponents
  are in range and a chunk partition exists.

## Main results

This module states no theorems. The subtype that `Dims.validate` returns carries `DimsOf`.
-/

namespace BinaryJoltQed.Verifier

-- CHECK: crates/binary-jolt-verifier/src/proof.rs::check_trace_exponent applies the
-- selected registration's mask. crates/binary-jolt-verifier/src/statement.rs::check_row_exponent
-- bounds the entire table before the commitment scheme checks its own limit.
/-- The dimensions of a proof. The trace has $2^{\mathrm{logT}}$ cycles, the RAM has
$2^{\mathrm{logKRam}}$ eight-byte words, the program table has $2^{\mathrm{logKBytecode}}$ rows,
and the committed trace table has $2^{\mathrm{logCommittedSheets}}$ sheets of 256 columns.
This gives $2^{\mathrm{logT} + \mathrm{logCommittedSheets}}$ rows of 256 bits.
These sizes and the base address partition fix the seven core message shapes on the public
RV64I path. Extended proofs also depend on the admitted family placement, program geometry and
challenge schedule.
`crates/binary-jolt-verifier/src/proof/schedule.rs::geometry_for_role` -/
structure Dims where
  /-- The base-two logarithm of the number of cycles in the padded execution trace. -/
  logT : Nat
  /-- The base-two logarithm of the number of RAM words, which the prover chooses and writes
  in the proof header.
  `crates/binary-jolt-verifier/src/proof/execution_header/stream.rs::Header::log_K_ram` -/
  logKRam : Nat
  /-- The base-two logarithm of the number of rows in the padded program table. -/
  logKBytecode : Nat
  /-- The base-two logarithm of the number of 256-column sheets of the committed trace table.
  The execution trace fills one sheet; when an instruction family's records do not fit beside
  it, the commitment grows further sheets. Rust derives the number from the placement of the
  family records, which the family sizes in the proof header fix
  (`crates/binary-jolt-verifier/src/verifier/commitments.rs::commitment_geometry`). Lean does
  not model placement yet, so this is an explicit index. It is zero for a configuration without
  instruction families. -/
  logCommittedSheets : Nat
  /-- The trace exponent lies in the range of the proof header.
  `crates/binary-jolt-verifier/src/proof.rs::read_trace_exponent` -/
  hTrace : 1 ≤ logT ∧ logT ≤ Decode.logTMax
  /-- Every committed table fits in $2^{32}$ rows, including the extra sheets.
  `crates/binary-jolt-arith/src/family/segments.rs::MAX_LOG_ROWS` -/
  hRows : logT + logCommittedSheets ≤ 32
  /-- The RAM has at least $2^5$ words, as many as RV64I has registers, and at most $2^{32}$
  words: the range that the proof decoder accepts for any proof. A chunk of a continuation
  chain has a further cap of $2^{31}$ words, with checks of its configuration and padding,
  which continuation admission makes
  (`crates/binary-jolt-verifier/src/continuation.rs::Continuation::check_admission`) and these
  dimensions do not. -/
  hRam : Decode.RamExponentAdmitted logKRam
  /-- The program table has at least two rows and at most $2^{28}$ rows, the bound that
  `TrustedProgram.dimension` carries. Rust rejects a larger table
  (`crates/binary-jolt-arith/src/configuration.rs::Configuration::max_log_bytecode`), and the
  bound fixes at most 28 rounds for the program-table Sum-check. -/
  hBytecode : 1 ≤ logKBytecode ∧ logKBytecode ≤ 28
  /-- The number of bits in each chunk of a RAM address and of a program-table index, low bits
  first. -/
  widths : Protocol.Layout.ChunkWidths
  /-- The chunk widths are those of the base layout: the partition that the verifier derives
  from the two address sizes alone. When several partitions fit in one trace sheet, this fixes
  the one that determines the degree of the final Sum-check. With binary-field, Keccak or integer
  families Rust may select another partition during placement. Lean does not model this yet.
  `crates/binary-jolt-verifier/src/stages/link/binary/descriptor.rs::RetainedChoices`,
  `crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::with_native_layout` -/
  hLayout : layoutOf logKBytecode logKRam = some widths
  /-- The role of the proof in a chain of continuation proofs, which the statement fixes. It
  decides whether the proof carries an incoming or an outgoing snapshot, and the proof-of-work
  nonce for the public-output point is present only when the proof hands on no outgoing
  snapshot. `crates/binary-jolt-verifier/src/statement.rs::CheckedInputs::role` -/
  role : ContinuationRole
  /-- Whether the verifier holds the program or only a commitment to it, which the verifier's
  preprocessing fixes. A committed program has the committed form of the opening, and a
  committed program's proof without an incoming snapshot also has the image reduction. -/
  program : ProgramForm
  /-- How the execution uses advice. The proof's kind byte or the verifier's request decides it,
  as `AdviceForm` describes. -/
  advice : AdviceForm
  /-- Advice requires a committed program: the verifier admits advice only under the scoped
  registration row of a program key
  (`crates/binary-jolt-verifier/src/advice/mod.rs::scoped_row_for_entry`). -/
  hAdviceProgram : advice.isAdvised = true → program = .committedProgram
  /-- An advised proof carries the advised execution's header itself exactly when it has the
  single role. The verifier's request supplies no advised execution for a single proof
  (`crates/binary-jolt-verifier/src/verifier/entry.rs::Single`), and it rejects a chunk of
  another role for which the request supplies none
  (`crates/binary-jolt-verifier/src/verifier/entry.rs::Chunk::policy`). -/
  hAdviceRole : advice.isAdvised = true → (advice = .standalone ↔ role = .single)

/-- The base-two logarithm of the number of rows of the committed trace table, the row exponent
that the commitment and its opening use: the trace exponent plus the sheet exponent.
`crates/binary-jolt-verifier/src/verifier/commitments.rs::commitment_geometry` -/
def Dims.logCommittedRows (dimensions : Dims) : Nat :=
  dimensions.logT + dimensions.logCommittedSheets

-- CHECK: crates/binary-jolt-verifier/src/proof/execution_header/stream.rs::read_header
-- takes both exponents from the proof before determining the round counts.
-- crates/binary-jolt-prover/src/commitment/transparent.rs::TransparentCore::rows
-- checks the tighter row bound for the transparent fixture.
/-- The dimensions agree with the decoded header and the trusted program. The proof
is for a single public RV64I execution without advice, with a transparent opening. The trace
and RAM exponents fix the message sizes before the memory layout check. -/
structure DimsOf (statement : Statement) (header : Decode.Header) (dimensions : Dims) : Prop where
  /-- The trace length is the one declared in the proof. -/
  trace : dimensions.logT = header.logT.toNat
  /-- The RAM size is the one declared in the same proof. -/
  ram : dimensions.logKRam = header.logKRam.toNat
  /-- The program-table size is the trusted program's. -/
  bytecode : dimensions.logKBytecode = statement.program.logKBytecode
  /-- The proof is a single proof. -/
  single : dimensions.role = .single
  /-- The program is public. -/
  publicProgram : dimensions.program = .publicProgram
  /-- The execution reads no advice. -/
  unadvised : dimensions.advice = .none
  /-- The committed table has one sheet, since RV64I has no instruction families. -/
  oneSheet : dimensions.logCommittedSheets = 0
  /-- The transparent opening can disclose the whole committed table. -/
  transparentRows : dimensions.logCommittedRows ≤ Transparent.maxLogRows

-- CHECK: crates/binary-jolt-verifier/src/proof.rs::read_trace_exponent checks the
-- trace byte first. The transparent commitment imposes the tighter row bound.
/-- The message dimensions for the decoded proof header and the program in `statement`.
The result includes a proof of `DimsOf`. It is `none` when the trace length
or the RAM size is out of range or when no chunk partition of the two address sizes fits in one
trace sheet. This makes only the checks a proof decoder needs to fix the message shapes. The
program-table bound needs no check, since the trusted program carries it. Admission checks the
RAM size against the memory layout and checks the final program counter later. -/
def Dims.validate (statement : Statement) (header : Decode.Header) :
    Option {dimensions : Dims // DimsOf statement header dimensions} :=
  let logT := header.logT.toNat
  let logKRam := header.logKRam.toNat
  if hTrace : 1 ≤ logT ∧ logT ≤ Transparent.maxLogRows then
    if hRam : Decode.RamExponentAdmitted logKRam then
      match hLayout : layoutOf statement.program.logKBytecode logKRam with
      | none => none
      | some widths =>
        some ⟨⟨logT, logKRam, statement.program.logKBytecode, 0,
          ⟨hTrace.1, hTrace.2.trans (by decide)⟩, hTrace.2.trans (by decide),
          hRam, statement.program.dimension, widths, hLayout, .single, .publicProgram, .none,
          nofun, nofun⟩, rfl, rfl, rfl, rfl, rfl, rfl, rfl, hTrace.2⟩
    else none
  else none

end BinaryJoltQed.Verifier
