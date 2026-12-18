import BinaryJoltQed.Constraints.Run.Defs.Premises

/-!
# Configured whole runs: the honest witness and its record counts

The honest witness of a configured run is a Boolean table with two record lists: the straddle
records and the M records. This file characterizes it cycle by cycle (`CycleEncoding`,
`HonestEncoding`) and defines the record counts that the run determines (`mCount`,
`crossingCount`).

An M instruction whose destination is not `x0` (an active M instruction) lowers to an `ADVICE`
row. Its cycle has one M record, the operation with its two operands, the destination word, and
the integer fields that Rust's encoder computes from the operation and operands
(`crates/binary-jolt-arith/src/integer/rv64m.rs::Shape::encode`): the advice word, the native
position and three flags. The native row carries the position and flags
(`crates/binary-jolt-arith/src/integer/rv64m.rs::Record::write_trace_fields`), with the flags in
the columns that `crates/binary-jolt-arith/src/integer/view.rs::RecordFlag::field` names:
`ZeroDivisor` in `ShouldBranch`, `Overflow` in `JalrLowBit` and `KeysDiffer` in `KeysDiffer`.
An M instruction with destination `x0` lowers to a `NOOP` row and has no record. A load or store
that crosses a word has one straddle record and no other cycle has one.

The encoder and the BitZ equations are a parameter, `IntegerArgument`: the claim writer
instantiates it with Rust's `Shape::encode` and its equations, and proves that the encoder satisfies
the equations and that the equations force the destination word. The statements here hold for
every such argument.

## Main definitions

* `MOp`, `MOp.eval`, `MOp.width`, `IntegerFields`, `IntegerEncoder`, `IntegerFields.writeTo`,
  `MRecord`, `mRecordsAt`: the M records and the trace fields they set.
* `CommittedMRecord`, `MRecord.committed`, `MRecord.withCommittedAdvice`: the family data and
  the effect of truncating the advice word.
* `IntegerArgument`: the encoder with the BitZ equations it satisfies.
* `activeMOp`: the M operation of an instruction whose result is kept.
* `StraddleFamily`, `StraddleRecord.family`, `StraddleRecord.committed`, `crossingFamily`: the
  straddle family of a record, its committed part, and the family of a crossing access.
* `mCount`, `crossingCount`: the run-derived record counts.
* `CycleEncoding`, `HonestEncoding`: the honest witness, cycle by cycle and over a run.

## Main statements

None. `Constraints/Run/Statements.lean` states that an honest witness has the run-derived counts
(`HonestRecordCounts`) and `Machine/Run/Statements.lean` that it exists and is complete
(`ConfiguredHonestComplete`).
-/

namespace BinaryJoltQed.Constraints.Run

open BinaryJoltQed.Rv64i
open BinaryJoltQed.Rv64i.StraddleRecord (recordsAt)
open BinaryJoltQed.Bytecode (BaseWords BytecodeRow Configuration SourceParts)
open BinaryJoltQed.Protocol.Layout (ChunkWidths)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam logKBytecode)

/-! ## M records -/

/-- The thirteen M operations: the eight on 64-bit words and the five on 32-bit words. -/
abbrev MOp := MulDivOp ⊕ MulDivWOp

/-- The result of M operation `op` on `a` and `b`: `MulDivOp.eval` or `MulDivWOp.eval`, the
latter sign-extended to 64 bits. -/
def MOp.eval : MOp → Word → Word → Word
  | .inl op, a, b => op.eval a b
  | .inr op, a, b => op.eval a b

/-- The width $w$ of M operation `op`: 64 for the operations on 64-bit words, 32 for the word
operations. Only the low $w$ bits of the advice word are committed. -/
def MOp.width : MOp → ℕ
  | .inl _ => 64
  | .inr _ => 32

/-- The integer fields of an M record beyond its operands and result
(`crates/binary-jolt-arith/src/integer/rv64m.rs::Record`): the advice word $W$, the native
position, and the zero-divisor, overflow and keys-differ flags. -/
structure IntegerFields where
  /-- The advice word $W$; only its low $w$ bits are committed. -/
  advice : Word
  /-- The native position, in $[0, 64)$ on a trace. -/
  position : Fin 64
  /-- The zero-divisor flag. -/
  zeroDivisor : Bool
  /-- The overflow flag. -/
  overflow : Bool
  /-- The keys-differ flag. -/
  keysDiffer : Bool
  deriving DecidableEq

/-- An encoder of M records: the integer fields of operation `op` on operands `rs1`, `rs2`. Rust's
encoder is `crates/binary-jolt-arith/src/integer/rv64m.rs::Shape::encode`. -/
abbrev IntegerEncoder := MOp → Word → Word → IntegerFields

/-- The source parts `parts` with the position and flags of `fields` written into them: the
position into `pos`, `zeroDivisor` into `shouldBranch`, `overflow` into `jalrLowBit` and
`keysDiffer` into `keysDiffer`
(`crates/binary-jolt-arith/src/integer/rv64m.rs::Record::write_trace_fields`,
`crates/binary-jolt-arith/src/integer/view.rs::RecordFlag::field`). -/
def IntegerFields.writeTo (fields : IntegerFields) (parts : SourceParts) : SourceParts :=
  { parts with
    pos := BitVec.ofNat 8 fields.position.val
    shouldBranch := fields.zeroDivisor
    jalrLowBit := fields.overflow
    keysDiffer := fields.keysDiffer }

/-- An M record: the cycle it names, the operation, the two operands, the full destination word
after the write and the integer fields. -/
structure MRecord where
  /-- The cycle the record names. -/
  cycle : ℕ
  /-- The operation. -/
  op : MOp
  /-- The first operand. -/
  rs1 : Word
  /-- The second operand. -/
  rs2 : Word
  /-- The destination word after the write. -/
  rd : Word
  /-- The advice word, position and flags. -/
  fields : IntegerFields
  deriving DecidableEq

/-- The data for one live M record in the family rectangles. The class fixes the operation.
The rectangles store the cycle pointer and the low bits of the advice word.
`crates/binary-jolt-arith/src/integer/placement.rs::with_live_counts` -/
structure CommittedMRecord where
  /-- The cycle to read in the native table. -/
  cycle : ℕ
  /-- The operation of the class. -/
  op : MOp
  /-- The low 32 or 64 bits of the advice word, according to the operation. -/
  advice : BitVec (MOp.width op)

/-- The part of an M record that the family commits. The native table supplies the operands,
result, position and flags. -/
def MRecord.committed (record : MRecord) : CommittedMRecord :=
  ⟨record.cycle, record.op, record.fields.advice.setWidth (MOp.width record.op)⟩

/-- The M record with its committed advice zero-extended to a word. All native fields stay
unchanged because the width restriction applies only to the advice. -/
def MRecord.withCommittedAdvice (record : MRecord) : MRecord :=
  { record with fields := { record.fields with advice := record.committed.advice.setWidth 64 } }

/-- The integer argument the claim writer supplies: Rust's encoder
(`crates/binary-jolt-arith/src/integer/rv64m.rs::Shape::encode`) and the BitZ equations of one M
record (`Holds`, `docs/book/src/protocol/bitz.md`), with

* `complete`: the encoder's fields on the true result satisfy the equations;
* `committed`: the equations ignore advice bits above the operation’s width;
* `sound`: the equations force the destination word to be the operation's result, which is the
  integer record `Configured.IntegerRecord` the cycle theorems use. -/
structure IntegerArgument where
  /-- The encoder. -/
  encode : IntegerEncoder
  /-- The BitZ equations of one M record. -/
  Holds : MRecord → Prop
  /-- The encoder satisfies the equations on the true result. -/
  complete : ∀ (cycle : ℕ) (op : MOp) (a b : Word),
    Holds ⟨cycle, op, a, b, MOp.eval op a b, encode op a b⟩
  /-- The equations force the destination word. -/
  sound : ∀ record, Holds record → record.rd = MOp.eval record.op record.rs1 record.rs2
  /-- Truncating the advice preserves the equations in both directions. The operands, result,
  position and flags still come from the native row. -/
  committed : ∀ record, Holds record ↔ Holds record.withCommittedAdvice

/-- The M records of `records` that name `cycle`. -/
def mRecordsAt (records : List MRecord) (cycle : ℕ) : List MRecord :=
  records.filter fun record => record.cycle == cycle

/-- The M operation of an instruction whose result the machine keeps: an M instruction whose
destination is not `x0`. `Configured.lower` gives exactly these the `ADVICE` row. -/
def activeMOp : Instr → Option MOp
  | .mulDiv op rd _ _ => if rd = 0 then none else some (.inl op)
  | .mulDivW op rd _ _ => if rd = 0 then none else some (.inr op)
  | _ => none

/-! ## Straddle families -/

/-- The two straddle families, `StraddleLoad` and `StraddleStore`
(`crates/binary-jolt-arith/src/straddle.rs::Family`). -/
inductive StraddleFamily
  /-- `StraddleLoad`. -/
  | load
  /-- `StraddleStore`. -/
  | store
  deriving DecidableEq, Repr

/-- The family of a straddle record: `store` for a store kind, `load` otherwise. -/
def _root_.BinaryJoltQed.Rv64i.StraddleRecord.family (record : StraddleRecord) : StraddleFamily :=
  if record.kind.isStore then .store else .load

/-- The committed part of a straddle record: the record with the source word of a load set to
zero. The load family commits no source word
(`crates/binary-jolt-arith/src/straddle/geometry.rs::Segment`), and nothing reads it. -/
def _root_.BinaryJoltQed.Rv64i.StraddleRecord.committed (record : StraddleRecord) :
    StraddleRecord :=
  if record.kind.isStore then record else { record with source := 0 }

/-- The straddle family of instruction `i` in state `σ` of window `w`, when its access crosses a
word: a load or store that `Window.locate` places at byte offset `off` with
$\mathit{off}+\mathit{width}>8$. Other instructions and accesses give `none`. -/
def crossingFamily {K : ℕ} (w : Window K) (σ : State K) : Instr → Option StraddleFamily
  | .load op _ rs1 imm =>
    match w.locate (σ.read rs1 + sext imm) op.width with
    | some (_, off) => if 8 < off + op.width then some .load else none
    | none => none
  | .store op _ rs1 imm =>
    match w.locate (σ.read rs1 + sext imm) op.width with
    | some (_, off) => if 8 < off + op.width then some .store else none
    | none => none
  | _ => none

/-! ## Run-derived counts -/

section Counts

variable {K : ℕ} (prog : Program) (w : Window K) (σ₀ : State K) (T : ℕ)

/-- The number of cycles below `T` of the run of `prog` from `σ₀` that execute an active M
instruction of operation `op`. -/
def mCount (op : MOp) : ℕ :=
  ((List.range T).filter fun j =>
    ((run prog w j σ₀).bind fun σ => (prog σ.pc).bind activeMOp) = some op).length

/-- The number of cycles below `T` of the run of `prog` from `σ₀` whose access crosses a word and
belongs to family `fam`. -/
def crossingCount (fam : StraddleFamily) : ℕ :=
  ((List.range T).filter fun j =>
    ((run prog w j σ₀).bind fun σ => (prog σ.pc).bind (crossingFamily w σ)) = some fam).length

end Counts

/-! ## The honest witness -/

/-- The honest encoding of the cycle from state `σ` at index `j`, for configuration `cfg`, encoder
`encode`, chunk widths, public rows `pub`, program `prog` and window `w`: committed row `row`,
straddle records `straddle` and M records `integer` satisfy

* the cycle fetches `i`, lowers it to row `bc` under `cfg`, and has base words `base` and source
  parts `parts` that pass the obligations, the configured lane relation and the integer record;
* `row` is the committed row of `parts` at the bytecode index of the PC (`Run.committedRow`);
* for an active M instruction of operation `op`, `parts` carries the encoder's position and flags
  and exactly one M record names `j`, with the operands, destination word and integer fields;
  otherwise no M record names `j`;
* for an access that crosses a word, exactly one straddle record names `j`, of the access's
  family, and it agrees with the cycle; otherwise no straddle record names `j`. -/
def CycleEncoding (cfg : Configuration) (encode : IntegerEncoder) (widths : ChunkWidths)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (prog : Program)
    (w : Window (2 ^ logKRam widths)) (σ : State (2 ^ logKRam widths)) (j : ℕ)
    (row : Fin 256 → Bool) (straddle : List StraddleRecord) (integer : List MRecord) : Prop :=
  ∃ (i : Instr) (bc : BytecodeRow) (base : BaseWords) (parts : SourceParts),
    prog σ.pc = some i ∧ Configured.lower cfg w.lowestAddress σ.pc i = some bc ∧
    Obligations prog w σ bc base parts ∧
    Lane.CycleRelation (Configured.laneWords cfg w.lowestAddress bc base parts) ∧
    Configured.IntegerRecord bc base ∧
    row = BinaryJoltQed.Run.committedRow widths ((σ.pc - pub.pcBase).toNat / 4) parts ∧
    (match activeMOp i with
      | some op =>
        (encode op base.rs1Value base.rs2Value).writeTo parts = parts ∧
          mRecordsAt integer j =
            [⟨j, op, base.rs1Value, base.rs2Value, base.rdWriteValue,
              encode op base.rs1Value base.rs2Value⟩]
      | none => mRecordsAt integer j = []) ∧
    (match crossingFamily w σ i with
      | some fam => ∃ record, recordsAt straddle j = [record] ∧ record.family = fam ∧
          record.Agrees cfg σ bc base parts
      | none => recordsAt straddle j = [])

/-- The honest witness of the run of `prog` from `σ₀` over `T` cycles: the Boolean table `table`,
straddle records `straddle` and M records `integer` encode every cycle whose state exists
(`CycleEncoding`), and every record names a cycle below `T`. -/
structure HonestEncoding (cfg : Configuration) (encode : IntegerEncoder) (widths : ChunkWidths)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (prog : Program)
    (w : Window (2 ^ logKRam widths)) (σ₀ : State (2 ^ logKRam widths)) (T : ℕ)
    (table : Fin T → Fin 256 → Bool) (straddle : List StraddleRecord) (integer : List MRecord) :
    Prop where
  /-- Every cycle whose state exists is encoded. -/
  cycles : ∀ (j : Fin T) (σ : State (2 ^ logKRam widths)), run prog w j.val σ₀ = some σ →
    CycleEncoding cfg encode widths pub prog w σ j.val (table j) straddle integer
  /-- Every straddle record names a cycle of the trace. -/
  straddleInTrace : ∀ record ∈ straddle, record.cycle < T
  /-- Every M record names a cycle of the trace. -/
  integerInTrace : ∀ record ∈ integer, record.cycle < T

end BinaryJoltQed.Constraints.Run
