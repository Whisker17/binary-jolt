import BinaryJoltQed.Piop.Integer.Bridge.Defs.Coverage
import BinaryJoltQed.Piop.Integer.Records.Defs.Placement
import BinaryJoltQed.Piop.Integer.Records.Defs.Registration

/-!
# The configured witness of the integer and sparse checks

A live M record names a cycle through its shared pointer. Membership checks the opcode of
that cycle. Coverage counts pointers modulo two, so a cycle may have several records.
The sparse members and the integer equations read the same records.

## Main definitions

* `encodeFields` gives the advice, flags and position of the honest encoding.
* `RecordPlacement.BridgeHolds` describes the pointer, membership and coverage obligations.
* `RecordPlacement.sparseSources` and `RecordPlacement.sparseOracle` give the member inputs and
  the committed columns against which the verifier registers the reports.

## Main results

The statements in `Statements.lean` relate the bridge to the configured cycle obligations
and the honest encoding to the checks on the committed witness.
-/

namespace BinaryJoltQed.Piop.Integer.Records

open BinaryJoltQed.Protocol.Layout (posColumn readColumn)
open Interactive

/-- The magnitude of a two's-complement word already truncated to the given width. -/
def magnitudeOf (width value : ℕ) : ℕ :=
  if signOf width value then 2 ^ width - value else value

/-- The honest advice and native fields. A comparison selects the highest differing bit,
or zero on equal keys. Signed remainder packs its quotient above the gap and uses the gap's
bit length as the split position. A zero divisor has no packed quotient or gap.
`crates/binary-jolt-arith/src/integer/encoding.rs::Recipe::encode` -/
def encodeFields : Constraints.Run.IntegerEncoder := fun opcode rs1 rs2 =>
  let width := MOpcode.width opcode
  let left := truncate width rs1.toNat
  let right := truncate width rs2.toNat
  let mask := 2 ^ width - 1
  let fields := fun (advice position : ℕ) (zero overflow differ : Bool) =>
    (⟨BitVec.ofNat 64 advice, Fin.ofNat 64 position, zero, overflow, differ⟩ :
      Constraints.Run.IntegerFields)
  let comparison := fun (advice remainder key : ℕ) (overflow : Bool) =>
    fields advice (remainder ^^^ key).log2 (right == 0) overflow (remainder != key)
  match MOpcode.shape opcode with
  | .mul => fields (left * right / 2 ^ width) 0 false false false
  | .mulh | .mulhsu | .mulhu => fields (truncate width (left * right)) 0 false false false
  | .divu => comparison (left % right) (left % right) right false
  | .remu => comparison (if right = 0 then mask else left / right) (left % right) right false
  | .div =>
      let remainder := magnitudeOf width left % magnitudeOf width right
      let key := if signOf width right then mask - right else right
      comparison remainder remainder key (left == 2 ^ (width - 1) && right == mask)
  | .rem =>
      let dividend := magnitudeOf width left
      let divisor := magnitudeOf width right
      let gap := divisor - dividend % divisor - 1
      if right = 0 then fields 0 0 true false false
      else fields (gap + dividend / divisor * 2 ^ gap.size) gap.size false false false

/-- The class checks on the whole-run encoder's record, including its three native flags. -/
def runRecordChecks (record : Constraints.Run.MRecord) : Prop :=
  MRecordChecks record.op
    ⟨record.rs1, record.rs2, record.rd, record.fields.advice, record.fields.position,
      record.fields.zeroDivisor, record.fields.overflow, record.fields.keysDiffer⟩

namespace RecordPlacement

variable (placement : RecordPlacement) (witness : placement.Witness)

/-- Each live pointer selects one cycle. Unused ranks have zero pointer indicators, and the
two native position chunks select one six-bit position. The router checks the position.
`crates/binary-jolt-verifier/src/bitz/bridge/certificate.rs::PointerCertificate` -/
def DigitsValid : Prop :=
  Protocol.PositionSelected (Protocol.boolTable (placement.native witness)) ∧
  (∀ opcode index, index < placement.counts opcode →
    ∃ cycle, placement.PointsTo witness (placement.recordRanks opcode index).1 cycle) ∧
  ∀ rank < placement.ranks, (MOpcode.all.map placement.counts).sum ≤ rank →
    placement.PointsTo witness rank ⟨0, Nat.two_pow_pos _⟩

/-- Every live pointer selects an ADVICE row with its class code. The total number of live
pointers to each cycle is odd exactly on the ADVICE rows. No other advice family is enabled
in the configurations in scope.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::check_coverage` -/
noncomputable def BridgeHolds : Prop :=
  placement.DigitsValid witness ∧
  (∀ opcode index, index < placement.counts opcode →
    let row := placement.row witness (placement.pointer witness opcode index)
    row.variant = some .ADVICE ∧ row.imm.toNat = opcode.index.val) ∧
  ∀ cycle, (placement.row witness cycle).variant = some .ADVICE ↔
    Odd ((MOpcode.all.map fun opcode =>
      ((List.range (placement.counts opcode)).filter fun index =>
        placement.pointer witness opcode index == cycle).length).sum)

/-- The bridge's native selector, immediate and pointer indicators are the reads of this
witness. The live prefix uses the header's ranks and codes. Only the two membership sources
are needed here because the integer and sparse projections read native words directly.
`crates/binary-jolt-verifier/src/bitz/bridge/classes.rs::membership_at` -/
def ReadsBridge {bundle : OracleBundle} (view : Bridge.BridgeView bundle)
    (registration : Bridge.Registration view.logRecords view.sourceCount) (data : bundle.Data) :
    Prop :=
  view.logT = placement.logT ∧ view.live = (MOpcode.all.map placement.counts).sum ∧
  (∀ cycle : Fin (2 ^ view.logT),
    let row := placement.row witness (Fin.ofNat _ cycle.val)
    view.adviceTable data cycle = boolField (row.variant = some .ADVICE) ∧
    view.otherCountTable data cycle = 0 ∧
    view.sourceTable registration.adviceSource data 0 cycle = view.adviceTable data cycle ∧
    ∀ bit, view.sourceTable registration.immSource data bit cycle =
      boolField (row.imm.getLsbD bit.val)) ∧
  ∀ opcode index, index < placement.counts opcode →
    let rank := Fin.ofNat (2 ^ view.logRecords) (placement.recordRanks opcode index).1
    registration.recordCode rank = opcode.index.val ∧
    ∀ cycle, view.pointerIndicator data rank cycle =
      boolField (decide ((placement.pointer witness opcode index).val = cycle.val))

/-- The raw columns for endpoint registration. Read the stored position indicators
independently of the record's decoded position. -/
noncomputable def sparseOracle (auxiliary : ℕ → Bool) : SparseOracle where
  records := placement.liveRecord witness
  indicators opcode index digit column :=
    let cycle := placement.pointer witness opcode index
    readColumn (placement.native witness cycle) (posColumn digit column)
  auxiliary := auxiliary

/-- The sparse members use the live records of the integer system and the Boolean auxiliary
oracle. `SparseSources.records` substitutes the public dummy on every inactive index. -/
noncomputable def sparseSources (shape : SparseShape) (bits : placement.Witness)
    (auxiliary : ℕ → Bool) : SparseSources shape where
  live := placement.liveRecord bits
  auxiliaryTable index := boolField (auxiliary index)

/-- The record list placed in the M rectangles, in local index order within each class.
The equalities include the cycle number, native position, flags, advice and all three words. -/
def Places (integer : List Constraints.Run.MRecord) : Prop :=
  ∀ opcode,
    let records := integer.filter fun record => decide (record.op = opcode)
    records.length = placement.counts opcode ∧
    ∀ index : Fin records.length,
      let record := records[index]
      let live := placement.liveRecord witness opcode index.val
      record.cycle = (placement.pointer witness opcode index.val).val ∧
      live = ⟨record.rs1, record.rs2, record.rd, record.fields.advice, record.fields.position,
        record.fields.zeroDivisor, record.fields.overflow, record.fields.keysDiffer⟩

/-- The witness agrees with the native trace and leaves the other families' cells unchanged.
The template can already contain the straddle records. -/
def Preserves (table : Fin (2 ^ placement.logT) → Fin 256 → Bool)
    (template : placement.Witness) : Prop :=
  (∀ cycle (column : Fin 256), column.val < Protocol.Layout.usedColumns placement.widths →
    placement.native witness cycle column = table cycle column) ∧
  ∀ (sheet : Fin (2 ^ placement.logSheets)) (cycle : Fin (2 ^ placement.logT)) (column : Fin 256),
    let row := sheet.val * 2 ^ placement.logT + cycle.val
    (sheet.val ≠ 0 ∨ Protocol.Layout.usedColumns placement.widths ≤ column.val) →
    (∀ rect ∈ placement.rectangles, column.val < rect.column ∨
      rect.column + 2 ^ rect.logColumns ≤ column.val ∨ row < rect.row ∨
      rect.row + 2 ^ rect.logRows ≤ row) →
    witness sheet cycle column = template sheet cycle column

end RecordPlacement

end BinaryJoltQed.Piop.Integer.Records
