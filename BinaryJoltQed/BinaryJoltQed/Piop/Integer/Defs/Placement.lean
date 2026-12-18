import BinaryJoltQed.Piop.Integer.Defs.Cycle
import BinaryJoltQed.Piop.Integer.Defs.Stage
import BinaryJoltQed.Piop.Integer.Records.Defs.Committed
import BinaryJoltQed.Piop.Integer.Records.Defs.Protocol

/-!
# Placing an honest M trace

The witness geometry may reorder the records when placing them on the committed sheets.
The local rank of a record is its index among the decoded records of its class. Both the
front and the gather use this order.

## Main definitions

* `HonestPlacement.witness` places the run's table and both lists of records.
* `ConfiguredLayout.rankCycle` follows a live rank through its tile to the decoded pointer.
* `HonestPlacement.ReadsRank` identifies the original record and its native fields.
* `ConfiguredLayout.Packing.placement` binds the M rectangles to the run's header.
* `ConfiguredLayout.placedBridge` reads the bridge tables of the same committed sheets.

## Main results

The statements are in `Piop/Integer/PlacementStatements.lean`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer

open Interactive Records Verifier.Transcript
open Protocol.Tables (logKRam)
open Rv64i (Program State Window StraddleRecord)

/-- **An honest run and the inputs to the placement.** The census must describe the run.
The native columns and straddle capacities must cover the other data placed on the same
sheets. Lawfulness gives the projection contract once the records fit and are representable.
`crates/binary-jolt-prover/src/bitz/placement.rs::write` -/
structure HonestPlacement (plan : ConfiguredLayout) where
  /-- The program whose lowered rows are public. -/
  program : Program
  /-- The RAM window of the run. -/
  window : Window (2 ^ logKRam plan.widths)
  /-- The state after the last cycle. -/
  finalState : State (2 ^ logKRam plan.widths)
  /-- The native trace before placement. -/
  table : Fin (2 ^ plan.logT) → Fin 256 → Bool
  /-- The records of accesses crossing a word boundary. -/
  straddle : List StraddleRecord
  /-- The M records before projection to their committed parts. -/
  integer : List Constraints.Run.MRecord
  /-- The public rows and chunk widths allow the verifier to read the lowered program. -/
  valid : Constraints.Run.ValidInstance plan.configuration plan.logT plan.widths plan.pub
    window.lowestAddress program
  /-- The machine and the public configuration agree on misaligned accesses. -/
  windowFlag : window.zicclsm = plan.configuration.zicclsm
  /-- The machine supplies a state at every cycle. -/
  runs : Rv64i.run program window (2 ^ plan.logT) (Run.initialState plan.pub) = some finalState
  /-- The native table and both record lists encode that run with Rust's M encoder. -/
  encoding : Constraints.Run.HonestEncoding plan.configuration encodeIntegerFields plan.widths
    plan.pub program window (Run.initialState plan.pub) (2 ^ plan.logT) table straddle integer
  /-- Placing any representable input that fits recovers its committed parts. -/
  lawful : plan.geometry.Lawful (2 ^ logKRam plan.widths)
  /-- The native projection includes every column used by the machine. -/
  nativeColumns : Protocol.Layout.usedColumns plan.widths ≤ plan.geometry.nativeColumns
  /-- The class counts in the header are the counts of active instructions. -/
  counts : ∀ opcode, Constraints.Run.mCount program window (Run.initialState plan.pub)
    (2 ^ plan.logT) opcode = plan.layout.counts opcode
  /-- The remaining rectangles hold the records of unaligned accesses. -/
  straddleFit : ∀ family, Constraints.Run.crossingCount program window (Run.initialState plan.pub)
    (2 ^ plan.logT) family ≤ plan.geometry.straddleCapacity family

/-- The sheets committed by the honest prover, including the original native trace.
`crates/binary-jolt-prover/src/bitz/placement.rs::write` -/
def HonestPlacement.witness {plan : ConfiguredLayout} (execution : HonestPlacement plan) :
    plan.Witness :=
  plan.geometry.place execution.table execution.straddle execution.integer

namespace ConfiguredLayout

variable (plan : ConfiguredLayout)

/-- The live prefix of the shared record table. -/
def liveRecords : ℕ := (MOpcode.all.map plan.layout.counts).sum

/-- Follow a global rank to its cycle. Padding, missing records and pointers outside the
trace have no cycle.
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::tiles` -/
def rankCycle (witness : plan.Witness) (rank : ℕ) : Option (Fin (2 ^ plan.logT)) := do
  let (opcode, index) ← plan.rankRecord rank
  let record ← (plan.decoded witness opcode)[index]?
  if hCycle : record.cycle < 2 ^ plan.logT then some ⟨record.cycle, hCycle⟩ else none

/-- The bit of a native source at a Boolean cycle. A scalar is constant in the word-bit
variables. The two position encodings read the same three-bit chunk of the native position.
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::SourceId::native_claim` -/
def placedSource (witness : plan.Witness) (source : CycleSource)
    (bit : Fin (2 ^ Bridge.wordBits)) (cycle : Fin (2 ^ plan.logT)) : F128 :=
  let base := Protocol.laneBase (plan.native witness) plan.widths plan.pub cycle
  let parts := Protocol.laneParts (plan.native witness) plan.widths cycle
  let row := plan.row witness cycle
  let digit := fun chunk : Fin 2 => parts.pos.toNat / 2 ^ (3 * chunk.val) % 8
  match source with
  | .rs1 => Bridge.bitValue base.rs1Value.toNat bit
  | .rs2 => Bridge.bitValue base.rs2Value.toNat bit
  | .rdPre => Bridge.bitValue base.rdPreValue.toNat bit
  | .rdOut => Bridge.bitValue base.rdWriteValue.toNat bit
  | .branch => boolField (row.variant.any (Protocol.Configured.isBranch plan.configuration))
  | .shouldBranch => boolField parts.shouldBranch
  | .jalrLowBit => boolField parts.jalrLowBit
  | .keysDiffer => boolField parts.keysDiffer
  | .position chunk => Bridge.bitValue (digit chunk) bit
  | .positionOneHot chunk => if digit chunk = bit.val then 1 else 0
  | .advice => boolField (decide (row.variant = some .ADVICE))
  | .immediate => Bridge.bitValue row.imm.toNat bit

-- CHECK: crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::with_live_counts
-- binds the header counts after allocation. `Packing.placement` keeps the original capacities.
/-- The public choices left after fixing the configured run and its sheet geometry. -/
structure Packing (plan : ConfiguredLayout) where
  /-- The descriptor fields for the configured program. -/
  registration : Spec.Registration
  /-- The RAM address exponent in the header. -/
  logKRam : UInt8
  /-- The claimed final program counter. -/
  finalPc : UInt64
  /-- The record entries of the header, with the capacities and live counts of every family. -/
  records : Full.RecordEntries
  /-- Whether to round the shared rank count to a power of two. -/
  padded : Bool
  /-- Whether the two halves of advice share one rectangle. -/
  interleaved : Bool
  /-- The number of chunks of each cycle pointer. -/
  pointerChunks : ℕ
  /-- The M suffix of the joint placement, in segment order. -/
  rectangles : List Spec.Rect
  /-- The live M count of each record entry is the count of the configured layout.
  `crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::with_live_counts` -/
  live : ∀ opcode : MOpcode, records.liveCount (.m opcode.index) = plan.layout.counts opcode

-- CHECK: crates/binary-jolt-prover/src/bitz/placement.rs::write_blocks uses the header's
-- counts and the chosen rectangles. `selected_placement_admitted` checks the resulting placement.
/-- The physical placement has the same header, sheets and public rows as the configured run. -/
def Packing.placement {plan : ConfiguredLayout} (packing : plan.Packing) : RecordPlacement where
  registration := { packing.registration with configuration := plan.configuration }
  logT := plan.logT
  header := ⟨packing.logKRam, packing.finalPc, packing.records⟩
  widths := plan.widths
  publicRows := plan.pub
  logSheets := plan.geometry.logSheets
  capacity := plan.geometry.integerCapacity
  padded := packing.padded
  interleaved := packing.interleaved
  pointerChunks := packing.pointerChunks
  rectangles := packing.rectangles

-- CHECK: crates/binary-jolt-prover/src/bitz/placement.rs::write_blocks writes the nonzero
-- digit indicators into spare cells. `honestPlacement_packedBridge` constructs this agreement
-- on every native column and identifies the stored digits on the same packed sheets.
-- crates/binary-jolt-arith/src/integer/advice.rs::AdviceLayout::padded permits rounding
-- the reserved capacity before binding the live counts.
/-- **The bridge reads the placed witness.** The header fixes the tiles, sheet zero
supplies the native columns and each live record supplies its packed pointer digits.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer` -/
def placedBridge {bundle : OracleBundle} (witness : plan.Witness)
    (view : Bridge.BridgeView bundle) (data : bundle.Data) : Prop :=
  view.logT = plan.logT ∧ view.admitted.widths = plan.widths ∧
  view.bytecode.configuration = plan.configuration ∧ HEq view.bytecode.pub plan.pub ∧
  (∀ cycle (column : Fin 256), column.val < Protocol.Layout.usedColumns plan.widths →
    view.trace data cycle column = plan.native witness (Fin.ofNat _ cycle.val) column) ∧
  view.registration.placement.counts = plan.layout.counts ∧
  view.registration.placement.tiles = recordTiles plan.layout.counts ∧
  (let capacity := (MOpcode.all.map plan.geometry.integerCapacity).sum
   view.registration.placement.ranks = capacity ∨
     view.registration.placement.ranks = 2 ^ Nat.clog 2 capacity) ∧
  ∀ (rank : Fin (2 ^ view.logRecords)) (cycle : Fin (2 ^ plan.logT)),
    rank.val < plan.liveRecords → plan.rankCycle witness rank = some cycle →
    ∀ digit entry, view.pointer.stored data rank digit entry =
      if (cycle.val / 2 ^ view.pointer.start digit) % 2 ^ view.pointer.width digit =
        entry.val + 1 then 1 else 0

end ConfiguredLayout

-- CHECK: crates/binary-jolt-prover/src/bitz/placement.rs::write_retained checks that
-- each cycle fits the pointer before the native fields are read.
/-- **Read one live rank back from the committed sheets.** Its decoded record must be the
committed part of an original record. The named cycle restores the three virtual words and
carries the encoder's position and all three flags.
`crates/binary-jolt-arith/src/integer/rv64m.rs::Record::write_trace_fields` -/
def HonestPlacement.ReadsRank {plan : ConfiguredLayout} (execution : HonestPlacement plan)
    (rank : ℕ) : Prop :=
  let witness := execution.witness
  ∃ (opcode : MOpcode) (index : ℕ) (record : Constraints.Run.MRecord)
    (cycle : Fin (2 ^ plan.logT)) (hCycle : record.committed.cycle < 2 ^ plan.logT),
    plan.rankRecord rank = some (opcode, index) ∧ index < plan.layout.counts opcode ∧
    plan.rankCycle witness rank = some cycle ∧ record ∈ execution.integer ∧
    record.op = opcode ∧ record.cycle = cycle.val ∧
    (plan.decoded witness opcode)[index]? = some record.committed ∧
    record.committed.virtualize (plan.native witness) plan.widths plan.pub hCycle = record ∧
    plan.recordsOf witness opcode index = classRecord record ∧
    (plan.row witness cycle).mode = some (.mul opcode) ∧
    record.fields = encodeIntegerFields opcode record.rs1 record.rs2 ∧
    record.fields.writeTo (Protocol.laneParts (plan.native witness) plan.widths cycle) =
      Protocol.laneParts (plan.native witness) plan.widths cycle

end BinaryJoltQed.Piop.Integer
