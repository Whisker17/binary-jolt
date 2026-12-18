import BinaryJoltQed.Piop.Composition.Defs.Reduction
import BinaryJoltQed.Piop.Integer.Defs.Physical
import BinaryJoltQed.Piop.Integer.Records.Proofs.NativeProgram
import BinaryJoltQed.Piop.Ledger.Defs.Protocol

/-!
# Reading the selected placement

The native and record readers use the same sheets. The placement gives the port prefix,
the advice spans and the packed pointer spans in that order.

## Main definitions

* `nativeConfiguration` reads the program arrays checked by admission.
* `traceView` reads the original commitment when no integer records are present.
* `LivePlan.physical` gives the tensor weights their physical addresses.
* `LivePlan.Matches` specifies the public fields of the integer bridge before registration.

## Main results

The existence and agreement statements are in `Proofs/Selection.lean`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition

open Interactive Interaction Verifier.Transcript Integer Integer.Bridge Reduce.Ports
open Reduce.Cycles (TableView)

variable {shape : Spec.Shape} (inst : Spec.Instance shape)
  {bundle : OracleBundle} {admitted : Verifier.Admitted}

open private metadataContext configured_rows from
  BinaryJoltQed.Piop.Integer.Records.Proofs.NativeProgram

/-- The memory and layout checks use the admitted address widths and protection intervals.
`crates/binary-jolt-verifier/src/statement/registration.rs::validate_registration_header` -/
def nativeContext : Verifier.Admitted := metadataContext inst

/-- The native reader uses the configured rows of the actual public program. The
metadata supplies only the dimensions and memory bounds of the admitted instance.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::batch_from_points` -/
def nativeConfiguration : Memory.Bytecode.NativeConfiguration (nativeContext inst) :=
  let checked {ramBits programBits : ℕ} (rows : Protocol.Tables.PublicRows ramBits programBits)
      (ram : ramBits = inst.base.logKRam) (code : programBits = inst.base.logKBytecode)
      (same : HEq rows inst.base.pub) :
      Protocol.Configured.RowsEncoded shape.configuration inst.base.lowestAddress.toBitVec rows ∧
      rows.PcRangeFits := by
    subst ramBits programBits
    obtain rfl := eq_of_heq same
    have encoded := inst.base.statement.program.encoded
    exact ⟨⟨encoded.invalid, encoded.kinds, encoded.registers, encoded.target, encoded.window⟩,
      Spec.basePcRange inst⟩
  let valid := checked _ (Spec.selectedDimensions inst).1 (Spec.selectedDimensions inst).2
    (configured_rows inst)
  ⟨shape.configuration, inst.base.statement.program.rows, inst.base.statement.program.sized,
    valid.1, valid.2⟩

/-- The original committed sheets in the column numbering of the final reduction.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family.rs::TensorRead::lifted` -/
def cell (sheets : Witness shape) (cycle column : ℕ) : Bool :=
  sheets (Fin.ofNat _ (column / 256)) (Fin.ofNat _ cycle) (Fin.ofNat 256 column)

/-- Sheet zero contains the native trace. The table also includes the port rectangles.
`crates/binary-jolt-verifier/src/verifier/commitments.rs::commitment_geometry` -/
def traceView (shape : Spec.Shape) (admitted : Verifier.Admitted) :
    TableView admitted (original shape) where
  logTraceSheets := 0
  logCommittedSheets := shape.placement.logSheets
  trace_le := Nat.zero_le _
  cells data cycle column := if cell (shape := shape) data cycle column then 1 else 0

-- CHECK: crates/binary-jolt-verifier/src/statement/registration.rs::validate_registration_header
/-- The native batches use the program, protection intervals and halt of the admitted
statement. The address widths are the ones selected for this header. -/
def NativeRows (native : Memory.Bytecode.NativeConfiguration admitted) : Prop :=
  admitted.logT = shape.logT ∧ admitted.widths = inst.admitted.widths ∧
  native.configuration = shape.configuration ∧ HEq native.pub inst.base.pub ∧
  admitted.lowestAddress = inst.base.lowestAddress ∧
  admitted.protectedWords = inst.base.protectedWords ∧
  admitted.statement.panic = inst.statement.panic

/-- Read the admitted placement at the cycle dimension used by the native batch.
`crates/binary-jolt-verifier/src/statement/straddle.rs::FamilyDescriptor::straddle_rectangles` -/
def portAdmission (cycles : admitted.logT = shape.logT) :
    Spec.Admitted shape.registration admitted.logT :=
  cycles.symm ▸ inst.admitted

/-- Zero claims suffice to read the port windows before any router output arrives.
`crates/binary-jolt-verifier/src/hosting.rs::Hosting::with_port_schedule` -/
def zeroPortInput (geometry : PortGeometry) : PortInput geometry :=
  let writes : (family : StraddleFamily) → WriteClaims family
    | .load => ()
    | .store => ⟨0, 0⟩
  ⟨⟨0, 0, 0, 0, 0⟩, none, fun family =>
      ⟨⟨0, 0, 0, 0, 0, writes family⟩, ⟨0, 0, 0⟩, 0, 0, 0, 0⟩⟩

/-- The port windows can be read at zero values because the inputs enter only the
summands and the targets. The write member belongs to the store family alone.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/carrier.rs::with_port_members` -/
def portWindows {geometry : PortGeometry} {view : TableView admitted bundle}
    (placement : PortPlacement geometry view) : List Hosted.MemberShape :=
  portShapes (O := bundle) geometry (pointerReads geometry) placement.tables (zeroPortInput geometry) 0

/-- The geometry of the two families, indexed by the same occupancy bits as the routers. -/
def portGeometry (inst : Spec.Instance shape) (load store : Bool) : PortGeometry :=
  { PortGeometry.ofAdmitted inst.admitted with
    occupied := fun family => match family with | .load => load | .store => store }

/-- The packed M rectangles in physical order.
`crates/binary-jolt-arith/src/family/pointer/packed.rs::RecordRects::new` -/
def spans (blocks : List Records.RecordSpan) (rectangles : List Spec.Rect) : List MSpan :=
  (blocks.zip rectangles).map fun (block, rect) =>
    ⟨block.first, block.logRecords, block.offset, block.logWidth,
      ⟨rect.column, rect.row, rect.logColumns⟩⟩

namespace LivePlan

variable {inst} (live : LivePlan inst)

/-- The separate upper rectangles follow the shared advice words. In-word layouts use
the odd cells instead and start the pointer rectangles immediately after the words. The
reserved capacities come from the record placement.
`crates/binary-jolt-verifier/src/bitz/front.rs::advice_claims` -/
def physical : MPlacement live.front.stage.plan :=
  let placement := live.front.packing.placement
  let afterWords := placement.rectangles.drop placement.sharedSpans.length
  { advice := spans placement.sharedSpans placement.rectangles
    pointers := spans placement.pointerSpans (afterWords.drop placement.upperSpans.length)
    allowInWord := placement.interleaved
    capacities := placement.capacity
    upper := spans placement.upperSpans afterWords }

/-- The same pointer spans, in the address format of the record certificate. -/
def pointerSpans : List Bridge.RecordSpan :=
  live.physical.pointers.map fun block =>
    ⟨block.first, block.logRecords, block.offset, block.logWidth,
      block.rectangle.row, block.rectangle.column, block.rectangle.logColumns⟩

/-- The view uses the exact digits, addresses, sources, occupancy and cells of the admitted
layout. Only the endpoint list changes at registration.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
structure Matches (read : bundle.Data → Witness shape) (view : BridgeView bundle) : Prop where
  /-- The program and protection intervals belong to this instance. -/
  native : NativeRows inst view.bytecode
  /-- An occupied load family adds the increment opening. -/
  load : view.straddleLoad = (PortGeometry.ofAdmitted inst.admitted).occupied .load
  /-- An occupied store family adds its count. -/
  store : view.straddleStore = (PortGeometry.ofAdmitted inst.admitted).occupied .store
  /-- The straddle decoder reads the original sheets. -/
  records : view.straddles = inst.decodeStraddle ∘ read
  /-- The native columns and pointer indicators agree on every input. -/
  commitment : live.front.packing.placement.SameCommitment read view
  /-- The verifier prepares reads for every reserved M class.
  `crates/binary-jolt-verifier/src/bitz/prepared.rs::PreparedInteger::with_arithmetic` -/
  sources : view.composition = Records.preparedComposition live.front.packing.placement.capacity
  /-- The pointer digits have the admitted widths in low-to-high order. -/
  digits : List.ofFn view.pointer.width = live.front.packing.placement.pointerWidths
  /-- The pointer table uses the entire commitment. -/
  sheets : view.pointer.committedSheetsLog = shape.placement.logSheets
  /-- The pointer spans follow the advice words. -/
  rectangles : view.pointer.spans = live.pointerSpans
  /-- The physical cell numbering agrees with the witness interface. -/
  cells : ∀ data cycle column, view.pointer.cell data cycle column =
    cell (shape := shape) (read data) cycle column

end LivePlan

end BinaryJoltQed.Piop.Composition
