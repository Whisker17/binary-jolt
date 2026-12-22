import BinaryJoltQed.Piop.Composition.Defs.Reduction.Checked
import BinaryJoltQed.Piop.Composition.Defs.Reduction

/-!
# Epoch-1 bytecode and cycle reduction inputs

The bytecode check reads the shared crossing kind at the router point. The cycle reduction
reads the address from the same opening. An occupied load adds its increment before any
integer bridge claim. An occupied store alone contributes the address without that increment.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1

open Interactive Interaction Protocol Verifier Verifier.Transcript Router.Cycles Integer.Bridge
open Reduce.Ports.Epoch1 (Geometry)
open Reduce.Cycles (TableView StageInput AddedColumnClaim)
open Memory

variable {admitted : Admitted} {oracles : ConfiguredOracles admitted}
    {host : JoinHost admitted oracles}
    {view : TableView admitted oracles.bundle} {placement : Placement view}

/-- The selected bytecode chunks cover exactly the address domain of the public program. -/
theorem Placement.bytecodeSize {bundle : OracleBundle} {v : TableView admitted bundle}
    (placed : Placement v) : placed.frame.logKBytecode = admitted.logKBytecode :=
  placed.frame.admitted.2.1.2.2.2.symm.trans (congrArg Tables.logKBytecode placed.widths)

/-- With M, the integer bridge already fixes the public program. The cycle source takes
its bytecode from that bridge, including all configured rows.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
structure IntegerSource {bundle : OracleBundle} {bridge : BridgeView bundle}
    (m : MJoin bridge) (placed : Placement (committedTable bridge)) where
  /-- The native output preserves the slot, cycle and link draws. -/
  contract : m.toJoinHost.native.OutputContract
  /-- The placement and bridge use the same instruction set. -/
  configuration : bridge.bytecode.configuration = placed.frame.registration.configuration
  /-- The key links follow the reservations in the placed header. -/
  families : m.toJoinHost.families = cycleFamilies (portGeometry placed.frame)
    placed.frame.placement.integer.isSome
  /-- Both crossing tables have their admitted capacities and census. -/
  layout : registrationLayout (.ofPlaced placed.frame) m.toJoinHost.registered.crossings

namespace IntegerSource

variable {bundle : OracleBundle} {bridge : BridgeView bundle} {m : MJoin bridge}
    {placed : Placement (committedTable bridge)} (source : IntegerSource m placed)

/-- Use the bridge's public rows for the shared kind, both RAM batches and bytecode. -/
def checked : CycleSource m.toJoinHost placed where
  contract := source.contract
  native := bridge.bytecode
  configuration := source.configuration
  families := source.families
  layout := source.layout

/-- Both consumers index the same configured public table. -/
theorem same_program : source.checked.native = bridge.bytecode := rfl

/-- The trace used by the native address claim is the bridge's sheet zero. Reading the
Boolean cell through its field embedding preserves its value on every commitment. -/
theorem same_trace (data : bundle.Data) : source.checked.trace data = bridge.trace data := by
  funext cycle column
  let target := Fin.castLE (Nat.mul_le_mul_left 256
    (Nat.two_pow_pos bridge.pointer.committedSheetsLog)) column
  let address : Fin (256 * 2 ^ bridge.pointer.committedSheetsLog) :=
    ⟨0 * 256 + column.val, by rw [Nat.zero_mul, Nat.zero_add]; exact target.isLt⟩
  have same : address = target := by
    apply Fin.ext
    exact Nat.zero_add column.val
  change decide ((if bridge.pointer.cell data cycle address then (1 : F128) else 0) = 1) =
    bridge.pointer.cell data cycle target
  rw [same]
  cases bridge.pointer.cell data cycle target <;> simp

/-- The advice selector fetched for bytecode is the column used in M coverage. -/
theorem same_advice (data : bundle.Data) :
    Tables.fetch bridge.admitted.widths (fieldTable (source.checked.trace data))
      (Bytecode.adviceRowTable source.checked.native) = bridge.adviceTable data :=
  congrArg (fun bits : BitTable bridge.admitted =>
    Tables.fetch bridge.admitted.widths (fieldTable (admitted := bridge.admitted) bits)
      (Bytecode.adviceRowTable bridge.bytecode)) (source.same_trace data)

/-- The key link reads its kind code from the same public rows and committed trace as M. -/
theorem shared_kind (linked : LinkedStatement m.toJoinHost.Statement m.toJoinHost.phase)
    (data : bundle.Data) :
    source.checked.links.shared linked data .code =
      Tables.fetch bridge.admitted.widths (fieldTable (bridge.trace data))
        (Bytecode.straddleRowTable bridge.bytecode) :=
  congrArg (fun bits : BitTable bridge.admitted =>
    Tables.fetch bridge.admitted.widths (fieldTable (admitted := bridge.admitted) bits)
      (Bytecode.straddleRowTable bridge.bytecode)) (source.same_trace data)

end IntegerSource

/-- For masks 0–3 only a reserved M table produces advice. The two crossing families
share one kind code even when both are occupied.
`crates/binary-jolt-verifier/src/proof/router_cycle.rs::LinkPresence::of_families` -/
def bytecodeOccupancy (frame : Spec.Epoch1.PlacedHeader) : Bytecode.Occupancy :=
  ⟨frame.placement.integer.isSome,
    (portGeometry frame).occupied .load || (portGeometry frame).occupied .store⟩

/-- The integer column fold uses the reads from the joined output and the coefficients
from record preparation. An empty read plan contributes no claim.
`crates/binary-jolt-verifier/src/bitz/bridge/reads.rs::ReadPlan::column_claim` -/
def integerColumn {O : OracleBundle} {bridge : BridgeView O} (m : MJoin bridge)
    (after : m.toJoinHost.AfterBatch) {certificate : PointerCertificateView bridge}
    (prepared : RecordPreparation bridge certificate (Integer.Bridge.readPlan bridge).length) :
    Option (AddedColumnClaim 256) :=
  bridgeColumnClaim (Integer.Bridge.readPlan bridge).get (m.toJoinHost.bitPoint after.output)
    prepared.readCoefficients (m.mInput after.output after.outcome).reads

namespace CycleSource

variable (source : CycleSource host placement)
    (cycle : CycleResult host source.links placement)

/-- The same key opening used to construct the port inputs. -/
def keyOpenings : KeyOutput (.ofPlaced placement.frame) host.advicePresent :=
  keyOutput host (geometry := .ofPlaced placement.frame)
    (matchesGeometry_of_families host cycle.families) source.links cycle.result

/-- The slot point carried by the checked native output. -/
def slotPoint : Fin 17 → F128 :=
  host.native.batch.outputSlotPoint (host.nativeOut cycle.after.output)

include source in
/-- Occupancy agrees with the native wire, including an empty but enabled M extension. -/
theorem advice_occupancy :
    (bytecodeOccupancy placement.frame).advice = host.advicePresent := by
  rw [JoinHost.advicePresent, source.families]
  simp [bytecodeOccupancy, cycleFamilies, Join.Families.advice]

variable (claims : MemoryClaims (geometry := portGeometry placement.frame) source.native view
    ((Crossings.fromRouter cycle.after).sources source.records))

/-- The fifteen native claims, the optional advice selector and the shared kind code.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::from_upstream` -/
def bytecode : Bytecode.ConfiguredInput admitted source.native (bytecodeOccupancy placement.frame) :=
  let router := (host.cells cycle.after.output).base
  let read := Read.ConfiguredOutput.native (readPlan (portGeometry placement.frame)).toPortPlan
    claims.read
  let value := claims.value.values
  { base := {
      points := {
        x := source.slotPoint cycle, r₃ := host.cyclePoint cycle.after.output, r₄ := read.r₄,
        r₅ := claims.value.r₅, aRam := read.aRam }
      claims := {
        imm := router.imm, fallThroughPC := router.fallThroughPC,
        pcPlusImm := router.pcPlusImm, pc := router.pc, nextPC := router.nextPC,
        variant := router.variant, shiftKind := router.shiftKind, accessKind := router.accessKind,
        keyKind := router.keyKind, branch := router.branch, rs1Ra := read.values.rs1Ra,
        rs2Ra := read.values.rs2Ra, rdWaRead := read.values.rdWa, rdWaWrite := value.rdWa,
        store := value.store } }
    adviceClaim := addedClaim _ (host.advice cycle.after.output)
    straddleValue := addedClaim _ (source.keyOpenings cycle).cells.shared.code }

/-- The cycle point in the bytecode statement is the checked batch's terminal point. -/
theorem bytecode_cycle :
    (source.bytecode cycle claims).base.points.r₃ = cycle.after.output.point :=
  (source.output_points cycle.after.output).2.1

/-- The kind is the first shared cell of the checked opening. -/
theorem bytecode_kind (h : (bytecodeOccupancy placement.frame).straddle = true) :
    Bytecode.AddedClaim.value (source.bytecode cycle claims).straddleValue =
      ((source.keyOpenings cycle).cells.cells h).code := by
  change Bytecode.AddedClaim.value (addedClaim (bytecodeOccupancy placement.frame).straddle
    (source.keyOpenings cycle).cells.shared.code) = _
  rw [h]
  change (source.keyOpenings cycle).cells.shared.code = _
  unfold StraddleOpening.shared
  change ((Geometry.ofPlaced placement.frame).ports.occupied .load ||
    (Geometry.ofPlaced placement.frame).ports.occupied .store) = true at h
  rw [dite_eq_left h]

/-- The cycle reduction takes its eight native claims from the checked router, memory
and bytecode outputs, and its five folds from the configured bytecode tables.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::from_upstream` -/
def nativeInput (output : Bytecode.ConfiguredOutput admitted source.native
    (bytecodeOccupancy placement.frame)) : StageInput admitted :=
  let router := (host.cells cycle.after.output).base
  let read := Read.ConfiguredOutput.native (readPlan (portGeometry placement.frame)).toPortPlan
    claims.read
  { claims := ⟨output.addressClaim, read.values.ramRa, claims.value.values.ramRa,
      router.variantBits, router.pos0, router.pos1, router.shouldBranch, claims.value.values.inc⟩
    x := Vector.ofFn (source.slotPoint cycle)
    r₃ := Vector.ofFn (host.cyclePoint cycle.after.output)
    r₄ := Vector.ofFn read.r₄
    r₅ := Vector.ofFn claims.value.r₅
    aRam := Vector.ofFn read.aRam
    aBc := Vector.ofFn output.aBc
    folds := bytecodeFolds output }

/-- The increment, integer read fold and relative address in transcript order.
The integer branch may itself have no reads. A single address serves both crossings.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/bits_reduction.rs::BitsReduction::draw_challenges`,
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleValues::column_claims` -/
def addedColumns (bridge : placement.frame.placement.integer.isSome = true →
    Option (AddedColumnClaim 256)) : List (AddedColumnClaim 256) :=
  let point := EvalContext.slice (source.slotPoint cycle) 0 6
  let keys := source.keyOpenings cycle
  (if load : (portGeometry placement.frame).occupied .load then
      [(⟨(BridgeRead.weight point · .increment), keys.values.increment load⟩ : AddedColumnClaim 256)]
    else []) ++
    (if reserved : placement.frame.placement.integer.isSome then (bridge reserved).toList else []) ++
    (if crossing : (bytecodeOccupancy placement.frame).straddle then
      [(⟨fun column => addressValue placement.frame.widths point (fun bit => bit == column),
        (keys.cells.cells crossing).address⟩ : AddedColumnClaim 256)] else [])

/-- Only the targets of present columns enter the fold. In particular a store-only
opening has no placeholder before the bridge or the shared address. -/
theorem addedColumns_targets (bridge : placement.frame.placement.integer.isSome = true →
    Option (AddedColumnClaim 256)) :
    (source.addedColumns cycle bridge).map (·.value) =
      (if load : (portGeometry placement.frame).occupied .load then
        [(source.keyOpenings cycle).values.increment load] else []) ++
      (if reserved : placement.frame.placement.integer.isSome then
        (bridge reserved).toList.map (·.value) else []) ++
      (if crossing : (bytecodeOccupancy placement.frame).straddle then
        [((source.keyOpenings cycle).cells.cells crossing).address] else []) := by
  simp only [addedColumns, List.map_append]
  split_ifs <;> rfl

end CycleSource

end BinaryJoltQed.Piop.Composition.Epoch1
