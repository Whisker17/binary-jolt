import BinaryJoltQed.Piop.Composition.Proofs.Honest.Reduction
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.Original

/-!
# Claims at the input of the final cycle reduction

The native claims and added columns read sheet zero. The packet reads every
allocated sheet. Its first claim, when a store is reserved, uses the record and
bit points of the earlier value check. Only the following fields use the late
draws and the family endpoints. All the conclusions concern the given points.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.PacketClaims

open Interactive Interaction Verifier Verifier.Transcript Router.Cycles Integer.Bridge
open Reduce.Cycles
open BinaryJoltQed.Records.PublicTiles (cubeWeight)
open Reduce.Ports (occupiedFamilies PortClaimsHold)
open Reduce.Ports.Epoch1
open private cycleUpstream column_sum from BinaryJoltQed.Piop.Composition.Proofs.Honest.Reduction

variable {a : Admitted} {B : OracleBundle}

section Lists

variable (v : TableView a B) (base : StageInput a) (added : List (AddedColumnClaim 256))
    (families : List (TensorClaim v))

/-- The input of `CycleSource.finish`, before specializing either list. The cast
accounts for the absent family member when the list is empty. -/
def reductionInput :
    Reduce.Cycles.ConfiguredInput v (reductionShape a added.length families.length) :=
  { base := base
    added := fun index =>
      let claim := added.get index
      ⟨fun column => if within : column.val < 256 then claim.columnWeight ⟨column, within⟩
        else 0, claim.value⟩
    family := fun index => families.get (Fin.cast (by
      simp [reductionShape, familySize]; split <;> simp_all) index) }

/-- The eight native openings, including the value increment at r₅, and the
mirror evaluations at the sampled cycle and digit points. -/
def Canonical (data : B.Data) : Prop :=
  let bits := fun j => sheetZero (v.traceRow data j)
  CanonicalClaimsHold base bits ∧
    ∀ c, Reduce.Cycles.digitWidth a.widths c ≠ 1 →
      MvPolynomial.eval (Sum.elim (pointOf base.r₃) (digitPoint base c))
        (OneHotMirror.batchedResidual (Protocol.mirrorFamily a.widths bits c)) = 0

/-- A column added by the router is opened at r₃. -/
def columnAt (data : B.Data) (r : Fin a.logT → F128) (weight : Fin 256 → F128) : F128 :=
  ∑ j, Protocol.eq r (Protocol.bits j) * ∑ y, weight y * sheetZero (v.traceRow data j) y

/-- Every entry in the added list retains its own functional and target. -/
def Added (data : B.Data) (r : Fin a.logT → F128) : Prop :=
  ∀ claim ∈ added, claim.value = columnAt v data r claim.columnWeight

/-- Project both lists through their actual indices. No uniqueness or
nonemptiness of either list is needed. -/
theorem list_projects (data : B.Data) (single : v.logTraceSheets = 0)
    (holds : InputClaimsHold v (reductionShape a added.length families.length)
      (reductionInput v base added families) data) :
    Canonical v base data ∧ Added v added data (pointOf base.r₃) ∧
      PortClaimsHold v data families := by
  let shape := reductionShape a added.length families.length
  let input := reductionInput v base added families
  obtain ⟨canonical, columns, tensors, mirrors⟩ :=
    (reduceCycles_input_claims_iff v shape cycleUpstream input data).mp holds
  refine ⟨⟨canonical, ?_⟩, ?_, ?_⟩
  · intro c hc
    let M := certifiedMirrorSet a.widths
    have mem : c ∈ M.chunks := Finset.mem_filter.mpr ⟨Finset.mem_univ _, hc⟩
    have indexed : c ∈ Set.range (mirrorIndex M) := by
      rw [mirrorIndex, Finset.range_orderEmbOfFin]
      exact mem
    obtain ⟨k, rfl⟩ := indexed
    exact mirrors k
  · intro claim member
    obtain ⟨i, rfl⟩ := List.mem_iff_get.mp member
    have width : v.traceColumns = 256 := by simp [TableView.traceColumns, single]
    refine (columns i).trans ?_
    change (∑ j, Protocol.eq (pointOf base.r₃) (Protocol.bits j) *
      ∑ y, (input.added i).columnWeight y * v.traceRow data j y) = _
    unfold columnAt
    refine Finset.sum_congr rfl fun j _ => congrArg (_ * ·) ?_
    exact column_sum width (added.get i) (v.traceRow data j)
  · intro claim member
    obtain ⟨i, rfl⟩ := List.mem_iff_get.mp member
    have count : familySize shape = families.length := by
      simp only [shape, reductionShape, familySize]
      split <;> simp_all only [Option.getD_none, Option.getD_some]
    exact (tensors (Fin.cast count.symm i)).symm

end Lists

section Packet

variable {g : Geometry} (packet : Packet g) (rows : Tables g)

/-- The first member of each occupied family supplies one shared block. -/
def Blocks : Prop :=
  ∀ f, g.ports.occupied f = true →
    packet.fields f = fieldOutputs packet.shared (parameters g packet.draws f)
      (rows f) (packet.point f)

/-- The store target uses the original seven bit coordinates and the full
allocated record weight, independent of the trace and RAM coefficients.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::delta_claim` -/
def Delta : Prop :=
  ∀ inc, packet.delta = some inc → inc.target = (Packet.deltaClaim g inc).eval rows

private theorem project_entries
    (entries : ∀ claim ∈ packet.ordered, claim.target = claim.eval rows) :
    Blocks packet rows ∧ Delta packet rows := by
  constructor
  · intro f occupied
    have present : f ∈ occupiedFamilies g.ports := by
      apply List.mem_filter.mpr
      exact ⟨by cases f <;> simp, occupied⟩
    funext i
    have member : packet.fieldClaim f i ∈ packet.ordered := by
      unfold Packet.ordered
      exact List.mem_append.mpr (.inr (List.mem_flatMap.mpr
        ⟨f, present, List.mem_ofFn.mpr ⟨i, rfl⟩⟩))
    exact (entries _ member).trans (packet.field_eval f i rows)
  · intro inc sent
    apply entries (Packet.deltaClaim g inc)
    unfold Packet.ordered
    exact List.mem_append.mpr (.inl (by simp [sent]))

end Packet

section Physical

variable {v : TableView a B} (p : Placement v) (packet : Packet (.ofPlaced p.frame))
    (data : B.Data)

/-- Each ordered entry is a genuine tensor in the batch, even after a prefix
containing duplicates of that entry. Placement identifies its physical cells. -/
theorem packet_projects (prior : List (TensorClaim v))
    (binary : ∀ i j, v.cells data i j = 0 ∨ v.cells data i j = 1)
    (claims : PortClaimsHold v data (prior ++ packet.tensors p)) :
    let rows := placedRows p.frame (p.bit data)
    (∀ claim ∈ packet.ordered, claim.target = claim.eval rows) ∧
      Blocks packet rows ∧ Delta packet rows := by
  intro rows
  have entries : ∀ claim ∈ packet.ordered, claim.target = claim.eval rows := by
    intro claim member
    have mapped : tensor p claim ∈ packet.tensors p := by
      unfold Packet.tensors
      exact List.mem_map.mpr ⟨claim, member, rfl⟩
    exact (claims _ (List.mem_append_right prior mapped)).symm.trans
      (tensor_eval p claim data binary)
  exact ⟨entries, project_entries packet rows entries⟩

/-- Evaluation preserves the exact target list, with the optional delta first,
then load and store in key order. Equal values keep their multiplicities.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/claims.rs::PortClaims::take_straddles` -/
theorem ordered_values
    (entries : ∀ claim ∈ packet.ordered,
      claim.target = claim.eval (placedRows p.frame (p.bit data))) :
    packet.ordered.map (fun claim => claim.eval (placedRows p.frame (p.bit data))) =
      packet.delta.toList.map (·.target) ++
        (occupiedFamilies (portGeometry p.frame)).flatMap fun f => List.ofFn (packet.fields f) := by
  have targets := packet.tensor_targets p
  rw [Packet.tensors, List.map_map] at targets
  refine Eq.trans (b := packet.ordered.map (·.target)) ?_ targets
  exact List.map_congr_left fun claim mem => (entries claim mem).symm

end Physical

section Finish

variable {o : ConfiguredOracles a} {h : JoinHost a o}
    {v : TableView a o.bundle} {p : Placement v}
    (s : CycleSource h p) (y : CycleResult h s.links p)
    (c : MemoryClaims (geometry := portGeometry p.frame) s.native v
      ((Crossings.fromRouter y.after).sources s.records))

/-- Expose the input without changing the hosted reduction or its continuation.
`crates/binary-jolt-verifier/src/verifier/reduce.rs::verify_stream` -/
theorem finish_eq (address : Memory.Bytecode.ConfiguredOutput a s.native
      (bytecodeOccupancy p.frame))
    (integer : p.frame.placement.integer.isSome = true → IntegerClaims v)
    (ports : PortOutput (.ofPlaced p.frame)) (opening : LastOpening v) :
    let packet := s.packet y c ports.draws ports.point ports.fields
    let added := s.addedColumns y (fun i => (integer i).bridge)
    let first := if i : p.frame.placement.integer.isSome then (integer i).tensors else []
    let families := first ++ packet.tensors p
    let shape := reductionShape a added.length families.length
    let input := reductionInput v (s.nativeInput y c address) added families
    s.finish y c address integer ports.draws ports.point ports.fields opening =
      Batches.applyBatch (reduceCycles v shape) input (PhaseMap.hosted .reduceCycles 2) fun result =>
        LastOpening.run shape result opening := by
  rfl

/-- Without M, a load adds its r₃ increment before the single shared address.
Store alone starts at the address. Neither read is the native r₅ increment.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::from_upstream`,
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleValues::column_claims` -/
theorem added_projects (off : p.frame.placement.integer.isSome = false)
    (bridge : p.frame.placement.integer.isSome = true → Option (AddedColumnClaim 256))
    (data : o.bundle.Data)
    (opened : Added v (s.addedColumns y bridge) data (h.cyclePoint y.after.output)) :
    let point := Protocol.EvalContext.slice (s.slotPoint y) 0 6
    let keys := s.keyOpenings y
    let loadWeight := fun col => BridgeRead.weight point col .increment
    let addressWeight := fun col => addressValue p.frame.widths point (fun bit => bit == col)
    let read := columnAt v data (h.cyclePoint y.after.output)
    s.addedColumns y bridge =
      (if load : (portGeometry p.frame).occupied .load then
        [(⟨loadWeight, keys.values.increment load⟩ : AddedColumnClaim 256)] else []) ++
      (if crossing : (bytecodeOccupancy p.frame).straddle then
        [(⟨addressWeight, (keys.cells.cells crossing).address⟩ : AddedColumnClaim 256)] else []) ∧
    (∀ load, keys.values.increment load = read loadWeight) ∧
    (∀ crossing, (keys.cells.cells crossing).address = read addressWeight) := by
  intro point keys loadWeight addressWeight read
  have absent : ¬ p.frame.placement.integer.isSome = true :=
    fun present => Bool.false_ne_true (off.symm.trans present)
  refine ⟨?_, ?_, ?_⟩
  · simp only [CycleSource.addedColumns, dite_eq_right absent, List.append_nil,
      loadWeight, addressWeight, point, keys]
  · intro load
    apply opened ⟨loadWeight, keys.values.increment load⟩
    dsimp only [CycleSource.addedColumns]
    refine List.mem_append_left _ (List.mem_append_left _ ?_)
    split
    · exact List.Mem.head _
    next missing => exact (missing load).elim
  · intro crossing
    apply opened ⟨addressWeight, (keys.cells.cells crossing).address⟩
    dsimp only [CycleSource.addedColumns]
    refine List.mem_append_right _ ?_
    split
    · exact List.Mem.head _
    next missing => exact (missing crossing).elim

/-- Recover the registered fourth field at its original record and bit points.
The sum includes allocated inactive ranks, without any conclusion about the
individual bits of such a rank.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint::register` -/
theorem store_delta (ports : PortOutput (.ofPlaced p.frame))
    (rows : Tables (.ofPlaced p.frame))
    (occupied : (portGeometry p.frame).occupied .store = true)
    (opened : Delta (s.packet y c ports.draws ports.point ports.fields) rows) :
    ∃ (entry : JoinHost.CrossingInput o.bundle) (kind : entry.crossing.family = .store)
        (target : F128),
      Crossings.fromRouter y.after .store = some entry ∧
      entry.crossing.sent.delta = some target ∧
      (Crossings.fromRouter y.after).storeDelta = some target ∧
      let inc : Increment := ⟨cubeWeight entry.crossing.recordPoint,
        entry.crossing.theta ∘ Fin.cast (congrArg Straddle.Family.valueBits kind.symm), target⟩
      (s.packet y c ports.draws ports.point ports.fields).delta = some inc ∧
      target = (Packet.deltaClaim (.ofPlaced p.frame) inc).eval rows := by
  obtain ⟨entry, found⟩ := y.has_crossing .store occupied
  have kind : entry.crossing.family = .store := by
    unfold Crossings.fromRouter at found
    simpa using List.find?_some found
  obtain ⟨target, sent⟩ := store_value_present entry kind
  refine ⟨entry, kind, target, found, sent, by simp [Crossings.storeDelta, found, sent], ?_⟩
  intro inc
  have selected : increment (Crossings.fromRouter y.after) = some inc := by
    simp [increment, found, kind, sent, inc]
  exact ⟨selected, opened inc selected⟩

end Finish

section OriginalSheets

variable {frame : Spec.Epoch1.PlacedHeader} {time : frame.logT = a.logT}
    {ram : frame.logKRam = a.logKRam} {widths : frame.widths = a.widths}
    {h : JoinHost a (Original.oracles frame a time)}

/-- Expand the store evaluation on the original sheets. Every allocated rank
contributes all 128 bits, even if the live prefix is empty.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::delta_claim` -/
theorem delta_on_sheets (packet : Packet (.ofPlaced frame)) (data : frame.Sheets)
    (inc : Increment) (sent : packet.delta = some inc)
    (opened : Delta packet
      (placedRows frame ((Original.placement frame a time ram widths).bit data))) :
    inc.target = ∑ rank ∈ Finset.range (frame.ranks .store), ∑ bit ∈ Finset.range 128,
      inc.record rank * cubeWeight inc.theta bit *
        Reduce.Ports.bitValue (frame.readRecord data (.crossing (.delta rank bit))) := by
  let p := Original.placement frame a time ram widths
  let committed : VirtualOperands.Committed F128 := fun _ rank bit =>
    Reduce.Ports.bitValue (frame.readRecord (p.witness data) (.crossing (.delta rank bit)))
  have materialized : DeltaMaterialized (placedRows frame (p.bit data) .store) committed 0 := by
    intro g _ bit
    simp only [placedRows, BitVec.getLsbD_ofFnLE, dite_eq_left bit.isLt]
    rfl
  have value : inc.target = ∑ rank ∈ Finset.range (frame.ranks .store), ∑ bit ∈ Finset.range 128,
      inc.record rank * cubeWeight inc.theta bit *
        Reduce.Ports.bitValue (frame.readRecord (p.witness data) (.crossing (.delta rank bit))) :=
    (opened inc sent).trans (deltaWeight_eq_deltaRead (placedRows frame (p.bit data) .store)
      committed 0 inc.record inc.theta materialized)
  rw [show p.witness data = data from Original.witness_eq frame a time ram widths data] at value
  exact value

/-- The literal input of the no-integer finish authenticates the native openings,
the added router columns, both occupied blocks and the independent store claim.
No passing transcript, honest padding or decoded table is required.
`crates/binary-jolt-verifier/src/verifier/reduce.rs::verify_stream` -/
theorem finish_input_projects (s : CycleSource h (Original.placement frame a time ram widths))
    (y : CycleResult h s.links (Original.placement frame a time ram widths))
    (c : MemoryClaims (geometry := portGeometry frame) s.native (Original.table frame a)
      ((Crossings.fromRouter y.after).sources s.records))
    (out : s.BytecodeResult []) (off : frame.placement.integer.isSome = false)
    (data : frame.Sheets) :
    let v := Original.table frame a
    let p := Original.placement frame a time ram widths
    let integer : frame.placement.integer.isSome = true → IntegerClaims v :=
      fun present => False.elim (Bool.false_ne_true (off.symm.trans present))
    let packet := s.packet y c out.ports.draws out.ports.point out.ports.fields
    let added := s.addedColumns y (fun i => (integer i).bridge)
    let first := if i : frame.placement.integer.isSome then (integer i).tensors else []
    let families := first ++ packet.tensors p
    let base := s.nativeInput y c out.address
    let shape := reductionShape a added.length families.length
    let input := reductionInput v base added families
    let rows := placedRows frame (p.bit data)
    InputClaimsHold v shape input data →
      Canonical v base data ∧ Added v added data (h.cyclePoint y.after.output) ∧
      Blocks packet rows ∧ Delta packet rows := by
  intro v p integer packet added first families base shape input rows holds
  obtain ⟨canonical, columns, tensors⟩ :=
    list_projects v base added families data rfl holds
  have cycle : pointOf base.r₃ = h.cyclePoint y.after.output := by
    funext j
    change (Vector.ofFn (h.cyclePoint y.after.output))[j] = _
    simp
  rw [cycle] at columns
  exact ⟨canonical, columns,
    (packet_projects p packet data first (Original.binary frame a data) tensors).2⟩

end OriginalSheets

end BinaryJoltQed.Piop.Composition.Epoch1.PacketClaims
