import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Proofs.EndpointCounts
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.ReservedCharges
import BinaryJoltQed.Piop.Composition.Proofs.Registration
import BinaryJoltQed.Piop.Composition.Proofs.Windows

/-!
# A common continuation after the reserved M cycle batch

The selected layout fixes the pointer and advice counts before the cycle
report. Record preparation checks the M contribution and draws the shared
vector. The record then precedes the crossing members of the bytecode host.
The final opening follows the actual sheet growth and exponent schedule.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration.IntegerHost

open Interactive Interaction PFunctor FreeM Verifier Verifier.Transcript Router.Cycles
open Integer.Bridge Hosted
open Integer (IntegerStage MEndpoint MSource sparseBlocks)
open Integer.Records (MLayout SparseShape preparedComposition)
open Reduce.Cycles (TableView)
open Reduce.Ports.Epoch1 (crossingClaimCount crossingShapes portProtocolSpec)
open Spec.Epoch1 (PlacedHeader)
open private leaf_kinds enough_reports sparse_kinds endpoint_sizes from
  BinaryJoltQed.Piop.Composition.Proofs.EndpointCounts

variable {bundle : OracleBundle}

/-- Decoder weights and the auxiliary report do not change the source list. -/
private theorem same_kinds (a b : SparseShape) (same : a.blocks = b.blocks) :
    sparseKinds a = sparseKinds b := by
  have signs : (Integer.signEndpoints a 0).map MEndpoint.source =
      (Integer.signEndpoints b 0).map MEndpoint.source := by
    rw [Integer.signEndpoints, Integer.signEndpoints, List.map_filterMap, List.map_filterMap, same]
    apply List.filterMap_congr
    intro entry _
    cases sign : entry.1.opcode.integerClass.signExtension <;> simp [sign]
  have blocks : sparseBlocks a = sparseBlocks b := by
    rw [sparseBlocks, sparseBlocks, same]
  simp only [sparseKinds, signs, blocks]

private def kinds (layout : MLayout) : List MSource :=
  leafKinds layout ++ sparseKinds ⟨layout.classBlocks, [], none⟩

private theorem endpoint_counts {logT : ℕ} (result : FrontResult bundle logT)
    (data : bundle.Data) :
    let sources := kinds result.stage.plan.layout
    result.endpoints.native.length = (sources.filter fun s => s.router.isSome).length ∧
    result.endpoints.advice.length = (sources.filter fun s => s.router.isNone).length := by
  intro sources
  let stage := result.stage
  let shape := stage.sparseShape result.split
  let reports := List.ofFn fun i => List.ofFn (result.output.2.2.2.1 i)
  have enough : (sparseBlocks shape).length ≤ reports.length := by
    unfold reports
    rw [List.length_ofFn, represented_windows result.batch result.represents
      (result.queries.extend data)]
    exact enough_reports shape
  obtain ⟨leaves, front, listed⟩ :=
    leaf_kinds stage (stage.originalWeight result.split) result.split.values.1
  have members := sparse_kinds result.output.1 shape result.draws reports enough
  have same := congrArg₂ List.append listed
    (members.trans (same_kinds shape ⟨stage.plan.layout.classBlocks, [], none⟩ rfl))
  unfold FrontResult.endpoints IntegerStage.endpoints
  rw [front]
  exact endpoint_sizes _ _ sources same

private def planned (frame : PlacedHeader) (reservation : Spec.IntegerPlacement)
    (layout : MLayout) : RecordWindows :=
  let sources := preparedComposition layout.capacities
  let claims := kinds layout
  { logRecords := Nat.clog 2 reservation.ranks
    sources := sources.length
    reads := (sources.flatMap SourceId.reads).length
    endpoints := (claims.filter fun s => s.router.isSome).length
    advice := (claims.filter fun s => s.router.isNone).length
    widths := Protocol.Layout.balancedWidths frame.logT reservation.pointerChunks }

variable {bridge : BridgeView bundle} {placed : Placement (committedTable bridge)}

/-- Rebinding the endpoints preserves the prepared source and read counts. -/
private theorem registered_plan (front : IntegerLayout placed) (data : bundle.Data) :
    registeredWindows bridge (Integer.Bridge.readPlan bridge) front.front.endpoints =
      planned placed.frame front.reservation front.front.stage.plan.layout := by
  have height := bridge.registration.placement.height.trans (congrArg (Nat.clog 2) front.ranks)
  have sources := congrArg List.length front.sources
  rw [BridgeView.composition, List.length_ofFn] at sources
  have reads : Integer.Bridge.readPlan bridge =
      (preparedComposition front.front.stage.plan.layout.capacities).flatMap SourceId.reads := by
    rw [← front.sources]
    simp only [Integer.Bridge.readPlan, BridgeView.composition, List.ofFn_eq_map, List.flatMap_map]
  have endpoints : bridge.registration.endpointCount = front.front.endpoints.native.length :=
    congrArg (fun r : Integer.Bridge.Registration bridge.logRecords bridge.sourceCount =>
      r.endpointCount) front.registered
  obtain ⟨native, advice⟩ := endpoint_counts front.front data
  simp only [registeredWindows, planned, height, sources, reads, endpoints, native, advice,
    front.digits]

private def columns (frame : PlacedHeader) (bridgeColumns : ℕ) : ℕ :=
  (if (portGeometry frame).occupied .load then 1 else 0) + bridgeColumns +
    (if (bytecodeOccupancy frame).straddle then 1 else 0)

private def lastMoves (windows : NativeWindows) (added tensors : ℕ) (aux : Bool) : Moves :=
  (windows.reduction added tensors).followedBy
    ((windows.opening tensors aux).followedBy .done)

private def finishMoves (windows : NativeWindows) (frame : PlacedHeader)
    (records : RecordWindows) (aux : Bool) : Moves :=
  lastMoves windows (columns frame (if records.reads = 0 then 0 else 1))
    (records.mirrors + 1 + records.advice + crossingClaimCount (.ofPlaced frame)) aux

private def bytecodeMoves (admitted : Admitted) (frame : PlacedHeader)
    (advice : Bool) (member : MemberShape) : Moves :=
  let added := advice.toNat + (bytecodeOccupancy frame).straddle.toNat
  let coefficients := Fin (17 + added) → F128
  Moves.batch (OracleProtocolSpec.challenge coefficients
    (FreeM.append (portProtocolSpec (.ofPlaced frame) (addressShape admitted) [member])
      fun _ => OracleProtocolSpec.done))

private def suffix (admitted : Admitted) (frame : PlacedHeader) (advice : Bool)
    (sheets : ℕ) (records : RecordWindows) (aux : Bool) : Moves :=
  let geometry := portGeometry frame
  let windows : NativeWindows := ⟨admitted.logT, admitted.dims.trace.1, admitted.widths,
    admitted.dims.bytecode.1, advice, geometry, 0, sheets⟩
  let plan := (Epoch1.readPlan geometry).toPortPlan
  records.preparation.followedBy <|
    (Moves.batch (Memory.Read.configuredProtocolSpec plan admitted.logKRam
      admitted.logT)).followedBy <|
    (Moves.batch (Memory.Value.valueEvaluationProtocolSpec admitted.logT
      (Memory.Read.writerCount plan))).followedBy <|
    (bytecodeMoves admitted frame advice records.member).followedBy
      (finishMoves windows frame records aux)

/-- Only the admitted dimensions, placed header, selected M layout and exponent
depth enter the schedule. The bytecode host puts the M record before the ports.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
private def integerMoves (admitted : Admitted) (frame : PlacedHeader)
    (reservation : Spec.IntegerPlacement) (layout : MLayout) (nonterminalCount : ℕ) : Moves :=
  suffix admitted frame frame.registration.configuration.adv frame.placement.logSheets
    (planned frame reservation layout) (if nonterminalCount = 0 then false else true)

section Reduction

variable {admitted : Admitted} {oracles : ConfiguredOracles admitted}
    {host : JoinHost admitted oracles} {view : TableView admitted oracles.bundle}
    {placement : Placement view} (source : CycleSource host placement)
    (cycle : CycleResult host source.links placement)

private theorem column_count (present : placement.frame.placement.integer.isSome = true)
    (extra : IntegerClaims view) :
    (source.addedColumns cycle (fun _ => extra.bridge)).length =
      columns placement.frame extra.bridge.toList.length := by
  simp only [CycleSource.addedColumns, List.length_append, dite_eq_left present, columns]
  split_ifs <;> rfl

private theorem last_follows (present : placement.frame.placement.integer.isSome = true)
    (claims : MemoryClaims (geometry := portGeometry placement.frame) source.native view
      ((Crossings.fromRouter cycle.after).sources source.records))
    {preceding : List (Reduce.Ports.HostedClaim oracles.bundle)}
    (output : source.BytecodeResult preceding) (extra : IntegerClaims view)
    (opening : LastOpening view) :
    (source.finish cycle claims output.address (fun _ => extra) output.ports.draws
      output.ports.point output.ports.fields opening).Follows
      (lastMoves (tableWindows source.native view (portGeometry placement.frame))
        (columns placement.frame extra.bridge.toList.length)
        (extra.tensors.length + crossingClaimCount (.ofPlaced placement.frame))
        opening.hasAuxiliary).spec := by
  let packet := source.packet cycle claims output.ports.draws output.ports.point output.ports.fields
  let integer := fun _ : placement.frame.placement.integer.isSome = true => extra
  let first := if h : placement.frame.placement.integer.isSome then (integer h).tensors else []
  have count : (first ++ packet.tensors placement).length =
      extra.tensors.length + crossingClaimCount (.ofPlaced placement.frame) := by
    simp only [first, integer, dite_eq_left present, List.length_append, Packet.tensors_length]
  rw [← column_count source cycle present extra, ← count]
  unfold lastMoves
  refine Batches.follows_step rfl ?_
  exact fun result => LastOpening.follows source.native (portGeometry placement.frame)
    (source.addedColumns cycle (fun _ => extra.bridge)).length
    (first ++ packet.tensors placement).length result opening

end Reduction

private theorem auxiliary (front : IntegerLayout placed) (access : FrontAccess front) :
    access.opening.hasAuxiliary =
      if front.front.stage.levels.nonterminalCount = 0 then false else true := by
  by_cases one : front.front.stage.levels.nonterminalCount = 0 <;>
    simp [FrontAccess.opening, one, LastOpening.hasAuxiliary]

section Continuation

variable (m : MJoin bridge) (integer : IntegerSource m placed)
    (certificate : PointerCertificateView bridge) (front : IntegerLayout placed)
    (access : FrontAccess front) (cycle : CycleResult m.toJoinHost integer.checked.links placed)

/-- The read fold contributes a column only for a nonempty read plan. Every
pointer read and advice endpoint contributes a tensor before the crossing claims.
`crates/binary-jolt-verifier/src/verifier/reduce.rs::verify_stream` -/
private theorem integer_finish
    (prepared : RecordPreparation bridge certificate (Integer.Bridge.readPlan bridge).length)
    (claims : MemoryClaims (geometry := portGeometry placed.frame) bridge.bytecode
      (committedTable bridge) ((Crossings.fromRouter cycle.after).sources integer.checked.records))
    (output : integer.checked.BytecodeResult [integerRecord m cycle.after prepared]) :
    let records := registeredWindows bridge (Integer.Bridge.readPlan bridge) front.front.endpoints
    let pointer := integerTensors m cycle.after prepared
      (shapes := crossingShapes (.ofPlaced placed.frame)) output.hosted
    let advice := front.front.endpoints.advice.map (front.physical.adviceClaim (committedTable bridge))
    let extra : IntegerClaims (committedTable bridge) :=
      ⟨integerColumn m cycle.after prepared, pointer ++ advice⟩
    (integer.checked.finish cycle claims output.address (fun _ => extra)
      output.ports.draws output.ports.point output.ports.fields access.opening).Follows
      (finishMoves (tableWindows bridge.bytecode (committedTable bridge) (portGeometry placed.frame))
        placed.frame records access.opening.hasAuxiliary).spec := by
  intro records pointer advice extra
  have column : extra.bridge.toList.length = if records.reads = 0 then 0 else 1 := by
    change (integerColumn m cycle.after prepared).toList.length =
      if (Integer.Bridge.readPlan bridge).length = 0 then 0 else 1
    unfold integerColumn bridgeColumnClaim
    split <;> rfl
  have tensors : extra.tensors.length = records.mirrors + 1 + records.advice := by
    simp only [extra, pointer, advice, integerTensors, List.length_append, List.length_ofFn,
      List.length_map]
    change certificate.mirrorCount + 1 + front.front.endpoints.advice.length = _
    rw [mirror_count bridge certificate (Integer.Bridge.readPlan bridge) front.front.endpoints]
    rfl
  unfold finishMoves
  rw [← column, ← tensors]
  exact last_follows integer.checked cycle (integer_present m integer) claims output
    extra access.opening

set_option maxHeartbeats 1000000 in
private theorem follows (data : bundle.Data) :
    (withInteger m integer certificate front access cycle).Follows
      (integerMoves bridge.admitted placed.frame front.reservation front.front.stage.plan.layout
        front.front.stage.levels.nonterminalCount).spec := by
  unfold integerMoves
  rw [← integer.configuration, ← placed.sheets, ← registered_plan front data,
    ← auxiliary front access]
  unfold withInteger suffix
  refine Batches.follows_step
    (preparation_eq bridge certificate (Integer.Bridge.readPlan bridge) front.front.endpoints)
    fun prepared => Batches.follows_step rfl fun _ => Batches.follows_step rfl fun _ =>
      Batches.follows_step ?_ fun output => ?_
  · unfold bytecodeMoves
    rw [← record_window bridge certificate (Integer.Bridge.readPlan bridge) front.front.endpoints]
    rfl
  · exact integer_finish m integer certificate front access cycle prepared.2 _ output

end Continuation

set_option maxHeartbeats 1000000 in
/-- The same continuation fits every result of the reserved cycle host, including
a result with failed checks. The first batch checks the reported M contribution
against the other counts and Advice from that result, before the shared draw.

This result requires a datum because the report equality in `SparseBatch.Represents`
is vacuous when the stage's oracle data type is empty. The `data` of `reserved_charges`
supplies `frontData` solely to recover the sparse windows. With its `cov`,
`(integer_schedule_of_data front data fit pointer route cov samples certificate access).1`
supplies `runs` for the same host. The schedule is independent of the datum.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::prepare`,
`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` -/
theorem integer_schedule_of_data (front : IntegerLayout placed) (frontData : bundle.Data) :
    let tail := integerMoves bridge.admitted placed.frame front.reservation
      front.front.stage.plan.layout front.front.stage.levels.nonterminalCount
    ∀ (fit : BridgeShape placed) (pointer : ℕ → ℕ) (route : Straddle.Family → ℕ → ℕ)
        (cov : Coverage bridge) (samples : Selections placed.frame),
      let first := fromM front pointer cov
      let s := Placed.fixed placed bridge.bytecode route
      let pieces := parts front pointer route cov samples
      let host := cycleHost (oracles := cycleOracles bridge) first s samples pieces
      let m : MJoin bridge := ⟨host, cov, pointer, rfl, ⟨fit.load, fit.store⟩⟩
      let integer : IntegerSource m placed :=
        ⟨pieces.contract, fit.configuration, rfl, layout first s samples⟩
      ∀ (certificate : PointerCertificateView bridge) (access : FrontAccess front),
        (∀ result, (withInteger m integer certificate front access result).Follows tail.spec) ∧
        ∀ (result : CycleResult m.toJoinHost integer.checked.links placed)
            (data : bundle.Data) (contribution : F128)
            (draws : Fin (pointerDrawCount bridge certificate +
              (Integer.Bridge.readPlan bridge).length) → F128),
          let after := result.after
          let input := m.mInput after.output after.outcome
          let point := m.toJoinHost.cyclePoint after.output
          ((Ledger.prepareSharedRecords bridge certificate point (Integer.Bridge.readPlan bridge).length
            input).eval data ⟨contribution, draws, ⟨⟩⟩).1 =
            [⟨"advice coverage", decide (contribution + input.otherCounts = input.advice)⟩] := by
  intro tail fit pointer route cov samples first s pieces host m integer certificate access
  refine ⟨fun result => follows m integer certificate front access result frontData, ?_⟩
  intro result data contribution draws after input point
  rfl

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration.IntegerHost
