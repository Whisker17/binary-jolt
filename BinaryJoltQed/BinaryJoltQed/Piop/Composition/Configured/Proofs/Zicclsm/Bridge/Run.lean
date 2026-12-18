import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Bridge.Prep
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Link.Router
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Link.Slots

/-!
# Registering a live plan at an arbitrary outer report

The live placement reads the original sheets for the two crossing tables. This yields
the exact family counts and disjointness when no store is present. The joint slot and
cycle reductions then check the native folds, the coverage outputs and record agreement.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Configured.LivePlan

open Interactive Interaction Hosted Integer Integer.Bridge Verifier.Transcript
  Reduce.Ports Reduce.Cycles Protocol Router LinkProof
open private LinkProof.gather_eval from BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Link.Slots

variable {shape : Spec.Shape} {inst : Spec.Instance shape} {O : OracleBundle}
  (live : LivePlan inst) (view : BridgeView O)
  (placement : PortPlacement (portGeometry inst view.straddleLoad view.straddleStore)
    (committedTable view))
  (cert : PointerCertificateView view) (reads : List BridgeRead) (endpoints : MEndpoints)
  (opening : LastOpening (committedTable view)) (d : O.Data)
  {read : O.Data → Witness shape} (matched : live.Matches read view)
  (rects : placement.configured.placement.rects = shape.placement.rects)
  (input : Slots.Input ⟨view.logT⟩)
  (coverage : CoverageOutput view.logRecords view.sourceCount view.registration.endpointCount)

include matched rects in
private theorem counts : CountCorrect placement view.straddles d := by
  intro decoded
  refine StraddlePlacement.count_of_rows inst (read d) view.bytecode placement view.straddles d
    matched.native (congrFun matched.records d) (live.geometry_eq matched) matched.sheets rects
    ?_ decoded
  intro j z
  exact congrArg Records.boolField (matched.cells d j z)

include matched rects in
private theorem safe : Safe view.bytecode placement view.trace view.straddles d := by
  intro hot decoded linked
  let g := portGeometry inst view.straddleLoad view.straddleStore
  cases store : g.occupied .store with
  | false =>
    refine .inr (StraddlePlacement.disjoint_of_rows inst (read d) view.bytecode placement
      view.trace view.straddles d matched.native (congrFun matched.records d)
      (live.geometry_eq matched) matched.sheets rects ?_ (selected_of_hot hot) decoded linked store)
    intro j z
    exact congrArg Records.boolField (matched.cells d j z)
  | true =>
    left
    change (memoryPlan g).any _ = true
    cases load : g.occupied .load <;> simp [memoryPlan, occupiedFamilies, store, load]

private theorem keep_earlier (P : Prop)
    (r : Slots.NativeRouting ⟨view.logT⟩ O)
    (rest : (record : SlotRecord view) →
      (gatherHost inst view placement coverage record reads).batch.Out → Batches O)
    (tail : ∀ record, let host := gatherHost inst view placement coverage record reads
      ∀ linked point op, (rest record (host.batch.output linked point op)).Proves shape d P) :
    (Batches.applyBatch (slotsWithGather view r coverage) input (PhaseMap.hosted .routerSlots 2)
      fun record =>
        let host := gatherHost inst view placement coverage record reads
        Batches.applyBatch host.run ()
          (PhaseMap.hosted .routerCycles (1 + host.phase.isSome.toNat)) (rest record)).Proves
      shape d P := by
  let _ : Choreo.HasUniformChallenges (Slots.prefixedProtocolSpecParts (gatherShapes view.sourceCount)) :=
    @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ =>
      @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ => inferInstance
  refine Batches.proves_step (M := fun _ => P) (.direct fun _ h => h.2) ?_
  intro tr
  obtain ⟨cs, lanes, result, actual, _⟩ := LinkProof.gather_eval d view r coverage input tr
  rw [actual]
  let record : SlotRecord view := ⟨input, lanes, result⟩
  refine Batches.proves_step (M := fun _ => P) (.direct fun _ h => h.2) ?_
  intro tr'
  let host := gatherHost inst view placement coverage record reads
  obtain ⟨linked, point, op, eq⟩ := cycle_output host.configured d tr'
  change (rest record ((host.run ()).eval d tr').2.1).Proves shape
    ((host.run ()).eval d tr').2.2 P
  unfold CycleHost.run
  erw [eq]
  exact tail record linked point op

/-- Facts at the input of the slot and cycle hosts suffice for the registration step. -/
def RoutesGather : Prop :=
  let g := portGeometry inst view.straddleLoad view.straddleStore
  let tables := machineTables (bundle := O) view.bytecode view.trace view.straddles
  let r := Slots.NativeRouting.configured tables view.straddleLoad
  CountCorrect placement view.straddles d →
  Safe view.bytecode placement view.trace view.straddles d →
  ∀ (rest : (record : SlotRecord view) →
      (gatherHost inst view placement coverage record reads).batch.Out → Batches O),
    (∀ record, let host := gatherHost inst view placement coverage record reads
      ∀ linked point op,
        let out := host.batch.output linked point op
        let router := routerClaims g record.projectInput out.2.2.1 out.1.native.2.1 out.2.1 out.2.2.2
        (rest record out).Proves shape d (MemoryFacts view.bytecode placement (view.trace d)
          (view.straddles d) d router ∧ RouterMirrors (view.trace d) router.slot router.cycle ∧
          GatherFacts host out.1 d)) →
    (AddressFailure view.bytecode placement d →
      ∀ record, let host := gatherHost inst view placement coverage record reads
        ∀ linked point op, (rest record (host.batch.output linked point op)).Proves shape d False) →
    (Batches.applyBatch (slotsWithGather view r coverage) input (PhaseMap.hosted .routerSlots 2)
      fun record =>
        let host := gatherHost inst view placement coverage record reads
        Batches.applyBatch host.run ()
          (PhaseMap.hosted .routerCycles (1 + host.phase.isSome.toNat)) (rest record)).Proves shape d
      ((input,d) ∈ Slots.inputLanguage r ∧ (coverage,d) ∈ coverageOutputLanguage view ∧
        Routed view.bytecode placement view.trace view.straddles d)

def Agreement (inst : Spec.Instance shape) (w : Witness shape) : Prop :=
  let b := w ⟨0, Nat.two_pow_pos _⟩
  let u := inst.admitted.widths
  let rs := inst.decodeStraddle w
  let pub := publicRows inst
  ∀ r ∈ rs, ∃ j : Fin (2 ^ shape.logT), r.cycle = j.val ∧
    r.Agrees shape.configuration (Constraints.Run.tableState rs b u pub j)
      (Constraints.Run.laneRow shape.configuration b u pub j)
      (Constraints.Run.laneBase rs b u pub j) (laneParts b u j)

include matched rects in
theorem registered_of_router
    (sound : live.tailSound view placement cert reads endpoints opening d
      (AddressFailure view.bytecode placement d))
    (run : ∀ cov, RoutesGather view placement reads d input cov) :
    let tables := machineTables (bundle := O) view.bytecode view.trace view.straddles
    let routing := Slots.NativeRouting.configured tables view.straddleLoad
    (live.registered view placement cert reads endpoints input opening).Proves shape d
      ((view.registration.endpointValues,d) ∈ coverageInputLanguage view ∧
       (input,d) ∈ Slots.inputLanguage routing ∧
       ChunksOneHot view.admitted.widths (fieldTable (view.trace d)) ∧
       Agreement inst (read d) ∧ live.earlier view endpoints opening d) := by
  intro tables routing
  unfold registered
  dsimp only
  apply coverage_valid live view cert d matched
  intro cov
  let rest := live.afterCycles view placement cert reads endpoints opening cov
  have checked := afterCycles_valid live view placement cert reads endpoints opening d matched cov
  have routed := run cov (counts live view placement d matched rects)
    (safe live view placement d matched rects) rest
    (fun record linked point op => ((checked record sound linked point op).1).mono
      fun h => ⟨h.1, h.2.1, h.2.2.1⟩)
    (fun bad record linked point op => (checked record sound linked point op).2 bad)
  have before := keep_earlier view placement reads d input cov (live.earlier view endpoints opening d)
    routing rest (fun record linked point op =>
      (checked record sound linked point op).1.mono fun h => h.2.2.2)
  refine (routed.and before).mono ?_
  rintro ⟨⟨slot, covered, r⟩, earlier⟩
  refine ⟨covered, slot, r.hot, StraddlePlacement.records_agree_of_rows inst (read d) view.bytecode
    placement view.trace view.straddles d matched.native (matched.commitment.trace d)
    (congrFun matched.records d) (live.geometry_eq matched) matched.sheets rects ?_
    (selected_of_hot r.hot) r.decoded r.links r.compared, earlier⟩
  intro j z
  exact congrArg Records.boolField (matched.cells d j z)

end BinaryJoltQed.Piop.Composition.Configured.LivePlan
