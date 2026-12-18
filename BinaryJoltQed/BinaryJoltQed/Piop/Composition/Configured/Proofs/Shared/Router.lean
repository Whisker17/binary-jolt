import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Empty
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Link.Live

/-!
# Router facts for the base batch

Both slot protocols certify the decoded tables, one-hot chunks, links at every
router input and comparison equations on the same sheets. The base proof needs
these facts before it can replace the corrected RAM read by the full read.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Configured.SharedRouter

open Interactive Interaction Protocol Hosted Integer Integer.Bridge
open Verifier.Transcript Reduce.Ports Router LinkProof
open private skip from BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Empty
open private LinkProof.native_keeps from
  BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Link.Slots
open private LivePlan.counts LivePlan.safe LivePlan.keep_earlier from
  BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Bridge.Run

variable {s : Spec.Shape} {inst : Spec.Instance s} {B : OracleBundle}

set_option maxRecDepth 4096
set_option maxHeartbeats 1200000

/-- Without a reservation, the outer batch retains the lane equations in the
native dimensions as well as their projection to sheet zero. At each slot and cycle
output, the memory proof rules out address failure within the round-by-round
error bound.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
theorem native (inst : Spec.Instance s) (scope : s.configuration.InScope = true)
    (empty : s.bitzPlan = none) (d : Witness s) :
    let a := nativeContext inst
    let n := nativeConfiguration inst
    let rows := native_rows inst
    let g := PortGeometry.ofAdmitted inst.admitted
    let p := portPlacement rows (traceView s a) rfl g rfl
    let trace : (original s).Data → BitTable a := fun data cycle =>
      data ⟨0, Nat.two_pow_pos _⟩ (Fin.cast (congrArg (2 ^ ·) rows.1) cycle)
    let tables := machineTables (bundle := original s) n trace inst.decodeStraddle
    (emptyBatches inst scope).Proves s d
      (CrossingFacts inst d ∧ Lanes tables (g.occupied .load) d ∧
        Routed n p trace inst.decodeStraddle d ∧ ¬ AddressFailure n p d) := by
  intro a n rows g p trace tables
  let load := g.occupied .load
  let routing := Slots.NativeRouting.configured tables load
  have count : CountCorrect p (inst.decodeStraddle ∘ id) d :=
    fun decoded => StraddlePlacement.count_of_rows inst d n p inst.decodeStraddle d rows rfl
      rfl rfl (port_rectangles rows rfl rfl) (fun _ _ => rfl) decoded
  have safe : Safe n p trace (inst.decodeStraddle ∘ id) d := by
    intro hot decoded linked
    cases store : g.occupied .store with
    | false =>
      exact .inr (StraddlePlacement.disjoint_of_rows inst d n p trace inst.decodeStraddle d
        rows rfl rfl rfl (port_rectangles rows rfl rfl) (fun _ _ => rfl) (selected_of_hot hot)
        decoded linked store)
    | true =>
      left
      cases hl : g.occupied .load <;> simp [memoryPlan, occupiedFamilies, store, hl]
  let P := Routed n p trace inst.decodeStraddle d ∧ ¬ AddressFailure n p d
  unfold emptyBatches
  apply skip
  refine (proves_outer tables load d noMembers noMembers Fin.elim0 (fun i => i.elim0)
    (fun _ i => i.elim0) (fun i => i.elim0) rows.1 (outer_degrees_empty empty rows.1) _ P ?_).mono ?_
  · intro out
    let x := slotInput (domain := ⟨a.logT⟩) (shapes := []) out
    apply skip
    by_cases bad : AddressFailure n p d
    · apply Batches.Proves.mono (P := False) _ False.elim
      refine Batches.proves_step (M := fun _ => False) (.direct fun _ h => h.2) ?_
      intro tr
      obtain ⟨slots, _, result⟩ := LinkProof.native_keeps routing x d tr
      erw [result]
      refine Batches.proves_step (M := fun _ => False) (.direct fun _ h => h.2) ?_
      intro tr'
      let batch := withoutGather n trace inst.decodeStraddle p (project slots)
      obtain ⟨linked, point, op, eq⟩ := cycle_output batch d tr'
      erw [eq]
      let router := routerClaims g (project slots) point op.1 linked op.2
      apply skip
      exact (empty_memory inst scope (absence inst empty) d router rfl
        (by apply router_shared)).mono fun h => h.2.2.2 bad
    refine (empty_run n p trace d x scope rows id count safe _ ?_ ?_).mono ?_
    · intro slots batch linked point op output router
      apply skip
      exact (empty_memory inst scope (absence inst empty) d router rfl
        (by apply router_shared)).mono fun h => ⟨h.1, h.2.1⟩
    · exact fun failed => (bad failed).elim
    · exact fun h => ⟨h.1, fun i => i.elim0, h.2, bad⟩
  · rintro ⟨lanes, routed, good⟩
    obtain ⟨hot, projected⟩ := StraddlePlacement.native_projection inst d n trace inst.decodeStraddle
      d load rows (original_trace rows.1 d) rfl rfl routed.hot lanes
    have agree := StraddlePlacement.records_agree_of_rows inst d n p trace inst.decodeStraddle d
      rows (original_trace rows.1 d) rfl rfl rfl (port_rectangles rows rfl rfl) (fun _ _ => rfl)
      (selected_of_hot routed.hot) routed.decoded routed.links routed.compared
    exact ⟨⟨projected, hot, agree⟩, lanes, routed, good⟩

/-- Project the native result to the crossing claims used by `Configured.prove_empty`. -/
theorem prove_empty (inst : Spec.Instance s) (scope : s.configuration.InScope = true)
    (empty : s.bitzPlan = none) (d : Witness s) :
    (emptyBatches inst scope).Proves s d (CrossingFacts inst d) :=
  (native inst scope empty d).mono And.left

variable (live : LivePlan inst) (view : BridgeView B)
  (p : PortPlacement (portGeometry inst view.straddleLoad view.straddleStore) (committedTable view))
  (cert : PointerCertificateView view) (reads : List BridgeRead) (endpoints : MEndpoints)
  (opening : LastOpening (committedTable view)) (d : B.Data)
  {read : B.Data → Witness s} (matched : live.Matches read view)
  (rects : p.configured.placement.rects = s.placement.rects)
  (input : Slots.Input ⟨view.logT⟩)
  (sound : live.tailSound view p cert reads endpoints opening d (AddressFailure view.bytecode p d))
  (run : ∀ cov, LivePlan.RoutesGather view p reads d input cov)

/-- The claims used by the outer batch before projecting to the native lanes. -/
def RegistrationFacts (projectSheets : B.Data → Witness s) : Prop :=
  let tables := machineTables (bundle := B) view.bytecode view.trace view.straddles
  let routing := Slots.NativeRouting.configured tables view.straddleLoad
  (view.registration.endpointValues, d) ∈ coverageInputLanguage view ∧
    (input, d) ∈ Slots.inputLanguage routing ∧
    ChunksOneHot view.admitted.widths (fieldTable (view.trace d)) ∧
    LivePlan.Agreement inst (projectSheets d) ∧ live.earlier view endpoints opening d

include matched rects sound run in
/-- Registration preserves the router facts together with coverage, slot claims,
record agreement and the earlier openings. For ordered reads, `live_run` supplies
`run` at every coverage output, including a reservation with no live records.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::prepare`,
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
theorem registered :
    (live.registered view p cert reads endpoints input opening).Proves s d
      (RegistrationFacts live view endpoints opening d input read ∧
        Routed view.bytecode p view.trace view.straddles d ∧ ¬ AddressFailure view.bytecode p d) := by
  let tables := machineTables (bundle := B) view.bytecode view.trace view.straddles
  let routing := Slots.NativeRouting.configured tables view.straddleLoad
  unfold LivePlan.registered
  let P := (input, d) ∈ Slots.inputLanguage routing ∧
    Routed view.bytecode p view.trace view.straddles d ∧
    live.earlier view endpoints opening d ∧ ¬ AddressFailure view.bytecode p d
  refine (live.coverage_valid view cert d matched P _ ?_).mono ?_
  · intro cov
    let rest := live.afterCycles view p cert reads endpoints opening cov
    have checked := live.afterCycles_valid view p cert reads endpoints opening d matched cov
    have routed := run cov (LivePlan.counts live view p d matched rects)
      (LivePlan.safe live view p d matched rects) rest
      (fun record l y o => (checked record sound l y o).1.mono fun h => ⟨h.1, h.2.1, h.2.2.1⟩)
      (fun bad record l y o => (checked record sound l y o).2 bad)
    have before := LivePlan.keep_earlier view p reads d input cov
      (live.earlier view endpoints opening d ∧ ¬ AddressFailure view.bytecode p d) routing rest
      (fun record l y o => by
        have tail := checked record sound l y o
        by_cases bad : AddressFailure view.bytecode p d
        · exact (tail.2 bad).mono False.elim
        · exact tail.1.mono fun h => ⟨h.2.2.2, bad⟩)
    exact (routed.and before).mono fun h => ⟨h.1.2.1, h.1.1, h.1.2.2, h.2⟩
  · rintro ⟨covered, slot, routed, earlier, good⟩
    have agree := StraddlePlacement.records_agree_of_rows inst (read d) view.bytecode p view.trace
      view.straddles d matched.native (matched.commitment.trace d) (congrFun matched.records d)
      (live.geometry_eq matched) matched.sheets rects
      (fun j z => congrArg Records.boolField (matched.cells d j z))
      (selected_of_hot routed.hot) routed.decoded routed.links routed.compared
    exact ⟨⟨covered, slot, routed.hot, agree, earlier⟩, routed, good⟩

include matched rects in
/-- For the registered read order and a correct opening map, the memory proof and
the prefixed slot protocol discharge both continuations of `registered`.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
theorem gather (ordered : ReadPlanMatches view reads.get) (ok : AccessCorrect opening) :
    (live.registered view p cert reads endpoints input opening).Proves s d
      (RegistrationFacts live view endpoints opening d input read ∧
        Routed view.bytecode p view.trace view.straddles d ∧ ¬ AddressFailure view.bytecode p d) :=
  registered live view p cert reads endpoints opening d matched rects input
    (live.prove_tail view matched p rects cert reads endpoints opening d ordered ok)
    (fun cov => live_run view p cov reads live matched live.scope ordered d input)

include matched rects sound run in
/-- Project the prefixed result to the conclusion of `LivePlan.registered_of_router`. -/
theorem registered_of_router :
    let tables := machineTables (bundle := B) view.bytecode view.trace view.straddles
    let routing := Slots.NativeRouting.configured tables view.straddleLoad
    (live.registered view p cert reads endpoints input opening).Proves s d
      ((view.registration.endpointValues, d) ∈ coverageInputLanguage view ∧
        (input, d) ∈ Slots.inputLanguage routing ∧
        ChunksOneHot view.admitted.widths (fieldTable (view.trace d)) ∧
        LivePlan.Agreement inst (read d) ∧ live.earlier view endpoints opening d) :=
  (registered live view p cert reads endpoints opening d matched rects input sound run).mono And.left

end BinaryJoltQed.Piop.Composition.Configured.SharedRouter
