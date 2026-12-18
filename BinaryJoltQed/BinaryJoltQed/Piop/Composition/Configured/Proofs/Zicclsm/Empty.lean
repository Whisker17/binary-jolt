import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Branches
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Link.Empty

/-!
# The schedule without an integer host

With no integer records the outer host reads the native lanes alone. The cycle
and slot reductions still check every occupied straddle family, and the last
opening authenticates all the tensors on the original sheets.
-/

noncomputable section
namespace BinaryJoltQed.Piop.Composition.Configured

open Interactive Interaction Protocol Hosted Integer Integer.Bridge
open Verifier.Transcript Reduce.Ports Router LinkProof

variable {s : Spec.Shape}

private theorem skip {B : OracleBundle} {X Y : Type} {d : B.Data} {P : Prop}
    {script : Choreo.OracleScript X B Y B OracleProtocolSpec.done}
    {input : X} {rest : Y → Batches B} {labels : PhaseMap OracleProtocolSpec.done}
    (h : let y := ((script input).eval d ⟨⟩).2
      (rest y.1).Proves s y.2 P) :
    (Batches.applyBatch script input labels rest).Proves s d P := by
  exact Batches.proves_step (M := fun _ => P) (.direct fun _ ok => ok.2)
    (fun ⟨⟩ => h)

set_option maxRecDepth 4096 in
set_option maxHeartbeats 1200000 in
theorem prove_empty (inst : Spec.Instance s) (scope : s.configuration.InScope = true)
    (empty : s.bitzPlan = none) (d : Witness s) :
    (emptyBatches inst scope).Proves s d (CrossingFacts inst d) := by
  unfold emptyBatches
  extract_lets a n rows v g p trace tables load routing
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
  let P := ChunksOneHot a.widths (fieldTable (trace d)) ∧ LivePlan.Agreement inst d
  apply skip
  refine (proves_outer tables load d noMembers noMembers Fin.elim0 (fun i => i.elim0)
    (fun _ i => i.elim0) (fun i => i.elim0) rows.1 (outer_degrees_empty empty rows.1) _ P ?_).mono ?_
  · intro out
    let x := slotInput (domain := ⟨a.logT⟩) (shapes := []) out
    apply skip
    refine (empty_run n p trace d x scope rows id count safe _ ?_ ?_).mono ?_
    · intro slots batch linked point op output router
      apply skip
      exact (empty_memory inst scope (absence inst empty) d router rfl
        (by apply router_shared)).mono fun h => ⟨h.1,h.2.1⟩
    · intro failed slots batch linked point op
      let router := routerClaims g (project slots) point op.1 linked op.2
      apply skip
      exact (empty_memory inst scope (absence inst empty) d router rfl
        (by apply router_shared)).mono fun h => h.2.2.2 failed
    · rintro ⟨slot, routed⟩
      exact ⟨slot, fun i => i.elim0, routed.hot, StraddlePlacement.records_agree_of_rows
        inst d n p trace inst.decodeStraddle d rows (original_trace rows.1 d) rfl rfl rfl
        (port_rectangles rows rfl rfl) (fun _ _ => rfl)
        (selected_of_hot routed.hot) routed.decoded routed.links routed.compared⟩
  · rintro ⟨lanes,hot,agree⟩
    obtain ⟨h,l⟩ := StraddlePlacement.native_projection inst d n trace inst.decodeStraddle d
      load rows (original_trace rows.1 d) rfl rfl hot lanes
    exact ⟨l,h,agree⟩

end BinaryJoltQed.Piop.Composition.Configured
