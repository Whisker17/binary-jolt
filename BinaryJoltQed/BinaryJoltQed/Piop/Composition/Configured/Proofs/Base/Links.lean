import BinaryJoltQed.Piop.Composition.Configured.Proofs.Base.Products

/-!
# Checking the five router claims and the crossing records at the same cycle point

These lemmas prove that, without a gather, the slot folds supply the five native claims and the
native and straddle openings use the same cycle point.
-/

namespace BinaryJoltQed.Piop.Composition.Configured

section

open Interactive Interaction OracleComp Router Verifier.Transcript

attribute [local instance] SpartanOuter.fieldComparison SpartanOuter.lawfulFieldComparison

open Integer.Bridge Integer.Bridge.AdapterProofs Reduce.Ports
open private forall_append link_terminal from BinaryJoltQed.Piop.Integer.Bridge.Proofs.Bridge.Adapter

variable {shape : Spec.Shape} {inst : Spec.Instance shape} {bundle : OracleBundle}
  {admitted : Verifier.Admitted} {view : Reduce.Cycles.TableView admitted bundle}

open Protocol CPoly
open EvalContext (mleAt)
open private cycle_sum selector_product from BinaryJoltQed.Piop.Composition.Proofs.Interfaces
open private Straddle.initial_link_claim from BinaryJoltQed.Piop.Straddle.Proofs.Link
open private input_of_honest_targets from BinaryJoltQed.Piop.Composition.Proofs.Honest.Slots

/-- The cycle sums use the five folds in catalogue order. They read the same straddle
records and the same public bytecode as the slot batch. -/
private theorem configured_folds
    (native : Memory.Bytecode.NativeConfiguration admitted)
    (trace : bundle.Data → BitTable admitted) (records : bundle.Data → List Rv64i.StraddleRecord)
    (load advice store : Bool) (phase : Option Cycles.LinkPhase)
    (linked : Cycles.LinkedStatement Unit phase)
    (slots : Slots.Output ⟨admitted.logT⟩) (data : bundle.Data)
    (reported : (slots, data) ∈ Slots.outputLanguage (Slots.NativeRouting.configured
      (machineTables (bundle := bundle) native trace records) load)) :
    let input : Cycles.Input admitted :=
      ⟨slots.input.cyclePoint, slots.claims.slotPoint,
        fun index => slots.claims.folds (Cycles.memberCatalogueRouter index)⟩
    (linked, data) ∈ (routers (bundle := bundle) native trace records input load advice store
      phase).toMemberBatch.inputLanguage := by
  intro input index
  have folds := ((Slots.configured_languages_iff_tables _ _
    (machineTables (bundle := bundle) native trace records) load data).2 slots).mp reported
  change (∑ v : Fin admitted.logT → Fin 2,
    (Cycles.cycleProduct (Cycles.FixedCycleCoordinates.initial admitted)
      (factors native trace records input load index data)).eval (![0, 1] ∘ v)) =
    slots.claims.folds (Cycles.memberCatalogueRouter index)
  rw [cycle_sum, folds]
  unfold Slots.MachineTables.foldAt
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [Fin.prod_univ_five]
  let router := Cycles.memberCatalogueRouter index
  let selected := selectors native slots.claims.slotPoint (trace data) router.toLane
  let col := factors native trace records input load index data
  change col 0 j * col 1 j * selected 0 j * selected 1 j * selected 2 j =
    col 0 j * col 1 j * mleAt (fun i => slots.claims.slotPoint (router.toLane.selectSlot i))
      (fun a => Tables.select admitted.widths (fieldTable (trace data)) native.pub router.toLane a j)
  rw [selector_product native]
  simp only [selected, mul_assoc]

/-- The slot folds supply the five native claims. The family identities supply the appended
link claims at each honest draw. -/
theorem withoutGather_input {geometry : PortGeometry}
    (native : Memory.Bytecode.NativeConfiguration admitted)
    (trace : bundle.Data → BitTable admitted) (records : bundle.Data → List Rv64i.StraddleRecord)
    (placement : PortPlacement geometry view) (slots : Slots.Output ⟨admitted.logT⟩)
    (data : bundle.Data)
    (reported : (slots, data) ∈ Slots.outputLanguage (Slots.NativeRouting.configured
      (machineTables (bundle := bundle) native trace records) (geometry.occupied .load))) :
    let input : Cycles.Input admitted :=
      ⟨slots.input.cyclePoint, slots.claims.slotPoint,
        fun index => slots.claims.folds (Cycles.memberCatalogueRouter index)⟩
    let batch := withoutGather native trace records placement input
    batch.familyHolds () data →
      ((), data) ∈ Cycles.configuredInputLanguage (linkPhase geometry) batch none := by
  intro input batch families
  have size : ((linkPhase geometry).map Cycles.LinkPhase.targetCount).getD 0 =
      (occupiedFamilies geometry).length := by
    simp only [linkPhase, occupiedFamilies, List.filter_cons, List.filter_nil]
    cases geometry.occupied .load <;> cases geometry.occupied .store <;> rfl
  have order : straddleFamilies (geometry.occupied .load) (geometry.occupied .store) =
      occupiedFamilies geometry := by
    simp only [straddleFamilies, occupiedFamilies, List.filter_cons, List.filter_nil]
    cases geometry.occupied .load <;> cases geometry.occupied .store <;> rfl
  apply input_of_honest_targets batch geometry input.slotPoint placement.tables data size rfl families
  intro linked targets
  constructor
  · let base := nativeRouter (bundle := bundle) native trace records input geometry placement.tables false
    let straddles := links (bundle := bundle) geometry native trace placement.tables input
    let P (a : F128) (m : Cycles.CycleMember admitted bundle) :=
      ((a, Cycles.FixedCycleCoordinates.initial admitted), data) ∈
        m.toSummand.language ![0, 1] admitted.logT
    change ∀ i, P (Fin.append (base.batch.claim linked) (straddles.claim linked) i)
      (Fin.append (base.batch.member linked) (straddles.member linked) i)
    apply (forall_append P _ _ _ _).mpr
    refine ⟨configured_folds (bundle := bundle) native trace records (geometry.occupied .load)
      false (geometry.occupied .store) (linkPhase geometry) linked slots data reported, ?_⟩
    intro i
    have bound : i.val < (occupiedFamilies geometry).length := by
      rw [← order]
      exact i.isLt
    let family := (occupiedFamilies geometry).getD i.val .load
    have same : family =
        (straddleFamilies (geometry.occupied .load) (geometry.occupied .store)).get i := by
      dsimp only [family]
      rw [← order]
      simp [List.getD, i.isLt]
    have mem : family ∈ occupiedFamilies geometry := by
      rw [same, ← order]
      exact List.get_mem _ _
    have kind : (if family = .load then Straddle.Family.load else .store) = family := by
      cases family <;> rfl
    refine (Straddle.initial_link_claim admitted.logT
      ((straddleFamilies (geometry.occupied .load) (geometry.occupied .store)).get i)
      (straddles.coefficients linked i) (straddles.tables linked i data)
      (straddles.claim linked i)).mpr ?_
    change ∑ cycle, straddles.tables linked i data .weight cycle *
        Straddle.linkTermTable
          ((straddleFamilies (geometry.occupied .load) (geometry.occupied .store)).get i)
          (straddles.coefficients linked i) (straddles.tables linked i data) cycle =
      (linkTargets linked.links).getD i.val 0
    have target := targets ⟨i.val, bound⟩
    dsimp only at target
    rw [← same, target]
    have identity := families family mem linked
    dsimp only at identity
    rw [kind] at identity
    exact identity.symm
  · intro family mem
    have bound := List.idxOf_lt_length_of_mem mem
    have target := targets ⟨_, bound⟩
    have index : (occupiedFamilies geometry).getD
        ((occupiedFamilies geometry).idxOf family) .load = family := by
      simp only [List.getD, List.getElem?_eq_getElem bound, List.getElem_idxOf, Option.getD_some]
    dsimp only at target
    rw [index] at target
    exact target

open private link_terminal_without_advice from BinaryJoltQed.Piop.Composition.Proofs.Honest.Slots

-- The terminal and output proofs project through the dependent pair of native and link reports.
set_option maxHeartbeats 600000 in
/-- The five native openings and the occupied straddle openings use the same cycle point. -/
theorem withoutGather_complete (native : Memory.Bytecode.NativeConfiguration admitted)
    (trace : bundle.Data → BitTable admitted) (scope : shape.configuration.InScope = true)
    (rows : NativeRows inst native) (read : bundle.Data → Witness shape)
    (input : Cycles.Input admitted)
    (placement : PortPlacement (PortGeometry.ofAdmitted inst.admitted) view)
    (data : bundle.Data) :
    let geometry := PortGeometry.ofAdmitted inst.admitted
    let records := inst.decodeStraddle ∘ read
    let batch := withoutGather native trace records placement input
    ((), data) ∈ Cycles.configuredInputLanguage (linkPhase geometry) batch none →
    ∀ o ∈ support ((Cycles.configuredProtocol admitted _ batch none ()).jointRunAux () data true),
      o.2.2 = some o.2.1.1 ∧ o.2.1.1.2 = data ∧
      ∃ (linked : Cycles.LinkedStatement Unit (linkPhase geometry))
          (point : Fin admitted.logT → F128),
        o.2.1.1.1 = batch.batch.output linked point (batch.batch.openingAt linked point data) ∧
          batch.pendingLinks input.slotPoint linked.links data := by
  intro geometry records batch truth o ho
  let base := nativeRouter (bundle := bundle) native trace records input geometry placement.tables false
  let straddles := links (bundle := bundle) geometry native trace placement.tables input
  have nativeTerminal := (router_terminal native trace scope rows read input placement false).2.2
  have agree : batch.batch.toMemberBatch.TerminalAgrees := by
    intro s point op d valid
    obtain ⟨hn, hs⟩ := valid
    let P (a : F128) (m : Cycles.CycleMember admitted bundle) :=
      a = (m.poly (Cycles.FixedCycleCoordinates.initial admitted) d).eval point
    change ∀ i, P (Fin.append (base.batch.terminal s point op.1)
      (straddles.terminal s op.1 op.2) i)
      (Fin.append (base.batch.member s) (straddles.member s) i)
    apply (forall_append P _ _ _ _).mpr
    refine ⟨nativeTerminal s point op.1 d hn, ?_⟩
    change op.1 = routerValues (bundle := bundle) native trace records input
      (geometry.occupied .load) false (geometry.occupied .store) point d at hn
    change op.2 = straddles.openingAt s point d at hs
    rw [hn, hs]
    exact link_terminal_without_advice straddles s point
      (routerValues (bundle := bundle) native trace records input (geometry.occupied .load)
        false (geometry.occupied .store) point d) d
      (shared_words native trace records placement input false s point d)
  have honest : batch.batch.toMemberBatch.HonestOpenings := fun _ _ _ => ⟨rfl, rfl⟩
  obtain ⟨accepted, kept, reported, linked, point, opening, built, pending⟩ :=
    cycle_report_complete batch agree honest data ((), data) () ⟨truth, rfl⟩ o ho
  refine ⟨accepted, kept, linked, point, ?_, pending⟩
  change (o.2.1.1.1, o.2.1.1.2) ∈ batch.batch.outputClaims at reported
  rw [built, kept] at reported
  have eq : opening = batch.batch.openingAt linked point data := Prod.ext reported.1 reported.2
  exact built.trans (congrArg (batch.batch.output linked point) eq)

end

end BinaryJoltQed.Piop.Composition.Configured
