import BinaryJoltQed.Piop.Composition.Proofs.Interfaces
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.Bridge.Adapter
import BinaryJoltQed.Piop.Reduce.Cycles.Proofs.Composition
import BinaryJoltQed.Piop.Router.Cycles.Proofs.ConfiguredCore
import BinaryJoltQed.Piop.Router.Slots.Proofs.Gathers
import BinaryJoltQed.Piop.Router.Slots.Proofs.Interpolation
import BinaryJoltQed.Piop.Straddle.Proofs.Link

/-!
# Honest slot and cycle router outputs

The slot check returns the original outer point. The cycle check returns a single
cycle point for all the openings and keeps the targets fixed by the link phase.
-/

namespace BinaryJoltQed.Piop.Composition

open Interactive Interaction OracleComp Router Verifier.Transcript

attribute [local instance] SpartanOuter.fieldComparison SpartanOuter.lawfulFieldComparison

section Slots

open Slots Sumcheck
open private reportAt fix_slots from BinaryJoltQed.Piop.Router.Slots.Proofs.Gathers

variable {domain : TraceDomain} {bundle : OracleBundle}

/-- The slot rounds fix only the statement coordinates. Each round keeps the oracle data. -/
private theorem slot_rounds_data (routing : NativeRouting domain bundle)
    (claim : F128) (initial : SlotStatement domain slotCount) (data : bundle.Data)
    (tr : OracleTranscript (quadraticCodec.sumcheckProtocolSpec slotCount)) :
    (((slotSummand routing).sumcheckWith ![0, 1] quadraticCodec slotCount Unit
      (claim, initial)).evalClaim data tr).2 = data := by
  simp only [Choreo.evalClaim]
  erw [Summand.eval_sumcheckWith, Summand.eval_sumcheck_data]
  exact (fix_slots routing initial _ data).2

-- Comparing the supported run with the transcript traverses all seventeen slot rounds.
set_option maxHeartbeats 600000 in
/-- Without gathers the five honest folds refer to the original input and commitment. -/
theorem empty_slots_complete {oracles : MachineOracles domain}
    (tables : MachineTables oracles) (load : Bool) (input : Input domain)
    (data : oracles.bundle.Data)
    (truth : (input, data) ∈ inputLanguage (NativeRouting.configured tables load)) :
    let routing := NativeRouting.configured tables load
    ∀ o ∈ support ((nativeProtocol domain routing input).jointRunAux () data true),
      o.2.2 = some o.2.1.1 ∧ o.2.1.1.2 = data ∧ o.2.1.1.1.input = input ∧
        (o.2.1.1.1, data) ∈ outputLanguage routing := by
  intro routing o ho
  have perfect := Reduce.Cycles.perfect_of_complete
    (native_complete routing (configured_initial tables load) (configured_terminal tables load))
  obtain ⟨accepted, reported⟩ := perfect (input, data) () truth o ho
  have retained : o.2.1.1.2 = data ∧ o.2.1.1.1.input = input := by
    simp only [nativeProtocol, Choreo.jointRunAux_challenge, mem_support_bind_iff,
      Choreo.support_simulateQ_liftChalChallenge, mem_support_pure_iff] at ho
    obtain ⟨c, _, _, ⟨β, _, run, hrun, rfl⟩, rfl⟩ := ho
    let x := initialStatement input c β
    let s := (slotSummand routing).sumcheckWith ![0, 1] quadraticCodec slotCount Unit
      (β * slotClaim input c, x)
    obtain ⟨mid, hm, last, hl, result⟩ := Choreo.support_jointRunAux_bindPath
      (p₂ := fun _ => foldProtocolSpec) s (fun _ => reportAt routing input c β)
      () data true run hrun
    have kept : mid.2.1.1.2 = data := by
      rw [Choreo.jointRunAux_claim_eq_evalClaim s () data true mid hm]
      exact slot_rounds_data routing (β * slotClaim input c) x data mid.1
    simp only [reportAt, Choreo.withInputOracles, Choreo.jointRunAux_send,
      Choreo.liftUnif_pure, LawfulMonad.pure_bind, Choreo.jointRunAux_finish,
      simulateQ_pure, mem_support_pure_iff] at hl
    subst last
    dsimp only
    rw [result]
    exact ⟨kept, rfl⟩
  refine ⟨accepted, retained.1, retained.2, ?_⟩
  rw [← retained.1]
  exact reported

end Slots

section Cycles

open Cycles

variable {admitted : Verifier.Admitted} {oracles : ConfiguredOracles admitted}
  {phase : Option LinkPhase} {Stmt : Type}

/-- Keep the link statement and the common cycle point, even when the output language
alone would allow the two components of a paired report to use different points. -/
theorem cycle_report_complete (native : NativeConfiguration admitted oracles Stmt phase)
    (agree : native.batch.toMemberBatch.TerminalAgrees)
    (honest : native.batch.toMemberBatch.HonestOpenings) (data : oracles.bundle.Data) :
    Choreo.PerfectlyComplete (configuredProtocol admitted phase native none)
      {q | q.1 ∈ configuredInputLanguage phase native none ∧ q.1.2 = data}
      {q | q.1.2 = data ∧ q.1 ∈ native.batch.outputClaims ∧
        ∃ linked point opening, q.1.1 = native.batch.output linked point opening ∧
          native.pendingLinks (native.view linked.statement).slotPoint linked.links data} := by
  let out : Set (native.batch.Out × oracles.bundle.Data) :=
    {q | q.2 = data ∧ q ∈ native.batch.outputClaims ∧
      ∃ linked point opening, q.1 = native.batch.output linked point opening ∧
        native.pendingLinks (native.view linked.statement).slotPoint linked.links data}
  have core : Choreo.PerfectlyComplete
      (configuredCore admitted (native.batch.withHosted admitted none)
        (native.batch.firstRouter admitted none))
      {q | q.1 ∈ configuredCoreInputLanguage native none ∧ q.1.2 = data}
      {q | q.1 ∈ out} := by
    have complete := Cycles.Core.complete (native.batch.withHosted admitted none)
      (native.batch.firstRouter admitted none) (fun linked d =>
        native.pendingLinks (native.view linked.statement).slotPoint linked.links d ∧ d = data)
      agree honest out (by
        rintro linked point opening d valid ⟨pending, rfl⟩
        exact ⟨rfl, valid, linked, point, opening, rfl, pending⟩)
    rintro input state ⟨⟨truth, pending⟩, kept⟩
    exact complete input state ⟨truth, pending, kept⟩
  cases phase with
  | none => exact core
  | some phase =>
    have link : Choreo.PerfectlyComplete (Cycles.linkPhase admitted phase native)
        {q | q.1 ∈ configuredInputLanguage (some phase) native none ∧ q.1.2 = data}
        {q | q.1 ∈ configuredCoreInputLanguage native none ∧ q.1.2 = data} := by
      rintro ⟨statement, d⟩ state ⟨⟨_, targets⟩, kept⟩ o ho
      simp only [Choreo.jointRun, Cycles.linkPhase, Choreo.withInputOracles,
        Choreo.jointRunAux_challenge, Choreo.jointRunAux_send, Choreo.liftUnif_pure,
        Choreo.jointRunAux_finish, simulateQ_pure] at ho
      erw [support_bind] at ho
      obtain ⟨draws, _, h⟩ := Set.mem_iUnion₂.mp ho
      erw [support_pure, Set.mem_singleton_iff] at h
      subst o
      exact ⟨rfl, targets draws, kept⟩
    exact link.bind core

end Cycles

open Integer.Bridge Integer.Bridge.AdapterProofs Reduce.Ports
open private forall_append link_terminal from BinaryJoltQed.Piop.Integer.Bridge.Proofs.Bridge.Adapter
open private Straddle.initial_link_claim from BinaryJoltQed.Piop.Straddle.Proofs.Link

variable {shape : Spec.Shape} {inst : Spec.Instance shape} {bundle : OracleBundle}
  {admitted : Verifier.Admitted} {view : Reduce.Cycles.TableView admitted bundle}

/-- An honest link draw identifies every target in wire order, including the empty list. -/
private theorem input_of_honest_targets {phase : Option Cycles.LinkPhase}
    {oracles : Cycles.ConfiguredOracles admitted}
    (batch : Cycles.NativeConfiguration admitted oracles Unit phase)
    (geometry : PortGeometry) (slot : Fin 17 → F128)
    (tables : oracles.bundle.Data → PortTables geometry) (data : oracles.bundle.Data)
    (size : (phase.map Cycles.LinkPhase.targetCount).getD 0 = (occupiedFamilies geometry).length)
    (targets : batch.linkClaimsAt = honestTargets geometry slot tables phase)
    (families : batch.familyHolds () data)
    (core : ∀ linked : Cycles.LinkedStatement Unit phase,
      (∀ i : Fin (occupiedFamilies geometry).length,
        (linkTargets linked.links).getD i.val 0 =
          linkTarget geometry slot (tables data) (List.ofFn linked.links.draws)
            ((occupiedFamilies geometry).getD i.val .load)) →
      (linked, data) ∈ Cycles.configuredCoreInputLanguage batch none) :
    ((), data) ∈ Cycles.configuredInputLanguage phase batch none := by
  cases phase with
  | none =>
    apply core ()
    intro i
    exact (Nat.not_lt_zero _ (lt_of_lt_of_eq i.isLt size.symm)).elim
  | some phase =>
    refine ⟨families, fun draws => core
      (Cycles.LinkedInput.mk () draws (batch.linkClaimsAt () draws data)) ?_⟩
    intro i
    have bound : i.val < phase.targetCount := by
      change phase.targetCount = _ at size
      exact lt_of_lt_of_eq i.isLt size.symm
    rw [targets]
    change (List.ofFn (fun j : Fin phase.targetCount =>
      linkTarget geometry slot (tables data) (List.ofFn draws)
        ((occupiedFamilies geometry).getD j.val .load))).getD i.val 0 =
      linkTarget geometry slot (tables data) (List.ofFn draws)
        ((occupiedFamilies geometry).getD i.val .load)
    simp only [List.getD, List.getElem?_ofFn, bound, ↓reduceDIte, Option.getD_some]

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
  · let base := nativeRouter (bundle := bundle) geometry native trace records placement.tables input false
    let straddles := links (bundle := bundle) geometry native trace placement.tables input
    let P (a : F128) (m : Cycles.CycleMember admitted bundle) :=
      ((a, Cycles.FixedCycleCoordinates.initial admitted), data) ∈
        m.toSummand.language ![0, 1] admitted.logT
    change ∀ i, P (Fin.append (base.batch.claim linked) (straddles.claim linked) i)
      (Fin.append (base.batch.member linked) (straddles.member linked) i)
    apply (forall_append P _ _ _ _).mpr
    refine ⟨cycles_of_slots (bundle := bundle) native trace records (geometry.occupied .load)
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

/-- The links read only the destination and increment, so the advice coordinate can be omitted. -/
private theorem link_terminal_without_advice {S : Type} {load store : Bool}
    (straddles : StraddleLinks admitted bundle S load store)
    (statement : S) (point : Fin admitted.logT → F128)
    (values : CycleValues false load store) (data : bundle.Data)
    (words : straddles.NativeWordsAgree statement point values data)
    (i : Fin (straddleFamilies load store).length) :
    straddles.terminal statement values (straddles.openingAt statement point data) i =
      ((straddles.member statement i).poly (Cycles.FixedCycleCoordinates.initial admitted)
        data).eval point := by
  let extended : CycleValues true load store :=
    ⟨values.base, fun _ => 0, values.loadCount, values.storeCount, values.increment⟩
  have same (opening : StraddleOpening load store) :
      opening.linkValues values i = opening.linkValues extended i := rfl
  have terminal := link_terminal straddles statement point extended data words i
  unfold StraddleLinks.terminal at terminal ⊢
  rw [same]
  exact terminal

-- The terminal and output proofs project through the dependent pair of native and link reports.
set_option maxHeartbeats 600000 in
/-- The five native openings and the occupied straddle openings use the same cycle point. -/
theorem withoutGather_complete (native : Memory.Bytecode.NativeConfiguration admitted)
    (trace : bundle.Data → BitTable admitted) (mask : shape.configuration.mask = 3)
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
  let base := nativeRouter (bundle := bundle) geometry native trace records placement.tables input false
  let straddles := links (bundle := bundle) geometry native trace placement.tables input
  have nativeTerminal := (router_terminal native trace mask rows read input placement false).2.2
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

end BinaryJoltQed.Piop.Composition
