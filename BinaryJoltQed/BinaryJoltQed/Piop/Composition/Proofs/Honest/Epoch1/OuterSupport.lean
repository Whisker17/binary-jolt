import BinaryJoltQed.Piop.Composition.Proofs.Reduction.BindOuter
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.ResumeCycles
import BinaryJoltQed.Piop.Reduce.Cycles.Proofs.Security

/-!
# Honest outer reports on the selected sheets

The lane equation supplies the single native target. Every supported outer
execution preserves the first oracle pair and forwards the three true factors
at its own terminal point to the original-sheet routing.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.OuterSupport

open Interactive Interaction OracleComp Hosted Protocol Verifier.Transcript
open Integer.Bridge (boundedPolynomial)
open Spec.Epoch1 (Shape Instance)
open Commitment (Bundle reader)
open CrossingRegistration
open private outer_factor_eval from BinaryJoltQed.Piop.Composition.Proofs.Interfaces
open private extend_eq from BinaryJoltQed.Piop.Router.Cycles.Proofs.OpeningValues
open private eval_vertex from BinaryJoltQed.Piop.Reduce.Cycles.Proofs.Host
open private IndexedOuter.batch IndexedOuter.reindex from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.IndexedOuter

attribute [local instance] SpartanOuter.fieldComparison SpartanOuter.lawfulFieldComparison

section Routed

variable {B : OracleBundle} {t : ℕ}
    (table : B.Data → Fin 448 → Fin (2 ^ t) → F128) (tau : Fin (6 + t) → F128)

private theorem cubic (d : B.Data) :
    boundedPolynomial 3 (routedResidual (bundle := B) table tau d) =
      routedResidual (bundle := B) table tau d := by
  unfold boundedPolynomial
  apply ite_eq_left
  intro j
  unfold routedResidual
  refine (MvPolynomial.degreeOf_mul_le j _ _).trans (Nat.add_le_add
    (MvPolynomial.MLE_degreeOf _ j) (show _ ≤ 2 from ?_))
  refine (MvPolynomial.degreeOf_add_le j _ _).trans (max_le ?_ ?_)
  · exact (MvPolynomial.degreeOf_mul_le j _ _).trans
      (Nat.add_le_add (MvPolynomial.MLE_degreeOf _ j) (MvPolynomial.MLE_degreeOf _ j))
  · exact (MvPolynomial.MLE_degreeOf _ j).trans (by decide)

private theorem terms : NativeTermsAgree (routedPart (bundle := B) table tau) := by
  intro d point claim
  have equality : MvPolynomial.eval point (MvPolynomial.MLE'
      (fun index => Protocol.eq tau (Protocol.bits index))) = Protocol.eq tau point := by
    rw [← CompPoly.CMlPolynomialEval.eval_ofFn_eq_MvPolynomial_MLE',
      Router.Cycles.eval_table_eq_mleAt, extend_eq]
  simp only [routedPart, cubic (B := B) table tau d]
  simp [outer_factor_eval, routedResidual, equality]

private theorem zero_sum (d : B.Data)
    (lanes : ∀ row cycle, Tables.laneResidual Encoding.theta (table d) row cycle = 0)
    (claim : Fin (outerShape t).claimCount) :
    cubeSum ((routedPart (bundle := B) table tau).summand claim d) = 0 := by
  change cubeSum (boundedPolynomial 3 (routedResidual (bundle := B) table tau d)) = 0
  rw [cubic (B := B) table tau d]
  unfold cubeSum
  refine Finset.sum_eq_zero fun vertex _ => ?_
  have value (factor : Fin 64 → Fin (2 ^ t) → F128) :
      MvPolynomial.eval ((![0, 1] : Fin 2 → F128) ∘ vertex)
        (MvPolynomial.MLE' ((Protocol.SpartanOuter.rowCycleCube (logT := t) factor) ∘
          finFunctionFinEquiv.symm)) =
        Protocol.SpartanOuter.rowCycleCube (logT := t) factor vertex := by
    exact (eval_vertex vertex
      ((Protocol.SpartanOuter.rowCycleCube (logT := t) factor) ∘
        finFunctionFinEquiv.symm)).trans (by rw [Function.comp_apply, Equiv.symm_apply_apply])
  simp only [routedResidual, map_mul, map_add, value]
  have residual : Protocol.SpartanOuter.rowCycleCube (logT := t)
      (Tables.laneResidual Encoding.theta (table d)) vertex = 0 := lanes _ _
  exact mul_eq_zero_of_right _ residual

/-- Reindex the supported execution together with its transcript. The host
report is evaluated at the equality point drawn by that execution. -/
private theorem batch_support {u : ℕ} (time : u = t) (d : B.Data)
    (lanes : ∀ row cycle, Tables.laneResidual Encoding.theta (table d) row cycle = 0) :
    let native := routedPart (bundle := B) (logT := t) table
    ∀ mid ∈ support ((IndexedOuter.reindex time (IndexedOuter.batch native)).jointRunAux () d true),
      mid.2.2 = some mid.2.1.1 ∧
      let play := cast (congrArg (fun n => OracleTranscript (IndexedOuter.wire n)) time) mid.1
      let host := hostProtocol (native play.1) (shapes := []) noMembers ![0]
      ((host.eval d play.2).2.1, d) ∈ hostOutputLanguage (native play.1) (shapes := []) noMembers := by
  intro native
  subst u
  intro mid hm
  change mid ∈ support ((IndexedOuter.batch native).jointRunAux () d true) at hm
  simp only [IndexedOuter.batch, Choreo.jointRunAux_challenge, mem_support_bind_iff,
    Choreo.support_simulateQ_liftChalChallenge, mem_support_pure_iff] at hm
  obtain ⟨x, _, result, supported, rfl⟩ := hm
  let claims : Fin 1 → F128 := ![0]
  have input : (claims, d) ∈ hostInputLanguage (native x) (shapes := []) noMembers := by
    constructor
    · intro j
      rw [Fin.eq_zero j]
      exact (zero_sum (B := B) table x d lanes 0).symm
    · exact fun j => j.elim0
  have perfect := Reduce.Cycles.perfect_of_complete (host_complete (native x) (shapes := []) noMembers
    ⟨terms (B := B) table x, fun j => j.elim0⟩ (by decide))
  obtain ⟨accepted, output⟩ := perfect (claims, d) () input result supported
  let host := hostProtocol (native x) (shapes := []) noMembers claims
  have report : result.2.1.1 = (host.eval d result.1).2 :=
    Choreo.jointRunAux_claim_eq_evalClaim host () d true result supported
  have kept : result.2.1.1.2 = d := (congrArg Prod.snd report).trans
    (Reduce.Cycles.host_data (native x) (ss := []) noMembers claims d result.1)
  change (result.2.1.1.1, result.2.1.1.2) ∈
    hostOutputLanguage (native x) (shapes := []) noMembers at output
  rw [kept, report] at output
  exact ⟨accepted, output⟩

end Routed

variable {s : Shape}

private theorem projected (i : Instance s) (d : (Bundle s).Data) :
    IndexedOuter.witness i d =
      outerWitness (oracles := ResumeCycles.oracles i) (ResumeCycles.placement i)
        (reader i).program d.2 := by
  have read : (ResumeCycles.placement i).witness d.2 = d.2 :=
    Original.witness_eq i.frame (reader i).admitted (reader i).time (reader i).ram
      (reader i).widths d.2
  rewrite [IndexedOuter.witness_eq]
  unfold outerWitness
  erw [read]
  rfl

private theorem slot_input (i : Instance s) (d : (Bundle s).Data)
    (tau : Fin (6 + (reader i).admitted.logT) → F128)
    (result : HostOutput (outerShape (reader i).admitted.logT) [])
    (reported : (result, d) ∈
      hostOutputLanguage (IndexedOuter.part i tau) (shapes := []) noMembers) :
    (slotInput (domain := ⟨(reader i).admitted.logT⟩) (shapes := []) result, d.2) ∈
      Router.Slots.inputLanguage (ResumeCycles.routing i) := by
  let t := (reader i).admitted.logT
  let point := tailPoint (6 + t) result.1
  let input := slotInput (domain := ⟨t⟩) (shapes := []) result
  have fixed : input.outerPoint = ⟨List.ofFn point, by simp [point]⟩ := by
    apply Subtype.ext
    change List.ofFn (fun j : Fin 6 => point (Fin.castAdd t j)) ++
      List.ofFn (fun j => point (Fin.natAdd 6 j)) = _
    rw [← List.ofFn_fin_append, Fin.append_castAdd_natAdd]
  have values : result.2.2.1 = (IndexedOuter.part i tau).values d point := reported.1
  change (result.2.2.1 0, result.2.2.1 1, result.2.2.1 2) =
    (ResumeCycles.routing i).factorTriple input.outerPoint d.2
  rw [fixed, values]
  let atPoint : Router.Slots.OuterPoint ⟨t⟩ := ⟨List.ofFn point, by simp [point]⟩
  exact congrArg (fun w : Fin 448 → Fin (2 ^ t) → F128 =>
    (Router.Slots.outerFactor atPoint (Tables.laneA w),
      Router.Slots.outerFactor atPoint (Tables.laneB Encoding.theta w),
      Router.Slots.outerFactor atPoint (Tables.laneC Encoding.theta w))) (projected i d)

/-- For every supported outer run without an M reservation, the verifier accepts
the claimed output, the datum is unchanged, and the actual forwarded report
satisfies the slot input language on the original sheets.
`crates/binary-jolt-verifier/src/verifier/outer.rs::verify_batch`,
`crates/binary-jolt-verifier/src/stages/router/slots/verify.rs::from_upstream_with_routes` -/
theorem run_support (off : s.placement.integer = none) (i : Instance s) (d : (Bundle s).Data)
    (lanes : ∀ row cycle,
      Tables.laneResidual Encoding.theta (IndexedOuter.witness i d) row cycle = 0) :
    ∀ mid ∈ support ((IndexedOuter.run off i).jointRunAux () d true),
      mid.2.2 = some mid.2.1.1 ∧ mid.2.1.1.2 = d ∧
      (OuterBind.forward i ((IndexedOuter.run off i).eval d mid.1).2.1, d.2) ∈
        Router.Slots.inputLanguage (ResumeCycles.routing i) := by
  intro mid hm
  obtain ⟨accepted, reported⟩ := batch_support (B := Bundle s) (IndexedOuter.witness i)
    (IndexedOuter.time i) d lanes mid hm
  have claim : mid.2.1.1 = ((IndexedOuter.run off i).eval d mid.1).2 :=
    Choreo.jointRunAux_claim_eq_evalClaim (IndexedOuter.run off i) () d true mid hm
  obtain ⟨_, kept, forwarded⟩ := OuterBind.handoff off i d mid.1
  refine ⟨accepted, (congrArg Prod.snd claim).trans kept, ?_⟩
  rw [forwarded]
  exact slot_input i d (IndexedOuter.readerTranscript i mid.1).1 _ reported

end BinaryJoltQed.Piop.Composition.Epoch1.OuterSupport
