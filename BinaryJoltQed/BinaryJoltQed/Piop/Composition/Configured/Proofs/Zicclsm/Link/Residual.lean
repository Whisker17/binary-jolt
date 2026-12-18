import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Link.Run

/-!
# Checking a joint polynomial independently of the router claims

When the record table has no decoding, the router counts need not describe any
list of records. This proof follows only the polynomial restriction through the
link draw and the quintic rounds. The reduction at the end uses the actual
transcript point and makes no assumption on any prover opening.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Configured.LinkProof

open Interactive Interaction Router.Cycles Router.Cycles.Core Sumcheck OracleComp
open Verifier.Transcript MvPolynomial
open scoped ENNReal NNReal
open private members blocks combine rounds report from
  BinaryJoltQed.Piop.Router.Cycles.Proofs.ConfiguredCore
open private links_at_point from BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Link.Run

variable {admitted : Verifier.Admitted} {B : OracleBundle} {Stmt : Type}

section Core

variable (batch : MemberBatch admitted B Stmt) (lead : Fin batch.count) (input : Stmt)
  (p : MvPolynomial (Fin admitted.logT) F128) (degree : ∀ i, p.degreeOf i ≤ 2)

private def vanish (k : ℕ) :
    Set ((F128 × (members batch input).Stmt k) × ((members batch input).Oracle k).Data) :=
  {q | Residual.Vanishes p (q.1.2.2 lead).val k}

include degree in
private theorem vanish_loop (n : ℕ) :
    (Choreo.oracleVerifier ((members batch input).sumcheckWith ![0, 1] quinticCodec n)).rbrSoundnessUsing
      (vanish batch lead input p n) (vanish batch lead input p 0)
      ⟨Choreo.uniformDraw (quinticCodec.sumcheckProtocolSpec n)⟩ (quinticCodec.sumcheckRbrError n) := by
  refine Choreo.rbrSoundness_repeatDown (T := fun k => F128 × (members batch input).Stmt k)
    (B := (members batch input).Oracle) (W := fun _ => Unit)
    (p := fun _ => quinticCodec.roundProtocolSpec) n
    (fun k => (members batch input).roundWith ![0, 1] quinticCodec k)
    ((members batch input).sumcheckWith ![0, 1] quinticCodec 0)
    (vanish batch lead input p) _ ?_ ?_
  · intro k
    refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _
      fun ⟨⟨s, stmt⟩, tables⟩ bad => .messageKeep fun msg => ?_
    refine .oracleChallenge (fun r => Residual.Vanishes p ((stmt.2 lead).val ++ [r]) k)
      (fun _ => Residual.step p degree _ _ bad) fun r => .done fun h accepted => h ?_
    rw [Choreo.oracleVerifier_validAcceptance_iff] at accepted
    exact accepted.2
  · refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨q, o⟩ h =>
      .done fun _ acc => h ?_
    erw [Choreo.oracleVerifier_validAcceptance_iff] at acc
    exact acc.2

private def beforeRounds :
    Set ((F128 × (members batch input).Stmt admitted.logT) × B.Data) :=
  {q | (q.1, fun _ => q.2) ∈ vanish batch lead input p admitted.logT}

include degree in
private theorem before_sound :
    (Choreo.oracleVerifier (combine batch input)).rbrSoundnessUsing
      {_q | p = 0} (beforeRounds batch lead input p)
      ⟨Choreo.uniformDraw (Batching.combineClaimsProtocolSpec (Fin batch.count → F128))⟩
      (fun _ => (Fintype.card F128 : ℝ≥0∞)⁻¹) := by
  refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨u, w⟩ bad =>
    .oracleChallenge (fun _ => False) (fun _ => ?_) fun β => .done fun _ acc => bad ?_
  · exact (prEvent_eq_zero_of_forall_not _ _ fun _ h => h).trans_le bot_le
  · erw [Choreo.oracleVerifier_validAcceptance_iff] at acc
    exact Residual.initial p degree acc.2

include degree in
private theorem vanish_rounds :
    (Choreo.oracleVerifier (rounds batch input)).rbrSoundnessUsing
      (beforeRounds batch lead input p) (vanish batch lead input p 0)
      ⟨Choreo.uniformDraw (quinticCodec.sumcheckProtocolSpec admitted.logT)⟩
      (quinticCodec.sumcheckRbrError admitted.logT) := by
  apply sound_of_pointwise
  rintro ⟨q, w⟩ failed
  refine soundAt_of_verifier (vanish_loop batch lead input p degree admitted.logT)
    (q, fun _ => w) failed ?_
  intro tr acc
  erw [Choreo.oracleVerifier_validAcceptance_iff] at acc ⊢
  unfold rounds Choreo.withInputOracles at acc
  erw [Choreo.eval_mapBundle] at acc
  exact acc

private theorem vanish_report (out : Set (batch.Out × B.Data))
    (finish : ∀ point opening data, (batch.output input point opening, data) ∈ out →
      eval point p = 0) :
    (Choreo.oracleVerifier (report batch lead input)).rbrSoundnessUsing
      (vanish batch lead input p 0) out
      ⟨Choreo.uniformDraw (OracleProtocolSpec.message batch.Opening fun _ => OracleProtocolSpec.done)⟩
      (fun _ => 0) := by
  refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _
    fun ⟨⟨s, stmt⟩, tables⟩ failed => .messageKeep fun opening => .done fun _ acc =>
      failed fun y => ?_
  erw [Choreo.oracleVerifier_validAcceptance_iff] at acc
  change eval (Spartan.columnPoint (stmt.2 lead).val y) p = 0
  erw [show y = Fin.elim0 from Subsingleton.elim _ _, columnPoint_fixed (stmt.2 lead)]
  exact finish _ opening (tables lead) acc.2

private theorem vanish_core (poly : Stmt → MvPolynomial (Fin admitted.logT) F128)
    (bound : ∀ i j, (poly i).degreeOf j ≤ 2)
    (out : Set (batch.Out × B.Data))
    (finish : ∀ i point opening data, (batch.output i point opening, data) ∈ out →
      eval point (poly i) = 0) :
    (Choreo.oracleVerifier (configuredCore admitted batch lead)).rbrSoundnessUsing
      {q | poly q.1 = 0} out
      ⟨Choreo.uniformDraw (configuredCoreSpec admitted.logT batch.count batch.Opening)⟩
      (configuredCoreRoundError admitted.logT batch.count batch.Opening) := by
  apply sound_of_pointwise
  rintro ⟨statement, w⟩ failed
  have tail := Choreo.rbrSoundnessUsing_bind (rounds batch statement) (report batch lead statement)
    (vanish_rounds batch lead statement _ (bound statement))
    (vanish_report batch lead statement _ out (finish statement))
  have full := Choreo.rbrSoundnessUsing_bind (combine batch statement)
    (fun q => (rounds batch statement q).bind (report batch lead statement))
    (before_sound batch lead statement _ (bound statement)) tail
  unfold configuredCoreSpec
  simp only [Choreo.uniformDraw_append]
  refine soundAt_of_verifier full ((), w) failed ?_
  intro tr acc
  rw [Choreo.oracleVerifier_validAcceptance_iff] at acc ⊢
  rw [blocks] at acc
  exact acc

end Core


variable {phase : Option LinkPhase} {oracles : ConfiguredOracles admitted}

private theorem joint_check (batch : NativeConfiguration admitted oracles Unit phase)
    (contract : batch.OutputContract)
    (loss : ℕ)
    (p : ConfiguredResidual phase admitted.logT)
    (degree : ∀ j, p.degreeOf (.inr j) ≤ 2)
    (budget : (∑ j, p.degreeOf (.inl j)) ≤ loss) :
    (Choreo.oracleVerifier (configuredProtocol admitted phase batch none)).rbrSoundnessUsing
      {_q | p = 0} {q | eval (Sum.elim (batch.batch.outputLinks q.1).draws
        (batch.batch.outputCyclePoint q.1)) p = 0}
      ⟨Choreo.uniformDraw (configuredProtocolSpec admitted.logT phase batch.batch.count
        batch.batch.Opening)⟩
      (configuredRoundError admitted.logT (Ledger.nodeError loss) phase batch.batch.count
        batch.batch.Opening) := by
  let out : Set (batch.batch.Out × oracles.bundle.Data) :=
    {q | eval (Sum.elim (batch.batch.outputLinks q.1).draws (batch.batch.outputCyclePoint q.1)) p = 0}
  have core := vanish_core batch.batch.toMemberBatch (batch.batch.firstRouter admitted none)
    (fun i => restrictLinks p i.links) (fun i j =>
      (Residual.degree_restrict _ _ j).trans (degree j)) out (by
      intro i point opening d valid
      obtain ⟨_,cycle,links⟩ := contract i point opening
      rw [links_at_point]
      change eval (Sum.elim (batch.batch.outputLinks (batch.batch.output i point opening)).draws
        (batch.batch.outputCyclePoint (batch.batch.output i point opening))) p = 0 at valid
      rw [cycle, links] at valid
      exact valid)
  cases phase with
  | none =>
    apply sound_of_pointwise
    rintro ⟨s, d⟩ bad
    exact soundAt_of_verifier core (s,d) (fun vanish => bad (Residual.empty_restrict p vanish))
      (fun _ a => a)
  | some phase =>
    have link : (Choreo.oracleVerifier (Router.Cycles.linkPhase admitted phase batch)).rbrSoundnessUsing
        {_q | p = 0} {q | restrictLinks p q.1.links = 0}
        ⟨Choreo.uniformDraw (linkPhaseSpec phase)⟩ (fun _ => Ledger.nodeError loss) := by
      refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨s,d⟩ bad =>
        .oracleChallenge (fun r => Residual.restrict p r = 0) (fun _ => ?_) fun r =>
          .messageKeep fun targets => .done fun h accepted => h ?_
      · change Pr{let r ← $ᵗ (Fin phase.draws → F128)}[Residual.restrict p r = 0] ≤ _
        exact (Residual.prob_restrict p bad).trans
          (ENNReal.div_le_div_right (Nat.cast_le.mpr budget) _)
      · erw [Choreo.oracleVerifier_validAcceptance_iff] at accepted
        exact accepted.2
    have full := Choreo.rbrSoundnessUsing_bind (Router.Cycles.linkPhase admitted phase batch)
      (configuredCore admitted batch.batch.toMemberBatch (batch.batch.firstRouter admitted none))
      link core
    erw [Choreo.uniformDraw_append (linkPhaseSpec phase) (fun _ =>
      configuredCoreSpec admitted.logT batch.batch.count batch.batch.Opening)]
    exact full

open Reduce.Ports

/-- The cycle verifier alone restricts the joint polynomial. No agreement of
the terminal equations or the opened values is needed. -/
theorem cycle_restrict {shape : Spec.Shape} {g : PortGeometry}
    (batch : NativeConfiguration admitted oracles Unit (Composition.linkPhase g))
    (contract : batch.OutputContract)
    (ht : admitted.logT = shape.logT) (hg : g = headerPorts shape)
    (data : oracles.bundle.Data)
    (poly : ConfiguredResidual (Composition.linkPhase g) admitted.logT)
    (degree : ∀ j, poly.degreeOf (.inr j) ≤ 2)
    (budget : (∑ j, poly.degreeOf (.inl j)) ≤ straddleLinkLoss g)
    (rest : batch.batch.Out → Batches oracles.bundle)
    (tail : ∀ linked point opening, (rest (batch.batch.output linked point opening)).Proves shape data
      (eval (Sum.elim linked.links.draws point) poly = 0)) :
    (Batches.applyBatch (configuredProtocol admitted (Composition.linkPhase g) batch none) ()
      (PhaseMap.hosted .routerCycles (1 + (Composition.linkPhase g).isSome.toNat)) rest).Proves
        shape data (poly = 0) := by
  apply Batches.proves_apply (joint_check batch contract _ poly degree budget)
    (fun n => (congrFun (cycle_charge shape _ _ _ _ ht hg) n).le)
  intro tr
  obtain ⟨linked, point, opening, eq⟩ := cycle_output batch data tr
  rw [eq]
  obtain ⟨_, cycle, links⟩ := contract linked point opening
  change (rest _).Proves shape data (eval (Sum.elim
    (batch.batch.outputLinks (batch.batch.output linked point opening)).draws
    (batch.batch.outputCyclePoint (batch.batch.output linked point opening))) poly = 0)
  rw [cycle, links]
  exact tail linked point opening

end BinaryJoltQed.Piop.Composition.Configured.LinkProof
