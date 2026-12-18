import BinaryJoltQed.Piop.Hosted.Proofs.Statements
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.Configured
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.Record
import Mathlib.Data.List.GetD
import ArkLib.ProofSystem.Batching.Generator
import ArkLib.Interactive.Choreo.Completeness
import ArkLib.Interactive.Choreo.Knowledge
import VCVio.OracleComp.Constructions.SampleableType.SchwartzZippel

/-!
# Proofs of the statements about the BitZ bridge

This file proves the statements of `Piop/Integer/Bridge/Statements.lean`.

## Main statements

* `coverage_complete`: `CoverageComplete`.
* `coverage_round_by_round_sound`: `CoverageRoundByRoundSound`.
* `coverage_knowledge_sound`: `CoverageKnowledgeSound`.
* `emptyCoverage_complete`: `EmptyCoverageComplete`.
* `emptyCoverage_round_by_round_sound`: `EmptyCoverageRoundByRoundSound`.
* `gather_claim_identity`: `GatherClaimIdentity`.
* `gather_summands_bounded`: `GatherSummandsBounded`.
* `slotsPrefix_input_of_coverage`: `SlotsPrefixInputOfCoverage`.
* `slotsPrefix_complete`: `SlotsPrefixComplete`.
* `slotsPrefix_round_by_round_sound`: `SlotsPrefixRoundByRoundSound`.
* `slotsPrefix_knowledge_sound`: `SlotsPrefixKnowledgeSound`.
* `prefix_residual_is_pending`: `PrefixResidualIsPending`.
* `noGather_prefix_rejects`: `NoGatherPrefixRejects`.
* `cycleGather_terms_agree`: `CycleGatherTermsAgree`.
* `cycleHost_input_of_pending`: `CycleHostInputOfPending`.
* `cycleGather_ends_at_native_point`: `CycleGatherEndsAtNativePoint`.
* `cycleHost_complete`: `CycleHostComplete`.
* `cycleHost_round_by_round_sound`: `CycleHostRoundByRoundSound`.
* `cycleHost_knowledge_sound`: `CycleHostKnowledgeSound`.
* `record_input_of_trace`: `RecordInputOfTrace`.
* `prepareRecords_complete`: `PrepareRecordsComplete`.
* `prepareRecords_round_by_round_sound`: `PrepareRecordsRoundByRoundSound`.
* `prepareRecords_knowledge_sound`: `PrepareRecordsKnowledgeSound`.
* `emptyRecordPreparation_complete`: `EmptyRecordPreparationComplete`.
* `emptyRecordPreparation_round_by_round_sound`: `EmptyRecordPreparationRoundByRoundSound`.
* `record_summand_bounded`: `RecordSummandBounded`.
* `recordMember_terms_agree`: `RecordMemberTermsAgree`.
* `recordHost_input_of_preparation`: `RecordHostInputOfPreparation`.
* `zeroRound_recordMember_scaled_by_every_round`: `ZeroRoundRecordMemberScaledByEveryRound`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.Bridge

open Interactive Interaction OracleComp Verifier.Transcript Piop.Hosted
open scoped ENNReal ProbabilityTheory

/-! ### Coverage registration -/

section Coverage

open CoreDefinitions ProbabilityTheory

variable {O : OracleBundle} (view : BridgeView O) (data : O.Data)
  (values : Fin view.registration.endpointCount → F128) (point : Fin view.logRecords → F128)

/-- The advice check compares the live indicator with the virtual advice bit. -/
private def adviceError (i : Fin (2 ^ view.logRecords)) : F128 :=
  if i.val < view.live then
    1 - view.virtualSource view.registration.adviceSource data i ⟨0, Nat.two_pow_pos _⟩
  else 0

/-- The immediate check compares the class code with the packed virtual word. -/
private def immediateError (i : Fin (2 ^ view.logRecords)) : F128 :=
  if i.val < view.live then
    rawField (view.registration.recordCode i) -
      ∑ bit, bitPacking bit * view.virtualSource view.registration.immSource data i bit
  else 0

/-- The discrepancy of a registered claim includes its actual source and weight. -/
private def registrationError (claim : Fin (view.registration.endpointCount + 2)) : F128 :=
  registeredValue view.registration view.live point values claim -
    virtualClaim (registeredWeight view.registration view.live point claim)
      (view.virtualSource (registeredSource view.registration claim) data)

/-- Both discrepancy tables vanish exactly when every live record passes membership. -/
private lemma membership_iff_errors_zero :
    MembershipHolds view data ↔ adviceError view data = 0 ∧ immediateError view data = 0 := by
  constructor
  · intro h
    constructor <;> funext i <;> by_cases hi : i.val < view.live
    · simp only [adviceError, ite_eq_left hi, (h i hi).1, sub_self, Pi.zero_apply]
    · simp [adviceError, hi]
    · simp [immediateError, hi, (h i hi).2]
    · simp [immediateError, hi]
  · rintro ⟨ha, hi⟩ i h
    have a := congrFun ha i
    have b := congrFun hi i
    simp only [adviceError, immediateError, ite_eq_left h, Pi.zero_apply, sub_eq_zero] at a b
    exact ⟨a.symm, b.symm⟩

/-- The advice weight selects just bit zero of each live record. -/
private lemma advice_registration_error :
    registrationError view data values point (Fin.natAdd view.registration.endpointCount 0) =
      multilinearAt point (adviceError view data) := by
  simp only [registrationError, registeredValue, registeredWeight, registeredSource,
    Fin.append_right, Matrix.cons_val_zero, adviceMembershipValue, liveMass_eq_sum point view.live_le,
    virtualClaim, multilinearAt, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  by_cases hi : i.val < view.live
  · rw [Fintype.sum_eq_single (⟨0, Nat.two_pow_pos _⟩ : Fin (2 ^ wordBits))]
    · simp [adviceMembershipWeight, adviceError, hi, mul_sub]
    · intro bit hbit
      have hne : bit.val ≠ 0 := fun h => hbit (Fin.ext h)
      simp [adviceMembershipWeight, hne]
  · simp [adviceMembershipWeight, adviceError, hi]

/-- The immediate weight packs each live word before combining the records. -/
private lemma immediate_registration_error :
    registrationError view data values point (Fin.natAdd view.registration.endpointCount 1) =
      multilinearAt point (immediateError view data) := by
  simp only [registrationError, registeredValue, registeredWeight, registeredSource,
    Fin.append_right, Matrix.cons_val_one, Matrix.cons_val_zero, immMembershipValue, virtualClaim, multilinearAt,
    ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  by_cases hi : i.val < view.live <;>
    simp [immMembershipWeight, immediateError, hi, mul_sub, Finset.mul_sum, mul_assoc]

/-- Endpoint discrepancies do not depend on the point. -/
private lemma endpoint_registration_error (e : Fin view.registration.endpointCount) :
    registrationError view data values point (Fin.castAdd 2 e) =
      values e - virtualClaim (view.registration.endpointWeight e)
        (view.virtualSource (view.registration.endpointSource e) data) := by
  simp only [registrationError, registeredValue, registeredWeight, registeredSource, Fin.append_left]

/-- A true input has zero discrepancy in every claim at every membership point. -/
private lemma registration_error_zero (h : (values, data) ∈ coverageInputLanguage view) :
    registrationError view data values point = 0 := by
  obtain ⟨ha, hi⟩ := (membership_iff_errors_zero view data).mp h.2
  funext claim
  refine Fin.addCases (fun e => ?_) (fun index => ?_) claim
  · rw [endpoint_registration_error]
    exact sub_eq_zero.mpr (h.1 e)
  · fin_cases index
    · refine (advice_registration_error view data values point).trans ?_
      rw [ha]
      simp [multilinearAt]
    · refine (immediate_registration_error view data values point).trans ?_
      rw [hi]
      simp [multilinearAt]

/-- A gather has the linear combination of discrepancies from the claims of its source. -/
private lemma gather_error (coefficients : Fin (view.registration.endpointCount + 2) → F128)
    (source : Fin view.sourceCount) :
    gatherValue view.registration view.live point coefficients values source -
      virtualClaim (gatherWeight view.registration view.live point coefficients source)
        (view.virtualSource source data) =
    coefficients ⬝ᵥ (fun claim => if registeredSource view.registration claim = source then
      registrationError view data values point claim else 0) := by
  unfold gatherValue virtualClaim gatherWeight dotProduct
  simp only [Finset.sum_mul]
  conv_lhs =>
    rhs
    arg 2
    ext i
    rw [Finset.sum_comm]
  conv_lhs => rhs; rw [Finset.sum_comm]
  rw [← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun claim _ => ?_
  by_cases h : registeredSource view.registration claim = source
  · simp [registrationError, h, virtualClaim, mul_sub, Finset.mul_sum, mul_assoc]
  · simp [h]

/-- Coverage accepts every honest run and preserves all true claims. -/
theorem coverage_complete : CoverageComplete := by
  intro O view oracle
  refine Choreo.PerfectlyComplete.completeness ?_ oracle
  rintro ⟨values, data⟩ w h obs hobs
  simp only [Choreo.jointRun, coverageProtocol, Choreo.withInputOracles,
    Choreo.jointRunAux_challenge, Choreo.jointRunAux_finish, pure_bind, simulateQ_pure,
    Choreo.support_simulateQ_liftChalChallenge, support_bind, support_pure, Set.mem_iUnion,
    Set.mem_singleton_iff, exists_prop, Choreo.VerifierComp.eval_monadPure] at hobs
  obtain ⟨point, -, _, ⟨coefficients, -, rfl⟩, rfl⟩ := hobs
  refine ⟨rfl, ?_⟩
  intro source
  refine sub_eq_zero.mp ((gather_error view data values point coefficients source).trans ?_)
  rw [registration_error_zero view data values point h]
  simp

/-- The eq-generator bound controls the probability of a zero at a uniform point. -/
private lemma prob_error_zero_le {n : ℕ} (t : Fin (2 ^ n) → F128) (ht : t ≠ 0) :
    Pr{let p ← $ᵗ (Fin n → F128)}[multilinearAt p t = 0] ≤
      (n : ℝ≥0∞) / Fintype.card F128 := by
  have h : t ∘ finFunctionFinEquiv ≠ 0 := by
    intro hzero
    apply ht
    funext i
    simpa using congrFun hzero (finFunctionFinEquiv.symm i)
  simp_rw [← eval_tableExtension, tableExtension_eq_MLE, ← dotProduct_eqGenerator]
  exact prob_dotProduct_eqGenerator_eq_zero_le _ h

/-- A false input leaves a false registered claim except with the membership-point error. -/
private lemma membership_error_bound (hfalse : (values, data) ∉ coverageInputLanguage view) :
    Pr{let p ← $ᵗ (Fin view.logRecords → F128)}[registrationError view data values p = 0] ≤
      (view.logRecords : ℝ≥0∞) / Fintype.card F128 := by
  by_cases ha : adviceError view data = 0
  · by_cases hi : immediateError view data = 0
    · refine (prEvent_mono _ _ (fun _ => False) ?_).trans (by simp)
      intro p hzero
      refine hfalse ⟨fun e => ?_, (membership_iff_errors_zero view data).mpr ⟨ha, hi⟩⟩
      apply sub_eq_zero.mp
      rw [← endpoint_registration_error view data values p e, hzero]
      rfl
    · refine (prEvent_mono _ _ _ ?_).trans (prob_error_zero_le _ hi)
      intro p hzero
      rw [← immediate_registration_error view data values p, hzero]
      rfl
  · refine (prEvent_mono _ _ _ ?_).trans (prob_error_zero_le _ ha)
    intro p hzero
    rw [← advice_registration_error view data values p, hzero]
    rfl

/-- A false claim makes the error vector of its own source nonzero. -/
private lemma gather_error_bound (hfalse : registrationError view data values point ≠ 0) :
    Pr{let c ← $ᵗ (Fin (view.registration.endpointCount + 2) → F128)}[
      (⟨point, c, gatherValue view.registration view.live point c values⟩, data) ∈
        coverageOutputLanguage view] ≤ (Fintype.card F128 : ℝ≥0∞)⁻¹ := by
  obtain ⟨claim, hclaim⟩ := Function.ne_iff.mp hfalse
  let source := registeredSource view.registration claim
  let errors := fun e => if registeredSource view.registration e = source then
    registrationError view data values point e else 0
  have hne : errors ≠ 0 := by
    intro h
    exact hclaim (by simpa only [errors, source, ite_true] using congrFun h claim)
  have hprob := prob_dotProduct_independentGenerator_eq_zero errors hne
  rw [one_div] at hprob
  refine (prEvent_mono _ _ _ ?_).trans hprob.le
  intro c h
  change c ⬝ᵥ errors = 0
  rw [← gather_error view data values point c source]
  exact sub_eq_zero.mpr (h source)

/-- The two challenge nodes test membership and the per-source combinations in order. -/
theorem coverage_round_by_round_sound : CoverageRoundByRoundSound := by
  intro O view
  refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨values, data⟩ hfalse => ?_
  refine .oracleChallenge (fun p => registrationError view data values p = 0)
    (fun _ => membership_error_bound view data values hfalse) fun p => ?_
  refine .oracleChallenge (C := Fin (view.registration.endpointCount + 2) → F128)
    (rest := OracleProtocolSpec.done) _ (gather_error_bound view data values p) fun c => ?_
  refine .done fun hbad hacc => hbad ?_
  exact ((Choreo.oracleVerifier_validAcceptance_iff (coverageProtocol view)
    values data _ _).mp hacc).2

/-- All claim data are public or supplied as oracles, so the witness is empty. -/
theorem coverage_knowledge_sound : CoverageKnowledgeSound := by
  intro O view
  exact Choreo.rbrKnowledgeSoundnessUsing_of_rbrSoundnessUsing (coverage_round_by_round_sound view)

/-- Empty registration has no challenges and the endpoint check succeeds. -/
theorem emptyCoverage_complete : EmptyCoverageComplete := by
  intro O oracle
  refine Choreo.PerfectlyComplete.completeness ?_ oracle
  rintro ⟨values, data⟩ w _ obs hobs
  simp only [Choreo.jointRun, emptyCoverageProtocol, Choreo.withInputOracles,
    Choreo.jointRunAux_finish, support_pure, Set.mem_singleton_iff] at hobs
  subst obs
  exact ⟨rfl, trivial⟩

/-- Without a table the sole verifier check rules out every nonempty endpoint list. -/
theorem emptyCoverage_round_by_round_sound : EmptyCoverageRoundByRoundSound := by
  intro O endpointCount
  refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨values, data⟩ hfalse => ?_
  refine .done fun _ hacc => hfalse ?_
  rw [Choreo.oracleVerifier_validAcceptance_iff] at hacc
  exact of_decide_eq_true (hacc.1 _ List.mem_cons_self)

end Coverage

/-! ### Gather claims and cycle openings -/

section Gather

open Protocol

variable {O : OracleBundle}

/-- A failing continuation causes the whole script to fail, whatever the prefix returns. -/
private theorem rejects_bind {mid out : OracleBundle} {P Q R M S : Type}
    {p q : OracleProtocolSpec}
    (first : Choreo .oracle (.base O) mid P Q M p)
    (rest : M → Choreo .oracle (.base mid) out Q R S q)
    (data : O.Data) (tr : OracleTranscript (PFunctor.FreeM.append p (fun _ => q)))
    (h : ∀ m d t, ((rest m).eval d t).1.all Choreo.VerifierCheck.holds = false) :
    ((first.bind rest).eval data tr).1.all Choreo.VerifierCheck.holds = false := by
  rw [← Generic.Transcript.append_split p (fun _ => q) tr, Choreo.eval_bind]
  simp only [List.all_append, h, Bool.and_false]

/-- The prefix shape check rejects an exit before the first round. -/
theorem noGather_prefix_rejects : NoGatherPrefixRejects := by
  intro O shape native claims data transcript
  unfold prefixProtocol
  apply rejects_bind
  intro _ _ _
  apply rejects_bind
  rintro ⟨_, _, _⟩ _ ⟨_, tail⟩
  dsimp only [Choreo.withInputOracles]
  rw [Choreo.eval]
  apply rejects_bind
  rintro ⟨_, _, _⟩ _ ⟨_, _⟩
  rfl

/-- Windows with the same number of rounds use the same suffix. -/
theorem cycleGather_ends_at_native_point : CycleGatherEndsAtNativePoint := by
  intro O shape view readCount hRounds point coordinate
  simp only [tailPoint, hRounds, Fin.val_cast]

/-- The pointer-weighted sum over cycles is the pullback to live records. -/
theorem gather_claim_identity : GatherClaimIdentity := by
  intro O view weights source data hVirtual hLive
  rw [cubeSum_eq_sum, virtualClaim, Finset.sum_comm (f := fun record bit =>
    weights source record bit * view.virtualSource source data record bit)]
  refine Finset.sum_congr rfl fun bit _ => ?_
  simp only [prefixGatherSummand, map_sum, map_mul, eval_tableExtension_vertex,
    pushedWeightTable, Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun record _ => ?_
  by_cases h : record.val < view.live
  · simp only [h, ite_true, hVirtual source record bit h, Finset.mul_sum, mul_assoc]
  · simp only [h, ite_false, hLive record bit (le_of_not_gt h), zero_mul, Finset.sum_const_zero]

/-- Both gathers multiply two multilinear extensions and sum the products. -/
theorem gather_summands_bounded : GatherSummandsBounded := by
  intro O view weights data
  constructor
  · intro source coordinate
    unfold prefixGatherSummand
    refine (MvPolynomial.degreeOf_sum_le _ _ _).trans (Finset.sup_le fun cycle _ => ?_)
    exact (MvPolynomial.degreeOf_mul_le _ _ _).trans
      (Nat.add_le_add (degreeOf_tableExtension _ _) (degreeOf_tableExtension _ _))
  · intro pending coordinate
    unfold cycleGatherSummand
    refine (MvPolynomial.degreeOf_sum_le _ _ _).trans (Finset.sup_le fun source _ => ?_)
    refine (MvPolynomial.degreeOf_mul_le _ _ _).trans
      (Nat.add_le_add ?_ (degreeOf_tableExtension _ _))
    refine (MvPolynomial.degreeOf_mul_le _ _ _).trans ?_
    rw [MvPolynomial.degreeOf_C, zero_add]
    exact degreeOf_tableExtension _ _

/-- A shape-independent observation of a gather ignores its transport along the replicated list. -/
private theorem observe_gather {α : Type} (view : BridgeView O)
    (weights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
    (member : Fin (gatherShapes view.sourceCount).length)
    (observe : ∀ {s}, HostedMember O s → α) :
    observe (gatherMembers view weights member) =
      observe (prefixGatherMember view weights (Fin.cast (by simp [gatherShapes]) member)) := by
  have hShape : (gatherShapes view.sourceCount).get member = prefixGatherShape := by
    unfold gatherShapes at member ⊢
    change (List.replicate view.sourceCount prefixGatherShape)[member.val]'member.isLt = _
    simp
  have hTransport : ∀ (s : MemberShape) (h : s = prefixGatherShape)
      (m : HostedMember O prefixGatherShape),
      observe (show HostedMember O s by rw [h]; exact m) = observe m := by
    intro s h m
    subst s
    rfl
  exact hTransport _ hShape
    (prefixGatherMember view weights (Fin.cast (by simp [gatherShapes]) member))

/-- A gather combines only weights that vanish outside the live prefix. -/
private theorem gather_on_live (view : BridgeView O)
    (point : Fin view.logRecords → F128)
    (coefficients : Fin (view.registration.endpointCount + 2) → F128)
    (hWeights : ∀ e, WeightsOnLive view.live (view.registration.endpointWeight e))
    (source : Fin view.sourceCount) :
    WeightsOnLive view.live
      (gatherWeight view.registration view.live point coefficients source) := by
  intro record bit hPad
  refine Finset.sum_eq_zero fun claim _ => ?_
  have hZero : registeredWeight view.registration view.live point claim record bit = 0 := by
    refine Fin.addCases (fun e => ?_) (fun e => ?_) claim
    · simp only [registeredWeight, Fin.append_left, hWeights e record bit hPad]
    · fin_cases e <;> simp [registeredWeight, adviceMembershipWeight, immMembershipWeight,
        not_lt.mpr hPad]
  simp [hZero]

/-- True native claims and coverage values give both groups of prefix inputs. -/
theorem slotsPrefix_input_of_coverage : SlotsPrefixInputOfCoverage := by
  intro O shape native view output data claims hVirtual hLive hCoverage hNative
  let weights := gatherWeight view.registration view.live output.membershipPoint output.coefficients
  constructor
  · intro claim
    simpa only [slotsPrefixInput, Fin.append_left] using hNative claim
  · intro member
    let source := Fin.cast (show (gatherShapes view.sourceCount).length = view.sourceCount by
      simp [gatherShapes]) member
    have hSum := observe_gather view weights member (fun m => cubeSum (m.summand data))
    have hBound := (gather_summands_bounded view weights data).1 source
    simp only [slotsPrefixInput, Fin.append_right, Function.comp_apply]
    rw [hSum]
    change output.gatherValues source =
      cubeSum (boundedPolynomial 2 (prefixGatherSummand view weights source data))
    rw [boundedPolynomial, ite_eq_left hBound,
      gather_claim_identity view weights source data hVirtual
        (gather_on_live view _ _ hLive source)]
    exact hCoverage source

/-- At a fixed word-bit point the prefix evaluation sums the cycle gather over the cycle cube. -/
private theorem cycle_sum (view : BridgeView O)
    (weights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
    (pending : PendingCycleClaim view.sourceCount) (data : O.Data) :
    cubeSum (cycleGatherSummand view weights pending data) =
      ∑ source, pending.alphas source * MvPolynomial.eval pending.bitPoint
        (prefixGatherSummand view weights source data) := by
  rw [cubeSum_eq_sum]
  simp only [cycleGatherSummand, map_sum, map_mul, MvPolynomial.eval_C, eval_tableExtension_vertex]
  simp only [map_sum, map_mul, prefixGatherSummand, eval_tableExtension, Finset.mul_sum, mul_assoc]
  rw [Finset.sum_comm]
  rfl

/-- The output residual is the pending claim after reindexing the replicated gather members. -/
theorem prefix_residual_is_pending : PrefixResidualIsPending := by
  intro O shape native view weights output data _ hOutput
  change output.2.2.2.2 = cubeSum (cycleGatherSummand view weights
    (pendingOfPrefix shape view.sourceCount output) data)
  rw [hOutput.1.2, cycle_sum]
  let e := finCongr (show (gatherShapes view.sourceCount).length = view.sourceCount by
    simp [gatherShapes])
  refine Fintype.sum_equiv e _ _ fun member => ?_
  have hPoly := observe_gather view weights member (fun m => prefixMemberPolynomial wordBits m data)
  rw [hPoly]
  have hBound := (gather_summands_bounded view weights data).1 (e member)
  have hMember : prefixMemberPolynomial wordBits (prefixGatherMember view weights (e member)) data =
      prefixGatherSummand view weights (e member) data := by
    rw [prefixMemberPolynomial,
      dite_eq_left (show prefixGatherShape.windowLength = wordBits from rfl)]
    change MvPolynomial.rename id
      (boundedPolynomial 2 (prefixGatherSummand view weights (e member) data)) = _
    rw [MvPolynomial.rename_id_apply, boundedPolynomial, ite_eq_left hBound]
  erw [hMember]
  rfl

/-- The cycle gather cap leaves a true residual unchanged. -/
theorem cycleHost_input_of_pending : CycleHostInputOfPending := by
  intro O shape native view weights pending readCount reads data claims hPending hNative
  change (Fin.append claims ![pending.residual], data) ∈
    hostInputLanguage native (singleMember (cycleGatherMember view weights pending reads))
  constructor
  · intro claim
    simpa only [List.length_cons, List.length_nil, Fin.append_left] using hNative claim
  · intro member
    have hMember : member = (0 : Fin 1) := Fin.eq_zero member
    subst member
    refine (Fin.append_right claims ![pending.residual] 0).trans ?_
    change pending.residual =
      cubeSum (boundedPolynomial 2 (cycleGatherSummand view weights pending data))
    rw [boundedPolynomial, ite_eq_left ((gather_summands_bounded view weights data).2 pending)]
    exact hPending

/-- The member's native point and read offsets give the correct source in every summand. -/
theorem cycleGather_terms_agree : CycleGatherTermsAgree := by
  intro O view weights pending readCount reads shape native hInterface member _ data point
  obtain ⟨hPlan, hRounds, hValues⟩ := hInterface
  have hMember : member = (0 : Fin 1) := Fin.eq_zero member
  subst member
  let r := tailPoint view.logT point
  let values := List.ofFn (native.values data (tailPoint shape.rounds point))
  have hNative : NativeValuesAgree view data pending.bitPoint r values := by
    have hPoint : r = tailPoint shape.rounds point ∘ Fin.cast hRounds.symm :=
      funext (cycleGather_ends_at_native_point shape view readCount hRounds point)
    rw [hPoint]
    exact hValues _ _
  let read := readValue view data pending.bitPoint r
  let readValues := List.ofFn fun i => read (reads i)
  have hSource (s : Fin view.sourceCount) :
      (view.registration.source s).nativeClaim
        (GatherSources.ofExpanded view.straddleLoad view.straddleStore values)
        (fun k => readValues.getD (readStart view s + k) 0) pending.bitPoint =
      multilinearAt r (atBitPoint pending.bitPoint (view.sourceTable s data)) :=
    AdapterProofs.eval_source view data _ _ _ hNative _ _
      (AdapterProofs.read_at_offset view reads hPlan s read)
  let outputs := (cycleGatherMember view weights pending reads).outputs data r
  change (∑ source : Fin view.sourceCount,
    pending.alphas source * outputs (Fin.castAdd readCount source) *
      (view.registration.source source).nativeClaim
        (GatherSources.ofExpanded view.straddleLoad view.straddleStore values)
        (fun k => (List.ofFn (fun i : Fin readCount =>
          outputs (Fin.natAdd view.sourceCount i))).getD (readStart view source + k) 0)
        pending.bitPoint) =
    MvPolynomial.eval r (boundedPolynomial 2 (cycleGatherSummand view weights pending data))
  rw [boundedPolynomial, ite_eq_left ((gather_summands_bounded view weights data).2 pending)]
  simp only [outputs, cycleGatherMember, Fin.append_left, Fin.append_right, cycleGatherSummand,
    map_sum, map_mul, MvPolynomial.eval_C, eval_tableExtension]
  refine Finset.sum_congr rfl fun source _ => ?_
  exact congrArg (_ * ·) (hSource source)

end Gather

/-! ### Security of the two hosted batches -/

/-- The gather prefix is perfectly complete. -/
theorem slotsPrefix_complete : SlotsPrefixComplete := by
  intro O shape native view weights positive hRounds hNative
  have hShape : PrefixShape shape (gatherShapes view.sourceCount) wordBits := by
    refine ⟨by simpa [gatherShapes] using positive, fun m hm => ?_, by decide, hRounds⟩
    rw [(List.mem_replicate.mp hm).2]
    rfl
  exact Hosted.prefix_complete native (gatherMembers view weights) wordBits hShape hNative

/-- Soundness for the residual and native values also covers outputs that satisfy
the additional honest exit equation. -/
private theorem restrict_output {spec : OracleProtocolSpec} {Input Output : Type}
    {before after : OracleBundle} (verifier : OracleVerifier spec Input Output before after)
    {language : Set (Input × before.Data)} {honest residual : Set (Output × after.Data)}
    {draw : QueryImpl (challengeSpec oracleRoles spec) ProbComp}
    {error : ChallengeNode oracleRoles spec → ℝ≥0∞}
    (included : honest ⊆ residual) (sound : verifier.rbrSoundnessUsing language residual draw error) :
    verifier.rbrSoundnessUsing language honest draw error := by
  rw [OracleVerifier.rbrSoundnessUsing_iff] at sound ⊢
  obtain ⟨state, bound⟩ := sound
  refine ⟨{
    toFun := state.toFun
    emptyTranscript := state.emptyTranscript
    proverMove := state.proverMove
    fullTranscript := ?_ }, bound⟩
  rintro path history input before ⟨output, accepted, valid⟩
  exact state.fullTranscript path history input before ⟨output, accepted, included valid⟩

/-- The gather prefix is round-by-round sound. -/
theorem slotsPrefix_round_by_round_sound : SlotsPrefixRoundByRoundSound := by
  intro O shape native view weights hNative
  refine restrict_output _ ?_ (Hosted.prefix_round_by_round_sound native
    (gatherMembers view weights) wordBits hNative)
  exact fun _ valid => valid.1

/-- The gather prefix is round-by-round knowledge sound. -/
theorem slotsPrefix_knowledge_sound : SlotsPrefixKnowledgeSound := by
  intro O shape native view weights hNative
  exact Choreo.rbrKnowledgeSoundnessUsing_of_rbrSoundnessUsing
    (slotsPrefix_round_by_round_sound native view weights hNative)

/-- `router.cycles` with the cycle gather is perfectly complete. -/
theorem cycleHost_complete : CycleHostComplete := by
  intro O shape native view weights pending readCount reads hNative hInterface
  have hMember := cycleGather_terms_agree view weights pending reads native hInterface
  exact host_complete native (singleMember (cycleGatherMember view weights pending reads))
    ⟨hNative, hMember⟩ (by simp [deferralCount, cycleGatherShape])

/-- `router.cycles` with the cycle gather is round-by-round sound. -/
theorem cycleHost_round_by_round_sound : CycleHostRoundByRoundSound := by
  intro O shape native view weights pending readCount reads hNative hInterface
  have hMember := cycleGather_terms_agree view weights pending reads native hInterface
  exact host_round_by_round_sound native (singleMember (cycleGatherMember view weights pending reads))
    ⟨hNative, hMember⟩

/-- `router.cycles` with the cycle gather is round-by-round knowledge sound. -/
theorem cycleHost_knowledge_sound : CycleHostKnowledgeSound := by
  intro O shape native view weights pending readCount reads hNative hInterface
  exact Choreo.rbrKnowledgeSoundnessUsing_of_rbrSoundnessUsing
    (cycleHost_round_by_round_sound native view weights pending reads hNative hInterface)

/-! ### Record preparation -/

/-- Sum over records first to separate each bit weight from its cycle indicator. -/
private lemma pushed_at_point {O : OracleBundle} (view : BridgeView O)
    (certificate : PointerCertificateView view) (data : O.Data)
    (weight : Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
    (bits : Fin wordBits → F128) (cycles : Fin view.logT → F128)
    (hLive : WeightsOnLive view.live weight) :
    multilinearAt cycles (atBitPoint bits (pushedWeightTable view weight data)) =
      ∑ i : Fin (2 ^ view.logRecords),
        weightAtBit weight bits i * digitProduct certificate data cycles i := by
  have hDigits := (pointer_residual_degrees view certificate data).1 cycles
  have hBit (t : Fin (2 ^ view.logT)) :
      atBitPoint bits (pushedWeightTable view weight data) t =
        ∑ i, weightAtBit weight bits i * view.pointerIndicator data i t := by
    simp only [atBitPoint, pushedWeightTable, Finset.mul_sum, weightAtBit, Finset.sum_mul]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun b _ => ?_
    by_cases h : i.val < view.live
    · rw [ite_eq_left h, mul_assoc]
    · simp [h, hLive i b (le_of_not_gt h)]
  simp only [multilinearAt, hBit, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => ?_
  by_cases h : i.val < view.live
  · rw [hDigits i h, multilinearAt, Finset.mul_sum]
    exact Finset.sum_congr rfl fun _ _ => mul_left_comm _ _ _
  · simp [weightAtBit, fun b => hLive i b (le_of_not_gt h)]

/-- The trace facts give a true record preparation input. -/
theorem record_input_of_trace : RecordInputOfTrace := by
  rintro O view certificate weights bits cycles readCount reads ⟨input, data⟩
    ⟨hPushed, hReads, hAdvice, hOther, hParity, hHot, hLive⟩
  have hPointer := pointer_identities_iff view certificate data
  refine ⟨fun source => (hPushed source).trans
    (pushed_at_point view certificate data _ bits cycles (hLive source)), ?_, hReads,
    hPointer.1.mpr hHot cycles⟩
  rw [hOther, hAdvice]
  exact hPointer.2.mpr hParity cycles

/-- Record preparation is perfectly complete. -/
theorem prepareRecords_complete : PrepareRecordsComplete := by
  intro O view certificate weights bits cycles readCount reads oracle
  refine Choreo.PerfectlyComplete.completeness ?_ oracle
  rintro ⟨input, data⟩ w ⟨hPushed, hCount, hReads, hCertified⟩ obs hobs
  simp only [Choreo.jointRun, prepareRecords, Choreo.withInputOracles] at hobs
  rw [Choreo.jointRunAux_send, Choreo.liftUnif_pure, pure_bind] at hobs
  dsimp only at hobs
  rw [Choreo.jointRunAux_check, Choreo.jointRunAux_challenge] at hobs
  simp only [Choreo.jointRunAux_finish, simulateQ_bind, simulateQ_pure, support_bind,
    support_pure, Set.mem_iUnion, Set.mem_singleton_iff, exists_prop, exists_eq_left,
    Choreo.VerifierComp.eval_monadPure] at hobs
  obtain ⟨_, ⟨draws, -, rfl⟩, rfl⟩ := hobs
  refine ⟨?_, record_sum view certificate weights bits cycles _ data _ hPushed hCertified, ?_⟩
  · dsimp only [OracleMap.weaken, Choreo.PrefixOf.map, OracleMap.comp, OracleMap.id,
      Function.comp_apply] at hCount ⊢
    simp only [hCount, decide_true, Bool.and_self, List.all_nil, ite_true]
  · exact Finset.sum_congr rfl fun i _ => congrArg (fun v =>
      draws (Fin.natAdd (pointerDrawCount view certificate) i) * v) (hReads i)

/-- Record preparation is round-by-round sound. -/
theorem prepareRecords_round_by_round_sound : PrepareRecordsRoundByRoundSound := by
  intro O view certificate weights bits cycles readCount reads
  refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨input, data⟩ hfalse => ?_
  refine .messageKeep fun contribution => ?_
  let good (draws : Fin (pointerDrawCount view certificate + readCount) → F128) : Prop :=
    contribution + input.otherCounts = input.advice ∧
    ((input, ⟨contribution, draws ∘ Fin.castAdd readCount,
        draws ∘ Fin.natAdd (pointerDrawCount view certificate)⟩), data) ∈
      recordPreparationOutputLanguage view certificate weights bits cycles reads
  refine .oracleChallenge good (fun _ => ?_) fun draws => .done fun hbad hacc => hbad ?_
  · change Pr{let r ← $ᵗ (Fin (pointerDrawCount view certificate + readCount) → F128)}[good r] ≤
      ((view.logRecords + 3 : ℕ) : ℝ≥0∞) / Fintype.card F128
    by_cases hCount : contribution + input.otherCounts = input.advice
    · obtain ⟨recordError, readError, hRecordDeg, hReadDeg, hne, hEval⟩ :=
        preparation_discrepancy_bound view certificate weights bits cycles reads input data
          contribution hCount hfalse
      rcases hne with hRecord | hRead
      · refine (prEvent_mono _ _ _ ?_).trans
          (prEvent_eval_eq_zero_univ_le_div recordError hRecord (hRecordDeg.trans (by omega)))
        intro draws h
        exact (hEval draws).1.trans (sub_eq_zero.mpr h.2.1)
      · refine (prEvent_mono _ _ _ ?_).trans
          (prEvent_eval_eq_zero_univ_le_div readError hRead (hReadDeg.trans (by omega)))
        intro draws h
        exact (hEval draws).2.trans (sub_eq_zero.mpr h.2.2)
    · exact (prEvent_eq_zero_of_forall_not _ _ fun _ h => hCount h.1).trans_le bot_le
  · rw [Choreo.oracleVerifier_validAcceptance_iff] at hacc
    exact ⟨of_decide_eq_true (hacc.1 _ List.mem_cons_self), hacc.2⟩

/-- Record preparation is round-by-round knowledge sound. -/
theorem prepareRecords_knowledge_sound : PrepareRecordsKnowledgeSound := by
  intro O view certificate weights bits cycles readCount reads
  exact Choreo.rbrKnowledgeSoundnessUsing_of_rbrSoundnessUsing
    (prepareRecords_round_by_round_sound view certificate weights bits cycles reads)

/-- Record preparation without reserved M ranks is perfectly complete.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
theorem emptyRecordPreparation_complete : EmptyRecordPreparationComplete := by
  intro O sourceCount readCount oracle
  refine Choreo.PerfectlyComplete.completeness ?_ oracle
  rintro ⟨input, data⟩ w h obs hobs
  change input.otherCounts = input.advice at h
  simp only [Choreo.jointRun, emptyRecordPreparation, Choreo.withInputOracles,
    Choreo.jointRunAux_finish, support_pure, Set.mem_singleton_iff, zero_add, h] at hobs
  subst obs
  exact ⟨rfl, trivial⟩

/-- Record preparation without reserved M ranks checks advice coverage.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
theorem emptyRecordPreparation_round_by_round_sound : EmptyRecordPreparationRoundByRoundSound := by
  intro O sourceCount readCount
  refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨input, data⟩ hfalse => ?_
  refine .done fun _ hacc => hfalse ?_
  rw [Choreo.oracleVerifier_validAcceptance_iff] at hacc
  have h : 0 + input.otherCounts = input.advice :=
    of_decide_eq_true (hacc.1 _ List.mem_cons_self)
  exact (zero_add _).symm.trans h

/-- The record summand respects the record member's degrees. -/
theorem record_summand_bounded : RecordSummandBounded := by
  intro O view certificate weights bits cycles draws data
  exact record_degree view certificate weights bits cycles draws data

/-- The record member's terminal is its summand. -/
theorem recordMember_terms_agree : RecordMemberTermsAgree := by
  intro O view certificate weights bits cycles draws shape native member _ data point
  have hMember : member = (0 : Fin 1) := Fin.eq_zero member
  subst member
  exact record_terminal view certificate weights bits cycles draws data
    (tailPoint view.logRecords point) _ rfl rfl

/-- A true record preparation output is a true member claim. -/
theorem recordHost_input_of_preparation : RecordHostInputOfPreparation := by
  intro O view certificate weights bits cycles readCount reads output data h
  rw [recordMember_summand]
  exact h.1

/-- A sum with no variables consists of just the evaluation at the unique point. -/
private lemma cubeSum_empty {n : ℕ} (hn : n = 0) (f : MvPolynomial (Fin n) F128)
    (p : Fin n → F128) : cubeSum f = MvPolynomial.eval p f := by
  subst n
  rw [cubeSum, Fintype.sum_unique]
  exact congrArg (fun x => MvPolynomial.eval x f) (Subsingleton.elim _ _)

/-- With one record slot, the record member carries every idle factor. -/
theorem zeroRound_recordMember_scaled_by_every_round : ZeroRoundRecordMemberScaledByEveryRound := by
  intro O view certificate weights bits cycles draws hZero shape shapes members member hEq point data
  have hWindow : (shapes.get member).windowLength = 0 :=
    (congrArg (fun pair => pair.1.windowLength) hEq).trans hZero
  refine ⟨?_, cubeSum_empty hWindow _ _⟩
  rw [hWindow, Nat.sub_zero, idleScale, Finset.filter_true_of_mem (fun i _ => i.isLt)]

end BinaryJoltQed.Piop.Integer.Bridge
