import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Link.Run
import BinaryJoltQed.Piop.Router.Slots.Proofs.Security

/-!
# Continuations of the configured slot draws

This module transfers slot polynomial checks to the actual cycle input in the
native and gathered scripts. It projects the five native folds in the common
order and recovers the pending claims of the gather at the same slot point.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Configured.LinkProof

open Interactive Interaction Router Slots PFunctor FreeM Ledger Verifier.Transcript
open Hosted Integer.Bridge Sumcheck
open private slot_rounds_data from BinaryJoltQed.Piop.Composition.Proofs.Honest.Slots
open private SlotProofs.gathered from BinaryJoltQed.Piop.Integer.Bridge.Proofs.SlotTransfer

attribute [local instance] SpartanOuter.fieldComparison SpartanOuter.lawfulFieldComparison

-- Splitting the transcript unfolds all seventeen rounds and the dependent gather outputs.
set_option maxHeartbeats 1200000

variable {shape : Spec.Shape} {bundle : OracleBundle} {domain : TraceDomain}
  (routing : NativeRouting domain bundle) (input : Input domain) (data : bundle.Data)

open private reportAt native_eq from BinaryJoltQed.Piop.Router.Slots.Proofs.Security

private theorem native_keeps_loop {p : OracleProtocolSpec}
    (loop : Choreo.OracleScript (F128 × SlotStatement domain slotCount) bundle
      (F128 × SlotStatement domain 0) bundle p Unit Unit)
    (keeps : ∀ e x tr, ((loop (e, x)).evalClaim data tr).2 = data)
    (script : Choreo.OracleScript (Input domain) bundle (Slots.Output domain) bundle
      (FreeM.append laneCoefficientProtocolSpec fun _ => OracleProtocolSpec.challenge F128
        (FreeM.append p fun _ => foldProtocolSpec)) Unit Unit)
    (eq : script = fun inp => Choreo.challenge (Fin 2 → F128) fun c => Choreo.challenge F128 fun β =>
      (loop (β * slotClaim inp c, initialStatement inp c β)).bind (reportAt routing inp c β))
    (tr : OracleTranscript (FreeM.append laneCoefficientProtocolSpec fun _ =>
      OracleProtocolSpec.challenge F128 (FreeM.append p fun _ => foldProtocolSpec))) :
    ∃ out : Slots.Output domain, out.input = input ∧
      ((script input).eval data tr).2 = (out, data) := by
  rw [eq]
  rcases tr with ⟨c, β, tr⟩
  let endmsg := fun _ : Path p => foldProtocolSpec
  rw [← Generic.Transcript.append_split _ endmsg tr]
  generalize Generic.Transcript.split _ endmsg tr = parts
  obtain ⟨body, folds, ⟨⟩⟩ := parts
  erw [Choreo.eval.eq_6, Choreo.eval.eq_6, Choreo.eval_bind]
  refine ⟨_, ?_, Prod.ext rfl ?_⟩
  · rfl
  exact (keeps ((show F128 from β) * slotClaim input c) (initialStatement input c β) body)

private theorem loop_data (e : F128) (x : SlotStatement domain slotCount)
    (tr : OracleTranscript (quadraticCodec.sumcheckProtocolSpec slotCount)) :
    let loop : Choreo.OracleScript (F128 × SlotStatement domain slotCount) bundle
      (F128 × SlotStatement domain 0) bundle (quadraticCodec.sumcheckProtocolSpec slotCount)
      Unit Unit := (slotSummand routing).sumcheckWith ![0, 1] quadraticCodec slotCount Unit
    ((loop (e,x)).evalClaim data tr).2 = data :=
  slot_rounds_data routing e x data tr

private theorem native_keeps (tr : OracleTranscript routerSlotsProtocolSpec) :
    ∃ out : Slots.Output domain, out.input = input ∧
      ((nativeProtocol domain routing input).eval data tr).2 = (out, data) :=
  native_keeps_loop routing input data (p := quadraticCodec.sumcheckProtocolSpec slotCount)
    ((slotSummand routing).sumcheckWith ![0, 1] quadraticCodec slotCount Unit)
    (loop_data routing data) (nativeProtocol domain routing) (native_eq routing) tr

variable {ι : Type} (width : ι → ℕ)
  (residual : (i : ι) → bundle.Data → MvPolynomial (Fin slotCount ⊕ Fin (width i)) F128)
  (degree : ∀ i data j, (residual i data).degreeOf (.inl j) ≤ 2)

include degree in
private theorem prefixed_carry {ms : List MemberShape} (ne : ms ≠ [])
    (gathers : Gathers bundle ms) (sums : routing.SumsToClaim)
    (term : routing.FinalValueMatches) (hs : GatherShape ms) :
    letI : Choreo.HasUniformChallenges (prefixedProtocolSpecParts ms) :=
      @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ =>
        @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ => inferInstance
    (Choreo.oracleVerifier (prefixedProtocol domain routing gathers)).rbrSoundnessUsing
      {claim | claim ∈ gatheredInputLanguage routing gathers ∧ ∀ i, residual i claim.2 = 0}
      {claim | claim ∈ gatheredOutputLanguage routing gathers ∧
        ∀ i, restrictSlots (residual i claim.2) claim.1.claims.slotPoint = 0}
      ⟨Choreo.uniformDraw (prefixedProtocolSpecParts ms)⟩ (prefixedRoundError ms) := by
  cases ms with
  | nil => contradiction
  | cons m ms =>
    exact configured_carries_residuals domain bundle routing (m :: ms) gathers sums term hs
      ι width residual degree

variable (v : BridgeView bundle) (r : NativeRouting ⟨v.logT⟩ bundle)
  (cov : CoverageOutput v.logRecords v.sourceCount v.registration.endpointCount)
  (x : Input ⟨v.logT⟩)

def nativeSlots (rec : SlotRecord v) : Slots.Output ⟨v.logT⟩ :=
  ⟨rec.input, ⟨rec.lanes, rec.result.2.1 (Fin.castAdd (gatherShapes v.sourceCount).length
    (0 : Fin 1)), rec.result.1, fun router => rec.result.2.2.1 (routerIndex router)⟩⟩

theorem nativeSlots_project (rec : SlotRecord v) :
    let slots := nativeSlots v rec
    rec.projectInput = ⟨slots.input.cyclePoint, slots.claims.slotPoint,
      fun index => slots.claims.folds (Cycles.memberCatalogueRouter index)⟩ := by
  intro slots
  have order : ∀ i : Fin 5, routerIndex (Cycles.memberCatalogueRouter i) = i := by decide
  have same : (fun i => slots.claims.folds (Cycles.memberCatalogueRouter i)) = rec.result.2.2.1 := by
    funext i
    exact congrArg rec.result.2.2.1 (order i)
  rw [same]
  rfl

private theorem prefix_output (rec : SlotRecord v)
    (folds : (nativeSlots v rec,data) ∈ outputLanguage r)
    (pending : (rec.pending,data) ∈ pendingLanguage v
      (gatherWeight v.registration v.live cov.membershipPoint cov.coefficients)) :
    let w := gatherWeight v.registration v.live cov.membershipPoint cov.coefficients
    (gatheredOutput (shapes := gatherShapes v.sourceCount) (SlotProofs.gathered v cov rec.input)
      rec.lanes rec.result, data) ∈ gatheredOutputLanguage r (gatherMembers v w) := by
  intro w
  refine ⟨folds, ?_⟩
  let native := slotsNative r rec.input rec.lanes
  let reg : RegisteredSlots v slotsShape := ⟨![slotClaim rec.input rec.lanes],cov⟩
  let exit := cubeSum (prefixTailPolynomial native (gatherShapes v.sourceCount) wordBits
    rec.result.2.1 (prefixHead wordBits rec.result.1) data)
  let z : PrefixOutput slotsShape (gatherShapes v.sourceCount) :=
    (rec.result.1, rec.result.2.1, native.values data rec.result.1, exit, rec.result.2.2.2.2)
  have hr := ((registered_slots_output_iff native v reg z data (by decide)).mpr
    ⟨rfl,rfl,pending⟩).1.2
  have point : (fun i : Fin wordBits => rec.result.1 (bitSlot i)) = prefixHead wordBits rec.result.1 := by
    funext i
    rw [prefixHead, dite_eq_left (show i.val < slotsShape.rounds from
      lt_of_lt_of_le i.isLt (by decide))]
    rfl
  refine hr.trans (Finset.sum_congr rfl fun j _ => ?_)
  dsimp only [z]
  rw [← point]
  rfl

include degree in
/-- A native slot transcript passes its five folds and the restricted identities to the cycles. -/
theorem native_slots_run (sums : routing.SumsToClaim) (term : routing.FinalValueMatches)
    (rest : Slots.Output domain → Batches bundle)
    (tail : ∀ out : Slots.Output domain, out.input = input →
      (rest out).Proves shape data ((out,data) ∈ outputLanguage routing ∧
        ∀ i, restrictSlots (residual i data) out.claims.slotPoint = 0)) :
    (Batches.applyBatch (configuredProtocol domain routing [] noMembers) input
      (PhaseMap.hosted .routerSlots 2) rest).Proves shape data
        ((input,data) ∈ inputLanguage routing ∧ ∀ i, residual i data = 0) := by
  refine Batches.proves_apply (p := routerSlotsProtocolSpec)
    (batch := nativeProtocol domain routing)
    (L := {q | q ∈ inputLanguage routing ∧ ∀ i, residual i q.2 = 0})
    (K := {q | q ∈ outputLanguage routing ∧
      ∀ i, restrictSlots (residual i q.2) q.1.claims.slotPoint = 0})
    (e := routerSlotsRoundError)
    (configured_carries_residuals domain bundle routing [] noMembers sums term
      (fun _ h => nomatch h) ι width residual degree)
    (fun n => (congrFun (native_slots_charge shape) n).le) ?_
  intro tr
  obtain ⟨out, hi, result⟩ := native_keeps routing input data tr
  rw [result]
  exact tail out hi

open private SlotProofs.prefix_eval from BinaryJoltQed.Piop.Integer.Bridge.Proofs.SlotTransfer

private theorem gather_shape : GatherShape (gatherShapes v.sourceCount) := by
  intro m hm
  rw [(List.mem_replicate.mp hm).2]
  exact ⟨rfl, fun _ => rfl⟩

private theorem gather_eval (tr : OracleTranscript (prefixedProtocolSpec (gatherShapes v.sourceCount))) :
    let w := gatherWeight v.registration v.live cov.membershipPoint cov.coefficients
    let g := gatherMembers v w
    ∃ cs lanes result,
      (slotsWithGather v r cov x).eval data tr = (cs, ⟨x,lanes,result⟩, data) ∧
      (prefixedProtocol ⟨v.logT⟩ r g (SlotProofs.gathered v cov x)).eval data tr =
        (cs, gatheredOutput (shapes := gatherShapes v.sourceCount)
          (SlotProofs.gathered v cov x) lanes result, data) := by
  intro w g
  rcases tr with ⟨lanes, tr⟩
  rw [← Generic.Transcript.append_split (prefixProtocolSpec slotsShape
    (gatherShapes v.sourceCount) wordBits) (fun _ => OracleProtocolSpec.done) tr]
  generalize Generic.Transcript.split _ _ tr = parts
  obtain ⟨body, ⟨⟩⟩ := parts
  obtain ⟨cs, y, ha, _⟩ := SlotProofs.prefix_eval (slotsNative r x lanes)
    (slotsNative r x lanes) g g rfl wordBits (prefixClaims (SlotProofs.gathered v cov x) lanes)
    data data body
  refine ⟨cs ++ [], lanes, y, ?_, ?_⟩
  · dsimp only [slotsWithGather]
    erw [Choreo.eval.eq_6, Choreo.eval_bind]
    dsimp only [slotsPrefixProtocol]
    simp only [ReplayProofs.prefix_claims v x cov lanes]
    dsimp only [RegisteredSlots.weights, SlotProofs.gathered, g, w] at ha ⊢
    rw [ha]
    rfl
  · dsimp only [prefixedProtocol]
    erw [Choreo.eval.eq_6, Choreo.eval_bind]
    dsimp only [prefixRun, SlotProofs.gathered] at ha ⊢
    rw [ha]
    rfl

include degree in
private theorem gathered_carry (sums : r.SumsToClaim) (term : r.FinalValueMatches) :
    let ms := gatherShapes v.sourceCount
    letI : Choreo.HasUniformChallenges (prefixedProtocolSpecParts ms) :=
      @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ =>
        @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ => inferInstance
    (Choreo.oracleVerifier (slotsWithGather v r cov)).rbrSoundnessUsing
      {claim | claim ∈ inputLanguage r ∧ (cov,claim.2) ∈ coverageOutputLanguage v ∧
        ∀ i, residual i claim.2 = 0}
      {claim | (nativeSlots v claim.1,claim.2) ∈ outputLanguage r ∧
        (claim.1.pending,claim.2) ∈ pendingLanguage v
          (gatherWeight v.registration v.live cov.membershipPoint cov.coefficients) ∧
        ∀ i, restrictSlots (residual i claim.2) claim.1.result.1 = 0}
      ⟨Choreo.uniformDraw (prefixedProtocolSpecParts ms)⟩ (prefixedRoundError ms) := by
  intro ms
  have ne : gatherShapes v.sourceCount ≠ [] := by
    intro e
    have length := congrArg List.length e
    simp [gatherShapes] at length
    have := v.registration.adviceSource.isLt
    omega
  let w := gatherWeight v.registration v.live cov.membershipPoint cov.coefficients
  let g := gatherMembers v w
  have check := prefixed_carry r width residual degree ne g sums term (gather_shape v)
  refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨x, d⟩ bad => ?_
  have failure : ¬ ((SlotProofs.gathered v cov x,d) ∈ gatheredInputLanguage r g ∧
      ∀ i, residual i d = 0) := by
    rintro ⟨⟨lanes, gathers⟩, vanish⟩
    refine bad ⟨lanes, ?_, vanish⟩
    let native := slotsNative r x 0
    let reg : RegisteredSlots v slotsShape := ⟨fun i => cubeSum (native.summand i d), cov⟩
    apply And.left ∘ (registered_slots_input_iff native v reg d).2.2.mp
    simp only [hostInputLanguage, Set.mem_ofPred_eq, RegisteredSlots.projectInput, slotsPrefixInput,
      Fin.append_left, Fin.append_right]
    exact ⟨fun _ => rfl, gathers⟩
  refine (HostProofs.soundnessTree check (x := (SlotProofs.gathered v cov x,d)) failure).weaken
    (fun h => h) ?_
  intro tr accepted
  rw [Choreo.oracleVerifier_validAcceptance_iff] at accepted ⊢
  obtain ⟨cs, lanes, result, actual, compared⟩ := gather_eval d v r cov x tr
  rw [actual] at accepted
  rw [compared]
  exact ⟨accepted.1, prefix_output d v r cov ⟨x,lanes,result⟩ accepted.2.1 accepted.2.2.1,
    accepted.2.2.2⟩

include degree in
/-- With gathers the continuation sees the slot record used by the cycle host. -/
theorem gather_slots_run (sums : r.SumsToClaim) (term : r.FinalValueMatches)
    (rest : SlotRecord v → Batches bundle)
    (tail : ∀ rec : SlotRecord v, rec.input = x →
      (rest rec).Proves shape data ((nativeSlots v rec,data) ∈ outputLanguage r ∧
        (rec.pending,data) ∈ pendingLanguage v
          (gatherWeight v.registration v.live cov.membershipPoint cov.coefficients) ∧
        ∀ i, restrictSlots (residual i data) rec.result.1 = 0)) :
    (Batches.applyBatch (slotsWithGather v r cov) x (PhaseMap.hosted .routerSlots 2)
      rest).Proves shape data ((x,data) ∈ inputLanguage r ∧
        (cov,data) ∈ coverageOutputLanguage v ∧ ∀ i, residual i data = 0) := by
  let _ : Choreo.HasUniformChallenges (prefixedProtocolSpecParts (gatherShapes v.sourceCount)) :=
    @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ =>
      @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ => inferInstance
  refine Batches.proves_apply (gathered_carry width residual degree v r cov sums term)
    (fun n => (congrFun (prefixed_slots_charge shape _ (gather_shape v)) n).le) ?_
  intro tr
  obtain ⟨cs, lanes, result, actual, _⟩ := gather_eval data v r cov x tr
  rw [actual]
  exact tail ⟨x,lanes,result⟩ rfl



variable {m : ℕ} (poly : MvPolynomial (Fin slotCount ⊕ Fin m) F128)
  (bound : ∀ i, poly.degreeOf (.inl i) ≤ 2)

include bound in
/-- A slot restriction can be tested even when some router fold is unavailable. -/
theorem native_restrict (rest : Slots.Output domain → Batches bundle)
    (tail : ∀ out : Slots.Output domain, out.input = input →
      (rest out).Proves shape data (restrictSlots poly out.claims.slotPoint = 0)) :
    (Batches.applyBatch (configuredProtocol domain routing [] noMembers) input
      (PhaseMap.hosted .routerSlots 2) rest).Proves shape data (poly = 0) := by
  refine Batches.proves_apply (p := routerSlotsProtocolSpec)
    (batch := nativeProtocol domain routing) (e := routerSlotsRoundError)
    (L := {q | poly = 0}) (K := {q | restrictSlots poly q.1.claims.slotPoint = 0})
    (track_configured routing [] noMembers (fun _ => poly) (fun _ => bound))
    (fun n => (congrFun (native_slots_charge shape) n).le) ?_
  intro tr
  obtain ⟨out, hi, result⟩ := native_keeps routing input data tr
  rw [result]
  exact tail out hi

include bound in
private theorem prefix_restrict {ms : List MemberShape} (ne : ms ≠ [])
    (gathers : Gathers bundle ms) :
    letI : Choreo.HasUniformChallenges (prefixedProtocolSpecParts ms) :=
      @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ =>
        @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ => inferInstance
    (Choreo.oracleVerifier (prefixedProtocol domain routing gathers)).rbrSoundnessUsing
      {_claim | poly = 0} {claim | restrictSlots poly claim.1.claims.slotPoint = 0}
      ⟨Choreo.uniformDraw (prefixedProtocolSpecParts ms)⟩ (prefixedRoundError ms) := by
  cases ms with
  | nil => contradiction
  | cons m ms => exact track_configured routing (m :: ms) gathers (fun _ => poly) (fun _ => bound)

include bound in
/-- The prefix with integer gathers tests the same polynomial on the same seventeen draws. -/
theorem gather_restrict (rest : SlotRecord v → Batches bundle)
    (tail : ∀ rec : SlotRecord v, rec.input = x →
      (rest rec).Proves shape data (restrictSlots poly rec.result.1 = 0)) :
    (Batches.applyBatch (slotsWithGather v r cov) x (PhaseMap.hosted .routerSlots 2)
      rest).Proves shape data (poly = 0) := by
  let ms := gatherShapes v.sourceCount
  let _ : Choreo.HasUniformChallenges (prefixedProtocolSpecParts ms) :=
    @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ =>
      @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ => inferInstance
  have check : (Choreo.oracleVerifier (slotsWithGather v r cov)).rbrSoundnessUsing
      {_claim | poly = 0} {claim | restrictSlots poly claim.1.result.1 = 0}
      ⟨Choreo.uniformDraw (prefixedProtocolSpecParts ms)⟩ (prefixedRoundError ms) := by
    have ne : gatherShapes v.sourceCount ≠ [] := by
      intro e
      have length := congrArg List.length e
      simp [gatherShapes] at length
      have := v.registration.adviceSource.isLt
      omega
    let w := gatherWeight v.registration v.live cov.membershipPoint cov.coefficients
    have check := prefix_restrict r poly bound ne (gatherMembers v w)
    refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨x, d⟩ bad => ?_
    refine (HostProofs.soundnessTree check (x := (SlotProofs.gathered v cov x,d)) bad).weaken
      (fun h => h) ?_
    intro tr accepted
    rw [Choreo.oracleVerifier_validAcceptance_iff] at accepted ⊢
    obtain ⟨cs, lanes, result, actual, compared⟩ := gather_eval d v r cov x tr
    rw [actual] at accepted
    rw [compared]
    exact ⟨accepted.1, accepted.2⟩
  refine Batches.proves_apply check
    (fun n => (congrFun (prefixed_slots_charge shape _ (gather_shape v)) n).le) ?_
  intro tr
  obtain ⟨cs, lanes, result, actual, _⟩ := gather_eval data v r cov x tr
  rw [actual]
  exact tail ⟨x,lanes,result⟩ rfl

end BinaryJoltQed.Piop.Composition.Configured.LinkProof
