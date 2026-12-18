import BinaryJoltQed.Piop.Router.Slots.Proofs.Carry
import BinaryJoltQed.Piop.Router.Slots.Proofs.Residuals

/-!
# Proofs of completeness and soundness of the router slots batch

## Main results

* `routerSlots_complete`: proof of `RouterSlotsComplete`.
* `routerSlots_round_by_round_sound`: proof of `RouterSlotsRoundByRoundSound`.
* `routerSlots_knowledge_sound`: proof of `RouterSlotsKnowledgeSound`.
* `routerSlots_path_error_le`: proof of `RouterSlotsPathErrorLe`.
* `routerSlots_carries_slot_residuals`: proof of `RouterSlotsCarriesSlotResiduals`.
* `routerSlots_carries_deferred_residuals`: proof of `RouterSlotsCarriesDeferredResiduals`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Router.Slots

open Interactive Interaction OracleComp Sumcheck PFunctor FreeM
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Protocol (Router)
open scoped ENNReal NNReal Interactive.Choreo.ProtocolNotation

variable {domain : TraceDomain} {bundle : OracleBundle} (routing : NativeRouting domain bundle)

/-- Each draw appends one slot without changing the input, coefficients or witness. -/
private theorem fix_slots {n : ℕ} (x : SlotStatement domain n) (r : Fin n → F128)
    (data : bundle.Data) :
    (slotSummand routing).fixStmts r x =
      ⟨x.input, x.laneCoefficients, x.batchingCoefficient, x.fixed ++ List.ofFn r,
        by simp [x.length_fixed]⟩ ∧
    ((slotSummand routing).fixOracles r).f data = data := by
  induction n with
  | zero => simp only [List.ofFn_zero, List.append_nil]; exact ⟨rfl, rfl⟩
  | succ n ih =>
    obtain ⟨stmt, tables⟩ := ih (x.fix (r 0)) (Fin.tail r)
    refine ⟨stmt.trans ?_, tables⟩
    simp only [SlotStatement.fix, List.ofFn_succ, List.append_assoc, List.singleton_append]
    rfl

/-- Replacing the three claims by their true values preserves the outer point. -/
private def trueInput (input : Input domain) (data : bundle.Data) : Input domain :=
  let values := routing.factorTriple input.outerPoint data
  { input with valueA := values.1, valueB := values.2.1, valueC := values.2.2 }

/-- The sum over the cube is the scaled claim formed from the true lane values. -/
private theorem initial_sum (sums : routing.SumsToClaim) (terminal : routing.FinalValueMatches)
    (input : Input domain) (data : bundle.Data) (c : Fin 2 → F128) (β : F128) :
    ∑ v : Fin slotCount → Fin 2,
        (slotResidual routing data (initialStatement input c β)).eval (![0, 1] ∘ v) =
      β * slotClaim (trueInput routing input data) c := by
  rw [sums _ data c (by rfl), Finset.mul_sum]
  refine Finset.sum_congr rfl fun v _ => ?_
  have grid : (![0, 1] : Fin 2 → F128) ∘ v = cubePoint v := by
    funext i
    simp only [Function.comp_apply, cubePoint]
    generalize v i = bit
    fin_cases bit <;> simp
  rw [grid]
  let x := initialStatement input c β
  have eval := (slotSummand routing).eval_poly_fixStmts_fixOracles (cubePoint v) x data
  obtain ⟨stmt, tables⟩ := fix_slots routing x (cubePoint v) data
  rw [tables] at eval
  refine eval.symm.trans ((terminal data _).trans ?_)
  rw [stmt]
  have point : (⟨input, c, β, List.ofFn (cubePoint v), by simp⟩ :
      SlotStatement domain 0).point = cubePoint v := by
    funext i
    simp only [SlotStatement.point, List.getElem_ofFn]
  dsimp only [x, initialStatement, List.nil_append]
  rw [point]
  rfl

/-- The final check uses the input and coefficients sampled before the first round. -/
private def reportAt (input : Input domain) (c : Fin 2 → F128) (β : F128) :
    Choreo.OracleScript (F128 × SlotStatement domain 0) bundle (Output domain) bundle
      foldProtocolSpec Unit Unit :=
  protocol
    input (e, x), oracles data
    prover sends fold : Router → F128 := routing.foldsAt data input.cyclePoint x.point
    verifier checks "router slots" :
      e = β * sumRouters fun r => routing.routeWeight input.rowPoint c x.point r * fold r
    output ⟨input, ⟨c, β, x.point, fold⟩⟩, oracles data

/-- The router slots batch is complete with error zero. -/
theorem routerSlots_complete : RouterSlotsComplete := by
  intro admitted routing sums terminal oracle
  simp only [«protocol»]
  exact native_complete routing sums terminal oracle

/-- A discrepancy in the lane triple gives a nonzero affine form in the two draws. -/
private theorem lane_error (input : Input domain) (data : bundle.Data)
    (wrong : (input, data) ∉ inputLanguage routing) :
    Pr{let c ← $ᵗ (Fin 2 → F128)}[slotClaim input c = slotClaim (trueInput routing input data) c]
      ≤ (Fintype.card F128 : ℝ≥0∞)⁻¹ := by
  let v := routing.factorTriple input.outerPoint data
  let diff : Fin 3 → F128 := ![input.valueC - v.2.2, input.valueA - v.1, input.valueB - v.2.1]
  have nonzero : diff ≠ 0 := by
    intro h
    apply wrong
    exact Prod.ext (sub_eq_zero.mp (congrFun h 1))
      (Prod.ext (sub_eq_zero.mp (congrFun h 2)) (sub_eq_zero.mp (congrFun h 0)))
  have event (c : Fin 2 → F128) :
      slotClaim input c = slotClaim (trueInput routing input data) c ↔
      dotProduct (CoreDefinitions.AffineSpaceGenerator F128 2 c) diff = 0 := by
    rw [dotProduct, Fin.sum_univ_three]
    change c 0 * input.valueA + c 1 * input.valueB + input.valueC + _ =
      c 0 * v.1 + c 1 * v.2.1 + v.2.2 + _ ↔
      1 * (input.valueC - v.2.2) + c 0 * (input.valueA - v.1) + c 1 * (input.valueB - v.2.1) = 0
    dsimp only [trueInput]
    rw [add_left_inj, ← sub_eq_zero]
    apply iff_of_eq
    congr 1
    ring
  simp_rw [event]
  rw [← one_div]
  exact CoreDefinitions.prob_dotProduct_affineSpaceGenerator_eq_zero_le 2 diff nonzero

/-- The first draw reduces the three input claims to one affine equality. -/
private def drawLanes (domain : TraceDomain) (bundle : OracleBundle) :
    Choreo.OracleScript (Input domain) bundle (Input domain × (Fin 2 → F128)) bundle
      laneCoefficientProtocolSpec Unit Unit :=
  protocol
    input σ, oracles data
    verifier sends challenge c : Fin 2 → F128
    output (σ, c), oracles data

/-- The second draw scales the target and the summand by the same coefficient. -/
private def drawScale (domain : TraceDomain) (bundle : OracleBundle) :
    Choreo.OracleScript (Input domain × (Fin 2 → F128)) bundle
      (F128 × SlotStatement domain slotCount) bundle (scaleProtocolSpec F128) Unit Unit :=
  protocol
    input (σ, c), oracles data
    verifier sends challenge β : F128
    output (β * slotClaim σ c, initialStatement σ c β), oracles data

/-- After the first draw only the combined lane claim needs to be true. -/
private def laneLanguage : Set ((Input domain × (Fin 2 → F128)) × bundle.Data) :=
  {q | slotClaim q.1.1 q.1.2 = slotClaim (trueInput routing q.1.1 q.2) q.1.2}

/-- The affine error bound applies before the verifier scales the claim. -/
private theorem drawLanes_sound :
    (Choreo.oracleVerifier (drawLanes domain bundle)).rbrSoundnessUsing (inputLanguage routing)
      (laneLanguage routing) ⟨Choreo.uniformDraw laneCoefficientProtocolSpec⟩
      (fun _ => (Fintype.card F128 : ℝ≥0∞)⁻¹) := by
  refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨input, data⟩ wrong => ?_
  refine .oracleChallenge
    (fun c => slotClaim input c = slotClaim (trueInput routing input data) c)
    (fun _ => lane_error routing input data wrong) fun c => .done fun h accept => h ?_
  rw [Choreo.oracleVerifier_validAcceptance_iff] at accept
  exact accept.2

/-- A nonzero scale preserves a false affine claim by cancellation. -/
private theorem drawScale_sound (sums : routing.SumsToClaim)
    (terminal : routing.FinalValueMatches) :
    (Choreo.oracleVerifier (drawScale domain bundle)).rbrSoundnessUsing (laneLanguage routing)
      ((slotSummand routing).language ![0, 1] slotCount)
      ⟨Choreo.uniformDraw (scaleProtocolSpec F128)⟩ (fun _ => (Fintype.card F128 : ℝ≥0∞)⁻¹) := by
  refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨⟨input, c⟩, data⟩ wrong => ?_
  refine .oracleChallenge (fun β => β = 0)
    (fun _ => (SampleableType.prEvent_uniformSample_eq_singleton (0 : F128)).le)
    fun β => .done fun nonzero accept => wrong ?_
  erw [Choreo.oracleVerifier_validAcceptance_iff] at accept
  have scaled := ((slotSummand routing).mem_language ![0, 1] (β * slotClaim input c)
    (initialStatement input c β) data).mp accept.2
  have sum := initial_sum routing sums terminal input data c β
  exact mul_left_cancel₀ nonzero (scaled.symm.trans sum)

/-- Read the input and coefficients from the statement returned by Sum-check. -/
private def reportFolds : Choreo.OracleScript (F128 × SlotStatement domain 0) bundle
    (Output domain) bundle foldProtocolSpec Unit Unit :=
  fun q => reportAt routing q.2.input q.2.laneCoefficients q.2.batchingCoefficient q

/-- An accepting report of true folds certifies the final Sum-check claim. -/
private theorem reportFolds_sound (terminal : routing.FinalValueMatches) :
    (Choreo.oracleVerifier (reportFolds routing)).rbrSoundnessUsing
      ((slotSummand routing).language ![0, 1] 0) (outputLanguage routing)
      ⟨Choreo.uniformDraw foldProtocolSpec⟩ (fun _ => 0) := by
  refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨⟨e, x⟩, data⟩ wrong => ?_
  refine .messageKeep fun folds => .done fun _ accept => wrong ?_
  rw [Choreo.oracleVerifier_validAcceptance_iff] at accept
  have trueFolds : folds = routing.foldValue data x.input.cyclePoint x.point := funext accept.2
  apply ((slotSummand routing).mem_language_zero ![0, 1] e x data).mpr
  refine (terminal data x).trans ?_
  rw [← trueFolds]
  exact (of_decide_eq_true (accept.1 _ List.mem_cons_self)).symm

/-- Drawing a challenge inline evaluates the continuation on the remaining transcript. -/
private theorem eval_draw {C A : Type} {rest : OracleProtocolSpec}
    (next : C → Choreo .oracle (.base bundle) bundle Unit Unit A rest) (data : bundle.Data)
    (c : C) (tail : OracleTranscript rest) :
    (Choreo.challenge C next).eval data
        (Generic.Transcript.append (OracleProtocolSpec.challenge C OracleProtocolSpec.done)
          (fun _ => rest) ⟨c, ⟨⟩⟩ tail) = (next c).eval data tail :=
  rfl

/-- Equal evaluations give the same decisions, including when a check fails. -/
private theorem agrees_of_eval {A B : Type} {p : OracleProtocolSpec}
    {s t : Choreo.OracleScript A bundle B bundle p Unit Unit}
    (h : ∀ a data tr, (s a).eval data tr = (t a).eval data tr) :
    (Choreo.oracleVerifier s).Agrees (Choreo.oracleVerifier t) := by
  intro a data tr
  rw [Choreo.oracleVerifier_decisionOn_eq, Choreo.oracleVerifier_decisionOn_eq, h]

/-- With any loop preserving the parameters, the inline draws and report agree with the blocks. -/
private theorem blocks_agree {p : OracleProtocolSpec}
    (loop : Choreo.OracleScript (F128 × SlotStatement domain slotCount) bundle
      (F128 × SlotStatement domain 0) bundle p Unit Unit)
    (keeps : ∀ input c β data tr,
      let x := ((loop (β * slotClaim input c, initialStatement input c β)).eval data tr).2.1.2
      x.input = input ∧ x.laneCoefficients = c ∧ x.batchingCoefficient = β) :
    (Choreo.oracleVerifier fun input =>
      Choreo.challenge (Fin 2 → F128) fun c => Choreo.challenge F128 fun β =>
        (loop (β * slotClaim input c, initialStatement input c β)).bind
          (reportAt routing input c β)).Agrees
      (Choreo.oracleVerifier fun input => (drawLanes domain bundle input).bind fun lanes =>
        (drawScale domain bundle lanes).bind fun scaled =>
          (loop scaled).bind (reportFolds routing)) := by
  refine agrees_of_eval fun input data tr => ?_
  obtain ⟨⟨c, ⟨⟩⟩, afterLanes, rfl⟩ : ∃ first rest,
      tr = Generic.Transcript.append laneCoefficientProtocolSpec
        (fun _ => append (scaleProtocolSpec F128) fun _ =>
          append p fun _ => foldProtocolSpec)
        first rest := ⟨_, _, (Generic.Transcript.append_split laneCoefficientProtocolSpec
          (fun _ => append (scaleProtocolSpec F128) fun _ =>
            append p fun _ => foldProtocolSpec) tr).symm⟩
  obtain ⟨⟨β, ⟨⟩⟩, afterScale, rfl⟩ : ∃ second rest,
      afterLanes = Generic.Transcript.append (scaleProtocolSpec F128)
        (fun _ => append p fun _ => foldProtocolSpec)
        second rest := ⟨_, _, (Generic.Transcript.append_split (scaleProtocolSpec F128)
          (fun _ => append p fun _ => foldProtocolSpec) afterLanes).symm⟩
  obtain ⟨rounds, last, rfl⟩ : ∃ rounds last, afterScale =
      Generic.Transcript.append p
        (fun _ => foldProtocolSpec) rounds last :=
    ⟨_, _, (Generic.Transcript.append_split p (fun _ => foldProtocolSpec) afterScale).symm⟩
  change F128 at β
  change Fin 2 → F128 at c
  have lanes : (drawLanes domain bundle input).eval data ⟨c, ⟨⟩⟩ = ([], (input, c), data) := rfl
  have scale : (drawScale domain bundle (input, c)).eval data ⟨β, ⟨⟩⟩ =
      ([], (β * slotClaim input c, initialStatement input c β), data) := rfl
  dsimp only
  erw [eval_draw, eval_draw, Choreo.eval_bind, Choreo.eval_bind, lanes]
  dsimp only [List.nil_append]
  erw [Choreo.eval_bind, scale]
  dsimp only [List.nil_append]
  erw [Choreo.eval_bind]
  dsimp only [reportFolds]
  obtain ⟨hi, hc, hβ⟩ := keeps input c β data rounds
  rw [hi, hc, hβ]

/-- The decoded round messages affect the target but leave the initial parameters intact. -/
private theorem loop_keeps {n : ℕ} (e : F128) (x : SlotStatement domain n) (data : bundle.Data)
    (tr : OracleTranscript (quadraticCodec.sumcheckProtocolSpec n)) :
    let loop : Choreo.OracleScript (F128 × SlotStatement domain n) bundle
        (F128 × SlotStatement domain 0) bundle (quadraticCodec.sumcheckProtocolSpec n) Unit Unit :=
      (slotSummand routing).sumcheckWith ![0, 1] quadraticCodec n Unit
    let y := ((loop (e, x)).eval data tr).2.1.2
    y.input = x.input ∧ y.laneCoefficients = x.laneCoefficients ∧
      y.batchingCoefficient = x.batchingCoefficient := by
  dsimp only
  erw [Summand.eval_sumcheckWith, Summand.eval_sumcheck_stmt]
  erw [(fix_slots routing x _ data).1]
  exact ⟨rfl, rfl, rfl⟩

/-- Expose the inline script without unfolding the individual rounds. -/
private theorem native_eq :
    nativeProtocol domain routing = fun input =>
      Choreo.challenge (Fin 2 → F128) fun c => Choreo.challenge F128 fun β =>
        ((slotSummand routing).sumcheckWith ![0, 1] quadraticCodec slotCount Unit
          (β * slotClaim input c, initialStatement input c β)).bind
            (reportAt routing input c β) := by
  unfold nativeProtocol reportAt
  rfl

/-- The router slots batch is round-by-round sound, with the error of each challenge given by
`routerSlotsRoundError`. -/
theorem routerSlots_round_by_round_sound : RouterSlotsRoundByRoundSound := by
  intro admitted routing sums terminal
  let rounds := (slotSummand routing).sumcheckWith ![0, 1] quadraticCodec slotCount Unit
  have loop := Choreo.rbrSoundnessUsing_bind rounds (reportFolds routing)
    ((slotSummand routing).sumcheckWith_rbrSoundness ![0, 1] quadraticCodec slotCount)
    (reportFolds_sound routing terminal)
  have scaled := Choreo.rbrSoundnessUsing_bind (drawScale admitted (bitsOracle admitted))
    (fun x => (rounds x).bind (reportFolds routing)) (drawScale_sound routing sums terminal) loop
  have blocks := Choreo.rbrSoundnessUsing_bind (drawLanes admitted (bitsOracle admitted))
    (fun lanes => (drawScale admitted (bitsOracle admitted) lanes).bind fun x =>
      (rounds x).bind (reportFolds routing)) (drawLanes_sound routing) scaled
  have agree := blocks_agree routing
    ((slotSummand routing).sumcheckWith ![0, 1] quadraticCodec slotCount Unit) (by
      intro input c β data tr
      have h := loop_keeps routing (β * slotClaim input c) (initialStatement input c β) data tr
      dsimp only [initialStatement] at h ⊢
      exact h)
  unfold «protocol»
  rw [native_eq]
  refine (agree.rbrSoundnessUsing_iff _ _ _ _).mpr ?_
  change (Choreo.oracleVerifier _).rbrSoundnessUsing _ _
    ⟨@Choreo.uniformDraw routerSlotsProtocolSpecParts routerSlotsUniformChallenges⟩ _
  simp only [Choreo.uniformDraw_append]
  exact blocks

/-- The router slots batch is round-by-round knowledge sound with an empty auxiliary witness, with
the error of each challenge given by `routerSlotsRoundError`. -/
theorem routerSlots_knowledge_sound : RouterSlotsKnowledgeSound := by
  intro admitted routing sums terminal
  exact Choreo.rbrKnowledgeSoundnessUsing_of_rbrSoundnessUsing
    (routerSlots_round_by_round_sound admitted routing sums terminal)

/-- A protocol with a single challenge charges its error exactly once. -/
private theorem single_draw_error {C : Type} (err : ℝ≥0∞)
    (path : Path (OracleProtocolSpec.challenge C OracleProtocolSpec.done)) :
    ∑ _node ∈ challengeNodesOn oracleRoles
      (OracleProtocolSpec.challenge C OracleProtocolSpec.done) path, err = err := by
  obtain ⟨_, ⟨⟩⟩ := path
  rw [sum_challengeNodesOn_receiver (h := rfl), challengeNodesOn_pure, Finset.sum_empty, add_zero]

/-- The errors along any execution of the router slots batch sum to at most $36/2^{128}$. -/
theorem routerSlots_path_error_le : RouterSlotsPathErrorLe := by
  intro path
  change ∑ node ∈ challengeNodesOn oracleRoles routerSlotsProtocolSpecParts path,
      routerSlotsRoundError node ≤ _
  simp only [routerSlotsRoundError, sum_challengeNodesOn_combineDraw, Finset.sum_const_zero,
    add_zero]
  refine (add_le_add (single_draw_error _ _).le (add_le_add (single_draw_error _ _).le
    (quadraticCodec.sum_challengeNodesOn_sumcheckRbrError_le slotCount _))).trans_eq ?_
  have card : Fintype.card F128 = 2 ^ 128 := field_card_eq_two_pow_128
  simp only [ENNReal.coe_div (by simp : (Fintype.card F128 : ℝ≥0) ≠ 0), ENNReal.coe_natCast]
  rw [card]
  unfold slotCount
  push_cast
  simp only [div_eq_mul_inv]
  ring_nf

/-- Two checks on the same transcript can share the error bound of the failed input check. -/
private theorem sound_and {A B : Type} {O M : OracleBundle} {p : OracleProtocolSpec}
    [Choreo.HasUniformChallenges p] {s : Choreo.OracleScript A O B M p Unit Unit}
    {err : Errors p} {P Q : Set (A × O.Data)} {R S : Set (B × M.Data)}
    (first : (Choreo.oracleVerifier s).rbrSoundnessUsing P R ⟨Choreo.uniformDraw p⟩ err)
    (second : (Choreo.oracleVerifier s).rbrSoundnessUsing Q S ⟨Choreo.uniformDraw p⟩ err) :
    (Choreo.oracleVerifier s).rbrSoundnessUsing {x | x ∈ P ∧ x ∈ Q} {y | y ∈ R ∧ y ∈ S}
      ⟨Choreo.uniformDraw p⟩ err := by
  apply sound_forall (fun b : Bool => if b then P else Q) (fun b => if b then R else S)
  · intro x hx
    by_contra! both
    exact hx ⟨both true, both false⟩
  · rintro y hy (_ | _)
    · exact hy.2
    · exact hy.1
  · rintro (_ | _)
    · exact second
    · exact first

/-- The router slots batch carries every deferred residual of degree at most two in each slot
coordinate, with the same errors. -/
theorem routerSlots_carries_slot_residuals : RouterSlotsCarriesSlotResiduals := by
  intro admitted routing sums terminal m residual degree
  exact sound_and (routerSlots_round_by_round_sound admitted routing sums terminal)
    (track_configured routing [] (fun i => Fin.elim0 i) residual degree)

/-- The router slots batch carries the entry, output, protected-write and both position mirror
residuals, with the same errors. -/
theorem routerSlots_carries_deferred_residuals : RouterSlotsCarriesDeferredResiduals := by
  intro admitted routing sums terminal
  have degree := deferredResiduals_degreeOf_le admitted
  have entry := track_configured routing [] (fun i => Fin.elim0 i) (entryResidual admitted)
    (fun d i => (degree d i).1)
  have output := track_configured routing [] (fun i => Fin.elim0 i) (outputResidual admitted)
    (fun d i => (degree d i).2.1)
  have write := track_configured routing [] (fun i => Fin.elim0 i) (protectedWriteResidual admitted)
    (fun d i => (degree d i).2.2.1)
  have position (digit : Fin 2) := track_configured routing [] (fun i => Fin.elim0 i)
    (fun d => posMirrorResidual admitted d digit) (fun d i => (degree d i).2.2.2 digit)
  have mirrors : (Choreo.oracleVerifier («protocol» admitted routing)).rbrSoundnessUsing
      {x | ∀ d, posMirrorResidual admitted x.2 d = 0}
      {y | ∀ d, restrictSlots (posMirrorResidual admitted y.2 d) y.1.claims.slotPoint = 0}
      ⟨Choreo.uniformDraw routerSlotsProtocolSpec⟩ routerSlotsRoundError := by
    refine sound_forall (fun d => {x | posMirrorResidual admitted x.2 d = 0})
      (fun d => {y | restrictSlots (posMirrorResidual admitted y.2 d) y.1.claims.slotPoint = 0})
      (fun _ h => not_forall.mp h) (fun _ h => h) position
  exact sound_and (routerSlots_round_by_round_sound admitted routing sums terminal)
    (sound_and entry (sound_and output (sound_and write mirrors)))

end BinaryJoltQed.Piop.Router.Slots
