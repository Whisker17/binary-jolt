import BinaryJoltQed.Piop.Router.Slots.Proofs.GatherPolynomial
import BinaryJoltQed.Piop.Router.Slots.Proofs.GatherSoundness
import ArkLib.Interactive.Choreo.Completeness

/-!
# Proofs about the configured router slots batch

## Main results

* `configured_without_gathers_eq`: proof of `ConfiguredWithoutGathersEq`.
* `slotsNative_sums_to_claim`: proof of `SlotsNativeSumsToClaim`.
* `slotsNative_terms_agree`: proof of `SlotsNativeTermsAgree`.
* `configured_complete`: proof of `ConfiguredComplete`.
* `configured_round_by_round_sound`: proof of `ConfiguredRoundByRoundSound`.
* `configured_knowledge_sound`: proof of `ConfiguredKnowledgeSound`.
* `configured_path_error_le`: proof of `ConfiguredPathErrorLe`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Router.Slots

open Interactive Interaction OracleComp PFunctor FreeM Sumcheck
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Protocol (Router)
open Integer.Bridge (wordBits)
open scoped ENNReal NNReal Interactive.Choreo.ProtocolNotation

attribute [local instance] SpartanOuter.fieldComparison SpartanOuter.lawfulFieldComparison

variable {domain : TraceDomain} {bundle : OracleBundle} (routing : NativeRouting domain bundle)

/-- With no gather, the configured batch, its errors and its languages are those of `protocol`. -/
theorem configured_without_gathers_eq : ConfiguredWithoutGathersEq :=
  fun _ _ _ => ⟨rfl, rfl, rfl, rfl⟩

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

/-- Fixing all slots evaluates the scaled polynomial at the point used in the final check. -/
private theorem eval_slots (terminal : routing.FinalValueMatches) (input : Input domain)
    (c : Fin 2 → F128) (β : F128) (data : bundle.Data) (r : Fin slotCount → F128) :
    (slotResidual routing data (initialStatement input c β)).eval r =
      β * sumRouters fun router => routing.routeWeight input.rowPoint c r router *
        routing.foldValue data input.cyclePoint r router := by
  let x := initialStatement input c β
  have eval := (slotSummand routing).eval_poly_fixStmts_fixOracles r x data
  obtain ⟨stmt, tables⟩ := fix_slots routing x r data
  rw [tables] at eval
  refine eval.symm.trans ((terminal data _).trans ?_)
  rw [stmt]
  have point : (⟨input, c, β, List.ofFn r, by simp⟩ : SlotStatement domain 0).point = r := by
    funext i
    simp only [SlotStatement.point, List.getElem_ofFn]
  dsimp only [x, initialStatement, List.nil_append]
  rw [point]

/-- The cube sum uses the true lane triple even when the input claims are false. -/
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
  rw [grid, eval_slots routing terminal]
  rfl

/-- Replacing true claims by the values from the table leaves the input unchanged. -/
private theorem trueInput_eq (input : Input domain) (data : bundle.Data)
    (truth : (input, data) ∈ inputLanguage routing) : trueInput routing input data = input := by
  have values : (input.valueA, input.valueB, input.valueC) =
    routing.factorTriple input.outerPoint data := truth
  simp only [trueInput, ← values]

/-- The cube sum of the hosted polynomial is the unscaled true lane claim. -/
private theorem native_sum (sums : routing.SumsToClaim) (terminal : routing.FinalValueMatches)
    (input : Input domain) (data : bundle.Data) (c : Fin 2 → F128) :
    Hosted.cubeSum (nativePolynomial routing input c data) =
      slotClaim (trueInput routing input data) c := by
  have h := initial_sum routing sums terminal input data c 1
  simp only [one_mul, CPoly.eval_equiv] at h
  rw [nativePolynomial_def, CPoly.coe_polyRingEquiv]
  exact h

/-- The native claim is the sum of the native summand over the cube. -/
theorem slotsNative_sums_to_claim : SlotsNativeSumsToClaim := by
  intro domain bundle routing sums terminal input data c truth
  rw [native_sum routing sums terminal, trueInput_eq routing input data truth]

/-- The native term of `slotsNative` is its summand. -/
theorem slotsNative_terms_agree : SlotsNativeTermsAgree := by
  intro domain bundle routing terminal input c data point claim
  change Fin slotCount → F128 at point
  change nativeTerm routing input c point (nativeValues routing input data point) =
    MvPolynomial.eval point (nativePolynomial routing input c data)
  rw [nativePolynomial_def, CPoly.coe_polyRingEquiv, ← CPoly.eval_equiv,
    eval_slots routing terminal, one_mul, nativeTerm_def]
  simp only [sumRouters, nativeValues_def]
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

/-- The honest final message satisfies the verifier's equation for every recorded point. -/
private theorem honest_report (terminal : routing.FinalValueMatches)
    (input : Input domain) (c : Fin 2 → F128) (β e : F128)
    (x : SlotStatement domain 0) (data : bundle.Data)
    (truth : ((e, x), data) ∈ (slotSummand routing).language ![0, 1] 0)
    (params : x.input = input ∧ x.laneCoefficients = c ∧ x.batchingCoefficient = β) :
    e = β * sumRouters fun r => routing.routeWeight input.rowPoint c x.point r *
      routing.foldsAt data input.cyclePoint x.point r := by
  have eval := ((slotSummand routing).mem_language_zero ![0, 1] e x data).mp truth
  rw [← params.1, ← params.2.1, ← params.2.2]
  exact eval.symm.trans (terminal data x)

/-- The native batch is complete on every trace domain and oracle bundle. -/
theorem native_complete (sums : routing.SumsToClaim) (terminal : routing.FinalValueMatches)
    (oracle : StatefulOracle unifSpec (challengeSpec oracleRoles routerSlotsProtocolSpec)) :
    (Choreo.oracleReduction (nativeProtocol domain routing)).completeness oracle
      {x | x.1 ∈ inputLanguage routing} {y | y.1 ∈ outputLanguage routing} 0 := by
  apply Choreo.oracleReduction_completeness_of_jointRun
  rintro ⟨input, data⟩ ⟨⟩ truth obs hobs
  simp only [Choreo.jointRun, nativeProtocol, Choreo.jointRunAux_challenge,
    mem_support_bind_iff, Choreo.support_simulateQ_liftChalChallenge, mem_support_pure_iff] at hobs
  obtain ⟨c, _, _, ⟨β, _, run, hrun, rfl⟩, rfl⟩ := hobs
  let inv := fun (k : ℕ) (x : SlotStatement domain k) (_ : bundle.Data) (_ : Unit) =>
    x.input = input ∧ x.laneCoefficients = c ∧ x.batchingCoefficient = β
  have lawful : quadraticCodec.Lawful (Rule.grid ![0, 1]) :=
    (Codec.omitCoeff_lawful_iff _ _).mpr (Rule.coeffWeight_boolean_of_ne_zero one_ne_zero)
  have complete := (slotSummand routing).sumcheckWith_perfectlyComplete ![0, 1] quadraticCodec
    lawful slotCount inv (fun _ _ _ _ h => h)
  have correct := trueInput_eq routing input data truth
  have initial := initial_sum routing sums terminal input data c β
  rw [correct] at initial
  obtain ⟨mid, hmid, tail, htail, result⟩ :=
    Choreo.support_jointRunAux_bindPath (p₂ := fun _ => foldProtocolSpec)
      ((slotSummand routing).sumcheckWith ![0, 1] quadraticCodec slotCount Unit
        (β * slotClaim input c, initialStatement input c β))
      (fun _ => reportAt routing input c β) () data true run hrun
  obtain ⟨accept, valid, params⟩ := complete
    ((β * slotClaim input c, initialStatement input c β), data) ()
    ⟨initial, rfl, rfl, rfl⟩ mid hmid
  have check := honest_report routing terminal input c β _ _ _ valid params
  rw [accept, Option.isSome_some] at htail
  simp only [reportAt, Choreo.withInputOracles, Choreo.jointRunAux_send, Choreo.liftUnif_pure,
    LawfulMonad.pure_bind, Choreo.jointRunAux_finish, simulateQ_pure, mem_support_pure_iff] at htail
  subst tail
  dsimp only
  rw [result]
  dsimp only [OracleMap.weaken, Choreo.PrefixOf.map, OracleMap.comp, OracleMap.id,
    Function.comp_apply]
  simp only [Choreo.VerifierComp.eval_monadBind, Choreo.VerifierComp.eval_check,
    Choreo.VerifierComp.eval_monadPure, List.append_nil, List.all_cons,
    List.all_nil, Bool.and_true, Bool.true_and]
  exact ⟨ite_eq_left (decide_eq_true check), fun _ => rfl⟩

/-- Each uniform challenge draw supports every answer of its challenge type. -/
private theorem support_uniform : {p : OracleProtocolSpec} → (u : Choreo.UniformChallenges p) →
    ∀ c, support (u.draw c) = Set.univ
  | _, .done, c => c.val.elim
  | _, .message _ _, ⟨.inl _, h⟩ => nomatch h
  | _, .message _ next, ⟨.inr ⟨x, n⟩, h⟩ => support_uniform (next x) ⟨n, h⟩
  | _, .oracle _ _ _, ⟨.inl _, h⟩ => nomatch h
  | _, .oracle _ _ next, ⟨.inr ⟨⟨⟩, n⟩, h⟩ => support_uniform next ⟨n, h⟩
  | _, @Choreo.UniformChallenges.challenge C inst _ _, ⟨.inl ⟨⟩, _⟩ => by
      change support (@uniformSample C inst) = Set.univ
      simp
  | _, @Choreo.UniformChallenges.challenge _ _ _ next, ⟨.inr ⟨⟨⟩, n⟩, h⟩ => support_uniform next ⟨n, h⟩

/-- Zero error for a full-support uniform oracle implies pointwise honest acceptance. -/
private theorem perfect_of_uniform {In Out : OracleBundle} {A B P Q : Type}
    {p : OracleProtocolSpec} [u : Choreo.HasUniformChallenges p]
    {s : Choreo.OracleScript A In B Out p P Q}
    {relIn : Set ((A × In.Data) × P)} {relOut : Set ((B × Out.Data) × Q)}
    (hc : (Choreo.oracleReduction s).completeness
      (.ofStateless ⟨Choreo.uniformDraw p⟩) relIn relOut 0) :
    Choreo.PerfectlyComplete s relIn relOut := by
  let : MeasurableSpace (Outcome oracleRoles p (fun _ => OracleVerifier.Output B Out × Q)
    (OracleVerifier.Output B Out)) := ⊤
  intro stmt w hrel obs hobs
  specialize hc stmt w hrel
  change 1 - 0 ≤ 𝒟[(StatefulOracle.ofStateless ⟨Choreo.uniformDraw p⟩).experiment
    ((Choreo.oracleReduction s).runOutcome stmt.1 stmt.2 w)] _ at hc
  rw [tsub_zero, Choreo.oracleReduction_runOutcome_eq_jointRun,
    experiment_ofStateless, ← prEvent_eq_evalDist_of_discrete] at hc
  have hs := (prEvent_eq_one_iff _ _).mp (le_antisymm (prEvent_le_one _) hc)
  have hm : obs ∈ support (simulateQ (QueryImpl.id' unifSpec +
      (⟨Choreo.uniformDraw p⟩ : QueryImpl (challengeSpec oracleRoles p) ProbComp))
      (Choreo.jointRun s stmt.1 stmt.2 w)) := by
    rw [support_simulateQ_of_support_eq_univ]
    · exact hobs
    · rintro (q | q)
      · exact support_query _
      · exact support_uniform u.uniform q
  obtain ⟨v, hv, rfl, hout⟩ := OutputJudgement.ofPair_honest_iff.mp (hs obs hm)
  exact ⟨hv, hout⟩

/-- The first six coordinates of a native point are exactly its word bits. -/
private theorem head_eq_bits (x : Fin slotCount → F128) :
    Hosted.prefixHead wordBits x = fun i => x (bitSlot i) := by
  funext i
  exact dite_eq_left (show i.val < slotCount from i.isLt.trans_le (by decide))

/-- The configured output omits the native exit equation from the honest prefix output. -/
private theorem project_honest {shapes : List Hosted.MemberShape} (gathers : Gathers bundle shapes)
    (input : GatheredInput domain shapes.length) (c : Fin 2 → F128)
    (out : Hosted.PrefixOutput slotsShape shapes) (d : bundle.Data)
    (truth : (out, d) ∈ Hosted.prefixOutputLanguage (slotsNative routing input.input c)
      gathers wordBits) :
    (gatheredOutput (shapes := shapes) input c out, d) ∈ gatheredOutputLanguage routing gathers := by
  obtain ⟨values, residual⟩ := truth.1
  constructor
  · intro router
    change out.2.2.1 (routerIndex router) = routing.foldValue d input.input.cyclePoint out.1 router
    change out.2.2.1 = nativeValues routing input.input d out.1 at values
    erw [values, nativeValues_def]
    cases router <;> rfl
  · erw [head_eq_bits] at residual
    exact residual

/-- The configured batch is complete with error zero. -/
theorem configured_complete : ConfiguredComplete := by
  intro domain bundle routing shapes gathers sums matchesFinal shape oracle
  cases shapes with
  | nil => exact native_complete routing sums matchesFinal oracle
  | cons first rest =>
    apply Choreo.oracleReduction_completeness_of_jointRun
    rintro ⟨input, data⟩ ⟨⟩ truth obs hobs
    have hp : Hosted.PrefixShape slotsShape (first :: rest) wordBits :=
      ⟨List.length_pos_of_ne_nil (by simp), fun m hm => (shape m hm).1, by decide, by decide⟩
    simp only [Choreo.jointRun, configuredProtocol, prefixedProtocol, Choreo.jointRunAux, mem_support_bind_iff,
      Choreo.support_simulateQ_liftChalChallenge, mem_support_pure_iff] at hobs
    obtain ⟨c, _, o, ho, rfl⟩ := hobs
    have hi : (prefixClaims input c, data) ∈ Hosted.hostInputLanguage
        (slotsNative routing input.input c) gathers := by
      constructor
      · intro claim
        change Fin 1 at claim
        change prefixClaims input c (Fin.castAdd (first :: rest).length claim) = _
        rw [prefixClaims, Fin.addCases_left]
        exact slotsNative_sums_to_claim domain bundle routing sums matchesFinal _ data c truth.1
      · intro j
        change prefixClaims input c (Fin.natAdd 1 j) = _
        rw [prefixClaims, Fin.addCases_right]
        exact truth.2 j
    have complete := perfect_of_uniform (Hosted.prefix_complete _ gathers wordBits hp
      (slotsNative_terms_agree domain bundle routing matchesFinal input.input c) _)
    obtain ⟨mid, hmid, tail, htail, heq⟩ := Choreo.support_jointRunAux_bindPath _ _ _ _ _ o ho
    have hm := complete (prefixClaims input c, data) () hi mid hmid
    rw [hm.1] at htail
    simp only [Choreo.jointRunAux, mem_support_pure_iff] at htail
    subst tail
    dsimp only
    rw [heq]
    exact ⟨rfl, project_honest routing gathers input c _ _ hm.2⟩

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

/-- A true final equation suffices for the output language of the native loop. -/
private theorem loop_final (terminal : routing.FinalValueMatches) {n : ℕ} (e : F128)
    (x : SlotStatement domain n) (data : bundle.Data)
    (tr : OracleTranscript (quadraticCodec.sumcheckProtocolSpec n)) :
    let out := ((slotSummand routing).sumcheckWith ![0, 1] quadraticCodec n Unit (e, x)).eval data tr
    out.2.1.1 = x.batchingCoefficient * sumRouters (fun r =>
      routing.routeWeight x.input.rowPoint x.laneCoefficients out.2.1.2.point r *
        routing.foldValue out.2.2 x.input.cyclePoint out.2.1.2.point r) →
    out.2 ∈ (slotSummand routing).language ![0, 1] 0 := by
  intro out checked
  obtain ⟨hi, hc, hβ⟩ := loop_keeps routing e x data tr
  apply ((slotSummand routing).mem_language_zero ![0, 1] out.2.1.1 out.2.1.2 out.2.2).mpr
  refine (terminal out.2.2 out.2.1.2).trans ?_
  rw [← hi, ← hc, ← hβ] at checked
  exact checked.symm

/-- The native loop reduces its cube sum to the weighted fold equation at the recorded point. -/
private theorem loop_checked (terminal : routing.FinalValueMatches) {n : ℕ} (e : F128)
    (x : SlotStatement domain n) (data : bundle.Data) :
    Checked ((slotSummand routing).sumcheckWith ![0, 1] quadraticCodec n Unit (e, x)) data
      (((e, x), data) ∈ (slotSummand routing).language ![0, 1] n)
      (fun out d => out.1 = x.batchingCoefficient * sumRouters fun r =>
        routing.routeWeight x.input.rowPoint x.laneCoefficients out.2.point r *
          routing.foldValue d x.input.cyclePoint out.2.point r)
      (quadraticCodec.sumcheckRbrError n) :=
  Checked.of_sound ((slotSummand routing).sumcheckWith_rbrSoundness ![0, 1] quadraticCodec n)
    id (loop_final routing terminal e x data)

/-- A false lane claim can vanish at the scaling draw only when the scale is zero. -/
private theorem native_checked (sums : routing.SumsToClaim) (terminal : routing.FinalValueMatches)
    (input : Input domain) (data : bundle.Data) :
    Checked (nativeProtocol domain routing input) data ((input, data) ∈ inputLanguage routing)
      (fun out d => (out, d) ∈ outputLanguage routing) routerSlotsRoundError := by
  unfold nativeProtocol
  apply Checked.draw (fun c => slotClaim input c = slotClaim (trueInput routing input data) c)
    (lane_error routing input data)
  intro c
  apply Checked.draw (fun β => β * slotClaim input c = β * slotClaim (trueInput routing input data) c)
  · intro wrong
    refine (prEvent_mono _ _ (fun β => β = 0) fun β eq => ?_).trans
      (SampleableType.prEvent_uniformSample_eq_singleton (0 : F128)).le
    by_contra ne
    exact wrong (mul_left_cancel₀ ne eq)
  intro β
  let S := slotSummand routing
  let x := initialStatement input c β
  have loop := loop_checked routing terminal (β * slotClaim input c) x data
  refine Checked.bind (loop.weaken ?_ (fun _ _ h => h)) ?_
  · intro h
    exact ((S.mem_language ![0, 1] _ _ _).mp h).symm.trans
      (initial_sum routing sums terminal input data c β)
  rintro ⟨e, point⟩ d
  refine ⟨.messageKeep fun folds => .done fun hn accept => hn ?_⟩
  have truth : folds = routing.foldValue d input.cyclePoint point.point := funext accept.2
  erw [← truth]
  exact of_decide_eq_true (accept.1 _ List.mem_cons_self)

/-- All seventeen native coordinates have degree two. -/
private theorem native_degree : Hosted.nativeMaxDegree slotsShape = 2 :=
  Finset.sup_const (Finset.univ_nonempty (α := Fin slotCount)) 2

/-- Merging six-round quadratic members leaves the native schedule unchanged. -/
private theorem prefix_degree (shapes : List Hosted.MemberShape) (shape : GatherShape shapes)
    (i : Fin wordBits) : Hosted.prefixDegreeSchedule slotsShape shapes wordBits i = 2 := by
  induction shapes with
  | nil => exact native_degree
  | cons m ms ih =>
    have degree := (shape m List.mem_cons_self).2
    have tail := ih (fun j hj => shape j (List.mem_cons_of_mem _ hj))
    unfold Hosted.prefixDegreeSchedule at tail ⊢
    rw [List.foldr_cons, tail]
    split <;> simp [degree]

/-- The prefix point of the assembled slot vector consists of the six head draws. -/
private theorem head_of_point (x : Fin wordBits → F128)
    (y : Fin (slotsShape.rounds - wordBits) → F128) :
    Hosted.prefixHead wordBits (Hosted.prefixPoint (rounds := slotsShape.rounds) wordBits x y) = x := by
  funext i
  have lt : i.val < slotsShape.rounds := i.isLt.trans_le (by decide)
  simp only [Hosted.prefixHead, dite_eq_left lt, Hosted.prefixPoint, dite_eq_left i.isLt]

/-- The pending residual and true native values are the only output facts needed for soundness. -/
private def prefixResult (native : Hosted.NativePart bundle slotsShape)
    {shapes : List Hosted.MemberShape} (gathers : Gathers bundle shapes)
    (out : Hosted.PrefixOutput slotsShape shapes) (d : bundle.Data) : Prop :=
  out.2.2.1 = native.values d out.1 ∧
    out.2.2.2.2 = ∑ j : Fin shapes.length, out.2.1 (Fin.natAdd 1 j) *
      MvPolynomial.eval (Hosted.prefixHead wordBits out.1)
        (Hosted.prefixMemberPolynomial wordBits (gathers j) d)

/-- The continuation tests the exit, while the residual fixes the members' share of the claim. -/
private theorem prefix_checked (native : Hosted.NativePart bundle slotsShape)
    {shapes : List Hosted.MemberShape} (gathers : Gathers bundle shapes)
    (shape : GatherShape shapes) (terms : Hosted.NativeTermsAgree native)
    (claims : Fin (1 + shapes.length) → F128) (data : bundle.Data) :
    Checked (Hosted.prefixProtocol native gathers wordBits claims) data
      ((claims, data) ∈ Hosted.hostInputLanguage native gathers) (prefixResult native gathers)
      (Hosted.prefixRbrError slotsShape shapes wordBits) := by
  let ds := Hosted.prefixDegreeSchedule slotsShape shapes wordBits
  have bound : Finset.univ.sup ds = 2 := by
    rw [show ds = fun _ => 2 from funext (prefix_degree shapes shape)]
    exact Finset.sup_const Finset.univ_nonempty _
  unfold Hosted.prefixProtocol Hosted.prefixRbrError
  apply Checked.bind (mid := fun out d =>
    out.1 = Hosted.cubeSum (Hosted.prefixHeadPolynomial native gathers wordBits out.2.1 d))
  · refine ⟨.oracleChallenge (fun w => dotProduct w claims =
        Hosted.cubeSum (Hosted.prefixHeadPolynomial native gathers wordBits w data))
      (prefix_weight_error native gathers shape claims data) fun w => .done fun hn h => hn h.2⟩
  rintro ⟨target, weights, _⟩ d
  have head := Checked.scheduled (Finset.univ.sup ds) wordBits ds
    (fun i => (prefix_degree shapes shape i).trans bound.symm)
    (Hosted.prefixHeadPolynomial native gathers wordBits weights)
    (fun d i => (head_degree_le native gathers shape weights d i).trans_eq bound.symm)
    target d (fun _ => True)
  refine Checked.bind (head.weaken (fun h => h.2) (fun _ _ h => ⟨trivial, h⟩)) ?_
  rintro ⟨claim, _, xs⟩ d
  let x := Hosted.pointOfChallenges wordBits xs
  apply Checked.message
  intro exit
  let pending := fun data => claim - exit = ∑ j : Fin shapes.length,
    weights (Fin.natAdd 1 j) * MvPolynomial.eval x
      (Hosted.prefixMemberPolynomial wordBits (gathers j) data)
  have tail := Checked.scheduled (Hosted.nativeMaxDegree slotsShape) _
    (Hosted.prefixTailDegreeSchedule slotsShape wordBits) (fun _ => rfl)
    (Hosted.prefixTailPolynomial native shapes wordBits weights x)
    (fun d i => (tail_degree_le native shapes weights x d i).trans_eq native_degree.symm)
    exit d pending
  refine Checked.bind (tail.weaken ?_ (fun _ _ h => h)) ?_
  · rintro ⟨residual, trueExit⟩
    have split := ((Hosted.prefix_sum_identity native gathers wordBits (by decide) weights d).2 x).1
    refine Eq.trans ?_ split.symm
    rw [← trueExit, add_comm]
    exact sub_eq_iff_eq_add.mp residual
  rintro ⟨finalClaim, _, ys⟩ d
  let y := Hosted.pointOfChallenges (slotsShape.rounds - wordBits) ys
  let point := Hosted.prefixPoint (rounds := slotsShape.rounds) wordBits x y
  refine ⟨.messageKeep fun values => .done fun hn accept => hn ?_⟩
  have folds : values = native.values d point := accept.2.1
  have check : finalClaim = ∑ j : Fin slotsShape.claimCount,
      Hosted.nativeWeight (shape := slotsShape) (shapes := shapes) weights j *
        native.term point values j :=
    of_decide_eq_true (accept.1 _ (List.mem_cons_of_mem _ List.mem_cons_self))
  constructor
  · have residual := accept.2.2
    change claim - exit = ∑ j : Fin shapes.length, weights (Fin.natAdd 1 j) *
      MvPolynomial.eval (Hosted.prefixHead wordBits point)
        (Hosted.prefixMemberPolynomial wordBits (gathers j) d) at residual
    rw [show Hosted.prefixHead wordBits point = x from head_of_point x y] at residual
    exact residual
  · refine check.trans (Eq.trans ?_
      (((Hosted.prefix_sum_identity native gathers wordBits (by decide) weights d).2 x).2 y).symm)
    rw [folds]
    exact Finset.sum_congr rfl fun j _ => congrArg (_ * ·) (terms d point j)

/-- A false gather stays false for every lane draw. A false lane triple costs at most $1/q$. -/
private theorem lanes_with_gathers (sums : routing.SumsToClaim)
    (terminal : routing.FinalValueMatches) {shapes : List Hosted.MemberShape}
    (gathers : Gathers bundle shapes) (input : GatheredInput domain shapes.length)
    (data : bundle.Data) (wrong : (input, data) ∉ gatheredInputLanguage routing gathers) :
    Pr{let c ← $ᵗ (Fin 2 → F128)}[(prefixClaims input c, data) ∈
      Hosted.hostInputLanguage (slotsNative routing input.input c) gathers] ≤
      (Fintype.card F128 : ℝ≥0∞)⁻¹ := by
  by_cases lanes : (input.input, data) ∈ inputLanguage routing
  · refine (prEvent_eq_zero_of_forall_not _ _ fun c h => wrong ⟨lanes, ?_⟩).trans_le bot_le
    intro j
    have gather := h.2 j
    change prefixClaims input c (Fin.natAdd 1 j) = _ at gather
    rw [prefixClaims, Fin.addCases_right] at gather
    exact gather
  refine (prEvent_mono _ _ _ fun c h => ?_).trans (lane_error routing input.input data lanes)
  have claim := h.1 (0 : Fin 1)
  change prefixClaims input c (Fin.castAdd shapes.length (0 : Fin 1)) =
    Hosted.cubeSum (nativePolynomial routing input.input c data) at claim
  rw [prefixClaims, Fin.addCases_left, native_sum routing sums terminal] at claim
  exact claim

/-- Reading folds by router and the residual at the word bits recovers the two prefix tests. -/
private theorem prefix_of_gathered {shapes : List Hosted.MemberShape}
    (gathers : Gathers bundle shapes) (input : GatheredInput domain shapes.length)
    (c : Fin 2 → F128) (out : Hosted.PrefixOutput slotsShape shapes) (d : bundle.Data)
    (truth : (gatheredOutput (shapes := shapes) input c out, d) ∈
      gatheredOutputLanguage routing gathers) :
    prefixResult (slotsNative routing input.input c) gathers out d := by
  constructor
  · funext i
    change Fin 5 at i
    have hi : routerIndex (routerAt i) = i := by fin_cases i <;> rfl
    have fold := truth.1 (routerAt i)
    change out.2.2.1 (routerIndex (routerAt i)) =
      routing.foldValue d input.input.cyclePoint out.1 (routerAt i) at fold
    rw [hi] at fold
    exact fold.trans (nativeValues_def routing input.input d out.1 i).symm
  · erw [head_eq_bits]
    exact truth.2

/-- The lane draw precedes the hosted reduction, whose last two tests give the configured output. -/
private theorem prefixed_checked (sums : routing.SumsToClaim) (terminal : routing.FinalValueMatches)
    {shapes : List Hosted.MemberShape} (gathers : Gathers bundle shapes) (shape : GatherShape shapes)
    (input : GatheredInput domain shapes.length) (d : bundle.Data) :
    Checked (prefixedProtocol domain routing gathers input) d
      ((input, d) ∈ gatheredInputLanguage routing gathers)
      (fun out data => (out, data) ∈ gatheredOutputLanguage routing gathers)
      (prefixedRoundError shapes) := by
  unfold prefixedProtocol
  apply Checked.draw (fun c => (prefixClaims input c, d) ∈
    Hosted.hostInputLanguage (slotsNative routing input.input c) gathers)
    (lanes_with_gathers routing sums terminal gathers input d)
  intro c
  refine Checked.bind (prefix_checked _ gathers shape
    (slotsNative_terms_agree domain bundle routing terminal input.input c) (prefixClaims input c) d) ?_
  exact fun out data => ⟨.done fun hn ha =>
    hn (prefix_of_gathered routing gathers input c out data ha.2)⟩

/-- The configured batch is round-by-round sound, with the error of each challenge given by
`configuredRoundError`. -/
theorem configured_round_by_round_sound : ConfiguredRoundByRoundSound := by
  intro domain bundle routing shapes gathers sums terminal shape
  apply Checked.sound
  cases shapes with
  | nil => exact native_checked routing sums terminal
  | cons _ _ => exact prefixed_checked routing sums terminal gathers shape

/-- The configured batch is round-by-round knowledge sound with an empty auxiliary witness, with
the error of each challenge given by `configuredRoundError`. -/
theorem configured_knowledge_sound : ConfiguredKnowledgeSound := by
  intro domain bundle routing shapes gathers sums terminal shape
  exact Choreo.rbrKnowledgeSoundnessUsing_of_rbrSoundnessUsing
    (configured_round_by_round_sound domain bundle routing shapes gathers sums terminal shape)

/-- A protocol with a single challenge charges its error exactly once. -/
private theorem single_draw_error {C : Type} (err : ℝ≥0∞)
    (path : Path (OracleProtocolSpec.challenge C OracleProtocolSpec.done)) :
    ∑ _node ∈ challengeNodesOn oracleRoles
      (OracleProtocolSpec.challenge C OracleProtocolSpec.done) path, err = err := by
  obtain ⟨_, ⟨⟩⟩ := path
  rw [sum_challengeNodesOn_receiver (h := rfl), challengeNodesOn_pure, Finset.sum_empty, add_zero]

/-- A scheduled quadratic loop charges $2/q$ once per coordinate. -/
private theorem scheduled_cost (b n : ℕ) (ds : Fin n → ℕ) (deg : ∀ i, ds i = 2)
    (path : Path (Hosted.scheduledSumcheckProtocolSpec b (Hosted.degreeLeftOf ds) n)) :
    ∑ c ∈ challengeNodesOn oracleRoles _ path, Hosted.scheduledRbrError b (Hosted.degreeLeftOf ds) n c ≤
      (n : ℝ≥0∞) * (((2 : ℝ≥0) / Fintype.card F128 : ℝ≥0) : ℝ≥0∞) := by
  unfold Hosted.scheduledRbrError
  refine (Choreo.sum_challengeNodesOn_repeatDownNodes_le n OracleProtocolSpec.done _ _
    (fun _ => (((2 : ℝ≥0) / Fintype.card F128 : ℝ≥0) : ℝ≥0∞)) 0 ?_
    (fun path => by rcases path with ⟨⟩; simp) path).trans_eq ?_
  · intro k tr
    refine ((Hosted.scheduledCodec b (Hosted.degreeLeftOf ds k)).sum_challengeNodesOn_roundProtocolSpec_le
      _ tr).trans_eq ?_
    simp [Hosted.degreeLeftOf, k.isLt, deg]
  · simp [nsmul_eq_mul]

/-- The exit message and the final folds add no cost between the two scheduled loops. -/
private theorem hosted_cost (shapes : List Hosted.MemberShape) (shape : GatherShape shapes)
    (path : Path (Hosted.prefixProtocolSpec slotsShape shapes wordBits)) :
    ∑ c ∈ challengeNodesOn oracleRoles (Hosted.prefixProtocolSpec slotsShape shapes wordBits) path,
      Hosted.prefixRbrError slotsShape shapes wordBits c ≤
        (Fintype.card F128 : ℝ≥0∞)⁻¹ +
          ((wordBits : ℝ≥0∞) * (((2 : ℝ≥0) / Fintype.card F128 : ℝ≥0) : ℝ≥0∞) +
          ((slotsShape.rounds - wordBits : ℕ) : ℝ≥0∞) *
            (((2 : ℝ≥0) / Fintype.card F128 : ℝ≥0) : ℝ≥0∞)) := by
  let parts := append
    (Batching.combineClaimsProtocolSpec (Fin (slotsShape.claimCount + shapes.length) → F128))
    fun _ => append (Hosted.prefixHeadProtocolSpec slotsShape shapes wordBits) fun _ =>
      append (OracleProtocolSpec.message F128 fun _ => OracleProtocolSpec.done) fun _ =>
        append (Hosted.prefixTailProtocolSpec slotsShape wordBits) fun _ =>
          OracleProtocolSpec.message (Fin slotsShape.valueCount → F128) fun _ =>
            OracleProtocolSpec.done
  change ∑ c ∈ challengeNodesOn oracleRoles parts path,
    Hosted.prefixRbrError slotsShape shapes wordBits c ≤ _
  simp only [parts, Hosted.prefixRbrError, sum_challengeNodesOn_combineDraw,
    Finset.sum_const_zero, add_zero, zero_add]
  exact add_le_add (single_draw_error _ _).le
    (add_le_add (scheduled_cost _ _ _ (prefix_degree _ shape) _)
      (scheduled_cost _ _ (Hosted.prefixTailDegreeSchedule slotsShape wordBits)
        (fun _ => native_degree) _))

/-- The errors along any execution of the configured batch sum to at most $36/2^{128}$. -/
theorem configured_path_error_le : ConfiguredPathErrorLe := by
  intro shapes shape path
  cases shapes with
  | nil =>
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
  | cons first rest =>
    change ∑ node ∈ challengeNodesOn oracleRoles (prefixedProtocolSpecParts (first :: rest)) path,
      prefixedRoundError (first :: rest) node ≤ _
    simp only [prefixedRoundError, sum_challengeNodesOn_combineDraw,
      Finset.sum_const_zero, add_zero]
    refine (add_le_add (single_draw_error _ _).le (hosted_cost _ shape _)).trans_eq ?_
    have card : Fintype.card F128 = 2 ^ 128 := field_card_eq_two_pow_128
    simp only [ENNReal.coe_div (by simp : (Fintype.card F128 : ℝ≥0) ≠ 0), ENNReal.coe_natCast]
    rw [card, show slotsShape.rounds - wordBits = 11 by decide]
    unfold wordBits
    push_cast
    simp only [div_eq_mul_inv]
    ring_nf

end BinaryJoltQed.Piop.Router.Slots
