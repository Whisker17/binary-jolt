import ArkLib.Data.CodingTheory.ProximityGenerator.ZeroEvading
import ArkLib.Interactive.Choreo.CompletenessError
import BinaryJoltQed.Exec.Bridge
import BinaryJoltQed.Piop.Openings.Statements

/-!
# Security of the ideal, configured and auxiliary openings

The direct check evaluates at Boolean column points. When the family defers, the two
draws reduce its residual and the trace claims to a single quadratic Sum-check. The
endpoint query checks the resulting constant claim on the original oracle bundle, so
the subsequent auxiliary check can use that same bundle on every transcript.

## Main definitions

* `mixedValue`: the true counterpart of `mixedInput`.
* `mixedLanguage`, `scaledLanguage`: the claims after each of the two draws.

## Main results

* `idealOpening_answer`: proof of `IdealOpeningAnswer`.
* `idealOpening_complete`: proof of `IdealOpeningComplete`.
* `idealOpening_round_by_round_sound`: proof of `IdealOpeningRoundByRoundSound`.
* `idealOpening_knowledge_sound`: proof of `IdealOpeningKnowledgeSound`, from round-by-round
  soundness.
* `configured_opening_preserves_oracles`: preservation of the entire bundle.
* `configured_opening_complete`, `configured_opening_round_by_round_sound`,
  `configured_opening_knowledge_sound`: the corresponding results for the configured opening.
* `opening_with_auxiliary_complete`, `opening_with_auxiliary_round_by_round_sound`,
  `opening_with_auxiliary_knowledge_sound`: security of the two openings together.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Openings

open scoped ENNReal Interactive.Choreo.ProtocolNotation
open Interactive Interactive.Choreo Interaction OracleComp PFunctor FreeM Sumcheck
open BinaryJoltQed.Protocol (EvalContext)
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open Reduce.Cycles (TableView BatchShape CyclesOutput familyDeferred committedValuesAt
  columnValuesAt familyGrowthValue outputLanguage baseView)

variable {admitted : Admitted} {O : OracleBundle} {view : TableView admitted O}
  {shape : BatchShape admitted} {access : ColumnAccess view}

/-- ArkLib's cube evaluation uses the same low-first indexing as the verifier. -/
private theorem eval_mle {n : ℕ} (x : Fin n → F128) (f : Fin (2 ^ n) → F128) :
    MvPolynomial.eval x (MvPolynomial.MLE' f) = EvalContext.mleAt x f := by
  rw [MvPolynomial.MLE'_eval, EvalContext.mleAt]
  refine Finset.sum_congr rfl fun i _ => ?_
  have hbits := funext (Exec.bits_finFunctionFinEquiv (F := F128) (finFunctionFinEquiv.symm i))
  rw [Equiv.apply_symm_apply] at hbits
  rw [← Protocol.eq_eq_eqTilde, ← hbits]
  congr 1
  exact Finset.prod_congr rfl fun _ _ => add_right_comm _ _ _

/-- Splitting the witness cube between column and cycle coordinates gives the two successive extensions. -/
private theorem base_agrees (admitted : Admitted) : (baseAccess admitted).Agrees := by
  intro bits x r
  change Fin 8 → F128 at x
  change BitTable admitted at bits
  change (bitsInterface admitted).answer bits (x, r) =
    EvalContext.mleAt x (fun y => EvalContext.mleAt r (fun j => fieldTable bits j y))
  let table := Protocol.BooleanTable.ofTwo 8 admitted.logT (fun y j => fieldTable bits j y)
  erw [bits_answer, ← Exec.BooleanTable.extension_ofTwo (fun y j => fieldTable bits j y) x r]
  change MvPolynomial.eval _ (MvPolynomial.MLE table.eval) = _
  have h := eval_mle (Fin.append x r) (table.eval ∘ finFunctionFinEquiv.symm)
  erw [MvPolynomial.MLE', Function.comp_assoc, Equiv.symm_comp_self, Function.comp_id] at h
  exact h

/-- A Boolean column point selects exactly the indexed column. -/
private theorem mle_bits {n : ℕ} (y : Fin (2 ^ n)) (f : Fin (2 ^ n) → F128) :
    EvalContext.mleAt (Protocol.bits y) f = f y := by
  simp [EvalContext.mleAt, Protocol.eq_bits]

/-- The actual residual and the trace contribution evaluated against the committed data. -/
private def mixedValue (claim : CyclesOutput view shape) (data : O.Data)
    (δ : Fin view.traceColumns → F128) : F128 :=
  (claim.endpoint.map fun e =>
    e.weight * familyGrowthValue view e.claims e.gammas claim.point data).getD 0 +
      ∑ y, δ y * columnValuesAt view claim.point data y

/-- Extending trace weights by zero leaves their dot product on the trace unchanged. -/
private theorem trace_sum (view : TableView admitted O) (δ : Fin view.traceColumns → F128)
    (values : Fin view.committedColumns → F128) :
    ∑ z : Fin view.committedColumns,
      (if h : z.val < view.traceColumns then δ ⟨z.val, h⟩ else 0) * values z =
    ∑ y, δ y * values (view.traceColumn y) := by
  symm
  apply Fintype.sum_of_injective view.traceColumn
    (fun _ _ h => Fin.ext (congrArg (fun z : Fin view.committedColumns => z.val) h))
  · intro z hz
    have h : ¬ z.val < view.traceColumns := fun h => hz ⟨⟨z.val, h⟩, rfl⟩
    simp [h]
  · intro y
    rw [dite_eq_left (show (view.traceColumn y).val < view.traceColumns from y.isLt)]
    rfl

/-- Summing the two weights recovers the residual over all sheets and the trace dot product. -/
private theorem weight_sum (claim : CyclesOutput view shape) (data : O.Data)
    (δ : Fin view.traceColumns → F128) :
    ∑ v, columnWeight claim δ v * committedValuesAt view claim.point data (committedColumn view v)
      = mixedValue claim data δ := by
  let e := finCongr (show 2 ^ columnRounds view = view.committedColumns by
    simp [columnRounds, TableView.committedColumns, pow_add])
  unfold columnWeight mixedValue
  simp only [add_mul, Finset.sum_add_distrib]
  congr 1
  · cases he : claim.endpoint with
    | none => simp
    | some endpoint =>
      simp only [Option.map_some, Option.getD_some, familyGrowthValue, mul_assoc, Finset.sum_mul,
        Finset.mul_sum]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun i _ => ?_
      exact e.sum_comp (fun z => endpoint.weight * (endpoint.gammas i *
        (EvalContext.mleAt claim.point (fun j => (endpoint.claims i).weight j z) *
          committedValuesAt view claim.point data z)))
  · refine Eq.trans (e.sum_comp (fun z =>
      (if h : z.val < view.traceColumns then δ ⟨z.val, h⟩ else 0) *
        committedValuesAt view claim.point data z)) ?_
    exact trace_sum view δ (committedValuesAt view claim.point data)

/-- The symbolic quadratic is the product of the verifier's weight and the oracle value. -/
private theorem eval_column (claim : CyclesOutput view shape) (data : O.Data)
    (δ : Fin view.traceColumns → F128) (α : F128) (q : Fin (columnRounds view) → F128) :
    (columnSummand claim δ α data).val.eval q =
      α * EvalContext.mleAt q (columnWeight claim δ) *
        EvalContext.mleAt q (fun v => committedValuesAt view claim.point data
          (committedColumn view v)) := by
  dsimp only [columnSummand, Hosted.inputOfBounded]
  erw [CPoly.eval_equiv, ← CPoly.coe_polyRingEquiv, RingEquiv.apply_symm_apply,
    MvPolynomial.eval_mul]
  refine congrArg₂ (· * ·) ((eval_mle q _).trans ?_) (eval_mle q _)
  unfold EvalContext.mleAt
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl fun _ _ => mul_left_comm _ _ _

/-- The scaled mixed claim is exactly the input claim of the quadratic Sum-check. -/
private theorem cube_sum (claim : CyclesOutput view shape) (data : O.Data)
    (δ : Fin view.traceColumns → F128) (α : F128) :
    ∑ b : Fin (columnRounds view) → Fin 2,
      (columnSummand claim δ α data).val.eval (![0, 1] ∘ b) = α * mixedValue claim data δ := by
  rw [← weight_sum, Finset.mul_sum, ← finFunctionFinEquiv.sum_comp]
  refine Finset.sum_congr rfl fun b _ => ?_
  have hb : (![0, 1] : Fin 2 → F128) ∘ b = Protocol.bits (finFunctionFinEquiv b) := by
    funext i
    rw [Exec.bits_finFunctionFinEquiv, Function.comp_apply]
    rcases Fin.exists_fin_two.mp ⟨b i, rfl⟩ with h | h <;> simp [h]
  rw [eval_column, hb, mle_bits, mle_bits, mul_assoc]

/-- A random affine combination hides a false constant or coefficient with probability ≤ 1/|F|. -/
private theorem affine_bound {n : ℕ} (a b : F128) (x y : Fin n → F128)
    (hne : ¬ (a = b ∧ x = y)) :
    Pr{let δ ← $ᵗ (Fin n → F128)}[a + ∑ i, δ i * x i = b + ∑ i, δ i * y i] ≤
      (Fintype.card F128 : ℝ≥0∞)⁻¹ := by
  have hv : Fin.cons (a - b) (x - y) ≠ (0 : Fin (n + 1) → F128) := by
    intro he
    apply hne
    constructor
    · simpa [sub_eq_zero] using congrFun he 0
    · funext i
      simpa [sub_eq_zero] using congrFun he i.succ
  have h := CoreDefinitions.prob_dotProduct_affineSpaceGenerator_eq_zero_le n _ hv
  rw [one_div] at h
  refine le_trans (prEvent_mono _ _ _ ?_) h
  intro δ he
  simp only [CoreDefinitions.AffineSpaceGenerator, dotProduct, Fin.sum_univ_succ,
    Fin.cons_zero, Fin.cons_succ, one_mul, Pi.sub_apply, mul_sub, Finset.sum_sub_distrib]
  rw [sub_add_sub_comm, sub_eq_zero, he]

section Composition

variable {In Mid Out : OracleBundle} {X Y : Type} {p : OracleProtocolSpec}

/-- Acceptance of every honest run from one input, with no further output obligation. -/
private def Honest (s : Choreo .oracle (.base In) Out Unit Unit Y p) (data : In.Data) : Prop :=
  ∀ o ∈ support (s.jointRunAux () data true), o.2.2 = some o.2.1.1

/-- A final verifier computation accepts when its checks pass. -/
private theorem honest_finish (m : OracleMap In Out)
    (decision : Choreo.VerifierComp (.base In) Y) (data : In.Data)
    (h : ((Choreo.finish (m := .oracle) (c := .base In) (Q := Unit) m decision).eval
      data ⟨⟩).1.all VerifierCheck.holds = true) :
    Honest (.finish m decision) data := by
  intro o ho
  rw [Choreo.jointRunAux_finish, mem_support_pure_iff] at ho
  subst o
  rw [Choreo.eval] at h
  simp only [h, Bool.and_true, ite_true]

/-- Acceptance for every challenge implies acceptance of the honest run. -/
private theorem honest_challenge {C : Type}
    (k : C → Choreo .oracle (.base In) Out Unit Unit Y p) (data : In.Data)
    (h : ∀ c, Honest (k c) data) : Honest (.challenge C k) data := by
  intro o ho
  simp only [jointRunAux_challenge, mem_support_bind_iff,
    support_simulateQ_liftChalChallenge, mem_support_pure_iff] at ho
  obtain ⟨c, _, res, hr, rfl⟩ := ho
  exact h c res hr

/-- The second script may rely on any property of the first script's actual output. -/
private theorem honest_bind (s : Choreo .oracle (.base In) Mid Unit Unit X p)
    (k : X → Choreo .oracle (.base Mid) Out Unit Unit Y OracleProtocolSpec.done)
    (data : In.Data) (post : Set (X × Mid.Data))
    (hs : ∀ o ∈ support (s.jointRunAux () data true),
      o.2.2 = some o.2.1.1 ∧ o.2.1.1 ∈ post)
    (hk : ∀ tr, (s.eval data tr).2 ∈ post → Honest (k (s.eval data tr).2.1) (s.eval data tr).2.2) :
    Honest (s.bind k) data := by
  intro o ho
  obtain ⟨first, hf, last, hl, he⟩ := Choreo.support_jointRunAux_bindPath
    (p₂ := fun _ => OracleProtocolSpec.done) s (fun _ => k) () data true o ho
  obtain ⟨hv, hp⟩ := hs first hf
  rw [hv, Option.isSome_some] at hl
  rw [Choreo.jointRunAux_claim_eq_evalClaim s () data true first hf] at hl hp
  rw [he]
  exact hk first.1 hp last hl

/-- Pointwise honest acceptance suffices for completeness against every challenge oracle. -/
private theorem complete_of_honest (s : Choreo.OracleScript X In Y Out p)
    (L : Set (X × In.Data)) (h : ∀ x d, (x, d) ∈ L → Honest (s x) d) :
    Choreo.PerfectlyComplete s {q | q.1 ∈ L} Set.univ := by
  rintro ⟨x, d⟩ ⟨⟩ hx o ho
  exact ⟨h x d hx o ho, Set.mem_univ _⟩

/-- Soundness with the uniform sampler and a transcript predicate at the leaves. -/
private abbrev Sound (p : OracleProtocolSpec) [Choreo.HasUniformChallenges p]
    (L : Set X) (accept : X → OracleTranscript p → Prop)
    (ε : ChallengeNode oracleRoles p → ℝ≥0∞) :=
  Interactive.rbrSoundnessUsing oracleRoles p L accept ⟨Choreo.uniformDraw p⟩ ε

/-- With no output obligation the leaf predicate is just the conjunction of the checks. -/
private theorem sound_of_checks [Choreo.HasUniformChallenges p]
    (s : Choreo.OracleScript X In Y Out p) (L : Set (X × In.Data))
    (ε : ChallengeNode oracleRoles p → ℝ≥0∞)
    (h : Sound p L (fun x tr => ((s x.1).eval x.2 tr).1.all VerifierCheck.holds = true) ε) :
    (Choreo.oracleVerifier s).rbrSoundnessUsing L Set.univ ⟨Choreo.uniformDraw p⟩ ε := by
  rw [OracleVerifier.rbrSoundnessUsing_iff]
  have he : (fun x : X × In.Data => fun tr =>
      (Choreo.oracleVerifier s).validAcceptance x tr Set.univ) =
      fun x tr => ((s x.1).eval x.2 tr).1.all VerifierCheck.holds = true := by
    funext x tr
    exact propext (by rw [Choreo.oracleVerifier_validAcceptance_iff s x.1 x.2,
      List.all_eq_true, and_iff_left (Set.mem_univ _)])
  rw [he]
  exact h

/-- With no output obligation, the empty witness suffices for every accepting output. -/
private theorem knowledge_of_sound [Choreo.HasUniformChallenges p]
    (script : Choreo.OracleScript X In Y Out p) (input : Set (X × In.Data))
    (error : ChallengeNode oracleRoles p → ℝ≥0∞)
    (sound : (Choreo.oracleVerifier script).rbrSoundness input Set.univ error) :
    (Choreo.oracleVerifier script).rbrKnowledgeSoundness
      (fun stmt (_ : Unit) => stmt ∈ input) (fun _ _ _ (_ : Unit) => True) error :=
  Choreo.rbrKnowledgeSoundnessUsing_of_rbrSoundnessUsing
    (s := script) (outputLanguage := Set.univ) sound

/-- A final deterministic check contributes no error. -/
private theorem sound_done (L : Set X) (A : X → OracleTranscript OracleProtocolSpec.done → Prop)
    (h : ∀ x, A x ⟨⟩ → x ∈ L) : Sound OracleProtocolSpec.done L A (fun _ => 0) :=
  RBRSoundnessTree.toRbrSoundnessUsing oracleRoles _ _ _ _ fun x hx =>
    .done fun _ ha => hx (h x ha)

/-- Append a deterministic check of a fixed predicate after mapping the input to the prefix. -/
private theorem sound_finish [Choreo.HasUniformChallenges p] {L : Set Y}
    {A : Y → OracleTranscript p → Prop} {ε : ChallengeNode oracleRoles p → ℝ≥0∞}
    (hs : Sound p L A ε) (f : X → Y) (gate : X → Prop) (input : Set X)
    (hinput : ∀ x, x ∈ input ↔ gate x ∧ f x ∈ L)
    (accept : X → OracleTranscript (p.append fun _ => OracleProtocolSpec.done) → Prop)
    (h : ∀ x tr, accept x (Generic.Transcript.append p (fun _ => OracleProtocolSpec.done)
      tr ⟨⟩) → gate x ∧ A (f x) tr) :
    Sound (p.append fun _ => OracleProtocolSpec.done) input accept
      (combineDraw (m := fun _ => ℝ≥0∞) oracleRoles p (fun _ => OracleProtocolSpec.done) ε
        fun _ _ => 0) := by
  obtain ⟨F, hF⟩ := hs
  have hPrefix : Sound p input (fun x tr => gate x ∧ A (f x) tr) ε := by
    rw [show input = {x | gate x ∧ f x ∈ L} from Set.ext hinput]
    let G := F.extendToLanguage.comap f (accepts' := fun x tr => A (f x) tr) (fun _ _ ha => ha)
    refine ⟨G.condition gate (fun _ _ ha => ha), fun x _ => ?_⟩
    exact StateFunction.BoundedAt.condition (StateFunction.BoundedAt.comap
      (StateFunction.BoundedAt.extendToLanguage hF (f x)))
  unfold Sound
  rw [Choreo.uniformDraw_append]
  refine rbrSoundnessUsing_append oracleRoles (protocol₂ := fun _ => OracleProtocolSpec.done)
    (draw₂ := fun _ => ⟨Choreo.uniformDraw OracleProtocolSpec.done⟩)
    (Lmid := fun tr => {x | gate x ∧ A (f x) tr}) hPrefix ?_ (fun _ _ ha => ha)
  intro tr
  exact sound_done _ _ (fun x => h x tr)

/-- Prepend a uniform draw whose only error is reaching the next language from a false claim. -/
private theorem sound_draw {C : Type} [SampleableType C] [Choreo.HasUniformChallenges p]
    (L : Set X) (next : C → Set X) (e : ℝ≥0∞) (ε : ChallengeNode oracleRoles p → ℝ≥0∞)
    (accept : X → OracleTranscript (OracleProtocolSpec.challenge C p) → Prop)
    (bound : ∀ x ∉ L, Pr{let c ← $ᵗ C}[x ∈ next c] ≤ e)
    (suffix : ∀ c, Sound p (next c) (fun x tr => accept x ⟨c, tr⟩) ε) :
    Sound (FreeM.append (scaleProtocolSpec C) fun _ => p) L accept
      (combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (scaleProtocolSpec C)
        (fun _ => p) (fun _ => e) fun _ => ε) := by
  have hPrefix : Sound (scaleProtocolSpec C) L (fun x tr => x ∈ next tr.1) (fun _ => e) := by
    refine RBRSoundnessTree.toRbrSoundnessUsing oracleRoles _ _ _ _ fun x hx => ?_
    exact .oracleChallenge (fun c => x ∈ next c) (fun _ => bound x hx)
      fun _ => .done fun hn ha => hn ha
  unfold Sound
  rw [Choreo.uniformDraw_append]
  refine rbrSoundnessUsing_append oracleRoles (protocol₂ := fun _ => p)
    (draw₂ := fun _ => ⟨Choreo.uniformDraw p⟩)
    (Lmid := fun tr => next tr.1) hPrefix ?_ (fun _ _ ha => ha)
  rintro ⟨c, ⟨⟩⟩
  exact suffix c

end Composition

/-- A query through the input handle returns the extension and contributes no checks. -/
private theorem eval_bitsAt (hAgree : access.Agrees) (data : O.Data)
    (q : Fin (columnRounds view) → F128) (r : Fin admitted.logT → F128) :
    VerifierComp.eval (c := .base O) data (access.bitsAt (OracleMap.id O) q r) =
      ([], EvalContext.mleAt q (fun v => committedValuesAt view r data (committedColumn view v))) :=
  Prod.ext rfl (hAgree data q r)

/-- The direct verifier checks precisely the nondeferred output language. -/
private theorem direct_checks (hAgree : access.Agrees) (hDeferred : familyDeferred view shape = false)
    (claim : CyclesOutput view shape) (data : O.Data) :
    ((directOpening view shape access claim).eval data ⟨⟩).1.all VerifierCheck.holds = true ↔
      (claim, data) ∈ outputLanguage view shape := by
  simp only [directOpening, withInputOracles, Choreo.eval,
    VerifierComp.eval_monadBind, VerifierComp.eval_check, VerifierComp.eval_monadPure]
  erw [VerifierComp.eval_ofFn_of_checks_eq_nil _ _ _ (fun _ => rfl)]
  simp only [eval_bitsAt hAgree, mle_bits, List.nil_append, List.cons_append,
    List.all_cons, List.all_nil, Bool.and_true, Bool.and_eq_true, decide_eq_true_eq]
  change claim.endpoint.isNone = true ∧
    (∀ y, columnValuesAt view claim.point data y = claim.columns y) ↔ _
  cases he : claim.endpoint with
  | none =>
    simp only [outputLanguage, Set.mem_ofPred_eq, he, hDeferred, Option.isSome_none,
      Option.isNone_none, true_and, Option.not_mem_none, false_implies, implies_true, and_true]
    exact ⟨fun h => (funext h).symm, fun h i => congrFun h.symm i⟩
  | some e => simp [outputLanguage, he, hDeferred]

/-- The direct script is a single final computation. -/
private theorem direct_honest (hAgree : access.Agrees) (hDeferred : familyDeferred view shape = false)
    (claim : CyclesOutput view shape) (data : O.Data)
    (h : (claim, data) ∈ outputLanguage view shape) :
    Honest (directOpening view shape access claim) data := by
  apply honest_finish
  exact (direct_checks hAgree hDeferred claim data).mpr h

/-- Ending a script by discarding its oracles leaves its checks unchanged. -/
private theorem discard_checks {bundle : OracleBundle}
    (script : Choreo .oracle (.base bundle) bundle Unit Unit Unit OracleProtocolSpec.done)
    (data : bundle.Data) :
    let discard : Choreo.OracleScript Unit bundle Unit .empty OracleProtocolSpec.done :=
      fun _ => .finish (OracleMap.toEmpty _) (.pure ())
    ((script.bind discard).eval data ⟨⟩).1 = (script.eval data ⟨⟩).1 := by
  intro discard
  erw [Choreo.eval_bind script discard data ⟨⟩ ⟨⟩]
  exact List.append_nil _

/-- Discarding the base bundle adds no checks to the direct opening. -/
private theorem ideal_checks (admitted : Admitted)
    (claim : CyclesOutput (baseView admitted) (BatchShape.base admitted))
    (data : BitTable admitted) :
    ((idealOpening admitted claim).eval data ⟨⟩).1.all VerifierCheck.holds = true ↔
      (claim, data) ∈ inputLanguage admitted := by
  unfold idealOpening
  erw [discard_checks]
  exact direct_checks (base_agrees admitted) (shape := BatchShape.base admitted) rfl claim data

/-- The symbolic rounds retain both the challenge list and the original oracle data. -/
private theorem symbolic_fixes (O : OracleBundle) {n : ℕ} (r : Fin n → F128)
    (x : O.Data → Sumcheck.Input F128 2 n) (l : List F128) (data : O.Data) :
    (((Hosted.symbolicSummand O 2).recordChallenges.fixStmts r (x, l)).2,
      ((Hosted.symbolicSummand O 2).recordChallenges.fixOracles r).f data) =
      (l ++ List.ofFn r, data) := by
  induction n generalizing l with
  | zero => exact Prod.ext (List.append_nil l).symm rfl
  | succ n ih =>
    refine (ih (Fin.tail r) ((Hosted.symbolicSummand O 2).fixStmt (r 0) x)
      (l ++ [r 0])).trans ?_
    rw [List.ofFn_succ, List.append_assoc]
    rfl

/-- The statement of the quadratic loop starts with an empty record. -/
private abbrev startClaim (claim : CyclesOutput view shape) (δ : Fin view.traceColumns → F128)
    (α : F128) : F128 × (Hosted.symbolicSummand O 2).recordChallenges.Stmt (columnRounds view) :=
  (α * mixedInput claim δ, (columnSummand claim δ α, []))

/-- The loop to which the verifier appends its endpoint check. -/
private abbrev rounds (O : OracleBundle) (n : ℕ) :
    Choreo.OracleScript (F128 × (Hosted.symbolicSummand O 2).recordChallenges.Stmt n) O
      (F128 × (Hosted.symbolicSummand O 2).recordChallenges.Stmt 0) O
      (columnCodec.sumcheckProtocolSpec n) :=
  (Hosted.symbolicSummand O 2).recordChallenges.sumcheckWith ![0, 1] columnCodec n Unit

/-- The verifier's final query, separated from the loop for composition. -/
private def endpointCheck (access : ColumnAccess view) (claim : CyclesOutput view shape)
    (δ : Fin view.traceColumns → F128) (α : F128) :
    Choreo.OracleScript (F128 × (Hosted.symbolicSummand O 2).recordChallenges.Stmt 0)
      O Unit O OracleProtocolSpec.done :=
  protocol
    input (finalClaim, (_, challenges)), oracles table
    verifier runs answer := access.bitsAt table
      (Hosted.pointOfChallenges (columnRounds view) challenges) claim.point
    verifier checks "columns" : finalClaim = α *
      EvalContext.mleAt (Hosted.pointOfChallenges (columnRounds view) challenges)
        (columnWeight claim δ) * answer
    output (), oracles table

/-- The endpoint verifier compares its target against the product at the recorded point. -/
private theorem endpoint_checks (hAgree : access.Agrees) (claim : CyclesOutput view shape)
    (data : O.Data) (δ : Fin view.traceColumns → F128) (α : F128)
    (out : F128 × (Hosted.symbolicSummand O 2).recordChallenges.Stmt 0) :
    ((endpointCheck access claim δ α out).eval data ⟨⟩).1.all VerifierCheck.holds = true ↔
      out.1 = (columnSummand claim δ α data).val.eval
        (Hosted.pointOfChallenges (columnRounds view) out.2.2) := by
  obtain ⟨t, p, l⟩ := out
  rw [eval_column]
  simp only [endpointCheck, withInputOracles, Choreo.eval, VerifierComp.eval_monadBind,
    VerifierComp.eval_check, VerifierComp.eval_monadPure, eval_bitsAt hAgree,
    List.nil_append, List.cons_append, List.all_cons, List.all_nil, Bool.and_true,
    decide_eq_true_eq]

/-- The endpoint check tests the constant claim of the decoded loop on every transcript. -/
private theorem endpoint_iff (hAgree : access.Agrees) (claim : CyclesOutput view shape)
    (data : O.Data) (δ : Fin view.traceColumns → F128) (α : F128)
    (tr : OracleTranscript (columnCodec.sumcheckProtocolSpec (columnRounds view))) :
    let out := ((rounds O (columnRounds view) (startClaim claim δ α)).eval data tr).2
    ((endpointCheck access claim δ α out.1).eval out.2 ⟨⟩).1.all VerifierCheck.holds = true ↔
      out ∈ (Hosted.symbolicSummand O 2).recordChallenges.language ![0, 1] 0 := by
  let S := (Hosted.symbolicSummand O 2).recordChallenges
  let n := columnRounds view
  let c := startClaim claim δ α
  let decoded := columnCodec.decodeTranscript ![0, 1] n c.1 tr
  let r := sumcheckChallenges F128 2 n decoded
  have hfix := symbolic_fixes O r (columnSummand claim δ α) [] data
  have hpoint : Hosted.pointOfChallenges n (S.fixStmts r c.2).2 = r := by
    have hlist : (S.fixStmts r c.2).2 = List.ofFn r := congrArg Prod.fst hfix
    rw [hlist]
    funext i
    simp [Hosted.pointOfChallenges, List.getD, i.isLt]
  have hdata : (S.fixOracles r).f data = data := congrArg Prod.snd hfix
  dsimp only [rounds]
  erw [endpoint_checks hAgree, S.eval_sumcheckWith, S.mem_language_zero,
    S.eval_sumcheck_stmt, S.eval_sumcheck_data, S.eval_poly_fixStmts_fixOracles,
    hpoint, hdata]
  exact eq_comm

/-- Fixing symbolic polynomials never changes their data, including on rejected transcripts. -/
private theorem rounds_data (claim : CyclesOutput view shape)
    (data : O.Data) (δ : Fin view.traceColumns → F128) (α : F128)
    (tr : OracleTranscript (columnCodec.sumcheckProtocolSpec (columnRounds view))) :
    ((rounds O (columnRounds view) (startClaim claim δ α)).eval data tr).2.2 = data := by
  unfold rounds
  erw [Summand.eval_sumcheckWith, Summand.eval_sumcheck_data]
  exact congrArg Prod.snd (symbolic_fixes O _ (columnSummand claim δ α) [] data)

/-- The loop starts in its language exactly when the mixed equality holds after scaling. -/
private theorem start_iff (claim : CyclesOutput view shape) (data : O.Data)
    (δ : Fin view.traceColumns → F128) (α : F128) :
    (startClaim claim δ α, data) ∈ (Hosted.symbolicSummand O 2).recordChallenges.language
        ![0, 1] (columnRounds view) ↔ α * mixedValue claim data δ = α * mixedInput claim δ := by
  exact (congrArg (· = α * mixedInput claim δ) (cube_sum claim data δ α)).to_iff

/-- Unfold only the first check and the two draws, keeping the round loop intact. -/
private theorem open_script (access : ColumnAccess view) (claim : CyclesOutput view shape) :
    openColumns view shape access claim =
      Choreo.check "family endpoint" (decide (claim.endpoint.isSome = true))
        (.challenge (Fin view.traceColumns → F128) fun δ => .challenge F128 fun α =>
          (rounds O (columnRounds view) (startClaim claim δ α)).bind
            (endpointCheck access claim δ α)) := rfl

/-- The verifier reads the final value without replacing any oracle. -/
private theorem endpoint_data (access : ColumnAccess view) (claim : CyclesOutput view shape)
    (data : O.Data) (δ : Fin view.traceColumns → F128) (α : F128)
    (out : F128 × (Hosted.symbolicSummand O 2).recordChallenges.Stmt 0) :
    ((endpointCheck access claim δ α out).eval data ⟨⟩).2.2 = data := by
  obtain ⟨_, _, _⟩ := out
  rfl

/-- Even if the first check or a round fails, all the input data passes through. -/
private theorem open_data (access : ColumnAccess view) (claim : CyclesOutput view shape)
    (data : O.Data) (tr : OracleTranscript (openColumnsProtocolSpec view)) :
    ((openColumns view shape access claim).eval data tr).2.2 = data := by
  obtain ⟨δ, α, rest⟩ := tr
  let p := columnCodec.sumcheckProtocolSpec (columnRounds view)
  obtain ⟨tr, ⟨⟩, rfl⟩ : ∃ tr : OracleTranscript p,
      ∃ last : OracleTranscript OracleProtocolSpec.done, rest =
        Generic.Transcript.append p (fun _ => OracleProtocolSpec.done) tr last :=
    ⟨_, _, (Generic.Transcript.append_split _ _ rest).symm⟩
  erw [open_script, Choreo.eval_check]
  simp only [Choreo.eval]
  erw [Choreo.eval_bind]
  exact (endpoint_data access claim _ δ α _).trans (rounds_data claim data δ α tr)

/-- A true deferred output gives both the endpoint check and every mixed equality. -/
private theorem mixed_true (hDeferred : familyDeferred view shape = true)
    (claim : CyclesOutput view shape) (data : O.Data)
    (h : (claim, data) ∈ outputLanguage view shape) :
    claim.endpoint.isSome = true ∧
      ∀ δ, mixedValue claim data δ = mixedInput claim δ := by
  obtain ⟨hc, he, hr⟩ := h
  have present : claim.endpoint.isSome = true := he.trans hDeferred
  refine ⟨present, fun δ => ?_⟩
  obtain ⟨e, heq⟩ := Option.isSome_iff_exists.mp present
  have hu := hr e heq
  simp only [mixedValue, mixedInput, heq, Option.map_some, Option.getD_some, hu]
  rw [show claim.columns = columnValuesAt view claim.point data from hc]

/-- Completeness follows by running the lawful codec and reading its true final claim. -/
private theorem open_honest (hAgree : access.Agrees) (hDeferred : familyDeferred view shape = true)
    (claim : CyclesOutput view shape) (data : O.Data)
    (h : (claim, data) ∈ outputLanguage view shape) :
    Honest (openColumns view shape access claim) data := by
  obtain ⟨present, hm⟩ := mixed_true hDeferred claim data h
  rw [open_script, present]
  change Honest (.challenge (Fin view.traceColumns → F128) fun δ => .challenge F128 fun α =>
    (rounds O (columnRounds view) (startClaim claim δ α)).bind
      (endpointCheck access claim δ α)) data
  apply honest_challenge
  intro δ
  apply honest_challenge
  intro α
  let S := (Hosted.symbolicSummand O 2).recordChallenges
  have lawful : columnCodec.Lawful (Rule.grid ![0, 1]) :=
    (Codec.omitCoeff_lawful_iff 1 _).mpr (Rule.coeffWeight_boolean_of_ne_zero (by decide))
  have loop := S.sumcheckWith_perfectlyComplete ![0, 1] columnCodec lawful
    (columnRounds view) (W := Unit) ⊤ Summand.IsFixInvariant.top
  rw [S.relation_top, S.relation_top] at loop
  have hs := loop (startClaim claim δ α, data) ()
    ((start_iff claim data δ α).mpr (congrArg (α * ·) (hm δ)))
  refine honest_bind _ _ data (S.language ![0, 1] 0) hs ?_
  intro tr hpost
  have hcheck := (endpoint_iff hAgree claim data δ α tr).mpr hpost
  generalize ((rounds O (columnRounds view) (startClaim claim δ α)).eval data tr).2 = out
    at hcheck ⊢
  obtain ⟨⟨_, _, _⟩, _⟩ := out
  apply honest_finish
  exact hcheck

/-- The obligation between the two draws includes the presence of the endpoint. -/
private def mixedLanguage (view : TableView admitted O) (shape : BatchShape admitted)
    (δ : Fin view.traceColumns → F128) : Set (CyclesOutput view shape × O.Data) :=
  {x | x.1.endpoint.isSome = true ∧ mixedValue x.1 x.2 δ = mixedInput x.1 δ}

/-- A missing endpoint always fails. Otherwise a false output gives a nonzero affine form. -/
private theorem mix_bound (hDeferred : familyDeferred view shape = true)
    (x : CyclesOutput view shape × O.Data) (hx : x ∉ outputLanguage view shape) :
    Pr{let δ ← $ᵗ (Fin view.traceColumns → F128)}[x ∈ mixedLanguage view shape δ] ≤
      (Fintype.card F128 : ℝ≥0∞)⁻¹ := by
  obtain ⟨claim, data⟩ := x
  cases he : claim.endpoint with
  | none =>
    refine le_of_eq_of_le (prEvent_eq_zero_of_forall_not _ _ ?_) zero_le
    intro δ h
    have hp : claim.endpoint.isSome = true := h.1
    simp [he] at hp
  | some e =>
    let u := e.weight * familyGrowthValue view e.claims e.gammas claim.point data
    have hne : ¬ (u = e.residual ∧ columnValuesAt view claim.point data = claim.columns) := by
      rintro ⟨hu, hc⟩
      apply hx
      refine ⟨hc.symm, ?_, ?_⟩
      · simp [he, hDeferred]
      · intro other ho
        have heq : claim.endpoint = some other := ho
        rw [he, Option.some.injEq] at heq
        subst other
        exact hu.symm
    refine le_trans (prEvent_mono _ _ _ ?_) (affine_bound _ _ _ _ hne)
    intro δ h
    have hm : mixedValue claim data δ = mixedInput claim δ := h.2
    simpa only [mixedValue, mixedInput, he, Option.map_some, Option.getD_some] using hm

/-- At the second draw only zero can hide an unequal pair of mixed values. -/
private def scaledLanguage (view : TableView admitted O) (shape : BatchShape admitted)
    (δ : Fin view.traceColumns → F128) (α : F128) : Set (CyclesOutput view shape × O.Data) :=
  {x | x.1.endpoint.isSome = true ∧ α * mixedValue x.1 x.2 δ = α * mixedInput x.1 δ}

/-- Combine the two draw bounds with ArkLib's bound for the compressed loop. -/
private theorem open_sound (hAgree : access.Agrees) (hDeferred : familyDeferred view shape = true) :
    Sound (openColumnsProtocolSpec view) (outputLanguage view shape)
      (fun x tr => ((openColumns view shape access x.1).eval x.2 tr).1.all
        VerifierCheck.holds = true) (openColumnsRoundError view) := by
  unfold openColumnsRoundError
  refine sound_draw _ (mixedLanguage view shape) _ _ _ (mix_bound hDeferred) ?_
  intro δ
  refine sound_draw _ (scaledLanguage view shape δ) _ _ _ ?_ ?_
  · intro x hx
    refine le_trans (prEvent_mono _ _ _ ?_)
      (SampleableType.prEvent_uniformSample_eq_singleton (0 : F128)).le
    intro α h
    by_contra hn
    exact hx ⟨h.1, mul_left_cancel₀ hn h.2⟩
  intro α
  let S := (Hosted.symbolicSummand O 2).recordChallenges
  have loop := S.sumcheckWith_rbrSoundness ![0, 1] columnCodec (columnRounds view)
  rw [Choreo.rbrSoundness_iff_uniformDraw, OracleVerifier.rbrSoundnessUsing_iff] at loop
  refine sound_finish loop (fun x : CyclesOutput view shape × O.Data =>
    (startClaim x.1 δ α, x.2)) (fun x => x.1.endpoint.isSome = true)
    (scaledLanguage view shape δ α) (fun x => and_congr_right fun _ =>
      (start_iff x.1 x.2 δ α).symm) _ ?_
  rintro ⟨claim, data⟩ tr h
  erw [open_script, Choreo.eval_check] at h
  simp only [Choreo.eval, List.all_cons, Bool.and_eq_true, decide_eq_true_eq] at h
  erw [Choreo.eval_bind, List.all_append, Bool.and_eq_true] at h
  refine ⟨h.1, ?_⟩
  erw [Choreo.oracleVerifier_validAcceptance_iff]
  exact ⟨List.all_eq_true.mp h.2.1, (endpoint_iff hAgree claim data δ α tr).mp h.2.2⟩

/-- The public shape selects between two perfectly complete scripts. -/
private theorem configured_honest (hAgree : access.Agrees)
    (claim : CyclesOutput view shape) (data : O.Data)
    (h : (claim, data) ∈ outputLanguage view shape) :
    Honest (configuredOpening view shape access claim) data := by
  unfold configuredOpening
  cases hDeferred : familyDeferred view shape with
  | false => exact direct_honest hAgree hDeferred claim data h
  | true => exact open_honest hAgree hDeferred claim data h

/-- Soundness of the configured checks, before discarding the output data. -/
private theorem configured_sound (shape : BatchShape admitted) (hAgree : access.Agrees) :
    Sound (openingProtocolSpec view (familyDeferred view shape)) (outputLanguage view shape)
      (fun x tr => ((configuredOpening view shape access x.1).eval x.2 tr).1.all
        VerifierCheck.holds = true) (openingRoundError view (familyDeferred view shape)) := by
  unfold configuredOpening
  cases hDeferred : familyDeferred view shape with
  | false => exact sound_done _ _ fun x => (direct_checks hAgree hDeferred x.1 x.2).mp
  | true => exact open_sound hAgree hDeferred

/-- Appending a check on a selected oracle tests both scripts on the same data
when the first script preserves the bundle. -/
private theorem appended_checks {bundle selected : OracleBundle} {spec : OracleProtocolSpec}
    (first : Choreo .oracle (.base bundle) bundle Unit Unit Unit spec)
    (last : Choreo .oracle (.base selected) .empty Unit Unit Unit OracleProtocolSpec.done)
    (select : OracleMap bundle selected) (data : bundle.Data) (tr : OracleTranscript spec)
    (preserved : (first.eval data tr).2.2 = data) :
    let finish : Choreo.OracleScript Unit bundle Unit .empty OracleProtocolSpec.done :=
      fun _ => withInputOracles fun table => last.mapBundle (select.comp table).weaken
    ((first.bind finish).eval data (Generic.Transcript.append spec
      (fun _ => OracleProtocolSpec.done) tr ⟨⟩)).1.all VerifierCheck.holds = true →
      (last.eval (select.f data) ⟨⟩).1.all VerifierCheck.holds = true ∧
      (first.eval data tr).1.all VerifierCheck.holds = true := by
  dsimp only [withInputOracles]
  rw [Choreo.eval_bind, List.all_append, Bool.and_eq_true, Choreo.eval_mapBundle, preserved]
  exact And.symm

/-- The auxiliary verifier reads every partial at the high point of the earlier record. -/
private theorem auxiliary_checks {n : ℕ} (claim : AuxiliaryClaim n)
    (payload : (auxiliarySlot n).bundle.Data) :
    ((auxiliaryOpening n claim).eval payload ⟨⟩).1.all VerifierCheck.holds = true ↔
      ∀ low, (auxiliarySlot n).I.answer payload (low, claim.highPoint) = claim.partials low := by
  simp only [auxiliaryOpening, withInputOracles, Choreo.eval,
    VerifierComp.eval_monadBind, VerifierComp.eval_check, VerifierComp.eval_monadPure]
  erw [VerifierComp.eval_ofFn_of_checks_eq_nil _ _ _ (fun _ => rfl)]
  simp only [VerifierComp.eval_query, List.nil_append, List.cons_append,
    List.all_cons, List.all_nil, Bool.and_true]
  exact decide_eq_true_iff

/-- The query for column `y` at the cycle point `r` answers the column's value at `r`. -/
theorem idealOpening_answer : IdealOpeningAnswer := by
  intro admitted bits y r
  exact (base_agrees admitted bits (columnPoint y) r).trans (mle_bits (n := 8) y _)

/-- The ideal opening is complete with error 0. -/
theorem idealOpening_complete : IdealOpeningComplete := by
  intro admitted oracle
  refine (complete_of_honest (idealOpening admitted) (inputLanguage admitted) ?_).completeness oracle
  intro claim data h
  unfold idealOpening
  refine honest_bind _ _ data Set.univ (fun o ho =>
    ⟨direct_honest (base_agrees admitted) (shape := BatchShape.base admitted) rfl
      claim data h o ho, Set.mem_univ _⟩) ?_
  intro tr _
  apply honest_finish
  rfl

/-- The ideal opening is round-by-round sound with error 0. -/
theorem idealOpening_round_by_round_sound : IdealOpeningRoundByRoundSound := by
  intro admitted
  apply sound_of_checks
  exact sound_done _ _ fun x => (ideal_checks admitted x.1 x.2).mp

/-- The ideal opening is round-by-round knowledge sound with error 0, since round-by-round
soundness gives it. -/
theorem idealOpening_knowledge_sound : IdealOpeningKnowledgeSound :=
  fun admitted =>
    knowledge_of_sound (idealOpening admitted) (inputLanguage admitted) (fun _ => 0)
      (idealOpening_round_by_round_sound admitted)

/-- Both branches of the configured opening preserve the input oracle data. -/
theorem configured_opening_preserves_oracles : ConfiguredOpeningPreservesOracles := by
  intro admitted O view shape access claim data
  unfold configuredOpening
  cases hDeferred : familyDeferred view shape with
  | false => exact fun _ => rfl
  | true => exact open_data access claim data

/-- The configured opening is complete with error zero for a faithful witness oracle. -/
theorem configured_opening_complete : ConfiguredOpeningComplete := by
  intro admitted O view shape access hAgree oracle
  exact (complete_of_honest _ _ (configured_honest hAgree)).completeness oracle

/-- The configured opening is round-by-round sound with the errors of `openingRoundError`. -/
theorem configured_opening_round_by_round_sound : ConfiguredOpeningRoundByRoundSound := by
  intro admitted O view shape access hAgree
  exact sound_of_checks _ _ _ (configured_sound shape hAgree)

/-- The configured opening has the same round-by-round errors for knowledge soundness. -/
theorem configured_opening_knowledge_sound : ConfiguredOpeningKnowledgeSound := by
  intro admitted O view shape access hAgree
  exact knowledge_of_sound (configuredOpening view shape access) (outputLanguage view shape)
    (openingRoundError view (familyDeferred view shape))
    (configured_opening_round_by_round_sound view shape access hAgree)

/-- The two openings together are complete with error zero. -/
theorem opening_with_auxiliary_complete : OpeningWithAuxiliaryComplete := by
  intro admitted O Record n view shape access pending auxiliary hAgree oracle
  refine (complete_of_honest _ _ ?_).completeness oracle
  rintro ⟨record, claim⟩ data ⟨hc, hp⟩
  unfold openingWithAuxiliary
  refine honest_bind _ _ data Set.univ (fun o ho =>
    ⟨configured_honest hAgree claim data hc o ho, Set.mem_univ _⟩) ?_
  intro tr _
  rw [configured_opening_preserves_oracles]
  unfold withInputOracles Honest
  intro o ho
  erw [Choreo.jointRunAux_mapBundle] at ho
  have h : Honest (auxiliaryOpening n (pending record)) (auxiliary.f data) := by
    apply honest_finish
    exact (auxiliary_checks (pending record) (auxiliary.f data)).mpr hp
  exact h o ho

/-- The auxiliary check adds no round-by-round soundness error. -/
theorem opening_with_auxiliary_round_by_round_sound : OpeningWithAuxiliaryRoundByRoundSound := by
  intro admitted O Record n view shape access pending auxiliary hAgree
  apply sound_of_checks
  refine sound_finish (configured_sound shape hAgree)
    (fun x : (Record × CyclesOutput view shape) × O.Data => (x.1.2, x.2))
    (fun x => ∀ low, (auxiliarySlot n).I.answer (auxiliary.f x.2)
      (low, (pending x.1.1).highPoint) = (pending x.1.1).partials low)
    _ (fun _ => and_comm) _ ?_
  rintro ⟨⟨record, claim⟩, data⟩ tr h
  obtain ⟨partials, columns⟩ := appended_checks (configuredOpening view shape access claim)
    (auxiliaryOpening n (pending record)) auxiliary data tr
    (configured_opening_preserves_oracles view shape access claim data tr) h
  exact ⟨(auxiliary_checks (pending record) (auxiliary.f data)).mp partials, columns⟩

/-- The auxiliary check adds no round-by-round knowledge error. -/
theorem opening_with_auxiliary_knowledge_sound : OpeningWithAuxiliaryKnowledgeSound := by
  intro admitted O Record n view shape access pending auxiliary hAgree
  exact knowledge_of_sound (openingWithAuxiliary view shape access pending auxiliary)
    (withAuxiliaryLanguage view shape pending auxiliary)
    (withAuxiliaryRoundError view (familyDeferred view shape))
    (opening_with_auxiliary_round_by_round_sound view shape access pending auxiliary hAgree)

end BinaryJoltQed.Piop.Openings
