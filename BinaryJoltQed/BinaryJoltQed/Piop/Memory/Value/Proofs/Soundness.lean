import BinaryJoltQed.Piop.Memory.Value.Statements

/-!
# Proofs of completeness and soundness of the value evaluation

The two independent draws act on the discrepancies of the three input claims. The first
combines the RAM discrepancies, and the second combines that result with the register
discrepancy. Both members then fix the same cycle coordinates. This shared point lets the
terminal check recover the final Sum-check claim from the reported openings.

## Main statements

* `valueEvaluation_complete`: proof of `ValueEvaluationComplete`.
* `valueEvaluation_round_by_round_sound`: proof of `ValueEvaluationRoundByRoundSound`.
* `valueEvaluation_knowledge_sound`: proof of `ValueEvaluationKnowledgeSound`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Memory.Value

open scoped ENNReal Interactive.Choreo.ProtocolNotation
open CPoly Interactive Interaction OracleComp Sumcheck CoreDefinitions
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open EvalContext (mleAt)

variable (config : ValueConfig) (input : ValueInput config) (witness : config.Oracle.Data)
  (γ β : Fin 2 → F128)

/-- Both members have the same input, RAM weights and prefix of cycle challenges. -/
private def sharedStatement {k : ℕ} (fixed : FixedCycles config k) :
    (valueSummand config).Stmt k :=
  (β, fun _ => (⟨input, γ⟩, fixed))

/-- The claim passed to the quartic rounds after the two draws. -/
private def startClaim : F128 × (valueSummand config).Stmt config.logT :=
  let ramTarget := γ ⬝ᵥ fun i => (ramClaims config input i).1
  (β ⬝ᵥ fun i => (memberClaims config input γ ramTarget i).1,
    sharedStatement config input γ β ⟨[], Nat.zero_add _⟩)

/-- Register history minus the claimed register value. -/
private def registerError : F128 :=
  (∑ j, beforeTable input.r₄ j * writeAddressTable config witness input.aRam j *
    (1 + storeTable config witness j) * incrementTable config witness input.p j) -
  input.registersVal

/-- The two RAM discrepancies, with the protection term only in the first component. -/
private def ramError : Fin 2 → F128 :=
  let writes := fun j => ramAddressTable config witness input.aRam j * storeTable config witness j *
    incrementTable config witness input.p j + portWriteTable config witness input.aRam input.p j
  let initial := initialMemoryAt config input.aRam input.p
  ![(∑ j, (beforeTable input.r₄ j * writes j +
      protectionWeightAt config input.γp input.aRam * equalityTable input.r₄ j *
        storeTable config witness j * incrementTable config witness input.p j)) -
      (input.ramVal + initial),
    (∑ j, writes j) - (input.ramFinal + initial)]

/-- The first draw combines the RAM discrepancies and leaves the register discrepancy alone. -/
private def memberError : Fin 2 → F128 :=
  ![registerError config input witness, γ ⬝ᵥ ramError config input witness]

/-- The three input identities hold precisely when both sets of discrepancies vanish. -/
private theorem input_iff :
    (input, witness) ∈ inputLanguage config ↔
      registerError config input witness = 0 ∧ ramError config input witness = 0 := by
  simp only [inputLanguage, Set.mem_ofPred_eq, RegisterIdentity, RamValueIdentity, RamFinalIdentity,
    registerError, funext_iff, Fin.forall_fin_two, ramError, Matrix.cons_val_zero,
    Matrix.cons_val_one, Pi.zero_apply, sub_eq_zero]
  exact and_congr eq_comm (and_congr eq_comm eq_comm)

/-- At a vertex, a cycle table with no fixed coordinates reads the low-first cycle index. -/
private theorem cycle_at_vertex (table : Fin (2 ^ config.logT) → F128)
    (vertex : Fin config.logT → Fin 2) :
    (restrictedCycle (config := config) (remaining := config.logT) ⟨[], Nat.zero_add _⟩
      table).eval ((![0, 1] : Fin 2 → F128) ∘ vertex) = table (finFunctionFinEquiv vertex) := by
  have hGrid : (![0, 1] : Fin 2 → F128) ∘ vertex = fun i => ((vertex i : ℕ) : F128) := by
    funext i
    change (![0, 1] : Fin 2 → F128) (vertex i) = _
    generalize vertex i = b
    fin_cases b <;> simp
  rw [hGrid, restrictedCycle, Spartan.eval_restrictTable_boolean, Spartan.columnPoint_nil,
    CompPoly.CMlPolynomialEval.eval_ofFn_boolean]

/-- On a shared statement the grid sum separates into the register and RAM sums. -/
private theorem shared_language {k : ℕ} (fixed : FixedCycles config k) (target : F128) :
    ((target, sharedStatement config input γ β fixed), witness) ∈
        (valueSummand config).language ![0, 1] k ↔
      β 0 * (∑ v : Fin k → Fin 2, (registerResidual config witness ⟨input, γ⟩ fixed).eval
        ((![0, 1] : Fin 2 → F128) ∘ v)) +
      β 1 * (∑ v : Fin k → Fin 2, (ramResidual config witness ⟨input, γ⟩ fixed).eval
        ((![0, 1] : Fin 2 → F128) ∘ v)) = target := by
  rw [mem_valueSummand_language, sharedStatement]
  erw [Summand.mem_sumOf_language (memberSummand config), Fin.sum_univ_two]
  rfl

/-- The starting claim is true exactly when the second draw annihilates the member errors. -/
private theorem start_iff :
    (startClaim config input γ β, witness) ∈ (valueSummand config).language ![0, 1] config.logT ↔
      β ⬝ᵥ memberError config input witness γ = 0 := by
  unfold startClaim
  dsimp only
  rw [shared_language, ← sub_eq_zero]
  apply iff_of_eq
  refine congrArg (· = (0 : F128)) ?_
  simp only [registerResidual, ramResidual, CMvPolynomial.eval_add, CMvPolynomial.eval_mul,
    cycle_at_vertex, ramWeightTable, protectionTable, dotProduct, Fin.sum_univ_two,
    memberClaims, ramClaims, memberError, ramError, registerError, Matrix.cons_val_zero,
    Matrix.cons_val_one]
  have reindex (f : Fin (2 ^ config.logT) → F128) :
      ∑ j, f j = ∑ v, f (finFunctionFinEquiv v) := (finFunctionFinEquiv.sum_comp f).symm
  conv_rhs => simp only [reindex]
  simp only [Finset.mul_sum, Finset.sum_add_distrib, mul_sub, mul_add, add_mul, mul_assoc, one_mul]
  ring

/-- Little-endian multilinear extension agrees with ArkLib's Boolean interpolation. -/
private theorem mleAt_cube {n : ℕ} (x : Fin n → F128) (f : (Fin n → Fin 2) → F128) :
    mleAt x (fun j => f (finFunctionFinEquiv.symm j)) =
      MvPolynomial.eval x (MvPolynomial.MLE f) := by
  rw [mleAt, MvPolynomial.MLE_eval, ← finFunctionFinEquiv.sum_comp]
  refine Finset.sum_congr rfl fun v _ => ?_
  rw [Equiv.symm_apply_apply, ← eq_eq_eqTilde]
  congr 1
  unfold Protocol.eq
  exact Finset.prod_congr rfl fun i _ => by rw [Exec.bits_finFunctionFinEquiv, add_right_comm]

/-- Once all cycles are fixed, a restricted polynomial is the extension at the recorded point. -/
private theorem cycle_at_point (fixed : FixedCycles config 0)
    (table : Fin (2 ^ config.logT) → F128) (empty : Fin 0 → F128) :
    (restrictedCycle fixed table).eval empty = mleAt fixed.point table := by
  have hPoint : (Spartan.columnPoint fixed.val (Fin.elim0 : Fin 0 → F128) :
      Fin config.logT → F128) = fixed.point := by
    funext i
    have hLength := fixed.property
    have hi : i.val < fixed.val.length := by omega
    simp [Spartan.columnPoint, List.getD, hi, FixedCycles.point]
  rw [restrictedCycle, Spartan.eval_restrictTable_zero, hPoint,
    CompPoly.CMlPolynomialEval.eval_ofFn_eq_MvPolynomial_MLE', MvPolynomial.MLE',
    ← mleAt_cube]
  simp only [Function.comp_apply, Equiv.apply_symm_apply]

/-- Interpolating the strict-prefix table in the earlier cycle gives the comparison polynomial. -/
private theorem before_at_point (x : Fin config.logT → F128) :
    mleAt x (beforeTable input.r₄) = Protocol.lt x input.r₄ := by
  let indicator := fun a b : Fin (2 ^ config.logT) => if a < b then (1 : F128) else 0
  have hSplit (point : Fin config.logT → F128) := (mleAt_cube (Fin.append point input.r₄)
    (BooleanTable.ofTwo _ _ indicator).eval).symm.trans
      (Exec.BooleanTable.extension_ofTwo indicator point input.r₄)
  rw [lt_eq_MLE]
  refine Eq.trans ?_ (hSplit x).symm
  refine congrArg (mleAt x) (funext fun a => ?_)
  rw [beforeTable, lt_eq_MLE]
  refine (hSplit (bits a)).trans ?_
  simp only [mleAt, eq_bits, ite_mul, one_mul, zero_mul, Finset.sum_ite_eq,
    Finset.mem_univ, ite_true]

/-- The equality table interpolates to the equality polynomial in the new cycle point. -/
private theorem equality_at_point (x : Fin config.logT → F128) :
    mleAt x (equalityTable input.r₄) = Protocol.eq input.r₄ x := by
  let f := fun v : Fin config.logT → Fin 2 => equalityTable input.r₄ (finFunctionFinEquiv v)
  have hPoly : MvPolynomial.eqPolynomial input.r₄ = MvPolynomial.MLE f := by
    refine MvPolynomial.eq_MLE_of_degreeOf_le_one_of_eval_zeroOne_eq _ _
      (MvPolynomial.eqPolynomial_degreeOf _) fun v => ?_
    unfold f equalityTable
    rw [eq_eq_eqTilde, show (bits (finFunctionFinEquiv v) : Fin config.logT → F128) =
      fun i => ((v i : ℕ) : F128) from funext (Exec.bits_finFunctionFinEquiv v)]
    rfl
  rw [eq_eq_eqTilde, MvPolynomial.eqTilde, hPoly, ← mleAt_cube]
  simp only [f, Equiv.apply_symm_apply]

/-- Extension is linear in a cycle table, including a constant offset. -/
private theorem affine_extension {n : ℕ} (x : Fin n → F128) (a b : F128)
    (table : Fin (2 ^ n) → F128) :
    mleAt x (fun j => a * table j + b) = a * mleAt x table + b := by
  have hOne := Exec.mleAt_one x
  simp only [mleAt, mul_one] at hOne
  simp only [mleAt, mul_add, Finset.sum_add_distrib, ← Finset.sum_mul, hOne, one_mul,
    Finset.mul_sum, mul_left_comm]

/-- The terminal equality with true openings is exactly the zero-variable Sum-check claim. -/
private theorem terminal_iff (fixed : FixedCycles config 0) (target : F128) :
    ((target, sharedStatement config input γ β fixed), witness) ∈
        (valueSummand config).language ![0, 1] 0 ↔
      target = terminalValue config input γ β fixed.point
        (nativeValuesAt config input.aRam input.p fixed.point witness)
        (portValuesAt config input.aRam input.p fixed.point witness) := by
  have hWeight : mleAt fixed.point (ramWeightTable (config := config) ⟨input, γ⟩) =
      γ 0 * Protocol.lt fixed.point input.r₄ + γ 1 :=
    (affine_extension fixed.point (γ 0) (γ 1) (beforeTable input.r₄)).trans
      (by rw [before_at_point])
  have hProtection : mleAt fixed.point (protectionTable config ⟨input, γ⟩) =
      γ 0 * protectionWeightAt config input.γp input.aRam * Protocol.eq input.r₄ fixed.point := by
    have h := affine_extension fixed.point
      (γ 0 * protectionWeightAt config input.γp input.aRam) 0 (equalityTable input.r₄)
    simp only [add_zero, equality_at_point] at h
    exact h
  have hPorts : mleAt fixed.point (portWriteTable config witness input.aRam input.p) =
      ∑ port, portValuesAt config input.aRam input.p fixed.point witness port := by
    simp only [mleAt, portWriteTable, portValuesAt, Finset.mul_sum]
    exact Finset.sum_comm
  rw [shared_language, Fintype.sum_unique, Fintype.sum_unique, eq_comm]
  simp only [registerResidual, ramResidual, CMvPolynomial.eval_add, CMvPolynomial.eval_mul,
    cycle_at_point, before_at_point, hWeight, hProtection, hPorts, terminalValue, nativeValuesAt,
    add_mul]

/-! ## Completeness -/

/-- The final five messages and equality check, with the original input and draws in scope. -/
private def reportValues :
    Choreo.OracleScript (F128 × (valueSummand config).Stmt 0) config.Oracle
      (ValueOutput config) config.Oracle (valuesProtocolSpec config.portCount) Unit Unit :=
  protocol
    input (e, (_, final)), oracles table
    prover sends rdWa : F128 :=
      (nativeValuesAt config input.aRam input.p (final 0).2.point table).rdWa
    prover sends store : F128 :=
      (nativeValuesAt config input.aRam input.p (final 0).2.point table).store
    prover sends inc : F128 :=
      (nativeValuesAt config input.aRam input.p (final 0).2.point table).inc
    prover sends ramRa : F128 :=
      (nativeValuesAt config input.aRam input.p (final 0).2.point table).ramRa
    prover sends wa : Fin config.portCount → F128 :=
      portValuesAt config input.aRam input.p (final 0).2.point table
    verifier checks "memory value" :
      e = terminalValue config input γ β (final 0).2.point ⟨rdWa, store, inc, ramRa⟩ wa
    output ⟨input.aRam, input.p, (final 0).2.point, ⟨rdWa, store, inc, ramRa⟩, wa⟩,
      oracles table

/-- The two members remain synchronized throughout the quartic rounds. -/
private def sharedPrefix (k : ℕ) (statement : (valueSummand config).Stmt k)
    (_ : config.Oracle.Data) (_ : Unit) : Prop :=
  ∃ fixed : FixedCycles config k, statement = sharedStatement config input γ β fixed

/-- Honest messages at a shared point realize exactly the terminal equality. -/
private theorem report_complete :
    Choreo.PerfectlyComplete (reportValues config input γ β)
      ((valueSummand config).relation ![0, 1] (sharedPrefix config input γ β) 0)
      {q | q.1 ∈ outputLanguage config} := by
  rintro ⟨⟨target, statement⟩, table⟩ _ ⟨hTrue, fixed, hFixed⟩ obs hObs
  change statement = sharedStatement config input γ β fixed at hFixed
  subst statement
  have hCheck := (terminal_iff config input table γ β fixed target).mp hTrue
  simp only [Choreo.jointRun, reportValues, sharedStatement, Choreo.withInputOracles,
    Choreo.jointRunAux_send, Choreo.liftUnif_pure, pure_bind, Choreo.jointRunAux_finish,
    simulateQ_pure, mem_support_pure_iff] at hObs
  subst obs
  dsimp only [OracleMap.weaken, Choreo.PrefixOf.map, OracleMap.comp,
    OracleMap.id, Function.comp_apply]
  refine ⟨?_, rfl, rfl⟩
  simp only [hCheck, decide_true]
  rfl

/-- Perfect completeness at a particular starting statement and oracle table. -/
private def CompleteAt {B Out : OracleBundle} {Y : Type} {p : OracleProtocolSpec}
    (s : Choreo .oracle (.base B) Out Unit Unit Y p) (table : B.Data)
    (outputs : Set (Y × Out.Data)) : Prop :=
  ∀ obs ∈ support (s.jointRunAux () table true),
    obs.2.2 = some obs.2.1.1 ∧ obs.2.1.1 ∈ outputs

/-- A continuation complete for every combination is complete after the independent draw. -/
private theorem complete_after_pair {B Out : OracleBundle} {X Y : Type} {p : OracleProtocolSpec}
    (claims : Fin 2 → F128 × X)
    (rest : Choreo.OracleScript (F128 × (Fin 2 → F128) × (Fin 2 → X)) B Y Out p Unit Unit)
    (table : B.Data) (outputs : Set (Y × Out.Data))
    (hRest : ∀ weights : Fin 2 → F128,
      CompleteAt (rest (weights ⬝ᵥ (fun i => (claims i).1), weights, fun i => (claims i).2))
        table outputs) :
    CompleteAt ((Batching.combineClaims (B := B) (independentGenerator (Fin 2) F128) Unit
      claims).bind rest) table outputs := by
  intro obs hObs
  obtain ⟨first, hFirst, last, hLast, hEq⟩ := Choreo.support_jointRunAux_bindPath
    (p₂ := fun _ => p)
    (Batching.combineClaims (B := B) (independentGenerator (Fin 2) F128) Unit claims)
    (fun _ => rest) () table true obs hObs
  simp only [Batching.combineClaims, Choreo.withInputOracles, Choreo.jointRunAux_challenge,
    Choreo.jointRunAux_finish, pure_bind, simulateQ_pure, support_bind, support_pure,
    Set.mem_iUnion, Set.mem_singleton_iff, exists_prop,
    Choreo.VerifierComp.eval_monadPure] at hFirst
  obtain ⟨weights, -, rfl⟩ := hFirst
  rw [hEq]
  exact hRest weights last hLast

/-- Honest runs are complete for every choice of the two pairs of weights. -/
private theorem protocol_complete :
    Choreo.PerfectlyComplete (Value.protocol config) {q | q.1 ∈ inputLanguage config}
      {q | q.1 ∈ outputLanguage config} := by
  rintro ⟨claims, table⟩ ⟨⟩ hInput
  obtain ⟨hReg, hRam⟩ := (input_iff config claims table).mp hInput
  change CompleteAt (Value.protocol config claims) table (outputLanguage config)
  unfold Value.protocol
  apply complete_after_pair
  intro ramWeights
  apply complete_after_pair
  intro weights
  have hStart : (startClaim config claims ramWeights weights, table) ∈
      (valueSummand config).language ![0, 1] config.logT := by
    rw [start_iff]
    simp only [memberError, hReg, hRam, Pi.zero_apply, dotProduct, Fin.sum_univ_two,
      Matrix.cons_val_zero, Matrix.cons_val_one, mul_zero, add_zero]
  have hCodec : quarticCodec.Lawful (Rule.grid ![0, 1]) :=
    (Codec.omitCoeff_lawful_iff _ _).mpr (Rule.coeffWeight_boolean_of_ne_zero one_ne_zero)
  have hShared : (valueSummand config).IsFixInvariant
      (sharedPrefix config claims ramWeights weights) := by
    rintro k r _ _ _ ⟨fixed, rfl⟩
    exact ⟨⟨fixed.val ++ [r], Spartan.length_append_singleton_add _ _ fixed.property⟩, rfl⟩
  have hRounds := (valueSummand config).sumcheckWith_perfectlyComplete ![0, 1] quarticCodec
    hCodec config.logT _ hShared
  exact (hRounds.bind (report_complete config claims ramWeights weights))
    (startClaim config claims ramWeights weights, table) ()
    ⟨hStart, ⟨[], Nat.zero_add _⟩, rfl⟩

/-- The value evaluation is complete with error zero. -/
theorem valueEvaluation_complete : ValueEvaluationComplete := by
  intro config oracle
  exact (protocol_complete config).completeness oracle

/-! ## Round-by-round soundness -/

/-- A false claim can become true at an independent draw only by cancelling a nonzero error. -/
private theorem pair_sound {X : Type} (language : Set X) (next : (Fin 2 → F128) → Set X)
    (hError : ∀ x ∉ language, ∃ e : Fin 2 → F128, e ≠ 0 ∧
      ∀ weights, x ∈ next weights → weights ⬝ᵥ e = 0) :
    rbrSoundnessUsing oracleRoles coefficientPairProtocolSpec language
      (fun x tr => x ∈ next tr.1) ⟨Choreo.uniformDraw coefficientPairProtocolSpec⟩
      (fun _ => (Fintype.card F128 : ℝ≥0∞)⁻¹) := by
  refine RBRSoundnessTree.toRbrSoundnessUsing oracleRoles _ _ _ _ fun x hFalse => ?_
  refine .oracleChallenge (fun weights => x ∈ next weights) (fun _ => ?_)
    fun _ => .done fun h => h
  obtain ⟨e, hNonzero, hCancel⟩ := hError x hFalse
  have hBound := prob_dotProduct_independentGenerator_eq_zero e hNonzero
  rw [one_div] at hBound
  exact (prEvent_mono _ _ _ hCancel).trans hBound.le

/-- After the RAM draw, both the register and combined RAM claims must hold. -/
private def memberLanguage : Set (ValueInput config × config.Oracle.Data) :=
  {q | memberError config q.1 q.2 γ = 0}

/-- A register error survives every RAM draw. Otherwise the RAM error vector is nonzero. -/
private theorem ram_sound :
    rbrSoundnessUsing oracleRoles coefficientPairProtocolSpec (inputLanguage config)
      (fun q tr => q ∈ memberLanguage config tr.1) ⟨Choreo.uniformDraw coefficientPairProtocolSpec⟩
      (fun _ => (Fintype.card F128 : ℝ≥0∞)⁻¹) := by
  apply pair_sound _ (memberLanguage config)
  rintro ⟨claims, table⟩ hFalse
  by_cases hRam : ramError config claims table = 0
  · refine ⟨1, one_ne_zero, fun weights hTrue => (hFalse ?_).elim⟩
    exact (input_iff config claims table).mpr ⟨congrFun hTrue 0, hRam⟩
  · exact ⟨_, hRam, fun weights hTrue => congrFun hTrue 1⟩

/-- Project the input with its two draws onto the initial Sum-check claim. -/
private def start (q : ValueInput config × config.Oracle.Data) :
    (F128 × (valueSummand config).Stmt config.logT) × config.Oracle.Data :=
  (startClaim config q.1 γ β, q.2)

/-- The second draw is sound for the two member discrepancies. -/
private theorem members_sound :
    rbrSoundnessUsing oracleRoles coefficientPairProtocolSpec (memberLanguage config γ)
      (fun q tr => start config γ tr.1 q ∈ (valueSummand config).language ![0, 1] config.logT)
      ⟨Choreo.uniformDraw coefficientPairProtocolSpec⟩
      (fun _ => (Fintype.card F128 : ℝ≥0∞)⁻¹) := by
  refine pair_sound _ (fun weights => {q | start config γ weights q ∈
    (valueSummand config).language ![0, 1] config.logT}) ?_
  rintro ⟨claims, table⟩ hFalse
  exact ⟨memberError config claims table γ, hFalse, fun weights =>
    (start_iff config claims table γ weights).mp⟩

/-- Even for arbitrary round messages, every challenge fixes the same coordinate in both members. -/
private theorem fix_shared {k : ℕ} (point : Fin k → F128) (fixed : FixedCycles config k) :
    ∃ final : FixedCycles config 0,
      (valueSummand config).fixStmts point (sharedStatement config input γ β fixed) =
        sharedStatement config input γ β final := by
  induction k with
  | zero => exact ⟨fixed, rfl⟩
  | succ k ih =>
    exact ih (Fin.tail point) ⟨fixed.val ++ [point 0],
      Spartan.length_append_singleton_add _ _ fixed.property⟩

/-- Acceptance with true reported openings forces the final claim at the shared point. -/
private theorem report_valid (target : F128) (fixed : FixedCycles config 0)
    (messages : OracleTranscript (valuesProtocolSpec config.portCount)) :
    let result := (reportValues config input γ β
      (target, sharedStatement config input γ β fixed)).eval witness messages
    (∀ check ∈ result.1, check.holds = true) → result.2 ∈ outputLanguage config →
      ((target, sharedStatement config input γ β fixed), witness) ∈
        (valueSummand config).language ![0, 1] 0 := by
  obtain ⟨rdWa, store, inc, ramRa, wa, ⟨⟩⟩ := messages
  intro result hChecks hOpenings
  have hValues : (⟨rdWa, store, inc, ramRa⟩ : Stages.Memory.Value.Values) =
      nativeValuesAt config input.aRam input.p fixed.point witness := hOpenings.1
  have hPorts : wa = portValuesAt config input.aRam input.p fixed.point witness := hOpenings.2
  rw [terminal_iff, ← hValues, ← hPorts]
  exact of_decide_eq_true (hChecks _ List.mem_cons_self)

/-- The valid acceptance predicate for the quartic loop, pulled back to the original input. -/
private def roundsValid (q : ValueInput config × config.Oracle.Data)
    (rounds : OracleTranscript (quarticCodec.sumcheckProtocolSpec config.logT)) : Prop :=
  (Choreo.oracleVerifier ((valueSummand config).sumcheckWith ![0, 1] quarticCodec
    config.logT)).validAcceptance (start config γ β q) rounds
      ((valueSummand config).language ![0, 1] 0)

/-- The quartic loop keeps its ArkLib error when started from the two linear combinations. -/
private theorem rounds_sound :
    rbrSoundnessUsing oracleRoles (quarticCodec.sumcheckProtocolSpec config.logT)
      {q | start config γ β q ∈ (valueSummand config).language ![0, 1] config.logT}
      (roundsValid config γ β) ⟨Choreo.uniformDraw (quarticCodec.sumcheckProtocolSpec config.logT)⟩
      (quarticCodec.sumcheckRbrError config.logT) := by
  have hRounds := (valueSummand config).sumcheckWith_rbrSoundness ![0, 1] quarticCodec config.logT
  rw [Choreo.rbrSoundness_iff_uniformDraw, OracleVerifier.rbrSoundnessUsing_iff] at hRounds
  obtain ⟨state, bound⟩ := hRounds
  exact ⟨state.comap (start config γ β) (fun _ _ h => h), fun q hFalse =>
    StateFunction.BoundedAt.comap (bound _ hFalse)⟩

/-- Prepending the two draws and appending the report to a transcript of the rounds. -/
private def fullTranscript
    (rounds : OracleTranscript (quarticCodec.sumcheckProtocolSpec config.logT))
    (messages : OracleTranscript (valuesProtocolSpec config.portCount)) :
    OracleTranscript (valueEvaluationProtocolSpec config.logT config.portCount) :=
  Generic.Transcript.append coefficientPairProtocolSpec (fun _ =>
    PFunctor.FreeM.append coefficientPairProtocolSpec fun _ =>
      PFunctor.FreeM.append (quarticCodec.sumcheckProtocolSpec config.logT) fun _ =>
        valuesProtocolSpec config.portCount) ⟨γ, ⟨⟩⟩ <|
    Generic.Transcript.append coefficientPairProtocolSpec (fun _ =>
      PFunctor.FreeM.append (quarticCodec.sumcheckProtocolSpec config.logT) fun _ =>
        valuesProtocolSpec config.portCount) ⟨β, ⟨⟩⟩ <|
    Generic.Transcript.append (quarticCodec.sumcheckProtocolSpec config.logT)
      (fun _ => valuesProtocolSpec config.portCount) rounds messages

/-- A valid run of the full verifier restricts to a valid run of the quartic loop. -/
private theorem accepted_rounds
    (rounds : OracleTranscript (quarticCodec.sumcheckProtocolSpec config.logT))
    (messages : OracleTranscript (valuesProtocolSpec config.portCount))
    (hAccept : (Choreo.oracleVerifier (Value.protocol config)).validAcceptance (input, witness)
      (fullTranscript config γ β rounds messages) (outputLanguage config)) :
    roundsValid config γ β (input, witness) rounds := by
  let loop := (valueSummand config).sumcheckWith ![0, 1] quarticCodec config.logT Unit
  let claim := startClaim config input γ β
  have hEval := (Choreo.oracleVerifier_validAcceptance_iff (Value.protocol config)
    input witness _ _).mp hAccept
  dsimp only [Value.protocol, fullTranscript] at hEval
  erw [Choreo.eval_bind, Batching.eval_combineClaims] at hEval
  dsimp only at hEval
  erw [Choreo.eval_bind, Batching.eval_combineClaims] at hEval
  dsimp only at hEval
  have hBind := Choreo.eval_bind (loop claim) (reportValues config input γ β)
    witness rounds messages
  erw [hBind] at hEval
  simp only [List.nil_append, List.forall_mem_append] at hEval
  apply (Choreo.oracleVerifier_validAcceptance_iff loop claim witness rounds _).mpr
  refine ⟨hEval.1.1, ?_⟩
  have hShared : ∃ final : FixedCycles config 0,
      ((loop claim).eval witness rounds).2.1.2 = sharedStatement config input γ β final := by
    unfold loop
    erw [Summand.eval_sumcheckWith, Summand.eval_sumcheck_stmt]
    exact fix_shared config input γ β _ ⟨[], Nat.zero_add _⟩
  obtain ⟨fixed, hFixed⟩ := hShared
  have hClaim : ((loop claim).eval witness rounds).2.1 =
      (((loop claim).eval witness rounds).2.1.1, sharedStatement config input γ β fixed) :=
    Prod.ext rfl hFixed
  rw [hClaim] at hEval ⊢
  exact report_valid config input _ γ β _ fixed messages hEval.1.2 hEval.2

/-- The value evaluation is round-by-round sound, with the error of each challenge given by
`valueEvaluationRoundError`. -/
theorem valueEvaluation_round_by_round_sound : ValueEvaluationRoundByRoundSound := by
  intro config
  rw [Choreo.rbrSoundness_iff_uniformDraw, OracleVerifier.rbrSoundnessUsing_iff]
  unfold valueEvaluationRoundError
  simp only [valueEvaluationProtocolSpec, Choreo.uniformDraw_append]
  refine Interactive.rbrSoundnessUsing_append oracleRoles
    (Lmid := fun tr => memberLanguage config tr.1)
    (draw₂ := fun _ => ⟨_⟩) (ram_sound config) ?_ (fun _ _ h => h)
  rintro ⟨γ, ⟨⟩⟩
  refine Interactive.rbrSoundnessUsing_append oracleRoles
    (Lmid := fun tr => {q | start config γ tr.1 q ∈ (valueSummand config).language ![0, 1]
      config.logT}) (draw₂ := fun _ => ⟨_⟩) (members_sound config γ) ?_ (fun _ _ h => h)
  rintro ⟨β, ⟨⟩⟩
  refine Interactive.rbrSoundnessUsing_append oracleRoles
    (Lmid := fun rounds => {q | roundsValid config γ β q rounds})
    (draw₂ := fun _ => ⟨Choreo.uniformDraw (valuesProtocolSpec config.portCount)⟩)
    (rounds_sound config γ β) ?_ (fun _ _ h => h)
  intro rounds
  refine RBRSoundnessTree.toRbrSoundnessUsing oracleRoles _ _ _ _ fun ⟨input, table⟩ hFalse => ?_
  refine .messageKeep fun rdWa => .messageKeep fun store => .messageKeep fun inc =>
    .messageKeep fun ramRa => .messageKeep fun wa => .done fun _ hAccept => hFalse ?_
  exact accepted_rounds config input table γ β rounds ⟨rdWa, store, inc, ramRa, wa, ⟨⟩⟩ hAccept

/-- The value evaluation is round-by-round knowledge sound with an empty auxiliary witness, with
the error of each challenge given by `valueEvaluationRoundError`. -/
theorem valueEvaluation_knowledge_sound : ValueEvaluationKnowledgeSound := by
  intro config
  exact Choreo.rbrKnowledgeSoundnessUsing_of_rbrSoundnessUsing (valueEvaluation_round_by_round_sound config)

end BinaryJoltQed.Piop.Memory.Value
