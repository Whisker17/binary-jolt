import BinaryJoltQed.Piop.Straddle.Proofs.Protection
import BinaryJoltQed.Exec.DerivedFolds

/-!
# Proofs about the comparisons and the port-aware read check

Each comparison fixes one more report. Its two claims test a single polynomial in the lane,
record and coefficient draws. The read check folds the history claims into a cubic Sum-check
and evaluates its public factors at the final address and cycle points.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Straddle

open scoped ENNReal NNReal Interactive.Choreo.ProtocolNotation
open CPoly (CMvPolynomial)
open CompPoly Interactive Interaction OracleComp Sumcheck
open BinaryJoltQed.Rv64i BinaryJoltQed.Protocol
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript BinaryJoltQed.Verifier.Stages
open BinaryJoltQed.Verifier.Sumcheck (CompressedRound)

attribute [local instance] fieldComparison lawfulFieldComparison

open private draw_prefix lift_injective recordBasis recordBasis_degree
  from BinaryJoltQed.Piop.Straddle.Proofs.Link
open private initial_entry sum_read_cube folded_claim
  from BinaryJoltQed.Piop.Straddle.Proofs.Protection

/-! ## Advancing the comparison prefix -/

section Prefix

variable {config : PortConfig} (port : config.Port) (previous : ComparisonPrefix config port.val)
  (data : config.Oracle.Data) (v : ComparisonVector (config.width port)) (target : F128)

/-- An honest report discharges the current identity and leaves every other port unchanged. -/
private theorem append_honest (valid : (previous, data) ∈ comparisonLanguage config port.val) :
    (ComparisonPrefix.append port previous v (portReadTarget ((config.trace data).records port)
      ⟨v.1, v.2⟩ previous.router.bitPoint), data) ∈ comparisonLanguage config (port.val + 1) := by
  refine ⟨valid.1, valid.2.1, fun p => ?_⟩
  have claim := valid.2.2 p
  rcases lt_trichotomy p.val port.val with earlier | same | later
  · have ne : p ≠ port := Fin.ne_of_val_ne earlier.ne
    simpa only [ComparisonPrefix.append, dite_eq_left earlier, dite_eq_left (Nat.lt_succ_of_lt earlier),
      dite_eq_right ne] using claim
  · obtain rfl := Fin.ext same
    simp only [ComparisonPrefix.append, dite_eq_left (Nat.lt_succ_self _),
      dite_eq_right (lt_irrefl _)] at claim ⊢
    exact ⟨rfl, claim _⟩
  · simpa only [ComparisonPrefix.append, dite_eq_right (not_lt_of_ge later.le),
      dite_eq_right (not_lt_of_ge (Nat.succ_le_of_lt later))] using claim

/-- Acceptance forces the identity at the drawn point, independently of the sent target. -/
private theorem current_identity
    (valid : (ComparisonPrefix.append port previous v target, data) ∈
      comparisonLanguage config (port.val + 1)) :
    (previous.router.comparisonAt data port).HoldsAt ⟨v.1, v.2⟩ := by
  have claim := valid.2.2 port
  simp only [ComparisonPrefix.append, dite_eq_left (Nat.lt_succ_self _)] at claim
  exact claim.2.trans claim.1

/-- If this identity holds everywhere, a true output also certifies the whole input prefix. -/
private theorem recover_prefix
    (valid : (ComparisonPrefix.append port previous v target, data) ∈
      comparisonLanguage config (port.val + 1))
    (holds : ∀ draw, (previous.router.comparisonAt data port).HoldsAt draw) :
    (previous, data) ∈ comparisonLanguage config port.val := by
  refine ⟨valid.1, valid.2.1, fun p => ?_⟩
  have claim := valid.2.2 p
  rcases lt_trichotomy p.val port.val with earlier | same | later
  · have ne : p ≠ port := Fin.ne_of_val_ne earlier.ne
    simpa only [ComparisonPrefix.append, dite_eq_left earlier, dite_eq_left (Nat.lt_succ_of_lt earlier),
      dite_eq_right ne] using claim
  · obtain rfl := Fin.ext same
    simpa only [dite_eq_right (lt_irrefl _)] using holds
  · simpa only [ComparisonPrefix.append, dite_eq_right (not_lt_of_ge later.le),
      dite_eq_right (not_lt_of_ge (Nat.succ_le_of_lt later))] using claim

end Prefix

/-- The honest target satisfies both sides for every challenge oracle. -/
theorem comparison_complete : ComparisonComplete := by
  intro config port oracle
  refine Choreo.PerfectlyComplete.completeness ?_ oracle
  rintro ⟨previous, data⟩ w valid obs hObs
  simp only [Choreo.jointRun, comparison, Choreo.withInputOracles,
    Choreo.jointRunAux_challenge, Choreo.jointRunAux_send, Choreo.jointRunAux_finish,
    Choreo.liftUnif_pure, pure_bind, simulateQ_pure, support_bind,
    support_pure, Set.mem_iUnion, Set.mem_singleton_iff, exists_prop] at hObs
  obtain ⟨v, -, rfl⟩ := hObs
  exact ⟨rfl, append_honest port previous data v valid⟩

section Polynomial

open MvPolynomial

variable {m : ℕ} {shape : ReadShape}

/-- The point coordinates and the scalar coefficient form one uniform assignment. -/
private def flattenComparison (m : ℕ) :
    ComparisonVector m ≃ ((Fin (m + 1) ⊕ Unit) → F128) :=
  ((Equiv.refl _).prodCongr (Equiv.funUnique Unit F128).symm).trans
    (Equiv.sumArrowEquivProdArrow _ _ F128).symm

/-- The coefficient and lane factor multiply the record basis. -/
private def comparisonWeight (g : Fin (2 ^ m)) (lane : Fin 2) :
    MvPolynomial (Fin (m + 1) ⊕ Unit) F128 :=
  X (.inr ()) * (if lane = 0 then 1 + X (.inl 0) else X (.inl 0)) *
    recordBasis (fun i => .inl i.succ) g

/-- Neither lane uses more than one copy of any challenge coordinate. -/
private theorem comparisonWeight_degree (g : Fin (2 ^ m)) (lane : Fin 2) :
    (comparisonWeight g lane).totalDegree ≤ m + 2 := by
  rw [Nat.add_comm m 2]
  unfold comparisonWeight
  refine (totalDegree_mul _ _).trans (Nat.add_le_add ?_ (recordBasis_degree _ _))
  refine (totalDegree_mul _ _).trans ?_
  rw [totalDegree_X]
  split
  · exact (Nat.add_le_add_left (totalDegree_add _ _) 1).trans (by simp)
  · simp

/-- The weight at a flattened draw is the port's comparison weight. -/
private theorem eval_comparisonWeight (g : Fin (2 ^ m)) (lane : Fin 2) (v : ComparisonVector m) :
    MvPolynomial.eval (flattenComparison m v) (comparisonWeight g lane) =
      (ComparisonDraw.mk v.1 v.2).weight lane g := by
  unfold comparisonWeight ComparisonDraw.weight laneWeight
  split <;> simp only [map_mul, map_add, map_one, eval_X, recordBasis, map_prod, eval_C] <;> rfl

/-- The history side minus the record side, with the witness fixed before the challenge. -/
private def comparisonError (s : ComparisonStatement shape m) :
    MvPolynomial (Fin (m + 1) ⊕ Unit) F128 :=
  (∑ i, (∑ g, ∑ lane : Fin 2, match s.records g with
    | some record =>
      if (cyclePart shape i).val = record.cycle ∧
          (addressPart shape i).val = record.baseWord + lane.val then comparisonWeight g lane else 0
    | none => 0) * C (historyTable shape s.history s.bitPoint i)) -
  ∑ g, ∑ lane : Fin 2, match s.records g with
    | some record => comparisonWeight g lane * C (lift (oldWord record lane) s.bitPoint)
    | none => 0

/-- The history and the old words are constants, so the degree is bounded by the weight's. -/
private theorem comparisonError_degree (s : ComparisonStatement shape m) :
    (comparisonError s).totalDegree ≤ m + 2 := by
  refine (totalDegree_sub _ _).trans (max_le ?_ ?_)
  · refine totalDegree_finsetSum_le fun i _ => (totalDegree_mul _ _).trans ?_
    rw [totalDegree_C, add_zero]
    refine totalDegree_finsetSum_le fun g _ => totalDegree_finsetSum_le fun lane _ => ?_
    cases s.records g with
    | none => simp
    | some record =>
      dsimp only
      split
      · exact comparisonWeight_degree g lane
      · simp
  · refine totalDegree_finsetSum_le fun g _ => totalDegree_finsetSum_le fun lane _ => ?_
    cases s.records g with
    | none => simp
    | some record =>
      refine (totalDegree_mul _ _).trans ?_
      rw [totalDegree_C, add_zero]
      exact comparisonWeight_degree g lane

/-- The discrepancy vanishes precisely at draws satisfying the comparison. -/
private theorem comparisonError_zero (s : ComparisonStatement shape m) (v : ComparisonVector m) :
    MvPolynomial.eval (flattenComparison m v) (comparisonError s) = 0 ↔
      s.HoldsAt ⟨v.1, v.2⟩ := by
  simp only [comparisonError, map_sub, map_sum, map_mul, eval_C, sub_eq_zero,
    ComparisonStatement.HoldsAt, ComparisonStatement.readSide, portReadTable, portReadTarget]
  refine iff_of_eq (congrArg₂ Eq ?_ ?_)
  · refine Finset.sum_congr rfl fun i _ => congrArg (· * _) ?_
    refine Finset.sum_congr rfl fun g _ => Finset.sum_congr rfl fun lane _ => ?_
    cases s.records g with
    | none => exact map_zero _
    | some record =>
      dsimp only
      split <;> simp [eval_comparisonWeight]
  · refine Finset.sum_congr rfl fun g _ => Finset.sum_congr rfl fun lane _ => ?_
    cases s.records g <;> simp [eval_comparisonWeight]

end Polynomial

/-- A false input can survive only at a root of a nonzero comparison discrepancy. -/
theorem comparison_round_by_round_sound : ComparisonRoundByRoundSound := by
  intro config port
  refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _
    fun ⟨previous, data⟩ hFalse => ?_
  let s := previous.router.comparisonAt data port
  let flatten := flattenComparison (config.width port)
  let bad := fun x => MvPolynomial.eval x (comparisonError s) = 0
  by_cases zero : comparisonError s = 0
  · refine .oracleChallenge (fun _ => False) (fun _ => by simp) fun v =>
      .messageKeep fun target => .done fun _ hAccept => hFalse ?_
    have verified := (Choreo.oracleVerifier_validAcceptance_iff (comparison config port)
      previous data ⟨v, target, ⟨⟩⟩ (comparisonLanguage config (port.val + 1))).mp hAccept
    refine recover_prefix port previous data v target verified.2 fun draw => ?_
    exact (comparisonError_zero s (draw.point, draw.coefficient)).mp (by rw [zero, map_zero])
  have bound : Pr{let v ← $ᵗ (ComparisonVector (config.width port))}[bad (flatten v)] ≤
      fieldShare (config.width port + 2) := by
    rw [SampleableType.prEvent_uniformSample_equiv flatten bad, fieldShare,
      ENNReal.coe_div (by simp : (Fintype.card F128 : ℝ≥0) ≠ 0),
      ENNReal.coe_natCast, ENNReal.coe_natCast]
    exact prEvent_eval_eq_zero_univ_le_div _ zero (comparisonError_degree s)
  refine .oracleChallenge (fun v => bad (flatten v)) (fun _ => bound) fun v =>
    .messageKeep fun target => .done fun good hAccept => good ?_
  have verified := (Choreo.oracleVerifier_validAcceptance_iff (comparison config port)
    previous data ⟨v, target, ⟨⟩⟩ (comparisonLanguage config (port.val + 1))).mp hAccept
  exact (comparisonError_zero s v).mpr (current_identity port previous data v target verified.2)

/-- The comparison carries the witness through unchanged. -/
theorem comparison_knowledge_sound : ComparisonKnowledgeSound := by
  exact fun config port => Choreo.rbrKnowledgeSoundnessUsing_of_rbrSoundnessUsing
    (comparison_round_by_round_sound config port)

/-- Only the joint draw contributes error, once per comparison. -/
theorem comparison_path_error_le : ComparisonPathErrorLe := by
  rintro m ⟨v, target, ⟨⟩⟩
  erw [sum_challengeNodesOn_receiver (h := rfl), sum_challengeNodesOn_sender (h := rfl),
    challengeNodesOn_pure, Finset.sum_empty, add_zero]
  unfold comparisonRoundError fieldShare
  rw [ENNReal.coe_div (by simp : (Fintype.card F128 : ℝ≥0) ≠ 0), ENNReal.coe_natCast,
    ENNReal.coe_natCast, show Fintype.card F128 = 2 ^ 128 from field_card_eq_two_pow_128,
    Nat.cast_pow, Nat.cast_ofNat, Nat.cast_add, Nat.cast_ofNat]

/-- The comparison replay appends the target and preserves earlier reports. -/
theorem comparison_replay_refines : ComparisonReplayRefines := by
  intro config port previous data target drawn vector reported unused hReplay
  unfold comparisonReplay at hReplay
  obtain ⟨point, rest, hPoint, hRest⟩ := runReplay_bind_ok hReplay
  obtain ⟨coeff, tail, hCoeff, hEnd⟩ := runReplay_bind_ok hRest
  cases hEnd
  refine ⟨?_, rfl, fun _ h => (nomatch h), rfl, ?_, ?_⟩
  · rw [draw_prefix hPoint, ofFn_getElem_eq_toList]
    cases rest <;> simp [challenge, FS.runReplay, drawFits, maxChallengeBytes] at hCoeff
    obtain ⟨rfl, rfl⟩ := hCoeff
    rfl
  · change (ComparisonPrefix.append port previous _ target).reports port _ = _
    simp [ComparisonPrefix.append]
  · intro earlier hEarlier
    change (ComparisonPrefix.append port previous _ target).reports earlier _ = _
    simp [ComparisonPrefix.append, Fin.ne_of_val_ne hEarlier.ne]

/-! ## What the comparison and protection claims establish -/

/-- A Boolean point with unit coefficient selects one lane of one record. -/
private theorem select_weight {m : ℕ} (index g : Fin (2 ^ m)) (lane l : Fin 2) :
    (ComparisonDraw.mk (Fin.cons (if lane = 0 then 0 else 1) (bits index)) 1).weight l g =
      if index = g then (if lane = l then 1 else 0) else 0 := by
  have tail : Fin.tail (Fin.cons (if lane = 0 then 0 else 1) (bits index) :
      Fin (m + 1) → F128) = bits index := by funext i; simp [Fin.tail]
  rw [ComparisonDraw.weight, tail, eq_bits]
  fin_cases lane <;> fin_cases l <;>
    simp [laneWeight, CharTwo.add_self_eq_zero]

/-- When a live record is selected, all other records and the opposite lane contribute zero. -/
private theorem select_lane {shape : ReadShape} {m : ℕ} (s : ComparisonStatement shape m)
    (index : Fin (2 ^ m)) (record : StraddleRecord) (live : s.records index = some record)
    (lane : Fin 2) (holds : ∀ draw, s.HoldsAt draw) :
    (∑ i, (if (cyclePart shape i).val = record.cycle ∧
        (addressPart shape i).val = record.baseWord + lane.val then (1 : F128) else 0) *
      historyTable shape s.history s.bitPoint i) = lift (oldWord record lane) s.bitPoint := by
  let draw : ComparisonDraw m := ⟨Fin.cons (if lane = 0 then 0 else 1) (bits index), 1⟩
  have read (i) : portReadTable shape s.records draw i =
      if (cyclePart shape i).val = record.cycle ∧
        (addressPart shape i).val = record.baseWord + lane.val then 1 else 0 := by
    rw [portReadTable, Finset.sum_eq_single_of_mem index (Finset.mem_univ _)]
    · rw [Finset.sum_eq_single_of_mem lane (Finset.mem_univ _)]
      · simp [live, draw, select_weight]
      · intro l _ ne
        simp [live, draw, select_weight, Ne.symm ne]
    · intro g _ ne
      cases s.records g <;> simp [draw, select_weight, Ne.symm ne]
  have target : portReadTarget s.records draw s.bitPoint = lift (oldWord record lane) s.bitPoint := by
    rw [portReadTarget, Finset.sum_eq_single_of_mem index (Finset.mem_univ _)]
    · simp [live, draw, select_weight, ite_mul]
    · intro g _ ne
      cases s.records g <;> simp [draw, select_weight, Ne.symm ne]
  simpa only [ComparisonStatement.HoldsAt, ComparisonStatement.readSide, read, target]
    using holds draw

/-- Selecting a record and lane leaves its unique address and cycle in the history sum. -/
theorem portReads_match_history : PortReadsMatchHistory := by
  intro shape m history records inside holds index record live hInside
  let cycle : Fin (2 ^ shape.cycleBits) := ⟨record.cycle, (inside index record live).2⟩
  have laneWord (lane : Fin 2) :
      oldWord record lane = history record.cycle ⟨record.baseWord + lane.val, by omega⟩ := by
    let word : Fin (2 ^ shape.addressBits) := ⟨record.baseWord + lane.val, by omega⟩
    apply lift_injective
    intro b
    have selected := select_lane (shape := shape) ⟨history, records, b⟩ index record live lane (holds b)
    dsimp only [historyTable] at selected
    rw [sum_read_cube shape (fun k j => (if j.val = record.cycle ∧
      k.val = record.baseWord + lane.val then 1 else 0) * lift (history j.val k) b)] at selected
    have hit (k : Fin (2 ^ shape.addressBits)) (j : Fin (2 ^ shape.cycleBits)) :
        (j.val = record.cycle ∧ k.val = record.baseWord + lane.val) ↔
          (k = word ∧ j = cycle) := by simp [Fin.ext_iff, word, cycle, and_comm]
    simpa only [hit, ite_mul, one_mul, zero_mul, ite_and, ← Finset.ite_sum_zero,
      Finset.sum_ite_eq', Finset.mem_univ, ite_true, word, cycle] using selected.symm
  exact ⟨laneWord 0, laneWord 1⟩

open private bits_finFunctionFinEquiv mleAt_eq_eval_MLE eq_symm
  from BinaryJoltQed.Protocol.Correspondence.SpartanOuter

/-- The equality-weighted zero check is the protection discrepancy at the drawn address. -/
theorem protectionOutput_feeds_folds : ProtectionOutputFeedsFolds := by
  intro plan n t width trace ws comparisons b r ramRead targets coords
  let q := plan.protectionPoint n coords
  let columns := protectionColumnsOf trace ws b r
  refine ((protectionSummand n ws).mem_eqWeighted_language ![0, 1] 0
    (FixedPoint.initial n) 1 q columns).trans ?_
  rw [one_mul]
  dsimp only [readComponentsOf]
  refine iff_of_eq (congrArg (· = (0 : F128)) (Fintype.sum_equiv finFunctionFinEquiv _ _ ?_))
  intro vertex
  change _ * (protectionResidual ws columns (FixedPoint.initial n)).eval _ =
    Protocol.eq q (bits (finFunctionFinEquiv vertex)) * _
  rw [protectionResidual, CMvPolynomial.eval_add, CMvPolynomial.eval_mul,
    initial_entry, initial_entry, initial_entry, bits_finFunctionFinEquiv, eq_eq_eqTilde,
    MvPolynomial.eqTilde_eq_prod]
  have grid (i : Fin n) : (![0, 1] : Fin 2 → F128) (vertex i) = ((vertex i : ℕ) : F128) := by
    generalize vertex i = bit
    fin_cases bit <;> simp
  simp only [grid]
  rfl

/-- The record claim remains pending when the history discrepancy vanishes. -/
theorem comparisonOutput_feeds_folds : ComparisonOutputFeedsFolds := by
  intro plan n t width trace ws comparisons b r ramRead targets coords port
  exact and_congr_right fun _ => sub_eq_zero.symm

/-- Quiet port cycles remove the cross term in the folded read claim. -/
theorem portAwareRead_claim_decomposes : PortAwareReadClaimDecomposes := by
  intro plan n t width trace ws comparisons v b r ramRead targets quiet
  exact folded_claim trace ws comparisons b r (ProtectionVector.draws (plan := plan) (logK := n) v)
    quiet ramRead targets

/-- The read projection preserves partial claims and the final RAM claim. -/
theorem readMember_projects : ReadMemberProjects := by
  exact fun _ _ _ => ⟨fun _ _ _ => Iff.rfl, fun _ _ => Iff.rfl⟩

/-! ## Evaluating the public factors at the read point -/

open private sum_eqTilde_mul_eqTilde from BinaryJoltQed.Protocol.Tables.Succinct

/-- Table evaluation is the sum of the entries weighted by their low-first Boolean indices. -/
private theorem table_sum {n : ℕ} (f : Fin (2 ^ n) → F128) (x : Fin n → F128) :
    tableValue f x = ∑ i, Protocol.eq x (bits i) * f i := by
  rw [tableValue, CMlPolynomialEval.eval_ofFn_eq_MvPolynomial_MLE', MvPolynomial.MLE',
    ← mleAt_eq_eval_MLE]
  simp only [EvalContext.mleAt, Function.comp_apply, Equiv.apply_symm_apply]

/-- Interpolating equality weights at a new point gives equality of the two points. -/
private theorem table_eq {n : ℕ} (x y : Fin n → F128) :
    tableValue (fun i => Protocol.eq x (bits i)) y = Protocol.eq x y := by
  rw [table_sum, ← finFunctionFinEquiv.sum_comp, eq_symm x y, eq_eq_eqTilde y x,
    ← sum_eqTilde_mul_eqTilde]
  refine Finset.sum_congr rfl fun v _ => ?_
  rw [bits_finFunctionFinEquiv, eq_symm y, eq_symm x, eq_eq_eqTilde, eq_eq_eqTilde]

/-- The low address and high cycle bits split the equality basis into two factors. -/
private theorem split_basis (shape : ReadShape)
    (x : Fin (shape.addressBits + shape.cycleBits) → F128)
    (i : Fin (2 ^ (shape.addressBits + shape.cycleBits))) :
    Protocol.eq x (bits i) =
      Protocol.eq (readAddressPoint shape x) (bits (addressPart shape i)) *
      Protocol.eq (readCyclePoint shape x) (bits (cyclePart shape i)) := by
  unfold Protocol.eq
  rw [Fin.prod_univ_add]
  refine congrArg₂ (· * ·) (Finset.prod_congr rfl fun k _ => ?_)
    (Finset.prod_congr rfl fun j _ => ?_)
  · simp [bits, readAddressPoint, addressPart, Tables.slice, Nat.testBit_mod_two_pow, k.isLt]
  · simp [bits, readCyclePoint, cyclePart, Tables.slice, Nat.testBit_mod_two_pow, j.isLt,
      Nat.testBit_div_two_pow, Nat.add_comm]

/-- A product of separate address and cycle tables interpolates as a product. -/
private theorem table_product (shape : ReadShape)
    (x : Fin (shape.addressBits + shape.cycleBits) → F128)
    (f : Fin (2 ^ shape.addressBits) → F128) (g : Fin (2 ^ shape.cycleBits) → F128) :
    tableValue (fun i => f (addressPart shape i) * g (cyclePart shape i)) x =
      tableValue f (readAddressPoint shape x) * tableValue g (readCyclePoint shape x) := by
  simp only [table_sum, split_basis shape x]
  rw [sum_read_cube shape (fun k j => Protocol.eq (readAddressPoint shape x) (bits k) *
    Protocol.eq (readCyclePoint shape x) (bits j) * (f k * g j)), Finset.sum_mul]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl fun _ _ => by ring

/-- Interpolation preserves a constant column even when its width is zero. -/
private theorem table_one {n : ℕ} (x : Fin n → F128) :
    tableValue (fun _ => 1) x = 1 := by
  rw [table_sum]
  exact Exec.mleAt_one x

/-- Interpolation commutes with the sum of all port columns, including an empty family. -/
private theorem table_ports {n p : ℕ} (tables : Fin p → Fin (2 ^ n) → F128) (x : Fin n → F128) :
    tableValue (fun i => ∑ j, tables j i) x = ∑ j, tableValue (tables j) x := by
  simp only [table_sum, Finset.mul_sum]
  exact Finset.sum_comm

/-- The protection weight factors into the coefficient and the two point equalities. -/
private theorem table_protect (shape : ReadShape) (ch : ReadChallenges shape)
    (x : Fin (shape.addressBits + shape.cycleBits) → F128) :
    tableValue (protectWeightTable shape ch) x =
      ch.protectCoefficient * Protocol.eq ch.protectAddress (readAddressPoint shape x) *
        Protocol.eq ch.readCycle (readCyclePoint shape x) := by
  have addr (y : Fin shape.addressBits → F128) :
      tableValue (fun k => ch.protectCoefficient * Protocol.eq ch.protectAddress (bits k)) y =
        ch.protectCoefficient * Protocol.eq ch.protectAddress y := by
    rw [← table_eq ch.protectAddress y, table_sum, table_sum, Finset.mul_sum]
    exact Finset.sum_congr rfl fun _ _ => mul_left_comm _ _ _
  exact (table_product shape x (fun k => ch.protectCoefficient * Protocol.eq ch.protectAddress
    (bits k)) (fun j => Protocol.eq ch.readCycle (bits j))).trans (by rw [addr, table_eq])

/-- The fully restricted cubic evaluates to the terminal formula in the true openings. -/
theorem portAwareRead_terminal_claim_iff : PortAwareReadTerminalClaimIff := by
  intro shape ws ch claimed point tables
  have cycle : tableValue (readCycleTable shape ch) point.point =
      Protocol.eq ch.readCycle (readCyclePoint shape point.point) := by
    unfold readCycleTable
    simpa only [one_mul, table_one, table_eq] using
      table_product shape point.point (fun _ => 1) (fun j => Protocol.eq ch.readCycle (bits j))
  have mask : tableValue (readMaskTable shape ws) point.point =
      tableValue (maskTable shape.addressBits ws) (readAddressPoint shape point.point) := by
    unfold readMaskTable
    simpa only [table_one, mul_one, maskTable] using
      table_product shape point.point (maskTable shape.addressBits ws) (fun _ => 1)
  have reads := table_ports (fun p => tables (.portRa p)) point.point
  have writes := table_ports (fun w => tables (.portWa w)) point.point
  erw [Summand.mem_language_zero]
  change (readResidual shape ws ch tables point).eval Fin.elim0 = _ ↔ _
  simp only [readResidual, restricted, CMvPolynomial.eval_add, CMvPolynomial.eval_mul,
    Spartan.eval_restrictTable_zero]
  change tableValue (readCycleTable shape ch) point.point * tableValue (tables .ramRa) point.point *
    tableValue (tables .value) point.point + tableValue (portReadsTable shape tables) point.point *
    tableValue (tables .value) point.point + tableValue (protectWeightTable shape ch) point.point *
    tableValue (readMaskTable shape ws) point.point *
    tableValue (portWritesTable shape tables) point.point = claimed ↔ _
  unfold portReadsTable portWritesTable
  rw [cycle, table_protect, mask, reads, writes]
  rfl

/-! ## Cubic Sum-check and the opening message -/

/-- The final message reports the columns at the fixed point and checks the remaining sum. -/
private def reportRead (shape : ReadShape) (ws : List (ℕ × ℕ)) (ch : ReadChallenges shape) :
    Choreo.OracleScript (F128 × FixedPoint (shape.addressBits + shape.cycleBits) 0)
      (columnOracle (ReadColumn shape.ports shape.writers) (shape.addressBits + shape.cycleBits))
      (FixedPoint (shape.addressBits + shape.cycleBits) 0 × ReadOpenings shape.ports shape.writers)
      (columnOracle (ReadColumn shape.ports shape.writers) (shape.addressBits + shape.cycleBits))
      (openingsProtocolSpec (ReadOpenings shape.ports shape.writers)) Unit Unit :=
  protocol
    input (s, r), oracles tables
    prover sends openings : ReadOpenings shape.ports shape.writers :=
      readOpeningsAt shape r tables
    verifier checks "port-aware read" : s = readTerminal shape ws ch r.point openings
    output (r, openings), oracles tables

/-- Honest cubic rounds end with a true terminal claim, for every challenge oracle. -/
theorem portAwareRead_complete : PortAwareReadComplete := by
  intro shape ws ch oracle
  have lawful : cubicCodec.Lawful (Rule.grid ![0, 1]) :=
    (Codec.omitCoeff_lawful_iff _ _).mpr (Rule.coeffWeight_boolean_of_ne_zero one_ne_zero)
  have rounds := (readSummand shape ws ch).sumcheckWith_perfectlyComplete ![0, 1]
    cubicCodec lawful (shape.addressBits + shape.cycleBits) (W := Unit) ⊤ Summand.IsFixInvariant.top
  rw [Summand.relation_top, Summand.relation_top] at rounds
  refine Choreo.PerfectlyComplete.completeness
    (Choreo.PerfectlyComplete.bind (s₂ := reportRead shape ws ch) rounds ?_) oracle
  rintro ⟨⟨sum, point⟩, tables⟩ w hClaim obs hObs
  have hTrue := ((portAwareRead_terminal_claim_iff shape ws ch sum point tables).mp hClaim).symm
  simp only [Choreo.jointRun, reportRead, Choreo.withInputOracles] at hObs
  rw [Choreo.jointRunAux_send, Choreo.liftUnif_pure, pure_bind] at hObs
  simp only [Choreo.jointRunAux_finish, simulateQ_pure, support_bind, support_pure,
    Set.mem_iUnion, Set.mem_singleton_iff, exists_prop, exists_eq_left] at hObs
  subst obs
  refine ⟨?_, rfl⟩
  simp only [Choreo.VerifierComp.eval_monadBind, Choreo.VerifierComp.eval_check,
    Choreo.VerifierComp.eval_monadPure, List.append_nil, List.all_cons, List.all_nil,
    Bool.and_true, Bool.true_and]
  exact ite_eq_left (decide_eq_true hTrue)

/-- True openings passing the final check imply the last sum, so only the rounds cost error. -/
theorem portAwareRead_round_by_round_sound : PortAwareReadRoundByRoundSound := by
  intro shape ws ch
  let n := shape.addressBits + shape.cycleBits
  have report : (Choreo.oracleVerifier (reportRead shape ws ch)).rbrSoundnessUsing
      ((readSummand shape ws ch).language ![0, 1] 0) (readOutputLanguage shape)
      ⟨Choreo.uniformDraw (openingsProtocolSpec (ReadOpenings shape.ports shape.writers))⟩
      (fun _ => 0) := by
    refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _
      fun ⟨⟨sum, point⟩, tables⟩ hFalse => ?_
    refine .messageKeep fun openings => .done fun _ hAccept => hFalse ?_
    have verified := (Choreo.oracleVerifier_validAcceptance_iff (reportRead shape ws ch)
      (sum, point) tables ⟨openings, ⟨⟩⟩ (readOutputLanguage shape)).mp hAccept
    apply (portAwareRead_terminal_claim_iff shape ws ch sum point tables).mpr
    rw [← show openings = readOpeningsAt shape point tables from verified.2]
    exact (of_decide_eq_true (verified.1 _ List.mem_cons_self)).symm
  have composed := Choreo.rbrSoundnessUsing_bind
    ((readSummand shape ws ch).sumcheckWith ![0, 1] cubicCodec n Unit) (reportRead shape ws ch)
    ((readSummand shape ws ch).sumcheckWith_rbrSoundness ![0, 1] cubicCodec n) report
  refine (Choreo.rbrSoundness_iff_uniformDraw _ _ _ _).2 ?_
  simp only [portAwareReadProtocolSpec, Choreo.uniformDraw_append]
  exact composed

/-- The read columns already form the witness carried by the protocol. -/
theorem portAwareRead_knowledge_sound : PortAwareReadKnowledgeSound := by
  exact fun shape ws ch => Choreo.rbrKnowledgeSoundnessUsing_of_rbrSoundnessUsing
    (portAwareRead_round_by_round_sound shape ws ch)

/-- Each address or cycle coordinate costs one cubic round. -/
theorem portAwareRead_path_error_le : PortAwareReadPathErrorLe := by
  intro shape path
  simp only [portAwareReadRoundError, portAwareReadProtocolSpec, sum_challengeNodesOn_combineDraw,
    Finset.sum_const_zero, add_zero]
  refine (cubicCodec.sum_challengeNodesOn_sumcheckRbrError_le
    (shape.addressBits + shape.cycleBits) _).trans_eq ?_
  simp only [ENNReal.coe_div (by simp : (Fintype.card F128 : ℝ≥0) ≠ 0), ENNReal.coe_natCast]
  rw [show Fintype.card F128 = 2 ^ 128 from field_card_eq_two_pow_128,
    Nat.cast_pow, Nat.cast_ofNat, ← mul_div_assoc, mul_comm, Nat.cast_add, Nat.cast_ofNat]

/-- The executable mask and point kernels implement the public factors in the terminal. -/
private theorem read_expected (shape : ReadShape) (ws : List (ℕ × ℕ)) (ch : ReadChallenges shape)
    (x : Fin (shape.addressBits + shape.cycleBits) → F128)
    (openings : ReadOpenings shape.ports shape.writers) :
    portAwareReadExpected shape ws ch x openings = readTerminal shape ws ch x openings := by
  simp only [portAwareReadExpected, readTerminal, Exec.eqPts_ofFn]
  rw [protectionMask_matches_executable shape.addressBits ws (readAddressPoint shape x)]
  ring

/-- On arbitrary reports, the only check after the rounds is the Rust read equation. -/
theorem portAwareRead_final_check_matches_rust : PortAwareReadFinalCheckMatchesRust := by
  intro shape ws ch statement tables rounds openings
  have hEval := Choreo.eval_bind
    ((readSummand shape ws ch).sumcheckWith ![0, 1] cubicCodec
      (shape.addressBits + shape.cycleBits) Unit statement)
    (reportRead shape ws ch) tables rounds ⟨openings, ⟨⟩⟩
  dsimp only
  erw [hEval]
  refine ⟨?_, rfl⟩
  rw [List.forall_mem_append, read_expected]
  refine and_congr_right fun _ => ?_
  exact ⟨fun h => of_decide_eq_true (h _ List.mem_cons_self), fun h check hMem => by
    obtain rfl := List.mem_singleton.mp hMem
    exact decide_eq_true h⟩

/-! ## Executable replay -/

open private transcriptFromFunctions from BinaryJoltQed.Piop.CubicRounds

/-- The degree-parametric transcript agrees with the cubic transcript round for round. -/
private theorem cubic_transcript {n : ℕ} (messages : Fin n → CompressedRound 3)
    (challenges : Fin n → F128) :
    compressedRoundTranscript n messages challenges = transcriptFromFunctions n messages challenges := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [compressedRoundTranscript, transcriptFromFunctions, ih]

/-- Substitution appends the remaining coordinates in order without modifying the columns. -/
private theorem fix_read (shape : ReadShape) (ws : List (ℕ × ℕ)) (ch : ReadChallenges shape)
    {k : ℕ} (v : Fin k → F128) (fixed : FixedPoint (shape.addressBits + shape.cycleBits) k)
    (tables : ReadColumn shape.ports shape.writers →
      Fin (2 ^ (shape.addressBits + shape.cycleBits)) → F128) :
    ((readSummand shape ws ch).fixStmts v fixed).val = fixed.val ++ List.ofFn v ∧
    ((readSummand shape ws ch).fixOracles v).f tables = tables := by
  induction k with
  | zero => simp only [List.ofFn_zero, List.append_nil]; exact ⟨rfl, rfl⟩
  | succ k ih =>
    have tail := ih (Fin.tail v) (fixed.append (v 0))
    refine ⟨tail.1.trans ?_, tail.2⟩
    simp only [FixedPoint.append, List.ofFn_succ, List.append_assoc, List.singleton_append]
    rfl

/-- A successful replay supplies the round claim chain and the final Rust equation. -/
theorem portAwareRead_replay_refines : PortAwareReadReplayRefines := by
  intro shape ws ch claim messages nonces openings tables drawn point unused hReplay
  unfold portAwareReadReplay at hReplay
  obtain ⟨⟨finalClaim, draws⟩, rest, hRounds, hEnd⟩ := runReplay_bind_ok hReplay
  have hFinal : finalClaim = portAwareReadExpected shape ws ch (fun i => draws[i]) openings := by
    by_contra h
    simp only [ite_eq_right h, failWith, FS.runReplay_bind, FS.runReplay] at hEnd
    contradiction
  simp [hFinal] at hEnd
  cases hEnd
  let n := shape.addressBits + shape.cycleBits
  have fixed := fix_read shape ws ch (fun i => point[i]) (FixedPoint.initial n) tables
  have hPoint : (readSummand shape ws ch).fixStmts (fun i => point[i]) (FixedPoint.initial n) =
      (⟨point.toList, by simp [n]⟩ : FixedPoint n 0) := by
    apply Subtype.ext
    rw [fixed.1, ofFn_getElem_eq_toList]
    rfl
  have chain := cubic_rounds_agree (readSummand shape ws ch) claim (FixedPoint.initial n)
    tables messages point
  dsimp only [roundTranscript] at chain
  rw [← cubic_transcript, rounds_claimChain hRounds, hPoint, fixed.2] at chain
  have check := portAwareRead_final_check_matches_rust shape ws ch
    (claim, FixedPoint.initial n) tables
    (compressedRoundTranscript n (fun i => messages[i]) (fun i => point[i])) openings
  refine ⟨check.1.mpr ⟨chain.1, ?_⟩, check.2.trans ?_⟩
  · rw [chain.2]
    dsimp only [FixedPoint.point]
    rw [← ofFn_getElem_eq_toList point, Spartan.columnPoint_ofFn]
    exact hFinal
  · exact congrArg (fun result => ((result.1.2, openings), result.2)) chain.2

open private expectedAtIo from BinaryJoltQed.Verifier.Stages.Memory.Read

/-- With empty port sums the native RAM batching coefficient selects precisely the read term. -/
theorem portAwareRead_extends_native : PortAwareReadExtendsNative := by
  intro admitted a t p r τ γ address cycle initial values ws q coeff
  have array {n : ℕ} (v : Vector F128 n) :
      Array.ofFn (fun i : Fin n => v[i]) = v.toArray := by
    exact congrArg Vector.toArray (Vector.ofFn_getElem (xs := v))
  simp only [Memory.Read.expected, expectedAtIo, portAwareReadExpected]
  unfold readCyclePoint
  simp only [Fin.append_right, array]
  simp

end BinaryJoltQed.Piop.Straddle
