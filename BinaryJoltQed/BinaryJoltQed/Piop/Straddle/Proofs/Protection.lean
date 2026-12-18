import BinaryJoltQed.Piop.Straddle.Proofs.Link
import BinaryJoltQed.Protocol.Correspondence.SpartanOuter
import BinaryJoltQed.Run.Protection
import BinaryJoltQed.Verifier.Image

/-!
# Proofs about the protection phase

This file proves the statements about the protection phase from `Piop/Straddle/Statements.lean`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Straddle

open scoped ENNReal NNReal
open CPoly (CMvPolynomial)
open CompPoly Interactive Interaction OracleComp Sumcheck PFunctor FreeM
open BinaryJoltQed.Rv64i BinaryJoltQed.Protocol
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript BinaryJoltQed.Verifier.Stages

attribute [local instance] fieldComparison lawfulFieldComparison

open private draw_prefix lift_injective recordBasis recordBasis_degree
  from BinaryJoltQed.Piop.Straddle.Proofs.Link
open private mleAt_eq_eval_MLE
  from BinaryJoltQed.Protocol.Correspondence.SpartanOuter
open private mask_map from BinaryJoltQed.Run.Protection

/-- Proof of `ProtectionAddressIsDrawEqPoint`. -/
theorem protectionAddress_is_draw_eq_point : ProtectionAddressIsDrawEqPoint := fun _ _ => rfl

/-- Proof of `ProtectionAddressComplete`. -/
theorem protectionAddress_complete : ProtectionAddressComplete := by
  intro n ws oracle
  have h := (protectionSummand n ws).drawEqPoint_completeness n (W := Unit) ⊤ oracle
  rw [Summand.zeroCheckRelation_top] at h
  change (Choreo.oracleReduction _).completeness _ _
    ((protectionSummand n ws).eqWeighted.relation ![0, 1] ⊤ n) 0 at h
  rw [Summand.relation_top] at h
  exact h

/-- Proof of `ProtectionAddressRoundByRoundSound`. -/
theorem protectionAddress_round_by_round_sound : ProtectionAddressRoundByRoundSound := by
  intro n ws
  have h := (protectionSummand n ws).drawEqPoint_rbrSoundnessUsing n
  rw [← uniformDraw_eqPointProtocolSpec] at h
  exact h

/-- Proof of `ProtectionAddressKnowledgeSound`. -/
theorem protectionAddress_knowledge_sound : ProtectionAddressKnowledgeSound := by
  exact fun n ws => Choreo.rbrKnowledgeSoundnessUsing_of_rbrSoundnessUsing
    (protectionAddress_round_by_round_sound n ws)

/-- A single vector challenge charges its degree once, regardless of its length. -/
private theorem draw_error {α : Type} (degree : ℕ) (path : Path (challengeProtocolSpec α)) :
    ∑ _node ∈ challengeNodesOn oracleRoles (challengeProtocolSpec α) path, fieldShare degree =
      (degree : ℝ≥0∞) / (2 : ℝ≥0∞) ^ 128 := by
  obtain ⟨_, ⟨⟩⟩ := path
  rw [sum_challengeNodesOn_receiver (h := rfl), challengeNodesOn_pure, Finset.sum_empty, add_zero,
    fieldShare, ENNReal.coe_div (by simp : (Fintype.card F128 : ℝ≥0) ≠ 0), ENNReal.coe_natCast,
    ENNReal.coe_natCast, show Fintype.card F128 = 2 ^ 128 from field_card_eq_two_pow_128,
    Nat.cast_pow, Nat.cast_ofNat]

/-- Proof of `ProtectionAddressPathErrorLe`. -/
theorem protectionAddress_path_error_le : ProtectionAddressPathErrorLe := by
  exact fun n path => (draw_error (α := Fin n → F128) n path).le

/-- Proof of `ProtectionMaskMatchesExecutable`. -/
theorem protectionMask_matches_executable : ProtectionMaskMatchesExecutable := by
  intro n ws point
  rw [Exec.protectionMask_eq, tableValue, CMlPolynomialEval.eval_ofFn_eq_MvPolynomial_MLE',
    MvPolynomial.MLE', ← mleAt_eq_eval_MLE]
  simp only [Function.comp_apply, Equiv.apply_symm_apply, maskTable]

/-- At a Boolean point an unrestricted column returns its low-bit-first entry. -/
private theorem initial_entry {n : ℕ} (table : Fin (2 ^ n) → F128) (v : Fin n → Fin 2) :
    (restricted table (FixedPoint.initial n)).eval ((![0, 1] : Fin 2 → F128) ∘ v) =
      table (finFunctionFinEquiv v) := by
  have hGrid : (![0, 1] : Fin 2 → F128) ∘ v = fun i => ((v i : ℕ) : F128) := by
    funext i
    change (![0, 1] : Fin 2 → F128) (v i) = _
    generalize v i = bit
    fin_cases bit <;> simp
  rw [hGrid, restricted, FixedPoint.initial, Spartan.eval_restrictTable_boolean,
    Spartan.columnPoint_nil, CMlPolynomialEval.eval_ofFn_boolean]

/-- The address zero-check is exactly the pointwise equation on the two columns. -/
private theorem zero_check_iff {n : ℕ} (ws : List (ℕ × ℕ))
    (tables : ProtectionColumn → Fin (2 ^ n) → F128) :
    (FixedPoint.initial n, tables) ∈ (protectionSummand n ws).zeroCheckLanguage n ↔
      ∀ k, tables .native k + maskTable n ws k * tables .writes k = 0 := by
  rw [finFunctionFinEquiv.surjective.forall]
  refine forall_congr' fun v => ?_
  change (protectionResidual ws tables (FixedPoint.initial n)).eval _ = 0 ↔ _
  rw [protectionResidual, CMvPolynomial.eval_add, CMvPolynomial.eval_mul,
    initial_entry, initial_entry, initial_entry]

/-- A nonempty store list at a cycle supplies a live record, hence a quiet native access. -/
private theorem quiet_of_records {plan : Occupancy} {n t : ℕ} {width : Family → ℕ}
    {trace : PortTrace plan n t width} (quiet : trace.PortCyclesQuiet) (j : Fin (2 ^ t))
    (live : StraddleRecord.recordsAt trace.storeRecords j.val ≠ []) :
    (trace.accesses j).isStore = false ∨ (trace.accesses j).inc = 0 := by
  obtain ⟨record, hMem⟩ := List.exists_mem_of_ne_nil _ live
  obtain ⟨hStore, hCycle⟩ := List.mem_filter.mp hMem
  obtain ⟨port, _, hPort⟩ := List.mem_flatMap.mp hStore
  split at hPort <;> [skip; contradiction]
  obtain ⟨index, _, hIndex⟩ := List.mem_filterMap.mp hPort
  have hEq := beq_iff_eq.mp hCycle
  simpa only [hEq] using quiet port index record (by rw [hEq]; exact j.isLt) hIndex

/-- Proof of `ProtectionZeroCheckVanishes`. -/
theorem protectionZeroCheck_vanishes : ProtectionZeroCheckVanishes := by
  intro plan n t width trace ws quiet vanishes k j protectedK
  have hMask : maskTable n ws k = 1 := by
    rw [maskTable, mask_map, show Tables.protectedMask (R := ZMod 2) ws k = 1 from protectedK,
      map_one]
  have hResidual (b : Fin 6 → F128) := (zero_check_iff ws _).mp (vanishes b (bits j)) k
  simp only [protectionColumnsOf, eq_bits, ite_mul, one_mul, zero_mul,
    Finset.sum_ite_eq, Finset.mem_univ, ite_true, hMask] at hResidual
  have hPort : portIncrement trace.storeRecords j.val k.val = 0 := by
    by_cases empty : StraddleRecord.recordsAt trace.storeRecords j.val = []
    · simp [portIncrement, empty]
    apply lift_injective
    intro b
    rcases quiet_of_records quiet j empty with noStore | noInc
    · simpa only [PortTrace.store, noStore, Bool.false_eq_true, ite_false, mul_zero, zero_mul,
        Finset.sum_const_zero, zero_add, lift_zero] using hResidual b
    · simpa only [noInc, lift_zero, mul_zero, Finset.sum_const_zero, zero_add] using hResidual b
  refine ⟨hPort, ?_⟩
  rw [nativeWrite, dite_eq_left j.isLt]
  dsimp only
  split
  · rename_i hWrite
    obtain ⟨hRam, hStore, hWord⟩ := hWrite
    apply lift_injective
    intro b
    have hSelected (w : Fin (2 ^ n)) : trace.ramRa w j = if k = w then 1 else 0 := by
      simp [PortTrace.ramRa, hRam, hWord, Fin.ext_iff]
    have h := hResidual b
    rw [hPort, lift_zero, add_zero] at h
    rw [lift_zero]
    simpa [hSelected, PortTrace.store, hStore, ite_mul, hMask] using h
  · rfl

/-- XOR of an odd number of equal words returns that word. -/
private theorem xor_odd {α : Type} (xs : List α) (f : α → BitVec 64) (word : BitVec 64)
    (same : ∀ x ∈ xs, f x = word) (odd : xs.length % 2 = 1) :
    (xs.map f).foldl (· ^^^ ·) 0 = word := by
  induction xs using List.twoStepInduction with
  | nil => contradiction
  | singleton x => simp [same x (by simp)]
  | cons_cons x y xs ih =>
    rw [List.map_cons, List.map_cons, List.foldl_cons, List.foldl_cons, same x (by simp),
      same y (by simp), show (0 : BitVec 64) ^^^ word ^^^ word = 0 by simp]
    exact ih (fun z hz => same z (by simp [hz])) (by simp only [List.length_cons] at odd; omega)

/-- Proof of `ProtectedPortIncrementKeeps`. -/
theorem protectedPortIncrement_keeps : ProtectedPortIncrementKeeps := by
  intro n ws records cycle zero odd agree record member lane index hIndex protectedIndex
  refine Eq.trans (xor_odd _ (fun other => laneIncrementAt other index.val)
    (record.increment lane) ?_ odd).symm (zero index protectedIndex)
  intro other hOther
  obtain ⟨base, inc⟩ := agree other hOther record member
  fin_cases lane <;> simp [laneIncrementAt, base, inc, hIndex]

/-! ## The read identity on the Boolean cube -/

/-- Splitting the low address bits from the high cycle bits reindexes the read cube. -/
private theorem sum_read_cube (shape : ReadShape)
    (f : Fin (2 ^ shape.addressBits) → Fin (2 ^ shape.cycleBits) → F128) :
    ∑ i, f (addressPart shape i) (cyclePart shape i) = ∑ k, ∑ j, f k j := by
  let e : Fin (2 ^ shape.cycleBits) × Fin (2 ^ shape.addressBits) ≃
      Fin (2 ^ (shape.addressBits + shape.cycleBits)) :=
    finProdFinEquiv.trans (finCongr (by rw [pow_add, mul_comm]))
  rw [← e.sum_comp, Fintype.sum_prod_type, Finset.sum_comm]
  refine Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun j _ => ?_
  have low : addressPart shape (e (j, k)) = k := by
    apply Fin.ext
    change (k.val + 2 ^ shape.addressBits * j.val) / 2 ^ 0 % 2 ^ shape.addressBits = k.val
    simp [Nat.mod_eq_of_lt k.isLt]
  have high : cyclePart shape (e (j, k)) = j := by
    apply Fin.ext
    change (k.val + 2 ^ shape.addressBits * j.val) / 2 ^ shape.addressBits %
      2 ^ shape.cycleBits = j.val
    rw [Nat.add_mul_div_left _ _ (Nat.two_pow_pos _), Nat.div_eq_of_lt k.isLt,
      zero_add, Nat.mod_eq_of_lt j.isLt]
  rw [low, high]

/-- The initial read claim sums the native, port and protection contributions separately. -/
private theorem initial_read_claim (shape : ReadShape) (ws : List (ℕ × ℕ))
    (ch : ReadChallenges shape)
    (tables : ReadColumn shape.ports shape.writers →
      Fin (2 ^ (shape.addressBits + shape.cycleBits)) → F128) (target : F128) :
    ((target, FixedPoint.initial _), tables) ∈
      (readSummand shape ws ch).language ![0, 1] (shape.addressBits + shape.cycleBits) ↔
    (∑ i, readCycleTable shape ch i * tables .ramRa i * tables .value i) +
      (∑ p, ∑ i, tables (.portRa p) i * tables .value i) +
      (∑ i, protectWeightTable shape ch i * readMaskTable shape ws i *
        portWritesTable shape tables i) = target := by
  erw [Summand.mem_language]
  rw [Finset.sum_comm (s := Finset.univ (α := Fin shape.ports)), ← Finset.sum_add_distrib,
    ← Finset.sum_add_distrib]
  refine iff_of_eq (congrArg (· = target) (Fintype.sum_equiv finFunctionFinEquiv _ _ ?_))
  intro vertex
  change (readResidual shape ws ch tables (FixedPoint.initial _)).eval _ = _
  simp only [readResidual, CMvPolynomial.eval_add, CMvPolynomial.eval_mul, initial_entry,
    portReadsTable, Finset.sum_mul]

section Read

variable {plan : Occupancy} {n t : ℕ} {width : Family → ℕ}
  (trace : PortTrace plan n t width) (ws : List (ℕ × ℕ))
  (comparisons : (p : Fin plan.readers) → ComparisonDraw (width (plan.family p)))
  (b : Fin 6 → F128) (r : Fin t → F128) (draws : ProtectionDraws n plan.readers)

local notation "shape" => straddleShape plan n t
local notation "columns" => readColumnsOf trace ws comparisons draws b

/-- With no store family the port increment is identically zero. -/
private theorem no_writer (trace : PortTrace .loadOnly n t width) (j k : ℕ) :
    portIncrement trace.storeRecords j k = 0 := by
  simp [portIncrement, PortTrace.storeRecords, Occupancy.family, StraddleRecord.recordsAt,
    Occupancy.readers, List.finRange_succ]

/-- The unique writer column represents the whole port increment, also for the empty sum. -/
private theorem writer_column (i : Fin (2 ^ (n + t))) :
    portWritesTable shape columns i =
      lift (portIncrement trace.storeRecords (cyclePart shape i).val (addressPart shape i).val) b := by
  simp only [portWritesTable, readColumnsOf, Finset.sum_const, Finset.card_univ, Fintype.card_fin]
  cases plan
  · rw [no_writer, lift_zero, smul_zero]
  · exact one_smul ℕ _
  · exact one_smul ℕ _

/-- At any nonzero port read the native protection correction vanishes by quietness. -/
private theorem port_correction (quiet : trace.PortCyclesQuiet) (p : Fin plan.readers)
    (i : Fin (2 ^ (n + t))) :
    portReadTable shape (trace.records p) (comparisons p) i *
      (draws.coefficient * maskTable n ws (addressPart shape i) *
       trace.store (cyclePart shape i) * lift (trace.accesses (cyclePart shape i)).inc b) = 0 := by
  unfold portReadTable
  rw [Finset.sum_mul]
  refine Finset.sum_eq_zero fun g _ => ?_
  rw [Finset.sum_mul]
  refine Finset.sum_eq_zero fun lane _ => ?_
  cases hRecord : trace.records p g with
  | none => exact zero_mul _
  | some record =>
    dsimp only
    split
    · rename_i hit
      have hCycle := hit.1
      have hInside : record.cycle < 2 ^ t := hCycle ▸ (cyclePart shape i).isLt
      have hj : (⟨record.cycle, hInside⟩ : Fin (2 ^ t)) = cyclePart shape i := Fin.ext hCycle.symm
      have hQuiet := quiet p g record hInside hRecord
      rw [hj] at hQuiet
      rcases hQuiet with noStore | noInc
      · simp [PortTrace.store, noStore]
      · rw [noInc, lift_zero, mul_zero, mul_zero]
    · exact zero_mul _

/-- Each port contributes its fold times the comparison against uncorrected history. -/
private theorem port_contribution (quiet : trace.PortCyclesQuiet) (p : Fin plan.readers) :
    (∑ i, columns (.portRa p) i * columns .value i) =
      draws.folds p * ∑ i, portReadTable shape (trace.records p) (comparisons p) i *
        historyTable shape trace.history b i := by
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  dsimp only [readColumnsOf, historyTable]
  rw [mul_assoc, mul_add, port_correction trace ws comparisons b draws quiet p i, add_zero]

/-- The native term contributes the native read plus the constant protection residual. -/
private theorem native_contribution (q : Fin n → F128) :
    (∑ i, readCycleTable shape (ReadChallenges.ofDraws shape r draws) i *
      columns .ramRa i * columns .value i) =
    nativeReadSum trace b r + draws.coefficient *
      ∑ k, Protocol.eq q (bits k) * protectionColumnsOf trace ws b r .native k := by
  have hOne : ∑ k, Protocol.eq q (bits k) = 1 := by
    simpa only [EvalContext.mleAt, mul_one] using Exec.mleAt_one q
  dsimp only [readCycleTable, ReadChallenges.ofDraws, readColumnsOf, protectionColumnsOf,
    nativeReadSum]
  rw [← Finset.sum_mul, hOne, one_mul, sum_read_cube shape (fun k j =>
    Protocol.eq r (bits j) * trace.ramRa k j *
      (lift (trace.history j.val k) b + draws.coefficient * maskTable n ws k *
        trace.store j * lift (trace.accesses j).inc b))]
  simp only [Finset.mul_sum, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring

/-- The writer term is the address-weighted port part of the protection residual. -/
private theorem writer_contribution :
    (∑ i, protectWeightTable shape (ReadChallenges.ofDraws shape r draws) i *
      readMaskTable shape ws i * portWritesTable shape columns i) =
    draws.coefficient * ∑ k, Protocol.eq draws.address (bits k) *
      (maskTable n ws k * protectionColumnsOf trace ws b r .writes k) := by
  simp only [writer_column, protectWeightTable, ReadChallenges.ofDraws, readMaskTable]
  erw [sum_read_cube shape (fun k j => draws.coefficient * Protocol.eq draws.address (bits k) *
    Protocol.eq r (bits j) * maskTable n ws k *
    lift (portIncrement trace.storeRecords j.val k.val) b)]
  simp only [protectionColumnsOf, maskTable, Finset.mul_sum]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring

/-- Distributing the target over the folds leaves exactly the three read discrepancies. -/
private theorem folded_claim (quiet : trace.PortCyclesQuiet) (ramRead : F128)
    (targets : Fin plan.readers → F128) :
    ((ramRead + ∑ p, draws.folds p * targets p, FixedPoint.initial (n + t)), columns) ∈
      (readSummand shape ws (ReadChallenges.ofDraws shape r draws)).language ![0, 1] (n + t) ↔
    (readComponentsOf trace ws comparisons b r ramRead targets draws.address).CombineToZero
      draws.coefficient draws.folds := by
  erw [initial_read_claim]
  rw [native_contribution trace ws comparisons b r draws draws.address,
    writer_contribution trace ws comparisons b r draws]
  simp only [port_contribution trace ws comparisons b draws quiet, ReadComponents.CombineToZero,
    readComponentsOf, mul_add, Finset.sum_add_distrib, mul_sub, Finset.sum_sub_distrib]
  rw [← sub_eq_zero]
  exact iff_of_eq (congrArg (· = (0 : F128)) (by ring))

end Read

/-! ## The joint challenge polynomial -/

/-- Errors fixed before the draw, with one protection error per Boolean address. -/
private structure FoldErrors (plan : Occupancy) (n : ℕ) where
  native : F128
  residual : Fin (2 ^ n) → F128
  ports : Fin plan.readers → F128

namespace FoldErrors

open MvPolynomial

variable {plan : Occupancy} {n : ℕ}

/-- Before folding, each individual claim must hold. -/
private def Valid (errors : FoldErrors plan n) : Prop :=
  errors.native = 0 ∧ (∀ k, errors.residual k = 0) ∧ ∀ p, errors.ports p = 0

/-- One scalar equation tests all discrepancies after the draws. -/
private def combined (errors : FoldErrors plan n) (v : ProtectionVector plan n) : F128 :=
  errors.native + v.2.1 * (∑ k, Protocol.eq (plan.protectionPoint n v.1) (bits k) *
    errors.residual k) + ∑ p, v.2.2 p * errors.ports p

/-- Zero discrepancies give a true scalar equation for every draw. -/
private theorem combined_zero {errors : FoldErrors plan n} (valid : errors.Valid)
    (v : ProtectionVector plan n) : errors.combined v = 0 := by
  simp [combined, valid.1, valid.2.1, valid.2.2]

/-- The challenge coordinates index the optional address, the coefficient and the read folds. -/
private abbrev Coordinate (plan : Occupancy) (n : ℕ) :=
  Fin (plan.addressBits n) ⊕ Unit ⊕ Fin plan.readers

/-- Reindexing a challenge vector by its coordinates preserves the uniform law. -/
private def flatten (plan : Occupancy) (n : ℕ) :
    ProtectionVector plan n ≃ (Coordinate plan n → F128) :=
  let tail := ((Equiv.funUnique Unit F128).symm.prodCongr (Equiv.refl (Fin plan.readers → F128))).trans
    (Equiv.sumArrowEquivProdArrow Unit (Fin plan.readers) F128).symm
  ((Equiv.refl _).prodCongr tail).trans (Equiv.sumArrowEquivProdArrow _ _ F128).symm

/-- Without a writer the weight is evaluated at the fixed zero point. -/
private def basis (n : ℕ) (k : Fin (2 ^ n)) :
    (plan : Occupancy) → MvPolynomial (Coordinate plan n) F128
  | .loadOnly => C (Protocol.eq 0 (bits k))
  | .storeOnly => recordBasis Sum.inl k
  | .both => recordBasis Sum.inl k

/-- The equality weight uses each drawn address coordinate at most once. -/
private theorem basis_degree (k : Fin (2 ^ n)) :
    (basis n k plan).totalDegree ≤ plan.addressBits n := by
  cases plan
  · simp [basis]
  · exact recordBasis_degree _ k
  · exact recordBasis_degree _ k

/-- Evaluating a basis polynomial gives the address equality weight of the draw. -/
private theorem eval_basis (k : Fin (2 ^ n)) (v : ProtectionVector plan n) :
    MvPolynomial.eval (flatten plan n v) (basis n k plan) =
      Protocol.eq (plan.protectionPoint n v.1) (bits k) := by
  cases plan <;> simp only [basis, recordBasis, map_prod, map_add, map_one, eval_X, eval_C] <;> rfl

/-- The polynomial tested by the single protection challenge. -/
private def polynomial (errors : FoldErrors plan n) : MvPolynomial (Coordinate plan n) F128 :=
  C errors.native + X (.inr (.inl ())) * (∑ k, basis n k plan * C (errors.residual k)) +
    ∑ p, X (.inr (.inr p)) * C (errors.ports p)

/-- Only the protection coefficient multiplies the address polynomial. -/
private theorem degree (errors : FoldErrors plan n) :
    errors.polynomial.totalDegree ≤ protectionLoss plan n := by
  have hLoss : 1 + plan.addressBits n ≤ protectionLoss plan n := by
    cases plan <;> simp [protectionLoss, Occupancy.writers, Occupancy.addressBits] <;> omega
  refine le_trans ?_ hLoss
  unfold polynomial
  refine (totalDegree_add _ _).trans (max_le ((totalDegree_add _ _).trans (max_le
    (by simp) ?_)) ?_)
  · refine (totalDegree_mul _ _).trans (Nat.add_le_add (by simp) ?_)
    refine totalDegree_finsetSum_le fun k _ => (totalDegree_mul _ _).trans ?_
    rw [totalDegree_C, add_zero]
    exact basis_degree k
  · exact totalDegree_finsetSum_le fun _ _ => (totalDegree_mul _ _).trans (by simp)

/-- Evaluation at the flattened vector is the same scalar equation as in the read claim. -/
private theorem eval_polynomial (errors : FoldErrors plan n) (v : ProtectionVector plan n) :
    MvPolynomial.eval (flatten plan n v) errors.polynomial = errors.combined v := by
  simp only [polynomial, map_add, map_sum, map_mul, eval_C, eval_X, eval_basis]
  rfl

/-- Unit folds isolate each port, and Boolean addresses isolate each protection error. -/
private theorem valid_of_zero (errors : FoldErrors plan n)
    (constant : plan = .loadOnly → ∀ k l, errors.residual k = errors.residual l)
    (zero : errors.polynomial = 0) : errors.Valid := by
  have allDraws (v : ProtectionVector plan n) : errors.combined v = 0 := by
    rw [← eval_polynomial, zero, map_zero]
  have native : errors.native = 0 := by
    simpa [combined] using allDraws (0, 0, 0)
  refine ⟨native, ?_, ?_⟩
  · have atAddress (q : Fin (plan.addressBits n) → F128) :
        ∑ k, Protocol.eq (plan.protectionPoint n q) (bits k) * errors.residual k = 0 := by
      simpa [combined, native] using allDraws (q, 1, 0)
    intro k
    cases plan with
    | loadOnly =>
      have h := atAddress 0
      have hConst : errors.residual = fun _ => errors.residual k := funext fun i => constant rfl i k
      rw [hConst] at h
      rw [← Finset.sum_mul] at h
      have weights (q : Fin n → F128) : ∑ l, Protocol.eq q (bits l) = 1 := by
        simpa only [EvalContext.mleAt, mul_one] using Exec.mleAt_one q
      rwa [weights, one_mul] at h
    | storeOnly | both =>
      have h : ∑ l, Protocol.eq (bits k : Fin n → F128) (bits l) * errors.residual l = 0 :=
        atAddress (bits k)
      simpa [eq_bits, ite_mul] using h
  · intro p
    simpa [combined, native, ite_mul] using allDraws (0, 0, fun i => if p = i then 1 else 0)

end FoldErrors

section Languages

variable {config : PortConfig} (claims : Comparisons config) (data : config.Oracle.Data)

/-- The discrepancies are computed from the same witness and all previously sent targets. -/
private def errorsOf : FoldErrors config.plan config.logK :=
  let router := claims.router
  let trace := config.trace data
  let tables := protectionColumnsOf trace config.protectedWords router.bitPoint router.cycle.point
  { native := nativeReadSum trace router.bitPoint router.cycle.point - router.ramRead
    residual := fun k => tables .native k + maskTable config.logK config.protectedWords k *
      tables .writes k
    ports := fun p => (router.comparisonAt data p).readSide (comparisonDraws claims p) -
      comparisonTargets claims p }

/-- Without any store records, only the constant native residual remains. -/
private theorem residual_constant (h : config.plan = .loadOnly) :
    ∀ k l, (errorsOf claims data).residual k = (errorsOf claims data).residual l := by
  have empty {plan : Occupancy} {n t : ℕ} {width : Family → ℕ}
      (trace : PortTrace plan n t width) (load : plan = .loadOnly) (j k : ℕ) :
      portIncrement trace.storeRecords j k = 0 := by
    subst plan
    exact no_writer trace j k
  intro k l
  simp only [errorsOf, protectionColumnsOf, empty (config.trace data) h, lift_zero, mul_zero,
    Finset.sum_const_zero]

/-- All comparison reports are present, so the pending claims and discrepancies suffice. -/
private theorem input_iff (v : ProtectionVector config.plan config.logK) :
    (claims, data) ∈ readFoldInputLanguage config ↔
      (ReadInput.mk claims v).Pending data ∧ (errorsOf claims data).Valid := by
  simp only [readFoldInputLanguage, comparisonLanguage, Set.mem_ofPred_eq, RouterClaims.NativeAndProtection,
    ReadInput.Pending, FoldErrors.Valid, errorsOf, sub_eq_zero, zero_check_iff, comparisonTargets,
    comparisonDraws, RouterClaims.comparisonAt, dite_eq_left (Fin.isLt _)]
  exact ⟨fun ⟨pending, ⟨hNative, hZero⟩, reports⟩ =>
    ⟨⟨pending, fun p => (reports p).1⟩, hNative, hZero, fun p => (reports p).2⟩,
    fun ⟨⟨pending, records⟩, hNative, hZero, reads⟩ =>
      ⟨pending, ⟨hNative, hZero⟩, fun p => ⟨records p, reads p⟩⟩⟩

/-- The output retains the pending claims and replaces the discrepancies by one equation. -/
private theorem output_iff (v : ProtectionVector config.plan config.logK) :
    (⟨claims, v⟩, data) ∈ readFoldOutputLanguage config ↔
      (ReadInput.mk claims v).Pending data ∧ (errorsOf claims data).combined v = 0 := by
  refine and_congr_right fun pending => ?_
  exact folded_claim (config.trace data) config.protectedWords (comparisonDraws claims)
    claims.router.bitPoint claims.router.cycle.point (ReadInput.mk claims v).draws pending.1.1
    claims.router.ramRead (comparisonTargets claims)

end Languages

/-- Proof of `ReadFoldDrawComplete`. -/
theorem readFoldDraw_complete : ReadFoldDrawComplete := by
  intro config oracle
  refine Choreo.PerfectlyComplete.completeness ?_ oracle
  rintro ⟨claims, data⟩ w hInput obs hObs
  simp only [Choreo.jointRun, readFoldDraw, Choreo.withInputOracles, Choreo.jointRunAux_challenge,
    Choreo.jointRunAux_finish, simulateQ_pure, Choreo.VerifierComp.eval_monadPure] at hObs
  obtain ⟨v, _, hEnd⟩ := OracleComp.mem_support_bind_peel _ _ hObs
  rw [LawfulMonad.pure_bind] at hEnd
  obtain rfl := OracleComp.eq_of_mem_support_pure _ hEnd
  obtain ⟨pending, valid⟩ := (input_iff claims data v).mp hInput
  exact ⟨rfl, (output_iff claims data v).mpr ⟨pending, FoldErrors.combined_zero valid v⟩⟩

/-- Proof of `ReadFoldDrawRoundByRoundSound`. -/
theorem readFoldDraw_round_by_round_sound : ReadFoldDrawRoundByRoundSound := by
  intro config
  refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _
    fun ⟨claims, data⟩ hFalse => ?_
  let errors := errorsOf claims data
  let flatten := FoldErrors.flatten config.plan config.logK
  let bad := fun x => MvPolynomial.eval x errors.polynomial = 0
  by_cases zero : errors.polynomial = 0
  · have valid := errors.valid_of_zero (residual_constant claims data) zero
    refine .oracleChallenge (fun _ => False) (fun _ => by simp) fun v =>
      .done fun _ hAccept => hFalse ?_
    have verified := (Choreo.oracleVerifier_validAcceptance_iff (readFoldDraw config)
      claims data ⟨v, ⟨⟩⟩ (readFoldOutputLanguage config)).mp hAccept
    exact (input_iff claims data v).mpr ⟨((output_iff claims data v).mp verified.2).1, valid⟩
  have bound : Pr{let v ← $ᵗ (ProtectionVector config.plan config.logK)}[bad (flatten v)] ≤
      fieldShare (protectionLoss config.plan config.logK) := by
    rw [SampleableType.prEvent_uniformSample_equiv flatten bad, fieldShare,
      ENNReal.coe_div (by simp : (Fintype.card F128 : ℝ≥0) ≠ 0),
      ENNReal.coe_natCast, ENNReal.coe_natCast]
    exact prEvent_eval_eq_zero_univ_le_div errors.polynomial zero errors.degree
  refine .oracleChallenge (fun v => bad (flatten v)) (fun _ => bound) fun v =>
    .done fun good hAccept => good ?_
  have verified := (Choreo.oracleVerifier_validAcceptance_iff (readFoldDraw config)
    claims data ⟨v, ⟨⟩⟩ (readFoldOutputLanguage config)).mp hAccept
  exact (errors.eval_polynomial v).trans ((output_iff claims data v).mp verified.2).2

/-- Proof of `ReadFoldDrawKnowledgeSound`. -/
theorem readFoldDraw_knowledge_sound : ReadFoldDrawKnowledgeSound := by
  exact fun config => Choreo.rbrKnowledgeSoundnessUsing_of_rbrSoundnessUsing
    (readFoldDraw_round_by_round_sound config)

/-- Proof of `ReadFoldDrawPathErrorLe`. -/
theorem readFoldDraw_path_error_le : ReadFoldDrawPathErrorLe := by
  intro n path
  exact (draw_error (α := ProtectionVector .loadOnly n) 1 path).le.trans_eq (by rw [Nat.cast_one])

/-- Proof of `ProtectionPhasePathErrorLe`. -/
theorem protectionPhase_path_error_le : ProtectionPhasePathErrorLe := by
  intro plan n path writer
  unfold protectionPhaseRoundError protectionLoss
  rw [writer, ite_eq_right (by decide : (1 : ℕ) ≠ 0), draw_error, Nat.cast_add, Nat.cast_ofNat]

/-- The optional address draw consumes exactly the returned coordinates, including at width zero. -/
private theorem coordinates_prefix {n : ℕ} {drawn unused : List F128} {point : Fin n → F128}
    (h : (protectionCoordinates n).runReplay drawn = .ok (point, unused)) :
    drawn = List.ofFn point ++ unused := by
  cases n with
  | zero => cases h; rfl
  | succ n =>
    rw [protectionCoordinates] at h
    obtain ⟨v, rest, hv, hEnd⟩ := runReplay_bind_ok h
    cases hEnd
    rw [draw_prefix hv, ofFn_getElem_eq_toList]

/-- Proof of `ProtectionPhaseReplayRefines`. -/
theorem protectionPhase_replay_refines : ProtectionPhaseReplayRefines := by
  intro config claims data drawn vector unused hReplay
  unfold protectionPhaseReplay at hReplay
  obtain ⟨address, rest, hAddress, hRest⟩ := runReplay_bind_ok hReplay
  obtain ⟨γ, tail, hCoeff, hTail⟩ := runReplay_bind_ok hRest
  obtain ⟨folds, last, hFolds, hEnd⟩ := runReplay_bind_ok hTail
  cases hEnd
  refine ⟨?_, fun _ h => (nomatch h), rfl⟩
  have hHead : rest = γ :: tail := by
    cases rest <;> simp [challenge, FS.runReplay, drawFits, maxChallengeBytes] at hCoeff
    obtain ⟨rfl, rfl⟩ := hCoeff
    rfl
  rw [coordinates_prefix hAddress, hHead, draw_prefix hFolds, List.append_assoc,
    List.cons_append, ← ofFn_getElem_eq_toList folds]

end BinaryJoltQed.Piop.Straddle
