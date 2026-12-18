import BinaryJoltQed.Piop.Keccak.Defs.Claim
import BinaryJoltQed.Piop.Keccak.Proofs.Permutation
import Mathlib.Algebra.MvPolynomial.CommRing
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Logic.Equiv.Fin.Basic
import ToMathlib.Algebra.MvPolynomial.SchwartzZippel

/-!
# Level states, word openings and the output claim

These statements connect the claims of the Keccak GKR to the round chain. Consecutive levels
differ by one layer, and a word opening reads a lane word. A chain of segments computes the
permutation, and a false chain fails its output claim at a random instance point.

## Main statements

* `levelStates_succ`, `levelStates_depth`: the levels of the round chain.
* `wordClaim_value`: the word tail turns 64 bits into their word.
* `chainHolds_permutation`, `chainHolds_of_rounds`: chains and the permutation.
* `chainHolds_outputClaim`, `instance_lift`, `instance_lift_segments`: chains and output claims.
* `output_opening_complete`, `output_opening_sound`: the lane batching of the output opening.
-/

namespace BinaryJoltQed.Piop.Keccak

open scoped ENNReal

section Probability

variable {A B : Type}

/-- Unnormalize a bound by the cardinality of the sampling space, including the empty case. -/
theorem uniformProb_le_iff {s : Finset A} {P : A → Prop} [DecidablePred P] {b : ℝ≥0∞} :
    uniformProb s P ≤ b ↔ ((s.filter P).card : ℝ≥0∞) ≤ b * s.card := by
  by_cases hs : s = ∅
  · simp [hs, uniformProb]
  unfold uniformProb
  convert ENNReal.div_le_iff (y := (s.card : ℝ≥0∞)) (by simp [hs]) (by simp)
    (x := ((s.filter P).card : ℝ≥0∞)) (z := b) using 2
  congr

/-- Enlarging the event can only increase its probability. -/
theorem uniformProb_mono {s : Finset A} {P Q : A → Prop} (h : ∀ x, P x → Q x) :
    uniformProb s P ≤ uniformProb s Q := by
  classical
  unfold uniformProb
  apply ENNReal.div_le_div_right
  exact Nat.cast_le.mpr (Finset.card_le_card (Finset.monotone_filter_right _ fun x _ => h x))

/-- Union bound for a finite family with a common error. -/
theorem uniformProb_exists {n : ℕ} (s : Finset A) (P : Fin n → A → Prop) {b : ℝ≥0∞}
    (h : ∀ i, uniformProb s (P i) ≤ b) :
    uniformProb s (fun x => ∃ i, P i x) ≤ (n : ℝ≥0∞) * b := by
  classical
  rw [uniformProb_le_iff, mul_assoc]
  have hu : s.filter (fun x => ∃ i, P i x) = Finset.univ.biUnion (fun i => s.filter (P i)) := by
    ext x
    simp [exists_and_left]
  rw [hu]
  refine (Nat.cast_le.mpr Finset.card_biUnion_le).trans ?_
  rw [Nat.cast_sum]
  simpa [nsmul_eq_mul] using Finset.sum_le_sum (s := Finset.univ)
    (fun i _ => uniformProb_le_iff.mp (h i))

/-- A bad prefix or, after any good prefix, a bad suffix costs the sum of their errors. -/
theorem uniformProb_prod {s : Finset A} {t : Finset B} {P : A × B → Prop}
    (Q : A → Prop) {a b : ℝ≥0∞} (hq : uniformProb s Q ≤ a)
    (h : ∀ x, ¬Q x → uniformProb t (fun y => P (x, y)) ≤ b) :
    uniformProb (s ×ˢ t) P ≤ a + b := by
  classical
  rw [uniformProb_le_iff, Finset.card_product, Nat.cast_mul, Finset.card_filter, Finset.sum_product,
    Nat.cast_sum]
  have hfiber (x : A) :
      ((∑ y ∈ t, if P (x, y) then 1 else 0 : ℕ) : ℝ≥0∞) ≤
        (if Q x then 1 else 0 : ℝ≥0∞) * t.card + b * t.card := by
    rw [← Finset.card_filter (fun y => P (x, y))]
    by_cases hx : Q x
    · rw [ite_eq_left hx, one_mul]
      exact (Nat.cast_le.mpr (Finset.card_filter_le _ _)).trans le_self_add
    · rw [ite_eq_right hx, zero_mul, zero_add]
      exact uniformProb_le_iff.mp (h x hx)
  refine (Finset.sum_le_sum (fun x _ => hfiber x)).trans ?_
  rw [Finset.sum_add_distrib, ← Finset.sum_mul, Finset.sum_const, nsmul_eq_mul, add_mul]
  have hq' := uniformProb_le_iff.mp hq
  rw [Finset.card_filter, Nat.cast_sum] at hq'
  simp only [Nat.cast_ite, Nat.cast_one, Nat.cast_zero] at hq'
  rw [← mul_assoc a, mul_left_comm (s.card : ℝ≥0∞)]
  exact add_le_add (mul_le_mul_left hq' _) le_rfl

/-- Resample a single coordinate in a uniform product by swapping it with a fresh draw. -/
theorem uniformProb_update {n : ℕ} {P : (Fin n → A) → Prop} (s : Finset A) (i : Fin n)
    {b : ℝ≥0∞} (h : ∀ x, uniformProb s (fun y => P (Function.update x i y)) ≤ b) :
    uniformProb (Fintype.piFinset fun _ => s) P ≤ b := by
  classical
  by_cases hs : s = ∅
  · have hemp : (Fintype.piFinset fun _ : Fin n => s) = ∅ := by
      refine Finset.eq_empty_iff_forall_notMem.mpr fun x hx => ?_
      simpa [hs] using Fintype.mem_piFinset.mp hx i
    simp [hemp, uniformProb]
  let d := Fintype.piFinset fun _ : Fin n => s
  let swap := fun p : (Fin n → A) × A => (Function.update p.1 i p.2, p.1 i)
  have hswap (p : (Fin n → A) × A) : swap (swap p) = p := by
    simp [swap]
  have hmem (p : (Fin n → A) × A) (hp : p ∈ d ×ˢ s) : swap p ∈ d ×ˢ s := by
    obtain ⟨hx, hy⟩ := Finset.mem_product.mp hp
    have hx' := Fintype.mem_piFinset.mp hx
    refine Finset.mem_product.mpr ⟨Fintype.mem_piFinset.mpr (fun j => ?_), hx' i⟩
    by_cases hj : j = i
    · simpa [swap, hj] using hy
    · simpa [swap, hj] using hx' j
  have heq : ((d.filter P) ×ˢ s).card =
      ((d ×ˢ s).filter (fun p => P (swap p).1)).card := by
    apply Finset.card_bij' (fun p _ => swap p) (fun p _ => swap p)
    · intro p hp
      obtain ⟨hx, hy⟩ := Finset.mem_product.mp hp
      obtain ⟨hx, hp'⟩ := Finset.mem_filter.mp hx
      exact Finset.mem_filter.mpr ⟨hmem p (Finset.mem_product.mpr ⟨hx, hy⟩), by rwa [hswap]⟩
    · intro p hp
      obtain ⟨hm, hp'⟩ := Finset.mem_filter.mp hp
      obtain ⟨hx, hy⟩ := Finset.mem_product.mp (hmem p hm)
      exact Finset.mem_product.mpr ⟨Finset.mem_filter.mpr ⟨hx, hp'⟩, hy⟩
    · exact fun p _ => hswap p
    · exact fun p _ => hswap p
  have hp : uniformProb (d ×ˢ s) (fun p => P (swap p).1) ≤ 0 + b :=
    uniformProb_prod (fun _ => False) (by simp [uniformProb]) (fun x _ => h x)
  rw [zero_add, uniformProb_le_iff, ← heq, Finset.card_product, Finset.card_product,
    Nat.cast_mul, Nat.cast_mul, ← mul_assoc] at hp
  rw [uniformProb_le_iff]
  exact (ENNReal.mul_le_mul_iff_left (by simp [hs]) (by simp)).mp hp

end Probability

variable {F : Type} [Field F]

/-- The segment count is nonzero because the positive depth divides 24. -/
theorem Shape.segments_pos (shape : Shape) : 0 < shape.segments :=
  Nat.div_pos (Nat.le_of_dvd (by decide) shape.depth_dvd) shape.depth_pos

/-- Padded segment indices include all real segments. -/
theorem Shape.segments_le (shape : Shape) : shape.segments ≤ 2 ^ shape.segLog :=
  Nat.le_pow_clog (by decide) _

/-- Equality weights split at the low-bit boundary. -/
theorem eqAt_append {n m : ℕ} (x : Fin n → F) (y : Fin m → F) {i : ℕ}
    (hi : i < 2 ^ n) (j : ℕ) :
    eqAt (Fin.append x y) (i + 2 ^ n * j) = eqAt x i * eqAt y j := by
  unfold eqAt
  rw [Nat.add_comm i, Fin.prod_univ_add]
  congr 1
  · refine Finset.prod_congr rfl fun k _ => ?_
    simp [Nat.testBit_two_pow_mul_add j hi, k.isLt]
  · refine Finset.prod_congr rfl fun k _ => ?_
    simp [Nat.testBit_two_pow_mul_add j hi]

/-- A layer point weights the pack and segment independently. -/
theorem eqAt_pack_segment {shape : Shape} (x : Fin shape.yVars → F) {i : ℕ}
    (hi : i < 2 ^ shape.packVars) (j : ℕ) :
    eqAt x (i + 2 ^ shape.packVars * j) = eqAt (packPoint x) i * eqAt (segmentPoint x) j := by
  have h : Fin.append (packPoint x) (segmentPoint x) = x := by
    funext k
    refine Fin.addCases ?_ ?_ k <;> simp [packPoint, segmentPoint]
  rw [← eqAt_append _ _ hi, h]

/-- An instance index splits into its in-pack offset and its pack number. -/
theorem eqAt_joinInstance {shape : Shape} (x : Fin 4 → F) (y : Fin shape.packVars → F) (i : ℕ) :
    eqAt (joinInstance (shape := shape) x y) i = eqAt x (i % 16) * eqAt y (i / 16) := by
  have split {n m : ℕ} (h : n = 4 + m) (p : Fin n → F) (z : Fin m → F)
      (hl : ∀ k : Fin 4, p ⟨k.val, by omega⟩ = x k)
      (hh : ∀ k : Fin m, p ⟨4 + k.val, by omega⟩ = z k) :
      eqAt p i = eqAt x (i % 16) * eqAt z (i / 16) := by
    subst n
    have hp : p = Fin.append x z := by
      funext k
      refine Fin.addCases ?_ ?_ k
      · intro k
        rw [Fin.append_left]
        exact hl k
      · intro k
        rw [Fin.append_right]
        exact hh k
    rw [hp, ← eqAt_append x z (show i % 16 < 2 ^ 4 from Nat.mod_lt _ (by decide)),
      show 2 ^ 4 = 16 by decide, Nat.mod_add_div]
  refine split (show shape.nLog = 4 + shape.packVars by
    unfold Shape.packVars; have := shape.pack_le; omega) _ y ?_ ?_
  · intro k
    simp [joinInstance, k.isLt]
  · intro k
    simp [joinInstance]

/-- Concatenating two in-range indices fits the combined bit width. -/
theorem packed_index_lt {n m i j : ℕ} (hi : i < 2 ^ n) (hj : j < 2 ^ m) :
    i + 2 ^ n * j < 2 ^ (n + m) := by
  rw [pow_add]
  refine (Nat.add_lt_add_right hi _).trans_le ?_
  rw [Nat.add_comm, ← Nat.mul_succ]
  exact Nat.mul_le_mul_left _ hj

/-- The high part of every real instance index is a pack index. -/
theorem Shape.packIndex_lt (shape : Shape) (i : Fin (2 ^ shape.nLog)) :
    i.val / 16 < 2 ^ shape.packVars := by
  rw [Nat.div_lt_iff_lt_mul (by decide), show 16 = 2 ^ 4 by decide, ← pow_add,
    Shape.packVars, Nat.sub_add_cancel shape.pack_le]
  exact i.isLt

/-- Sum a flattened array with its low index innermost. -/
theorem sum_split (n m : ℕ) (f : ℕ → F) :
    ∑ i : Fin (2 ^ (n + m)), f i.val =
      ∑ j : Fin (2 ^ m), ∑ i : Fin (2 ^ n), f (i.val + 2 ^ n * j.val) := by
  let e : Fin (2 ^ m) × Fin (2 ^ n) ≃ Fin (2 ^ (n + m)) :=
    finProdFinEquiv.trans (finCongr (by rw [pow_add, Nat.mul_comm]))
  rw [← e.sum_comp, Fintype.sum_prod_type]
  rfl

/-- Split position sums into the 25 lanes and their 64 bits. -/
theorem sum_position (f : Fin 1600 → F) :
    ∑ j, f j = ∑ l, ∑ z, f (position l z) := by
  let e : Fin 25 × Fin 64 ≃ Fin 1600 := finProdFinEquiv
  rw [← e.sum_comp, Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun l _ => Finset.sum_congr rfl fun z _ => congrArg f ?_
  exact Fin.ext (Nat.add_comm _ _)

/-- A zero-padded sum reads just its live prefix. -/
theorem sum_pad {m n : ℕ} (h : m ≤ n) (f : Fin m → F) :
    (∑ i : Fin n, if hi : i.val < m then f ⟨i.val, hi⟩ else 0) = ∑ i, f i := by
  symm
  refine Fintype.sum_of_injective (Fin.castLE h) (Fin.castLE_injective h) _ _ ?_ ?_
  · intro i hi
    exact dite_eq_right fun hh => hi ⟨⟨i.val, hh⟩, rfl⟩
  · intro i
    simp [i.isLt]

/-- Boolean point indexed by the low bits of a natural number. -/
def bitPoint (F : Type) [Field F] (n i : ℕ) : Fin n → F :=
  fun k => if i.testBit k.val then 1 else 0

/-- The equality basis recovers each table entry at its Boolean point. -/
theorem eqAt_bitPoint {n i j : ℕ} (hi : i < 2 ^ n) (hj : j < 2 ^ n) :
    eqAt (bitPoint F n i) j = if i = j then 1 else 0 := by
  unfold eqAt bitPoint
  split
  · subst j
    exact Finset.prod_eq_one fun k _ => by split <;> simp_all
  · rename_i hne
    have diff : ∃ k : Fin n, i.testBit k.val ≠ j.testBit k.val := by
      by_contra! h
      apply hne
      apply Nat.eq_of_testBit_eq
      intro k
      by_cases hk : k < n
      · exact h ⟨k, hk⟩
      · have le := Nat.pow_le_pow_right (by decide : 0 < 2) (le_of_not_gt hk)
        rw [Nat.testBit_lt_two_pow (hi.trans_le le), Nat.testBit_lt_two_pow (hj.trans_le le)]
    obtain ⟨k, hk⟩ := diff
    apply Finset.prod_eq_zero (Finset.mem_univ k)
    cases h : i.testBit k.val <;> cases h' : j.testBit k.val <;> simp_all

open MvPolynomial in
/-- Different tables, possibly padded, collide only at zeros of their multilinear difference. -/
theorem eqAt_collision [Fintype F] [DecidableEq F] {n m : ℕ} (hm : m ≤ 2 ^ n)
    (a b : Fin m → F) (hne : a ≠ b) :
    uniformProb Finset.univ (fun x : Fin n → F =>
      (∑ i, eqAt x i.val * a i) = ∑ i, eqAt x i.val * b i) ≤
        (n : ℝ≥0∞) / (Fintype.card F : ℝ≥0∞) := by
  classical
  let basis (i : Fin m) (k : Fin n) : MvPolynomial (Fin n) F :=
    if i.val.testBit k.val then X k else 1 - X k
  let p := ∑ i : Fin m, (∏ k, basis i k) * C (a i - b i)
  have heval (x : Fin n → F) : eval x p = 0 ↔
      (∑ i, eqAt x i.val * a i) = ∑ i, eqAt x i.val * b i := by
    simp only [p, map_sum, map_mul, map_prod, basis, apply_ite (eval x), eval_X,
      map_sub, map_one, eval_C, mul_sub, Finset.sum_sub_distrib, sub_eq_zero, eqAt]
  have hp : p ≠ 0 := by
    intro h
    apply hne
    funext i
    have he := (heval (bitPoint F n i)).mp (by rw [h, map_zero])
    have hbit (j : Fin m) : eqAt (bitPoint F n i) j.val = if i = j then 1 else 0 := by
      simp only [eqAt_bitPoint (i.isLt.trans_le hm) (j.isLt.trans_le hm), Fin.val_inj]
    simpa [hbit] using he
  have hd : p.totalDegree ≤ n := by
    refine totalDegree_finsetSum_le fun i _ => (totalDegree_mul _ _).trans ?_
    rw [totalDegree_C, Nat.add_zero]
    refine (totalDegree_finsetProd _ _).trans ?_
    calc
      _ ≤ ∑ _k : Fin n, 1 := by
        refine Finset.sum_le_sum fun k _ => ?_
        unfold basis
        split
        · simp
        · exact (totalDegree_sub _ _).trans (by simp)
      _ = n := by simp
  unfold uniformProb
  refine ENNReal.div_le_div_of_mul_le Fintype.card_pos ?_
  have count := schwartz_zippel_counting p hp (fun _ => Finset.univ) n
    (Fintype.card F) hd (fun _ => le_rfl)
  simp only [Fintype.piFinset_univ, Finset.card_univ, Finset.prod_const,
    Fintype.card_fun, heval] at count ⊢
  convert count using 1
  congr

/-- One layer at backward step `step` takes level `step + 1` to level `step`
(`crates/binary-jolt-keccak-gkr/src/verify.rs::layer_prologue`). -/
theorem levelStates_succ (shape : Shape) (start : States) {step : ℕ} (hstep : step < shape.depth) :
    layerStates shape step (levelStates shape start (step + 1)) = levelStates shape start step := by
  funext inst seg
  by_cases hs : seg < shape.segments
  · have hindex : shape.roundIndex seg step =
        shape.depth * seg + (shape.depth - (step + 1)) := by
      rw [Shape.roundIndex, Nat.mul_succ]
      omega
    simp only [layerStates, levelStates, hs, ite_true, hindex]
    conv => rhs; rw [show shape.depth - step = shape.depth - (step + 1) + 1 by omega,
      ← rounds_add]
    simp [rounds, materialize_eq]
  · simp only [layerStates, levelStates, hs, ite_false]
    funext j
    simp [roundCore, chi, linear, thetaEffect, parity, cell]

/-- Level `depth` of a real segment is the segment start
(`crates/binary-jolt-keccak-gkr/src/verify.rs::VerificationClaim::verify_tail_inner`). -/
theorem levelStates_depth (shape : Shape) (start : States) {inst seg : ℕ}
    (hseg : seg < shape.segments) :
    levelStates shape start shape.depth inst seg = start inst seg := by
  simp [levelStates, hseg, rounds]

/-- The word tail weighs bit `z` by `ξ ^ z / wordScale ξ` when no factor $1 + \xi^{2^k}$
vanishes. A word opening therefore reads the packed word
(`crates/binary-jolt-keccak-gkr/src/claims.rs::word_claim`). -/
theorem wordClaim_value (ξ : F) (hdefined : ∀ k : Fin 6, 1 + ξ ^ 2 ^ k.val ≠ 0) (z : Fin 64) :
    eqAt (wordTail ξ) z.val = (wordScale ξ)⁻¹ * ξ ^ z.val := by
  have digits : (∑ k : Fin 6, if z.val.testBit k.val then 2 ^ k.val else 0) = z.val := by
    simp only [Fin.sum_univ_succ, Fin.val_zero, Fin.val_succ, Finset.univ_eq_empty,
      Finset.sum_empty]
    revert z
    decide
  have factor (k : Fin 6) :
      (if z.val.testBit k.val then wordTail ξ k else 1 - wordTail ξ k) =
        (1 + ξ ^ 2 ^ k.val)⁻¹ * ξ ^ (if z.val.testBit k.val then 2 ^ k.val else 0 : ℕ) := by
    unfold wordTail
    split
    · rw [div_eq_mul_inv, mul_comm]
    · rw [pow_zero, mul_one, ← one_div, sub_eq_iff_eq_add, ← add_div, div_self (hdefined k)]
  simp only [eqAt, factor, Finset.prod_mul_distrib, Finset.prod_inv_distrib,
    Finset.prod_pow_eq_pow_sum, digits, wordScale]

/-- A segment following the first `depth * m` rounds extends the prefix by one segment. -/
private theorem segment_end (shape : Shape) (start : States) (inst m : ℕ)
    (hm : m < shape.segments)
    (hs : start inst m = rounds 0 (shape.depth * m) (start inst 0)) :
    levelStates shape start 0 inst m = rounds 0 (shape.depth * (m + 1)) (start inst 0) := by
  simp only [levelStates, hm, ite_true, Nat.sub_zero, hs, Nat.mul_succ]
  simpa only [Nat.zero_add] using rounds_add 0 (shape.depth * m) shape.depth (start inst 0)

/-- The last segment ends after all 24 rounds. -/
private theorem last_round_count (shape : Shape) :
    shape.depth * (shape.segments - 1 + 1) = 24 := by
  rw [Nat.sub_add_cancel shape.segments_pos]
  exact Nat.mul_div_cancel' shape.depth_dvd

/-- A chain from the bits of an array of lanes ends at the bits of
`VCVio.Algorithms.Keccak.f1600`. Missing lanes read as zero and extra lanes are ignored
(`crates/binary-jolt-keccak-gkr/src/round_state.rs::forward`). -/
theorem chainHolds_permutation (shape : Shape) {start : States} {outputs : ℕ → BitState}
    (hchain : ChainHolds shape start outputs) {inst : ℕ} (hinst : inst < 2 ^ shape.nLog)
    (lanes : Array UInt64) (hstart : start inst 0 = ofLanes lanes) :
    outputs inst = ofLanes (VCVio.Algorithms.Keccak.f1600 lanes) := by
  obtain ⟨links, last⟩ := hchain inst hinst
  have prefix_eq (m : ℕ) (hm : m < shape.segments) :
      start inst m = rounds 0 (shape.depth * m) (start inst 0) := by
    induction m with
    | zero => simp [rounds]
    | succ m ih =>
      rw [← links m hm]
      exact segment_end shape start inst m (by omega) (ih (by omega))
  have hl : shape.segments - 1 < shape.segments := Nat.sub_lt shape.segments_pos one_pos
  rw [← last, segment_end shape start inst _ hl (prefix_eq _ hl), last_round_count, hstart,
    rounds_ofLanes]

/-- Segment starts and outputs computed by running the rounds from the input form a chain
(`crates/binary-jolt-keccak-gkr/src/round_state.rs::forward`). -/
theorem chainHolds_of_rounds (shape : Shape) {start : States} {outputs : ℕ → BitState}
    (hstart : ∀ inst < 2 ^ shape.nLog, ∀ m < shape.segments,
      start inst m = rounds 0 (shape.depth * m) (start inst 0))
    (houtputs : ∀ inst < 2 ^ shape.nLog, outputs inst = rounds 0 24 (start inst 0)) :
    ChainHolds shape start outputs := by
  intro inst hi
  constructor
  · intro m hm
    have hm' : m < shape.segments := by omega
    exact (segment_end shape start inst m hm' (hstart inst hi m hm')).trans
      (hstart inst hi _ hm).symm
  · have hl : shape.segments - 1 < shape.segments := Nat.sub_lt shape.segments_pos one_pos
    rw [segment_end shape start inst _ hl (hstart inst hi _ hl), last_round_count, houtputs inst hi]

/-- On a chain, the output claim with the true output lanes holds at every instance point
(`crates/binary-jolt-keccak-gkr/src/lib.rs::OutputClaim`). -/
theorem chainHolds_outputClaim (params : Params F) (shape : Shape) {start : States}
    {outputs : ℕ → BitState} (hchain : ChainHolds shape start outputs)
    (point : Fin shape.nLog → F) :
    OutputClaim.Holds params ⟨point, laneValue params.wordBasis point outputs⟩ start outputs := by
  have congr_lanes {a b : ℕ → BitState} (h : ∀ i < 2 ^ shape.nLog, a i = b i) (l : Fin 25) :
      laneValue params.wordBasis point a l = laneValue params.wordBasis point b l := by
    exact Finset.sum_congr rfl fun i _ => by rw [h i i.isLt]
  exact ⟨⟨fun m hm => congr_lanes (fun i hi => (hchain i hi).1 m hm),
    congr_lanes (fun i hi => (hchain i hi).2)⟩, fun _ => rfl⟩

/-- Failure at any instance separates two packed lane tables, so matching every lane
at one point implies a collision of a fixed pair of multilinear extensions. -/
private theorem lane_collision [Fintype F] [DecidableEq F] (params : Params F)
    (hwords : params.WordsInjective) {n : ℕ} {a b : ℕ → BitState} {i : ℕ}
    (hi : i < 2 ^ n) (hne : a i ≠ b i) :
    uniformProb Finset.univ (fun x : Fin n → F => ∀ l,
      laneValue params.wordBasis x a l = laneValue params.wordBasis x b l) ≤
      (n : ℝ≥0∞) / (Fintype.card F : ℝ≥0∞) := by
  have bad_lane : ∃ l, word params.wordBasis (a i) l ≠ word params.wordBasis (b i) l := by
    by_contra! h
    apply hne
    funext j
    let l : Fin 25 := ⟨j.val / 64, by omega⟩
    let z : Fin 64 := ⟨j.val % 64, by omega⟩
    have hj : position l z = j := Fin.ext (by simp [l, z, position, Nat.div_add_mod])
    have bits := hwords (fun t => a i (position l t)) (fun t => b i (position l t)) (h l)
    simpa only [hj] using congrFun bits z
  obtain ⟨l, hl⟩ := bad_lane
  let table (s : ℕ → BitState) (j : Fin (2 ^ n)) := word params.wordBasis (s j) l
  have ne : table a ≠ table b := fun h => hl (congrFun h ⟨i, hi⟩)
  exact (uniformProb_mono (fun x h => h l)).trans
    (eqAt_collision (n := n) le_rfl (table a) (table b) ne)

/-- Broken segment links fail the segment part of the output claim at a uniform instance point,
except with probability `nLog / |F|`. No output table enters. Distinct words must have distinct
packed values (`crates/binary-jolt-keccak-gkr/src/verify.rs::verify`). -/
theorem instance_lift_segments [Fintype F] [DecidableEq F] (params : Params F)
    (hwords : params.WordsInjective) (shape : Shape) {start : States}
    (hchain : ¬ SegmentChainHolds shape start) (lanes : (Fin shape.nLog → F) → Fin 25 → F) :
    uniformProb (Finset.univ : Finset (Fin shape.nLog → F))
        (fun point => OutputClaim.SegmentsHold params ⟨point, lanes point⟩ start) ≤
      (shape.nLog : ℝ≥0∞) / (Fintype.card F : ℝ≥0∞) := by
  unfold SegmentChainHolds at hchain
  push Not at hchain
  obtain ⟨i, hi, m, hm, hne⟩ := hchain
  refine le_trans ?_ (lane_collision params hwords (a := fun j => levelStates shape start 0 j m)
    (b := fun j => start j (m + 1)) hi hne)
  exact uniformProb_mono fun _ h => h.1 m hm

/-- A false chain fails its output claim at a uniform instance point, except with probability
`nLog / |F|`. The claimed lanes may depend on the point. Distinct words must have distinct
packed values (`crates/binary-jolt-keccak-gkr/src/verify.rs::verify`). -/
theorem instance_lift [Fintype F] [DecidableEq F] (params : Params F)
    (hwords : params.WordsInjective) (shape : Shape) {start : States} {outputs : ℕ → BitState}
    (hchain : ¬ ChainHolds shape start outputs) (lanes : (Fin shape.nLog → F) → Fin 25 → F) :
    uniformProb (Finset.univ : Finset (Fin shape.nLog → F))
        (fun point => OutputClaim.Holds params ⟨point, lanes point⟩ start outputs) ≤
      (shape.nLog : ℝ≥0∞) / (Fintype.card F : ℝ≥0∞) := by
  by_cases links : SegmentChainHolds shape start
  · have bad : ∃ i < 2 ^ shape.nLog,
        levelStates shape start 0 i (shape.segments - 1) ≠ outputs i := by
      by_contra! h
      exact hchain fun i hi => ⟨links i hi, h i hi⟩
    obtain ⟨i, hi, hne⟩ := bad
    refine le_trans ?_ (lane_collision params hwords
      (a := fun j => levelStates shape start 0 j (shape.segments - 1)) (b := outputs) hi hne)
    exact uniformProb_mono fun _ h l => (h.1.2 l).trans (h.2 l).symm
  · exact (uniformProb_mono fun _ h => h.1).trans (instance_lift_segments params hwords shape links lanes)

/-- Decoding a flattened output address recovers the instance, lane and bit.
The seven spare lane addresses read zero. -/
private theorem output_index {n : ℕ} (outputs : ℕ → BitState)
    (i : Fin (2 ^ n)) (l : Fin 32) (z : Fin 64) :
    outputTable n outputs (i.val + 2 ^ n * l.val + 2 ^ (n + 5) * z.val) =
      if h : l.val < 25 then outputs i (position ⟨l.val, h⟩ z) else 0 := by
  have hlow := packed_index_lt (m := 5) i.isLt l.isLt
  unfold outputTable
  simp only [Nat.add_mul_div_left _ _ (show 0 < 2 ^ (n + 5) by positivity),
    Nat.div_eq_of_lt hlow, zero_add]
  simp only [pow_add, Nat.mul_assoc, Nat.add_assoc, ← Nat.mul_add]
  simp only [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt i.isLt,
    Nat.add_mul_div_left _ _ (show 0 < 2 ^ n by positivity), Nat.div_eq_of_lt i.isLt, zero_add,
    show 2 ^ 5 = 32 by decide, Nat.mod_eq_of_lt l.isLt, z.isLt, and_true]

/-- Cancelling the common word scale leaves exactly the lane-batched output identity. -/
private theorem output_word_iff (params : Params F) (htail : params.WordTailDefined)
    {n : ℕ} (p : Fin n → F) (x : Fin 5 → F) (w : F) (outputs : ℕ → BitState) :
    (wordClaim params.wordBasis (Fin.append p x) w).Holds (outputTable n outputs) ↔
      w = ∑ l : Fin 25, eqAt x l.val * laneValue params.wordBasis p outputs l := by
  have hn : wordScale params.wordBasis ≠ 0 := Finset.prod_ne_zero_iff.mpr fun k _ => htail k
  simp only [Opening.Holds, wordClaim]
  let f (b : ℕ) := eqAt (Fin.append (Fin.append p x) (wordTail params.wordBasis)) b *
    bitValue (outputTable n outputs b)
  rw [sum_split (n + 5) 6 f]
  have expand (z : Fin 64) :
      (∑ b : Fin (2 ^ (n + 5)), f (b.val + 2 ^ (n + 5) * z.val)) =
      (wordScale params.wordBasis)⁻¹ * ∑ l : Fin 25, eqAt x l.val *
        ∑ i : Fin (2 ^ n), eqAt p i.val *
          (params.wordBasis ^ z.val * bitValue (outputs i (position l z))) := by
    rw [sum_split n 5 (fun b => f (b + 2 ^ (n + 5) * z.val)),
      Finset.mul_sum, ← sum_pad (show 25 ≤ 32 by decide)]
    unfold f
    refine Finset.sum_congr rfl fun l _ => ?_
    by_cases hl : l.val < 25
    · rw [dite_eq_left hl, Finset.mul_sum, Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => ?_
      have hlow := packed_index_lt (m := 5) i.isLt l.isLt
      rw [output_index, dite_eq_left hl, eqAt_append _ _ hlow, eqAt_append _ _ i.isLt,
        wordClaim_value _ htail]
      ac_rfl
    · simp [output_index, hl, bitValue, show (0 : ZMod 2) ≠ 1 by decide]
  simp only [expand, ← Finset.mul_sum, mul_right_inj' (inv_ne_zero hn)]
  unfold laneValue word
  simp only [Finset.mul_sum]
  rw [Finset.sum_comm]
  refine iff_of_eq <| congrArg (w = ·) (Finset.sum_congr rfl fun l _ => ?_)
  rw [Finset.sum_comm]
  rfl

/-- The output opening that the reduction returns holds on the output table at every lane point
when the output table matches the claimed lanes. The word tail must be defined
(`crates/binary-jolt-keccak-gkr/src/claims.rs::output_claim`). -/
theorem output_opening_complete (params : Params F) (htail : params.WordTailDefined)
    {shape : Shape} (output : OutputClaim shape F) (outputs : ℕ → BitState)
    (hmatch : output.OutputsMatch params outputs) (lanePoint : Fin 5 → F) :
    (wordClaim params.wordBasis (Fin.append output.point lanePoint)
        (∑ lane : Fin 25, eqAt lanePoint lane.val * output.lanes lane)).Holds
      (outputTable shape.nLog outputs) := by
  rw [output_word_iff params htail]
  exact Finset.sum_congr rfl fun l _ => by rw [hmatch l]

/-- Lane batching of the output opening. If the output table does not match the claimed lanes,
the output opening holds on it for at most a `5 / |F|` fraction of lane points. The word tail
must be defined (`crates/binary-jolt-keccak-gkr/src/claims.rs::output_claim`). -/
theorem output_opening_sound [Fintype F] [DecidableEq F] (params : Params F)
    (htail : params.WordTailDefined) {shape : Shape} (output : OutputClaim shape F)
    (outputs : ℕ → BitState) (hfalse : ¬ output.OutputsMatch params outputs) :
    uniformProb (Finset.univ : Finset (Fin 5 → F))
        (fun lanePoint => (wordClaim params.wordBasis (Fin.append output.point lanePoint)
          (∑ lane : Fin 25, eqAt lanePoint lane.val * output.lanes lane)).Holds
            (outputTable shape.nLog outputs)) ≤
      5 / (Fintype.card F : ℝ≥0∞) := by
  have ne : output.lanes ≠ laneValue params.wordBasis output.point outputs :=
    fun h => hfalse fun l => congrFun h.symm l
  have bound := eqAt_collision (n := 5) (by decide : 25 ≤ 2 ^ 5) _ _ ne
  refine le_trans (uniformProb_mono fun x h => (output_word_iff params htail _ _ _ _).mp h) ?_
  simpa using bound

end BinaryJoltQed.Piop.Keccak
