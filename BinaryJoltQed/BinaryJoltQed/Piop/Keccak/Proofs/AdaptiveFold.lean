import BinaryJoltQed.Piop.Keccak.Defs.Rounds
import Mathlib.Algebra.Order.BigOperators.Group.Finset

/-!
# Adaptive folds of Keccak sum-check rounds

Each verifier step sees the earlier coordinates and one fresh coordinate. Swapping the fresh
coordinate with an independent sample lifts the one-round estimate to full transcripts.
-/

namespace BinaryJoltQed.Piop.Keccak

open scoped ENNReal

variable {F : Type} [Field F] {n : ℕ}

/-- Extending the revealed prefix installs just the new challenge. -/
private theorem prefix_succ (r : Fin n → F) (k : Fin n) :
    prefixOf r (k.val + 1) = Function.update (prefixOf r k.val) k (r k) := by
  funext i
  by_cases h : i = k
  · subst i
    simp [prefixOf]
  · simp only [Function.update_of_ne h, prefixOf, show i.val < k.val + 1 ↔ i.val < k.val by omega]

/-- Resampling a future coordinate preserves the revealed prefix. -/
private theorem prefix_update (r : Fin n → F) (k : Fin n) (x : F) {m : ℕ} (hm : m ≤ k.val) :
    prefixOf (Function.update r k x) m = prefixOf r m := by
  funext i
  unfold prefixOf
  split
  · rw [Function.update_of_ne (show i ≠ k by omega)]
  · rfl

variable (rel : ℕ → (Fin n → F) → F → Prop)
  (step : Fin n → (Fin n → F) → F → F → F) (start : F)

/-- Running value after the first `m` adaptive steps. -/
private def running (r : Fin n → F) (m : ℕ) : F :=
  ((List.finRange n).take m).foldl (fun v k => step k (prefixOf r k.val) (r k) v) start

/-- Taking one more index applies that index's verifier update. -/
private theorem running_succ (r : Fin n → F) (k : Fin n) :
    running step start r (k.val + 1) =
      step k (prefixOf r k.val) (r k) (running step start r k.val) := by
  have lt : k.val < (List.finRange n).length := by simp
  unfold running
  rw [List.take_succ_eq_append_getElem lt, List.foldl_append]
  simp

/-- A future draw cannot change the current running value. -/
private theorem running_update (r : Fin n → F) (k : Fin n) (x : F) {m : ℕ} (hm : m ≤ k.val) :
    running step start (Function.update r k x) m = running step start r m := by
  induction m with
  | zero => rfl
  | succ m ih =>
    let i : Fin n := ⟨m, by omega⟩
    rw [running_succ step start _ i, running_succ step start r i,
      prefix_update r k x (show i.val ≤ k.val by exact Nat.le_of_succ_le hm),
      Function.update_of_ne (show i ≠ k from Fin.ne_of_val_ne (show m ≠ k.val by omega)),
      ih (Nat.le_of_succ_le hm)]

/-- The final prefix relation is the relation on the full verifier fold. -/
private theorem running_last (r : Fin n → F) :
    rel n (prefixOf r n) (running step start r n) ↔
      rel n r (foldRounds (fun k => step k (prefixOf r k.val) (r k)) start) := by
  have full : prefixOf r n = r := by funext i; simp [prefixOf, i.isLt]
  have take : (List.finRange n).take n = List.finRange n :=
    List.take_of_length_le (by simp)
  simp only [full, running, foldRounds, take]

/-- An adaptive transition preserving the relation at each challenge preserves it at the end. -/
theorem fold_complete (h : rel 0 0 start)
    (hok : ∀ (k : Fin n) r v, rel k.val r v → ∀ x,
      rel (k.val + 1) (Function.update r k x) (step k r x v)) (r : Fin n → F) :
    rel n r (foldRounds (fun k => step k (prefixOf r k.val) (r k)) start) := by
  have valid (m : ℕ) (hm : m ≤ n) : rel m (prefixOf r m) (running step start r m) := by
    induction m with
    | zero =>
      have empty : prefixOf r 0 = 0 := by funext i; simp [prefixOf]
      rw [empty]
      exact h
    | succ m ih =>
      let k : Fin n := ⟨m, hm⟩
      rw [prefix_succ r k, running_succ step start r k]
      exact hok k _ _ (ih (Nat.le_of_succ_le hm)) _
  exact (running_last rel step start r).mp (valid n le_rfl)

variable [Fintype F] [DecidableEq F]

/-- Swapping a fresh sample with coordinate `k` is an involution on pairs. -/
private def swapDraw (k : Fin n) : ((Fin n → F) × F) ≃ ((Fin n → F) × F) where
  toFun z := (Function.update z.1 k z.2, z.1 k)
  invFun z := (Function.update z.1 k z.2, z.1 k)
  left_inv z := by simp [Function.update_idem]
  right_inv z := by simp [Function.update_idem]

omit [Field F] [DecidableEq F] in
/-- Count the bad transcripts after resampling one coordinate and averaging over its old value. -/
private theorem resample_count (k : Fin n) (bad : (Fin n → F) → Prop)
    [DecidablePred bad] (d : ℕ)
    (h : ∀ r, (Finset.univ.filter (fun x => bad (Function.update r k x))).card ≤ d) :
    (Finset.univ.filter bad).card * Fintype.card F ≤ d * Fintype.card (Fin n → F) := by
  let count (r : Fin n → F) (x : F) := if bad (Function.update r k x) then 1 else 0
  have swap : (∑ r, ∑ x, count r x) =
      ∑ r, ∑ _ : F, if bad r then 1 else 0 := by
    rw [← Fintype.sum_prod_type' count,
      ← Fintype.sum_prod_type' (fun r (_ : F) => if bad r then 1 else 0)]
    exact Fintype.sum_equiv (swapDraw k) _ _ (fun _ => rfl)
  have total : (∑ r, ∑ x, count r x) ≤ ∑ _ : Fin n → F, d := by
    apply Finset.sum_le_sum
    intro r _
    simpa only [Finset.card_filter, count] using h r
  rw [swap] at total
  simp only [Finset.sum_const, smul_eq_mul, Finset.card_univ] at total
  rw [← Finset.mul_sum, ← Finset.card_filter, mul_comm, mul_comm _ d] at total
  exact total

omit [DecidableEq F] in
open Classical in
/-- The one-round probability estimate bounds the number of successful fresh coordinates. -/
private theorem count_of_prob (event : F → Prop)
    (h : uniformProb Finset.univ event ≤ 3 / (Fintype.card F : ℝ≥0∞)) :
    (Finset.univ.filter event).card ≤ 3 := by
  have nz : (Fintype.card F : ℝ≥0∞) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  rw [uniformProb, Finset.card_univ, ENNReal.div_le_iff nz (ENNReal.natCast_ne_top _),
    ENNReal.div_mul_cancel nz (ENNReal.natCast_ne_top _)] at h
  exact_mod_cast h

/-- A false initial relation can become true only at a false-to-true step. Each step
uses an independent coordinate, so the error bounds add even for adaptive messages. -/
theorem fold_error (h : ¬ rel 0 0 start)
    (herr : ∀ (k : Fin n) r v, ¬ rel k.val r v →
      uniformProb Finset.univ (fun x => rel (k.val + 1) (Function.update r k x)
        (step k r x v)) ≤ 3 / (Fintype.card F : ℝ≥0∞)) :
    uniformProb (Finset.univ : Finset (Fin n → F))
      (fun r => rel n r (foldRounds (fun k => step k (prefixOf r k.val) (r k)) start)) ≤
      ((3 * n : ℕ) : ℝ≥0∞) / (Fintype.card F : ℝ≥0∞) := by
  classical
  let good (m : ℕ) (r : Fin n → F) := rel m (prefixOf r m) (running step start r m)
  let space := (Finset.univ : Finset (Fin n → F))
  have one (k : Fin n) :
      (space.filter (fun r => ¬ good k.val r ∧ good (k.val + 1) r)).card * Fintype.card F ≤
        3 * Fintype.card (Fin n → F) := by
    refine resample_count k (fun r => ¬ good k.val r ∧ good (k.val + 1) r) 3 ?_
    intro r
    by_cases prev : good k.val r
    · have never (x : F) : good k.val (Function.update r k x) := by
        unfold good
        rw [prefix_update r k x le_rfl, running_update step start r k x le_rfl]
        exact prev
      simp [never]
    · refine (Finset.card_le_card ?_).trans (count_of_prob _ (herr k _ _ prev))
      intro x hx
      have next := (Finset.mem_filter.mp hx).2.2
      unfold good at next
      rw [prefix_succ _ k, running_succ _ _ _ k, prefix_update r k x le_rfl,
        running_update step start r k x le_rfl, Function.update_self] at next
      exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, next⟩
  have count (m : ℕ) (hm : m ≤ n) :
      (space.filter (good m)).card * Fintype.card F ≤ (3 * m) * Fintype.card (Fin n → F) := by
    induction m with
    | zero =>
      have empty (r : Fin n → F) : prefixOf r 0 = 0 := by funext i; simp [prefixOf]
      simp [good, empty, running, h]
    | succ m ih =>
      let bad (r : Fin n → F) := ¬ good m r ∧ good (m + 1) r
      have cover : space.filter (good (m + 1)) ⊆ space.filter (good m) ∪ space.filter bad := by
        intro r hr
        obtain ⟨mem, now⟩ := Finset.mem_filter.mp hr
        by_cases prev : good m r
        · exact Finset.mem_union_left _ (Finset.mem_filter.mpr ⟨mem, prev⟩)
        · exact Finset.mem_union_right _ (Finset.mem_filter.mpr ⟨mem, prev, now⟩)
      have bound := (Finset.card_le_card cover).trans (Finset.card_union_le _ _)
      refine (Nat.mul_le_mul_right _ bound).trans ?_
      rw [Nat.add_mul, Nat.mul_succ, Nat.add_mul]
      exact Nat.add_le_add (ih (Nat.le_of_succ_le hm)) (one ⟨m, hm⟩)
  have last (r : Fin n → F) : rel n r (foldRounds
      (fun k => step k (prefixOf r k.val) (r k)) start) ↔ good n r :=
    (running_last rel step start r).symm
  simp only [uniformProb, last, Finset.card_univ]
  have nz (α : Type) [Fintype α] [Nonempty α] : (Fintype.card α : ℝ≥0∞) ≠ 0 :=
    Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  rw [ENNReal.div_le_iff' (nz _) (ENNReal.natCast_ne_top _), ← mul_div_assoc,
    ENNReal.le_div_iff_mul_le (Or.inl (nz _)) (Or.inl (ENNReal.natCast_ne_top _)), mul_comm
      (Fintype.card (Fin n → F) : ℝ≥0∞)]
  exact_mod_cast count n le_rfl

end BinaryJoltQed.Piop.Keccak
