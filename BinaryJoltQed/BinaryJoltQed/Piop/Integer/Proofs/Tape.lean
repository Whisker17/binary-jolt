import BinaryJoltQed.Piop.Integer.Defs.PrimePlan
import Mathlib.Algebra.Order.BigOperators.Expect

/-!
# Uniform draws after a fixed prefix

After any fixed prefix of the sampler tape, the next draw is uniform. Rejection sampling on its
low bits either returns a uniform value in range or retries.
-/

namespace BinaryJoltQed.Piop.Integer.Risk

open Finset
open scoped BigOperators

/-- Fill the suffix starting at position `j` with fresh independent draws. -/
noncomputable def avg (d : RawDraws) (j : ℕ) (f : RawDraws → ℝ) : ℝ :=
  𝔼 r : RawDraws, f fun i => if i.val < j then d i else r i

/-- A pointwise bound holds after conditioning on any prefix. -/
theorem avg_le {d : RawDraws} {j : ℕ} {f : RawDraws → ℝ} {c : ℝ}
    (h : ∀ r, f r ≤ c) : avg d j f ≤ c :=
  Finset.expect_le univ_nonempty fun _ _ => h _

/-- Exchanging a fresh value with one entry of a uniform table preserves the joint law. -/
private theorem refresh {ι α : Type} [Fintype ι] [DecidableEq ι] [Fintype α] [Nonempty α]
    (i : ι) (f : (ι → α) → ℝ) :
    (𝔼 r, f r) = 𝔼 a, 𝔼 r, f (Function.update r i a) := by
  let swap := fun p : α × (ι → α) => (p.2 i, Function.update p.2 i p.1)
  have inv : Function.Involutive swap := by
    intro p
    simp [swap]
  have h := Fintype.expect_equiv inv.toPerm
    (fun p => f (Function.update p.2 i p.1)) (fun p => f p.2) (fun _ => rfl)
  rw [← univ_product_univ, expect_product, expect_product] at h
  dsimp only at h
  rw [expect_const univ_nonempty] at h
  exact h.symm

/-- Condition on the next entry, keeping its value in the new prefix. -/
theorem avg_next (d : RawDraws) (j : ℕ) (hj : j < rawDrawCap) (f : RawDraws → ℝ) :
    avg d j f = 𝔼 a, avg (Function.update d ⟨j,hj⟩ a) (j+1) f := by
  unfold avg
  rw [refresh ⟨j,hj⟩]
  refine expect_congr rfl fun a _ => expect_congr rfl fun r _ => congrArg f ?_
  funext i
  by_cases he : i = ⟨j,hj⟩
  · rw [he]
    simp only [lt_self_iff_false, ite_false, Nat.lt_succ_self, ite_true, Function.update_self]
  · have : i.val ≠ j := fun h => he (Fin.ext h)
    simp only [Function.update_of_ne he, show i.val < j+1 ↔ i.val < j by omega]

/-- The next conditioned average can use the known value of the current draw. -/
theorem avg_read (d : RawDraws) (j : ℕ) (hj : j < rawDrawCap)
    (f : Fin (2^128) → RawDraws → ℝ) :
    avg d j (fun r => f (r ⟨j,hj⟩) r) =
      𝔼 a, avg (Function.update d ⟨j,hj⟩ a) (j+1) (f a) := by
  rw [avg_next d j hj]
  refine expect_congr rfl fun a _ => expect_congr rfl fun r _ => ?_
  simp only [Nat.lt_succ_self, ite_true, Function.update_self]


/-- Average of a function of one uniform offset. -/
noncomputable def mean (n : ℕ) (f : ℕ → ℝ) : ℝ := (∑ v ∈ range n, f v) / n

/-- A whole number of periods gives exactly the same mean. -/
private theorem sum_periods (f : ℕ → ℝ) (n k : ℕ) :
    (∑ x ∈ range (k*n), f (x % n)) = k * ∑ x ∈ range n, f x := by
  induction k with
  | zero => simp
  | succ k ih =>
    rw [Nat.succ_mul, sum_range_add, ih, Nat.cast_succ, add_mul, one_mul]
    congr 1
    refine sum_congr rfl fun i hi => ?_
    rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt (mem_range.mp hi)]

/-- Rejection from low bits produces a mixture of the requested uniform law and a retry. -/
theorem low_bits (n : ℕ) (hn : 0 < n) (hu : n < 2^128) (f : ℕ → ℝ) (retry : ℝ) :
    let m := 2 ^ (n-1).size
    (𝔼 a : Fin (2^128), if a.val % m < n then f (a.val % m) else retry) =
      (n * mean n f + (m - (n : ℝ)) * retry) / m := by
  intro m
  have hm : n ≤ m := Nat.le_of_pred_lt (Nat.size_le.mp (le_refl (n-1).size))
  have hd : m ∣ 2^128 := pow_dvd_pow 2 (Nat.size_le.mpr (by omega))
  let g := fun v => if v < n then f v else retry
  have splitSum : (∑ v ∈ range m, g v) = n * mean n f + (m - (n : ℝ)) * retry := by
    rw [← sum_range_add_sum_Ico g hm]
    have hpos : (n : ℝ) ≠ 0 := by positivity
    rw [show (∑ v ∈ range n, g v) = ∑ v ∈ range n, f v from
      sum_congr rfl fun v hv => ite_eq_left (mem_range.mp hv),
      show (∑ v ∈ Ico n m, g v) = ∑ _v ∈ Ico n m, retry from
      sum_congr rfl fun v hv => ite_eq_right (not_lt.mpr (mem_Ico.mp hv).1),
      sum_const, nsmul_eq_mul, Nat.card_Ico, Nat.cast_sub hm, mean, mul_div_cancel₀ _ hpos]
  change (𝔼 a : Fin (2^128), g (a.val % m)) = _
  rw [Fintype.expect_eq_sum_div_card, Fintype.card_fin, Fin.sum_univ_eq_sum_range
    (fun a => g (a % m)), ← splitSum]
  obtain ⟨k,hk⟩ := hd
  have hk' : 0 < k := Nat.pos_of_ne_zero (by intro h; rw [h, mul_zero] at hk; contradiction)
  rw [hk, Nat.mul_comm m k, sum_periods, Nat.cast_mul, mul_div_mul_left _ _ (by positivity)]

/-- The acceptance probability in each range attempt is at least one half. -/
theorem low_bits_size {n : ℕ} (hn : 0 < n) :
    n ≤ 2^(n-1).size ∧ 2^(n-1).size ≤ 2*n := by
  have := Nat.size_le.mp (le_refl (n-1).size)
  constructor
  · omega
  cases h : (n-1).size with
  | zero => simp; omega
  | succ k =>
    have := Nat.lt_size.mp (show k < (n-1).size by omega)
    rw [pow_succ]
    omega

/-- Execute a continuation only on the successful branch of a sampler step. -/
theorem step_bind {α β : Type} (x : SamplerStep α) (f : α → SamplerStep β) (w : SamplerState) :
    (x >>= f).run.run w =
      match x.run.run w with
      | (.error e,w') => (.error e,w')
      | (.ok a,w') => (f a).run.run w' := by
  change (match x.run.run w with | (a,s) => (ExceptT.bindCont f a).run s) = _
  cases x.run.run w with | mk a s => cases a <;> rfl

/-- A debit with sufficient funds subtracts exactly its charge. -/
theorem step_debit (w : SamplerState) (c : ℕ) (hc : c ≤ w.workLeft) :
    (debitWork c).run.run w = (.ok (),⟨w.drawsUsed,w.workLeft-c⟩) := by
  unfold debitWork
  rw [step_bind]
  change ((if c ≤ w.workLeft then set _ else throw _ : SamplerStep Unit).run.run w) = _
  rw [ite_eq_left hc]
  rfl

/-- The first draw of a funded attempt either returns a value or starts the next attempt. -/
theorem attempt_step (work : SamplerWork) (n k : ℕ) (w : SamplerState)
    (hj : w.drawsUsed < rawDrawCap) (hc : work.rawDraw w.drawsUsed ≤ w.workLeft)
    (r : RawDraws) :
    ((sampleBelowWithin work r n (k+1)).run.run w) =
      let v := (r ⟨w.drawsUsed, hj⟩).val % 2^(n-1).size
      let w' : SamplerState := ⟨w.drawsUsed+1,w.workLeft-work.rawDraw w.drawsUsed⟩
      if v < n then (.ok v,w') else (sampleBelowWithin work r n k).run.run w' := by
  rw [sampleBelowWithin]
  have hread : (readRawDraw work r (n-1).size).run.run w =
      (.ok ((r ⟨w.drawsUsed,hj⟩).val % 2^(n-1).size),
       ⟨w.drawsUsed+1,w.workLeft-work.rawDraw w.drawsUsed⟩) := by
    unfold readRawDraw
    rw [step_bind]
    change ((if h : w.drawsUsed < rawDrawCap then _ else _ : SamplerStep ℕ).run.run w) = _
    rw [dite_eq_left hj, step_bind, step_debit _ _ hc]
    rfl
  rw [step_bind, hread]
  dsimp only
  split <;> rfl

/-- Fraction of bases passing a single strong test. -/
noncomputable def pass (n : ℕ) : ℝ :=
  mean (n-3) fun v => if StrongProbablePrime n (2+v) then 1 else 0

/-- The odd number selected by an offset in the sampling interval. -/
def cand (i : SamplingInterval) (v : ℕ) := i.low + 2*v + 1

/-- A composite requiring unusually many tests on average. -/
def Rare (n : ℕ) : Prop := ¬ HasSmallPrimeFactor n ∧ ¬ n.Prime ∧ 0.4 < pass n

end BinaryJoltQed.Piop.Integer.Risk
