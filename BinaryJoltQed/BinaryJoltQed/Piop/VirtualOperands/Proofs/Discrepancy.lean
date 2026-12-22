import BinaryJoltQed.Piop.VirtualOperands.Discrepancy
import BinaryJoltQed.Piop.VirtualOperands.Proofs.Registration

/-!
# A fresh coefficient per claim catches a false claim

When some claim's trace discrepancy is nonzero, at most $|F|^{n-1}$ of the $|F|^n$ coefficient
vectors hide it, for any prior value fixed before the draw. A false split of a correct endpoint
leaves a nonzero trace discrepancy, which a single fresh coefficient hides with at most one
value, and it makes the committed part false as well. The committed part is evaluated on its
own domain of committed views, ranks and columns.

## Main results

* `card_badChallenges_le`: the bound for one coefficient per claim.
* `card_fresh_le`: the bound for one fresh coefficient.
* `card_register_bad_le`: the bound for the registered gathers of one table.
* `false_split`: a false split of a correct endpoint.
-/

namespace BinaryJoltQed.Piop.VirtualOperands

open scoped BigOperators

variable {F : Type} [Field F] [Fintype F] [DecidableEq F]

/-- When some discrepancy is nonzero, at most $|F|^{n-1}$ coefficient vectors make the prior
value plus the combination vanish, whether or not the prior value is zero. -/
theorem card_badChallenges_le {n : ℕ} (prior : F) (d : Fin n → F) (h : ∃ i, d i ≠ 0) :
    (badChallenges prior d).card ≤ Fintype.card F ^ (n - 1) := by
  obtain ⟨i, hi⟩ := h
  let rest := Finset.univ.erase i
  calc
    _ ≤ (Finset.univ : Finset (↥rest → F)).card := by
      refine Finset.card_le_card_of_injOn (fun (x : Fin n → F) (j : ↥rest) => x j)
        (fun _ _ => Finset.mem_univ _) ?_
      intro x hx y hy hxy
      have agree (j) (hj : j ∈ rest) : x j = y j := congrFun hxy ⟨j, hj⟩
      funext j
      by_cases hji : j = i
      · subst j
        have total := add_left_cancel ((Finset.mem_filter.mp hx).2.trans
          (Finset.mem_filter.mp hy).2.symm)
        have tail : ∑ k ∈ rest, x k * d k = ∑ k ∈ rest, y k * d k :=
          Finset.sum_congr rfl fun k hk => by rw [agree k hk]
        rw [← Finset.add_sum_erase _ (fun k => x k * d k) (Finset.mem_univ i),
          ← Finset.add_sum_erase _ (fun k => y k * d k) (Finset.mem_univ i), tail] at total
        exact mul_right_cancel₀ hi (add_right_cancel total)
      · exact agree j (Finset.mem_erase.mpr ⟨hji, Finset.mem_univ _⟩)
    _ = _ := by
      rw [Finset.card_univ, Fintype.card_fun, Fintype.card_coe,
        Finset.card_erase_of_mem (Finset.mem_univ i), Finset.card_fin]

/-- A nonzero discrepancy under one fresh coefficient vanishes for at most one coefficient. -/
theorem card_fresh_le (prior e : F) (he : e ≠ 0) :
    (Finset.univ.filter fun lambda : F => prior + lambda * e = 0).card ≤ 1 := by
  refine Finset.card_le_one.mpr fun x hx y hy => ?_
  exact mul_right_cancel₀ he (add_left_cancel
    ((Finset.mem_filter.mp hx).2.trans (Finset.mem_filter.mp hy).2.symm))

/-- When one checked claim on a table is false, at most $|F|^{n-1}$ coefficient vectors make the
prior value plus the table's gather residual vanish. -/
theorem card_register_bad_le (T : RecordTable) (checked : Checked F T.logRecords) (logT : ℕ)
    (S : SourceId → Weight F) (prior : F)
    (hfalse : ∃ c ∈ checked.1, c.discrepancy T logT S ≠ 0) :
    (Finset.univ.filter fun lambdas : Fin checked.1.length → F =>
      prior + residual logT S ((register checked lambdas).1.map (T, ·)) = 0).card ≤
        Fintype.card F ^ (checked.1.length - 1) := by
  obtain ⟨c, hc, hd⟩ := hfalse
  obtain ⟨i, rfl⟩ := List.mem_iff_get.mp hc
  let d := fun j => (checked.1.get j).discrepancy T logT S
  refine le_trans (Finset.card_le_card ?_) (card_badChallenges_le prior d ⟨i, hd⟩)
  intro lambdas h
  refine Finset.mem_filter.mpr ⟨Finset.mem_univ _, ?_⟩
  change prior + (Registered.mk T checked lambdas).combination logT S = 0
  rw [← residual_register]
  exact (Finset.mem_filter.mp h).2

/-- A false split of a correct endpoint: the endpoint equals the true trace total plus the true
committed values, but the trace value is wrong. One fresh coefficient hides the trace
discrepancy for at most one value, and the committed claims are false in total. -/
theorem false_split (T : RecordTable) (logT : ℕ) (S : SourceId → Weight F) (C : Committed F)
    (c : MixedClaim F)
    (endpoint : c.value = c.traceSum T logT S + (c.committed.map (·.trueValue C)).sum)
    (split : c.traceValue ≠ c.traceSum T logT S) (prior : F) :
    (Finset.univ.filter fun lambda : F => prior + lambda * c.discrepancy T logT S = 0).card ≤ 1 ∧
      (c.committed.map fun claim => claim.trueValue C - claim.value).sum ≠ 0 := by
  refine ⟨card_fresh_le prior _ (sub_ne_zero.mpr split.symm), ?_⟩
  intro zero
  have totals : (c.committed.map (·.trueValue C)).sum = (c.committed.map (·.value)).sum := by
    have eq := congrArg (· + (c.committed.map (·.value)).sum) zero
    simpa only [← List.sum_map_add, sub_add_cancel, zero_add] using eq
  rw [MixedClaim.value, totals] at endpoint
  exact split (add_right_cancel endpoint)

end BinaryJoltQed.Piop.VirtualOperands
