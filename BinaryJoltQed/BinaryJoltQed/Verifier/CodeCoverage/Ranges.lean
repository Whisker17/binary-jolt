import BinaryJoltQed.Verifier.CodeCoverage

/-!
The mask of the sorted, merged word intervals is one at every word covered before
merging. Disjointness prevents cancellation in characteristic two.
-/

namespace BinaryJoltQed.Verifier

open Protocol (ProtectedWord)
open Protocol.Tables (protectedMask)

/-- A word in at least one half-open interval of the list. -/
private def Covered (k : ℕ) (rs : List (ℕ × ℕ)) : Prop :=
  ∃ r ∈ rs, r.1 ≤ k ∧ k < r.2

/-- A word is covered by the head interval or by the remaining intervals. -/
private theorem covered_cons (k : ℕ) (r : ℕ × ℕ) (rs : List (ℕ × ℕ)) :
    Covered k (r :: rs) ↔ r.1 ≤ k ∧ k < r.2 ∨ Covered k rs := by
  simp [Covered]

/-- The accumulator of `mergeRanges` lists disjoint intervals in descending order.
Sorted input ensures that extending its head preserves the start of the union. -/
private theorem merge_fold (k : ℕ) (rs acc : List (ℕ × ℕ))
    (sorted : rs.Pairwise (fun x y => x.1 ≤ y.1))
    (before : ∀ x ∈ acc, ∀ y ∈ rs, x.1 ≤ y.1)
    (disj : acc.Pairwise (fun x y => y.2 < x.1))
    (good : ∀ r ∈ acc, r.1 ≤ r.2) (valid : ∀ r ∈ rs, r.1 ≤ r.2)
    (hit : Covered k acc ∨ Covered k rs) :
    let out := rs.foldl (fun acc r => match acc with
      | c :: cs => if r.1 ≤ c.2 then (c.1, max c.2 r.2) :: cs else r :: acc
      | [] => [r]) acc
    out.Pairwise (fun x y => y.2 < x.1) ∧ (∀ r ∈ out, r.1 ≤ r.2) ∧ Covered k out := by
  induction rs generalizing acc with
  | nil => exact ⟨disj, good, hit.resolve_right (by simp [Covered])⟩
  | cons r rs ih =>
    rw [List.pairwise_cons] at sorted
    rw [covered_cons] at hit
    have hr := valid r (by simp)
    have hv : ∀ x ∈ rs, x.1 ≤ x.2 := fun x hx => valid x (by simp [hx])
    have tail : ∀ x ∈ acc, ∀ y ∈ rs, x.1 ≤ y.1 :=
      fun x hx y hy => before x hx y (by simp [hy])
    cases acc with
    | nil =>
      apply ih [r] sorted.2 _ (by simp) (by simpa using hr) hv
      · simpa [Covered] using hit
      · simpa using sorted.1
    | cons c cs =>
      have hc := good c (by simp)
      have hcr := before c (by simp) r (by simp)
      rw [List.pairwise_cons] at disj
      rw [covered_cons] at hit
      simp only [List.foldl_cons]
      split
      · apply ih ((c.1, max c.2 r.2) :: cs) sorted.2 _ (List.pairwise_cons.mpr ⟨disj.1, disj.2⟩) _ hv
        · rw [covered_cons]
          simp only
          rcases hit with (h | h) | h | h
          · exact Or.inl (Or.inl ⟨h.1, by omega⟩)
          · exact Or.inl (Or.inr h)
          · exact Or.inl (Or.inl ⟨by omega, by omega⟩)
          · exact Or.inr h
        · rintro x hx y hy
          rcases List.mem_cons.mp hx with rfl | hx
          · exact tail c (by simp) y hy
          · exact tail x (by simp [hx]) y hy
        · intro x hx
          rcases List.mem_cons.mp hx with rfl | hx
          · exact hc.trans (le_max_left _ _)
          · exact good x (by simp [hx])
      · apply ih _ sorted.2 _ _ _ hv
        · rw [covered_cons, covered_cons]
          tauto
        · intro x hx y hy
          rcases List.mem_cons.mp hx with rfl | hx
          · exact sorted.1 y hy
          · exact tail x hx y hy
        · refine List.pairwise_cons.mpr ⟨?_, List.pairwise_cons.mpr disj⟩
          intro x hx
          rcases List.mem_cons.mp hx with rfl | hx
          · omega
          · have := disj.1 x hx
            omega
        · simpa using And.intro hr good

open scoped Classical in
/-- On disjoint ascending intervals the sum of endpoint indicators equals the union
indicator. Each interval is ordered, including any empty intervals. -/
private theorem mask_indicator {n : ℕ} (k : Fin (2 ^ n)) (rs : List (ℕ × ℕ))
    (disj : rs.Pairwise (fun x y => x.2 < y.1)) (valid : ∀ r ∈ rs, r.1 ≤ r.2) :
    protectedMask (R := ZMod 2) rs k = if Covered k.val rs then 1 else 0 := by
  induction rs with
  | nil => simp [protectedMask, Covered]
  | cons r rs ih =>
    rw [List.pairwise_cons] at disj
    have hr := valid r (by simp)
    have ht := ih disj.2 (fun x hx => valid x (by simp [hx]))
    unfold protectedMask at ht ⊢
    simp only [List.map_cons, List.sum_cons, ht, covered_cons]
    by_cases h : k.val < r.2
    · have hn : ¬ Covered k.val rs := by
        rintro ⟨x, hx, hle, -⟩
        have := disj.1 x hx
        omega
      by_cases hl : k.val < r.1
      · simp [h, hl, hn, Nat.not_le.mpr hl, CharTwo.add_self_eq_zero]
      · simp [h, hl, hn, Nat.le_of_not_lt hl]
    · simp [h, show ¬ k.val < r.1 by omega]

/-- A word covered by a well-formed input interval has mask one after sorting and merging. -/
theorem protected_merge {n : ℕ} (k : Fin (2 ^ n)) (rs : List (ℕ × ℕ))
    (valid : ∀ r ∈ rs, r.1 ≤ r.2) (hit : ∃ r ∈ rs, r.1 ≤ k.val ∧ k.val < r.2) :
    ProtectedWord (mergeRanges (rs.mergeSort fun x y => decide (x.1 ≤ y.1))) k := by
  let le := fun x y : ℕ × ℕ => decide (x.1 ≤ y.1)
  have sorted : (rs.mergeSort le).Pairwise (fun x y => x.1 ≤ y.1) := by
    have h := List.pairwise_mergeSort (le := le)
      (by simp [le]; intros; omega) (by simp [le]; intros; omega) rs
    exact h.imp (fun hxy => of_decide_eq_true hxy)
  obtain ⟨hd, hv, hh⟩ := merge_fold k.val (rs.mergeSort le) [] sorted (by simp)
    (by simp) (by simp) (by simpa using valid) (Or.inr (by simpa [Covered] using hit))
  unfold ProtectedWord mergeRanges
  refine (mask_indicator k _ (List.pairwise_reverse.mpr hd) (by simpa using hv)).trans ?_
  exact ite_eq_left (by simpa [Covered] using hh)

end BinaryJoltQed.Verifier
