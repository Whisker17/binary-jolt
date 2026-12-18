import BinaryJoltQed.Spec.Proofs.PackingSpace

/-!
# Correctness of the sorted rectangle allocator

A successful allocation packs disjoint rectangles and returns their sizes in the original
segment order.
-/

namespace BinaryJoltQed.Spec.Packing

/-- The allocator returns exactly the requested exponents in input order. -/
def Correct (t used : ℕ) (segments : List ℕ) (result : ℕ × List Rect) :=
  result.2.map Rect.logCells = segments ∧ Packed t used (t + result.1) result.2

/-- Pair each rectangle's area exponent with its original index. -/
private def entry (p : ℕ × Rect) : ℕ × ℕ := (p.1, p.2.logCells)

/-- The invariant records the order-independent census of assigned rectangles. -/
private def Valid (t used : ℕ) (s : Allocation) :=
  t ≤ s.logRows ∧ Packed t used s.logRows (s.free ++ s.placed.map Prod.snd)

/-- Each cut preserves disjointness, including the new rectangle moved to the placed list. -/
private theorem cutValid {t used rows : ℕ} {r : Rect} {placed : List (ℕ × Rect)}
    {free : List Rect} {i size : ℕ} (low : t ≤ rows)
    (ok : Packed t used rows (r :: (free ++ placed.map Prod.snd))) (fits : size ≤ r.logCells) :
    let s := cut placed (i, size) r free rows
    Valid t used s ∧ s.placed.map entry = (i, size) :: placed.map entry := by
  unfold Rect.logCells at fits
  let w := min size r.logColumns
  have height : size - w ≤ r.logRows := by unfold w; omega
  have packed := carve ok (min_le_right size r.logColumns) height
  refine ⟨⟨low, ?_⟩, ?_⟩
  · simp only [cut, List.map_cons]
    rw [← List.append_assoc] at packed
    exact packed.perm List.perm_middle.symm
  · simp only [cut, entry, List.map_cons, Rect.logCells, Nat.add_sub_of_le (min_le_left _ _)]

/-- Each successful assignment consumes precisely one indexed request. -/
private theorem stepValid {t used : ℕ} {s s' : Allocation} {seg : ℕ × ℕ} (ok : Valid t used s)
    (step : s.assign seg = some s') :
    Valid t used s' ∧ s'.placed.map entry = seg :: s.placed.map entry := by
  obtain ⟨i, size⟩ := seg
  rw [assign_eq] at step
  cases chosen : best s size with
  | some r =>
    rw [chosen] at step
    cases step
    obtain ⟨mem, fits⟩ := bestFits chosen
    exact cutValid ok.1 (ok.2.perm ((List.perm_cons_erase mem).append_right _)) fits
  | none =>
    rw [chosen] at step
    dsimp only at step
    split at step <;> try contradiction
    cases step
    have more := grow ok.2 ok.1 (le_max_left s.logRows (size - 8))
    rw [← List.append_assoc] at more
    exact cutValid (by have := ok.1; omega) more (by dsimp [sheet, Rect.logCells]; omega)

/-- Iteration preserves the packing and permutes the input request list. -/
private theorem foldValid {t used : ℕ} {s result : Allocation} (ok : Valid t used s)
    (todo : List (ℕ × ℕ)) (done : todo.foldlM Allocation.assign s = some result) :
    Valid t used result ∧ (result.placed.map entry).Perm (todo ++ s.placed.map entry) := by
  induction todo generalizing s with
  | nil => cases done; exact ⟨ok, List.Perm.refl _⟩
  | cons seg todo ih =>
    rw [List.foldlM_cons] at done
    obtain ⟨s', step, rest⟩ := Option.bind_eq_some_iff.mp done
    obtain ⟨valid, eq⟩ := stepValid ok step
    obtain ⟨final, perm⟩ := ih valid rest
    rw [eq] at perm
    exact ⟨final, perm.trans List.perm_middle⟩

/-- Sorting indexed entries recovers the original sizes since the indices are unique. -/
private theorem restore (segments : List ℕ) (placed : List (ℕ × Rect))
    (perm : (placed.map entry).Perm (segments.zipIdx.map Prod.swap)) :
    let ordered := placed.mergeSort fun x y => decide (x.1 ≤ y.1)
    (ordered.map Prod.snd).map Rect.logCells = segments := by
  intro ordered
  have eq : ordered.map entry = segments.zipIdx.map Prod.swap := by
    have keys : (segments.zipIdx.map Prod.swap).map Prod.fst = List.range segments.length := by
      simp [List.map_map, Function.comp_def, List.range_eq_range']
    have nodup : ((segments.zipIdx.map Prod.swap).map Prod.fst).Nodup := keys ▸ List.nodup_range
    have order : (ordered.map entry).Perm (segments.zipIdx.map Prod.swap) :=
      ((List.mergeSort_perm placed _).map entry).trans perm
    refine List.Perm.eq_of_pairwise (le := fun a b : ℕ × ℕ => a.1 ≤ b.1) ?_ ?_ ?_ order
    · intro a b ha hb le ge
      exact (List.inj_on_of_nodup_map nodup) (order.subset ha) hb (le_antisymm le ge)
    · apply List.pairwise_map.mpr
      have sorted : ordered.Pairwise (fun a b => decide (a.1 ≤ b.1) = true) :=
        List.pairwise_mergeSort (by simp; omega) (by simp; omega) _
      exact sorted.imp fun h => of_decide_eq_true h
    · apply (List.pairwise_map (R := fun a b : ℕ => a ≤ b) (f := Prod.fst)).mp
      rw [keys]
      exact List.pairwise_lt_range.imp fun h => h.le
  have sizes := congrArg (List.map Prod.snd) eq
  simpa only [List.map_map, Function.comp_def, entry, Prod.snd_swap, List.zipIdx_map_fst]
    using sizes

/-- A successful allocation, including a priority retry, gives a valid packing. -/
theorem correct {t used : ℕ} {segments : List ℕ} {priority : ℕ → Bool} {result : ℕ × List Rect}
    (ok : allocate t used segments priority = some result) : Correct t used segments result := by
  simp only [allocate, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def,
    Option.some.injEq] at ok
  obtain ⟨_, guardOk, final, done, rfl⟩ := ok
  have fits : used ≤ Protocol.Layout.width := by
    by_contra h
    simp [guard, h] at guardOk
  obtain ⟨valid, perm⟩ := foldValid (t := t) (used := used)
    ⟨le_rfl, by simpa using spare t fits⟩ _ done
  simp only [List.map_nil, List.append_nil] at perm
  refine ⟨restore _ _ (perm.trans (List.mergeSort_perm ..)), ?_⟩
  dsimp only
  rw [Nat.add_sub_of_le valid.1]
  have packed := valid.2.perm (List.perm_append_comm)
  have assigned : Packed t used final.logRows (final.placed.map Prod.snd) :=
    ⟨fun _ h => packed.1 _ (List.mem_append_left _ h), (List.pairwise_append.mp packed.2).1⟩
  exact assigned.perm ((List.mergeSort_perm ..).map _).symm

/-- The default largest-first pass always succeeds under the area budget. -/
theorem allocateFits {t used : ℕ} {segments : List ℕ} (limit : t ≤ 26)
    (fits : used ≤ Protocol.Layout.width)
    (area : (segments.map (2 ^ ·)).sum ≤ 4096 * 2 ^ t) :
    ∃ result, allocate t used segments (fun _ => false) = some result ∧ result.1 ≤ 5 := by
  let order := segments.zipIdx.map Prod.swap
  let sorted := order.mergeSort fun a b => decide (b.2 ≤ a.2)
  have decreasing : sorted.Pairwise (fun a b => b.2 ≤ a.2) := by
    have h : sorted.Pairwise (fun a b => decide (b.2 ≤ a.2) = true) :=
      List.pairwise_mergeSort (by simp; omega) (by simp; omega) _
    exact h.imp fun h => of_decide_eq_true h
  have cost : demand sorted ≤ 2 ^ (8 + (t + 4)) := by
    unfold demand sorted
    rw [((List.mergeSort_perm ..).map _).sum_eq, show 8 + (t + 4) = 12 + t by omega, pow_add]
    have sizes : order.map Prod.snd = segments := by
      simp [order, List.map_map, Function.comp_def]
    conv_lhs => change (order.map ((fun x : ℕ => 2 ^ x) ∘ Prod.snd)).sum
    rw [← List.map_map, sizes]
    exact area
  obtain ⟨s, done, bound⟩ := packingFits (used := used) limit decreasing cost
  have allowed : t ≤ maxLogRows ∧ used ≤ Protocol.Layout.width :=
    ⟨limit.trans (by decide), fits⟩
  simp only [allocate, guard, allowed, ↓reduceIte, Option.pure_def, Option.bind_eq_bind,
    beq_self_eq_true]
  dsimp only [sorted, order] at done
  rw [done]
  exact ⟨_, rfl, show s.logRows - t ≤ 5 by omega⟩

end BinaryJoltQed.Spec.Packing
