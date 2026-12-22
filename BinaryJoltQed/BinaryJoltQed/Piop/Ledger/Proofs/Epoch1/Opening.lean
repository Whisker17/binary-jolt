import BinaryJoltQed.Piop.Ledger.Defs.Epoch1.Coverage

/-!
# WHIR opening rows in the epoch-1 ledger

A batching draw without grind bits can extend only the preceding query row at the same
level. Every other row before the WHIR opening passes through unchanged. The scheduled
opening and the coverage table therefore report the same live rows.
-/

namespace BinaryJoltQed.Piop.Ledger.Epoch1

/-- The fold in `mergeBatches` holds rows in reverse order. -/
private def mergeStep (merged : List CoverageRow) (entry : CoverageRow × ℕ) : List CoverageRow :=
  let (row, bits) := entry
  match row.site, row.coordinates, merged with
  | .auxiliaryBatch level, .fixed width, last :: earlier =>
    match last.coordinates with
    | .fixed count =>
      if bits = 0 ∧ last.site = .auxiliaryQueries level then
        { last with
          coordinates := .fixed (count + width)
          shared := last.shared ++ [(.auxiliaryBatch level, width)] } :: earlier
      else row :: merged
    | .primeSampler => row :: merged
  | _, _, _ => row :: merged

private theorem mergeStep_nil (entry : CoverageRow × ℕ) : mergeStep [] entry = [entry.1] := by
  rcases entry with ⟨⟨site, n, coords, shared⟩, bits⟩
  cases site <;> try rfl
  cases coords <;> rfl

private theorem mergeStep_append {row : CoverageRow}
    (h : ∀ level, row.site ≠ .auxiliaryQueries level)
    (acc : List CoverageRow) (entry : CoverageRow × ℕ) :
    mergeStep (acc ++ [row]) entry = mergeStep acc entry ++ [row] := by
  rcases entry with ⟨⟨site, n, coords, shared⟩, bits⟩
  cases site <;> try rfl
  cases coords <;> try rfl
  cases acc with
  | nil => cases hr : row.coordinates <;> simp [mergeStep, hr, h]
  | cons last earlier =>
    cases hl : last.coordinates <;> simp [mergeStep, hl] <;> split <;> rfl

private theorem mergeFold_append {row : CoverageRow}
    (h : ∀ level, row.site ≠ .auxiliaryQueries level)
    (tail : List (CoverageRow × ℕ)) (acc : List CoverageRow) :
    tail.foldl mergeStep (acc ++ [row]) = tail.foldl mergeStep acc ++ [row] := by
  induction tail generalizing acc with
  | nil => rfl
  | cons entry tail ih => rw [List.foldl_cons, List.foldl_cons, mergeStep_append h, ih]

/-- A non-query row cannot absorb the next batching draw. -/
theorem mergeBatches_cons {row : CoverageRow} (h : ∀ level, row.site ≠ .auxiliaryQueries level)
    (tail : List (CoverageRow × ℕ)) :
    mergeBatches ((row, 0) :: tail) = row :: mergeBatches tail := by
  change (tail.foldl mergeStep (mergeStep [] (row, 0))).reverse =
    row :: (tail.foldl mergeStep []).reverse
  rw [mergeStep_nil, show [(row, 0).1] = [] ++ [row] from rfl, mergeFold_append h]
  simp

private theorem mergeStep_live (acc : List CoverageRow) (entry : CoverageRow × ℕ)
    (ha : ∀ r ∈ acc, r.live) (he : entry.1.live) :
    ∀ r ∈ mergeStep acc entry, r.live := by
  have keep : ∀ r ∈ entry.1 :: acc, r.live := List.forall_mem_cons.mpr ⟨he, ha⟩
  rcases entry with ⟨⟨site, n, coords, shared⟩, bits⟩
  cases site <;> try exact keep
  cases coords <;> try exact keep
  cases acc with
  | nil => exact keep
  | cons last earlier =>
    obtain ⟨hl, ht⟩ := List.forall_mem_cons.mp ha
    cases hc : last.coordinates <;> simp only [mergeStep, hc]
    · split
      · exact List.forall_mem_cons.mpr ⟨hl, ht⟩
      · exact keep
    · exact keep

private def whirRow (w : WhirDraw) : CoverageRow × ℕ :=
  (drawRow w.site.coverage w.coordinates.val, w.bits)

private theorem opening_live (ws : List WhirDraw) (acc : List CoverageRow)
    (ha : ∀ r ∈ acc, r.live) :
    ∀ r ∈ (ws.map whirRow).foldl mergeStep acc, r.live := by
  induction ws generalizing acc with
  | nil => exact ha
  | cons w ws ih => exact ih _ (mergeStep_live acc (whirRow w) ha rfl)

private theorem whir_rows (ws : List WhirDraw) :
    (ws.flatMap fun w =>
      draw (.auxiliaryOpening w.site) (.whir w.bits) [group (.linear w.coordinates.val) 0]
    ).filterMap Event.coverage? = ws.map whirRow := by
  induction ws with
  | nil => rfl
  | cons w ws ih =>
    have h : w.site.coverage ≠ .primeProjection := by cases w.site <;> simp [WhirSite.coverage]
    rw [List.flatMap_cons, List.filterMap_append, ih, List.map_cons]
    simp [draw, fieldDraw, coordinates, group, GroupKind.len, w.coordinates.pos.ne',
      Event.coverage?, Site.coverage?, h, Squeeze.coordinates, Squeeze.groups, whirRow, drawRow]

/-- The auxiliary opening contributes exactly the live rows of the WHIR schedule. -/
theorem FrontShape.opening_rows (fr : FrontShape) :
    rowsOf fr.openingEvents = fr.openingRows.filter CoverageRow.live := by
  unfold FrontShape.openingEvents FrontShape.openingRows rowsOf
  split
  · rw [whir_rows]
    symm
    apply List.filter_eq_self.mpr
    change ∀ r ∈ ((fr.opening.map whirRow).foldl mergeStep []).reverse, r.live
    simpa only [List.mem_reverse] using opening_live fr.opening [] (by simp)
  · rfl

end BinaryJoltQed.Piop.Ledger.Epoch1
