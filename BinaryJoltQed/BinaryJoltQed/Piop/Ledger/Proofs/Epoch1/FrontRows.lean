import BinaryJoltQed.Piop.Ledger.Proofs.Epoch1.Opening

/-!
# Front rows of the epoch-1 schedule

Each scheduled segment contributes its live coverage rows in front of any remaining rows.
The auxiliary opening comes last, so only its own batching rows can merge with query rows.
-/

namespace BinaryJoltQed.Piop.Ledger.Epoch1

def Covers (es : List Event) (rs : List CoverageRow) : Prop :=
  ∀ tail, mergeBatches (es.filterMap Event.coverage? ++ tail) =
    rs.filter CoverageRow.live ++ mergeBatches tail

theorem Covers.append {a b : List Event} {x y : List CoverageRow}
    (h : Covers a x) (k : Covers b y) : Covers (a ++ b) (x ++ y) := by
  intro tail
  rw [List.filterMap_append, List.append_assoc, h, k, List.filter_append, List.append_assoc]

theorem Covers.flatMap {α : Type} (xs : List α) (es : α → List Event)
    (rs : α → List CoverageRow) (h : ∀ x, Covers (es x) (rs x)) :
    Covers (xs.flatMap es) (xs.flatMap rs) := by
  induction xs with
  | nil => exact fun _ => rfl
  | cons x xs ih => exact (h x).append ih

theorem Covers.map {α : Type} (xs : List α) (es : α → List Event)
    (rs : α → CoverageRow) (h : ∀ x, Covers (es x) [rs x]) :
    Covers (xs.flatMap es) (xs.map rs) := by
  induction xs with
  | nil => exact fun _ => rfl
  | cons x xs ih => exact (h x).append ih

def Silent (es : List Event) : Prop := es.filterMap Event.coverage? = []

theorem Covers.left {a b : List Event} {x : List CoverageRow}
    (h : Silent a) (k : Covers b x) : Covers (a ++ b) x := by
  intro tail
  rw [List.filterMap_append, show a.filterMap Event.coverage? = [] from h, List.nil_append, k]

theorem Covers.right {a b : List Event} {x : List CoverageRow}
    (h : Covers a x) (k : Silent b) : Covers (a ++ b) x := by
  intro tail
  rw [List.filterMap_append, show b.filterMap Event.coverage? = [] from k, List.append_nil, h]

def query : CoverageSite → Bool
  | .auxiliaryQueries _ => true
  | _ => false

/-- The head of a query list must remain available for a possible batching draw. -/
def mergeQuery (row : CoverageRow) (tail : List (CoverageRow × ℕ)) :=
  mergeBatches ((row, 0) :: tail)

/-- A row other than a query can be read before handling the remaining rows. -/
theorem merge_plain (row : CoverageRow) (tail : List (CoverageRow × ℕ)) :
    mergeBatches ((row, 0) :: tail) =
      if query row.site then mergeQuery row tail else row :: mergeBatches tail := by
  split
  · rfl
  · rename_i h
    apply mergeBatches_cons
    intro level he
    simp [he, query] at h

theorem nonzero_executions (n : ℕ) :
    (n != 0).toNat = if n = 0 then 0 else 1 := by
  cases n <;> rfl

theorem group_coordinates (k : GroupKind) (i : ℕ) :
    coordinates (group k i) = k.len := by
  unfold group
  split <;> simp_all [coordinates]

theorem coords_append (a b : List ChallengeGroup) :
    coordinates (a ++ b) = coordinates a + coordinates b := by
  simp [coordinates]

theorem rounds_native (s : Stage) (f : Field) (n d : ℕ) :
    sumcheck ⟨s, f, n, d, [], [], []⟩ =
      if n = 0 then [] else [.rounds ⟨s, f, n, d, [], [], []⟩] := by
  simp only [sumcheck, List.isEmpty_iff, ← List.length_eq_zero_iff, hostedDegrees,
    List.length_ofFn, List.foldr_nil]

theorem front_covered (fr : FrontShape) : Covers fr.events fr.coverageRows := by
  simp only [FrontShape.events, FrontShape.coverageRows]
  refine Covers.append (Covers.append (Covers.append ?_ ?_) ?_) ?_
  · cases hp : fr.plan.prime <;>
      simp [Covers, List.filter_cons, List.filterMap_cons,
        FrontShape.primeEvents, hp, Event.coverage?, Site.coverage?, CoverageRow.live,
        merge_plain, query]
  · have he : 0 < fr.equations := fr.layout.equationCount_pos
    have hj : fr.plan.logSlots + (fr.equations - 1) = fr.plan.logSlots + fr.equations - 1 := by
      omega
    have hcoeff : 3 * fr.equations ≠ 0 := by omega
    intro tail
    simp only [FrontShape.arithmeticEvents, fieldDraw, List.flatten_singleton, coords_append,
      group_coordinates, GroupKind.len, rounds_native, hj, hcoeff, ↓reduceIte]
    split_ifs <;>
      simp_all [List.filter_cons, List.filterMap_cons, Event.coverage?, Site.coverage?,
        nonzero_executions, Squeeze.coordinates, Squeeze.groups,
        coords_append, group_coordinates, GroupKind.len, CoverageRow.live, drawRow,
        merge_plain, query]
  · cases ha : fr.auxiliary <;> by_cases hz : fr.commitSamples = 0 <;>
      simp [Covers, List.filter_cons, List.filterMap_cons,
        FrontShape.auxiliaryCommitEvents, ha, draw, fieldDraw, Event.coverage?,
        Site.coverage?, Squeeze.coordinates, Squeeze.groups, group_coordinates,
        GroupKind.len, hz, CoverageRow.live, drawRow, merge_plain, query]
  · unfold FrontShape.exponentEvents
    apply Covers.flatMap
    intro ex
    refine Covers.right (Covers.append (Covers.right (Covers.append ?_ ?_) ?_) ?_) ?_
    · refine Covers.append (Covers.right (Covers.left ?_ ?_) ?_) ?_
      · rfl
      · by_cases h : ex.maxColumnLog = 0 <;>
          simp [Covers, List.filter_cons, List.filterMap_cons, draw, fieldDraw,
            group_coordinates, GroupKind.len, h, Event.coverage?,
            Site.coverage?, Squeeze.coordinates, Squeeze.groups, CoverageRow.live, drawRow,
            merge_plain, query]
      · split <;> rfl
      · by_cases h : ex.slotLog = 0 <;>
          simp [Covers, List.filter_cons, List.filterMap_cons, draw, fieldDraw,
            group_coordinates, GroupKind.len, h, Event.coverage?,
            Site.coverage?, Squeeze.coordinates, Squeeze.groups, CoverageRow.live, drawRow,
            merge_plain, query]
    · apply Covers.flatMap
      intro layer
      by_cases h : ex.parentVars layer = 0 <;>
        simp [Covers, List.filter_cons, List.filterMap_cons, rounds_native, draw, fieldDraw, group_coordinates, GroupKind.len, h,
          Event.coverage?, Site.coverage?, Squeeze.coordinates, Squeeze.groups, CoverageRow.live,
          drawRow, merge_plain, query]
    · rfl
    · simp [Covers, List.filter_cons, List.filterMap_cons, draw, fieldDraw, group_coordinates, GroupKind.len, Event.coverage?,
        Site.coverage?, Squeeze.coordinates, Squeeze.groups, CoverageRow.live, drawRow,
        merge_plain, query]
    · rfl

end BinaryJoltQed.Piop.Ledger.Epoch1
