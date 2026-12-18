import Mathlib.Algebra.BigOperators.Group.List.Basic
import BinaryJoltQed.Verifier.Stages.Router.Template

/-!
# The groups of the route data

The cells of `streamsOf ts` spell out, in order, the fixed entries of `ts` after the sort and the
cancellation (`streamsOf_entries`). The sort permutes (`sortFuel_perm`), and the cancellation
removes pairs of equal items, so over an additive monoid in which every element is its own
negative, a sum over the cells is the sum over the fixed entries (`sum_streamsOf`), and over a
router's groups it is the sum over the fixed entries of all its toggles (`sum_buildStreams`).
-/

namespace BinaryJoltQed.Verifier.Stages.Router.Template

open BinaryJoltQed.Bytecode BinaryJoltQed.Protocol BinaryJoltQed.Protocol.Routes
open Tables (LaneRouter)

/-! ## Runs -/

section Runs

variable {α κ β γ : Type} [DecidableEq κ] (key : α → κ) (val : α → β) (f : κ → β → γ)

/-- Flattening the runs that `runsFrom` builds from an accumulator gives the accumulator's
values, then each item's value with its own key. -/
theorem flatMap_runsFrom (k : κ) (acc : List β) (l : List α) :
    (runsFrom key val k acc l).flatMap (fun p => p.2.map (f p.1)) =
      acc.reverse.map (f k) ++ l.map (fun x => f (key x) (val x)) := by
  induction l generalizing k acc with
  | nil => simp [runsFrom]
  | cons x xs ih =>
    by_cases hx : key x = k
    · simp [runsFrom, hx, ih]
    · simp [runsFrom, hx, ih]

/-- Flattening the runs of a list, each value with its run's key, gives each item's value with
its key. -/
theorem flatMap_runs (l : List α) :
    (runs key val l).flatMap (fun p => p.2.map (f p.1)) =
      l.map (fun x => f (key x) (val x)) := by
  cases l with
  | nil => simp [runs]
  | cons x xs => simp [runs, flatMap_runsFrom]

/-- `flatMap_runs` with each run's values expanded to lists. -/
theorem flatMap_runs_flatMap (f : κ → β → List γ) (l : List α) :
    (runs key val l).flatMap (fun p => p.2.flatMap (f p.1)) =
      l.flatMap (fun x => f (key x) (val x)) := by
  have h := congrArg List.flatten (flatMap_runs key val f l)
  simpa [List.flatMap_def, List.flatten_flatten, List.map_map, Function.comp_def] using h

end Runs

/-! ## Groups and their entries -/

/-- The entries of a group, in the order of its cells: one `map` over the cells. Used only in
proofs. -/
def Group.entries (g : Group) : List Entry :=
  g.cells.map fun c => ⟨64 * g.colBlock + c.1.val, 64 * g.srcBlock + c.2.val, g.selector⟩

/-- The groups of a list of entries spell out the list. -/
theorem flatMap_groupEntries (es : List Entry) : (groupEntries es).flatMap Group.entries = es := by
  have h := flatMap_runs entryGroup entryCell
    (fun g c => (⟨64 * g.1 + c.1.val, 64 * g.2.1 + c.2.val, g.2.2⟩ : Entry)) es
  simp only [groupEntries, List.flatMap_map, Group.entries] at h ⊢
  rw [h]
  conv => rhs; rw [← List.map_id es]
  refine List.map_congr_left fun e _ => ?_
  simp [entryGroup, entryCell, Nat.div_add_mod]

/-! ## The sort permutes -/

section Sorting

variable {α : Type}

/-- The merge permutes the concatenation of its inputs. -/
theorem mergeFuel_perm : ∀ (n : Nat) (xs ys : List (Nat × α)),
    (mergeFuel n xs ys).Perm (xs ++ ys)
  | 0, xs, ys => by simp [mergeFuel]
  | _ + 1, [], ys => by simp [mergeFuel]
  | _ + 1, x :: xs, [] => by simp [mergeFuel]
  | n + 1, x :: xs, y :: ys => by
    unfold mergeFuel
    split
    · exact (mergeFuel_perm n xs (y :: ys)).cons x
    · refine ((mergeFuel_perm n (x :: xs) ys).cons y).trans ?_
      exact List.perm_middle.symm

/-- Merging adjacent runs permutes their items. -/
theorem mergePairs_perm : ∀ runs : List (Nat × List (Nat × α)),
    ((mergePairs runs).flatMap Prod.snd).Perm (runs.flatMap Prod.snd)
  | [] => by simp [mergePairs]
  | [_] => by simp [mergePairs]
  | (n, a) :: (m, b) :: rest => by
    simp only [mergePairs, List.flatMap_cons, ← List.append_assoc]
    exact (mergeFuel_perm (n + m) a b).append (mergePairs_perm rest)

/-- The merge rounds permute the items of the runs. -/
theorem mergeRounds_perm : ∀ (n : Nat) (runs : List (Nat × List (Nat × α))),
    (mergeRounds n runs).Perm (runs.flatMap Prod.snd)
  | _, [] => by simp [mergeRounds]
  | _, [(_, a)] => by simp [mergeRounds]
  | 0, _ :: _ :: _ => by simp [mergeRounds]
  | n + 1, r₁ :: r₂ :: rest => by
    have : mergeRounds (n + 1) (r₁ :: r₂ :: rest) =
        mergeRounds n (mergePairs (r₁ :: r₂ :: rest)) := rfl
    rw [this]
    exact (mergeRounds_perm n _).trans (mergePairs_perm _)

/-- The sort permutes its input. -/
theorem sortFuel_perm (xs : List (Nat × α)) : (sortFuel xs).Perm xs := by
  refine (mergeRounds_perm 64 _).trans ?_
  simp [List.flatMap_map]

end Sorting

/-! ## Cancellation keeps sums in characteristic 2 -/

section Cancel

variable {α M : Type} [DecidableEq α] [AddCommMonoid M]

/-- Removing adjacent equal pairs keeps the sum of `f` when every element is its own negative. -/
theorem sum_cancelAdjacent (f : α → M) (h2 : ∀ m : M, m + m = 0) :
    ∀ l : List α, ((cancelAdjacent l).map f).sum = (l.map f).sum
  | [] => by simp [cancelAdjacent]
  | [a] => by simp [cancelAdjacent]
  | a :: b :: rest => by
    rw [cancelAdjacent]
    split
    · next hab =>
      subst hab
      rw [sum_cancelAdjacent f h2 rest]
      simp [← add_assoc, h2]
    · rw [List.map_cons, List.sum_cons, sum_cancelAdjacent f h2 (b :: rest)]
      simp
termination_by l => l.length

omit [DecidableEq α] in
/-- A sum over a `flatMap` is the sum of the sums over the pieces. -/
theorem sum_map_flatMap {β : Type} (l : List β) (g : β → List α) (f : α → M) :
    ((l.flatMap g).map f).sum = (l.map fun b => ((g b).map f).sum).sum := by
  induction l with
  | nil => simp
  | cons b l ih => simp [List.flatMap_cons, List.sum_append, ih]

end Cancel

/-! ## Sums over the groups -/

section Sums

variable {M : Type} [AddCommMonoid M] (f : Entry → M) (h2 : ∀ m : M, m + m = 0)

/-- The cells of the groups of `ts` are its fixed entries, sorted by the group key, with equal
pairs cancelled. -/
theorem streamsOf_entries (ts : List Toggle) :
    (streamsOf ts).flatMap Group.entries = unkey (cancelAdjacent (sortFuel (ts.filterMap
      fun t => t.fixed?.map fun e => (entryKey e, e)))) :=
  flatMap_groupEntries _

include h2 in
/-- In characteristic 2, a sum over the cells of the groups of `ts` is the sum over its fixed
entries. -/
theorem sum_streamsOf (ts : List Toggle) :
    (((streamsOf ts).flatMap Group.entries).map f).sum =
      ((ts.filterMap Toggle.fixed?).map f).sum := by
  rw [streamsOf_entries, unkey, List.map_map, sum_cancelAdjacent (f ∘ Prod.snd) h2,
    ((sortFuel_perm _).map _).sum_eq, ← List.map_filterMap, List.map_map]
  rfl

include h2 in
/-- In characteristic 2, a sum over the cells of router `r`'s groups is the sum over the fixed
entries of its toggles. -/
theorem sum_buildStreams (r : LaneRouter) :
    (((buildStreams r).flatMap Group.entries).map f).sum =
      (((toggles r).filterMap Toggle.fixed?).map f).sum := by
  rw [buildStreams, List.flatMap_assoc, sum_map_flatMap, ← flatMap_part r, List.filterMap_flatMap,
    sum_map_flatMap]
  congr 1
  refine List.map_congr_left fun i _ => ?_
  exact sum_streamsOf f h2 _

end Sums

/-! ## The parts have disjoint selectors -/

section Selectors

variable {t : Toggle} {h : Nat}

/-- A wire's toggles have the wire's selector. -/
theorem selector_wire {r : LaneRouter} {column : Nat} {v : Variant} {w : Wire}
    (ht : t ∈ wire r column h v w) : t.selector = h := by
  simp only [wire, List.mem_map] at ht
  obtain ⟨_, _, rfl⟩ := ht
  rfl

/-- A form's toggles have the form's selector. -/
theorem selector_form {r : LaneRouter} {base : Nat} {v : Variant} {f : Form}
    (ht : t ∈ form r base h v f) : t.selector = h := by
  simp only [form, List.mem_flatMap] at ht
  obtain ⟨_, _, ht⟩ := ht
  exact selector_wire ht

/-- A variant's toggles have the variant's selector. -/
theorem selector_variantToggles {v : Variant} (ht : t ∈ variantToggles v h) : t.selector = h := by
  have rails (kind : Rails) (member : t ∈ laneRails h v kind) : t.selector = h := by
    cases kind <;> simp only [laneRails, carryStep, lessThan, List.mem_append, List.mem_flatMap,
      List.mem_ite_nil_right, List.not_mem_nil, or_assoc] at member
    · rcases member with ⟨_, _, wire⟩ | left | sum | ⟨_, _, ⟨_, wire⟩ | ⟨_, wire⟩ | ⟨_, wire⟩⟩
      · exact selector_wire wire
      · exact selector_form left
      · exact selector_form sum
      all_goals exact selector_wire wire
    · rcases member with left | right | out
      · exact selector_form left
      · exact selector_form right
      · exact selector_form out
    · rcases member with left | right | ⟨_, _, wire⟩ | ⟨_, _, wire⟩
      · exact selector_form left
      · exact selector_form right
      all_goals exact selector_wire wire
  simp only [variantToggles, List.mem_cons, List.mem_append, List.mem_flatMap,
    List.mem_ite_nil_right, or_assoc] at ht
  rcases ht with rfl | rail | control | ⟨_, _, first | second | ⟨_, store⟩⟩ | rd | pc
  · rfl
  · exact rails _ rail
  · exact selector_form control
  · exact selector_wire first
  · exact selector_wire second
  · exact selector_wire store
  · exact selector_form rd
  · exact selector_form pc

/-- The toggles of shift kind `k` have selectors in block `ShiftKind.all.idxOf k` of 64. -/
theorem selector_shiftKindToggles {k : ShiftKind} (ht : t ∈ shiftKindToggles k) :
    t.selector / 64 = ShiftKind.all.idxOf k := by
  simp only [shiftKindToggles, List.mem_flatMap, List.mem_range] at ht
  obtain ⟨pos, hpos, ht⟩ := ht
  rw [selector_form ht]
  omega

/-- The toggles of Compare block `pos` of key kind `k` have selector `pos + 64 ·
KeyKind.all.idxOf k`. -/
theorem selector_compareBlock {k : KeyKind} {pos : Nat} (ht : t ∈ compareBlock k pos) :
    t.selector = pos + 64 * KeyKind.all.idxOf k := by
  simp only [compareBlock, List.mem_append, List.mem_flatMap, List.mem_singleton, or_assoc] at ht
  rcases ht with ⟨_, _, wire⟩ | ⟨_, _, wire⟩ | rfl
  · exact selector_wire wire
  · exact selector_wire wire
  · rfl

/-- The toggles of key kind `k` have selectors in block `KeyKind.all.idxOf k` of 64. -/
theorem selector_compareKindToggles {k : KeyKind} (ht : t ∈ compareKindToggles k) :
    t.selector / 64 = KeyKind.all.idxOf k := by
  simp only [compareKindToggles, List.mem_flatMap, List.mem_range] at ht
  obtain ⟨pos, hpos, ht⟩ := ht
  rw [selector_compareBlock ht]
  omega

/-- The Memory toggles have selectors below 512. -/
theorem selector_memoryToggles (ht : t ∈ memoryToggles) : t.selector < 512 := by
  simp only [memoryToggles, List.mem_flatMap, List.mem_range, List.mem_append] at ht
  obtain ⟨k, _, pos, hpos, ht | ht⟩ := ht <;>
  · rw [selector_form ht]
    have := List.idxOf_le_length (l := Configuration.rv64i.accessKinds) (a := k)
    have hl : Configuration.rv64i.accessKinds.length = 11 := by decide
    omega

/-- An item of slice `i` of `l.zipIdx` has an index from `n · i` to `n · i + n - 1`. -/
theorem snd_of_mem_slice_zipIdx {α : Type} {n i : Nat} {l : List α} {p : α × Nat}
    (hp : p ∈ slice n i l.zipIdx) : p.2 / n = i := by
  obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem hp
  simp only [slice, List.length_take, List.length_drop] at hj
  simp only [slice, List.getElem_take, List.getElem_drop, List.getElem_zipIdx]
  have hn : 0 < n := by omega
  rw [Nat.zero_add, Nat.add_comm, Nat.add_mul_div_left _ _ hn, Nat.div_eq_of_lt (by omega)]
  simp

/-- A shift kind in slice `i` of two kinds has index `2 · i` or `2 · i + 1`. -/
theorem idxOf_of_mem_slice_shiftKinds {i : Nat} {k : ShiftKind} (hk : k ∈ slice 2 i shiftKinds) :
    ShiftKind.all.idxOf k / 2 = i := by
  rcases Nat.lt_or_ge i 3 with hi | hi
  · obtain rfl | rfl | rfl : i = 0 ∨ i = 1 ∨ i = 2 := by omega
    all_goals revert k; decide
  · have : shiftKinds.length = 6 := by decide
    simp [slice, List.drop_eq_nil_of_le (show shiftKinds.length ≤ 2 * i by omega)] at hk

/-- A key kind in slice `i` of one kind has index `i`. -/
theorem idxOf_of_mem_slice_keyKinds {i : Nat} {k : KeyKind} (hk : k ∈ slice 1 i keyKinds) :
    KeyKind.all.idxOf k = i := by
  rcases Nat.lt_or_ge i 5 with hi | hi
  · obtain rfl | rfl | rfl | rfl | rfl : i = 0 ∨ i = 1 ∨ i = 2 ∨ i = 3 ∨ i = 4 := by omega
    all_goals revert k; decide
  · have : keyKinds.length = 5 := by decide
    simp [slice, List.drop_eq_nil_of_le (show keyKinds.length ≤ i by omega)] at hk

end Selectors

/-- The selector width of a part: every selector `h` of part `i` of router `r` has
`h / partWidth r = i` (`part_selector`); not every such `h` need occur. A constant. -/
def partWidth : LaneRouter → Nat
  | .variant => 8
  | .shift => 128
  | .compare => 64
  | .memory => 512
  | .branch => 512

/-- The toggles of part `i` have selectors `h` with `h / partWidth r = i`. -/
theorem part_selector {r : LaneRouter} {i : Nat} {t : Toggle} (ht : t ∈ part r i) :
    t.selector / partWidth r = i := by
  cases r with
  | variant =>
    simp only [part, List.mem_flatMap] at ht
    obtain ⟨⟨v, h⟩, hp, ht⟩ := ht
    rw [selector_variantToggles ht]
    exact snd_of_mem_slice_zipIdx hp
  | shift =>
    simp only [part, List.mem_flatMap] at ht
    obtain ⟨k, hk, ht⟩ := ht
    have h₁ := selector_shiftKindToggles ht
    have h₂ := idxOf_of_mem_slice_shiftKinds hk
    simp only [partWidth]
    omega
  | compare =>
    simp only [part, List.mem_flatMap] at ht
    obtain ⟨k, hk, ht⟩ := ht
    simp only [partWidth]
    rw [selector_compareKindToggles ht, idxOf_of_mem_slice_keyKinds hk]
  | memory =>
    simp only [part] at ht
    split at ht
    · subst i
      exact Nat.div_eq_of_lt (selector_memoryToggles ht)
    · simp at ht
  | branch =>
    simp only [part] at ht
    split at ht
    · subst i
      simp only [toggles] at ht
      simp [selector_form ht, partWidth]
    · simp at ht

/-- No toggle selector occurs in two parts, so no entry does. -/
theorem part_disjoint {r : LaneRouter} {i j : Nat} {t t' : Toggle} (hij : i ≠ j)
    (ht : t ∈ part r i) (ht' : t' ∈ part r j) : t.selector ≠ t'.selector := fun h =>
  hij ((part_selector ht).symm.trans (h ▸ part_selector ht'))

end BinaryJoltQed.Verifier.Stages.Router.Template
