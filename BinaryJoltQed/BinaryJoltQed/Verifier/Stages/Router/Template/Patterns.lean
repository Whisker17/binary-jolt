import BinaryJoltQed.Verifier.Stages.Router.Template.Codec
import BinaryJoltQed.Verifier.Stages.Router.Template.Groups

/-!
# The Variant patterns

A list of packed patterns stands for its (selector, groups) pairs (`patternPairs`): each pattern
once per selector. Sharing and merging patterns permute these pairs (`patterns_perm`), and the
decoded groups of a selector spell out, in order, its toggles with references after the sort and
the cancellation (`refSelectors_entries`). So in characteristic 2 a sum over the entries of
`buildPatterns` is the sum over the Variant toggles with references (`sum_buildPatterns`).
-/

namespace BinaryJoltQed.Verifier.Stages.Router.Template

open BinaryJoltQed.Protocol BinaryJoltQed.Protocol.Routes
open Tables (LaneRouter)

/-- The (selector, groups) pairs of a list of patterns, each pattern once per selector. Used only
in proofs. -/
def patternPairs (ps : List PackedPattern) : List (Nat × List PackedPatternGroup) :=
  ps.flatMap fun p => p.selectors.map fun h => (h, p.groups)

/-- The `Ref` toggles `(selector, column, ref)` that a selector and its packed groups stand for.
Used only in proofs. -/
def pairEntries (x : Nat × List PackedPatternGroup) : List (Nat × Nat × Ref) :=
  x.2.flatMap fun g =>
    g.decode.offsets.map fun a => (x.1, 64 * g.decode.colBlock + a.val, g.decode.ref)

/-! ## Sharing permutes the pairs -/

/-- Adding a selector to the patterns appends its pair, up to permutation. -/
theorem patternPairs_addSelector (h : Nat) (gs : List PackedPatternGroup) :
    ∀ ps : List PackedPattern,
      (patternPairs (addSelector h gs ps)).Perm (patternPairs ps ++ [(h, gs)])
  | [] => by simp [addSelector, patternPairs]
  | p :: ps => by
    rw [addSelector]
    split
    · next hp =>
      simp only [patternPairs, List.flatMap_cons, List.map_append, List.map_cons, List.map_nil,
        hp, List.append_assoc]
      exact List.Perm.append_left _ (List.perm_append_comm.trans (by simp))
    · simp only [patternPairs, List.flatMap_cons, List.append_assoc] at *
      exact (patternPairs_addSelector h gs ps).append_left _

/-- Adding selectors with the same groups appends their pairs, up to permutation. -/
theorem patternPairs_foldl_addSelector (gs : List PackedPatternGroup) :
    ∀ (hs : List Nat) (ps : List PackedPattern),
      (patternPairs (hs.foldl (fun ps h => addSelector h gs ps) ps)).Perm
        (patternPairs ps ++ hs.map fun h => (h, gs))
  | [], ps => by simp
  | h :: hs, ps => by
    simp only [List.foldl_cons, List.map_cons]
    refine (patternPairs_foldl_addSelector gs hs _).trans ?_
    refine ((patternPairs_addSelector h gs ps).append_right _).trans ?_
    simp

/-- Sharing appends the pairs it adds, up to permutation. -/
theorem patternPairs_sharePatterns :
    ∀ (xs : List (Nat × List PackedPatternGroup)) (ps : List PackedPattern),
      (patternPairs (xs.foldl (fun ps x => addSelector x.1 x.2 ps) ps)).Perm (patternPairs ps ++ xs)
  | [], ps => by simp
  | x :: xs, ps => by
    simp only [List.foldl_cons]
    refine (patternPairs_sharePatterns xs _).trans ?_
    refine ((patternPairs_addSelector x.1 x.2 ps).append_right _).trans ?_
    simp

/-- Merging patterns appends their pairs, up to permutation. -/
theorem patternPairs_foldl_addPattern :
    ∀ (qs ps : List PackedPattern),
      (patternPairs (qs.foldl addPattern ps)).Perm (patternPairs ps ++ patternPairs qs)
  | [], ps => by simp [patternPairs]
  | q :: qs, ps => by
    simp only [List.foldl_cons]
    refine (patternPairs_foldl_addPattern qs _).trans ?_
    refine ((patternPairs_foldl_addSelector q.groups q.selectors ps).append_right _).trans ?_
    simp [patternPairs]

/-- The pairs of the Variant patterns are those of the parts' selectors, permuted. -/
theorem patterns_perm :
    (patternPairs buildPatterns).Perm
      ((List.range (partCount .variant)).flatMap fun i => refSelectors (part .variant i)) := by
  rw [buildPatterns]
  refine (patternPairs_foldl_addPattern _ []).trans ?_
  rw [patternPairs, List.flatMap_nil, List.nil_append, patternPairs, List.flatMap_assoc]
  refine List.Perm.flatMap_left _ fun i _ => ?_
  have := patternPairs_sharePatterns (refSelectors (part .variant i)) []
  simpa [patternPairs, patternsOf, sharePatterns] using this

/-! ## The entries of the pairs -/

/-- The decoded groups of each selector of `ts` spell out, in order, its toggles with references,
sorted, with equal pairs cancelled. -/
theorem refSelectors_entries (ts : List Toggle) :
    (refSelectors ts).flatMap pairEntries = unkey (cancelAdjacent (sortFuel (ts.filterMap
      fun t => t.ref?.map fun x => (refKey x, x)))) := by
  simp only [refSelectors, List.flatMap_map, pairEntries, PatternGroup.decode_encode, refGroups]
  rw [flatMap_runs_flatMap (fun g : (Nat × Nat × Ref) × List (Fin 64) => g.1.1)
    (fun g => (⟨g.1.2.1, g.1.2.2, g.2⟩ : PatternGroup))
    (fun h g => g.offsets.map fun a => (h, 64 * g.colBlock + a.val, g.ref))]
  have := flatMap_runs (fun t : Nat × Nat × Ref => (t.1, t.2.1 / 64, t.2.2)) refOffset
    (fun k (a : Fin 64) => (k.1, 64 * k.2.1 + a.val, k.2.2)) (unkey (cancelAdjacent (sortFuel
      (ts.filterMap fun t => t.ref?.map fun x => (refKey x, x)))))
  simp only at this
  rw [this]
  conv => rhs; rw [← List.map_id (unkey _)]
  refine List.map_congr_left fun x _ => ?_
  simp [refOffset, Nat.div_add_mod]

section Sums

variable {M : Type} [AddCommMonoid M] (f : Nat × Nat × Ref → M) (h2 : ∀ m : M, m + m = 0)

include h2 in
/-- In characteristic 2, a sum over the entries of the Variant patterns is the sum over the
Variant toggles with references. -/
theorem sum_buildPatterns :
    (((patternPairs buildPatterns).flatMap pairEntries).map f).sum =
      (((toggles .variant).filterMap Toggle.ref?).map f).sum := by
  rw [((patterns_perm.flatMap_right pairEntries).map f).sum_eq, List.flatMap_assoc,
    sum_map_flatMap, ← flatMap_part .variant, List.filterMap_flatMap, sum_map_flatMap]
  refine congrArg List.sum ?_
  refine List.map_congr_left fun i _ => ?_
  rw [refSelectors_entries, unkey, List.map_map, sum_cancelAdjacent (f ∘ Prod.snd) h2,
    ((sortFuel_perm _).map _).sum_eq, ← List.map_filterMap, List.map_map]
  rfl

end Sums

end BinaryJoltQed.Verifier.Stages.Router.Template
