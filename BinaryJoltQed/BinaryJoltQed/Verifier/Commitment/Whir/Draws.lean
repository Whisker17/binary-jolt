import BinaryJoltQed.Verifier.Commitment.Whir.Spec.Shape
import BinaryJoltQed.Verifier.Commitment.Whir.Schedule

/-!
# Splitting the WHIR draws

The transcript gives the verifier one flat list of drawn field elements. This module proves
that a schedule splits that list into the draws of each step in only one way. The split stays
unique when more draws follow. The opening's draws are therefore a well-defined prefix of a
longer transcript. It also proves that the final point has one coordinate per variable of the table.

## Main results

* `Draws.flatten_inj`: two shaped draw groups whose flat lists agree up to a suffix are equal.
* `Draws.point_size`: the final point of shaped draws has $\mu$ coordinates.
-/

namespace BinaryJoltQed.Verifier.Whir

open Transcript

private theorem option_inj {first second : Option F128} {suffix otherSuffix : List F128}
    (hPresent : first.isSome ↔ second.isSome)
    (hEq : first.toList ++ suffix = second.toList ++ otherSuffix) :
    first = second ∧ suffix = otherSuffix := by
  cases first <;> cases second <;> simp_all

private theorem array_inj {first second : Array F128} {suffix otherSuffix : List F128}
    (hSize : first.size = second.size)
    (hEq : first.toList ++ suffix = second.toList ++ otherSuffix) :
    first = second ∧ suffix = otherSuffix := by
  simpa only [Array.toList_inj] using List.append_inj hEq (by simpa using hSize)

private theorem flatMap_inj {α : Type} {f : α → List F128} {first second : List α}
    {suffix otherSuffix : List F128} (hLength : first.length = second.length)
    (step : ∀ i (hFirst : i < first.length) (hSecond : i < second.length)
      (rest otherRest : List F128),
      f first[i] ++ rest = f second[i] ++ otherRest → first[i] = second[i] ∧ rest = otherRest)
    (hEq : first.flatMap f ++ suffix = second.flatMap f ++ otherSuffix) :
    first = second ∧ suffix = otherSuffix := by
  induction first generalizing second with
  | nil => cases second <;> simp_all
  | cons x first ih =>
    cases second with
    | nil => simp at hLength
    | cons y second =>
      simp only [List.flatMap_cons, List.append_assoc] at hEq
      obtain ⟨head, rest⟩ := step 0 (by simp) (by simp) _ _ hEq
      obtain ⟨tail, sameSuffix⟩ := ih (by simpa using hLength)
        (fun i hFirst hSecond => step (i + 1) (by simpa) (by simpa)) rest
      exact ⟨congrArg₂ List.cons head tail, sameSuffix⟩

private theorem rounds_inj {first second : Array Challenge} {suffix otherSuffix : List F128}
    {form : Bool} (hSize : first.size = second.size)
    (hFirst : ∀ challenge ∈ first, challenge.isAffine = form)
    (hSecond : ∀ challenge ∈ second, challenge.isAffine = form)
    (hEq : first.toList.flatMap Challenge.toList ++ suffix =
      second.toList.flatMap Challenge.toList ++ otherSuffix) :
    first = second ∧ suffix = otherSuffix := by
  rw [← Array.toList_inj]
  refine flatMap_inj (by simpa using hSize) ?_ hEq
  intro i hi hj rest otherRest
  have eq := (hFirst first.toList[i] (by simp)).trans
    (hSecond second.toList[i] (by simp)).symm
  generalize first.toList[i] = x, second.toList[i] = y at *
  cases x <;> cases y <;> simp_all [Challenge.isAffine, Challenge.toList]

private def seedFields : Option (F128 × Option F128) → List F128
  | none => []
  | some (lambda, gamma) => lambda :: gamma.toList

private theorem seeds_inj {first second : Option (F128 × Option F128)}
    {suffix otherSuffix : List F128} {form : Bool} (hPresent : first.isSome ↔ second.isSome)
    (hFirst : ∀ seeds ∈ first, seeds.2.isSome = form)
    (hSecond : ∀ seeds ∈ second, seeds.2.isSome = form)
    (hEq : seedFields first ++ suffix = seedFields second ++ otherSuffix) :
    first = second ∧ suffix = otherSuffix := by
  rcases first with _ | ⟨x, g⟩ <;> rcases second with _ | ⟨y, f⟩
  · exact ⟨rfl, hEq⟩
  · exact False.elim (Bool.false_ne_true (hPresent.mpr rfl))
  · exact False.elim (Bool.false_ne_true (hPresent.mp rfl))
  · have same : g.isSome = f.isSome := (hFirst _ rfl).trans (hSecond _ rfl).symm
    obtain ⟨rfl, rest⟩ := List.cons.inj hEq
    obtain ⟨rfl, sameSuffix⟩ := option_inj (by rw [same]) rest
    exact ⟨rfl, sameSuffix⟩

private theorem level_inj {schedule : Schedule} {i : Nat} {level : Level}
    {first second : LevelDraws} {suffix otherSuffix : List F128}
    (hFirst : first.Shaped schedule i level) (hSecond : second.Shaped schedule i level)
    (hEq : first.flatten ++ suffix = second.flatten ++ otherSuffix) :
    first = second ∧ suffix = otherSuffix := by
  simp only [LevelDraws.flatten, List.append_assoc] at hEq
  obtain ⟨seeds, hEq⟩ :=
    seeds_inj (hFirst.lam.trans hSecond.lam.symm) hFirst.gam hSecond.gam hEq
  obtain ⟨rounds, hEq⟩ :=
    rounds_inj (hFirst.rounds.trans hSecond.rounds.symm) hFirst.forms hSecond.forms hEq
  obtain ⟨points, hEq⟩ := array_inj (hFirst.points.trans hSecond.points.symm) hEq
  obtain ⟨words, sameSuffix⟩ := array_inj (hFirst.words.trans hSecond.words.symm) hEq
  exact ⟨by cases first; cases second; congr, sameSuffix⟩

/-- A schedule splits a flat list of draws in only one way, even when more draws follow. Take
two draw groups with the counts `schedule` fixes. Suppose their flat lists agree after
appending `suffix` and `otherSuffix`. Then the groups are equal, and so are the suffixes. Both shape
hypotheses are needed: the counts decide where each step's draws end. -/
theorem Draws.flatten_inj {schedule : Schedule} {draws otherDraws : Draws}
    {suffix otherSuffix : List F128} (hDraws : draws.Shaped schedule)
    (hOtherDraws : otherDraws.Shaped schedule)
    (hEq : draws.flatten ++ suffix = otherDraws.flatten ++ otherSuffix) :
    draws = otherDraws ∧ suffix = otherSuffix := by
  simp only [Draws.flatten, List.cons_append, List.cons.injEq, List.append_assoc] at hEq
  obtain ⟨alpha, hEq⟩ := hEq
  obtain ⟨gamma, hEq⟩ := option_inj (hDraws.gamma₀.trans hOtherDraws.gamma₀.symm) hEq
  have sizes : draws.levels.toList.length = otherDraws.levels.toList.length := by
    simp [hDraws.levels, hOtherDraws.levels]
  obtain ⟨levels, hEq⟩ := flatMap_inj sizes (by
    intro i hi hj rest otherRest
    have bound : i < schedule.levels.size := by simpa [hDraws.levels] using hi
    simp only [Array.getElem_toList]
    exact level_inj (hDraws.level i bound) (hOtherDraws.level i bound)) hEq
  obtain ⟨closing, sameSuffix⟩ := array_inj (hDraws.closing.trans hOtherDraws.closing.symm) hEq
  rw [Array.toList_inj] at levels
  exact ⟨by cases draws; cases otherDraws; congr, sameSuffix⟩

/-- Take draws with the counts a valid schedule fixes. Their final point has $\mu$ coordinates: one
per fold round and one per closing round. Validity gives the count $\mu$ through
`Schedule.valid_total`. The shape gives one challenge per round. -/
theorem Draws.point_size {schedule : Schedule} {draws : Draws} (hValid : schedule.valid)
    (hDraws : draws.Shaped schedule) : draws.point.size = schedule.mu := by
  have counts :
      draws.levels.toList.map (fun level => level.rounds.size) =
        schedule.levels.toList.map Level.k := by
    apply List.ext_getElem (by simp [hDraws.levels])
    intro i hi hj
    simp only [List.getElem_map, Array.getElem_toList]
    exact (hDraws.level i (by simpa using hj)).rounds
  rw [Draws.point, Array.size_append, hDraws.closing, ← Array.length_toList, Array.toList_flatMap,
    List.length_flatMap]
  simp only [Array.length_toList, Array.size_map, counts]
  simpa only [Schedule.offset,
    List.take_of_length_le (show schedule.levels.toList.length ≤ schedule.levels.size by simp)]
    using Schedule.valid_total hValid

end BinaryJoltQed.Verifier.Whir
