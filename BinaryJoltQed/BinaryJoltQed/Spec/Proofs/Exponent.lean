import BinaryJoltQed.Spec.Statements.Exponent
import Batteries.Tactic.OpenPrivate

/-!
# Recovery of the selected exponent schedule

## Main definitions

* `RecoversSchedule` records successful conversion with the selected levels and rank.

## Main results

* `exponentSchedule_of_admission` recovers the schedule at the selected rank.
-/

namespace BinaryJoltQed.Spec

open Piop.Integer
open Piop.Integer.Records (MLayout)
open private checkedSchedule levelChains Candidate Candidate.plan priceSchedule bestSchedule
  from BinaryJoltQed.Spec.Defs.Plan

/-- Conversion recovers the levels and prime rank stored in the plan. -/
private def RecoversSchedule (plan : BitzPlan) : Prop :=
  ∃ schedule : ExponentSchedule plan.logBits,
    plan.toExponentSchedule = some schedule ∧ exponentLevels schedule = plan.levels ∧
      schedule.maxRowLog = plan.maxRows

/-- Reading back the rows of a checked chain recovers the entire input list. -/
private theorem rows_of_checkedSchedule {bits : ℕ} {rows : List ℕ}
    {schedule : ExponentSchedule bits} (hChecked : checkedSchedule bits rows = some schedule) :
    (exponentLevels schedule).map BitzLevel.rows = rows := by
  simp only [checkedSchedule] at hChecked
  split at hChecked <;> try contradiction
  rename_i hRows
  split at hChecked <;> try contradiction
  cases Option.some.inj hChecked
  have hLength : rows.length - 1 + 1 = rows.length := by
    cases rows with
    | nil => simp at hRows
    | cons => simp
  apply List.ext_getElem
  · simpa only [exponentLevels, List.length_map, List.length_range,
      ExponentSchedule.levelCount] using hLength
  · intro i _ hi
    simp only [exponentLevels, List.getElem_map, List.getElem_range, List.getElem?_eq_getElem hi,
      Option.getD_some]

/-- A frontier schedule passes the same row checks when read back from its levels. -/
private theorem checkedSchedule_of_mem_levelChains {bits : ℕ} {schedule : ExponentSchedule bits}
    (hChain : schedule ∈ levelChains bits) :
    checkedSchedule bits ((exponentLevels schedule).map BitzLevel.rows) = some schedule := by
  obtain ⟨_, _, hChecked⟩ := List.mem_filterMap.mp hChain
  rwa [rows_of_checkedSchedule hChecked]

/-- Pricing stores the chain's levels and its positive maximum row exponent minus one. -/
private theorem recoversSchedule_of_priceSchedule {kind : BitzLayout} {layout : MLayout}
    {schedule : ExponentSchedule layout.logBits} {candidate : Candidate}
    (hChain : schedule ∈ levelChains layout.logBits)
    (hPrice : priceSchedule kind layout schedule = some candidate) :
    RecoversSchedule (Candidate.plan candidate) := by
  unfold priceSchedule at hPrice
  obtain ⟨_, hGuard, hTable⟩ := Option.bind_eq_some_iff.mp hPrice
  have hPositive : 0 < schedule.maxRowLog := by
    by_contra h
    simp [guard, h] at hGuard
  split at hTable <;> try contradiction
  simp only [Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def, Option.some.injEq]
    at hTable
  obtain ⟨prime, _, costs, _, _, _, rfl⟩ := hTable
  have hRank := Nat.sub_add_cancel hPositive
  refine ⟨schedule, ?_, rfl, hRank.symm⟩
  simp [BitzPlan.toExponentSchedule, checkedSchedule_of_mem_levelChains hChain,
    BitzPlan.maxRows, hRank, guard]

/-- Sorting chooses one of the candidates successfully priced on the frontier. -/
private theorem recoversSchedule_of_bestSchedule {kind : BitzLayout} {layout : MLayout}
    {plan : BitzPlan} (hBest : bestSchedule kind layout = some plan) :
    RecoversSchedule plan := by
  obtain ⟨candidate, hHead, rfl⟩ := Option.map_eq_some_iff.mp hBest
  have hCandidate := List.mem_mergeSort.mp (List.mem_of_head? hHead)
  obtain ⟨schedule, hChain, hPrice⟩ := List.mem_filterMap.mp hCandidate
  exact recoversSchedule_of_priceSchedule hChain hPrice

/-- Every admitted BitZ plan gives the protocol its selected levels and prime rank. -/
theorem exponentSchedule_of_admission : ExponentScheduleOfAdmission := by
  intro counts plan hAdmitted
  have hSelected : selectedPlan counts = some plan := of_decide_eq_true hAdmitted
  unfold selectedPlan at hSelected
  obtain ⟨_, _, hBounded⟩ := Option.bind_eq_some_iff.mp hSelected
  obtain ⟨_, _, hLayout⟩ := Option.bind_eq_some_iff.mp hBounded
  dsimp only at hLayout
  split at hLayout
  · rename_i primary hPrimary
    cases Option.some.inj hLayout
    exact recoversSchedule_of_bestSchedule hPrimary
  · obtain ⟨_, _, hShared⟩ := Option.bind_eq_some_iff.mp hLayout
    exact recoversSchedule_of_bestSchedule hShared

end BinaryJoltQed.Spec
