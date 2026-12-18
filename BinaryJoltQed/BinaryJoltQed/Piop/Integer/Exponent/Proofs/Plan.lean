import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Integer.Exponent.Defs.Ledger

/-!
# Reading the admitted chain back as an exponent schedule

The exponent schedule reconstructed from an admitted plan has the same column, slot and row
dimensions as the plan.
-/

namespace BinaryJoltQed.Piop.Integer

open ExponentSchedule Spec

open private checkedSchedule from BinaryJoltQed.Spec.Defs.Plan

/-- The protocol parser uses the same terminal level and the same row exponents as
the checked chain. The level equality supplies its final check on the bit counts. -/
private theorem ofPlan_of_checked (plan : BitzPlan) (schedule : ExponentSchedule plan.logBits)
    (checked : checkedSchedule plan.logBits (plan.levels.map BitzLevel.rows) = some schedule)
    (levels : exponentLevels schedule = plan.levels) : ofPlan? plan = some schedule := by
  have dimensions : schedule.nonterminalCount = plan.levels.length - 1 ∧
      schedule.logRows = fun level => (plan.levels.map BitzLevel.rows).getD level 0 := by
    simp only [checkedSchedule, List.length_map] at checked
    split at checked <;> try contradiction
    split at checked <;> try contradiction
    cases Option.some.inj checked
    refine ⟨rfl, ?_⟩
    funext level
    rw [List.getD_eq_getElem?_getD]
  have rowAt (level : ℕ) : schedule.logRows level =
      (plan.levels.map BitzLevel.rows).getD level 0 := congrFun dimensions.2 level
  have rows := And.intro schedule.logRows_pos
    (And.intro schedule.logRows_le schedule.nonterminal_admitted)
  simp only [ofPlan?, ← dimensions.1, ← dimensions.2, ← rowAt, dif_pos rows]
  split
  · rfl
  · rename_i mismatch
    exact (mismatch levels).elim

/-- The ledger and the protocol recover the same schedule. The ledger checks both the
level dimensions and the rank used to select the table of primes. -/
theorem schedule_of_admitted (plan : BitzPlan) (admitted : plan.toExponentSchedule.isSome) :
    ∃ schedule : ExponentSchedule plan.logBits,
      plan.toExponentSchedule = some schedule ∧ ofPlan? plan = some schedule ∧
      schedule.planLevels = plan.levels ∧ schedule.maxRowLog = plan.maxRows := by
  obtain ⟨schedule, parsed⟩ := Option.isSome_iff_exists.mp admitted
  refine ⟨schedule, parsed, ?_⟩
  simp only [BitzPlan.toExponentSchedule, Option.bind_eq_bind, Option.bind_eq_some_iff,
    Option.pure_def, Option.some.injEq] at parsed
  obtain ⟨selected, checked, _, accepted, same⟩ := parsed
  subst schedule
  have valid : exponentLevels selected = plan.levels ∧ selected.maxRowLog = plan.maxRows := by
    by_contra invalid
    simp [guard, invalid] at accepted
  exact ⟨ofPlan_of_checked plan selected checked valid.1, valid.1, valid.2⟩

/-- Taking the maximum of a list ignores order and repeated entries. -/
private theorem fold_max (l : List ℕ) (f : ℕ → ℕ) :
    (l.map f).foldr max 0 = l.toFinset.sup f := by
  induction l with
  | nil => simp
  | cons a l ih => simp [ih, Finset.sup_insert]

/-- Mapping the schedule back to the plan preserves all three batch dimensions.
The maximum row exponent in the plan comes from its prime rank. -/
theorem schedule_geometry (plan : BitzPlan) (schedule : ExponentSchedule plan.logBits)
    (levels : schedule.planLevels = plan.levels) (rank : schedule.maxRowLog = plan.maxRows) :
    schedule.maxColumnLog = (plan.levels.map fun level => level.vars - level.rows).foldr max 0 ∧
    schedule.slotLog = Nat.size (2 * plan.levels.length - 2) ∧
    schedule.rowLog = (let rows := if 1 < plan.levels.length then max plan.maxRows 7 else plan.maxRows
                       rows + rows % 2) := by
  have count : plan.levels.length = schedule.nonterminalCount + 1 := by
    rw [← levels]
    simp [planLevels, levelCount]
  have indices : (List.range schedule.levelCount).toFinset = Finset.range schedule.levelCount := by
    ext
    simp
  refine ⟨?_, ?_, ?_⟩
  · simp [← levels, planLevels, Function.comp_def, fold_max, maxColumnLog, indices] <;> rfl
  · unfold slotLog slotCount
    rw [count]
    exact congrArg Nat.size (by omega)
  · simp only [count, ← rank, rowLog, partialRowLog, Nat.lt_add_one_iff, Nat.succ_le_iff]

end BinaryJoltQed.Piop.Integer
