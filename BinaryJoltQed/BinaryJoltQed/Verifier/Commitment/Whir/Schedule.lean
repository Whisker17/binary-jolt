import BinaryJoltQed.Verifier.Commitment.Whir.Defs.Lookup

/-!
# Schedule dimension laws

A valid schedule accounts for every variable of the committed table exactly once. The levels
fold $\sum_i k_i$ variables and the closing rounds fold the remaining $\mathrm{res}$, for a
total of $\mu$. After the first $i + 1$ levels, exactly $c_i$ variables remain. This module
proves these laws from `Schedule.valid`. It also proves that the public lookup returns a valid
schedule for every parameter set and row exponent in range. The kernel checks all 192 public
schedules by evaluation.

## Main results

* `Schedule.valid_pos`: a valid schedule has a level.
* `Schedule.valid_offset`: after level $i$, $c_i$ variables remain.
* `Schedule.valid_total`: the levels and the closing rounds fold $\mu$ variables.
* `publicTrace_exists`: the lookup succeeds for every trace set and row exponent in range.
* `publicTrace_valid`: every schedule the lookup returns is valid and has the requested row
  exponent.
-/

namespace BinaryJoltQed.Verifier.Whir

private theorem levels_of_valid {schedule : Schedule} (hValid : schedule.valid) :
    validLevels schedule.levels.toList schedule.mu none schedule.res :=
  (Bool.and_eq_true_iff.mp hValid).2

/-- A valid schedule has at least one level. `Schedule.valid` calls `validLevels` with no
previous level, and that call rejects an empty list. -/
theorem Schedule.valid_pos {schedule : Schedule} (hValid : schedule.valid) :
    0 < schedule.levels.size := by
  have hLevels := levels_of_valid hValid
  rw [← Array.length_toList]
  cases hList : schedule.levels.toList with
  | nil => rw [hList] at hLevels; contradiction
  | cons => simp

private theorem level_dims {level : Level} {remaining : Nat} {previous : Option Level}
    {isLast : Bool} (hLevel : level.validAt remaining previous isLast) :
    level.k + level.c = remaining := by
  simp only [Level.validAt, Bool.and_eq_true, beq_iff_eq, and_assoc] at hLevel
  exact hLevel.1

private theorem remaining_dims {levels : List Level} {remaining closingRounds : Nat}
    {previous : Option Level} (hValid : validLevels levels remaining previous closingRounds) :
    ((levels.map Level.k).sum + closingRounds = remaining) ∧
    ∀ i (hLevel : i < levels.length),
      ((levels.take (i + 1)).map Level.k).sum + levels[i].c = remaining := by
  induction levels generalizing remaining previous with
  | nil => simp [validLevels] at hValid; simp [hValid.2]
  | cons level levels ih =>
    rw [validLevels, Bool.and_eq_true] at hValid
    obtain ⟨total, offsets⟩ := ih hValid.2
    have dims := level_dims hValid.1
    constructor
    · simp only [List.map_cons, List.sum_cons, Nat.add_assoc, total, dims]
    · intro i hLevel
      cases i with
      | zero => simpa using dims
      | succ i =>
        simp only [List.take_succ_cons, List.map_cons, List.sum_cons, List.getElem_cons_succ,
          Nat.add_assoc, offsets i (by simpa using hLevel), dims]

/-- In a valid schedule, two counts add up to $\mu$. They are the variables folded by the first
$i + 1$ levels and the $c_i$ variables of level $i$'s messages. The bound on `i` makes level `i`
exist. -/
theorem Schedule.valid_offset {schedule : Schedule} (hValid : schedule.valid) {i : Nat}
    (hLevel : i < schedule.levels.size) :
    schedule.offset (i + 1) + schedule.levels[i].c = schedule.mu := by
  exact (remaining_dims (levels_of_valid hValid)).2 i hLevel

/-- In a valid schedule, the variables folded by all levels and the $\mathrm{res}$ closing
rounds add up to $\mu$. -/
theorem Schedule.valid_total {schedule : Schedule} (hValid : schedule.valid) :
    schedule.offset schedule.levels.size + schedule.res = schedule.mu := by
  unfold Schedule.offset
  rw [List.take_of_length_le (by simp)]
  exact (remaining_dims (levels_of_valid hValid)).1

set_option maxHeartbeats 4000000 in
private theorem rows_valid : ∀ set : Fin 6, ∀ row : Fin 32,
    (traceRows[set][row]).valid ∧ (traceRows[set][row]).logRows = row.val + 1 := by
  decide +kernel

/-- The lookup finds a schedule for every trace parameter set and row exponent. The sets run from
1 through 6 and the exponents from 1 through 32. Each bound is one of the checks the lookup makes. -/
theorem publicTrace_exists {parameterSet : UInt8} {geometry : BitsGeometry}
    (hSet : 1 ≤ parameterSet.toNat ∧ parameterSet.toNat ≤ 6)
    (hRows : 1 ≤ geometry.logRows ∧ geometry.logRows ≤ 32) :
    ∃ schedule, publicTrace parameterSet geometry = some schedule := by
  simp [publicTrace, hSet.1, hSet.2, hRows.1, hRows.2]

/-- Every schedule the lookup returns is valid, has the geometry's row exponent and comes from
a trace parameter set. -/
theorem publicTrace_valid {parameterSet : UInt8} {geometry : BitsGeometry} {schedule : Schedule}
    (hLookup : publicTrace parameterSet geometry = some schedule) :
    schedule.valid ∧ schedule.logRows = geometry.logRows ∧ 1 ≤ parameterSet ∧
      parameterSet ≤ 6 := by
  unfold publicTrace at hLookup
  split at hLookup
  · rename_i bounds
    obtain rfl := Option.some.inj hLookup
    obtain ⟨hValid, hRows⟩ :=
      rows_valid ⟨parameterSet.toNat - 1, by omega⟩ ⟨geometry.logRows - 1, by omega⟩
    exact ⟨hValid, hRows.trans (Nat.sub_add_cancel bounds.2.2.1), bounds.1, bounds.2.1⟩
  · contradiction

end BinaryJoltQed.Verifier.Whir
