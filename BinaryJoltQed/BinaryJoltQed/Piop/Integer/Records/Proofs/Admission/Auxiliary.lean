import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Payload
import BinaryJoltQed.Piop.Integer.Records.Defs.Front

/-!
# Aligned partial tables of the sparse plan

The verifier places the partial tables consecutively. Each nonterminal step at
least halves the table size, so every earlier table has a size divisible by the
size of the current one.

## Main definitions

* `SparsePlan.offset` sums the sizes of the preceding tables.
* `SparsePlan.variableCount` includes the commitment's minimum row and column counts.

## Main results

* `sparse_geometry` proves the alignment and capacity checks for the selected schedule.
-/

namespace BinaryJoltQed.Piop.Integer.Records

open private ExponentModel.shrinks ExponentModel.payload_fits from
  BinaryJoltQed.Piop.Integer.Exponent.Proofs.Payload

/-- The table dimensions decrease through the last scheduled partial. -/
private theorem later_width {inputLogBits : ℕ} (schedule : ExponentSchedule inputLogBits)
    {earlier later : ℕ} (ordered : earlier ≤ later) (live : later ≤ schedule.nonterminalCount) :
    schedule.logBits later ≤ schedule.logBits earlier := by
  induction ordered with
  | refl => exact le_rfl
  | @step level _ previous =>
    exact (Nat.le_of_succ_le (ExponentModel.shrinks schedule level live)).trans
      (previous (Nat.le_of_succ_le live))

/-- A nonempty auxiliary commitment uses the same dimension in the sparse and
exponent arguments. The commitment has at least one row coordinate even when
the first partial fits in one sheet row.
`crates/binary-jolt-verifier/src/bitz/auxiliary/mod.rs::AuxSource::new` -/
theorem SparsePlan.variableCount_eq_payloadLog (sparse : SparsePlan)
    (live : 0 < sparse.schedule.nonterminalCount) :
    sparse.variableCount = sparse.schedule.payloadLog := by
  simp only [SparsePlan.variableCount, SparsePlan.capacity, ite_eq_right live.ne',
    Option.getD_some, ExponentSchedule.payloadLog]
  split_ifs <;> omega

/-- The offset of each table is a multiple of its size, including the first table
at offset zero. -/
private theorem table_aligned (sparse : SparsePlan) (level : Fin sparse.schedule.nonterminalCount) :
    sparse.offset level % 2 ^ sparse.schedule.logBits (level.val + 1) = 0 := by
  apply Nat.mod_eq_zero_of_dvd
  unfold SparsePlan.offset
  refine Finset.dvd_sum fun earlier member => Nat.pow_dvd_pow _ ?_
  exact later_width sparse.schedule (Nat.succ_le_succ (Finset.mem_range.mp member).le) level.isLt

/-- The last bit of each live partial lies within the physical commitment. -/
private theorem table_inside (sparse : SparsePlan) (level : Fin sparse.schedule.nonterminalCount) :
    sparse.offset level + 2 ^ sparse.schedule.logBits (level.val + 1) ≤
      2 ^ sparse.variableCount := by
  rw [sparse.variableCount_eq_payloadLog (Nat.zero_lt_of_lt level.isLt)]
  have positive := Nat.two_pow_pos (sparse.schedule.logBits (level.val + 1))
  have last := ExponentModel.payload_fits sparse.schedule level.val level.isLt
    (2 ^ sparse.schedule.logBits (level.val + 1) - 1) (by omega)
  change sparse.schedule.auxiliaryOffset level.val + _ ≤ _
  omega

-- CHECK: crates/binary-jolt-verifier/src/bitz/prepared.rs::ArithmeticShape::from_schedule
-- constructs the auxiliary geometry from the selected levels. `selected_sparse` supplies
-- the root capacity and `table_aligned` and `table_inside` verify every table interval.
/-- The selected layout and row bounds suffice for sparse admission. The root
capacity fixes the auxiliary commitment and the schedule fixes every table offset.
`crates/binary-jolt-verifier/src/bitz/plan/geometry.rs::Levels::aux_layout`,
`crates/binary-jolt-verifier/src/bitz/auxiliary/reduce.rs::term_table` -/
theorem sparse_geometry (sparse : SparsePlan) (layout : sparse.layout.Admitted)
    (fit : sparse.SharedRowsFit) (bits : sparse.layout.logBits ≤ 36)
    (rows : sparse.schedule.maxRowLog ≤ 12) (capacity : sparse.rootCapacity = sparse.capacity) :
    sparse.Admitted := by
  refine ⟨layout, fit, bits, rows, capacity, ?_, ?_⟩
  · by_cases empty : sparse.schedule.nonterminalCount = 0
    · simp [SparsePlan.variableCount, SparsePlan.capacity, empty]
    have live := Nat.pos_of_ne_zero empty
    have smaller := ExponentModel.shrinks sparse.schedule 0 live
    change sparse.schedule.logBits 1 + 1 ≤ sparse.layout.logBits at smaller
    rw [sparse.variableCount_eq_payloadLog live, ExponentSchedule.payloadLog]
    split <;> omega
  · intro level
    have inside := table_inside sparse level
    refine ⟨?_, table_aligned sparse level, inside⟩
    exact (Nat.pow_le_pow_iff_right (by decide : 1 < 2)).mp
      ((Nat.le_add_left _ _).trans inside)

end BinaryJoltQed.Piop.Integer.Records
