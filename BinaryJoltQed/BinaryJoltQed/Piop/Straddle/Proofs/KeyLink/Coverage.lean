import BinaryJoltQed.Piop.Straddle.KeyLink

/-!
# Class coverage

The coverage identity forces, at every cycle, the number of live records that point at it to
have the parity of the straddle bit. A straddling cycle is therefore covered by an odd number of
records, at least one, and a cycle that does not straddle by an even number. With the pair link
and base words below $2^{61}$, every record that covers a cycle names the same family, class and
base word (`KeyAgrees.unique`). Equal keys alone do not give the covering records a common
update: their increments also depend on their old pairs, which the value equations and the
authenticated RAM history fix.

The field's characteristic enters through the hypothesis that every element is its own
negative.

## Main results

* `coverage_parity`: the covering count has the parity of the straddle bit.
* `covered_of_straddling`: a straddling cycle has a covering record.
-/

namespace BinaryJoltQed.Piop.Straddle

open scoped BigOperators
open BinaryJoltQed.Piop.VirtualOperands (RecordTable)

variable {F : Type} [Field F]

/-- **Coverage parity.** In characteristic two, the coverage identity makes the number of live
records at each cycle odd exactly when the cycle straddles. -/
theorem coverage_parity (two : ∀ x : F, x + x = 0) {logT : ℕ} {straddling : ℕ → Bool}
    {tables : List RecordTable} (covers : CoverageHolds F logT straddling tables) :
    ∀ j < 2 ^ logT, (tables.map fun T => coverCount T j).sum % 2 = (straddling j).toNat := by
  intro j hj
  haveI : CharP F 2 := (CharP.charP_iff_prime_eq_zero Nat.prime_two).mpr (by
    rw [Nat.cast_ofNat, ← one_add_one_eq_two, two])
  have counts : (tables.map fun T => countTable T j).sum = (boolF (straddling j) : F) :=
    add_left_cancel ((covers j hj).trans (two _).symm)
  have bit : (boolF (straddling j) : F) = (straddling j).toNat := by
    cases straddling j <;> simp [boolF]
  have cast : ((tables.map fun T => coverCount T j).sum : F) = (straddling j).toNat := by
    simpa only [Nat.cast_list_sum, List.map_map, Function.comp_def, coverCount,
      countTable, pushWeight, RecordTable.push, Finset.sum_boole] using counts.trans bit
  exact ((CharP.cast_eq_iff_mod_eq F 2).mp cast).trans
    (Nat.mod_eq_of_lt (by cases straddling j <;> decide))

/-- **Class coverage.** In characteristic two, every straddling cycle is the cycle of some live
record of some family. -/
theorem covered_of_straddling (two : ∀ x : F, x + x = 0) {logT : ℕ} {straddling : ℕ → Bool}
    {tables : List RecordTable} (covers : CoverageHolds F logT straddling tables) {j : ℕ}
    (hj : j < 2 ^ logT) (straddles : straddling j = true) :
    ∃ T ∈ tables, ∃ g < T.live, T.pointer g = j := by
  have parity := coverage_parity two covers j hj
  by_contra missing
  have zero : (tables.map fun T => coverCount T j).sum = 0 := by
    apply List.sum_eq_zero
    rw [List.forall_mem_map]
    intro T hT
    apply Finset.card_eq_zero.mpr
    exact Finset.filter_eq_empty_iff.mpr fun {g} hg eq =>
      missing ⟨T, hT, g, Finset.mem_range.mp hg, eq⟩
  simp [zero, straddles] at parity

end BinaryJoltQed.Piop.Straddle
