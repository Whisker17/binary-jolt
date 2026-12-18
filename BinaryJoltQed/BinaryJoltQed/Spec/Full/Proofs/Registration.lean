import Mathlib.Data.Nat.Log
import Mathlib.Data.Nat.Size
import BinaryJoltQed.Spec.Full.Defs.Registration

/-!
# Facts about registrations

The executable bit helpers agree with the Mathlib logarithms, and an exponent mask holds exactly
its range. The record-type IDs are a bijection onto `[0, 29)`, and the family codes of a
configuration increase. The Node row is a valid registration on the route `AdvisedSingle`.

## Main results

* `bitWidth_eq_size`, `clog2_eq_clog`, `maskContains_exponentMask`: the bit helpers.
* `RecordType.ofId_id`, `RecordType.id_lt`, `RecordType.id_injective`: the record-type IDs.
* `familyCodes_sorted`: the catalogue order of the families.
* `nodeFields_valid`, `nodeFields_route`: the Node row.
-/

namespace BinaryJoltQed.Full

open Bytecode

/-- `bitWidth` is the binary length `Nat.size`. -/
theorem bitWidth_eq_size (n : ℕ) : bitWidth n = n.size := by
  by_cases hn : n = 0
  · subst n; rfl
  rw [bitWidth, ite_eq_right hn, Nat.log2_eq_log_two]
  exact le_antisymm (Nat.lt_size.mpr (Nat.pow_log_le_self 2 hn))
    (Nat.size_le.mpr (Nat.lt_pow_of_log_lt (by decide) (Nat.lt_succ_self _)))

/-- `clog2` is the ceiling logarithm `Nat.clog 2`. -/
theorem clog2_eq_clog (n : ℕ) : clog2 n = Nat.clog 2 n := by
  rw [clog2, bitWidth_eq_size]
  apply eq_of_forall_ge_iff
  intro k
  rw [Nat.size_le, Nat.clog_le_iff_le_pow (by decide : 1 < 2)]
  have := Nat.two_pow_pos k
  omega

/-- A capacity of `B` records has `2^clog2 B` ranks, at least `B`. -/
theorem le_two_pow_clog2 (n : ℕ) : n ≤ 2 ^ clog2 n := by
  rw [clog2_eq_clog]
  exact Nat.le_pow_clog (by decide) n

/-- The mask of the exponents from `minimum` to `maximum` contains exactly that range. -/
theorem maskContains_exponentMask {minimum maximum bits : ℕ} (h : maximum < 64) :
    maskContains (exponentMask minimum maximum) bits = true ↔
      minimum ≤ bits ∧ bits ≤ maximum := by
  unfold maskContains exponentMask
  split
  · simp; omega
  · have factor : 2 ^ (maximum + 1) - 2 ^ minimum =
        2 ^ minimum * (2 ^ (maximum + 1 - minimum) - 1) := by
      rw [Nat.mul_sub, ← pow_add, Nat.add_sub_of_le (by omega), Nat.mul_one]
    rw [factor, Nat.testBit_two_pow_mul, Nat.testBit_two_pow_sub_one]
    simp only [Bool.and_eq_true, decide_eq_true_eq]
    omega

/-- Decoding the ID of a record type returns the type. -/
theorem RecordType.ofId_id (type : RecordType) : RecordType.ofId type.id = some type := by
  cases type <;> (try rename_i i; fin_cases i) <;> rfl

/-- Every record-type ID is below 29. -/
theorem RecordType.id_lt (type : RecordType) : type.id < 29 := by
  rcases type with _ | ⟨_ | _⟩ | _ | _ | _ | i | i <;> simp [RecordType.id] <;> omega

/-- Distinct record types have distinct IDs. -/
theorem RecordType.id_injective : Function.Injective RecordType.id := by
  intro a b h
  have := congrArg RecordType.ofId h
  simpa [RecordType.ofId_id] using this

/-- The family codes of a configuration strictly increase. -/
theorem familyCodes_sorted (cfg : Configuration) : (familyCodes cfg).Pairwise (· < ·) := by
  obtain ⟨a, b, c, d, e, f⟩ := cfg
  cases a <;> cases b <;> cases c <;> cases d <;> cases e <;> cases f <;> decide

/-- The Node row passes every registration check. -/
theorem nodeFields_valid : nodeFields.Valid := by
  unfold Registration.Valid; decide

/-- The Node row has the route `AdvisedSingle`. -/
theorem nodeFields_route : nodeFields.route = some .advisedSingle := by
  rfl

/-- The Node row supports single advice. -/
theorem nodeFields_supportsSingleAdvice : nodeFields.supportsSingleAdvice = true := by
  rw [Registration.supportsSingleAdvice, nodeFields_route]

/-- The Node row requires advice. -/
theorem nodeFields_requiresAdvice : nodeFields.requiresAdvice = true := by
  rw [Registration.requiresAdvice, nodeFields_route]; rfl

/-- The Node row is the `AdvisedSingle` row. -/
theorem nodeFields_isAdvisedSingle : nodeFields.isAdvisedSingle = true := by
  rfl

/-- The Node row rejects continuation chunks. -/
theorem nodeFields_permitsChunkRoles : nodeFields.permitsChunkRoles = false := by
  rfl

end BinaryJoltQed.Full
