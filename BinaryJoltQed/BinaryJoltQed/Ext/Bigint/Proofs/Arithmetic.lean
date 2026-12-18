import BinaryJoltQed.Ext.Bigint.Defs

/-!
# The Xbigint arithmetic

`mulmod` returns an integer below every positive modulus. For a modulus larger than 1,
`invmod_eq_some_iff` proves that `invmod` returns the inverse as an integer below the modulus.
`invmod_eq_none_iff` proves that it then fails exactly when no inverse exists.
`toNat_ofNat` and `ofNat_toNat` prove that four words represent every integer below `2^256` once.
-/

namespace BinaryJoltQed.Ext.Bigint

open Rv64i (Word)

/-- Four words represent an integer below `2^256`. -/
theorem toNat_lt (v : Vector Word 4) : toNat v < 2 ^ 256 := by
  have h0 := v[0].isLt
  have h1 := v[1].isLt
  have h2 := v[2].isLt
  have h3 := v[3].isLt
  unfold toNat
  omega

/-- Writing an integer below `2^256` as four words keeps its value. -/
theorem toNat_ofNat {n : ℕ} (h : n < 2 ^ 256) : toNat (ofNat n) = n := by
  simp only [toNat, ofNat, Vector.getElem_ofFn, BitVec.toNat_ofNat]
  omega

/-- The words of the integer that `v` represents are `v`. -/
theorem ofNat_toNat (v : Vector Word 4) : ofNat (toNat v) = v := by
  have h0 := v[0].isLt
  have h1 := v[1].isLt
  have h2 := v[2].isLt
  have h3 := v[3].isLt
  apply Vector.ext
  intro i hi
  apply BitVec.eq_of_toNat_eq
  simp only [ofNat, toNat, Vector.getElem_ofFn, BitVec.toNat_ofNat]
  match i, hi with
  | 0, _ | 1, _ | 2, _ | 3, _ => omega

variable {p a b c : ℕ}

/-- The product is below a positive modulus. -/
theorem mulmod_lt (hp : 0 < p) : mulmod p a b < p := Nat.mod_lt _ hp

/-- The result is congruent to the product of the operands. -/
theorem mulmod_modEq : mulmod p a b ≡ a * b [MOD p] := Nat.mod_modEq _ _

/-- For `p > 1`, `invmod` returns `c` exactly when `c` is below the modulus and `c * b` is 1
modulo `p`. -/
theorem invmod_eq_some_iff (hp : 1 < p) : invmod p b = some c ↔ c < p ∧ c * b ≡ 1 [MOD p] := by
  have : NeZero p := ⟨by omega⟩
  unfold invmod
  constructor
  · intro h
    split at h
    case isFalse => cases h
    case isTrue hb =>
    cases h
    refine ⟨ZMod.val_lt _, ?_⟩
    rw [← ZMod.natCast_eq_natCast_iff, Nat.cast_mul, ZMod.natCast_zmod_val, mul_comm,
      ZMod.coe_mul_inv_eq_one b hb, Nat.cast_one]
  · rintro ⟨hc, h⟩
    have hb : b.Coprime p := Nat.coprime_of_mul_modEq_one c (by rwa [mul_comm])
    rw [← ZMod.natCast_eq_natCast_iff, Nat.cast_mul, Nat.cast_one] at h
    have hi : ((b : ZMod p)⁻¹) = c := by
      calc ((b : ZMod p)⁻¹) = (c * b) * (b : ZMod p)⁻¹ := by rw [h, one_mul]
        _ = c := by rw [mul_assoc, ZMod.coe_mul_inv_eq_one b hb, mul_one]
    simp [hb, hi, ZMod.val_cast_of_lt hc]

/-- For `p > 1`, `invmod` fails exactly when no integer is an inverse of the operand. -/
theorem invmod_eq_none_iff (hp : 1 < p) : invmod p b = none ↔ ∀ c, ¬ c * b ≡ 1 [MOD p] := by
  constructor
  · intro h c hc
    have : c % p < p := Nat.mod_lt _ (by omega)
    have := (invmod_eq_some_iff hp).mpr ⟨this, ((Nat.mod_modEq c p).mul_right b).trans hc⟩
    rw [h] at this
    cases this
  · intro h
    cases hi : invmod p b with
    | none => rfl
    | some c => exact absurd ((invmod_eq_some_iff hp).mp hi).2 (h c)

/-- `invmod` fails exactly when the operand and the modulus have a common factor. -/
theorem invmod_eq_none_iff_not_coprime : invmod p b = none ↔ ¬ b.Coprime p := by
  simp [invmod]

/-- `invmod` fails exactly when the residue of the operand is not a unit. -/
theorem invmod_eq_none_iff_not_isUnit : invmod p b = none ↔ ¬ IsUnit (b : ZMod p) := by
  rw [invmod_eq_none_iff_not_coprime, ZMod.isUnit_iff_coprime]

end BinaryJoltQed.Ext.Bigint
