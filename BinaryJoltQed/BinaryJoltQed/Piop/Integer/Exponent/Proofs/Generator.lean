module

public import CompPoly.Fields.Binary.BF128Ghash.Impl
import Mathlib.GroupTheory.OrderOfElement
import all CompPoly.Data.Polynomial.RabinCertificateBinarySparse
import Mathlib.Tactic.Primality

/-!
# A certificate for the order of the GHASH polynomial generator

The polynomial coordinate $X$ has multiplicative order $2^{128}-1$ in the GHASH field.
-/

namespace BinaryJoltQed.Piop.Integer

open BF128Ghash BinaryField CompPoly.RabinCert.BinarySparse

local notation "generator" => (ofBitVec 2)

set_option exponentiation.threshold 1024 in
/-- The spread operation inserts exactly the zeros in a carry-less square. -/
private theorem spread_eq_square {x : ℕ} (hx : x < 2 ^ 128) :
    spreadBits x = carryLessMulNat x x 128 := by
  refine Nat.eq_of_testBit_eq fun i => ?_
  rw [testBit_spreadBits (hx.trans_le (Nat.pow_le_pow_right (by decide) (by decide))),
    testBit_carryLessMulNat_self hx]
  by_cases hi : i < 2048
  · simp [hi]
  · simp [testBit_lt_two_pow_of_le hx (show 128 ≤ i / 2 by omega)]

/-- Square and append one exponent bit by multiplying by X if the bit is set. -/
private def appendBit (x : ℕ) (bit : ℕ) : ℕ :=
  forceNat (Fast.ghashReduceNat (spreadBits x)) fun y =>
    if bit = 1 then Fast.ghashReduceNat (y <<< 1) else y

/-- Evaluate the low bits of the exponent from most significant to least significant. -/
private def powerWord : ℕ → ℕ → ℕ
  | 0, _ => 1
  | k + 1, n => forceNat (powerWord k (n / 2)) fun x => appendBit x (n % 2)

/-- The coordinate word of multiplication by X is reduction after one left shift. -/
private theorem mul_generator_word (a : ConcreteBF128Ghash) :
    (generator * a).toBitVec.toNat = Fast.ghashReduceNat (a.toBitVec.toNat <<< 1) := by
  rw [toBitVec_mul, toNat_reduce_clMul, toNat_clMul, show (ofBitVec 2).toBitVec.toNat = 2 by rfl,
    carryLessMulNat_of_lt 2 _ (show 2 < 2 ^ 2 by decide) (show 2 ≤ 128 by decide)]
  simp [carryLessMulNat_succ, Nat.testBit]

/-- The coordinate evaluator computes exponentiation for any fitting exponent. -/
private theorem powerWord_eq (k n : ℕ) (hn : n < 2 ^ k) :
    powerWord k n = (generator ^ n).toBitVec.toNat := by
  induction k generalizing n with
  | zero =>
    rw [show n = 0 by simpa using hn, pow_zero]
    rfl
  | succ k ih =>
    rw [pow_succ] at hn
    rw [powerWord, forceNat_eq, ih _ (Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm])),
      appendBit, forceNat_eq, spread_eq_square (BitVec.isLt _), ← toNat_clMul,
      ← toNat_reduce_clMul, ← toBitVec_mul, ← pow_add]
    split
    · rw [← mul_generator_word, ← pow_succ', show n / 2 + n / 2 + 1 = n by omega]
    · rw [show n / 2 + n / 2 = n by omega]

/-- The prime factors of the size of the multiplicative group. -/
private def factors : List ℕ := [3, 5, 17, 257, 641, 65537, 6700417, 274177, 67280421310721]

/-- Lucas certificates for the larger Fermat factors. -/
private theorem factors_prime : ∀ p ∈ factors, Nat.Prime p := by
  simp only [factors, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true]
  refine ⟨by primality, by primality, by primality, by primality, by primality, ?_, ?_, ?_, ?_⟩
  · primality (cert := .witnesses [.lucas { root := 3, primeFactors := [2] }])
  · primality (cert := .witnesses [
      .lucas { root := 5, primeFactors := [2, 3, 17449] },
      .lucas { root := 14, primeFactors := [2, 3, 727] }])
  · primality (cert := .witnesses [.lucas { root := 5, primeFactors := [2, 3, 7, 17] }])
  · primality (cert := .witnesses [
      .lucas { root := 3, primeFactors := [2, 5, 47, 373, 2998279] },
      .lucas { root := 3, primeFactors := [2, 3, 166571] },
      .lucas { root := 2, primeFactors := [2, 5, 16657] },
      .lucas { root := 5, primeFactors := [2, 3, 347] }])

/-- Kernel verification of all nine proper-power tests. -/
private theorem powers_ne_one :
    factors.all (fun p => powerWord 128 ((2 ^ 128 - 1) / p) != 1) = true := by
  decide +kernel

/-- The GHASH polynomial coordinate X generates the nonzero field elements. -/
public theorem ghash_order :
    orderOf (ofBitVec 2) = 2 ^ 128 - 1 := by
  have hpow : (ofBitVec 2) ^ (2 ^ 128 - 1 : ℕ) = 1 := by
    apply toBitVec_injective
    apply BitVec.eq_of_toNat_eq
    rw [← powerWord_eq 128 _ (by decide), toBitVec_one]
    decide +kernel
  apply orderOf_eq_of_pow_and_pow_div_prime hpow
  intro p hp hd
  rw [show 2 ^ 128 - 1 = factors.prod by decide] at hd
  obtain ⟨q, hq, hpq⟩ := hp.prime.dvd_prod_iff.mp hd
  obtain rfl := (Nat.prime_dvd_prime_iff_eq hp (factors_prime q hq)).mp hpq
  have check := bne_iff_ne.mp (List.all_eq_true.mp powers_ne_one p hq)
  rw [powerWord_eq _ _ ((Nat.div_le_self _ _).trans_lt (by decide : 2 ^ 128 - 1 < 2 ^ 128))] at check
  intro heq
  rw [heq] at check
  exact check rfl

end BinaryJoltQed.Piop.Integer
