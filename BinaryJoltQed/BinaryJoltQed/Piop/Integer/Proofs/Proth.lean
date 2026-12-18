import BinaryJoltQed.Piop.Integer.Defs.PrimePlan
import Mathlib.NumberTheory.Fermat
import Mathlib.Tactic.Primality.Lucas

/-!
# Primality certificates for the fixed moduli

Each witness gives a power congruent to $-1$ modulo the published modulus. Every prime
factor is then $1$ modulo $2^{64}$, which rules out a factor at most the square root.
-/

namespace BinaryJoltQed.Piop.Integer

open Mathlib.Tactic.Primality

/-- A power of two in the exponent forces the least prime factor above the square root. -/
private theorem prime_of_proth_witness {q a k s : ℕ} (hq : 1 < q) (hOdd : q % 2 = 1)
    (hSize : q < (2 ^ (s + 1)) ^ 2) (hWitness : powMod a (k * 2 ^ s) q = q - 1) :
    q.Prime := by
  have hDiv : q ∣ (a ^ k) ^ (2 ^ s) + 1 := by
    rw [Nat.dvd_iff_mod_eq_zero, Nat.add_mod, ← pow_mul, ← powMod_def, hWitness,
      Nat.mod_eq_of_lt hq, Nat.sub_add_cancel hq.le, Nat.mod_self]
  have hPrime := Nat.minFac_prime hq.ne'
  have hOddFactor : q.minFac ≠ 2 := by
    intro hTwo
    have hEven := Nat.minFac_dvd q
    rw [hTwo, Nat.dvd_iff_mod_eq_zero, hOdd] at hEven
    exact Nat.one_ne_zero hEven
  obtain ⟨t, ht⟩ := Nat.pow_pow_add_primeFactors_one_lt hPrime hOddFactor
    ((Nat.minFac_dvd q).trans hDiv)
  have hOrder : 2 ^ (s + 1) ∣ q.minFac - 1 :=
    ⟨t, by rw [ht, Nat.add_sub_cancel, Nat.mul_comm]⟩
  have hLarge := Nat.le_of_dvd (Nat.sub_pos_of_lt hPrime.one_lt) hOrder
  by_contra hComposite
  exact hSize.not_ge ((Nat.pow_le_pow_left (hLarge.trans (Nat.sub_le _ _)) 2).trans
    (Nat.minFac_sq_le_self (Nat.zero_lt_of_lt hq) hComposite))

/-- The witnesses in `crates/binary-jolt-verifier/src/bitz/plan/tables.rs::PROTH_PRIMES`. -/
private def prothWitness : Fin 12 → ℕ :=
  ![5, 3, 17, 19, 5, 11, 7, 7, 3, 5, 5, 7]

/-- Each published witness certifies the fixed modulus of its row. -/
theorem publishedFixedPrime_prime : ProthPrimesPrime := by
  have hBounds : ∀ rank, 1 < fixedPrimeAt rank ∧ fixedPrimeAt rank % 2 = 1 ∧
      fixedPrimeAt rank < (2 ^ (63 + 1)) ^ 2 := by decide
  have hWitness : ∀ rank, powMod (prothWitness rank) (prothMultiplier rank * 2 ^ 63)
      (fixedPrimeAt rank) = fixedPrimeAt rank - 1 := by decide +kernel
  intro rank
  obtain ⟨hLarge, hOdd, hSize⟩ := hBounds rank
  exact prime_of_proth_witness hLarge hOdd hSize (hWitness rank)

end BinaryJoltQed.Piop.Integer
