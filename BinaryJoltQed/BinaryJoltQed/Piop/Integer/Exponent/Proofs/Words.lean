import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Roots

/-!
# Recovering column words from the product and parity equations

On Boolean rows, the parity check distinguishes the two representations of zero modulo the
generator order and makes the product check unambiguous.
-/

namespace BinaryJoltQed.Piop.Integer.ExponentModel

open BF128Ghash (ConcreteBF128Ghash)
local notation "F" => ConcreteBF128Ghash

variable {n q : ℕ} (s : ExponentSchedule n) (p : Fin n → ZMod q) (t : ℕ → ℕ → F)

open ExponentSchedule

/-- The unsigned integer with the specified low digits. -/
def digits (b : ℕ → Bool) (m : ℕ) : ℕ :=
  ∑ i ∈ Finset.range m, if b i then 2 ^ i else 0

/-- An m-bit unsigned integer is below the corresponding power of two. -/
theorem digits_lt (b : ℕ → Bool) (m : ℕ) : digits b m < 2 ^ m := by
  unfold digits
  induction m with
  | zero => simp
  | succ m ih => rw [Finset.sum_range_succ, pow_succ]; split <;> omega

/-- Reading back the low digits reconstructs the residue modulo the cutoff. -/
theorem digits_read (v m : ℕ) : digits (Nat.testBit v) m = v % 2 ^ m := by
  unfold digits
  induction m with
  | zero => simp [Nat.mod_one]
  | succ k ih =>
    rw [Finset.sum_range_succ, ih, Nat.mod_pow_succ, Nat.testBit_eq_decide_div_mod_eq]
    rcases Nat.mod_two_eq_zero_or_one (v / 2 ^ k) with h | h <;> simp [h]

/-- Casting a natural into the binary field keeps its parity. -/
theorem cast_parity (v : ℕ) : (v : F) = bitValue (v % 2 = 1) := by
  rcases Nat.mod_two_eq_zero_or_one v with h | h <;> simp [bitValue, BF128Ghash.natCast, h]

/-- The parity of a packed word is its low bit. -/
theorem digits_parity (b : ℕ → Bool) (m : ℕ) : (digits b (m+1) : F) = bitValue (b 0) := by
  unfold digits
  rw [Finset.sum_range_succ', Nat.cast_add]
  have hz : (2 : F) = 0 := by
    rw [← one_add_one_eq_two, BF128Ghash.add_self_cancel]
  simp [Nat.cast_sum, apply_ite Nat.cast, pow_succ, hz, bitValue]

/-- A set bit contributes its coefficient to the exponent. -/
theorem factor_bit (a : ℕ) (x : Bool) :
    1 + (generator ^ a + 1) * bitValue x = generator ^ (if x then a else 0) := by
  cases x <;> simp [bitValue, add_left_comm, BF128Ghash.add_self_cancel]

/-- The left product on bits is the generator raised to the partial. -/
theorem left_bits (b : ℕ → Bool) (l j : ℕ) :
    (∏ i ∈ Finset.range (2 ^ s.logRows l),
      (1 + (s.rowBase p l i + 1) * bitValue (b (i + 2 ^ s.logRows l * j)))) =
      generator ^ s.partialSum p l b j := by
  simp only [rowBase, factor_bit, Finset.prod_pow_eq_pow_sum, partialSum]

/-- The left parity sum on bits is the partial in the binary field. -/
theorem parity_bits (b : ℕ → Bool) (l j : ℕ) :
    (∑ i ∈ Finset.range (2 ^ s.logRows l),
      s.rowParity p l i * bitValue (b (i + 2 ^ s.logRows l * j))) =
      (s.partialSum p l b j : F) := by
  unfold partialSum rowParity
  rw [Nat.cast_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [← cast_parity]
  split <;> simp [*, bitValue]

/-- The left root uses precisely the active rows at a live column. -/
theorem root_left (l j : ℕ) (hl : l ≤ s.nonterminalCount) (hj : j < 2 ^ s.columnLog l) :
    root s p t (2*l) j = ∏ i ∈ Finset.range (2 ^ s.logRows l),
      (1 + (s.rowBase p l i + 1) * t l (i + 2 ^ s.logRows l * j)) := by
  simp only [root, leafRowLog, Nat.mul_mod_right, ↓reduceIte, Nat.mul_div_cancel_left _ (by decide : 0 < 2)]
  refine Finset.prod_congr rfl fun i hi => ?_
  simp [leafValue, hl, Finset.mem_range.mp hi, Nat.mod_eq_of_lt hj]

variable (b : ℕ → ℕ → Bool) (v : Fin (2 ^ s.columnLog s.terminal) → Word)

/-- A partial is read from the next level or, at the terminal level, from the message. -/
def word (l j : ℕ) : Word :=
  if l < s.nonterminalCount then
    ⟨digits (fun i => b (l+1) (i + 2 ^ partialRowLog * j)) (2 ^ partialRowLog), digits_lt _ _⟩
  else v ⟨j % 2 ^ s.columnLog s.terminal, Nat.mod_lt _ (by positivity)⟩

/-- The terminal word coincides with the corresponding message entry. -/
theorem word_terminal (j : Fin (2 ^ s.columnLog s.terminal)) :
    word s b v s.terminal j = v j := by
  simp only [word, show ¬ s.terminal < s.nonterminalCount from lt_irrefl _, ↓reduceIte,
    Nat.mod_eq_of_lt j.isLt]

/-- Every right tree reads Boolean entries, even with physical advice. -/
def PartialBits : Prop := ∀ l i, t (l+1) i = bitValue (b (l+1) i)

/-- The right product commits to the packed word. -/
theorem root_right (hb : PartialBits t b) (l j : ℕ) (hl : l < s.nonterminalCount)
    (hj : j < 2 ^ s.columnLog l) :
    root s p t (2*l+1) j = generator ^ (word s b v l j).val := by
  have he : (2*l+1) / 2 = l := by omega
  have ho : (2*l+1) % 2 ≠ 0 := by omega
  simp only [root, leafRowLog, ho, ↓reduceIte, word, hl, digits, ← Finset.prod_pow_eq_pow_sum]
  refine Finset.prod_congr rfl fun i hi => ?_
  simp only [leafValue, ho, ↓reduceIte, he, hl, Finset.mem_range.mp hi, and_self,
    partialBase, Nat.mod_eq_of_lt hj, hb l, factor_bit]

/-- Per-level product and parity on their original, unpadded domains. -/
def Checks (l j : ℕ) : Prop :=
  generator ^ (word s b v l j).val = (∏ i ∈ Finset.range (2 ^ s.logRows l),
    (1 + (s.rowBase p l i + 1) * t l (i + 2 ^ s.logRows l * j))) ∧
  ((word s b v l j).val : F) = ∑ i ∈ Finset.range (2 ^ s.logRows l),
    s.rowParity p l i * t l (i + 2 ^ s.logRows l * j)

/-- All parity discrepancies vanish before any column compression. -/
def Parities : Prop :=
  ∀ l ≤ s.nonterminalCount, ∀ j < 2 ^ s.columnLog l, parity s p t v l j = 0

/-- The last summand of the parity discrepancy is the low bit of the claimed word. -/
theorem parity_word (hb : PartialBits t b) (l j : ℕ) (hl : l ≤ s.nonterminalCount)
    (hj : j < 2 ^ s.columnLog l) :
    parity s p t v l j = (∑ i ∈ Finset.range (2 ^ s.logRows l),
      s.rowParity p l i * t l (i + 2 ^ s.logRows l * j)) + ((word s b v l j).val : F) := by
  unfold parity word
  by_cases h : l < s.nonterminalCount
  · simp only [h, ↓reduceIte, hb l]
    rw [show 2 ^ partialRowLog = 127 + 1 from rfl, digits_parity, zero_add]
  · have he : l = s.terminal := Nat.le_antisymm hl (Nat.le_of_not_gt h)
    subst l
    simp only [h, ↓reduceIte, pointAt, Nat.mod_eq_of_lt hj, hj, ↓reduceDIte, cast_parity]

/-- Two equal elements of the binary field add to zero, and conversely. -/
theorem cancel_iff (a b : F) : a + b = 0 ↔ b = a :=
  ⟨fun h => add_left_cancel (h.trans (BF128Ghash.add_self_cancel a).symm),
    fun h => h ▸ BF128Ghash.add_self_cancel _⟩

/-- True padded root equations and parity imply all original column checks. -/
theorem checks_of_roots (hb : PartialBits t b) (hr : RootsHold s p t v)
    (hp : Parities s p t v) (l j : ℕ) (hl : l ≤ s.nonterminalCount)
    (hj : j < 2 ^ s.columnLog l) : Checks s p t b v l j := by
  have hj' := hj.trans_le (Nat.pow_le_pow_right (by decide) (columns_le s hl))
  constructor
  · rw [← root_left s p t l j hl hj]
    rcases hl.eq_or_lt with he | he
    · subst l
      rw [hr.2 j hj']
      simp [word, terminalPower]
    · rw [hr.1 l he j hj', root_right s p t b v hb l j he hj]
  · have h := hp l hl j hj
    rwa [parity_word s p t b v hb l j hl hj, cancel_iff] at h

/-- On Boolean rows the two checks recover the exact integer, including the two
possible representatives of zero modulo the generator order. -/
theorem checks_bits (hq : 0 < q) (ha : s.AdmitsModulus q) (l j : ℕ) (hl : l ≤ s.nonterminalCount)
    (ht : ∀ i, t l i = bitValue (b l i)) :
    Checks s p t b v l j ↔ (word s b v l j).val = s.partialSum p l (b l) j := by
  unfold Checks
  simp_rw [ht, left_bits, parity_bits]
  constructor
  · rintro ⟨he, hp⟩
    apply exponent_parity_determines _ _ (word s b v l j).isLt
      (partialSum_lt_of_admits _ s _ p l _ j hq ha hl) he
    rw [cast_parity, cast_parity] at hp
    rcases Nat.mod_two_eq_zero_or_one (word s b v l j).val with h | h <;>
      rcases Nat.mod_two_eq_zero_or_one (s.partialSum p l (b l) j) with k | k <;>
      simp [bitValue, h, k] at hp ⊢
  · rintro h
    rw [h]
    exact ⟨rfl, rfl⟩

end BinaryJoltQed.Piop.Integer.ExponentModel
