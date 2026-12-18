import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Words

/-!
# Transporting the disclosed target through the levels

When every successor word encodes the exact partial sum, the disclosed terminal value equals
the value at the first level.
-/

namespace BinaryJoltQed.Piop.Integer.ExponentModel

open BF128Ghash (ConcreteBF128Ghash)
local notation "F" => ConcreteBF128Ghash

variable {n q : ℕ} (s : ExponentSchedule n) (p : Fin n → ZMod q) (t : ℕ → ℕ → F)

open ExponentSchedule

/-- Split a product of tensor factors at the row boundary. -/
private theorem split_tensor (f : ℕ → ZMod q × ZMod q) (r c i j : ℕ) (hi : i < 2 ^ r) :
    factorProduct f 0 (r+c) (i + 2 ^ r * j) =
      factorProduct f 0 r i * factorProduct f r c j := by
  unfold factorProduct
  rw [Finset.prod_range_add, Nat.add_comm i]
  congr 1
  · refine Finset.prod_congr rfl fun k hk => ?_
    simp [Nat.testBit_two_pow_mul_add _ hi, Finset.mem_range.mp hk]
  · refine Finset.prod_congr rfl fun k _ => ?_
    simp [Nat.testBit_two_pow_mul_add _ hi]

/-- Group a Boolean tensor evaluation by its high index. -/
private theorem group_tensor (f : ℕ → ZMod q × ZMod q) (r c : ℕ) (bits : ℕ → Bool) :
    (∑ i ∈ Finset.range (2 ^ (r+c)), factorProduct f 0 (r+c) i *
        if bits i then 1 else 0) =
      ∑ j : Fin (2 ^ c), factorProduct f r c j *
        ∑ i ∈ Finset.range (2 ^ r), if bits (i + 2 ^ r * j.val) then factorProduct f 0 r i else 0 := by
  rw [pow_add, sum_blocks, ← Fin.sum_univ_eq_sum_range]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun i hi => ?_
  rw [split_tensor _ _ _ _ _ (Finset.mem_range.mp hi)]
  split <;> simp [mul_comm]

variable (b : ℕ → ℕ → Bool) (v : Fin (2 ^ s.columnLog s.terminal) → Word)

/-- The modular value obtained by weighting the words of one level. -/
def wordValue (l : ℕ) : ZMod q :=
  ∑ j : Fin (2 ^ s.columnLog l), s.columnCoefficient p l j * ((word s b v l j).val : ZMod q)

/-- A successor reads exactly the previous words with their column weights. -/
theorem successor_value (l : ℕ) (hl : l < s.nonterminalCount) :
    s.levelValue p (l+1) (b (l+1)) = wordValue s p b v l := by
  have hd : s.logBits (l+1) = partialRowLog + s.columnLog l := by
    rw [Nat.add_comm partialRowLog]; rfl
  unfold levelValue wordValue
  rw [hd, group_tensor]
  refine Finset.sum_congr rfl fun j _ => ?_
  congr 1
  · unfold columnCoefficient factorProduct
    refine Finset.prod_congr rfl fun i _ => ?_
    simp [levelFactor, Nat.add_comm i (s.logRows l)]
  · simp only [word, hl, ↓reduceIte, digits, Nat.cast_sum]
    refine Finset.sum_congr rfl fun i hi => ?_
    split
    · rw [Nat.cast_pow, Nat.cast_ofNat]
      have h := (digits_read i partialRowLog).trans (Nat.mod_eq_of_lt (Finset.mem_range.mp hi))
      conv => rhs; rw [← h, digits, ← Finset.prod_pow_eq_pow_sum]
      refine Finset.prod_congr rfl fun k hk => ?_
      simp [levelFactor, Finset.mem_range.mp hk, pow_ite]
    · simp

/-- A level of exact partials evaluates to the modular value of its bits. -/
theorem exact_value (hq : 0 < q) (l : ℕ) (hl : l ≤ s.nonterminalCount)
    (he : ∀ j < 2 ^ s.columnLog l, (word s b v l j).val = s.partialSum p l (b l) j) :
    wordValue s p b v l = s.levelValue p l (b l) := by
  let : NeZero q := ⟨hq.ne'⟩
  have hd : s.logBits l = s.logRows l + s.columnLog l := Nat.add_sub_of_le (s.logRows_le l hl) |>.symm
  unfold levelValue wordValue
  rw [hd, group_tensor]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [he _ j.isLt]
  unfold partialSum columnCoefficient rowCoefficient
  simp only [Nat.cast_sum, apply_ite Nat.cast, ZMod.natCast_zmod_val, Nat.cast_zero]

/-- Exact successor partials identify the terminal target with the first word value.
The first table may have arbitrary field entries. -/
theorem terminal_value (hq : 0 < q)
    (he : ∀ l, 0 < l → l ≤ s.nonterminalCount → ∀ j < 2 ^ s.columnLog l,
      (word s b v l j).val = s.partialSum p l (b l) j) :
    s.terminalTarget p v = wordValue s p b v 0 := by
  have h (l : ℕ) (hl : l ≤ s.nonterminalCount) :
      wordValue s p b v l = wordValue s p b v 0 := by
    induction l with
    | zero => rfl
    | succ l ih =>
      rw [exact_value s p b v hq _ hl (he _ (Nat.succ_pos _) hl),
        successor_value s p b v l hl, ih (Nat.le_of_succ_le hl)]
  rw [← h s.terminal le_rfl]
  simp only [wordValue, word_terminal, terminalTarget]

/-- Reading the packed honest words gives all exact partials in the chain. -/
theorem honest_words (hq : 0 < q) (ha : s.AdmitsModulus q)
    (hb : ∀ l < s.nonterminalCount, ∀ i < 2 ^ s.logBits (l+1),
      b (l+1) i = (s.partialSum p l (b l) (i / 2 ^ partialRowLog)).testBit (i % 2 ^ partialRowLog))
    (l : ℕ) (hl : l ≤ s.nonterminalCount) (j : ℕ) (hj : j < 2 ^ s.columnLog l) :
    (word s b (s.honestTerminalPartials p b) l j).val = s.partialSum p l (b l) j := by
  have hfit := partialSum_lt_of_admits _ s _ p l (b l) j hq ha hl
  rcases hl.eq_or_lt with he | he
  · subst l
    erw [word_terminal s b (s.honestTerminalPartials p b) (⟨j, hj⟩ : Fin (2 ^ s.columnLog s.terminal))]
    exact Nat.mod_eq_of_lt hfit
  · simp only [word, he, ↓reduceIte]
    trans digits (Nat.testBit (s.partialSum p l (b l) j)) (2 ^ partialRowLog)
    · refine Finset.sum_congr rfl fun i hi => ?_
      have hi' := Finset.mem_range.mp hi
      have hbound : i + 2 ^ partialRowLog * j < 2 ^ s.logBits (l + 1) := by
        change _ < 2 ^ (s.columnLog l + partialRowLog)
        rw [Nat.add_comm (s.columnLog l), pow_add]
        have hm := Nat.mul_le_mul_left (2 ^ partialRowLog) hj
        rw [Nat.mul_succ] at hm
        omega
      simp only [hb _ he _ hbound, Nat.add_mul_div_left i j (by positivity : 0 < 2 ^ partialRowLog), Nat.div_eq_of_lt hi',
        zero_add, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hi']
    · rw [digits_read]
      exact Nat.mod_eq_of_lt hfit

/-- Pointwise parity identities remain true at every leaf point. -/
theorem parities_eval (h : Parities s p t v) (x : Fin (s.parentVars s.layerCount) → F) :
    ParityAt s p t v x := by
  intro l hl
  exact Finset.sum_eq_zero fun j hj => by rw [h _ hl _ (Finset.mem_range.mp hj), mul_zero]

/-- True words imply pointwise parity at each level. -/
theorem true_parities
    (he : ∀ l ≤ s.nonterminalCount, ∀ j < 2 ^ s.columnLog l,
      (word s b v l j).val = s.partialSum p l (b l) j) :
    Parities s p (fun l i => bitValue (b l i)) v := by
  intro l hl j hj
  rw [parity_word s p _ b v (fun _ _ => rfl) _ _ hl hj, cancel_iff]
  rw [he _ hl _ hj, parity_bits]

/-- The column extension of an honest left tree is the asserted root. -/
theorem true_left (x : Fin s.maxColumnLog → F) (l : ℕ) (hl : l ≤ s.nonterminalCount) :
    ev x (root s p (fun l i => bitValue (b l i)) (2*l)) = s.honestRoot p b x l := by
  rw [root_columns _ _ _ _ _ (by unfold slotCount; omega)]
  have he : s.leafColumnLog (2*l) = s.columnLog l := by simp [leafColumnLog]
  unfold honestRoot
  rw [he]
  unfold ev
  refine Finset.sum_congr rfl fun j hj => ?_
  rw [root_left _ _ _ _ _ hl (Finset.mem_range.mp hj), left_bits]

/-- The honest root assertions agree with both trees and the terminal message. -/
theorem true_column (x : Fin s.maxColumnLog → F)
    (he : ∀ l ≤ s.nonterminalCount, ∀ j < 2 ^ s.columnLog l,
      (word s b v l j).val = s.partialSum p l (b l) j) :
    ColumnHolds s p (fun l i => bitValue (b l i)) v x := by
  constructor
  · intro l hl
    rw [true_left s p b x l hl.le, root_columns _ _ _ _ _ (by unfold slotCount; omega)]
    have hc : s.leafColumnLog (2*l+1) = s.columnLog l := by
      simp [leafColumnLog, show (2*l+1)/2 = l by omega]
    unfold honestRoot ev
    rw [hc]
    refine Finset.sum_congr rfl fun j hj => ?_
    rw [root_right _ _ _ b v (fun _ _ => rfl) _ _ hl (Finset.mem_range.mp hj),
      he _ hl.le _ (Finset.mem_range.mp hj)]
  · rw [true_left s p b x _ le_rfl]
    unfold honestRoot
    rw [← Fin.sum_univ_eq_sum_range]
    refine Finset.sum_congr rfl fun j _ => ?_
    have h := he s.terminal le_rfl j j.isLt
    erw [word_terminal s b v j] at h
    change _ = _ * generator ^ (v j).val
    erw [h]
    rfl

end BinaryJoltQed.Piop.Integer.ExponentModel
