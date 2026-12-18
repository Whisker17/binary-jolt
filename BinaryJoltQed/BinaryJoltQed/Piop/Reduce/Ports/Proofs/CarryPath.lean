import BinaryJoltQed.Piop.Reduce.Ports.Proofs.BaseAddress

/-!
# Adding the lane to an encoded RAM word

A carry can only propagate or stop. Its first stopping digit determines the unique
contributing term, and the overflow product detects when no such digit exists.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports

open Interactive Verifier.Transcript MvPolynomial

variable {O : OracleBundle} {g : PortGeometry} {f : StraddleFamily} {n : ℕ}

variable {bits x : ℕ}

/-- The portion of the pointer at and above a digit boundary. -/
private def upper (bits x i : ℕ) := x / 2 ^ digitStart bits i

/-- The carry reaching a digit, including the lane at the low end. -/
private def carry (bits x : ℕ) (l : Fin 2) (i : ℕ) :=
  upper bits (x + l.val) i - upper bits x i

/-- The low boundary precedes all the address bits. -/
private theorem carry_low (l : Fin 2) : carry bits x l 0 = l.val := by
  simp [carry, upper, digitStart]

/-- The upper part of the sum differs by exactly the carry. -/
private theorem upper_add (l : Fin 2) (i : ℕ) :
    upper bits (x + l.val) i = upper bits x i + carry bits x l i :=
  (Nat.add_sub_of_le (Nat.div_le_div_right (Nat.le_add_right _ _))).symm

/-- Splitting off the next digit divides the upper part by its radix. -/
private theorem upper_next (x : ℕ) (i : Fin (pointerChunks bits)) :
    upper bits x (i.val + 1) = upper bits x i / 2 ^ digitWidth bits i := by
  rw [upper, start_succ i.isLt, pow_add, ← Nat.div_div_eq_div_mul]
  rfl

/-- The carry out is the quotient of the updated digit by its radix. -/
private theorem carry_next (x : ℕ) (l : Fin 2) (i : Fin (pointerChunks bits)) :
    carry bits x l (i.val+1) =
      ((digitVal x i).val + carry bits x l i) / 2 ^ digitWidth bits i := by
  let a := upper bits x i
  let b := 2 ^ digitWidth bits i
  have h : a + carry bits x l i = (a % b + carry bits x l i) + b * (a / b) := by
    rw [add_right_comm, Nat.mod_add_div]
  rw [carry, upper_next _ i, upper_next _ i, upper_add]
  change (a + carry bits x l i) / b - a / b = _
  rw [h, Nat.add_mul_div_left _ _ (Nat.two_pow_pos _), Nat.add_sub_cancel]
  rfl

/-- Reduction modulo the radix gives the updated digit. -/
private theorem digit_next (x : ℕ) (l : Fin 2) (i : Fin (pointerChunks bits)) :
    indexPoint (digitWidth bits i) ((digitVal x i).val + carry bits x l i) =
      indexPoint (digitWidth bits i) (digitVal (x + l.val) i) := by
  have eq : (digitVal (x + l.val) i).val =
      ((digitVal x i).val + carry bits x l i) % 2 ^ digitWidth bits i := by
    change upper bits (x+l.val) i % _ = (upper bits x i % _ + _) % _
    rw [upper_add, Nat.mod_add_mod]
  rw [eq]
  simp [indexPoint]

/-- With a binary incoming carry the next carry is one only on a maximal digit. -/
private theorem step_bit (x : ℕ) (l : Fin 2) (i : Fin (pointerChunks bits))
    (hi : carry bits x l i ≤ 1) :
    carry bits x l (i.val+1) =
      if carry bits x l i = 1 ∧ (digitVal x i).val + 1 = 2 ^ digitWidth bits i then 1 else 0 := by
  rw [carry_next x l i]
  split
  · rename_i h
    rw [h.1, h.2, Nat.div_self (Nat.two_pow_pos _)]
  · have := (digitVal x i).isLt
    exact Nat.div_eq_of_lt (by omega)

/-- A lane never produces more than one unit of carry. -/
private theorem carry_bit (x : ℕ) (l : Fin 2) {i : ℕ} (hi : i ≤ pointerChunks bits) :
    carry bits x l i ≤ 1 := by
  induction i with
  | zero => rw [carry_low]; omega
  | succ i ih =>
    rw [step_bit x l ⟨i, hi⟩ (ih (by omega))]
    split <;> omega

/-- A carry that stops cannot reappear above that digit. -/
private theorem carry_stops (x : ℕ) (l : Fin 2) {i j : ℕ} (hij : i ≤ j)
    (hj : j ≤ pointerChunks bits) (hz : carry bits x l i = 0) :
    carry bits x l j = 0 := by
  induction j, hij using Nat.le_induction with
  | base => exact hz
  | succ j _ ih =>
    rw [step_bit x l ⟨j, hj⟩ (carry_bit _ _ (by simp; omega))]
    simp [ih (by omega)]

/-- A bounded sum has no carry beyond the highest digit. -/
private theorem no_overflow (l : Fin 2) (hx : x + l.val < 2 ^ bits) :
    carry bits x l (pointerChunks bits) = 0 := by
  simp [carry, upper, start_end, Nat.div_eq_of_lt hx]

/-- The overflow product tests whether the carry passes every digit. -/
theorem overflow_check : Overflow := by
  intro g f x hx
  simp only [PointerReads.carryFactor, digit_eval, Finset.prod_eq_zero_iff,
    Finset.mem_univ, true_and, ite_eq_right_iff, one_ne_zero, imp_false]
  constructor
  · rintro ⟨i, hi⟩
    have hz : carry g.logRamWords x 1 (i.val+1) = 0 := by
      rw [step_bit x 1 i (carry_bit _ _ i.isLt.le)]
      simp [hi]
    have hend := carry_stops x 1 (show i.val+1 ≤ pointerChunks g.logRamWords from i.isLt)
      le_rfl hz
    simp only [carry, upper, start_end, Nat.div_eq_of_lt hx, Nat.sub_zero, Fin.val_one] at hend
    exact (Nat.div_eq_zero_iff.mp hend).resolve_left (Nat.two_pow_pos _).ne'
  · intro h
    by_contra! hall
    have hpass (j : ℕ) (hj : j ≤ pointerChunks g.logRamWords) :
        carry g.logRamWords x 1 j = 1 := by
      induction j with
      | zero => rw [carry_low]; rfl
      | succ j ih =>
        rw [step_bit x 1 ⟨j,hj⟩ (carry_bit _ _ (by simp; omega))]
        simp [ih (by omega), hall ⟨j,hj⟩]
    exact one_ne_zero ((hpass _ le_rfl).symm.trans (no_overflow 1 h))

/-- The carry prescribed by a path before digit i. -/
private def incoming (l : Fin 2) (t i : ℕ) :=
  (headIncoming t i).toNat + if i == 0 then l.val else 0

/-- Adjacent factors prescribe the same carry on their common boundary. -/
private theorem incoming_succ (l : Fin 2) (t i : ℕ) :
    incoming l t (i+1) = (headOutgoing t i).toNat := by
  simp [incoming, headIncoming, headOutgoing]

/-- A path is consistent if each updated digit produces its prescribed carry. -/
private def Valid (x : ℕ) (l : Fin 2) (t : Fin (pointerChunks bits)) : Prop :=
  ∀ i : Fin (pointerChunks bits),
    ((digitVal x i).val + incoming l t i) / 2 ^ digitWidth bits i = (headOutgoing t i).toNat

/-- Consistency is equivalent to agreement with the actual carries. -/
private theorem valid_iff (l : Fin 2) (t : Fin (pointerChunks bits)) :
    Valid x l t ↔ ∀ i ≤ pointerChunks bits, incoming l t i = carry bits x l i := by
  constructor
  · intro h i hi
    induction i with
    | zero => simp [incoming, headIncoming, carry_low]
    | succ i ih =>
      rw [incoming_succ, carry_next x l ⟨i,hi⟩, ← ih (by omega)]
      exact (h ⟨i,hi⟩).symm
  · intro h i
    rw [h _ i.isLt.le, ← carry_next x l i, ← h _ i.isLt, incoming_succ]

/-- The first digit with no outgoing carry determines the unique valid term. -/
private theorem valid_unique (l : Fin 2) (hn : 0 < pointerChunks bits)
    (hx : x + l.val < 2^bits) : ∃! t : Fin (pointerChunks bits), Valid x l t := by
  have ex : ∃ i, carry bits x l (i+1) = 0 :=
    ⟨pointerChunks bits - 1, by rw [Nat.sub_add_cancel hn]; exact no_overflow l hx⟩
  let t : Fin (pointerChunks bits) := ⟨Nat.find ex, by
    have := Nat.find_min' ex (m := pointerChunks bits - 1)
      (by rw [Nat.sub_add_cancel hn]; exact no_overflow l hx)
    omega⟩
  have ht : carry bits x l (t.val+1) = 0 := Nat.find_spec ex
  have htValid : Valid x l t := by
    apply (valid_iff l t).2
    rintro (_|i) hi
    · simp [incoming, headIncoming, carry_low]
    rw [incoming_succ, headOutgoing]
    by_cases h : i < t.val
    · have hne := Nat.find_min ex h
      have hbit := carry_bit x l hi
      simp [h]; omega
    · simp [h, carry_stops x l (show t.val+1 ≤ i+1 by omega) hi ht]
  refine ⟨t, htValid, fun u hu => ?_⟩
  have same (i : Fin (pointerChunks bits)) :
      (headOutgoing u i).toNat = (headOutgoing t i).toNat := by
    rw [← incoming_succ l, ← incoming_succ l, (valid_iff l u).mp hu _ i.isLt,
      (valid_iff l t).mp htValid _ i.isLt]
  rcases lt_trichotomy u t with h|h|h
  · have := same u; simp [headOutgoing, show u.val < t.val from h] at this
  · exact h
  · have := same t; simp [headOutgoing, show t.val < u.val from h] at this

/-- Summing the paths retains exactly the equality weight of the shifted address. -/
theorem head_encoded (r : PointerReads g f) (p : Fin g.logRamWords → F128)
    (l : Fin 2) (hx : x + 1 < 2^g.logRamWords) :
    (∑ t, ∏ i, (r.headFactor p t i l).apply (encodedPointer g.logRamWords x)) =
      equalityWeight p (indexPoint g.logRamWords (x + l.val)) := by
  have hn : 0 < pointerChunks g.logRamWords := by
    have hb : 0 < g.logRamWords := by
      by_contra! hz
      rw [Nat.eq_zero_of_le_zero hz] at hx; simp at hx
    unfold pointerChunks; omega
  obtain ⟨t, ht, unique⟩ := valid_unique (bits := g.logRamWords) (x := x) l hn (by omega)
  rw [Finset.sum_eq_single_of_mem t (Finset.mem_univ _), ← factor_digits]
  · refine Finset.prod_congr rfl fun i _ => ?_
    simp only [PointerReads.headFactor, PointerReads.headUsesLane, digit_eval]
    change (if ((digitVal x i).val + incoming l t i) / 2 ^ digitWidth g.logRamWords i =
        (headOutgoing t i).toNat then
      equalityWeight (digitPoint p i) (indexPoint _ ((digitVal x i).val + incoming l t i))
      else 0) = _
    rw [ite_eq_left (ht i), (valid_iff l t).mp ht _ i.isLt.le, digit_next]
  · intro u _ hu
    have bad : ¬Valid x l u := fun hv => hu (unique u hv)
    obtain ⟨i,hi⟩ := not_forall.mp bad
    apply Finset.prod_eq_zero (Finset.mem_univ i)
    simp only [PointerReads.headFactor, PointerReads.headUsesLane, digit_eval]
    exact ite_eq_right hi

/-- The two encoded pointers recover all three reads used by a live record. -/
theorem decoded_reads : PointerReadsOfDecodes := by
  intro g f r row record h
  refine ⟨fun p => ?_, fun p => ?_, fun p l => ?_⟩
  · simp only [cycleProduct, h.cycle, PointerReads.cycleRead, directRead, digit_eval]
    exact factor_digits p record.cycle
  · rw [h.base]
    exact base_lift r _ (by have := h.baseBound; omega) p
  · unfold headValue
    rw [h.base]
    exact head_encoded r p l h.baseBound

end BinaryJoltQed.Piop.Reduce.Ports
