import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Model

/-!
# The honest payload stores the successive partial bits

Each nonterminal step removes at least eight row bits and adds seven bits. The next
table occupies at most half the preceding space, so two copies of the first table
suffice for the whole payload.
-/

namespace BinaryJoltQed.Piop.Integer.ExponentModel

variable {n q : ℕ} (s : ExponentSchedule n) (p : Fin n → ZMod q) (bits : Fin (2^n) → Bool)

/-- A nonterminal level strictly decreases the dimension of the next table. -/
private theorem shrinks (l : ℕ) (hl : l < s.nonterminalCount) :
    s.logBits (l+1) + 1 ≤ s.logBits l := by
  obtain ⟨hrows, hlt⟩ := s.nonterminal_admitted l hl
  unfold nonterminalRowLogMin at hrows
  simp only [ExponentSchedule.logBits, chainLogBits, partialRowLog]
  omega

/-- The next offset is the end of this level's table. -/
private theorem offset_next (l : ℕ) :
    s.auxiliaryOffset (l+1) = s.auxiliaryOffset l + 2 ^ s.logBits (l+1) := by
  unfold ExponentSchedule.auxiliaryOffset
  rw [Finset.sum_range_succ]

/-- Higher levels cannot overlap any earlier table. -/
private theorem offset_mono : Monotone s.auxiliaryOffset := by
  apply monotone_nat_of_le_succ
  intro l
  rw [offset_next]
  exact Nat.le_add_right _ _

/-- After allocating the preceding tables there is room for twice the current table. -/
private theorem offset_budget (l : ℕ) (hl : l < s.nonterminalCount) :
    s.auxiliaryOffset l + 2 ^ (s.logBits (l+1) + 1) ≤ 2 ^ (s.logBits 1 + 1) := by
  induction l with
  | zero => simp [ExponentSchedule.auxiliaryOffset]
  | succ l ih =>
    have hn : 2 ^ (s.logBits (l+1+1) + 1) ≤ 2 ^ s.logBits (l+1) :=
      Nat.pow_le_pow_right (by decide) (shrinks s (l+1) hl)
    have hp := ih (by omega)
    rw [pow_succ 2 (s.logBits (l+1))] at hp
    rw [offset_next]
    omega

/-- Every live entry fits in the payload, including the case of a single auxiliary table. -/
private theorem payload_fits (l : ℕ) (hl : l < s.nonterminalCount) (i : ℕ)
    (hi : i < 2 ^ s.logBits (l+1)) :
    s.auxiliaryOffset l + i < 2 ^ s.payloadLog := by
  unfold ExponentSchedule.payloadLog
  apply lt_of_lt_of_le _ (Nat.pow_le_pow_right (by decide : 0 < 2) (le_max_right _ _))
  split
  · have hbudget := offset_budget s l hl
    rw [pow_succ 2 (s.logBits (l+1))] at hbudget
    omega
  · have : l = 0 := by omega
    subst l
    simpa [ExponentSchedule.auxiliaryOffset] using hi

/-- A live payload index selects exactly one interval in the prover's table list. -/
private theorem payload_read (l : ℕ) (hl : l < s.nonterminalCount) (i : ℕ)
    (hi : i < 2 ^ s.logBits (l+1)) :
    s.levelBits bits (s.honestPayload p bits) (l+1) i =
      s.honestLevelBit p (boundedBits bits) (l+1) i := by
  have hfit := payload_fits s l hl i hi
  have hend : s.auxiliaryOffset l + i < s.auxiliaryOffset (l+1) := by
    rw [offset_next]
    omega
  simp only [ExponentSchedule.levelBits, dite_eq_left hl, boundedBits, dite_eq_left hi,
    ExponentSchedule.auxiliaryBit, dite_eq_left hfit, ExponentSchedule.honestPayload]
  apply Bool.eq_iff_iff.mpr
  simp only [List.any_eq_true, List.mem_range, Bool.and_eq_true, decide_eq_true_eq]
  constructor
  · rintro ⟨k, _, ⟨hlo, hhi⟩, hbit⟩
    have heq : k = l := by
      rcases lt_trichotomy k l with h | h | h
      · have := offset_mono s (show k+1 ≤ l from h)
        omega
      · exact h
      · have := offset_mono s (show l+1 ≤ k from h)
        omega
    subst k
    simpa using hbit
  · intro hbit
    exact ⟨l, hl, ⟨Nat.le_add_right _ _, hend⟩, by simpa using hbit⟩

/-- The committed table at a live index contains the corresponding bit of the previous partial. -/
theorem honest_chain (payload : s.AuxiliaryPayload)
    (hp : 0 < s.nonterminalCount → payload = s.honestPayload p bits)
    (l : ℕ) (hl : l < s.nonterminalCount) (i : ℕ) (hi : i < 2 ^ s.logBits (l+1)) :
    s.levelBits bits payload (l+1) i =
      (s.partialSum p l (s.levelBits bits payload l) (i / 2^partialRowLog)).testBit
        (i % 2^partialRowLog) := by
  rw [hp (by omega), payload_read s p bits l hl i hi, ExponentSchedule.honestLevelBit]
  have hcol : i / 2 ^ partialRowLog < 2 ^ s.columnLog l := by
    apply (Nat.div_lt_iff_lt_mul (by positivity : 0 < 2 ^ partialRowLog)).2
    rw [← pow_add]
    exact hi
  have hsize : 2 ^ s.logRows l * 2 ^ s.columnLog l = 2 ^ s.logBits l := by
    have hr : s.logRows l ≤ s.logBits l := s.logRows_le l hl.le
    rw [← pow_add, ExponentSchedule.columnLog, Nat.add_sub_of_le hr]
  suffices s.partialSum p l (s.honestLevelBit p (boundedBits bits) l) (i / 2^partialRowLog) =
      s.partialSum p l (s.levelBits bits (s.honestPayload p bits) l) (i / 2^partialRowLog) by
    exact congrArg (fun value : ℕ => value.testBit (i % 2 ^ partialRowLog)) this
  apply Finset.sum_congr rfl
  intro r hr
  have hidx : r + 2 ^ s.logRows l * (i / 2 ^ partialRowLog) < 2 ^ s.logBits l := by
    rw [← hsize]
    have hmul := Nat.mul_le_mul_left (2 ^ s.logRows l) hcol
    rw [Nat.mul_succ] at hmul
    have := Finset.mem_range.mp hr
    omega
  cases l with
  | zero => rfl
  | succ l => rw [payload_read s p bits l (by omega) _ hidx]

end BinaryJoltQed.Piop.Integer.ExponentModel
