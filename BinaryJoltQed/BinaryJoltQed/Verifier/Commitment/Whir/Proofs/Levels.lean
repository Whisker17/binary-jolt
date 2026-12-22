import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Checks

/-!
# Local bounds on the opening schedule

Each level inherits the checks on dimensions, fold difficulties and query counts from
the schedule.
-/

namespace BinaryJoltQed.Verifier.Whir

private theorem member_valid {xs : List Level} {n r : Nat} {prev : Option Level}
    (h : validLevels xs n prev r) {l : Level} (hl : l ∈ xs) :
    ∃ m p last, l.validAt m p last := by
  induction xs generalizing n prev with
  | nil => contradiction
  | cons x xs ih =>
    rw [validLevels, Bool.and_eq_true] at h
    rcases List.mem_cons.mp hl with rfl | hmem
    · exact ⟨_, _, _, h.1⟩
    · exact ih h.2 hmem

/-- Each scheduled level passes the local checks on its dimensions and difficulties. -/
theorem Schedule.level_valid {s : Schedule} (hv : s.valid) (i : Nat) (hi : i < s.levels.size) :
    ∃ m p last, s.levels[i].validAt m p last := by
  exact member_valid (xs := s.levels.toList) (n := s.mu) (prev := none) (r := s.res)
    (Bool.and_eq_true_iff.mp hv).2 (by simp [Array.getElem_mem])

/-- Consequences of schedule validity used by the fold and the authentication check. -/
structure Level.Limits (l : Level) : Prop where
  dimensions : l.c < l.d
  domain : l.d ≤ 32
  folds : ∀ j (hj : j < l.foldBits.size), l.foldBits[j] ≤ maxScheduleBits
  nextBatch : l.nextBatchBits ≤ maxScheduleBits
  position : l.positionBits ≤ maxScheduleBits
  queries : ∀ q b, l.kind = .johnson q b → 0 < q
  overflow : l.overflowLen ≤ min 64 (2^l.c)

/-- The constraints on a scheduled level hold at every index of the opening. -/
theorem Schedule.limits {s : Schedule} (hv : s.valid) (i : Nat) (hi : i < s.levels.size) :
    s.levels[i].Limits := by
  obtain ⟨m, p, last, h⟩ := Schedule.level_valid hv i hi
  generalize s.levels[i] = l at h ⊢
  simp only [Level.validAt, Bool.and_eq_true, decide_eq_true_eq, and_assoc] at h
  obtain ⟨_, _, cd, hd, _, folds, batch, _, _, _, kind⟩ := h
  have all : ∀ j (hj : j < l.foldBits.size), l.foldBits[j] ≤ maxScheduleBits := by
    simpa using folds
  refine ⟨cd, hd, all, batch, ?_, ?_, ?_⟩
  · cases hk : l.kind <;> simp [hk, Level.positionBits, and_assoc] at kind ⊢
    exact kind.2.2.1
  · intro q b hk
    simp [hk, and_assoc] at kind
    exact kind.1
  · cases hk : l.kind <;> simp [hk, Level.overflowLen, Level.isJohnson, and_assoc] at kind ⊢
    exact ⟨kind.2.2.2.1, kind.2.2.2.2.1⟩

/-- Batch zero is disabled. Every other batch uses the preceding level's difficulty. -/
theorem Schedule.batch_bound {s : Schedule} (hv : s.valid) (i : Nat) (hi : i < s.levels.size) :
    s.batchBits i ≤ maxScheduleBits := by
  cases i with
  | zero => simp [Schedule.batchBits]
  | succ i =>
    have h : i < s.levels.size := by omega
    simpa [Schedule.batchBits, Array.getElem?_eq_getElem h] using (Schedule.limits hv i h).nextBatch

end BinaryJoltQed.Verifier.Whir
