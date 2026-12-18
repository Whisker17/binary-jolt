import BinaryJoltQed.Piop.Integer.Statements

/-!
# Accounting for the sampler's permutation charges

An unused byte of the current squeeze block counts for 30 scaled units. The 128 bytes of a
fresh block then cover its 3,825-unit permutation. A 16-byte draw consumes at most one
500-unit credit, including when it crosses the block boundary.
-/

namespace BinaryJoltQed.Piop.Integer.Risk

/-- Both lane offsets lie within the rate after any grind and any number of draws. -/
private theorem cursor_bounds (s : PrimeSchedule) (count : ℕ) :
    let cursor := s.preSampling.2.afterRawDraws count
    cursor.absorbed ≤ 128 ∧ cursor.squeezed ≤ 128 := by
  cases count with
  | zero =>
    have bounded := s.entry_bounded
    simp only [LaneCursor.afterRawDraws, PrimeSchedule.preSampling]
    split <;> simp [LaneCursor.absorb, LaneCursor.squeeze, grindBytes, laneRate] at bounded ⊢ <;>
      omega
  | succ count =>
    simp [LaneCursor.afterRawDraws, LaneCursor.squeeze, rawDrawBytes, laneRate]
    omega

/-- A raw draw costs at most one permutation.
`crates/binary-jolt-verifier/src/bitz/prime/meter.rs::Meter::raw_draw` -/
theorem schedule_charges : PrimeScheduleChargesLe := by
  intro s count
  have hSqueeze := (cursor_bounds s count).2
  simp [PrimeSchedule.samplerWork, LaneCursor.squeeze, rawDrawBytes, laneRate,
    permutationCharge]
  omega

/-- The meter and unused squeeze bytes together cover the remaining 500-unit credits. -/
def Fits (s : PrimeSchedule) (w : SamplerState) (t : ℕ) : Prop :=
  500 * t ≤ w.workLeft + (128 - (s.preSampling.2.afterRawDraws w.drawsUsed).squeezed) * 30

/-- One credit covers a draw, with enough cash on hand to pay for a permutation immediately. -/
theorem fits_draw {s : PrimeSchedule} {w : SamplerState} {t : ℕ} (h : Fits s w t)
    (ht : 16 ≤ t) :
    s.samplerWork.rawDraw w.drawsUsed ≤ w.workLeft ∧
      Fits s ⟨w.drawsUsed + 1, w.workLeft - s.samplerWork.rawDraw w.drawsUsed⟩ (t - 1) := by
  have hSqueeze := (cursor_bounds s w.drawsUsed).2
  unfold Fits at h
  simp [Fits, PrimeSchedule.samplerWork, LaneCursor.afterRawDraws, LaneCursor.squeeze,
    rawDrawBytes, laneRate, permutationCharge]
  omega

/-- Eight reserved credits cover all unused squeeze bytes when paying a direct debit. -/
theorem fits_pay {s : PrimeSchedule} {w : SamplerState} {t cost k : ℕ} (h : Fits s w t)
    (ht : k + 8 ≤ t) (hc : cost ≤ 500 * k) :
    cost ≤ w.workLeft ∧ Fits s ⟨w.drawsUsed, w.workLeft - cost⟩ (t - k) := by
  simp only [Fits] at h ⊢
  omega

/-- A strong test of a candidate of at most 127 bits costs at most 69 credits. -/
theorem test_cost (s : PrimeSchedule) {n : ℕ} (hn : n < 2 ^ 127) :
    s.samplerWork.strongTest n ≤ 500 * 69 := by
  have hSize := Nat.size_le.mpr hn
  simp [SamplerWork.strongTest, PrimeSchedule.samplerWork, productCharge]
  omega

end BinaryJoltQed.Piop.Integer.Risk
