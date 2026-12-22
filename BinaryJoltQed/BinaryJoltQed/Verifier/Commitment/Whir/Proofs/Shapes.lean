import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Levels
import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Bounds
import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Siblings

/-!
# Hint sizes in the two opening formats

The authenticated rows and the sibling count fix both counts in the standalone encoding.
-/

namespace BinaryJoltQed.Verifier.Whir

open private OpeningWireBound.sibling_le from BinaryJoltQed.Verifier.Commitment.Whir.Bound

/-- An accepted opening has the stream shape for its draws: one leaf per drawn position and
exactly the missing siblings.
`crates/binary-jolt-verifier/src/whir/verify/body/ordered.rs::Messages::hints` -/
theorem Accepts.streamShaped {state : State} {request : BitsOpening} {proof : Opening}
    {drawn : Draws} (hAccepts : Accepts state request proof drawn) :
    proof.StreamShaped state.schedule drawn := by
  refine ⟨hAccepts.shape, hAccepts.draws, ?_⟩
  intro i hi
  have op := hAccepts.opened i hi
  have cap := (hAccepts.bounds.2 i hi).2.1
  have di : i < drawn.levels.size := by rw [hAccepts.draws.levels]; exact hi
  simp only [positionsAt, getElem!_pos state.schedule.levels i hi,
    getElem!_pos drawn.levels i di] at op cap
  refine ⟨op.width, op.count, ?_⟩
  have h := Siblings.digests op
  cases hk : state.schedule.levels[i].kind with
  | exact =>
    have size : (state.schedule.levels[i].positionsSpec drawn.levels[i].words).size =
        2 ^ state.schedule.levels[i].d := by simp [Level.positionsSpec, hk]
    exact ⟨size, h.2 size⟩
  | johnson q b => exact ⟨by simpa [Wire.capacity, hk] using cap, h.1⟩

private theorem fits {l : Level} {m prev last} (valid : l.validAt m prev last)
    {n k : Nat} (cap : n ≤ Wire.capacity l)
    (exactCount : l.kind = .exact → k = 0) (bound : k ≤ n * l.d) :
    n < 2^32 ∧ k < 2^32 := by
  cases hk : l.kind with
  | exact =>
    have eq := exactCount hk
    simp only [Level.validAt, hk, Bool.and_eq_true, decide_eq_true_eq] at valid
    simp only [Wire.capacity, hk] at cap
    exact ⟨lt_of_le_of_lt cap (Nat.pow_lt_pow_right (by decide) valid.2), by omega⟩
  | johnson q b =>
    simp only [Level.validAt, hk, Bool.and_eq_true, decide_eq_true_eq, and_assoc] at valid
    simp only [Wire.capacity, hk] at cap
    have depth : l.d ≤ 32 := valid.2.2.2.1
    have nq : n < 2^16 := by omega
    have := Nat.mul_le_mul_left n depth
    constructor <;> omega

/-- An accepted opening has the standalone wire shape.
`crates/binary-jolt-verifier/src/whir/wire.rs::WhirOpeningProof::write_with_schedule` -/
theorem Accepts.wire {state : State} {request : BitsOpening} {proof : Opening} {drawn : Draws}
    (hAccepts : Accepts state request proof drawn) : proof.WireShaped state.schedule := by
  refine ⟨hAccepts.shape, ?_, fun i hi => (hAccepts.opened i hi).width, ?_⟩
  · intro l hl
    obtain ⟨i, hi, rfl⟩ := Array.getElem_of_mem hl
    have hs : i < state.schedule.levels.size := by rw [← hAccepts.shape.levels]; exact hi
    obtain ⟨m, prev, last, valid⟩ := Schedule.level_valid hAccepts.retained.valid i hs
    have op := hAccepts.opened i hs
    have count := Siblings.digests op
    apply fits valid
    · rw [op.count]
      exact (hAccepts.bounds.2 i hs).2.1
    · intro hk
      have size : (positionsAt state drawn i).size = 2 ^ state.schedule.levels[i].d := by
        simp [positionsAt, getElem!_pos state.schedule.levels i hs, Level.positionsSpec, hk]
      simp [count.2 size]
    · rw [op.count]
      exact OpeningWireBound.sibling_le count.1
  · intro i hi
    have op := hAccepts.opened i hi
    have count := Siblings.digests op
    have cap := (hAccepts.bounds.2 i hi).2.1
    dsimp only
    rw [op.count]
    cases hk : state.schedule.levels[i].kind with
    | exact =>
      have size : (positionsAt state drawn i).size = 2 ^ state.schedule.levels[i].d := by
        simp [positionsAt, getElem!_pos state.schedule.levels i hi, Level.positionsSpec, hk]
      exact ⟨size, count.2 size⟩
    | johnson q b =>
      exact ⟨op.nonempty, by simpa [Wire.capacity, hk] using cap,
        OpeningWireBound.sibling_le count.1⟩

end BinaryJoltQed.Verifier.Whir
