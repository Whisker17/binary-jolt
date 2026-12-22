import BinaryJoltQed.Verifier.Commitment.Whir.Defs.Wire
import BinaryJoltQed.Verifier.Commitment.Whir.Spec.Accepts
import BinaryJoltQed.Verifier.Commitment.Whir.Positions

/-!
# Query bounds and oracle words

The verifier opens distinct positions, so a position determines its row in the proof.
-/

namespace BinaryJoltQed.Verifier.Whir

open Transcript

/-- Deduplication leaves at most one entry per query and one per domain position. -/
theorem Level.positions_capacity (l : Level) (words : Array F128) :
    (l.positionsSpec words).size ≤ Wire.capacity l := by
  unfold Level.positionsSpec Wire.capacity
  cases l.kind with
  | exact => simp
  | johnson q bits =>
    apply le_min
    · unfold Whir.positionsSpec
      rw [List.size_toArray]
      apply le_trans (List.dedup_sublist _).length_le
      simp
    · have sub : (Whir.positionsSpec l.d q words).toList ⊆ List.range (2 ^ l.d) := by
        intro p hp
        simp only [Whir.positionsSpec, List.toList_toArray, List.mem_dedup, List.mem_mergeSort,
          List.mem_map] at hp
        obtain ⟨i, _, rfl⟩ := hp
        exact List.mem_range.mpr (Nat.mod_lt _ (by positivity))
      have nd := (positionsSpec_ascending l.d q words).imp (fun h => Nat.ne_of_lt h)
      simpa using (show (Whir.positionsSpec l.d q words).toList.Nodup from nd).length_le_of_subset sub

/-- An accepted opening stays inside Rust's representable sizes. Its final point has at most 33
coordinates, and each level opens between 1 and `Wire.capacity` positions below $2^d$.
`crates/binary-jolt-verifier/src/whir/error.rs::WhirError::LengthOverflow`,
`crates/binary-jolt-verifier/src/whir/sample.rs::sample_weight` -/
theorem Accepts.bounds {state : State} {request : BitsOpening} {proof : Opening} {drawn : Draws}
    (hAccepts : Accepts state request proof drawn) :
    drawn.point.size ≤ 33 ∧
      ∀ i (hLevel : i < state.schedule.levels.size),
        1 ≤ (positionsAt state drawn i).size ∧
        (positionsAt state drawn i).size ≤ Wire.capacity state.schedule.levels[i] ∧
        ∀ position ∈ positionsAt state drawn i, position < 2 ^ state.schedule.levels[i].d := by
  constructor
  · have hv := hAccepts.retained.valid
    simp only [Schedule.valid, Bool.and_eq_true, decide_eq_true_eq, and_assoc] at hv
    rw [hAccepts.pointSize, Schedule.mu]
    exact Nat.succ_le_succ hv.2.1
  · intro i hi
    have op := hAccepts.opened i hi
    refine ⟨op.nonempty, ?_, op.bounded⟩
    rw [positionsAt, getElem!_pos state.schedule.levels i hi]
    exact Level.positions_capacity _ _

/-- The leaves of an accepted opening are read from some family of oracle words.
`crates/binary-jolt-verifier/src/whir/merkle.rs::verify_multiproof` -/
theorem Accepts.hasWords {state : State} {request : BitsOpening} {proof : Opening}
    {drawn : Draws} (hAccepts : Accepts state request proof drawn) :
    ∃ words : Words state.schedule, Reads state proof drawn words := by
  refine ⟨fun i pos e => (proof.levels[i.val]!).leaves.elem
    ((positionsAt state drawn i).toList.idxOf pos.val) e, ?_⟩
  intro i leaf
  have op := hAccepts.opened i i.isLt
  refine ⟨⟨_, op.bounded _ (Array.getElem_mem leaf.isLt)⟩, rfl, ?_⟩
  intro e
  have nd : (positionsAt state drawn i).toList.Nodup :=
    op.ascending.imp fun h => Nat.ne_of_lt h
  have index := nd.idxOf_getElem leaf.val (by simp)
  simp only [Array.getElem_toList] at index
  dsimp
  rw [index]

end BinaryJoltQed.Verifier.Whir
