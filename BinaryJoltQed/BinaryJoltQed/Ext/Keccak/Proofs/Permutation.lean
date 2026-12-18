import BinaryJoltQed.Ext.Keccak.Defs

/-!
# The two halves of Keccak-f[1600]

Rust stores the state after 12 rounds as a checkpoint
(`crates/binary-jolt-arith/src/records.rs::KeccakRecord::from_ports_with_output`). It splits the
rounds in `crates/binary-jolt-arith/src/records.rs::KeccakRecord::permutation`.
`secondHalf_firstHalf` proves that the two halves compose to the whole permutation.
-/

namespace BinaryJoltQed.Ext.Keccak

open Rv64i (Word)

/-- The last 12 rounds after the first 12 rounds are Keccak-f[1600]. -/
theorem secondHalf_firstHalf (lanes : Array UInt64) :
    secondHalf (firstHalf lanes) = VCVio.Algorithms.Keccak.f1600 lanes := by
  have h : List.range 24 = List.range' 0 12 ++ List.range' 12 12 := by decide
  rw [VCVio.Algorithms.Keccak.f1600, h, List.foldl_append]
  rfl

/-- A round returns 25 lanes. -/
theorem size_round (lanes : Array UInt64) (r : Nat) : (round lanes r).size = 25 := by
  simp [round, VCVio.Algorithms.Keccak.round]

/-- Any list of rounds keeps the size 25. -/
theorem size_foldl_round (rs : List Nat) (lanes : Array UInt64) (h : lanes.size = 25) :
    (rs.foldl round lanes).size = 25 := by
  induction rs generalizing lanes with
  | nil => exact h
  | cons r rs ih => exact ih _ (size_round lanes r)

/-- A state has 25 lanes. -/
@[simp] theorem size_toLanes (s : State) : s.toLanes.size = 25 := by
  simp [State.toLanes]

/-- Converting a state to lanes and back returns the state. -/
@[simp] theorem ofLanes_toLanes (s : State) : State.ofLanes s.toLanes = s := by
  ext i hi
  simp [State.ofLanes, State.toLanes]

/-- Converting 25 lanes to a state and back returns the lanes. -/
theorem toLanes_ofLanes (lanes : Array UInt64) (h : lanes.size = 25) :
    (State.ofLanes lanes).toLanes = lanes := by
  apply Array.ext
  · simp [h]
  · intro i _ hi
    simp [State.ofLanes, State.toLanes, hi]

/-- The halves also compose when the checkpoint is stored as 25 machine words. -/
theorem permute_eq_halves (s : State) :
    permute s = .ofLanes (secondHalf (State.ofLanes (firstHalf s.toLanes)).toLanes) := by
  have h : (firstHalf s.toLanes).size = 25 := size_foldl_round _ _ (size_toLanes s)
  rw [toLanes_ofLanes _ h, secondHalf_firstHalf, permute]

end BinaryJoltQed.Ext.Keccak
