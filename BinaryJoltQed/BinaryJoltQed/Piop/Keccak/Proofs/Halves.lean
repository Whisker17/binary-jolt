import BinaryJoltQed.Piop.Keccak.Proofs.Permutation
import BinaryJoltQed.Ext.Keccak.Proofs.Permutation

/-!
# The 12 + 12 split agrees with the Keccak extension halves

A depth-12 reduction has two segments of twelve rounds each. These statements identify them with
`BinaryJoltQed.Ext.Keccak.firstHalf` and `BinaryJoltQed.Ext.Keccak.secondHalf`, which the Keccak
extension call composes into its permutation.

## Main statements

* `rounds_firstHalf`, `rounds_secondHalf`: each segment of twelve rounds is one half.
* `rounds_halves`: the two segments compose to the permutation of the extension.
-/

namespace BinaryJoltQed.Piop.Keccak

open BinaryJoltQed.Ext.Keccak (size_foldl_round size_toLanes permute_eq_halves toLanes_ofLanes)

/-- The first twelve rounds on the bits of an array of lanes are the bits of the first half. The
Rust segment is `crates/binary-jolt-keccak-gkr/src/round_state.rs::forward` over rounds 0 to 11. -/
theorem rounds_firstHalf (lanes : Array UInt64) :
    rounds 0 12 (ofLanes lanes) = ofLanes (BinaryJoltQed.Ext.Keccak.firstHalf lanes) := by
  exact fold_round_ofLanes (List.range' 0 12) lanes

/-- The last twelve rounds on the bits of an array of lanes are the bits of the second half. The
Rust segment is `crates/binary-jolt-keccak-gkr/src/round_state.rs::forward` over rounds 12 to 23. -/
theorem rounds_secondHalf (lanes : Array UInt64) :
    rounds 12 12 (ofLanes lanes) = ofLanes (BinaryJoltQed.Ext.Keccak.secondHalf lanes) := by
  exact fold_round_ofLanes (List.range' 12 12) lanes

/-- The two segments of twelve rounds compose to the permutation of the extension state
(`crates/binary-jolt-keccak-gkr/src/round_state.rs::forward`). -/
theorem rounds_halves (state : BinaryJoltQed.Ext.Keccak.State) :
    rounds 12 12 (rounds 0 12 (ofLanes state.toLanes)) =
      ofLanes (BinaryJoltQed.Ext.Keccak.permute state).toLanes := by
  have firstSize : (BinaryJoltQed.Ext.Keccak.firstHalf state.toLanes).size = 25 :=
    size_foldl_round _ _ (size_toLanes _)
  have secondSize : (BinaryJoltQed.Ext.Keccak.secondHalf
      (BinaryJoltQed.Ext.Keccak.firstHalf state.toLanes)).size = 25 :=
    size_foldl_round _ _ firstSize
  rw [rounds_firstHalf, rounds_secondHalf, permute_eq_halves,
    toLanes_ofLanes _ firstSize, toLanes_ofLanes _ secondSize]

end BinaryJoltQed.Piop.Keccak
