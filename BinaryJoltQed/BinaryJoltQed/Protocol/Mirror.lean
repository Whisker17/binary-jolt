/-! Dense mirror indices for the affine trace layout. -/

namespace BinaryJoltQed.Protocol

/-- Each dense mirror id selects its original chunk in constraint order. -/
def certifiedIndices (cs : List (Nat × Nat)) : List (Fin cs.length) :=
  (List.finRange cs.length).filter fun i => cs[i].2 != 1

/-- Restrict the digit points to the chunks that draw mirror coefficients. -/
def certifiedPoints {α : Type} (cs : List (Nat × Nat)) (points : List (List α)) : List (List α) :=
  (certifiedIndices cs).map fun i => points.getD i.val []

end BinaryJoltQed.Protocol
