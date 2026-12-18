import BinaryJoltQed.Piop.Composition.Defs.Auxiliary

/-!
# Opening a partial of the original payload

The full query and its partial use the same high coordinates.

## Main definitions

`partialTable` and `partialQuery` are in `Defs/Auxiliary.lean`.

## Main results

* `partialQuery_eq` supplies the oracle map used in the final opening.
-/

namespace BinaryJoltQed.Piop.Composition

open Interactive Interaction OracleComp Integer Integer.Records Verifier.Transcript
open private at_vertex from BinaryJoltQed.Piop.Integer.Bridge.Proofs.CommittedFront

-- CHECK: crates/binary-jolt-verifier/src/bitz/auxiliary/reduce.rs::AuxDraw::terminal
/-- Fixing the seven low coordinates to a vertex selects exactly one of the 128
partials. The identity includes the unused tail of the committed payload. -/
theorem partialQuery_eq {logBits : ℕ} (levels : ExponentSchedule logBits)
    (payload : levels.Payload) (query : (partialSlot levels).bundle.Query) :
    simulateQ ((OracleBundle.of levels.Payload levels.payloadInterface).answer payload)
      (partialQuery levels query) =
        (partialSlot levels).bundle.answer (partialTable levels payload) query := by
  let point := fun index : Fin levels.payloadVariables =>
    if index.val < 7 then if query.1.val.testBit index.val then (1 : F128) else 0
    else (List.ofFn query.2).getD (index.val - 7) 0
  change levels.payloadInterface.answer payload (.inr point) = _
  have size : 7 ≤ levels.payloadVariables := by unfold ExponentSchedule.payloadVariables; omega
  have low : subPoint point 0 7 = SparseProof.vertex 7 query.1.val := by
    funext index
    simp [subPoint, point, SparseProof.vertex, boolField, index.isLt, index.isLt.trans_le size]
  have high : subPoint point 7 (levels.payloadVariables - 7) = query.2 := by
    funext index
    have bound : 7 + index.val < levels.payloadVariables := by omega
    simp [subPoint, bound, point, List.getD, List.getElem?_ofFn, index.isLt]
  rw [← opening_reconstructs, low, at_vertex (n := 7) query.1]
  unfold ExponentSchedule.openingPartials
  rw [high]
  rfl

end BinaryJoltQed.Piop.Composition
