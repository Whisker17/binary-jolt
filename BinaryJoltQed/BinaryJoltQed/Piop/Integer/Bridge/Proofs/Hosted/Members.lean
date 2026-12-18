import BinaryJoltQed.Piop.Integer.Bridge.Proofs.Hosted.Weights
import BinaryJoltQed.Piop.Integer.Proofs.Endpoint.Batch

/-!
# Matching the reports of a sparse block

Each comparison or decoder uses the suffix of the joint point assigned to its own
window. Registration separates the native keys and flags from the position digits.

## Main definitions

* `direct` lists the native keys and flags of a comparison.
* `positions` lists both position digits of the block's hosted member.

## Main results

* `direct_eq` identifies the native comparison claims before position normalization.
* `positions_eq` identifies both digits with the same points and reported values.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.Bridge.HostedProofs

open Hosted Records Verifier.Transcript
open private exclusive from BinaryJoltQed.Piop.Integer.Proofs.Endpoint.Batch

/-- A decoder reads advice directly and leaves only its digits for the bridge. -/
def direct (block : Block) (opening : BlockOpenings block) : List PrimitiveEndpoint :=
  if SparseShape.hasComparison block.opcode then comparisonEndpoints block opening else []

/-- The position coordinates follow the member's bit coordinates, which depend on
the decoder width. The report stores the low digit first. -/
def positions (block : Block) (opening : BlockOpenings block) : List PrimitiveEndpoint :=
  let comparison := if SparseShape.hasComparison block.opcode then
      positionEndpoints block (subPoint opening.comparisonPoint 6 6)
        (subPoint opening.comparisonPoint 12 block.logCapacity)
        ![opening.comparisonValues 3, opening.comparisonValues 4]
    else []
  let width := decoderBitVariables block.opcode
  let decoder := if SparseShape.hasDecoder block.opcode then
      positionEndpoints block (subPoint opening.decoderPoint width 6)
        (subPoint opening.decoderPoint (width + 6) block.logCapacity)
        ![opening.decoderValues 1, opening.decoderValues 2]
    else []
  comparison ++ decoder

variable {rounds : ℕ} (point : Fin rounds → F128) (block : Block) (values : List F128)

/-- The direct native outputs have the same source, value and entire tensor in wire order. -/
theorem direct_eq (active : hasReport block) :
    (memberEndpoints point block values).1.filterMap primitive =
      direct block (BlockOpenings.ofReport point block values) := by
  by_cases comparison : SparseShape.hasComparison block.opcode
  · have decoder := exclusive _ comparison
    rw [memberEndpoints, decoder]
    simp only [direct, comparison, Bool.false_eq_true, ↓reduceIte,
      List.filterMap_append, List.filterMap_cons, List.filterMap_nil, left_word _ _ _ _ comparison,
      comparison_keys _ _ _ _ comparison, keys_differ, zero_divisor _ _ _ comparison,
      comparisonEndpoints, BlockOpenings.ofReport]
    by_cases remainder : block.opcode.shape = .remu <;>
      by_cases signed : (comparisonOf block.opcode).target = .signedDivisor <;>
      simp only [remainder, signed, ↓reduceIte, List.filterMap_cons, List.filterMap_nil,
        right_word, List.nil_append, List.cons_append, List.append_nil, wordBits, Nat.reduceAdd] <;> rfl
  · have decoder : SparseShape.hasDecoder block.opcode := by
      simpa [hasReport, comparison] using active
    simp only [memberEndpoints, direct, decoder, comparison, ↓reduceIte]
    rfl

/-- In either member the position weights use the same record suffix as the keys.
A decoder reports its digits after the advice value, a comparison after three keys. -/
theorem positions_eq (active : hasReport block) :
    (memberEndpoints point block values).2.filterMap primitive =
      positions block (BlockOpenings.ofReport point block values) := by
  by_cases comparison : SparseShape.hasComparison block.opcode
  · have decoder := exclusive _ comparison
    rw [memberEndpoints, decoder]
    simp only [positions, comparison, decoder, Bool.false_eq_true, ↓reduceIte,
      List.ofFn_succ, List.ofFn_zero, List.filterMap_cons, position_digit,
      List.filterMap_nil, List.append_nil, BlockOpenings.ofReport, positionEndpoints,
      List.finRange_succ, List.finRange_zero, List.map_cons, List.map_nil,
      wordBits, Nat.reduceAdd]
    rfl
  · have decoder : SparseShape.hasDecoder block.opcode := by
      simpa [hasReport, comparison] using active
    rw [memberEndpoints, decoder]
    simp only [positions, comparison, decoder, ↓reduceIte,
      List.ofFn_succ, List.ofFn_zero, List.filterMap_cons, position_digit,
      List.filterMap_nil, BlockOpenings.ofReport, positionEndpoints,
      List.finRange_succ, List.finRange_zero, List.map_cons, List.map_nil]
    rfl

/-- Reindex the prefix of actual reports by all blocks. An absent member contributes
no claims and leaves the next report available. The bound permits a trailing auxiliary
report, which is outside the sparse prefix. -/
theorem member_list (part : List MEndpoint × List MEndpoint → List MEndpoint)
    (claims : (block : Block) → BlockOpenings block → List PrimitiveEndpoint)
    (present : ∀ block values, hasReport block →
      (part (memberEndpoints point block values)).filterMap primitive =
        claims block (BlockOpenings.ofReport point block values))
    (absent : ∀ block opening, hasReport block = false → claims block opening = [])
    (blocks : List Block) (reports : List (List F128))
    (enough : (blocks.filter hasReport).length ≤ reports.length) :
    ((List.zipWith (memberEndpoints point) (blocks.filter hasReport) reports).flatMap part).filterMap
      primitive =
      (List.finRange blocks.length).flatMap fun index =>
        let current := blocks.get index
        let earlier := ((blocks.take index.val).filter hasReport).length
        claims current (BlockOpenings.ofReport point current
          (if hasReport current then reports.getD earlier [] else [])) := by
  induction blocks generalizing reports with
  | nil => simp
  | cons first rest ih =>
    simp only [List.length_cons, List.finRange_succ, List.flatMap_cons, List.flatMap_map]
    cases active : hasReport first with
    | false =>
      simp only [List.filter_cons, active, Bool.false_eq_true, ↓reduceIte] at enough
      simp only [List.filter_cons, List.get_cons_zero, List.get_cons_succ', Fin.val_succ, List.take_succ_cons, active, Bool.false_eq_true, ↓reduceIte,
        absent first _ active, List.nil_append]
      exact ih reports enough
    | true =>
      cases reports with
      | nil => simp [active] at enough
      | cons head tail =>
        simp only [List.filter_cons, active, ↓reduceIte, List.length_cons, Nat.succ_le_succ_iff]
          at enough
        rw [List.filter_cons, ite_eq_left active, List.zipWith_cons_cons, List.flatMap_cons,
          List.filterMap_append, present first head active, ih tail enough]
        simp only [List.get_cons_zero, List.get_cons_succ', Fin.val_zero, Fin.val_succ,
          List.take_zero, List.take_succ_cons, List.filter_nil, List.filter_cons,
          active, ↓reduceIte, List.length_nil, List.length_cons, List.getD,
          List.getElem?_cons_zero, List.getElem?_cons_succ, Option.getD_some]

end BinaryJoltQed.Piop.Integer.Bridge.HostedProofs
