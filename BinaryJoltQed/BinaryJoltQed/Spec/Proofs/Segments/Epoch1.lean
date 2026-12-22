import BinaryJoltQed.Spec.Defs.Placement.Epoch1
import BinaryJoltQed.Spec.Full.Proofs.Registration

/-!
# The epoch-1 crossing prefix

The crossing prefix that the M search places first is the crossing part of the full epoch-1
segment list: the Spec digit segments are the Full digit blocks, and the Spec rank spans are the
Full capacity spans. Only the pieces of the store's Delta segment read packed words, and they come
right after the load pieces.

## Main results

* `capacitySpans_eq_dyadicSpans`, `straddleBlocks_eq`: the two models agree on spans and blocks.
* `prefix_segments_eq`: the Spec prefix equals `Full.Epoch1.straddleSegments`.
* `straddlePrefix_of_zero`: a family with no reserved record has no piece.
* `prefix_packed`: the packed-read flags of the prefix.
-/

namespace BinaryJoltQed.Spec.Epoch1

open Bytecode

/-- The Full and Spec span lists of a count agree. -/
theorem capacitySpans_eq_dyadicSpans (count : ℕ) : Full.capacitySpans count = dyadicSpans count := by
  rw [Full.capacitySpans, Full.bitWidth_eq_size, dyadicSpans]

/-- The Full block exponents of the crossing digits are the Spec digit segments at exponent 0. -/
theorem straddleBlocks_eq (bits : ℕ) :
    Full.straddleBlocks (Full.straddleDigits bits) = digitSegments 0 bits := by
  simp [Full.straddleBlocks, Full.straddleDigits, digitSegments, straddleWidths]

/-- The Spec crossing prefix of a header equals the crossing segments of its record entries, loads
first. -/
theorem prefix_segments_eq {configuration : Configuration} {logT : ℕ}
    (header : Header configuration logT) :
    header.prefix.segments =
      Full.Epoch1.straddleSegments logT header.logKRam.toNat header.records := by
  simp only [Full.Epoch1.straddleSegments, capacitySpans_eq_dyadicSpans]
  rfl

/-- A crossing family whose classes reserve no record has no piece in the prefix. -/
theorem straddlePrefix_of_zero {configuration : Configuration} {logT : ℕ}
    (header : Header configuration logT) (family : StraddleFamily)
    (zero : header.familyReserved (Full.Epoch1.straddleKind (family == .store)) = 0) :
    header.straddlePrefix family = [] := by
  simp [Header.straddlePrefix, straddleSegments, zero, dyadicSpans]

/-- The packed-read flags of the prefix: false on the load pieces, true on the store's Delta
pieces, one per span of the store reservation, and false on the remaining store pieces. -/
theorem prefix_packed {configuration : Configuration} {logT : ℕ}
    (header : Header configuration logT) :
    let spans := (dyadicSpans (header.familyReserved .straddleStore)).length
    header.prefix.packed =
      List.replicate (header.straddlePrefix .load).length false ++ List.replicate spans true ++
        List.replicate ((header.straddlePrefix .store).length - spans) false := by
  have store : Full.Epoch1.straddleOffsets true logT header.logKRam.toNat =
      7 :: Full.Epoch1.straddleOffsets false logT header.logKRam.toNat := rfl
  have unpacked (xs : List (ℕ × ℕ)) (n : ℕ) :
      (xs.flatMap fun _ => List.replicate n false) = List.replicate (xs.length * n) false := by
    rw [List.flatMap_def, List.map_const', List.flatten_replicate_replicate]
  simp only [Header.prefix, StraddleFamily.all, Header.straddlePackedReads, Header.straddlePrefix,
    straddleSegments, show (StraddleFamily.load == .store) = false from rfl, beq_self_eq_true,
    store, List.zipIdx_cons, List.zipIdx_succ, List.flatMap_map, List.flatMap_cons,
    List.flatMap_nil, List.append_nil]
  simp [Full.Epoch1.straddleKind, List.length_flatMap, List.map_const', unpacked,
    show ∀ i : ℕ, (i + 1 == 0) = false by simp]

end BinaryJoltQed.Spec.Epoch1
