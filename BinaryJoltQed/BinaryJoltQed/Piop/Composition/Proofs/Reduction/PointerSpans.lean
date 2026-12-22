import BinaryJoltQed.Piop.Composition.Defs.Reduction.Physical
import BinaryJoltQed.Piop.Integer.Records.Proofs.Selected.Suffix
import BinaryJoltQed.Spec.Proofs.Blocks

/-!
# Pointer spans of the selected epoch-1 M layout

The physical reader skips the crossing pieces and the advice words. Counting the
same rectangles from the end gives the pointer suffix used by the rank decoder.
All counts use reserved ranks, including padding, even with an empty live prefix.
-/

namespace BinaryJoltQed.Piop.Composition.Epoch1

open Interactive Integer Integer.Bridge
open Spec (IntegerPlacement dyadicSpans pointerCells pointerIndicators)
open private exponents from BinaryJoltQed.Piop.Integer.Records.Proofs.Selected.Suffix

/-- A power-of-two stride has one cell span, leaving one rectangle per rank span. -/
private theorem wordCount (ranks stride : ℕ) :
    (Records.recordSpans ranks (2 ^ stride)).length = (dyadicSpans ranks).length := by
  have empty : (List.range stride).filter (2 ^ stride : ℕ).testBit = [] := by
    apply List.filter_eq_nil_iff.mpr
    intro i hi
    simp [(List.mem_range.mp hi).ne']
  have word : dyadicSpans (2 ^ stride) = [stride] := by
    simp [dyadicSpans, Nat.size_pow, List.range_succ (n := stride), empty]
  simp only [Records.recordSpans, exponents, word, List.flatMap_singleton, List.length_map]

private theorem upperCount (layout : IntegerPlacement) :
    (layout.upper.toList.flatMap fun pair =>
      Records.recordSpans pair.1 (2 ^ pair.2)).length = layout.upperSegments.length := by
  unfold Spec.IntegerPlacement.upperSegments
  cases layout.upper with
  | none => rfl
  | some pair =>
    obtain ⟨slots, stride⟩ := pair
    simp only [Option.toList_some, List.flatMap_singleton, wordCount, List.length_map]

/-- Admission counts every load and store piece in the prefix, followed by the
shared words, any separate upper words and the full product of cell and rank spans.
`crates/binary-jolt-verifier/src/statement/integer.rs::FamilyDescriptor::place_native_prefix`,
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::m_rects` -/
private theorem rectangleCount (frame : Spec.Epoch1.PlacedHeader) {layout : IntegerPlacement}
    (selected : frame.placement.integer = some layout) :
    let stride := layout.adviceWidth + if layout.inWord then 1 else 0
    let shared := Records.recordSpans layout.ranks (2 ^ stride)
    let upper := layout.upper.toList.flatMap fun pair => Records.recordSpans pair.1 (2 ^ pair.2)
    let pointers := Records.recordSpans layout.ranks (pointerCells frame.logT layout.pointerChunks)
    frame.placement.rects.length =
      frame.header.prefix.segments.length + shared.length + upper.length + pointers.length := by
  have sizes := congrArg List.length frame.admitted.2.2.2.1
  simp only [Spec.Placement.prefixedSegments, selected, Option.toList_some, List.flatMap_singleton,
    Spec.integerSegments, Spec.IntegerPlacement.adviceSegments, List.length_append,
    List.length_map] at sizes
  dsimp only
  rw [sizes, wordCount, upperCount, Records.recordSpans, exponents, exponents]
  simp only [List.length_flatMap, List.length_map, ← Nat.add_assoc]

variable {bundle : OracleBundle} {v : BridgeView bundle} {placed : Placement (committedTable v)}
    (layout : IntegerLayout placed)

/-- The registration and the pointer reader use this reservation on the same sheets. -/
private theorem IntegerLayout.rankDimensions :
    v.logT = placed.frame.logT ∧
    v.pointer.committedSheetsLog = placed.frame.placement.logSheets ∧
    v.registration.placement.counts = (fun op => placed.frame.header.integerCount op.index) ∧
    v.registration.placement.ranks = layout.reservation.ranks ∧
    List.ofFn v.pointer.width =
      Protocol.Layout.balancedWidths placed.frame.logT layout.reservation.pointerChunks :=
  ⟨placed.trace.symm, placed.sheets, layout.counts.symm.trans (funext layout.census),
    layout.ranks, layout.digits⟩

/-- The bridge pairs each packed pointer span with its rectangle in the final
suffix of this header, in cell-span order and then rank-span order.
`crates/binary-jolt-arith/src/family/pointer/packed.rs::RecordRects::new` -/
theorem IntegerLayout.pointer_spans_suffix :
    let ws := Protocol.Layout.balancedWidths placed.frame.logT layout.reservation.pointerChunks
    let spans := Records.recordSpans layout.reservation.ranks (pointerIndicators ws).flatten.length
    let rects := placed.frame.placement.rects.drop (placed.frame.placement.rects.length - spans.length)
    v.pointer.spans = (spans.zip rects).map (fun (s, r) =>
      ⟨s.first, s.logRecords, s.offset, s.logWidth, r.row, r.column, r.logColumns⟩) := by
  have cells : (pointerIndicators (Protocol.Layout.balancedWidths placed.frame.logT
      layout.reservation.pointerChunks)).flatten.length =
      pointerCells placed.frame.logT layout.reservation.pointerChunks := Spec.indicatorLength _
  have count := rectangleCount placed.frame layout.selected
  dsimp only at count ⊢
  rw [layout.rectangles, cells, count, Nat.add_sub_cancel]
  simp only [bridgeSpans, physicalAt, spans, List.drop_drop, List.map_map]
  rfl

end BinaryJoltQed.Piop.Composition.Epoch1
