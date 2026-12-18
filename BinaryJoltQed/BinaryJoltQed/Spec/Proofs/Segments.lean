import BinaryJoltQed.Spec.Proofs.Ranks

/-!
# Segment capacities for the committed blocks

Each block of named cells fits its assigned segment in the order used by the verifier.
-/

namespace BinaryJoltQed.Spec

open Protocol
open Constraints.Run (MOp)

variable {shape : Shape}

/-- A rectangular enumeration has the product of its two dimensions. -/
private theorem gridLength {α β γ : Type} (xs : List α) (ys : List β) (f : α → β → γ) :
    (xs.flatMap fun x => ys.map (f x)).length = xs.length * ys.length :=
  flatLength _ _ (fun _ => List.length_map _)

/-- Each pointer digit uses one rectangle for each pair of indicator and rank spans. -/
private theorem digitFits (bits capacity : ℕ) (cell : ℕ → PointerIndicator → RecordCell) :
    FitsBlocks ((straddleIndicators bits cell).flatMap fun segment =>
      (recordSpans (List.range capacity)).map segment)
      ((digitSegments 0 bits).flatMap fun offset => (dyadicSpans capacity).map (· + offset)) := by
  unfold straddleIndicators digitSegments pointerIndicators
  rw [List.flatMap_assoc, List.flatMap_assoc, List.flatMap_map]
  conv_rhs => rw [← List.zipIdx_map_fst 0 (straddleWidths bits), List.flatMap_map]
  apply fitsFlatMap
  rintro ⟨width, index⟩ _
  let digit := digitChoices (((straddleWidths bits).take index).sum) width
  have len : digit.length = Layout.indicators width := by simp [digit, digitChoices]
  simp only [List.flatMap_map, Nat.zero_add]
  conv_rhs => rw [← indicatorSpans, ← len]
  unfold recordSpans
  rw [List.flatMap_map, List.length_range]
  apply fitsFlatMap
  intro offset _
  rw [List.map_map]
  apply fitsMap
  intro k _
  dsimp only [Function.comp_apply]
  rw [gridLength, pow_add 2 k offset]
  exact Nat.mul_le_mul (List.length_take_le ..) (List.length_take_le ..)

/-- Each flag needs one bit per rank in its span. -/
private theorem flagFits (fam : StraddleFamily) (capacity : ℕ) :
    FitsBlocks ((fam.port.pairs.map fun pair (slots : List ℕ) =>
      slots.map fun slot => RecordCell.flag fam slot pair).flatMap fun segment =>
        (recordSpans (List.range capacity)).map segment)
      ((List.replicate fam.port.flagCount 0).flatMap fun offset =>
        (dyadicSpans capacity).map (· + offset)) := by
  unfold Piop.Reduce.Ports.StraddleFamily.flagCount Piop.Straddle.Family.flagCount
  rw [← List.map_const', List.flatMap_map, List.flatMap_map]
  apply fitsFlatMap
  intro pair _
  conv_rhs => rw [← List.length_range (n := capacity)]
  apply fitsSpans
  intro span k bound
  simpa only [List.length_map, Nat.add_zero] using bound

/-- Each straddle segment holds one cell group per rank span of the reserved capacity, and
each group fits the matching piece of `straddleSegments`.
`crates/binary-jolt-arith/src/straddle/geometry.rs::Segment::pieces`,
`crates/binary-jolt-arith/src/family/capacity/table.rs::RecordTable::rank_spans` -/
private theorem straddleFits (t a : ℕ) (fam : StraddleFamily) (capacity : ℕ) :
    FitsBlocks (straddleCells t a capacity fam) (straddleSegments t a fam capacity) := by
  have word (offset : ℕ) (cell : ℕ → ℕ → RecordCell) :
      FitsBlocks ((recordSpans (List.range capacity)).map fun slots =>
        slots.flatMap fun slot => (List.range (2 ^ offset)).map (cell slot))
        ((dyadicSpans capacity).map (· + offset)) := by
    conv_rhs => rw [← List.length_range (n := capacity)]
    apply fitsSpans
    intro span k bound
    rw [gridLength, List.length_range, pow_add]
    exact Nat.mul_le_mul_right _ bound
  simp only [straddleCells, straddleSegments, straddleOffsets, List.flatMap_append]
  refine fitsAppend (fitsAppend ?_ (digitFits t capacity _)) (digitFits a capacity _)
  cases fam <;> simp only [↓reduceIte, reduceCtorEq, List.flatMap_cons, List.flatMap_nil,
    List.append_nil, List.append_assoc]
  · exact fitsAppend (word 7 _) (flagFits .load capacity)
  · exact fitsAppend (word 7 _) (fitsAppend (word 6 _) (flagFits .store capacity))

/-- Each rank span holds one shared word per rank, doubled for interleaving. -/
private theorem sharedFits (layout : IntegerPlacement) :
    let width := 2 ^ layout.adviceWidth
    FitsBlocks ((recordSpans (List.range layout.ranks)).map fun span => span.flatMap fun rank =>
      (List.range width).flatMap fun bit =>
        if layout.inWord then [RecordCell.advice rank bit, .advice rank (width + bit)]
        else [.advice rank bit])
      ((dyadicSpans layout.ranks).map (· + (layout.adviceWidth + if layout.inWord then 1 else 0))) := by
  intro width
  conv_rhs => rw [← List.length_range (n := layout.ranks)]
  apply fitsSpans
  intro span k bound
  cases layout.inWord <;> simp [List.length_flatMap, List.map_const', pow_add, width, bound]

/-- The upper segment occurs precisely for mixed, non-interleaved reserved advice. It has
one slot per reserved wide record. -/
theorem adviceProperties {capacities : Fin Verifier.mClassCount → ℕ} {layout : IntegerPlacement}
    (live : LiveLayout capacities layout) :
    let wide := wideCount capacities
    let total := ∑ op, capacities op
    layout.adviceWidth = (if wide = total then 6 else 5) ∧
    layout.upper = (if decide (0 < wide ∧ wide < total) && !layout.inWord
      then some (wide, 5) else none) := by
  obtain ⟨_, _, _, ok⟩ := live
  dsimp only [wideCount]
  rw [ok.width, ok.upper, ok.packed]
  simp only [adviceLayout, true_and, Bool.and_eq_true, decide_eq_true_eq]

/-- Each upper rectangle holds the slots of one dyadic span of the reserved wide records.
A slot holds at most one active rank's upper cells. -/
private theorem upperFits (layout : IntegerPlacement) (wide : List ℕ) (cell : ℕ → ℕ → RecordCell) :
    FitsBlocks (layout.upper.toList.flatMap fun (slots, stride) =>
      (recordSpans (List.range slots)).map fun span => span.flatMap fun slot =>
        (wide[slot]?).toList.flatMap fun rank => (List.range (2 ^ stride)).map (cell rank))
      layout.upperSegments := by
  unfold IntegerPlacement.upperSegments
  rcases layout.upper with _ | ⟨slots, stride⟩
  · exact .nil
  simp only [Option.toList_some, List.flatMap_singleton]
  conv_rhs => rw [← List.length_range (n := slots)]
  apply fitsSpans
  intro span k bound
  have each : ∀ slot ∈ span, ((wide[slot]?).toList.flatMap fun rank =>
      (List.range (2 ^ stride)).map (cell rank)).length ≤ 2 ^ stride := by
    intro slot _
    cases wide[slot]? <;> simp
  rw [List.length_flatMap, pow_add]
  refine (List.sum_le_card_nsmul _ (2 ^ stride) ?_).trans ?_
  · intro x hx
    obtain ⟨slot, hs, rfl⟩ := List.mem_map.mp hx
    exact each slot hs
  · rw [List.length_map, smul_eq_mul]
    exact Nat.mul_le_mul_right _ bound

/-- Each packed pointer rectangle is the product of an indicator span and a rank span. -/
private theorem pointerFits (t : ℕ) (layout : IntegerPlacement) :
    let digits := (pointerIndicators (Layout.balancedWidths t layout.pointerChunks)).flatten
    FitsBlocks ((recordSpans digits).flatMap fun block =>
      (recordSpans (List.range layout.ranks)).map fun span =>
        span.flatMap fun rank => block.map (RecordCell.pointer rank))
      ((dyadicSpans (pointerCells t layout.pointerChunks)).flatMap fun width =>
        (dyadicSpans layout.ranks).map (width + ·)) := by
  intro digits
  have len : digits.length = pointerCells t layout.pointerChunks := indicatorLength _
  rw [← len]
  unfold recordSpans
  rw [List.flatMap_map, List.length_range]
  apply fitsFlatMap
  intro width _
  rw [List.map_map]
  apply fitsMap
  intro k _
  dsimp only [Function.comp_apply]
  rw [gridLength, pow_add 2 width k, mul_comm]
  exact Nat.mul_le_mul (List.length_take_le ..) (List.length_take_le ..)

/-- The segment order and capacities agree for every named block of the placement. -/
theorem blockSizes (inst : Instance shape) :
    FitsBlocks (blocks inst) (shape.placement.segments inst.header) := by
  apply fitsAppend
  · apply fitsFlatMap
    intro fam _
    exact straddleFits _ _ _ _
  · cases shape.placement.integer with
    | none => exact .nil
    | some layout =>
      simp only [Option.toList_some, List.flatMap_singleton, integerCells, integerSegments,
        IntegerPlacement.adviceSegments]
      exact fitsAppend (fitsAppend (sharedFits layout) (upperFits layout _
        (fun rank bit => RecordCell.advice rank (2 ^ layout.adviceWidth + bit))))
        (pointerFits _ layout)

end BinaryJoltQed.Spec
