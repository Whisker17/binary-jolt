import BinaryJoltQed.Constraints.Run.Proofs.VariantBlock

/-!
# The selected variant and the crossing correction

The selected variant contributes the ordinary entries and the extra toggles for an access
that crosses a word boundary.
-/

namespace BinaryJoltQed.Constraints.Run.Routing

open BinaryJoltQed.Bytecode
open BinaryJoltQed.Rv64i (Word StraddleRecord)
open Protocol (boolTable laneParts posDigit posDigit_lt)
open Protocol.Layout (ChunkWidths)
open Protocol.Tables (PublicRows logKRam logKBytecode LaneRouter ofBool)
open Protocol.Routes hiding laneRoute

open Protocol.Layout (posChunkStart)
variable {T : ℕ} (B : Fin T → Fin 256 → Bool) (widths : ChunkWidths)
  (records : List StraddleRecord) (pub : PublicRows (logKRam widths) (logKBytecode widths))
  (j : Fin T) (low : Word) (cfg : Configuration) (occupied : Bool)

/-- Below the count words, the variant source table is unchanged. -/
theorem read_ordinary {x : ℕ} (hx : x < 832) :
    readSource B widths records pub j cfg occupied .variant x =
      srcAt widths (boolTable B) pub .variant j x := by
  have h : x < 1024 := by omega
  simp only [readSource, sourceBits, srcAt, natExt, LaneRouter.sourceBits, Nat.reducePow,
    h, ↓reduceDIte, source, show x ≠ 64 * 13 by omega, show x ≠ 64 * 14 by omega,
    ↓reduceIte, add_zero]

/-- Words 13 and 14 have no contribution from the original variant source table. -/
theorem read_count (b : Bool) :
    readSource B widths records pub j cfg occupied .variant (if b then 896 else 832) =
      familyCount records b j := by
  have zero : ∀ x : Fin 1024, 832 ≤ x.val →
      Protocol.Tables.source widths (boolTable B) pub .variant x j = 0 := by
    intro x hx
    have hs : ∀ m : Fin 8, (Protocol.Tables.slice x.val 6 4).val ≠ m.val := by
      intro m
      simp only [Protocol.Tables.slice, Nat.reducePow]
      omega
    simp only [Protocol.Tables.source, hs, ↓reduceIte, zero_mul, Finset.sum_const_zero,
      Protocol.Tables.variantBits, Protocol.Tables.column, show ¬ x.val - 512 < 256 by omega,
      ↓reduceDIte, ite_self, show x.val ≠ 768 by omega, add_zero]
  cases b <;> simp only [readSource, natExt, sourceBits, LaneRouter.sourceBits,
    Bool.false_eq_true, ↓reduceIte, Nat.reducePow, Nat.reduceLT, ↓reduceDIte, source,
    Nat.reduceMul] <;>
    rw [zero _ (by norm_num)] <;> norm_num

/-- At a nonzero low digit, the committed source reads the one-hot position indicator. -/
theorem read_digit (hot : Protocol.Tables.OneHot (B j) (posChunkStart 0) 3)
    {d : ℕ} (hd : d < 8) (hn : d ≠ 0) :
    readSource B widths records pub j cfg occupied .variant
      (committedSource (posChunkStart 0 + d - 1)) = if d = posDigit B j 0 then 1 else 0 := by
  have lt : posChunkStart 0 + d - 1 < 256 := by simp [posChunkStart]; omega
  have endLt := pos_lt_variantEnd widths 0 (posChunkStart 0 + d - 1)
    (by simp only [Protocol.Layout.indicators]; omega)
  rw [read_ordinary _ _ _ _ _ _ _ (by unfold committedSource; omega),
    srcAt_variant_committed widths (boolTable B) pub j (x := committedSource (posChunkStart 0 + d - 1)) _ lt endLt rfl]
  have h := Protocol.posTable_oneHot (R := ZMod 2) B j 0 hot ⟨d, hd⟩
  simp only [Protocol.Tables.posTable, Protocol.Tables.restoredEntry, hn, ↓reduceIte] at h
  exact h

/-- Summing the stored crossing digits tests whether the selected offset straddles. -/
theorem crossing_digits (hot : Protocol.Tables.OneHot (B j) (posChunkStart 0) 3)
    (h c n : ℕ) (hn : n ≤ 8) :
    values (readSource B widths records pub j cfg occupied .variant) c
      ((Configured.crossingDigits n).map fun d =>
        ⟨crossingColumn, committedSource (posChunkStart 0 + d - 1), h⟩) =
      if c = crossingColumn then ofBool (straddles n (posDigit B j 0)) else 0 := by
  unfold values
  rw [List.map_map]
  by_cases hc : c = crossingColumn
  · subst c
    simp only [Function.comp_def, ↓reduceIte]
    trans ((Configured.crossingDigits n).map fun d =>
      if d = posDigit B j 0 then (1 : ZMod 2) else 0).sum
    · refine congrArg List.sum (List.map_congr_left fun d hd => ?_)
      obtain ⟨lt, cross⟩ := List.mem_filter.mp hd
      simp only [straddles, decide_eq_true_eq] at cross
      exact read_digit B widths records pub j cfg occupied hot (List.mem_range.mp lt) (by omega)
    · unfold Configured.crossingDigits
      rw [sum_map_filter]
      have pick := sum_range_indicator (posDigit B j 0)
        (fun d => if straddles n d then 1 else 0) 8
      rw [ite_eq_left (posDigit_lt B j 0)] at pick
      refine Eq.trans ?_ pick
      refine congrArg List.sum (List.map_congr_left fun d _ => ?_)
      split_ifs <;> rfl
  · simp only [Function.comp_def, Ne.symm hc, hc, ↓reduceIte]; simp

/-- Under the selected variant the extra toggles contribute exactly the crossing correction. -/
theorem crossing_values (hot : Protocol.Tables.OneHot (B j) (posChunkStart 0) 3)
    {v : Variant} (hv : (laneRow cfg B widths pub j).variant = some v) (h c : ℕ) :
    values (readSource B widths records pub j cfg occupied .variant) c
      (Configured.crossingToggles cfg v h) =
      if c = crossingColumn then crossingCorrection cfg B widths records pub j else 0 := by
  cases hz : cfg.zicclsm with
  | false => simp [Configured.crossingToggles, hz, values, crossingCorrection]
  | true =>
    have counts : values (readSource B widths records pub j cfg occupied .variant) c
        (Configured.countSources.map fun s => ⟨crossingColumn, s, h⟩) =
        if c = crossingColumn then familyCount records false j + familyCount records true j
        else 0 := by
      have h₀ := read_count B widths records pub j cfg occupied false
      have h₁ := read_count B widths records pub j cfg occupied true
      simp only [Bool.false_eq_true, ↓reduceIte] at h₀ h₁
      by_cases hc : c = crossingColumn <;>
        simp [values, Configured.countSources, hc, Ne.symm, h₀, h₁, Nat.reduceMul]
    have col : Lane.controlResidualColumn + 3 = crossingColumn := rfl
    simp only [Configured.crossingToggles, hz, ↓reduceIte, values_append, col,
      counts, crossingCorrection, crossingBit, BytecodeRow.crossesWord, hv, Option.bind_some,
      offset_eq, Bool.true_and]
    cases acc : v.line.access with
    | none => simp [values]
    | some a =>
      have le : a.width ≤ 8 := by revert acc; cases v <;> intro he <;> cases he <;> decide
      by_cases hw : 2 ≤ a.width
      · simp only [hw, ↓reduceIte, crossing_digits B widths records pub j cfg occupied hot h c _ le]
        split <;> ring
      · have no : straddles a.width (posDigit B j 0) = false := by
          simp only [straddles, decide_eq_false_iff_not]; omega
        simp [hw, no, values]

/-- One variant selector picks the ordinary rows and the crossing toggles of that variant. -/
theorem variant_term (ha : cfg.ap = false) (c : Fin 448)
    (hot : Protocol.Tables.OneHot (B j) (posChunkStart 0) 3)
    {k : Fin (2 ^ logKBytecode widths)}
    (hf : ∀ f : Fin (2 ^ logKBytecode widths) → ZMod 2,
      Protocol.Tables.fetch widths (boolTable B) f j = f k)
    {q : Fin (2 ^ 6)} {v : Variant} (hq : ∀ q', pub.variant k q' = decide (q' = q))
    (hidx : cfg.variants[q.val]? = some v) (hv : (laneRow cfg B widths pub j).variant = some v) :
    term B widths records pub j low cfg occupied c .variant =
      srcSum widths (boolTable B) pub .variant j
        (ordinary ⟨widths, low.toNat⟩ v q.val (v.lineFor cfg)) c.val +
      if c.val = crossingColumn then crossingCorrection cfg B widths records pub j else 0 := by
  let ctx : Context := ⟨widths,low.toNat⟩
  let x := readSource B widths records pub j cfg occupied .variant
  let y := selAt widths (boolTable B) pub .variant j
  have selected : term B widths records pub j low cfg occupied c .variant =
      values x c.val (Configured.variantToggles cfg ctx v q.val) := by
    trans sparse x y c.val (Configured.laneToggles cfg ctx .variant)
    · exact dense (fun s => source widths (boolTable B) records pub cfg.zicclsm occupied .variant s j)
        (fun h => Protocol.Tables.select widths (boolTable B) pub .variant h j) c (variant_fits ha ctx)
    rw [Configured.laneToggles, sparse_flatMap]
    let g := fun a i => values x c.val (Configured.variantToggles cfg ctx a i)
    trans (cfg.variants.zipIdx.map fun p => (if p.2 = q.val then 1 else 0) * g p.1 p.2).sum
    · refine congrArg List.sum (List.map_congr_left ?_)
      rintro ⟨a,i⟩ hp
      obtain ⟨hlt, hv'⟩ := List.mem_zipIdx' hp
      have mem : a ∈ cfg.variants := hv' ▸ List.getElem_mem hlt
      rw [sparse_block x y _ (variant_block ha ctx mem i)]
      unfold y
      rw [selAt_variant B widths pub j hf hq]
    · rw [sum_zipIdx_indicator g q.val _ 0]
      simp [hidx, g]
  rw [selected, variant_split, values_append, crossing_values B widths records pub j cfg occupied hot hv]
  refine congrArg (· + _) ?_
  unfold values srcSum
  refine congrArg List.sum (List.map_congr_left fun e he => ?_)
  have checks := line_checks ha (List.mem_of_getElem? hidx)
  have lt := (ordinary_block ctx v q.val (List.all_eq_true.mp checks.1) e he).1
  exact if_congr Iff.rfl (read_ordinary B widths records pub j cfg occupied lt) rfl

end BinaryJoltQed.Constraints.Run.Routing
