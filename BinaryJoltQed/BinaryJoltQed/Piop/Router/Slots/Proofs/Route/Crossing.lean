import BinaryJoltQed.Piop.Router.Slots.Proofs.Route.Variant

/-!
# The Zicclsm crossing correction at control bit three

The crossing correction combines the two family counts with the crossing bit and changes only
control bit three.
-/

namespace BinaryJoltQed.Piop.Router.Slots.Routing

open BinaryJoltQed.Bytecode BinaryJoltQed.Protocol BinaryJoltQed.Protocol.Routes
open BinaryJoltQed.Rv64i (StraddleRecord)
open Layout (ChunkWidths)
open Tables (LaneRouter PublicRows logKRam logKBytecode ofBool)

noncomputable section

variable {T : ℕ} (B : Fin T → Fin 256 → Bool) (widths : ChunkWidths)
  (pub : PublicRows (logKRam widths) (logKBytecode widths)) (j : Fin T)
  (records : List StraddleRecord) (cfg : Configuration) (occupied : Bool)

/-- A stored position indicator is never the restored zero digit in the crossing block. -/
private theorem digit_source (d : ℕ) (hd : d < 8) (hn : d ≠ 0)
    (hot : Tables.OneHot (B j) (Layout.posChunkStart 0) 3) :
    readSource B widths pub j records cfg occupied .variant
        (committedSource (Layout.posChunkStart 0 + d - 1)) =
      if d = posDigit B j 0 then 1 else 0 := by
  let y := Layout.posChunkStart 0 + d - 1
  have hy : y < 256 := by unfold y Layout.posChunkStart; omega
  have he := pos_lt_variantEnd widths 0 y (by unfold y Layout.indicators; omega)
  have hs := srcAt_variant_committed widths (boolTable B) pub j y hy he (x := 512 + y) rfl
  have hp := posTable_oneHot (R := ZMod 2) B j 0 hot ⟨d, hd⟩
  change readSource B widths pub j records cfg occupied .variant (512 + y) = _
  trans srcAt widths (boolTable B) pub .variant j (512 + y)
  · have lt : 512 + y < 2 ^ LaneRouter.sourceBits .variant := by
      simp only [LaneRouter.sourceBits]; omega
    simp only [readSource, srcAt, natExt, Constraints.Run.sourceBits, lt, ↓reduceDIte,
      Constraints.Run.source, show 512 + y ≠ 64 * 13 by omega, show 512 + y ≠ 64 * 14 by omega,
      ↓reduceIte, add_zero]
  · rw [hs]
    simp only [Tables.posTable, Tables.restoredEntry, hn, ↓reduceIte] at hp
    exact hp

/-- Summing the crossing indicators selects exactly the decoded crossing bit. -/
private theorem digit_sum (w q c : ℕ) (hw : w ≤ 8)
    (hot : Tables.OneHot (B j) (Layout.posChunkStart 0) 3) :
    columnSum (readSource B widths pub j records cfg occupied .variant) c
        ((Routes.Configured.crossingDigits w).map fun d =>
          ⟨Constraints.Run.crossingColumn, committedSource (Layout.posChunkStart 0 + d - 1), q⟩) =
      if c = Constraints.Run.crossingColumn then ofBool (straddles w (posDigit B j 0)) else 0 := by
  unfold columnSum Routes.Configured.crossingDigits
  rw [List.map_map, sum_map_filter]
  let value := fun d => if c = Constraints.Run.crossingColumn then
    (ofBool (straddles w d) : ZMod 2) else 0
  refine (congrArg List.sum (List.map_congr_left fun d hd => ?_)).trans
    ((sum_range_indicator (posDigit B j 0) value 8).trans (ite_eq_left (posDigit_lt B j 0)))
  have lt := List.mem_range.mp hd
  dsimp only [Function.comp_apply, value]
  by_cases cross : straddles w d = true
  · have hn : d ≠ 0 := by simp [straddles] at cross; omega
    rw [digit_source B widths pub j records cfg occupied d lt hn hot]
    by_cases hc : c = Constraints.Run.crossingColumn <;> simp [cross, hc, Ne.symm]
  · simp [cross, ofBool]

/-- Ordinary committed columns vanish at both count indices, even for oversized layouts. -/
private theorem count_sources :
    readSource B widths pub j records cfg occupied .variant (64 * 13) =
        Constraints.Run.familyCount records false j ∧
    readSource B widths pub j records cfg occupied .variant (64 * 14) =
        Constraints.Run.familyCount records true j := by
  have raw (n : ℕ) (lo : 832 ≤ n) (hi : n < 1024) :
      readSource B widths pub j records cfg occupied .variant n =
        (if n = 64 * 13 then Constraints.Run.familyCount records false j else 0) +
        (if n = 64 * 14 then Constraints.Run.familyCount records true j else 0) := by
    have lt : n < 2 ^ LaneRouter.sourceBits .variant := hi
    have hs : ∀ m : Fin 8, (Tables.slice n 6 4).val ≠ m.val := by
      intro m; simp only [Tables.slice, Nat.reducePow]; omega
    have hc : Tables.variantBits widths (boolTable B) ⟨n, lt⟩ j = 0 := by
      unfold Tables.variantBits Tables.column
      simp only [show ¬ n - 512 < 256 by omega, ↓reduceDIte, ite_self]
    simp only [readSource, natExt, Constraints.Run.sourceBits, lt, ↓reduceDIte, Constraints.Run.source,
      Tables.source, hs, ↓reduceIte, zero_mul, Finset.sum_const_zero, show n ≠ 768 by omega, zero_add, add_zero]
    erw [hc, zero_add]
  constructor <;> rw [raw _ (by decide) (by decide)] <;> norm_num

/-- The correction block contributes precisely the two counts and the crossing bit. -/
theorem crossing (q c : ℕ) (hot : Tables.OneHot (B j) (Layout.posChunkStart 0) 3)
    {v : Variant} (hl : (Constraints.Run.laneRow cfg B widths pub j).variant = some v) :
    columnSum (readSource B widths pub j records cfg occupied .variant) c
      (Routes.Configured.crossingToggles cfg v q) =
        if c = Constraints.Run.crossingColumn then
          Constraints.Run.crossingCorrection cfg B widths records pub j else 0 := by
  unfold Routes.Configured.crossingToggles Constraints.Run.crossingCorrection
  by_cases hz : cfg.zicclsm = true
  case neg => simp [hz, columnSum]
  simp only [hz, ↓reduceIte, column_append]
  obtain ⟨h₁, h₂⟩ := count_sources B widths pub j records cfg occupied
  have he : (laneParts B widths j).pos.toNat % 8 = posDigit B j 0 := by
    have := posDigit_lt B j 0
    rw [laneParts_pos_toNat]
    omega
  simp only [Constraints.Run.crossingBit, BytecodeRow.crossesWord, hl, Option.bind_some, he, hz,
    Bool.true_and, ← show Constraints.Run.crossingColumn = Lane.controlResidualColumn + 3 from rfl]
  cases ha : v.line.access with
  | none =>
    by_cases hc : c = Constraints.Run.crossingColumn <;>
      simp [Routes.Configured.countSources, columnSum, h₁, h₂, hc, Ne.symm]
  | some a =>
    have hw : a.width ≤ 8 := by
      cases v <;> simp [Variant.line] at ha <;> subst a <;> decide
    by_cases h : 2 ≤ a.width
    · simp only [h, ↓reduceIte]
      rw [digit_sum B widths pub j records cfg occupied _ _ _ hw hot]
      by_cases hc : c = Constraints.Run.crossingColumn <;>
        simp [Routes.Configured.countSources, columnSum, h₁, h₂, hc, Ne.symm]
      ring
    · have hn : straddles a.width (posDigit B j 0) = false := by simp [straddles]; omega
      by_cases hc : c = Constraints.Run.crossingColumn <;>
        simp [h, hn, Routes.Configured.countSources, columnSum, h₁, h₂, hc, Ne.symm]

end

end BinaryJoltQed.Piop.Router.Slots.Routing
