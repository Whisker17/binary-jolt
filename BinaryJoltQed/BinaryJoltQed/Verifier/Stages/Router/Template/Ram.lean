import BinaryJoltQed.Protocol.Routes

/-!
# The RAM walk

`ramSources widths` lists, for each RAM address bit from 3 on, the Variant sources that the
`.RamAddress` arm of `Routes.variantSources` gives it (`ramSources_spec`). It takes one forward
walk over the RAM chunk widths, carrying the next free column and placing each chunk as
`Layout.startAt` does, where `Routes.ramAddressDigit` rebuilds `Layout.ramChunks` per bit.
-/

namespace BinaryJoltQed.Verifier.Stages.Router.Template

open BinaryJoltQed.Protocol BinaryJoltQed.Protocol.Routes
open Layout (ChunkWidths padStart indicators startAt fixedColumns)

/-- The sources of the address bits of RAM chunks of widths `ks` placed from column `s`, lowest bit
first: chunk `k` at `p = padStart s k` gives its digit bit `d` the sources
`indicatorSources p k d`. Each digit bit filters a fresh `List.range` of the chunk's
$2^k - 1$ indicators, so a chunk of width `k` costs $k (2^k - 1)$ indicator tests and as many
list cells, plus one `padStart` per chunk; for an admissible layout (`k ≤ 7`, at most 175
indicator columns) that is at most 1,225 tests. Each chunk also builds `List.range k`, maps it to
its `k` source lists and copies those `k` cells once in `++`. -/
def ramWalk : Nat → List Nat → List (List Nat)
  | _, [] => []
  | s, k :: ks =>
      let p := padStart s k
      (List.range k).map (indicatorSources p k) ++ ramWalk (p + indicators k) ks

/-- The Variant sources of RAM address bit `3 + i` at entry `i`: one walk over `widths.ram`
(`ramWalk`'s cost) and one `List.toArray`. -/
def ramSources (widths : ChunkWidths) : Array (List Nat) :=
  (ramWalk fixedColumns widths.ram).toArray

/-- The `(start, width)` pairs of chunks of widths `ks` placed from column `s`: a constant number of
`padStart` and `indicators` calls per width. Used only in proofs. -/
def placeChunks : Nat → List Nat → List (Nat × Nat)
  | _, [] => []
  | s, k :: ks => (padStart s k, k) :: placeChunks (padStart s k + indicators k) ks

/-- Placing a prefix of a width list reads only the prefix. -/
theorem startAt_append (s : Nat) (ks ks' : List Nat) (i : Nat) (hi : i < ks.length) :
    startAt s (ks ++ ks') i = startAt s ks i := by
  induction ks generalizing s i with
  | nil => simp at hi
  | cons k ks ih =>
    cases i with
    | zero => rfl
    | succ i => exact ih _ _ (by simp at hi; omega)

/-- Chunk `i` of the placement starts where `startAt` puts it. -/
theorem placeChunks_eq (s : Nat) (ks : List Nat) :
    placeChunks s ks = (List.range ks.length).map fun i => (startAt s ks i, ks.getD i 0) := by
  induction ks generalizing s with
  | nil => rfl
  | cons k ks ih =>
    simp only [placeChunks, ih, List.length_cons, List.range_succ_eq_map, List.map_cons,
      List.map_map, Function.comp_def]
    rfl

/-- The RAM chunks are the RAM widths placed from `fixedColumns`. -/
theorem ramChunks_eq (widths : ChunkWidths) :
    Layout.ramChunks widths = placeChunks fixedColumns widths.ram := by
  refine List.ext_getElem (by simp [Layout.ramChunks, placeChunks_eq]) fun i h₁ h₂ => ?_
  simp only [Layout.ramChunks, List.getElem_map, List.getElem_finRange, placeChunks_eq,
    List.getElem_range, Layout.chunkStart, Layout.ramChunk, Layout.placementWidths, Fin.cast_mk]
  have hi : i < widths.ram.length := by simpa [placeChunks_eq] using h₂
  rw [startAt_append _ _ _ _ hi]
  simp [List.getD_eq_getElem?_getD, hi]

/-- Entry `bit - low` of the walk from address bit `low` holds the sources of the digit that
`ramAddressDigit.go` finds for `bit`. -/
theorem ramWalk_getD (bit : Nat) :
    ∀ (low s : Nat) (ks : List Nat), low ≤ bit →
      (ramWalk s ks).getD (bit - low) [] =
        match ramAddressDigit.go bit low (placeChunks s ks) with
        | some ((s, k), d) => indicatorSources s k d
        | none => []
  | _, _, [], _ => by simp [ramWalk, placeChunks, ramAddressDigit.go]
  | low, s, k :: ks, hlow => by
    simp only [ramWalk, placeChunks, ramAddressDigit.go]
    by_cases hb : bit < low + k
    · have hc : low ≤ bit ∧ bit < low + k := ⟨hlow, hb⟩
      simp only [hc, and_self, ↓reduceIte, List.getD_eq_getElem?_getD]
      rw [List.getElem?_append_left (by simp; omega)]
      simp [show bit - low < k by omega]
    · have hc : ¬(low ≤ bit ∧ bit < low + k) := by omega
      simp only [hc, ↓reduceIte]
      have ih := ramWalk_getD bit (low + k) (padStart s k + indicators k) ks (by omega)
      simp only [List.getD_eq_getElem?_getD] at ih ⊢
      rw [List.getElem?_append_right (by simp; omega), List.length_map, List.length_range,
        show bit - low - k = bit - (low + k) by omega, ih]

/-- Entry `bit - 3` of the walk holds the sources of RAM address bit `bit`, which are those of
the `.RamAddress` arm of `Routes.variantSources`. -/
theorem ramSources_spec (widths : ChunkWidths) (bit : Nat) (hbit : 3 ≤ bit) :
    (ramSources widths).getD (bit - 3) [] =
      match ramAddressDigit widths bit with
      | some ((s, k), d) => indicatorSources s k d
      | none => [] := by
  simp only [ramSources, Array.getD_eq_getD_getElem?, List.getElem?_toArray]
  rw [← List.getD_eq_getElem?_getD, ramAddressDigit, ramChunks_eq]
  exact ramWalk_getD bit 3 _ _ hbit

/-- Past the last placed chunk's bits, `ramAddressDigit.go` finds no digit. -/
theorem go_placeChunks_none (bit : Nat) :
    ∀ (low s : Nat) (ks : List Nat), low + ks.sum ≤ bit →
      ramAddressDigit.go bit low (placeChunks s ks) = none
  | _, _, [], _ => rfl
  | low, s, k :: ks, h => by
    simp only [placeChunks, ramAddressDigit.go, List.sum_cons] at h ⊢
    have hc : ¬(low ≤ bit ∧ bit < low + k) := by omega
    simp only [hc, ↓reduceIte]
    exact go_placeChunks_none bit _ _ ks (by omega)

/-- At and above the byte-address bit `3 + logKRam widths`, no RAM chunk holds the bit. -/
theorem ramAddressDigit_none (widths : ChunkWidths) (bit : Nat)
    (h : 3 + Tables.logKRam widths ≤ bit) : ramAddressDigit widths bit = none := by
  rw [ramAddressDigit, ramChunks_eq]
  exact go_placeChunks_none bit 3 _ _ h

end BinaryJoltQed.Verifier.Stages.Router.Template
