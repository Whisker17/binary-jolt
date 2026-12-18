import BinaryJoltQed.Exec.Defs.Chunks
import BinaryJoltQed.Exec.FetchedOpenings
import BinaryJoltQed.Exec.OpeningPoints

/-!
# Chunk openings and the RAM address product

The openings of `Exec/Defs/Chunks.lean` against `specOpening` of the spec's tables
(`VirtualPolynomial.table`), under `Inputs.Represents`, with `B = inp.committed.toBits ctx.logT`.
`openChunks_eq` gives the openings of `ramRaChunk i`, `bytecodeRaChunk i`, `mirrorChunk i`,
`mirrorFlip i` and `ramRa`, for every index `i` (both sides are `none` past the layout), and
`openChunks_of_not_isChunkId` gives `none` for every other id. The steps are `chunkOpening_spec`
(the opening of one chunk is the extension of its table of restored entries, or of the entries
at the complemented digit with `flip`), `sum_eq_ramRa` (the `eq`-weighted sum of `ramRa` over the
addresses is `cycleClaim` over the RAM chunks, by `cycleClaim_eq_of_fits` of
`Exec/FetchedOpenings.lean`) and `openRamRa_eq` (the opening of `ramRa`), and
`Widths.ramChunks_eq` and `Widths.constraintChunks_eq` say that the restated layouts are
`Layout.ramChunks` and `Layout.constraintChunks`. Every digit `eq` table has one entry per digit
of one chunk, at most $2^6$ entries under Rust's width cap (`WidthsChecked`), and the cycle `eq`
table has $T$ entries.

No table of $2^a$ entries is built, so no theorem needs a bound on $2^a$. The chunk widths come
from `chunkWidth_ramChunk` and `chunkWidth_bytecodeChunk` of `Exec/OpeningPoints.lean`. No
theorem assumes that a chunk is one-hot.
-/

namespace BinaryJoltQed.Exec

open Protocol Tables Layout
open Protocol.BooleanTable (ofTwo)

/-! ## Chunk layout -/

/-- The restated RAM chunks are the spec's `Layout.ramChunks`. -/
theorem Widths.ramChunks_eq (w : Widths) :
    w.ramChunks = Layout.ramChunks w.toChunkWidths := by
  apply List.ext_getElem
  · simp [Widths.ramChunks, Layout.ramChunks, Widths.toChunkWidths]
  · intro n h1 h2
    simp only [Widths.ramChunks, List.length_map, List.length_range] at h1
    simp [Widths.ramChunks, Layout.ramChunks, chunkStart, ramChunk,
      placementWidths, startAtNat_eq, Widths.toChunkWidths, h1, fixedColumns]

/-- The restated constraint-order chunks are the spec's `Layout.constraintChunks`. -/
theorem Widths.constraintChunks_eq (w : Widths) :
    w.constraintChunks = Layout.constraintChunks w.toChunkWidths := by
  rw [Widths.constraintChunks, Layout.constraintChunks, Widths.bytecodeChunks_eq,
    Widths.ramChunks_eq]
  rfl

/-- Under Rust's width cap every chunk of the constraint order has at most six digit bits. -/
theorem snd_le_of_mem_constraintChunks {widths : ChunkWidths} (h : WidthsChecked widths)
    {p : ℕ × ℕ} (hp : p ∈ Layout.constraintChunks widths) : p.2 ≤ 6 := by
  have hm : p.2 ∈ (Layout.constraintChunks widths).map Prod.snd := List.mem_map_of_mem hp
  rw [Layout.constraintChunks, List.map_append, List.map_append, map_snd_bytecodeChunks,
    map_snd_ramChunks] at hm
  simp only [List.mem_append, List.map_cons, List.map_nil, List.mem_cons, List.not_mem_nil,
    or_false] at hm
  rcases hm with (hb | hr) | h3 | h3
  · exact (h.1.2.2 _ hb).2
  · exact (h.2.2.2 _ hr).2
  all_goals omega

theorem two_pow_lt_size {w : ℕ} (hw : w ≤ 6) : 2 ^ w < USize.size :=
  Nat.lt_of_le_of_lt (Nat.pow_le_pow_right (by norm_num) hw)
    (Nat.lt_of_lt_of_le (by norm_num) USize.le_size)

/-! ## One chunk -/

section Chunk

variable {F : Type} [Field F] [CharP F 2] [Inhabited F]

/-- The opening of one chunk is the extension of its table: the restored entries of the chunk
`(s, w)`, or with `flip` the entries at the complemented digit $2^w-1-v$. The table's width `k`
is any expression equal to `w`. -/
theorem chunkOpening_spec (c : Committed) {logT s w k : ℕ} (hk : k = w)
    (hw : 2 ^ w < USize.size) (ht : 2 ^ logT < USize.size) (flip : Bool)
    (T : Fin (2 ^ k) → Fin (2 ^ logT) → F)
    (hT : ∀ q j, T q j =
      ofBool (chunkBit c j.val s k (if flip then 2 ^ k - (q.val + 1) else q.val)))
    (u : Array F) :
    chunkOpening c logT s w flip u = specOpening (some (ofTwo k logT T)) u := by
  subst hk
  unfold chunkOpening
  by_cases hu : u.size = k + logT
  · rw [ite_eq_left hu, specOpening, dite_eq_left (show u.size = (ofTwo k logT T).arity from hu)]
    dsimp only
    congr 1
    refine Eq.trans ?_ (BooleanTable.extension_ofTwo_sum k logT T
      fun i : Fin (k + logT) => u[i.val]'(by rw [hu]; exact i.isLt)).symm
    rw [extract_high_of_size u hu]
    unfold EvalContext.mleAt
    simp_rw [Finset.mul_sum]
    rw [Finset.sum_comm, sumRange_eq, Finset.sum_range]
    refine Finset.sum_congr rfl fun j _ => ?_
    have hX := mleBool_extract u (o := 0) (w := k) (by omega) hw
      fun v => chunkBit c j.val s k (if flip then 2 ^ k - (v + 1) else v)
    rw [zero_add] at hX
    rw [eqTable_getElem ht, hX, ← Fin.sum_univ_eq_sum_range (fun v => eqN (fun i => u[i]!) 0 k v *
      ofBool (chunkBit c j.val s k (if flip then 2 ^ k - (v + 1) else v))), Finset.mul_sum]
    refine Finset.sum_congr rfl fun q _ => ?_
    simp only [Fin.val_castAdd, Fin.val_natAdd]
    rw [hT, eq_eqN (fun a : Fin k => u[a.val]'(by rw [hu]; omega)) 0 (fun i => u[i]!)
      (fun i => by rw [zero_add, getElem!_pos u _ (by rw [hu]; omega)])]
    ring
  · rw [ite_eq_right hu, specOpening_of_size_ne _ _ hu]

end Chunk

/-! ## The RAM address product -/

section Openings

variable {F : Type} [Field F] [CharP F 2] [Inhabited F] {inp : Inputs F} {ctx : EvalContext F}

omit [Inhabited F] in
theorem Inputs.Represents.ram_lt (h : inp.Represents ctx) :
    ∀ p ∈ inp.widths.ramChunks, 2 ^ p.2 < USize.size := by
  intro p hp
  rw [Widths.ramChunks_eq, h.widths] at hp
  exact two_pow_lt_size (snd_le_of_mem_constraintChunks h.widthsChecked
    (by rw [Layout.constraintChunks]; simp [hp]))

/-- The `eq`-weighted sum of `ramRa` over the addresses, at the first $a$ coordinates of `u`, is
`cycleClaim` over the RAM chunks at cycle `j`. -/
theorem sum_eq_ramRa (h : inp.Represents ctx) (u : Array F) (hu : logKRam ctx.widths ≤ u.size)
    (j : Fin (2 ^ ctx.logT)) :
    ∑ q : Fin (2 ^ logKRam ctx.widths),
        eq (fun a : Fin (logKRam ctx.widths) => u[a.val]'(by omega)) (bits q) *
          Tables.ramRa ctx.widths (inp.committed.toBits ctx.logT) q j =
      cycleClaim inp.committed j.val (chunkTables u inp.widths.ramChunks 0) := by
  have hW : ((Layout.ramChunks ctx.widths).map Prod.snd).sum = logKRam ctx.widths := by
    rw [map_snd_ramChunks]
    rfl
  have hfit := h.ram_lt
  rw [Widths.ramChunks_eq, h.widths] at hfit
  rw [Widths.ramChunks_eq, h.widths,
    cycleClaim_eq_of_fits inp.committed j u _ 0 (by rw [zero_add, hW]; exact hu) hfit, hW,
    ← Fin.sum_univ_eq_sum_range (fun k => eqN (fun i => u[i]!) 0 (logKRam ctx.widths) k *
      chunkProduct (inp.committed.toBits ctx.logT : Fin (2 ^ ctx.logT) → Fin 256 → F)
        (Layout.ramChunks ctx.widths) k j)]
  refine Finset.sum_congr rfl fun q _ => ?_
  rw [eq_eqN _ 0 (fun i => u[i]!) (fun i => by rw [zero_add, getElem!_pos u _ (by omega)])]
  rfl

/-- The opening of `ramRa` is the spec's. -/
theorem openRamRa_eq (h : inp.Represents ctx) (u : Array F) :
    openRamRa inp u = specOpening (VirtualPolynomial.table ctx
      (inp.committed.toBits ctx.logT) .ramRa) u := by
  simp only [VirtualPolynomial.table]
  have hK : inp.widths.logKRam = logKRam ctx.widths := by rw [← h.widths]; rfl
  unfold openRamRa
  rw [h.logT, hK]
  by_cases hu : u.size = logKRam ctx.widths + ctx.logT
  · rw [ite_eq_left hu, specOpening,
      dite_eq_left (show u.size = (ofTwo (logKRam ctx.widths) ctx.logT
        (Tables.ramRa ctx.widths (inp.committed.toBits ctx.logT))).arity from hu)]
    congr 1
    refine Eq.trans ?_ (BooleanTable.extension_ofTwo_sum _ _ _
      fun i : Fin (logKRam ctx.widths + ctx.logT) => u[i.val]'(by rw [hu]; exact i.isLt)).symm
    rw [extract_high_of_size u hu]
    unfold claimSum EvalContext.mleAt
    simp_rw [Finset.mul_sum]
    rw [Finset.sum_comm, sumRange_eq, Finset.sum_range]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [eqTable_getElem h.logT_fits, ← sum_eq_ramRa h u (by omega) j, Finset.mul_sum]
    exact Finset.sum_congr rfl fun q _ => by
      simp only [Fin.val_castAdd, Fin.val_natAdd]
      ring
  · rw [ite_eq_right hu, specOpening_of_size_ne _ _ hu]

/-! ## The chunk openings -/

/-- The ids `openChunks` opens: the four chunk families at every index, and `ramRa`. -/
def isChunkId : VirtualPolynomial → Bool
  | .ramRaChunk _ | .bytecodeRaChunk _ | .mirrorChunk _ | .mirrorFlip _ | .ramRa => true
  | _ => false

/-- The chunk and `ramRa` openings are the spec's openings, for every chunk index. -/
theorem openChunks_eq (h : inp.Represents ctx) {v : VirtualPolynomial} (hv : isChunkId v = true)
    (u : Array F) :
    openChunks inp v u =
      specOpening (VirtualPolynomial.table ctx (inp.committed.toBits ctx.logT) v) u := by
  have ht := h.logT_fits
  cases v <;> simp only [isChunkId, Bool.false_eq_true] at hv
  · -- ramRa
    exact openRamRa_eq h u
  · -- bytecodeRaChunk
    rename_i i
    simp only [openChunks, VirtualPolynomial.table, Widths.bytecodeChunks_eq, h.widths, h.logT]
    by_cases hi : i < ctx.widths.bytecode.length
    · rw [dite_eq_left hi, List.getElem?_eq_getElem (by simpa [Layout.bytecodeChunks] using hi)]
      refine chunkOpening_spec _ (by simp [Layout.bytecodeChunks, chunkWidth_bytecodeChunk])
        (two_pow_lt_size (snd_le_of_mem_constraintChunks h.widthsChecked
          (by rw [Layout.constraintChunks]; simp [List.getElem_mem]))) ht false _
        (fun q j => ?_) u
      simp only [Layout.bytecodeChunks, List.getElem_map, List.getElem_finRange,
        Bool.false_eq_true, ↓reduceIte]
      exact restoredEntry_toBits _ j _ _ _
    · rw [dite_eq_right hi, List.getElem?_eq_none (by simpa [Layout.bytecodeChunks] using hi)]
      rfl
  · -- ramRaChunk
    rename_i i
    simp only [openChunks, VirtualPolynomial.table, Widths.ramChunks_eq, h.widths, h.logT]
    by_cases hi : i < ctx.widths.ram.length
    · rw [dite_eq_left hi, List.getElem?_eq_getElem (by simpa [Layout.ramChunks] using hi)]
      refine chunkOpening_spec _ (by simp [Layout.ramChunks, chunkWidth_ramChunk])
        (two_pow_lt_size (snd_le_of_mem_constraintChunks h.widthsChecked
          (by rw [Layout.constraintChunks]; simp [List.getElem_mem]))) ht false _
        (fun q j => ?_) u
      simp only [Layout.ramChunks, List.getElem_map, List.getElem_finRange,
        Bool.false_eq_true, ↓reduceIte]
      exact restoredEntry_toBits _ j _ _ _
    · rw [dite_eq_right hi, List.getElem?_eq_none (by simpa [Layout.ramChunks] using hi)]
      rfl
  · -- mirrorChunk
    rename_i i
    simp only [openChunks, VirtualPolynomial.table, h.logT]
    rw [Widths.constraintChunks_eq, h.widths]
    by_cases hi : i < (certifiedIndices (Layout.constraintChunks ctx.widths)).length
    · have hc := (certifiedIndices (Layout.constraintChunks ctx.widths))[i].isLt
      simp only [hi, ↓reduceDIte, List.getElem?_eq_getElem hc]
      refine chunkOpening_spec _ rfl
        (two_pow_lt_size (snd_le_of_mem_constraintChunks h.widthsChecked (List.getElem_mem hc)))
        ht false _ (fun q j => ?_) u
      exact restoredEntry_toBits _ j _ _ _
    · simp [hi]
  · -- mirrorFlip
    rename_i i
    simp only [openChunks, VirtualPolynomial.table, h.logT]
    rw [Widths.constraintChunks_eq, h.widths]
    by_cases hi : i < (certifiedIndices (Layout.constraintChunks ctx.widths)).length
    · have hc := (certifiedIndices (Layout.constraintChunks ctx.widths))[i].isLt
      simp only [hi, ↓reduceDIte, List.getElem?_eq_getElem hc]
      refine chunkOpening_spec _ rfl
        (two_pow_lt_size (snd_le_of_mem_constraintChunks h.widthsChecked (List.getElem_mem hc)))
        ht true _ (fun q j => ?_) u
      simp only [Tables.mirrorFlip, Tables.mirrorChunk, Fin.val_rev, ↓reduceIte]
      exact restoredEntry_toBits _ j _ _ _
    · simp [hi]

omit [CharP F 2] in
/-- `openChunks` opens no other id. -/
theorem openChunks_of_not_isChunkId {v : VirtualPolynomial} (hv : isChunkId v = false)
    (u : Array F) : openChunks inp v u = none := by
  cases v <;> simp_all [isChunkId, openChunks]

end Openings

end BinaryJoltQed.Exec
