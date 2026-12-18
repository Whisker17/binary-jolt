import BinaryJoltQed.Exec.Chunks
import BinaryJoltQed.Exec.Derived
import BinaryJoltQed.Verifier.Stages.Batch

/-!
# Chunk openings from the column values

Batch `reduce.cycles` reads the openings of the virtual chunk tables `bytecodeRaChunk`,
`ramRaChunk`, `mirrorChunk` and `mirrorFlip` at the round point $r_6$. They are not on the wire:
the verifier computes them from the 256 column values
(`crates/binary-jolt-verifier/src/stages/reduce/cycles/mod.rs::ReduceCyclesBatchSumchecks::expand`).
Chunk $c$ with start column $s$ and width $k$ stores digits $1, \ldots, 2^k - 1$ in the columns
$s + v - 1$ and restores digit 0 as one plus their sum (`Tables.restoredEntry`), so its opening
at a digit point $u$ and $r_6$ is
$$\mathrm{eq}(u, 0)\Bigl(1 + \sum_{v=1}^{2^k-1} \mathit{claimedRow}_{s+v-1}\Bigr) +
\sum_{v=1}^{2^k-1} \mathrm{eq}(u, v)\, \mathit{claimedRow}_{s+v-1},$$
since $\sum_j \mathrm{eq}(r_6, j) = 1$ (`points.rs::chunk`, `points.rs::ChunkWeights::evaluate`,
under `crates/binary-jolt-verifier/src/`). The flipped opening reads the same `eq` table at the
complemented digit $2^k - 1 - v$ (`points.rs::ChunkWeights::evaluate_complement`), which is the
spec's `mirrorFlip` table.

- `chunkValue`: the formula, from an `eq` table of the digit point; `chunkPair` gives both
  openings of one chunk from one `eq` table.
- `placeFrom`, `chunkList`: the `(start, width)` pairs of the chunks in `Layout::chunks()` order,
  one walk over the widths (`chunkList_eq`: they are `Layout.constraintChunks`).
- `digitPoints`: the digit point of every chunk in the same order, the slices of $a_{\rm bc}$,
  then of $a_{\rm ram}$, then $x_{6:9}$ and $x_{9:12}$.
- `specOpening_chunkValue`: if every column value is the spec's opening of its column at $r$,
  then `chunkValue` is the spec's opening of the chunk's table at $(u, r)$.
- `chunk_column_lt`: on an admissible layout every chunk column is below 256, so no column read
  of `chunkValue` falls past the column vector, where Rust would report `MissingColumn`.
-/

namespace BinaryJoltQed.Verifier.Stages.Reduce

open BinaryJoltQed.Protocol BinaryJoltQed.Exec BinaryJoltQed.Verifier.Transcript
open Protocol.BooleanTable (ofOne ofTwo)

/-! ## The values -/

/-- Column `y` of the column values, zero from 256 on. One read. -/
def colAt (claimedRow : Vector F128 256) (y : Nat) : F128 := claimedRow.toArray.getD y 0

/-- The opening of the chunk with start column `s` and width `k`, from the `eq` table `e` of its
digit point, at the complemented digit with `flip`: $2^k$ products and $2^{k+1}$ additions. -/
def chunkValue (claimedRow : Vector F128 256) (s k : Nat) (e : Array F128) (flip : Bool) : F128 :=
  let digit (v : Nat) : Nat := if flip then 2 ^ k - 1 - v else v
  e[digit 0]! * (1 + sumRange (2 ^ k - 1) fun w => colAt claimedRow (s + w)) +
    sumRange (2 ^ k - 1) fun w => e[digit (w + 1)]! * colAt claimedRow (s + w)

/-- Both openings of chunk `p = (start, width)` at the digit point `u`, the chunk and its flip,
from one `eq` table of $2^{|u|}$ entries. When `u` has the chunk's width $k$ = `p.2`, the table
has $2^k$ entries and the cost is $O(2^k)$ field operations; every digit point of `digitPoints`
has its chunk's width (`map_length_digitPoints`). -/
def chunkPair (claimedRow : Vector F128 256) (p : Nat × Nat) (u : List F128) : F128 × F128 :=
  let e := eqTable u.toArray
  (chunkValue claimedRow p.1 p.2 e false, chunkValue claimedRow p.1 p.2 e true)

/-- The `(start, width)` pairs of chunks of widths `ks` placed in order from column `s`, each
after the previous one's indicators, with the sheet padding of `Layout.padStart`: one step per
chunk (`Layout::address_chunks`, `crates/binary-jolt-arith/src/layout.rs::address_chunks`). -/
def placeFrom : Nat → List Nat → List (Nat × Nat)
  | _, [] => []
  | s, k :: ks =>
    let s' := Layout.padStart s k
    (s', k) :: placeFrom (s' + Layout.indicators k) ks

/-- The chunks in `Layout::chunks()` order (`crates/binary-jolt-arith/src/layout.rs::chunks`):
the bytecode chunks, the RAM chunks, then the two position chunks. One `placeFrom` walk over the
$m_{\rm ram} + m_{\rm bc}$ widths in placement order, RAM first, after one append that builds that
list; a split at $m_{\rm ram}$, one `drop` and one `take`, each reading the RAM list length; and
two appends: $O(N)$ steps. -/
def chunkList (w : Layout.ChunkWidths) : List (Nat × Nat) :=
  let placed := placeFrom Layout.fixedColumns (Layout.placementWidths w)
  placed.drop w.ram.length ++ placed.take w.ram.length ++ Layout.posChunks

/-- The digit points of the chunks in `chunkList` order: consecutive slices of $a_{\rm bc}$ and
$a_{\rm ram}$ (`ChunkMirror::new_shared`,
`crates/binary-jolt-verifier/src/stages/reduce/cycles/chunk_mirror.rs::ChunkMirror::new_shared`),
then $x_{6:9}$ and $x_{9:12}$: one read per coordinate, $b + a + 6$ reads, and two list appends
of at most $N$ steps each. -/
def digitPoints (w : Layout.ChunkWidths) (aBc aRam x : Array F128) : List (List F128) :=
  chunkPointsAt aBc w.bytecode 0 ++ chunkPointsAt aRam w.ram 0 ++
    [(slicePt x 6 3).toList, (slicePt x 9 3).toList]

/-- The chunk openings of every chunk, in `chunkList` order: one `chunkList`, one zip and one
`chunkPair` per chunk. When each point of `pts` has its chunk's width, as the points of
`digitPoints` do (`map_length_digitPoints`), that is $O(\sum_c 2^{k_c})$ field operations. -/
def projections (claimedRow : Vector F128 256) (w : Layout.ChunkWidths) (pts : List (List F128)) :
    Array (F128 × F128) :=
  ((chunkList w).zip pts |>.map fun (p, u) => chunkPair claimedRow p u).toArray

/-- The point of chunk `c` of `pts` followed by `r`, empty past the last chunk: a walk of $c$
steps down `pts` or to the end of the list, one conversion of the selected digit list `u` to
an array when present, and one append of $|u| + |r|$ coordinates. -/
def chunkPoint (pts : List (List F128)) (c : Nat) (r : Array F128) : Array F128 :=
  match pts[c]? with
  | some u => u.toArray ++ r
  | none => #[]

/-! ## The chunk list -/

theorem placeFrom_eq : ∀ (s : Nat) (ks : List Nat),
    placeFrom s ks =
      (List.finRange ks.length).map fun i : Fin ks.length => (Layout.startAt s ks i.val, ks[i])
  | _, [] => rfl
  | s, k :: ks => by
    rw [placeFrom, placeFrom_eq _ ks]
    simp [List.finRange_succ, Layout.startAt, Function.comp_def]

theorem length_placeFrom (s : Nat) (ks : List Nat) : (placeFrom s ks).length = ks.length := by
  simp [placeFrom_eq]

/-- `chunkList` is `Layout.constraintChunks`. -/
theorem chunkList_eq (w : Layout.ChunkWidths) : chunkList w = Layout.constraintChunks w := by
  rw [chunkList, Layout.constraintChunks_eq]
  congr 2
  · apply List.ext_getElem
    · simp [length_placeFrom, Layout.placementWidths, Layout.bytecodeChunks]
    · intro n h₁ h₂
      simp [placeFrom_eq, Layout.bytecodeChunks, Layout.chunkStart, Layout.bytecodeChunk,
        Layout.placementWidths]
  · apply List.ext_getElem
    · simp [length_placeFrom, Layout.placementWidths, Layout.ramChunks]
    · intro n h₁ h₂
      simp only [List.length_take, length_placeFrom, Layout.placementWidths, List.length_append,
        Layout.ramChunks, List.length_map, List.length_finRange] at h₁ h₂
      simp [placeFrom_eq, Layout.ramChunks, Layout.chunkStart, Layout.ramChunk,
        Layout.placementWidths, List.getElem_append_left h₂]

/-! ## Sums of `eq` -/

section Sums

variable {F : Type} [Field F] [CharP F 2]

/-- $\sum_j \mathrm{eq}(r, j) = 1$. -/
theorem mleAt_one : ∀ {n : Nat} (r : Fin n → F), EvalContext.mleAt r (fun _ => (1 : F)) = 1
  | 0, r => by simp [EvalContext.mleAt, eq]
  | n + 1, r => by
    have : Inhabited F := ⟨0⟩
    rw [← Fin.cons_self_tail r, mleAt_cons, CharTwo.add_self_eq_zero, mul_zero, add_zero]
    exact mleAt_one _

/-- The extension in $j$ of a restored entry: the column value for a stored digit, and one plus
the sum of the chunk's column values for digit 0. -/
theorem mleAt_restoredEntry {logT : Nat} (B : Fin (2 ^ logT) → Fin 256 → F) (r : Fin logT → F)
    (claimedRow : Nat → F)
    (hC : ∀ y, EvalContext.mleAt r (fun j => Tables.column B j y) = claimedRow y)
    (col : Nat → Nat) (k v : Nat) :
    EvalContext.mleAt r (fun j => Tables.restoredEntry B col k v j) =
      if v = 0 then 1 + ∑ w ∈ Finset.Ico 1 (2 ^ k), claimedRow (col w)
      else claimedRow (col v) := by
  unfold Tables.restoredEntry
  split_ifs with hv
  · have h1 := mleAt_one r
    simp only [EvalContext.mleAt, mul_one] at h1
    simp only [EvalContext.mleAt, mul_add, Finset.sum_add_distrib, mul_one, Finset.mul_sum]
    rw [Finset.sum_comm, h1]
    congr 1
    refine Finset.sum_congr rfl fun w _ => ?_
    rw [← hC, EvalContext.mleAt]
  · exact hC _

end Sums

/-! ## Against the spec -/

/-- A column value is the spec's opening of its column, also past 256, where both are zero. -/
theorem mleAt_column {logT : Nat} (B : Fin (2 ^ logT) → Fin 256 → F128) (r : Fin logT → F128)
    (claimedRow : Vector F128 256)
    (hC : ∀ y < Layout.width,
      specOpening (some (ofOne logT fun j => Tables.column B j y)) (Array.ofFn r) =
        some (colAt claimedRow y))
    (y : Nat) : EvalContext.mleAt r (fun j => Tables.column B j y) = colAt claimedRow y := by
  by_cases hy : y < Layout.width
  · have h := (specOpening_ofFn (ofOne logT fun j => Tables.column B j y) r).symm.trans (hC y hy)
    rw [BooleanTable.extension_ofOne] at h
    exact Option.some.inj h
  · have hy' : ¬ y < 256 := hy
    simp [EvalContext.mleAt, Tables.column, hy', colAt, Array.getD_eq_getD_getElem?]

/-- **The chunk projection is the spec's opening.** If every column value is the spec's opening
of its column at `r`, then `chunkValue` at the `eq` table of `u` is the opening at `u ++ r` of a
chunk table whose entries are the restored entries of the chunk with start `s` and width `k`, or
of its complemented digit with `flip`. The width `k'` of the table is any expression equal to
`k`. -/
theorem specOpening_chunkValue {logT : Nat} (B : Fin (2 ^ logT) → Fin 256 → F128)
    (r : Array F128) (claimedRow : Vector F128 256)
    (hC : ∀ y < Layout.width,
      specOpening (some (ofOne logT fun j => Tables.column B j y)) r = some (colAt claimedRow y))
    {s k k' : Nat} (hk : k' = k) (hsize : 2 ^ k < USize.size) (flip : Bool)
    (T : Fin (2 ^ k') → Fin (2 ^ logT) → F128)
    (hT : ∀ v j, T v j =
      Tables.restoredEntry B (fun w => s + w - 1) k' (if flip then v.rev.val else v.val) j)
    (u : Array F128) (hu : u.size = k) :
    specOpening (some (ofTwo k' logT T)) (u ++ r) =
      some (chunkValue claimedRow s k (eqTable u) flip) := by
  subst hk
  have hr : r.size = logT := by
    have h := hC 0 (by decide)
    by_contra hne
    rw [specOpening_of_size_ne _ _ hne] at h
    cases h
  obtain ⟨rf, rfl⟩ : ∃ rf : Fin logT → F128, r = Array.ofFn rf :=
    ⟨fun b => r[b.val], by apply Array.ext <;> simp [hr]⟩
  obtain ⟨uf, rfl⟩ : ∃ uf : Fin k' → F128, u = Array.ofFn uf :=
    ⟨fun a => u[a.val], by apply Array.ext <;> simp [hu]⟩
  have hcol := mleAt_column B rf claimedRow hC
  rw [ofFn_append_ofFn]
  refine (specOpening_ofFn (ofTwo k' logT T) (Fin.append uf rf)).trans ?_
  rw [BooleanTable.extension_ofTwo]
  congr 1
  let A : F128 := 1 + ∑ w ∈ Finset.Ico 1 (2 ^ k'), colAt claimedRow (s + w - 1)
  let G : Nat → F128 := fun v => if v = 0 then A else colAt claimedRow (s + v - 1)
  let digit : Nat → Nat := fun v => if flip then 2 ^ k' - 1 - v else v
  let e := eqTable (Array.ofFn uf)
  have hT' : ∀ q : Fin (2 ^ k'), EvalContext.mleAt rf (T q) = G (digit q.val) := by
    intro q
    rw [show T q = fun j => Tables.restoredEntry B (fun w => s + w - 1) k'
      (if flip then q.rev.val else q.val) j from funext (hT q), mleAt_restoredEntry B rf _ hcol]
    have hq := q.isLt
    cases flip
    · rfl
    · simp only [G, digit, Fin.val_rev, ite_true]
      rw [show 2 ^ k' - (q.val + 1) = 2 ^ k' - 1 - q.val by omega]
  have hE : ∀ q : Fin (2 ^ k'), eq uf (bits q) = e[q.val]! := fun q =>
    (eqTable_getElem hsize uf q).symm
  simp only [hT']
  unfold EvalContext.mleAt
  simp only [hE]
  have hre : ∑ q : Fin (2 ^ k'), e[q.val]! * G (digit q.val) =
      ∑ q : Fin (2 ^ k'), e[digit q.val]! * G q.val := by
    cases flip
    · rfl
    · refine Fintype.sum_equiv Fin.revPerm _ _ fun q => ?_
      have hq := q.isLt
      simp only [digit, ite_true, Fin.revPerm_apply, Fin.val_rev]
      rw [show 2 ^ k' - 1 - (2 ^ k' - (q.val + 1)) = q.val by omega,
        show 2 ^ k' - (q.val + 1) = 2 ^ k' - 1 - q.val by omega]
  rw [hre, Fin.sum_univ_eq_sum_range (fun v => e[digit v]! * G v),
    show 2 ^ k' = (2 ^ k' - 1) + 1 from (Nat.sub_add_cancel Nat.one_le_two_pow).symm,
    Finset.sum_range_succ']
  have hG0 : G 0 = 1 + sumRange (2 ^ k' - 1) fun w => colAt claimedRow (s + w) := by
    show 1 + ∑ w ∈ Finset.Ico 1 (2 ^ k'), colAt claimedRow (s + w - 1) = _
    rw [Finset.sum_Ico_eq_sum_range, sumRange_eq]
    refine congrArg (1 + ·) (Finset.sum_congr rfl fun w _ => ?_)
    congr 1
    omega
  have hGs : ∀ i, G (i + 1) = colAt claimedRow (s + i) := fun i => by
    show (if i + 1 = 0 then A else colAt claimedRow (s + (i + 1) - 1)) = _
    rw [ite_eq_right_iff.mpr (fun h => absurd h (by omega))]
    congr 1
  rw [hG0]
  simp only [hGs]
  simp only [chunkValue, sumRange_eq]
  exact add_comm _ _

/-- On an admissible layout every column of every chunk of `Layout::chunks()` is below 256: the
stored digit `v` of the chunk `(s, k)` sits at column $s + v - 1$. -/
theorem chunk_column_lt {w : Layout.ChunkWidths} (h : Layout.Admissible w) {p : Nat × Nat}
    (hp : p ∈ Layout.constraintChunks w) {v : Nat} (hv₁ : 1 ≤ v) (hv : v < 2 ^ p.2) :
    p.1 + v - 1 < Layout.width := by
  rw [Layout.constraintChunks_eq] at hp
  simp only [List.mem_append] at hp
  rcases hp with (hp | hp) | hp
  · obtain ⟨i, -, rfl⟩ := List.mem_map.mp hp
    exact Layout.chunkColumn_lt_width w h (Layout.bytecodeChunk w i) v
      ⟨hv₁, by rwa [chunkWidth_bytecodeChunk]⟩
  · obtain ⟨i, -, rfl⟩ := List.mem_map.mp hp
    exact Layout.chunkColumn_lt_width w h (Layout.ramChunk w i) v
      ⟨hv₁, by rwa [chunkWidth_ramChunk]⟩
  · simp only [Layout.posChunks, List.mem_cons, List.not_mem_nil, or_false] at hp
    rcases hp with rfl | rfl <;>
      simp only [Layout.posChunkStart, Layout.width] at hv ⊢ <;> omega

/-- A chunk of an admissible layout has at most 8 digit bits, so its `eq` table has fewer than
`USize.size` entries. -/
theorem two_pow_chunk_lt {w : Layout.ChunkWidths} (h : Layout.Admissible w) {p : Nat × Nat}
    (hp : p ∈ Layout.constraintChunks w) : 2 ^ p.2 < USize.size := by
  have h258 : 2 ^ p.2 < 258 := by
    rcases Nat.eq_zero_or_pos p.2 with h0 | h0
    · rw [h0]
      decide
    · have h2 : 2 ≤ 2 ^ p.2 := Nat.le_self_pow (Nat.pos_iff_ne_zero.mp h0) 2
      have := chunk_column_lt h hp (v := 2 ^ p.2 - 1) (by omega) (by omega)
      simp only [Layout.width] at this
      omega
  exact Nat.lt_of_lt_of_le h258 (Nat.le_trans (by decide) USize.le_size)

/-! ## The projections and the spec -/

theorem map_length_chunkPointsAt (u : Array F128) :
    ∀ (ws : List Nat) (o : Nat), (chunkPointsAt u ws o).map List.length = ws
  | [], _ => rfl
  | _ :: ws, o => by simp [chunkPointsAt, map_length_chunkPointsAt u ws]

/-- The digit points have the chunks' widths. -/
theorem map_length_digitPoints (w : Layout.ChunkWidths) (aBc aRam x : Array F128) :
    (digitPoints w aBc aRam x).map List.length = (Layout.constraintChunks w).map Prod.snd := by
  simp [digitPoints, map_length_chunkPointsAt, slicePt, Layout.constraintChunks,
    Layout.bytecodeChunks, Layout.ramChunks, Function.comp_def]

/-- Entry `c` of the projections is the pair of chunk `c` at its digit point. -/
theorem getD_projections (claimedRow : Vector F128 256) (w : Layout.ChunkWidths)
    (pts : List (List F128))
    (hlen : pts.length = (Layout.constraintChunks w).length) {c : Nat}
    (hc : c < (Layout.constraintChunks w).length) :
    (projections claimedRow w pts).getD c (0, 0) =
      chunkPair claimedRow (Layout.constraintChunks w)[c] (pts[c]'(hlen ▸ hc)) := by
  simp [projections, chunkList_eq, Array.getD_eq_getD_getElem?, hc, hlen]

/-- Bytecode chunk `c` is entry `c` of `Layout::chunks()`. -/
theorem getElem_constraintChunks_bytecode (w : Layout.ChunkWidths) {c : Nat}
    (hc : c < w.bytecode.length) :
    (Layout.constraintChunks w)[c]'(by
        rw [Batches.length_constraintChunks]; omega) =
      (Layout.chunkStart w (Layout.bytecodeChunk w ⟨c, hc⟩),
        Layout.chunkWidth w (Layout.bytecodeChunk w ⟨c, hc⟩)) := by
  rw [chunkWidth_bytecodeChunk]
  simp [Layout.constraintChunks, Layout.bytecodeChunks, List.getElem_append_left, hc]

/-- RAM chunk `c` is entry $m_{\rm bc} + c$ of `Layout::chunks()`. -/
theorem getElem_constraintChunks_ram (w : Layout.ChunkWidths) {c : Nat} (hc : c < w.ram.length) :
    (Layout.constraintChunks w)[w.bytecode.length + c]'(by
        rw [Batches.length_constraintChunks]; omega) =
      (Layout.chunkStart w (Layout.ramChunk w ⟨c, hc⟩),
        Layout.chunkWidth w (Layout.ramChunk w ⟨c, hc⟩)) := by
  rw [chunkWidth_ramChunk]
  simp [Layout.constraintChunks, Layout.bytecodeChunks, Layout.ramChunks, hc]

/-- If every column value is the spec's opening of its column at `r`, the projection of chunk
`c` is the spec's opening of any table `T` whose entries restore chunk `c`'s digits (at the
complemented digit with `flip`), at the chunk's digit point followed by `r`. -/
theorem specOpening_projection {logT : Nat} (B : Fin (2 ^ logT) → Fin 256 → F128)
    (r : Array F128) (claimedRow : Vector F128 256)
    (hC : ∀ y < Layout.width,
      specOpening (some (ofOne logT fun j => Tables.column B j y)) r = some (colAt claimedRow y))
    {w : Layout.ChunkWidths} (hw : Layout.Admissible w) {pts : List (List F128)}
    (hpts : pts.map List.length = (Layout.constraintChunks w).map Prod.snd)
    {c : Nat} (hc : c < (Layout.constraintChunks w).length) (flip : Bool) {k' : Nat}
    (hk : k' = ((Layout.constraintChunks w)[c]).2) (T : Fin (2 ^ k') → Fin (2 ^ logT) → F128)
    (hT : ∀ v j, T v j =
      Tables.restoredEntry B (fun x => ((Layout.constraintChunks w)[c]).1 + x - 1) k'
        (if flip then v.rev.val else v.val) j) :
    specOpening (some (ofTwo k' logT T)) (chunkPoint pts c r) =
      some (if flip then ((projections claimedRow w pts).getD c (0, 0)).2
        else ((projections claimedRow w pts).getD c (0, 0)).1) := by
  have hlen : pts.length = (Layout.constraintChunks w).length := by
    simpa using congrArg List.length hpts
  have hc' : c < pts.length := hlen ▸ hc
  have hu : (pts[c]'hc').length = ((Layout.constraintChunks w)[c]).2 := by
    have h := congrArg (fun l : List Nat => l[c]?) hpts
    simpa [List.getElem?_eq_getElem hc', List.getElem?_eq_getElem hc] using h
  rw [chunkPoint, List.getElem?_eq_getElem hc', getD_projections claimedRow w pts hlen hc]
  dsimp only
  cases flip <;>
    exact specOpening_chunkValue B r claimedRow hC hk (two_pow_chunk_lt hw (List.getElem_mem hc))
      _ T hT _ (by simpa using hu)

end BinaryJoltQed.Verifier.Stages.Reduce
