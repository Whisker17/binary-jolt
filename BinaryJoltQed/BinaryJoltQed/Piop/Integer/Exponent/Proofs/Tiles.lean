import BinaryJoltQed.Piop.Integer.Exponent.Defs.Advice
import BinaryJoltQed.Piop.Integer.Records.Proofs.Layout.Geometry

/-!
# Reindexing source claims along the live tiles

Reordering records by tile preserves a weighted source claim whenever the reads agree at every
position with nonzero weight.
-/

namespace BinaryJoltQed.Piop.Integer

open Records
open BF128Ghash (ConcreteBF128Ghash)

/-- Commute a finite sum with a list sum, preserving repeated entries. -/
theorem sum_list_swap {α β R : Type} [AddCommMonoid R] (s : Finset α) (l : List β)
    (f : α → β → R) :
    (∑ i ∈ s, (l.map (f i)).sum) = (l.map fun b => ∑ i ∈ s, f i b).sum := by
  induction l with
  | nil => simp
  | cons a l ih => simp only [List.map_cons, List.sum_cons, Finset.sum_add_distrib, ih]

/-- A sum supported on an interval can be evaluated in local coordinates. -/
private theorem sum_window {R : Type} [AddCommMonoid R] (a m n : ℕ) (h : a + m ≤ n)
    (f : ℕ → R) :
    (∑ i ∈ Finset.range n, if a ≤ i ∧ i < a + m then f (i - a) else 0) =
      ∑ j ∈ Finset.range m, f j := by
  symm
  refine Finset.sum_of_injOn (a + ·) (fun _ _ _ _ he => Nat.add_left_cancel he) ?_ ?_ ?_
  · intro j hj
    exact Finset.mem_range.mpr ((Nat.add_lt_add_left (Finset.mem_range.mp hj) a).trans_le h)
  · intro i _ hi
    split
    · rename_i hin
      exact (hi ⟨i - a, Finset.mem_range.mpr (by omega), Nat.add_sub_of_le hin.1⟩).elim
    · rfl
  · intro j hj
    simp [Finset.mem_range.mp hj]

/-- Each local record belongs to exactly one interval of its opcode. -/
private theorem local_indicator (tiles : List SharedTile) (op : MOpcode) (i : ℕ)
    (x : ConcreteBF128Ghash)
    (hp : tiles.Pairwise (fun a b => a.opcode = b.opcode →
      a.localStart + 2 ^ a.logSize ≤ b.localStart ∨ b.localStart + 2 ^ b.logSize ≤ a.localStart))
    (hex : ∃ t ∈ tiles, t.opcode = op ∧ t.localStart ≤ i ∧ i < t.localStart + 2 ^ t.logSize) :
    (tiles.map fun t => if t.opcode = op then
      if t.localStart ≤ i ∧ i < t.localStart + 2 ^ t.logSize then x else 0 else 0).sum = x := by
  induction tiles with
  | nil => simp at hex
  | cons a ts ih =>
    rw [List.pairwise_cons] at hp
    rw [List.map_cons, List.sum_cons]
    by_cases ha : a.opcode = op ∧ a.localStart ≤ i ∧ i < a.localStart + 2 ^ a.logSize
    · simp only [ha.1, ha.2, true_and, ↓reduceIte, add_eq_left]
      apply List.sum_eq_zero
      intro y hy
      obtain ⟨b, hb, rfl⟩ := List.mem_map.mp hy
      split
      · rename_i he
        rcases hp.1 b hb (ha.1.trans he.symm) with h | h <;>
          split <;> first | rfl | omega
      · rfl
    · have ht : ∃ t ∈ ts, t.opcode = op ∧ t.localStart ≤ i ∧ i < t.localStart + 2 ^ t.logSize := by
        obtain ⟨t, ht, h⟩ := hex
        rcases List.mem_cons.mp ht with rfl | hmem
        · exact (ha h).elim
        · exact ⟨t, hmem, h⟩
      rw [ih hp.2 ht]
      split_ifs <;> simp_all only [zero_add, not_true_eq_false, and_self]

variable {s : LeafSources} {log : ℕ} {tiles : List SharedTile}

/-- Transfer one bit column across the tile permutation, ignoring zero coefficients. -/
private theorem tile_column (c : OriginalClaim s) (bit : ℕ)
    (v : ℕ → ConcreteBF128Ghash) (u : Fin (2 ^ log) → ConcreteBF128Ghash)
    (ht : TilesAdmitted s.layout.counts log tiles)
    (he : ∀ t ∈ tiles, t.opcode = c.piece.opcode → ∀ r : Fin (2 ^ log),
      t.offset ≤ r.val → r.val < t.offset + 2 ^ t.logSize →
        c.weight (t.localStart + (r.val - t.offset)) bit ≠ 0 →
        u r = v (t.localStart + (r.val - t.offset))) :
    ∑ r : Fin (2 ^ log), c.onTiles tiles r bit * u r =
      ∑ i ∈ Finset.range (s.layout.counts c.piece.opcode), c.weight i bit * v i := by
  have packing := LayoutProof.tile_packing ht
  have canonical := ht.2.2.2
  subst tiles
  let f := fun i => c.weight i bit * v i
  trans ∑ i ∈ Finset.range (s.layout.counts c.piece.opcode),
    ((canonicalTiles s.layout.counts).map fun t => if t.opcode = c.piece.opcode then
      if t.localStart ≤ i ∧ i < t.localStart + 2 ^ t.logSize then f i else 0 else 0).sum
  · simp only [OriginalClaim.onTiles, ← List.sum_map_mul_right, sum_list_swap]
    apply congrArg List.sum
    refine List.map_congr_left fun t hmem => ?_
    by_cases hop : t.opcode = c.piece.opcode
    · have hfit : t.localStart + 2 ^ t.logSize ≤ s.layout.counts c.piece.opcode := by
        have hpos := Nat.two_pow_pos t.logSize
        have hlast := (LayoutProof.tile_mem s.layout.counts c.piece.opcode
          (t.localStart + (2 ^ t.logSize - 1))).mp
          ⟨t, hmem, 2 ^ t.logSize - 1, by omega, hop, rfl⟩
        omega
      simp only [hop, true_and, ↓reduceIte]
      trans ∑ j ∈ Finset.range (2 ^ t.logSize), f (t.localStart + j)
      · rw [← sum_window t.offset _ _ (packing.bound hmem), ← Fin.sum_univ_eq_sum_range]
        refine Finset.sum_congr rfl fun r _ => ?_
        split
        · rename_i hr
          by_cases hw : c.weight (t.localStart + (r.val - t.offset)) bit = 0
          · simp [hw, f]
          · rw [he t hmem hop r hr.1 hr.2 hw]
        · exact zero_mul _
      · rw [← sum_window t.localStart _ _ hfit]
        refine Finset.sum_congr rfl fun i _ => ?_
        split
        · rename_i hi
          rw [Nat.add_sub_of_le hi.1]
        · rfl
    · simp [hop]
  · refine Finset.sum_congr rfl fun i hi => ?_
    obtain ⟨tile, present, j, bound, opcode, index⟩ :=
      (LayoutProof.tile_mem _ _ _).mpr (Finset.mem_range.mp hi)
    exact local_indicator _ _ _ _ (LayoutProof.tile_intervals s.layout.counts)
      ⟨tile, present, opcode, by omega, by omega⟩

/-- The global functional only needs to read the source on the support of its weight. -/
theorem endpoint_on_support (c : OriginalClaim s) (d : s.bundle.Data)
    (table : Fin (2 ^ log) → Fin (2 ^ Bridge.wordBits) → ConcreteBF128Ghash)
    (ht : TilesAdmitted s.layout.counts log tiles)
    (he : ∀ t ∈ tiles, t.opcode = c.piece.opcode → ∀ r b,
      t.offset ≤ (r : Fin (2 ^ log)).val → r.val < t.offset + 2 ^ t.logSize →
        c.weight (t.localStart + (r.val - t.offset)) (b : Fin (2 ^ Bridge.wordBits)) ≠ 0 →
        table r b = bitValue (c.piece.read
          (s.records d c.piece.opcode (t.localStart + (r.val - t.offset))) b)) :
    Bridge.virtualClaim (c.endpointWeight log tiles) table = s.sourceSum d c.piece c.weight := by
  unfold Bridge.virtualClaim LeafSources.sourceSum
  rw [Finset.sum_comm, Finset.sum_comm (s := Finset.range _), ← Fin.sum_univ_eq_sum_range]
  exact Finset.sum_congr rfl fun b _ =>
    tile_column c b (fun i => bitValue (c.piece.read (s.records d c.piece.opcode i) b))
      (fun r => table r b) ht (fun t h e r => he t h e r b)

end BinaryJoltQed.Piop.Integer
