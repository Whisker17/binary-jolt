import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Compiler

/-!
# Physical advice tensors and the even cells of a narrow word

Evaluating the advice tensor over the committed cells gives the same value as summing the
corresponding reads over record ranks. A narrow interleaved word puts zero weight on its odd
cells.
-/

namespace BinaryJoltQed.Piop.Integer

open Records AdvicePlacement
open BF128Ghash (ConcreteBF128Ghash)

local notation "F" => ConcreteBF128Ghash

/-- Sum a scattered weight on its original domain, allowing collisions. -/
private theorem scatter_sum {α : Type} [Fintype α] [DecidableEq α] (n : ℕ)
    (cell : ℕ → α) (w : ℕ → F) (v : α → F) :
    (∑ x, (∑ i ∈ Finset.range n, if cell i = x then w i else 0) * v x) =
      ∑ i ∈ Finset.range n, w i * v (cell i) := by
  simp only [Finset.sum_mul]
  rw [Finset.sum_comm]
  simp [ite_mul]

/-- Pair the even and odd offsets of the interleaved rectangle. -/
private theorem pair_sum (n : ℕ) (f : ℕ → F) :
    ∑ i ∈ Finset.range (2 * n), f i =
      ∑ i ∈ Finset.range n, (f (2 * i) + f (2 * i + 1)) := by
  induction n with
  | zero => simp
  | succ n ih => rw [Nat.mul_succ, Finset.sum_range_succ, Finset.sum_range_succ, ih,
      Finset.sum_range_succ, add_assoc]

variable {s : LeafSources} (a : AdvicePlacement s) (d : s.bundle.Data)

/-- In an interleaved word, either read the even cell of each pair or permute the two halves. -/
private theorem in_word (op : MOpcode) (r : ℕ) (w : ℕ → F)
    (hw : a.sharedWidth ≤ op.width) (hin : a.inWord = true) :
    ∑ i ∈ Finset.range (2 * a.sharedWidth),
      a.wordWeight op w i * cellValue d (a.wordCell r i) =
    ∑ i ∈ Finset.range op.width, w i * a.read d op r i := by
  rw [pair_sum]
  by_cases he : op.width = a.sharedWidth
  · rw [he]
    refine Finset.sum_congr rfl fun i hi => ?_
    have hl := Finset.mem_range.mp hi
    simp only [wordWeight, readsEvenCells, hin, he, beq_self_eq_true, Bool.and_self,
      ↓reduceIte, AdvicePlacement.read, hl, bitCell, Nat.mod_eq_of_lt hl, Nat.div_eq_of_lt hl,
      add_zero, show (2 * i + 1) % 2 = 1 by omega, show 2 * i % 2 = 0 by omega,
      show 2 * i / 2 = i by omega, Nat.one_ne_zero, zero_mul]
  · have hs : a.sharedWidth = 32 ∨ a.sharedWidth = 64 := by unfold sharedWidth; split <;> simp
    have hd : op.width = a.sharedWidth + a.sharedWidth := by
      have := width_cases op
      omega
    conv => rhs; arg 1; rw [hd]
    rw [Finset.sum_range_add, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i hi => ?_
    have hl := Finset.mem_range.mp hi
    have hu : a.sharedWidth + i < op.width := by omega
    have hn : a.readsEvenCells op = false := by simp [readsEvenCells, hin, he]
    simp only [wordWeight, hn, hin, Bool.false_eq_true, ↓reduceIte, AdvicePlacement.read, hl.trans_le hw,
      hu, bitCell, Nat.mod_eq_of_lt hl, Nat.div_eq_of_lt hl, Nat.add_mod_left,
      Nat.add_div_left _ (show 0 < a.sharedWidth by omega), zero_add, add_zero,
      show (2 * i + 1) % 2 = 1 by omega, show (2 * i + 1) / 2 = i by omega,
      show 2 * i % 2 = 0 by omega, show 2 * i / 2 = i by omega, zero_mul, one_mul]

/-- One rank's word and upper rectangles implement the effective reads. -/
private theorem rank_value (op : MOpcode) (r : ℕ) (w : ℕ → F) (hw : a.sharedWidth ≤ op.width) :
    (∑ cell : ConfiguredCell s.logRows,
      ((∑ i ∈ Finset.range (if a.inWord then 2 * a.sharedWidth else a.sharedWidth),
          if a.wordCell r i = cell then a.wordWeight op w i else 0) +
       if a.inWord then 0 else
         ∑ i ∈ Finset.range (op.width - a.sharedWidth),
          if a.upperCell (a.upperSlot r) i = cell then w (a.sharedWidth + i) else 0) *
        cellValue d cell) =
      ∑ i ∈ Finset.range op.width, w i * a.read d op r i := by
  cases hin : a.inWord
  · simp only [Bool.false_eq_true, ↓reduceIte, add_mul, Finset.sum_add_distrib, scatter_sum]
    conv => rhs; arg 1; rw [← Nat.add_sub_of_le hw]
    rw [Finset.sum_range_add]
    refine congrArg₂ (· + ·) ?_ ?_
    · refine Finset.sum_congr rfl fun i hi => ?_
      have h := Finset.mem_range.mp hi
      simp [wordWeight, readsEvenCells, hin, AdvicePlacement.read, bitCell, h, h.trans_le hw]
    · refine Finset.sum_congr rfl fun i hi => ?_
      have h := Finset.mem_range.mp hi
      simp [AdvicePlacement.read, bitCell, hin, show a.sharedWidth + i < op.width by omega]
  · simp only [↓reduceIte, add_zero, scatter_sum]
    exact in_word a d op r w hw hin

/-- Pull the configured-cell sum back to record ranks, including unrepresented opcodes. -/
theorem tensor_endpoint (c : OriginalClaim s) :
    a.tensorValue c d = a.endpointValue c d := by
  unfold tensorValue endpointValue Bridge.virtualClaim
  rw [← Fintype.sum_prod_type']
  simp only [tensorWeight, Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun r _ => ?_
  by_cases hop : ∃ t ∈ a.tiles, t.opcode = c.piece.opcode
  · obtain ⟨t, ht, he⟩ := hop
    have hw : a.sharedWidth ≤ c.piece.opcode.width := by
      rcases width_cases c.piece.opcode with hn | hn
      · have hr := a.reserved t ht
        rw [he] at hr
        have hy : MOpcode.all.any (fun o => o.width == 32 && a.capacities o != 0) = true :=
          have all (o : MOpcode) : o ∈ MOpcode.all := by
            rcases o with o | o <;> cases o <;> decide
          List.any_eq_true.mpr ⟨c.piece.opcode, all _, by simp [hn, hr]⟩
        simp [sharedWidth, hy, hn]
      · unfold sharedWidth
        split <;> omega
    refine (rank_value a d c.piece.opcode r (c.onTiles a.tiles r) hw).trans ?_
    have h64 : c.piece.opcode.width ≤ 64 := by rcases width_cases c.piece.opcode with h | h <;> omega
    change _ = ∑ i : Fin 64, c.onTiles a.tiles r i * a.read d c.piece.opcode r i
    rw [Fin.sum_univ_eq_sum_range (fun i => c.onTiles a.tiles r i * a.read d c.piece.opcode r i)]
    apply Finset.sum_subset (Finset.range_mono h64)
    intro i _ hi
    simp only [Finset.mem_range] at hi
    simp [AdvicePlacement.read, hi]
  · have hz (i : ℕ) : c.onTiles a.tiles r i = 0 := by
      apply List.sum_eq_zero
      intro x hx
      obtain ⟨t, ht, rfl⟩ := List.mem_map.mp hx
      simp [show t.opcode ≠ c.piece.opcode from fun h => hop ⟨t, ht, h⟩]
    simp [OriginalClaim.endpointWeight, wordWeight, hz]

end BinaryJoltQed.Piop.Integer
