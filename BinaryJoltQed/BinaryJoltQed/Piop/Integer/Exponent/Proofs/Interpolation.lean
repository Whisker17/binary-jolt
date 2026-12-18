import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Cube

/-!
# Interpolation on the padded product forest

The padded leaf claim equals the multilinear extension of the bottom layer, including the
unused rows and slots.
-/

namespace BinaryJoltQed.Piop.Integer.ExponentModel

open BF128Ghash (ConcreteBF128Ghash)
local notation "F" => ConcreteBF128Ghash

variable {n q : ℕ} (s : ExponentSchedule n) (p : Fin n → ZMod q) (t : ℕ → ℕ → F)

/-- The forest has at least one layer and exactly two row bits per layer. -/
theorem height : 0 < s.layerCount ∧ 2 * s.layerCount = s.rowLog := by
  have h : s.logRows 0 ≤ s.maxRowLog :=
    Finset.le_sup (f := s.logRows) (Finset.mem_range.mpr (Nat.succ_pos _))
  have := s.logRows_pos 0 (Nat.zero_le _)
  unfold ExponentSchedule.layerCount ExponentSchedule.rowLog
  dsimp only
  split <;> omega

/-- Every active column index fits in the common cube. -/
theorem columns_le {l : ℕ} (hl : l ≤ s.nonterminalCount) : s.columnLog l ≤ s.maxColumnLog :=
  Finset.le_sup (f := s.columnLog) (Finset.mem_range.mpr (Nat.lt_succ_of_le hl))

/-- Every active tree fits within the padded row count. -/
theorem rows_le {k : ℕ} (hk : k < s.slotCount) : s.leafRowLog k ≤ s.rowLog := by
  unfold ExponentSchedule.slotCount at hk
  have h : s.logRows (k / 2) ≤ s.maxRowLog :=
    Finset.le_sup (f := s.logRows) (Finset.mem_range.mpr (by unfold ExponentSchedule.levelCount; omega))
  unfold ExponentSchedule.leafRowLog ExponentSchedule.rowLog
  dsimp only
  split_ifs <;> omega

/-- The slot cube covers all trees, including the terminal one. -/
theorem slots_le : s.slotCount ≤ 2 ^ s.slotLog := by
  have := Nat.lt_size_self (s.slotCount - 1)
  unfold ExponentSchedule.slotLog
  omega

/-- Interpolation over an initial interval of a table on natural indices. -/
def ev {m : ℕ} (x : Fin m → F) (f : ℕ → F) : F :=
  ∑ i ∈ Finset.range (2 ^ m), cubeWeight x i * f i

/-- Interpolation sees only indices inside the cube. -/
theorem ev_congr {m : ℕ} {x : Fin m → F} {f g : ℕ → F} (h : ∀ i < 2 ^ m, f i = g i) :
    ev x f = ev x g :=
  Finset.sum_congr rfl fun i hi => congrArg _ (h i (Finset.mem_range.mp hi))

/-- A constant table interpolates to its common entry. -/
theorem ev_const {m : ℕ} (x : Fin m → F) (v : F) : ev x (fun _ => v) = v := by
  rw [ev, ← Finset.sum_mul, cubeWeight_sum, one_mul]

/-- A prefix of an already selected window reads the same original coordinates. -/
theorem prefix_segment {m a b : ℕ} (x : Fin m → F) (k : ℕ) (h : a ≤ b) :
    pointSegment (pointSegment x k b) 0 a = pointSegment x k a := by
  funext i
  simp [pointSegment, pointAt, i.isLt.trans_le h]

/-- Factor a packed table with the low index varying fastest. -/
theorem ev_product {m a b : ℕ} (x : Fin m → F) (h : m = a + b) (f : ℕ → ℕ → F) :
    ev x (fun i => f (i % 2 ^ a) (i / 2 ^ a)) =
      ev (pointSegment x a b) (fun j => ev (pointSegment x 0 a) (fun i => f i j)) := by
  unfold ev
  rw [show 2 ^ m = 2 ^ a * 2 ^ b by rw [h, pow_add], sum_blocks]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun i hi => ?_
  have hi' := Finset.mem_range.mp hi
  dsimp only
  rw [cubeWeight_split x h i j hi', Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hi',
    Nat.add_mul_div_left _ _ (by positivity), Nat.div_eq_of_lt hi', zero_add]
  ac_rfl

/-- Separating slots, rows and columns gives the node extension in forest order. -/
theorem interpolate_nodes (d : ℕ) (x : Fin (s.parentVars d) → F) :
    multilinearAt x (nodeTable s p t d) =
      ev (pointSegment x (s.maxColumnLog + 2 * d) s.slotLog) fun k =>
        ev (pointSegment x s.maxColumnLog (2 * d)) fun r =>
          ev (pointSegment x 0 s.maxColumnLog) fun j =>
            forestValue s p t (s.layerCount - d) j r k := by
  let a := s.maxColumnLog
  let b := 2 * d
  let f := fun j r k => forestValue s p t (s.layerCount - d) j r k
  have hx : pointSegment (pointSegment x 0 (a + b)) a b = pointSegment x a b := by
    funext i
    simp [pointSegment, pointAt, i.isLt]
  let pair := fun u k => f (u % 2 ^ a) (u / 2 ^ a) k
  trans ev x (fun i => pair (i % 2 ^ (a + b)) (i / 2 ^ (a + b)))
  · unfold nodeTable
    rw [multilinear_range x (fun i => f (i % 2 ^ a) (i / 2 ^ a % 2 ^ b) (i / 2 ^ (a+b)))]
    apply ev_congr
    intro i _
    simp only [pair, pow_add, Nat.mod_mul_right_mod, Nat.mod_mul_right_div_self]
  rw [ev_product x (show s.parentVars d = a + b + s.slotLog from rfl) pair]
  apply ev_congr
  intro k _
  rw [ev_product _ (show a + b = a + b from rfl) (fun j r => f j r k), hx,
    prefix_segment _ _ (Nat.le_add_right a b)]

/-- Subtract the padding value before truncating an interpolation sum. -/
theorem ev_padded {m : ℕ} (x : Fin m → F) (f : ℕ → F) (k : ℕ) (hk : k ≤ 2 ^ m)
    (hpad : ∀ i, k ≤ i → f i = 1) :
    ev x f = 1 + ∑ i ∈ Finset.range k, cubeWeight x i * (f i + 1) := by
  rw [Finset.sum_subset (Finset.range_mono hk) (f := fun i => cubeWeight x i * (f i + 1))
    (by intro i _ hi; rw [hpad i (Nat.le_of_not_gt (mt Finset.mem_range.mpr hi)),
      BF128Ghash.add_self_cancel, mul_zero])]
  simp only [mul_add, mul_one, Finset.sum_add_distrib, cubeWeight_sum, ev]
  rw [add_left_comm, BF128Ghash.add_self_cancel, add_zero]

/-- Zero high row bits contribute the product of the high zero weights. -/
theorem ev_rows {m r : ℕ} (x : Fin m → F) (f : ℕ → F) (hr : r ≤ m)
    (hpad : ∀ i, 2 ^ r ≤ i → f i = 1) :
    ev x f + 1 = (∏ i ∈ Finset.Ico r m, (1 - pointAt x i)) *
      (ev (pointSegment x 0 r) f + 1) := by
  rw [ev_padded x f _ (Nat.pow_le_pow_right (by decide) hr) hpad, add_comm 1,
    add_assoc, BF128Ghash.add_self_cancel, add_zero,
    ev_padded (pointSegment x 0 r) f _ le_rfl hpad, add_comm 1,
    add_assoc, BF128Ghash.add_self_cancel, add_zero, Finset.mul_sum]
  refine Finset.sum_congr rfl fun i hi => ?_
  rw [← mul_assoc, mul_comm (∏ _ ∈ _, _)]
  congr 1
  have hw (u : ℕ) (y : Fin u → F) : cubeWeight y i =
      ∏ j ∈ Finset.range u, if i.testBit j then pointAt y j else 1 - pointAt y j := by
    rw [← Fin.prod_univ_eq_prod_range]
    simp [cubeWeight, pointAt]
  rw [hw, hw, ← Finset.prod_range_mul_prod_Ico _ hr]
  congr 1
  · refine Finset.prod_congr rfl fun j hj => ?_
    simp [pointAt, pointSegment, Finset.mem_range.mp hj]
  · refine Finset.prod_congr rfl fun j hj => ?_
    have h := (Finset.mem_range.mp hi).trans_le
      (Nat.pow_le_pow_right (by decide) (Finset.mem_Ico.mp hj).1)
    simp [Nat.testBit_eq_false_of_lt h]

/-- Unused rows and slots are multiplicative identities. -/
theorem leaf_padding (k r j : ℕ) (h : s.slotCount ≤ k ∨ 2 ^ s.leafRowLog k ≤ r) :
    leafValue s p t k r j = 1 := by
  unfold ExponentSchedule.slotCount ExponentSchedule.leafRowLog at h
  unfold leafValue
  split_ifs at * <;> first | rfl | omega

/-- Column padding repeats the original entries cyclically. -/
theorem leaf_period (k r j : ℕ) :
    leafValue s p t k r (j % 2 ^ s.leafColumnLog k) = leafValue s p t k r j := by
  simp only [leafValue, ExponentSchedule.leafColumnLog, Nat.mod_mod]

/-- A live slot reduces to its unpadded leaf opening times the row padding factor. -/
theorem interpolate_slot (x : Fin (s.parentVars s.layerCount) → F) (k : ℕ)
    (hk : k < s.slotCount) :
    ev (s.leafRows x s.rowLog) (fun r =>
        ev (s.leafColumns x s.maxColumnLog) (leafValue s p t k r)) + 1 =
      (∏ i ∈ Finset.Ico (s.leafRowLog k) s.rowLog,
        (1 - pointAt (s.leafRows x s.rowLog) i)) * (honestLeafValue s p t x k + 1) := by
  have hr := rows_le s hk
  have hc : s.leafColumnLog k ≤ s.maxColumnLog :=
    columns_le s (by unfold ExponentSchedule.slotCount at hk; omega)
  rw [ev_rows _ (fun r => ev (s.leafColumns x s.maxColumnLog) (leafValue s p t k r)) hr (by
    intro i hi
    have h : leafValue s p t k i = fun _ => 1 := funext fun j => leaf_padding s p t k i j (.inr hi)
    rw [h, ev_const])]
  unfold ExponentSchedule.leafRows ExponentSchedule.leafColumns
  rw [prefix_segment _ _ hr]
  congr 2
  unfold ev honestLeafValue
  refine Finset.sum_congr rfl fun i _ => ?_
  have he := repeat_columns (pointSegment x 0 s.maxColumnLog) hc (leafValue s p t k i)
  simp_rw [leaf_period, prefix_segment _ _ hc] at he
  dsimp only
  rw [he, Finset.mul_sum]
  exact Finset.sum_congr rfl fun j _ => (mul_assoc _ _ _).symm

/-- The padded leaf claim interpolates the bottom layer, including all unused slots. -/
theorem interpolate_leaves (x : Fin (s.parentVars s.layerCount) → F) :
    multilinearAt x (nodeTable s p t s.layerCount) =
      s.leafClaim x (fun k => honestLeafValue s p t x k) := by
  rw [interpolate_nodes, Nat.sub_self]
  simp only [forestValue, (height s).2]
  rw [ev_padded _ _ _ (slots_le s) (by
    intro i hi
    simp only [leaf_padding s p t i _ _ (.inl hi), ev_const])]
  unfold ExponentSchedule.leafClaim
  rw [← Fin.sum_univ_eq_sum_range]
  apply congrArg (1 + ·)
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [mul_assoc]
  apply congrArg (_ * ·)
  have h (r : ℕ) (hr : r = s.rowLog) :
      ev (s.leafRows x r) (fun i => ev (s.leafColumns x s.maxColumnLog)
        (leafValue s p t k i)) = ev (s.leafRows x s.rowLog) (fun i =>
          ev (s.leafColumns x s.maxColumnLog) (leafValue s p t k i)) := by rw [hr]
  exact (congrArg (· + 1) (h _ (height s).2)).trans (interpolate_slot s p t x k k.isLt)

end BinaryJoltQed.Piop.Integer.ExponentModel
