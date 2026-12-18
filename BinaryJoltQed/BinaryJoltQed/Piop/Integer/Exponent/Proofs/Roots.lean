import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Interpolation

/-!
# Product roots and their two random evaluations

Interpolating the asserted roots first over columns and then over slots gives the verifier's
initial layer claim.
-/

namespace BinaryJoltQed.Piop.Integer.ExponentModel

open BF128Ghash (ConcreteBF128Ghash)
local notation "F" => ConcreteBF128Ghash

variable {n q : ℕ} (s : ExponentSchedule n) (p : Fin n → ZMod q) (t : ℕ → ℕ → F)

/-- A complete subtree is a product over a contiguous interval of leaves. -/
theorem subtree (h j r k : ℕ) :
    forestValue s p t h j r k =
      ∏ i ∈ Finset.range (4 ^ h), leafValue s p t k (i + 4 ^ h * r) j := by
  induction h generalizing r with
  | zero => simp [forestValue]
  | succ h ih =>
    have blocks (f : ℕ → F) (m n : ℕ) : (∏ i ∈ Finset.range (m * n), f i) =
        ∏ a ∈ Finset.range n, ∏ b ∈ Finset.range m, f (b + m * a) := by
      induction n with
      | zero => simp
      | succ n ih' =>
        rw [Nat.mul_succ, Finset.prod_range_add, ih', Finset.prod_range_succ]
        simp only [Nat.add_comm (m * n)]
    rw [forestValue, pow_succ, blocks, ← Fin.prod_univ_eq_prod_range]
    refine Finset.prod_congr rfl fun a _ => ?_
    rw [ih]
    refine Finset.prod_congr rfl fun b _ => ?_
    congr 1
    ring

/-- The product over the active rows of a tree. -/
def root (k j : ℕ) : F :=
  ∏ i ∈ Finset.range (2 ^ s.leafRowLog k), leafValue s p t k i j

/-- Padding rows do not change a product. -/
theorem forest_root (j k : ℕ) (hk : k < s.slotCount) :
    forestValue s p t s.layerCount j 0 k = root s p t k j := by
  have hd : 4 ^ s.layerCount = 2 ^ s.rowLog := by
    rw [show (4 : ℕ) = 2 ^ 2 from rfl, ← pow_mul, (height s).2]
  rw [subtree, hd]
  simp only [mul_zero, add_zero]
  symm
  apply Finset.prod_subset (Finset.range_mono (Nat.pow_le_pow_right (by decide) (rows_le s hk)))
  intro i _ hi
  exact leaf_padding s p t k i j (.inr (Nat.le_of_not_gt (mt Finset.mem_range.mpr hi)))

/-- Short columns repeat, so a column draw restricts to its low coordinates. -/
theorem root_columns (x : Fin s.maxColumnLog → F) (k : ℕ) (hk : k < s.slotCount) :
    ev x (root s p t k) =
      ev (pointSegment x 0 (s.leafColumnLog k)) (root s p t k) := by
  have hc : s.leafColumnLog k ≤ s.maxColumnLog :=
    columns_le s (by unfold ExponentSchedule.slotCount at hk; omega)
  have h := repeat_columns x hc (root s p t k)
  simp only [root, leaf_period] at h
  exact h

/-- An unused slot has all its leaves set to one. -/
theorem unused_root (j k : ℕ) (hk : s.slotCount ≤ k) :
    forestValue s p t s.layerCount j 0 k = 1 := by
  simp only [subtree, leaf_padding s p t k _ _ (.inl hk), Finset.prod_const_one]

variable (v : Fin (2 ^ s.columnLog s.terminal) → Word)

/-- Extend the disclosed powers by repetition across the common column cube. -/
def terminalPower (j : ℕ) : F :=
  generator ^ (v ⟨j % 2 ^ s.columnLog s.terminal, Nat.mod_lt _ (by positivity)⟩).val

/-- The terminal root is the extension of the disclosed powers. -/
theorem terminal_eval (x : Fin s.maxColumnLog → F) :
    ev x (terminalPower s v) = s.terminalRoot x v := by
  have h := repeat_columns x (columns_le s (l := s.terminal) le_rfl) (terminalPower s v)
  simp only [terminalPower, Nat.mod_mod] at h
  unfold ev terminalPower
  rw [h, ← Fin.sum_univ_eq_sum_range]
  refine Finset.sum_congr rfl fun j _ => ?_
  simp [Nat.mod_eq_of_lt j.isLt]

/-- The two product obligations at every column of the padded cube. -/
def RootsHold : Prop :=
  (∀ l < s.nonterminalCount, ∀ j < 2 ^ s.maxColumnLog,
    root s p t (2*l) j = root s p t (2*l+1) j) ∧
  ∀ j < 2 ^ s.maxColumnLog, root s p t (2*s.nonterminalCount) j = terminalPower s v j

/-- The preceding obligations after evaluating at the column challenge. -/
def ColumnHolds (x : Fin s.maxColumnLog → F) : Prop :=
  (∀ l < s.nonterminalCount, ev x (root s p t (2*l)) = ev x (root s p t (2*l+1))) ∧
  ev x (root s p t (2*s.nonterminalCount)) = s.terminalRoot x v

/-- True column identities hold under any evaluation. -/
theorem roots_column (x : Fin s.maxColumnLog → F) (h : RootsHold s p t v) :
    ColumnHolds s p t v x :=
  ⟨fun l hl => ev_congr (h.1 l hl), (ev_congr h.2).trans (terminal_eval s v x)⟩

variable (x : Fin s.maxColumnLog → F) (u : Fin s.nonterminalCount → F)

/-- The message asserts the same value for both trees of a nonterminal level. -/
def asserted (k : ℕ) : F :=
  if k < 2 * s.nonterminalCount then pointAt u (k / 2)
  else if k = 2 * s.nonterminalCount then s.terminalRoot x v else 1

/-- After the column draw, each slot contributes its evaluated root. -/
def actual (k : ℕ) : F := ev x (fun j => forestValue s p t s.layerCount j 0 k)

/-- In live slots the column evaluation ranges over the unpadded product. -/
theorem actual_live (k : ℕ) (hk : k < s.slotCount) :
    actual s p t x k = ev x (root s p t k) :=
  ev_congr fun j _ => forest_root s p t j k hk

/-- Interpolate the slot table after evaluating each column polynomial. -/
theorem actual_eval (y : Fin s.slotLog → F) :
    multilinearAt (s.rootPoint x y) (nodeTable s p t 0) = ev y (actual s p t x) := by
  have hx : pointSegment (s.rootPoint x y) 0 s.maxColumnLog = x := by
    funext i
    have hi : i.val < s.parentVars 0 := by unfold ExponentSchedule.parentVars; omega
    simp [pointSegment, pointAt, hi, ExponentSchedule.rootPoint, i.isLt]
  have hy : pointSegment (s.rootPoint x y) (s.maxColumnLog + 2 * 0) s.slotLog = y := by
    funext i
    simp [pointSegment, pointAt, ExponentSchedule.parentVars, ExponentSchedule.rootPoint, i.isLt]
  rw [interpolate_nodes, hx, hy, Nat.sub_zero]
  apply ev_congr
  intro k _
  simp [ev, cubeWeight, actual]

/-- Summing a pair of adjacent slot weights eliminates the low bit. -/
theorem slot_pair {m : ℕ} (y : Fin m → F) (hm : m ≠ 0) (l : ℕ) :
    cubeWeight y (2*l) + cubeWeight y (2*l+1) =
      cubeWeight (pointSegment y 1 (m-1)) l := by
  have he : m = 1 + (m - 1) := by omega
  have h := cubeWeight_split y he 0 l (by decide)
  have h' := cubeWeight_split y he 1 l (by decide)
  simp only [pow_one, Nat.zero_add, Nat.add_comm 1 (2 * l)] at h h'
  rw [h, h', ← add_mul]
  simp [cubeWeight]

/-- The verifier's compressed claim is exactly interpolation of the asserted slot table. -/
theorem asserted_eval (y : Fin s.slotLog → F) :
    ev y (asserted s v x u) = s.rootClaim x y u v := by
  have hs := slots_le s
  unfold ExponentSchedule.slotCount at hs
  unfold ExponentSchedule.rootClaim
  split
  · rename_i hz
    rw [hz, pow_zero] at hs
    have hn : s.nonterminalCount = 0 := by omega
    have ho : (2 : ℕ) ^ s.slotLog = 1 := by rw [hz, pow_zero]
    unfold ev
    rw [ho, Finset.sum_range_one]
    have hw : cubeWeight y 0 = 1 := by simpa [ho] using cubeWeight_sum y
    simp [hw, asserted, hn]
  · rename_i hz
    rw [ev_padded _ _ _ hs (by
      intro i hi
      simp [asserted, show ¬ i < 2 * s.nonterminalCount by omega,
        show i ≠ 2 * s.nonterminalCount by omega]), Finset.sum_range_succ,
      ← add_assoc, sum_blocks, ← Fin.sum_univ_eq_sum_range]
    have ht : asserted s v x u (2 * s.nonterminalCount) = s.terminalRoot x v := by simp [asserted]
    rw [ht]
    apply congrArg (· + _)
    apply congrArg (1 + ·)
    refine Finset.sum_congr rfl fun i _ => ?_
    have he : asserted s v x u (2 * i.val) = u i := by
      simp [asserted, show 2 * i.val < 2 * s.nonterminalCount by omega, pointAt, i.isLt]
    have ho : asserted s v x u (2 * i.val + 1) = u i := by
      simp [asserted, show 2 * i.val + 1 < 2 * s.nonterminalCount by omega,
        show (2 * i.val + 1) / 2 = i.val by omega, pointAt, i.isLt]
    simp only [Finset.sum_range_succ, Finset.sum_range_zero, zero_add, Nat.add_comm 1 (2 * i.val),
      he, ho, ← add_mul, slot_pair y hz]

/-- Exact slot agreement forces both compressed equations, regardless of the message. -/
theorem column_of_slots
    (h : ∀ k < 2 ^ s.slotLog, actual s p t x k = asserted s v x u k) :
    ColumnHolds s p t v x := by
  have hlive (k : ℕ) (hk : k < s.slotCount) : ev x (root s p t k) = asserted s v x u k :=
    (actual_live s p t x k hk).symm.trans (h k (hk.trans_le (slots_le s)))
  unfold ExponentSchedule.slotCount at hlive
  constructor
  · intro l hl
    rw [hlive _ (by omega), hlive _ (by omega)]
    simp [asserted, show 2*l < 2*s.nonterminalCount by omega,
      show 2*l+1 < 2*s.nonterminalCount by omega, show (2*l+1)/2 = l by omega]
  · rw [hlive _ (by omega)]
    simp [asserted]

/-- The asserted values for all true roots yield the correct initial layer claim. -/
theorem initial_claim (y : Fin s.slotLog → F) (h : ColumnHolds s p t v x)
    (hu : ∀ l : Fin s.nonterminalCount, u l = ev x (root s p t (2*l.val))) :
    s.rootClaim x y u v = multilinearAt (s.rootPoint x y) (nodeTable s p t 0) := by
  rw [actual_eval, ← asserted_eval]
  apply ev_congr
  intro k _
  by_cases hk : k < s.slotCount
  · rw [actual_live s p t x k hk]
    unfold ExponentSchedule.slotCount at hk
    by_cases hn : k < 2 * s.nonterminalCount
    · have hl : k / 2 < s.nonterminalCount := by omega
      simp only [asserted, hn, ↓reduceIte, pointAt, hl, ↓reduceDIte, hu]
      change ev x (root s p t (2 * (k / 2))) = _
      rcases show 2 * (k / 2) = k ∨ 2 * (k / 2) + 1 = k by omega with he | ho
      · rw [he]
      · rw [h.1 _ hl, ho]
    · have he : k = 2 * s.nonterminalCount := by omega
      simp [asserted, he, h.2]
  · have he : s.slotCount ≤ k := Nat.le_of_not_lt hk
    unfold actual
    simp_rw [unused_root s p t _ k he, ev_const]
    unfold ExponentSchedule.slotCount at he
    simp [asserted, show ¬ k < 2 * s.nonterminalCount by omega,
      show k ≠ 2 * s.nonterminalCount by omega]

end BinaryJoltQed.Piop.Integer.ExponentModel
