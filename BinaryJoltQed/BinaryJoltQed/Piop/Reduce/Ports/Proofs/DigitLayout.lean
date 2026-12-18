import BinaryJoltQed.Piop.Reduce.Ports.Statements

/-!
# The two partitions of a pointer

Digit widths partition the bits. The corresponding numbers of nonzero indicators
partition the columns, so the affine lookup of a digit reads exactly its own block.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports

open Interactive Verifier.Transcript MvPolynomial

variable {O : OracleBundle} {g : PortGeometry} {f : StraddleFamily} {n : ℕ}

variable {bits i : ℕ}

/-- Balanced splitting makes precisely the prescribed number of digits. -/
theorem widths_length (bits : ℕ) : (pointerWidths bits).length = pointerChunks bits := by
  simp [pointerWidths, Protocol.Layout.balancedWidths]

/-- The next digit starts immediately after this one. -/
theorem start_succ (h : i < pointerChunks bits) :
    digitStart bits (i+1) = digitStart bits i + digitWidth bits i := by
  have hi : i < (pointerWidths bits).length := by rwa [widths_length]
  simp only [digitStart, List.sum_take_succ _ _ hi, digitWidth, List.getElem?_eq_getElem hi,
    Option.getD_some]

/-- A longer prefix of widths cannot have smaller sum. -/
theorem start_mono (bits : ℕ) : Monotone (digitStart bits) := by
  apply monotone_nat_of_le_succ
  intro j
  by_cases h : j < pointerChunks bits
  · rw [start_succ h]; omega
  · simp [digitStart, List.take_of_length_le (show (pointerWidths bits).length ≤ j by
      rw [widths_length]; omega), List.take_of_length_le (show (pointerWidths bits).length ≤ j+1 by
      rw [widths_length]; omega)]

/-- The remainder distributes one extra bit to each of the first digits. -/
theorem start_end (bits : ℕ) : digitStart bits (pointerChunks bits) = bits := by
  by_cases h : pointerChunks bits = 0
  · have hb : bits = 0 := by unfold pointerChunks at h; omega
    simp [digitStart, hb, pointerChunks]
  have hr := Nat.mod_lt bits (Nat.pos_of_ne_zero h)
  have filt : (Finset.range (pointerChunks bits)).filter (· < bits % pointerChunks bits) =
      Finset.range (bits % pointerChunks bits) := by
    ext j
    simp only [Finset.mem_filter, Finset.mem_range]; omega
  rw [digitStart, List.take_of_length_le (widths_length bits).le, pointerWidths,
    Protocol.Layout.balancedWidths, ← List.sum_toFinset _ List.nodup_range]
  simp only [List.toFinset_range, Finset.sum_add_distrib, Finset.sum_const, Finset.card_range,
    smul_eq_mul, Finset.sum_boole, filt, Nat.cast_id]
  exact (Nat.div_add_mod bits _)

/-- The column blocks store all the nonzero values and omit zero. -/
theorem column_succ (h : i < pointerChunks bits) :
    digitColumn bits (i+1) = digitColumn bits i + (2 ^ digitWidth bits i - 1) := by
  have hi : i < (pointerWidths bits).length := by rwa [widths_length]
  rw [digitColumn, List.take_succ_eq_append_getElem hi, List.map_append, List.sum_append]
  simp only [List.map_singleton, List.sum_singleton, digitColumn, digitWidth,
    List.getElem?_eq_getElem hi, Option.getD_some, Protocol.Layout.indicators]

/-- Contiguous blocks partition an initial interval, including empty blocks. -/
private theorem block_bijective {m size : ℕ} (s w : ℕ → ℕ)
    (h0 : s 0 = 0) (hend : s m = size) (step : ∀ i < m, s (i+1) = s i + w i)
    (cell : ((i : Fin m) × Fin (w i)) → Fin size)
    (val : ∀ i j, (cell ⟨i, j⟩).val = s i.val + j.val) : Function.Bijective cell := by
  have mono {i j : ℕ} (hi : i ≤ j) (hj : j ≤ m) : s i ≤ s j := by
    induction j, hi using Nat.le_induction with
    | base => exact le_rfl
    | succ j _ ih => rw [step j hj]; exact (ih (by omega)).trans (Nat.le_add_right _ _)
  constructor
  · rintro ⟨i,a⟩ ⟨j,b⟩ he
    have eq := congrArg Fin.val he
    rw [val, val] at eq
    have hij : i = j := by
      rcases lt_trichotomy i j with h|h|h
      · have hm := mono (i := i.val+1) (j := j.val) h j.isLt.le
        rw [step _ i.isLt] at hm; omega
      · exact h
      · have hm := mono (i := j.val+1) (j := i.val) h i.isLt.le
        rw [step _ j.isLt] at hm; omega
    subst j
    have : a = b := Fin.ext (by omega)
    rw [this]
  · intro k
    have ex : ∃ j, k.val < s j := ⟨m, hend.symm ▸ k.isLt⟩
    have hn := Nat.find_spec ex
    have hm := Nat.find_min' ex (m := m) (by omega)
    have hp : 0 < Nat.find ex := Nat.pos_of_ne_zero (by intro h; rw [h,h0] at hn; omega)
    let i : Fin m := ⟨Nat.find ex - 1, by omega⟩
    have hl := Nat.find_min ex (m := i.val) (by dsimp [i]; omega)
    have hs := step _ i.isLt
    rw [show i.val + 1 = Nat.find ex by dsimp [i]; omega] at hs
    refine ⟨⟨i, ⟨k.val - s i, by omega⟩⟩, Fin.ext ?_⟩
    rw [val]; simp only; omega

/-- The index of a bit within the whole pointer. -/
def bitCell (i : Fin (pointerChunks bits)) (j : Fin (digitWidth bits i)) : Fin bits :=
  ⟨digitStart bits i + j.val, by
    have h := start_mono bits (show i.val+1 ≤ pointerChunks bits from i.isLt)
    rw [start_succ i.isLt, start_end] at h; omega⟩

/-- Bit blocks give a low-first reindexing of the coordinates. -/
def bitBlocks (bits : ℕ) : ((i : Fin (pointerChunks bits)) × Fin (digitWidth bits i)) ≃
    Fin bits :=
  Equiv.ofBijective (fun p => bitCell p.1 p.2)
    (block_bijective (digitStart bits) (digitWidth bits) (by simp [digitStart])
      (start_end bits) (fun _ => start_succ) _ (fun _ _ => rfl))

/-- The indicator at local column j represents value j + 1. -/
def digitCell (i : Fin (pointerChunks bits)) (j : Fin (2^digitWidth bits i - 1)) :
    Fin (pointerWidth bits) :=
  ⟨digitColumn bits i + j.val, by
    have h : digitColumn bits (i.val+1) ≤ pointerWidth bits := by
      unfold digitColumn pointerWidth Spec.pointerCells
      rw [List.map_take]
      exact List.Sublist.sum_le_sum (List.take_sublist _ _) (by intros; omega)
    rw [column_succ i.isLt] at h; omega⟩

/-- Every stored indicator belongs to a unique block. -/
theorem cells_bijective (bits : ℕ) : Function.Bijective (fun p :
    (i : Fin (pointerChunks bits)) × Fin (2 ^ digitWidth bits i - 1) => digitCell p.1 p.2) :=
  block_bijective (digitColumn bits) (fun i => 2^digitWidth bits i - 1)
    (by simp [digitColumn]) (by rw [digitColumn, List.take_of_length_le (widths_length bits).le]; rfl)
    (fun _ => column_succ) _ (fun _ _ => rfl)

/-- A column can be inspected at its local digit index. -/
theorem cell_cover (k : Fin (pointerWidth bits)) : ∃ i j, digitCell (bits := bits) i j = k := by
  obtain ⟨⟨i,j⟩, h⟩ := (cells_bijective bits).2 k
  exact ⟨i,j,h⟩

/-- The unsigned value of a pointer digit. -/
def digitVal (x : ℕ) (i : Fin (pointerChunks bits)) : Fin (2 ^ digitWidth bits i) :=
  ⟨(x / 2 ^ digitStart bits i) % 2 ^ digitWidth bits i, Nat.mod_lt _ (Nat.two_pow_pos _)⟩

/-- Restrict an affine read to its block of stored indicators. -/
theorem digit_apply (i : Fin (pointerChunks bits)) (c : ℕ → F128) (a : Fin (pointerWidth bits) → Bool) :
    (digitRead i c).apply a = c 0 + ∑ j : Fin (2^digitWidth bits i - 1),
      (c (j.val + 1) + c 0) * bitValue (a (digitCell i j)) := by
  unfold AffineRead.apply
  congr 1
  symm
  apply Fintype.sum_of_injective (digitCell i)
  · intro j k h
    exact Fin.ext (Nat.add_left_cancel (congrArg Fin.val h))
  · intro k hk
    simp only [digitRead]
    split
    · rename_i h
      unfold Protocol.Layout.indicators at h
      exfalso
      exact hk ⟨⟨k.val - digitColumn bits i, by omega⟩, Fin.ext (by simp [digitCell]; omega)⟩
    · rw [zero_mul]
  · intro j
    simp [digitRead, digitCell, Protocol.Layout.indicators, j.isLt]

/-- In a canonical block only the pointer's nonzero digit is stored. -/
theorem encoded_cell (x : ℕ) (i : Fin (pointerChunks bits)) (j : Fin (2^digitWidth bits i - 1)) :
    encodedPointer bits x (digitCell i j) = decide ((digitVal x i).val = j.val + 1) := by
  unfold encodedPointer
  apply decide_eq_decide.mpr
  change (∃ k, (digitVal x k).val ≠ 0 ∧ (digitCell i j).val =
    digitColumn bits k + ((digitVal x k).val - 1)) ↔ _
  constructor
  · rintro ⟨k,hk,he⟩
    let l : Fin (2^digitWidth bits k - 1) := ⟨(digitVal x k).val - 1, by
      have := (digitVal x k).isLt; omega⟩
    have h := (cells_bijective bits).1 (a₁ := ⟨i,j⟩) (a₂ := ⟨k,l⟩) (Fin.ext he)
    have eq := congrArg Sigma.fst h
    change i = k at eq
    subst k
    simp only [digitCell] at he; omega
  · intro he
    exact ⟨i, by omega, by simp [digitCell, he]⟩

/-- Casting a digit back to a vertex selects the corresponding pointer bits. -/
theorem digit_bits (x : ℕ) (i : Fin (pointerChunks bits)) (j : Fin (digitWidth bits i)) :
    (digitVal x i).val.testBit j.val = x.testBit (bitCell i j).val := by
  simp [digitVal, Nat.testBit_mod_two_pow, Nat.testBit_div_two_pow, bitCell,
    j.isLt, Nat.add_comm]

/-- Integer bits are the low-first coordinates of the inverse equivalence. -/
theorem vertex_test {m : ℕ} (x : Fin (2^m)) (j : Fin m) :
    finFunctionFinEquiv.symm x j = if x.val.testBit j.val then 1 else 0 := by
  apply Fin.ext
  rw [finFunctionFinEquiv_symm_apply_val, Nat.testBit_eq_decide_div_mod_eq]
  split <;> simp_all

/-- Any collection of digits gives one bounded integer by concatenation. -/
theorem digits_surj (d : (i : Fin (pointerChunks bits)) → Fin (2^digitWidth bits i)) :
    ∃ x < 2^bits, ∀ i, digitVal x i = d i := by
  let v : Vertex bits := fun j =>
    let p := (bitBlocks bits).symm j
    finFunctionFinEquiv.symm (d p.1) p.2
  let x := finFunctionFinEquiv v
  refine ⟨x.val, x.isLt, fun i => finFunctionFinEquiv.symm.injective ?_⟩
  funext j
  rw [vertex_test, digit_bits, ← vertex_test x, show x = finFunctionFinEquiv v from rfl,
    Equiv.symm_apply_apply]
  change v (bitBlocks bits ⟨i,j⟩) = _
  unfold v
  rw [Equiv.symm_apply_apply]

end BinaryJoltQed.Piop.Reduce.Ports
