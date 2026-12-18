import BinaryJoltQed.Run.Extract

/-!
# Soundness of the extractor: words and histories over $\mathbb{F}_2$

The algebra of `Protocol.wordOf` on $\mathbb{F}_2$-valued bit vectors, and the register and RAM
histories `regAt` and `ramAt` of a table indexed by a natural cycle count, so that the state
after the last cycle has a history too.

* `getLsbD_wordOf`, `wordOf_add`, `wordOf_mul`, `wordOf_ofBool`: `wordOf` sends addition in
  $\mathbb{F}_2$ to XOR and reads the embedded bits of a word back as the word.
* `regAt` and `ramAt`: $\mathrm{RegVal}$ and $\mathrm{RamVal}$ before cycle `n` for every natural
  `n`. They agree with `Tables.regVal` and `Tables.ramVal` below `T` (`regVal_eq_regAt`,
  `ramVal_eq_ramAt`), `ramAt` at `T` is `Tables.ramFinal` (`ramFinal_eq_ramAt`), and both satisfy
  the one-cycle recurrences `regAt_succ` and `ramAt_succ`.
-/

open scoped BigOperators

namespace BinaryJoltQed.Run.Sound

open BinaryJoltQed.Protocol (wordOf boolWord getLsbD_boolWord)
open BinaryJoltQed.Protocol.Layout (ChunkWidths)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam logKBytecode ofBool wordBit)

/-! ## Words over $\mathbb{F}_2$ -/

/-- Bit `i` of `wordOf f` is set exactly when `f i = 1`. -/
theorem getLsbD_wordOf (f : Fin 64 → ZMod 2) (i : Fin 64) :
    (wordOf f).getLsbD i = decide (f i = 1) :=
  getLsbD_boolWord _ i

/-- Two words agree when their bits below 64 agree. -/
theorem word_ext {x y : BitVec 64} (h : ∀ i : Fin 64, x.getLsbD i = y.getLsbD i) : x = y :=
  BitVec.eq_of_getLsbD_eq fun i hi => h ⟨i, hi⟩

/-- `wordOf` sends pointwise addition in $\mathbb{F}_2$ to XOR. -/
theorem wordOf_add (f g : Fin 64 → ZMod 2) :
    wordOf (fun i => f i + g i) = wordOf f ^^^ wordOf g := by
  apply word_ext
  intro i
  rw [BitVec.getLsbD_xor, getLsbD_wordOf, getLsbD_wordOf, getLsbD_wordOf]
  generalize f i = a
  generalize g i = b
  revert a b
  decide

/-- `wordOf` of a scalar multiple: the word itself for scalar 1 and zero for scalar 0. -/
theorem wordOf_mul (c : ZMod 2) (f : Fin 64 → ZMod 2) :
    wordOf (fun i => c * f i) = if c = 1 then wordOf f else 0 := by
  apply word_ext
  intro i
  rw [getLsbD_wordOf]
  split_ifs with hc
  · rw [hc, getLsbD_wordOf]; simp
  · have hc0 : c = 0 := by
      generalize c = a at hc ⊢
      revert a
      decide
    simp [hc0]

/-- `wordOf` of the zero vector is the zero word. -/
theorem wordOf_zero : wordOf (fun _ => (0 : ZMod 2)) = 0 := by
  apply word_ext
  intro i
  rw [getLsbD_wordOf]
  simp

/-- `wordOf` of embedded Booleans is `boolWord`. -/
theorem wordOf_ofBool (g : Fin 64 → Bool) :
    wordOf (fun i => (ofBool (g i) : ZMod 2)) = boolWord g := by
  apply word_ext
  intro i
  rw [getLsbD_wordOf, getLsbD_boolWord]
  cases g i <;> decide

/-- `wordOf` of a vector equal to the embedded bits of `W` is `W`. -/
theorem wordOf_eq_of_bits {f : Fin 64 → ZMod 2} {W : BitVec 64} (h : ∀ i, f i = wordBit W i) :
    wordOf f = W := by
  rw [show f = fun i => (wordBit W i : ZMod 2) from funext h]
  exact Protocol.wordOf_wordBit W

/-! ## Histories indexed by a natural cycle count -/

section Histories

variable {R : Type*} [CommRing R] {T : ℕ}

/-- Splitting the prefix indicator of cycle `n + 1`: the cycles before `n`, and cycle `n` when it
exists. -/
theorem sum_prefix_succ (g : Fin T → R) (n : ℕ) :
    ∑ l : Fin T, (if l.val < n + 1 then (1 : R) else 0) * g l =
      ∑ l : Fin T, (if l.val < n then (1 : R) else 0) * g l + if h : n < T then g ⟨n, h⟩ else 0 := by
  have split : ∀ l : Fin T, (if l.val < n + 1 then (1 : R) else 0) * g l =
      (if l.val < n then (1 : R) else 0) * g l + (if l.val = n then g l else 0) := by
    intro l
    by_cases h₁ : l.val < n
    · have : l.val ≠ n := by omega
      simp [h₁, this, show l.val < n + 1 by omega]
    · by_cases h₂ : l.val = n
      · simp [h₂]
      · have : ¬ l.val < n + 1 := by omega
        simp [h₁, h₂, this]
  rw [Finset.sum_congr rfl fun l _ => split l, Finset.sum_add_distrib]
  congr 1
  split_ifs with h
  · rw [Finset.sum_eq_single ⟨n, h⟩]
    · simp
    · intro l _ hl
      have : l.val ≠ n := fun e => hl (Fin.ext e)
      simp [this]
    · simp
  · refine Finset.sum_eq_zero fun l _ => ?_
    have : l.val ≠ n := by omega
    simp [this]

/-- The prefix indicator of a count at least `T` covers every cycle. -/
theorem sum_prefix_of_le (g : Fin T → R) {n : ℕ} (h : T ≤ n) :
    ∑ l : Fin T, (if l.val < n then (1 : R) else 0) * g l = ∑ l : Fin T, g l := by
  refine Finset.sum_congr rfl fun l _ => ?_
  simp [show l.val < n by omega]

variable (widths : ChunkWidths) (bits : Fin T → Fin 256 → R)
  (pub : PublicRows (logKRam widths) (logKBytecode widths))

/-- $\mathrm{RegVal}[k,i,n]$ for a natural cycle count `n`: the XOR of the gated increments of
the cycles before `n`. -/
def regAt (k : Fin 32) (i : Fin 64) (n : ℕ) : R :=
  ∑ l : Fin T, (if l.val < n then 1 else 0) *
    (Protocol.Tables.rdWa widths bits pub k l * (1 + Protocol.Tables.store widths bits pub l) *
      Protocol.Tables.incTable bits i l)

/-- $\mathrm{RamVal}[k,i,n]$ for a natural cycle count `n`: $M_0$ plus the store increments of
the cycles before `n`. -/
def ramAt (k : Fin (2 ^ logKRam widths)) (i : Fin 64) (n : ℕ) : R :=
  Protocol.Tables.initialRam widths pub k i +
    ∑ l : Fin T, (if l.val < n then 1 else 0) *
      (Protocol.Tables.ramRa widths bits k l * Protocol.Tables.store widths bits pub l *
        Protocol.Tables.incTable bits i l)

/-- `Tables.regVal` is `regAt` at the cycle's index. -/
theorem regVal_eq_regAt (k : Fin 32) (i : Fin 64) (j : Fin T) :
    Protocol.Tables.regVal widths bits pub k i j = regAt widths bits pub k i j.val := by
  unfold Protocol.Tables.regVal regAt
  refine Finset.sum_congr rfl fun l _ => ?_
  simp only [Fin.lt_def, mul_assoc]

/-- `Tables.ramVal` is `ramAt` at the cycle's index. -/
theorem ramVal_eq_ramAt (k : Fin (2 ^ logKRam widths)) (i : Fin 64) (j : Fin T) :
    Protocol.Tables.ramVal widths bits pub k i j = ramAt widths bits pub k i j.val := by
  unfold Protocol.Tables.ramVal ramAt
  congr 1
  refine Finset.sum_congr rfl fun l _ => ?_
  simp only [Fin.lt_def, mul_assoc]

/-- `Tables.ramFinal` is `ramAt` after the last cycle. -/
theorem ramFinal_eq_ramAt (k : Fin (2 ^ logKRam widths)) (i : Fin 64) :
    Protocol.Tables.ramFinal widths bits pub k i = ramAt widths bits pub k i T := by
  unfold Protocol.Tables.ramFinal ramAt
  rw [sum_prefix_of_le _ le_rfl]

/-- The register-history recurrence over natural counts. -/
theorem regAt_succ (k : Fin 32) (i : Fin 64) (n : ℕ) (h : n < T) :
    regAt widths bits pub k i (n + 1) = regAt widths bits pub k i n +
      Protocol.Tables.rdWa widths bits pub k ⟨n, h⟩ *
        (1 + Protocol.Tables.store widths bits pub ⟨n, h⟩) * Protocol.Tables.incTable bits i ⟨n, h⟩ := by
  unfold regAt
  rw [sum_prefix_succ, dite_eq_left h]

/-- The RAM-history recurrence over natural counts. -/
theorem ramAt_succ (k : Fin (2 ^ logKRam widths)) (i : Fin 64) (n : ℕ) (h : n < T) :
    ramAt widths bits pub k i (n + 1) = ramAt widths bits pub k i n +
      Protocol.Tables.ramRa widths bits k ⟨n, h⟩ * Protocol.Tables.store widths bits pub ⟨n, h⟩ *
        Protocol.Tables.incTable bits i ⟨n, h⟩ := by
  unfold ramAt
  rw [sum_prefix_succ, dite_eq_left h, add_assoc]

/-- At count zero the RAM history is $M_0$. -/
theorem ramAt_zero (k : Fin (2 ^ logKRam widths)) (i : Fin 64) :
    ramAt widths bits pub k i 0 = Protocol.Tables.initialRam widths pub k i := by
  simp [ramAt]

/-- At count zero the register history is zero. -/
theorem regAt_zero (k : Fin 32) (i : Fin 64) : regAt widths bits pub k i 0 = 0 := by
  simp [regAt]

end Histories

end BinaryJoltQed.Run.Sound
