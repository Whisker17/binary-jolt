import BinaryJoltQed.Exec.Defs.Committed
import BinaryJoltQed.Exec.Kernels
import BinaryJoltQed.Exec.Bridge

/-!
# The committed openings are the spec's

The executable committed openings of `Exec/Defs/Committed.lean` equal their specification.
`columnSums_getElem` says that for any weights `E` over the $2^n$ cycles, entry `y < 256` of
`columnSums c E` is $\sum_j E(j)\,\mathrm{Bits}[j,y]$ with $\mathrm{Bits}$ = `c.toBits n`.
`openCommitted_eq` says that for inputs that represent a context (`inp.Represents ctx`),
`openCommitted inp q u` is `specOpening (CommittedPolynomial.table ctx B q) u` with
`B := inp.committed.toBits ctx.logT`, for every committed polynomial `q` and every runtime point
`u`. The proofs split `BooleanTable.extension` over `ofTwo` and prove the `Nat` layout constants
equal to `Layout`'s.

The extension of a two-part table (`extension_ofTwo`) is the extension in the high (cycle) part
of the extension in the low part, which is how the executable binds the address or bit part
first and sums over the cycles afterwards. `Widths.variantEnd_eq` and the column constants tie
the `Nat` restatements of `Exec/Defs/Committed.lean` to `Layout`.
-/

namespace BinaryJoltQed.Exec

open Protocol

/-! ## Column sums -/

section Sums

variable {R : Type} [CommRing R] [Inhabited R]

omit [Inhabited R] in
/-- A left fold of `acc + g k` over `List.range n` adds the sum of `g` below `n`. -/
theorem foldl_range_add (g : ℕ → R) :
    ∀ n init, (List.range n).foldl (fun acc k => acc + g k) init =
      init + ∑ k ∈ Finset.range n, g k
  | 0, _ => by simp
  | n + 1, init => by
    rw [List.range_succ, List.foldl_append, foldl_range_add g n, Finset.sum_range_succ]
    simp [add_assoc]

omit [Inhabited R] in
/-- `sumRange` is the `Finset.range` sum. -/
theorem sumRange_eq (n : ℕ) (g : ℕ → R) : sumRange n g = ∑ k ∈ Finset.range n, g k := by
  rw [sumRange, foldl_range_add, zero_add]

/-- `addBits` keeps the size. -/
@[simp] theorem size_addBits (ws : Array UInt64) (e : R) :
    ∀ (cnt y : ℕ) (S : Array R), (addBits ws e cnt y S).size = S.size
  | 0, _, _ => rfl
  | cnt + 1, y, S => by
    simp only [addBits]
    rw [size_addBits ws e cnt (y + 1)]
    split <;> simp

/-- `addBits` adds `e` to entry `z` exactly when `z` is in its range and bit `z` is set. -/
theorem addBits_getElem (ws : Array UInt64) (e : R) :
    ∀ (cnt y : ℕ) (S : Array R), y + cnt ≤ S.size → ∀ z, z < S.size →
      (addBits ws e cnt y S)[z]! =
        S[z]! + if y ≤ z ∧ z < y + cnt ∧ bitOf ws[z / 64]! (z % 64) = true then e else 0
  | 0, y, S, _, z, _ => by
    rw [addBits, ite_eq_right (by omega), add_zero]
  | cnt + 1, y, S, hs, z, hz => by
    simp only [addBits]
    generalize hS' : (if bitOf ws[y / 64]! (y % 64) = true then S.set! y (S[y]! + e) else S) = S'
    have hsz : S'.size = S.size := by rw [← hS']; split <;> simp
    have hget : S'[z]! = S[z]! + if z = y ∧ bitOf ws[y / 64]! (y % 64) = true then e else 0 := by
      rw [← hS']
      by_cases hb : bitOf ws[y / 64]! (y % 64) = true
      · rw [ite_eq_left hb, getElem!_set! _ _ _ _ (by omega)]
        by_cases hzy : z = y
        · subst hzy
          rw [ite_eq_left rfl, ite_eq_left ⟨rfl, hb⟩]
        · rw [ite_eq_right (Ne.symm hzy), ite_eq_right (fun h => hzy h.1), add_zero]
      · rw [ite_eq_right hb, ite_eq_right (fun h => hb h.2), add_zero]
    rw [addBits_getElem ws e cnt (y + 1) S' (by omega) z (by omega), hget, add_assoc]
    congr 1
    by_cases hzy : z = y
    · subst hzy
      have hn : ¬(z + 1 ≤ z ∧ z < z + 1 + cnt ∧ bitOf ws[z / 64]! (z % 64) = true) :=
        fun h => absurd h.1 (by omega)
      rw [ite_eq_right hn, add_zero]
      by_cases hb : bitOf ws[z / 64]! (z % 64) = true
      · rw [ite_eq_left ⟨rfl, hb⟩, ite_eq_left ⟨le_rfl, by omega, hb⟩]
      · rw [ite_eq_right (fun h => hb h.2), ite_eq_right (fun h => hb h.2.2)]
    · rw [ite_eq_right (fun h => hzy h.1), zero_add]
      exact if_congr
        ⟨fun h => ⟨by omega, by omega, h.2.2⟩, fun h => ⟨by omega, by omega, h.2.2⟩⟩
        rfl rfl

/-- Bit `z < 256` of the words of `c.row j` is column `z` of cycle `j`. -/
theorem Committed.bitOf_row (c : Committed) (j z : ℕ) (hz : z < 256) :
    bitOf (c.row j)[z / 64]! (z % 64) = c.bit j z := by
  rw [Committed.bit, ite_eq_left hz]
  obtain h | h | h | h : z / 64 = 0 ∨ z / 64 = 1 ∨ z / 64 = 2 ∨ z / 64 = 3 := by omega
  all_goals rw [h]; rfl

@[simp] theorem size_sumRows (c : Committed) (E : Array R) :
    ∀ (cnt j : ℕ) (S : Array R), (sumRows c E cnt j S).size = S.size
  | 0, _, _ => rfl
  | cnt + 1, j, S => by
    simp only [sumRows]
    rw [size_sumRows c E cnt (j + 1), size_addBits]

/-- `sumRows` adds to entry `z` the weights of the rows in its range whose column `z` is set. -/
theorem sumRows_getElem (c : Committed) (E : Array R) :
    ∀ (cnt j : ℕ) (S : Array R), S.size = 256 → ∀ z, z < 256 →
      (sumRows c E cnt j S)[z]! =
        S[z]! + ∑ k ∈ Finset.range cnt, if c.bit (j + k) z then E[j + k]! else 0
  | 0, _, S, _, z, _ => by simp [sumRows]
  | cnt + 1, j, S, hS, z, hz => by
    simp only [sumRows]
    rw [sumRows_getElem c E cnt (j + 1) _ (by rw [size_addBits, hS]) z hz,
      addBits_getElem _ _ 256 0 S (by omega) z (by omega), Finset.sum_range_succ']
    have hrow : (0 ≤ z ∧ z < 0 + 256 ∧ bitOf (c.row j)[z / 64]! (z % 64) = true) ↔
        c.bit j z = true := by
      rw [Committed.bitOf_row c j z hz]
      exact ⟨fun h => h.2.2, fun h => ⟨Nat.zero_le _, by omega, h⟩⟩
    rw [if_congr hrow rfl rfl]
    simp only [Nat.add_zero, show ∀ k, j + 1 + k = j + (k + 1) from fun k => by omega]
    ring

/-- Entry `z < 256` of the column sums is $\sum_{k<|E|}[\mathrm{Bits}[k,z]]E[k]$. -/
theorem columnSums_getElem_sum (c : Committed) (E : Array R) (z : ℕ) (hz : z < 256) :
    (columnSums c E)[z]! = ∑ k ∈ Finset.range E.size, if c.bit k z then E[k]! else 0 := by
  rw [columnSums, sumRows_getElem _ _ _ _ _ (by simp) z hz]
  simp [getElem!_pos (Array.replicate 256 (0 : R)) z (by simp; omega)]

/-- For any weights `E` on the $2^n$ cycles, entry `y < 256` of the column sums is
$\sum_j E(j)\,\mathrm{Bits}[j,y]$. -/
theorem columnSums_getElem {n : ℕ} (c : Committed) (E : Fin (2 ^ n) → R) (y : ℕ)
    (hy : y < 256) :
    (columnSums c (Array.ofFn E))[y]! = ∑ j, E j * Tables.column (c.toBits n) j y := by
  rw [columnSums_getElem_sum c _ y hy, Array.size_ofFn, ← Fin.sum_univ_eq_sum_range]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [getElem!_ofFn, Committed.column_toBits]
  cases c.bit j y <;> simp [Tables.ofBool]

/-- `mleBool` on any weights: the sum of the weights over the support. -/
theorem mleBool_eq_sum (e : Array R) (f : ℕ → Bool) (he : e.size < USize.size) :
    mleBool e f = ∑ k ∈ Finset.range e.size, if f k then e[k]! else 0 := by
  rw [mleBool, boolFrom_eq _ _ _ _ _ (by simpa using he), zero_add]
  simp

end Sums

/-! ## Extensions of one- and two-part tables -/

section Extension

variable {F : Type} [Field F] [CharP F 2]

/-- The extension of a one-part table is `mleAt`. -/
theorem extension_ofOne {n : ℕ} (f : Fin (2 ^ n) → F) (u : Fin n → F) :
    BooleanTable.extension (BooleanTable.ofOne n f) u = EvalContext.mleAt u f := by
  show EvalContext.mleAt u (fun k => f (finFunctionFinEquiv (finFunctionFinEquiv.symm k))) = _
  simp only [Equiv.apply_symm_apply]

/-- The extension of a two-part table is the extension in the high part of the extension in the
low part: `BooleanTable.extension_ofTwo` with the two sums swapped. -/
theorem extension_ofTwo {m n : ℕ} (f : Fin (2 ^ m) → Fin (2 ^ n) → F)
    (u : Fin (m + n) → F) :
    BooleanTable.extension (BooleanTable.ofTwo m n f) u =
      EvalContext.mleAt (fun i => u (Fin.natAdd m i))
        (fun j => EvalContext.mleAt (fun i => u (Fin.castAdd n i)) fun a => f a j) := by
  conv_lhs => rw [← Fin.append_castAdd_natAdd (f := u), BooleanTable.extension_ofTwo]
  unfold EvalContext.mleAt
  simp only [Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun a _ => ?_
  ring

end Extension

/-! ## Arrays of points -/

section Points

variable {R : Type} [CommRing R] [Inhabited R]

/-- The `eq` table of a point is the array of `eq` weights. -/
theorem eqTable_ofFn [CharP R 2] {n : ℕ} (hn : 2 ^ n < USize.size) (u : Fin n → R) :
    eqTable (Array.ofFn u) = Array.ofFn fun k : Fin (2 ^ n) => eq u (bits k) := by
  apply Array.ext (by rw [eqTable_size, Array.size_ofFn])
  intro k h1 h2
  rw [Array.size_ofFn] at h2
  have h := eqTable_getElem hn u ⟨k, h2⟩
  rw [getElem!_pos _ k h1] at h
  simp [h]

omit [CommRing R] [Inhabited R] in
/-- The first `m` coordinates of a point on `m + n` coordinates. -/
theorem extract_low {m n : ℕ} (u : Fin (m + n) → R) :
    (Array.ofFn u).extract 0 m = Array.ofFn fun i : Fin m => u (Fin.castAdd n i) := by
  apply Array.ext (by simp)
  intro k h1 h2
  simp

omit [CommRing R] [Inhabited R] in
/-- The last `n` coordinates of a point on `m + n` coordinates. -/
theorem extract_high {m n : ℕ} (u : Fin (m + n) → R) :
    (Array.ofFn u).extract m (Array.ofFn u).size =
      Array.ofFn fun i : Fin n => u (Fin.natAdd m i) := by
  apply Array.ext (by simp)
  intro k h1 h2
  simp

end Points

/-! ## The openings -/

section Openings

variable {F : Type} [Field F] [CharP F 2] [Inhabited F]

/-- `Widths.variantEnd` is `Tables.variantEnd`. -/
theorem startAtNat_eq :
    ∀ (s : ℕ) (ks : List ℕ) (c : ℕ), startAtNat s ks c = Layout.startAt s ks c
  | _, [], c => by cases c <;> rfl
  | _, _ :: _, 0 => rfl
  | s, k :: ks, c + 1 => startAtNat_eq (padStartNat s k + indicatorsNat k) ks c

theorem Widths.variantEnd_eq (w : Widths) : w.variantEnd = Tables.variantEnd w.toChunkWidths :=
  startAtNat_eq _ _ _

/-- The single-column openings: `mleBool` of the column on the `eq` table. -/
theorem mleBool_column {n : ℕ} (hn : 2 ^ n < USize.size) (c : Committed) (u : Fin n → F)
    (y : ℕ) :
    mleBool (eqTable (Array.ofFn u)) (fun j => c.bit j y) =
      EvalContext.mleAt u fun j => Tables.column (c.toBits n) j y := by
  rw [mleBool_eq_sum _ _ (by rw [eqTable_size]; exact hn), eqTable_size, EvalContext.mleAt,
    ← Fin.sum_univ_eq_sum_range]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [eqTable_getElem hn u j, Committed.column_toBits]
  cases c.bit j y <;> simp [Tables.ofBool]

/-- The `inc` opening. -/
theorem incValue_eq {n : ℕ} (hn : 2 ^ n < USize.size) (c : Committed) (p : Fin 6 → F)
    (r : Fin n → F) :
    incValue (columnSums c (eqTable (Array.ofFn r))) (eqTable (Array.ofFn p)) =
      EvalContext.mleAt r fun j => EvalContext.mleAt p fun i =>
        Tables.incTable (c.toBits n) i j := by
  rw [incValue, sumRange_eq, show 64 = 2 ^ 6 from rfl, ← Fin.sum_univ_eq_sum_range,
    eqTable_ofFn hn]
  simp only [EvalContext.mleAt, Finset.mul_sum, Tables.incTable, Layout.incColumn]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [eqTable_getElem (by have := USize.le_size; omega) p i,
    columnSums_getElem c _ i.val (by have := i.isLt; omega), Finset.mul_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  ring

/-- The restored position chunk at a cycle is the extension of `Tables.posTable` in the
address part. -/
theorem posEntry_eq {n : ℕ} (c : Committed) (d : Fin 2) (p : Fin 3 → F) (j : Fin (2 ^ n)) :
    posEntry c d.val (eqTable (Array.ofFn p)) j.val =
      EvalContext.mleAt p fun v => Tables.posTable (c.toBits n) d v j := by
  have h8 : 2 ^ 3 < USize.size := by have := USize.le_size; omega
  have hR : (EvalContext.mleAt p fun v => Tables.posTable (c.toBits n) d v j) =
      ∑ v ∈ Finset.range (2 ^ 3), (eqTable (Array.ofFn p))[v]! *
        Tables.restoredEntry (c.toBits n) (fun w => Layout.posChunkStart d + w - 1) 3 v j := by
    rw [EvalContext.mleAt, ← Fin.sum_univ_eq_sum_range]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [eqTable_getElem h8 p k]
    rfl
  rw [hR, show (2 : ℕ) ^ 3 = 7 + 1 from rfl, Finset.sum_range_succ']
  simp only [Tables.restoredEntry, Nat.add_one_ne_zero, ↓reduceIte, Layout.posChunkStart]
  rw [Finset.sum_Ico_eq_sum_range, show (2 : ℕ) ^ 3 - 1 = 7 from rfl, posEntry, sumRange_eq]
  simp only [show ∀ k, 66 + 7 * (d : ℕ) + (k + 1) - 1 = 66 + 7 * (d : ℕ) + k from
      fun k => by omega,
    show ∀ k, 66 + 7 * (d : ℕ) + (1 + k) - 1 = 66 + 7 * (d : ℕ) + k from fun k => by omega,
    Committed.column_toBits]
  have hs : ∀ w, (if c.bit j (66 + 7 * (d : ℕ) + w) = true then
      (eqTable (Array.ofFn p))[w + 1]! + (eqTable (Array.ofFn p))[0]! else 0) =
      (eqTable (Array.ofFn p))[w + 1]! * Tables.ofBool (c.bit j (66 + 7 * (d : ℕ) + w)) +
        (eqTable (Array.ofFn p))[0]! * Tables.ofBool (c.bit j (66 + 7 * (d : ℕ) + w)) := by
    intro w
    cases c.bit j (66 + 7 * (d : ℕ) + w) <;> simp [Tables.ofBool]
  simp only [hs, Finset.sum_add_distrib, ← Finset.mul_sum]
  ring

/-- The `posRa` openings. -/
theorem posValue_eq {n : ℕ} (hn : 2 ^ n < USize.size) (c : Committed) (d : Fin 2) (p : Fin 3 → F)
    (r : Fin n → F) :
    posValue c d.val (eqTable (Array.ofFn r)) (eqTable (Array.ofFn p)) =
      EvalContext.mleAt r fun j => EvalContext.mleAt p fun v =>
        Tables.posTable (c.toBits n) d v j := by
  rw [posValue, sumRange_eq, eqTable_size, ← Fin.sum_univ_eq_sum_range, EvalContext.mleAt]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [eqTable_getElem hn r j, posEntry_eq]

/-- The `variantBits` opening. -/
theorem variantValue_eq {n : ℕ} (hn : 2 ^ n < USize.size) (c : Committed) (stop : ℕ)
    (z : Fin 10 → F) (r : Fin n → F) (widths : Layout.ChunkWidths)
    (hstop : stop = Tables.variantEnd widths) :
    variantValue stop (columnSums c (eqTable (Array.ofFn r))) (eqTable (Array.ofFn z)) =
      EvalContext.mleAt r fun j => EvalContext.mleAt z fun a =>
        Tables.variantBits widths (c.toBits n) a j := by
  subst hstop
  have h10 : 2 ^ 10 < USize.size := by have := USize.le_size; omega
  have hR : (EvalContext.mleAt r fun j => EvalContext.mleAt z fun a =>
        Tables.variantBits widths (c.toBits n) a j) =
      ∑ a ∈ Finset.range (2 ^ 10), (eqTable (Array.ofFn z))[a]! *
        (if 512 ≤ a ∧ a - 512 < Tables.variantEnd widths then
          ∑ j : Fin (2 ^ n), eq r (bits j) * Tables.column (c.toBits n) j (a - 512) else 0) := by
    simp only [EvalContext.mleAt, Finset.mul_sum]
    rw [Finset.sum_comm, ← Fin.sum_univ_eq_sum_range]
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [eqTable_getElem h10 z a]
    by_cases hc : 512 ≤ a.val ∧ a.val - 512 < Tables.variantEnd widths
    · simp only [Tables.variantBits, hc, and_self, ↓reduceIte, Finset.mul_sum]
      exact Finset.sum_congr rfl fun j _ => by ring
    · simp only [Tables.variantBits, hc, ↓reduceIte, mul_zero, Finset.sum_const_zero]
  rw [hR, show (2 : ℕ) ^ 10 = 512 + (256 + 256) from rfl, Finset.sum_range_add,
    Finset.sum_range_add, variantValue, sumRange_eq]
  have hlow : ∑ a ∈ Finset.range 512, (eqTable (Array.ofFn z))[a]! *
      (if 512 ≤ a ∧ a - 512 < Tables.variantEnd widths then
        ∑ j : Fin (2 ^ n), eq r (bits j) * Tables.column (c.toBits n) j (a - 512) else 0) = 0 := by
    refine Finset.sum_eq_zero fun a ha => ?_
    rw [Finset.mem_range] at ha
    rw [ite_eq_right (by omega), mul_zero]
  have hhigh : ∑ y ∈ Finset.range 256, (eqTable (Array.ofFn z))[512 + (256 + y)]! *
      (if 512 ≤ 512 + (256 + y) ∧ 512 + (256 + y) - 512 < Tables.variantEnd widths then
        ∑ j : Fin (2 ^ n), eq r (bits j) *
          Tables.column (c.toBits n) j (512 + (256 + y) - 512) else 0) = 0 := by
    refine Finset.sum_eq_zero fun y _ => ?_
    have hz : ∀ j : Fin (2 ^ n), Tables.column (c.toBits n) j (512 + (256 + y) - 512) = (0 : F) :=
      fun j => by unfold Tables.column; rw [dite_eq_right (by omega)]
    simp only [hz, mul_zero, Finset.sum_const_zero, ite_self]
  rw [hlow, hhigh, zero_add, add_zero]
  refine Finset.sum_congr rfl fun y hy => ?_
  rw [Finset.mem_range] at hy
  simp only [show 512 + y - 512 = y by omega, show 512 ≤ 512 + y from by omega, true_and]
  by_cases hc : y < Tables.variantEnd widths
  · rw [ite_eq_left hc, ite_eq_left hc, eqTable_ofFn hn r, columnSums_getElem c _ y hy]
  · rw [ite_eq_right hc, ite_eq_right hc, mul_zero]

/-- Under `Represents`, the executable opening of every committed polynomial is the spec's
opening at the same runtime point: `none` for `bridgeColumns`, for a column from 256 on and for
a point of the wrong length, and otherwise the extension of `CommittedPolynomial.table`. -/
theorem openCommitted_eq {inp : Inputs F} {ctx : EvalContext F} (h : inp.Represents ctx)
    (q : CommittedPolynomial) (u : Array F) :
    openCommitted inp q u =
      specOpening (CommittedPolynomial.table ctx (inp.committed.toBits ctx.logT) q) u := by
  have hT : 2 ^ ctx.logT < USize.size := by have := h.committed_lt; omega
  have hofFn : ∀ {k : ℕ} (hu : u.size = k), ∃ x : Fin k → F, u = Array.ofFn x :=
    fun hu => ⟨fun i => u[i.val], by subst hu; simp⟩
  cases q with
  | column i =>
    simp only [openCommitted, CommittedPolynomial.table, h.logT, Layout.width]
    by_cases hi : i < 256
    · by_cases hs : u.size = ctx.logT
      · obtain ⟨x, rfl⟩ := hofFn hs
        simp only [hi, hs, and_self, ↓reduceIte]
        erw [specOpening_ofFn]
        rw [extension_ofOne, mleBool_column hT]
      · simp only [hi, hs, and_false, ↓reduceIte]
        rw [specOpening_of_size_ne _ _ hs]
    · simp only [hi, false_and, ↓reduceIte, specOpening_none]
  | shouldBranch =>
    simp only [openCommitted, CommittedPolynomial.table, h.logT]
    by_cases hs : u.size = ctx.logT
    · obtain ⟨x, rfl⟩ := hofFn hs
      rw [ite_eq_left hs]
      erw [specOpening_ofFn]
      rw [extension_ofOne, mleBool_column hT]
      rfl
    · rw [ite_eq_right hs, specOpening_of_size_ne _ _ hs]
  | inc =>
    simp only [openCommitted, CommittedPolynomial.table, h.logT]
    by_cases hs : u.size = 6 + ctx.logT
    · obtain ⟨x, rfl⟩ := hofFn hs
      rw [ite_eq_left hs]
      erw [specOpening_ofFn]
      rw [extension_ofTwo, extract_high, extract_low, incValue_eq hT]
    · rw [ite_eq_right hs, specOpening_of_size_ne _ _ hs]
  | posRa0 =>
    simp only [openCommitted, CommittedPolynomial.table, h.logT]
    by_cases hs : u.size = 3 + ctx.logT
    · obtain ⟨x, rfl⟩ := hofFn hs
      rw [ite_eq_left hs]
      erw [specOpening_ofFn]
      rw [extension_ofTwo, extract_high, extract_low]
      exact congrArg some (posValue_eq hT _ 0 _ _)
    · rw [ite_eq_right hs, specOpening_of_size_ne _ _ hs]
  | posRa1 =>
    simp only [openCommitted, CommittedPolynomial.table, h.logT]
    by_cases hs : u.size = 3 + ctx.logT
    · obtain ⟨x, rfl⟩ := hofFn hs
      rw [ite_eq_left hs]
      erw [specOpening_ofFn]
      rw [extension_ofTwo, extract_high, extract_low]
      exact congrArg some (posValue_eq hT _ 1 _ _)
    · rw [ite_eq_right hs, specOpening_of_size_ne _ _ hs]
  | variantBits =>
    simp only [openCommitted, CommittedPolynomial.table, h.logT]
    by_cases hs : u.size = 10 + ctx.logT
    · obtain ⟨x, rfl⟩ := hofFn hs
      rw [ite_eq_left hs]
      erw [specOpening_ofFn]
      rw [extension_ofTwo, extract_high, extract_low]
      exact congrArg some (variantValue_eq hT _ _ _ _ _ (by rw [Widths.variantEnd_eq, h.widths]))
    · rw [ite_eq_right hs, specOpening_of_size_ne _ _ hs]
  | bridgeColumns => rfl

end Openings

end BinaryJoltQed.Exec
