import BinaryJoltQed.Exec.SparseSum
import BinaryJoltQed.Exec.Defs.SparseIo

/-!
# The sparse public RAM values against the dense extensions

The runtime values of `Exec/Defs/SparseIo.lean` equal the spec's extensions `EvalContext.mleAt`
of the dense tables over the $2^n$ RAM words, at any commutative ring of characteristic two:

- `lt_bits_eq_mleAt`: $\mathrm{lt}(u,e)$ at the bits of $e<2^n$ is the extension of $[k<e]$;
  `maskBelow_eq` adds the case $e\ge 2^n$, where the extension is `mleAt_one`;
- `ioMaskEval_eq`: for $\mathrm{maskStart}\le\mathrm{maskEnd}$, `ioMaskEval` is the extension of
  the mask interval;
- `sum_xorWordAt`: the dense sum $\sum_k w_k\,\mathrm{lift}(f_k,p)$ of the word `xorWordAt` reads
  from a list of entries is the sum of the entry terms; it needs only that `lift` sends XOR to
  addition (`lift_xor`), so the entries may share an index;
- `valIoEval_eq`, `inputWordsEval_eq`: with a weight that is $\mathrm{eq}(u,k)$ on every index,
  `valIoEval` and `inputWordsEval` are the extensions of `IoMemory.wordAt` and of the input words.
-/

namespace BinaryJoltQed.Exec

open Protocol Tables

variable {R : Type} [CommRing R] [CharP R 2]

/-! ## Word lifts -/

/-- In characteristic two the word lift sends XOR to addition. -/
theorem lift_xor (a b : UInt64) (p : Fin 6 → R) :
    lift (a ^^^ b).toBitVec p = lift a.toBitVec p + lift b.toBitVec p := by
  unfold lift
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [UInt64.toBitVec_xor, BitVec.getLsbD_xor, ← mul_add]
  congr 1
  cases a.toBitVec.getLsbD i.val <;> cases b.toBitVec.getLsbD i.val <;>
    simp [CharTwo.add_self_eq_zero]

/-! ## Dense sums of sparse words -/

section Words

variable {β : Type}

omit [CommRing R] [CharP R 2] in
theorem xorWordAt_cons (ix : β → Nat) (v : β → UInt64) (e : β) (l : List β) (k : Nat) :
    xorWordAt ix v (e :: l) k =
      if ix e = k then v e ^^^ xorWordAt ix v l k else xorWordAt ix v l k :=
  rfl

/-- The dense sum of the lifted words that `xorWordAt` reads is the sum of the entry terms. -/
theorem sum_xorWordAt {n : Nat} (ix : β → Nat) (v : β → UInt64) (w : Fin (2 ^ n) → R)
    (p : Fin 6 → R) :
    ∀ l : List β, ∑ k : Fin (2 ^ n), w k * lift (xorWordAt ix v l k.val).toBitVec p =
      (l.map (sparseTerm ix w fun e => lift (v e).toBitVec p)).sum
  | [] => by simp [xorWordAt, lift]
  | e :: l => by
    have hk : ∀ k : Fin (2 ^ n), w k * lift (xorWordAt ix v (e :: l) k.val).toBitVec p =
        w k * lift (xorWordAt ix v l k.val).toBitVec p +
          if k.val = ix e then w k * lift (v e).toBitVec p else 0 := by
      intro k
      rw [xorWordAt_cons]
      by_cases hc : ix e = k.val
      · rw [ite_eq_left hc, ite_eq_left hc.symm, lift_xor]
        ring
      · rw [ite_eq_right hc, ite_eq_right (Ne.symm hc), add_zero]
    rw [Finset.sum_congr rfl fun k _ => hk k, Finset.sum_add_distrib, sum_xorWordAt ix v w p l,
      sum_ite_val, List.map_cons, List.sum_cons, add_comm]
    rfl

variable [Inhabited R]

/-- `wordSum` is `acc` plus the entry terms, for a weight that is `W` on every index. -/
theorem wordSum_eq {n : Nat} (w : Nat → R) (W : Fin (2 ^ n) → R)
    (hw : ∀ k : Fin (2 ^ n), w k.val = W k)
    (p : Fin 6 → R) (acc : R) (l : List (UInt64 × Nat)) :
    wordSum n w (liftTables (Array.ofFn p)) acc l =
      acc + (l.map (sparseTerm Prod.snd W fun e => lift e.1.toBitVec p)).sum := by
  rw [← foldl_sparse Prod.snd W (fun e => lift e.1.toBitVec p) l acc]
  unfold wordSum
  refine congrArg (fun f => List.foldl f acc l) (funext fun a => funext fun e => ?_)
  by_cases he : e.2 < 2 ^ n
  · simp only [he, ↓reduceIte, ↓reduceDIte, liftFast_eq, ← hw ⟨e.2, he⟩]
  · simp only [he, ↓reduceIte, ↓reduceDIte]

omit [CharP R 2] in
/-- `valIoEval` is `wordSum` over the entries of all segments. -/
theorem valIoEval_entries (n : Nat) (w : Nat → R) (tab : Array R) (io : IoMemory) :
    valIoEval n w tab io = wordSum n w tab 0 io.entries := by
  unfold valIoEval IoMemory.entries wordSum
  rw [← Array.foldl_toList, List.foldl_flatMap]

/-- **ValIo.** With a weight that is $\mathrm{eq}(u,k)$ on every index, `valIoEval` is the
extension of `IoMemory.wordAt` at $(u,p)$. -/
theorem valIoEval_eq {n : Nat} (u : Fin n → R) (w : Nat → R)
    (hw : ∀ k : Fin (2 ^ n), w k.val = eq u (bits k)) (p : Fin 6 → R) (io : IoMemory) :
    valIoEval n w (liftTables (Array.ofFn p)) io =
      EvalContext.mleAt u fun k => lift (io.wordAt k.val).toBitVec p := by
  rw [valIoEval_entries, wordSum_eq w _ hw, zero_add, EvalContext.mleAt]
  simp only [IoMemory.wordAt]
  rw [sum_xorWordAt]

/-- **RamInitialInput.** With a weight that is $\mathrm{eq}(u,k)$ on every index, `inputWordsEval` is
the extension at $(u,p)$ of the words that `xorWordAt` reads from the (index, word) pairs. -/
theorem inputWordsEval_eq {n : Nat} (u : Fin n → R) (w : Nat → R)
    (hw : ∀ k : Fin (2 ^ n), w k.val = eq u (bits k)) (p : Fin 6 → R)
    (l : Array (UInt64 × UInt64)) :
    inputWordsEval n w (liftTables (Array.ofFn p)) l =
      EvalContext.mleAt u fun k =>
        lift (xorWordAt (fun e => e.1.toNat) Prod.snd l.toList k.val).toBitVec p := by
  rw [EvalContext.mleAt, sum_xorWordAt, ← zero_add (List.sum _),
    ← foldl_sparse (fun e : UInt64 × UInt64 => e.1.toNat) (fun k => eq u (bits k))
      (fun e => lift e.2.toBitVec p) l.toList 0]
  unfold inputWordsEval
  rw [← Array.foldl_toList]
  refine congrArg (fun f => List.foldl f 0 l.toList) (funext fun a => funext fun e => ?_)
  by_cases he : e.1.toNat < 2 ^ n
  · simp only [he, ↓reduceIte, ↓reduceDIte, liftFast_eq, ← hw ⟨e.1.toNat, he⟩]
  · simp only [he, ↓reduceIte, ↓reduceDIte]

end Words

/-! ## The mask -/

section Mask

/-- The extension of the constant one is one. -/
theorem mleAt_one : ∀ {n : Nat} (u : Fin n → R), EvalContext.mleAt u (fun _ => 1) = 1
  | 0, u => by simp [EvalContext.mleAt, eq]
  | n + 1, u => by
    obtain ⟨x, u, rfl⟩ : ∃ x u', u = Fin.cons x u' := ⟨_, _, (Fin.cons_self_tail u).symm⟩
    rw [mleAt_cons]
    simp only [CharTwo.add_self_eq_zero, mul_zero, add_zero]
    exact mleAt_one u

/-- On the bits of $e<2^n$, $\mathrm{lt}(u,e)$ is the extension of the indicator $[k<e]$. -/
theorem lt_bits_eq_mleAt : ∀ {n : Nat} (u : Fin n → R) (e : Nat) (he : e < 2 ^ n),
    lt u (bits (⟨e, he⟩ : Fin (2 ^ n))) =
      EvalContext.mleAt u fun k => if k.val < e then 1 else 0
  | 0, u, e, he => by
    obtain rfl : e = 0 := by simpa using he
    simp [lt, EvalContext.mleAt]
  | n + 1, u, e, he => by
    obtain ⟨x, u, rfl⟩ : ∃ x u', u = Fin.cons x u' := ⟨_, _, (Fin.cons_self_tail u).symm⟩
    have hq : e / 2 < 2 ^ n := by
      rw [pow_succ] at he
      omega
    have hb : (bits (⟨e, he⟩ : Fin (2 ^ (n + 1))) : Fin (n + 1) → R) =
        Fin.cons (if e % 2 = 1 then 1 else 0) (bits (⟨e / 2, hq⟩ : Fin (2 ^ n))) := by
      funext i
      refine Fin.cases ?_ (fun i => ?_) i
      · simp [bits, Nat.testBit_zero]
      · simp [bits, Nat.testBit_div_two]
    rw [hb, lt_cons, lt_bits_eq_mleAt u (e / 2) hq, mleAt_cons]
    have hg : ∀ j : Fin (2 ^ n),
        ((if 2 * j.val < e then 1 else 0) +
          x * ((if 2 * j.val < e then 1 else 0) + (if 2 * j.val + 1 < e then 1 else 0)) : R) =
          (if j.val < e / 2 then 1 else 0) +
            (1 + x) * (if e % 2 = 1 then 1 else 0) * (if j.val = e / 2 then 1 else 0) := by
      intro j
      split_ifs <;> first
        | (exfalso; omega)
        | simp [CharTwo.add_self_eq_zero]
    simp only [hg]
    unfold EvalContext.mleAt
    simp only [mul_add, Finset.sum_add_distrib]
    rw [add_comm]
    congr 1
    simp only [mul_ite, mul_one, mul_zero]
    rw [sum_ite_val, dite_eq_left hq]
    split_ifs <;> ring

/-- `maskBelow` at a spec point is the extension of $[k<e]$, for every `e`. -/
theorem maskBelow_eq {n : Nat} [Inhabited R] (u : Fin n → R) (e : Nat) :
    maskBelow (Array.ofFn u) e = EvalContext.mleAt u fun k => if k.val < e then 1 else 0 := by
  unfold maskBelow
  simp only [Array.size_ofFn, Array.toList_ofFn, Fin.val_cast]
  split
  · rename_i he
    rw [show (List.ofFn fun i : Fin n => if e.testBit i.val then (1 : R) else 0) =
      List.ofFn (bits (⟨e, he⟩ : Fin (2 ^ n))) from rfl, ltFast_eq, lt_bits_eq_mleAt]
  · rename_i he
    refine (mleAt_one u).symm.trans (congrArg (EvalContext.mleAt u) (funext fun k => ?_))
    exact (ite_eq_left (by have := k.isLt; omega)).symm

/-- **IoMask.** For $\mathrm{maskStart}\le\mathrm{maskEnd}$, `ioMaskEval` is the extension of the
indicator of $[\mathrm{maskStart},\mathrm{maskEnd})$. -/
theorem ioMaskEval_eq {n : Nat} [Inhabited R] (u : Fin n → R) (io : IoMemory)
    (h : io.maskStart ≤ io.maskEnd) :
    ioMaskEval (Array.ofFn u) io = EvalContext.mleAt u fun k =>
      if io.maskStart ≤ k.val ∧ k.val < io.maskEnd then 1 else 0 := by
  unfold ioMaskEval
  rw [maskBelow_eq, maskBelow_eq]
  unfold EvalContext.mleAt
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [← mul_add]
  congr 1
  dsimp only
  split_ifs <;> first
    | (exfalso; omega)
    | simp [CharTwo.add_self_eq_zero]

/-- **The protection mask.** `protectionMask` at a spec point is the extension of
`Tables.protectedMask`, the per-interval sum of $[k<e]+[k<s]$ that `EvalContext` gives the
protection weight and the `ramVal` opening in (`RamValEvaluationDerived.value`,
`Tables.protectedRamVal`). -/
theorem protectionMask_eq {n : Nat} [Inhabited R] (u : Fin n → R) (ws : List (Nat × Nat)) :
    protectionMask (Array.ofFn u) ws = EvalContext.mleAt u (Tables.protectedMask ws) := by
  unfold protectionMask Tables.protectedMask
  induction ws with
  | nil => simp [EvalContext.mleAt]
  | cons w ws ih =>
    rw [List.map_cons, List.sum_cons, ih, maskBelow_eq, maskBelow_eq]
    unfold EvalContext.mleAt
    rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun k _ => ?_
    simp only [List.map_cons, List.sum_cons]
    ring

end Mask

end BinaryJoltQed.Exec
