import BinaryJoltQed.Exec.Defs.Kernels
import BinaryJoltQed.Protocol.Catalogue.Semantics

/-!
# The array kernels are the spec's polynomials

Each kernel of `Exec/Defs/Kernels.lean` equals its definition in `Protocol/` at any commutative
ring of characteristic two, for tables whose indices fit in `USize`: `mle_eq_mleAt` (the fold is
`EvalContext.mleAt`), `eqTable_size` and `eqTable_getElem` (entry `k` of the `eq` table is
$\mathrm{eq}(u, k)$), `mleViaEq_eq_mleAt` and `mleBool_eq_mleAt` (the inner product with the
`eq` table and the Boolean-table extension are `mleAt`), `ltFast_eq` and `nextFast_eq` (the
one-pass weights are `lt` and `next`, at any commutative ring) and `liftFast_eq` (the byte-table
lift is `lift`).

The theorems about array loops bound the table length $2^n$ by `USize.size`, so that
`USize.toNat` of every index is its `Nat` value: `mle_eq_mleAt` allows $2^n \le$ `USize.size`,
and the `eq`-table theorems (`eqTable_getElem`, `mleViaEq_eq_mleAt`, `mleBool_eq_mleAt`)
assume $2^n <$ `USize.size`, which the doubling-loop lemma `dblRound_getElem` needs. Each
loop lemma is an induction on the loop's step count. The kernels' docstrings in
`Exec/Defs/Kernels.lean` cite their Rust counterparts.
-/

namespace BinaryJoltQed.Exec

open Protocol

/-! ## Indices and array access -/

section Access

variable {α : Type} [Inhabited α]

theorem toNat_add_of_lt {a b : USize} (h : a.toNat + b.toNat < USize.size) :
    (a + b).toNat = a.toNat + b.toNat := by
  rw [USize.toNat_add]
  exact Nat.mod_eq_of_lt h

theorem toNat_add_one {a : USize} (h : a.toNat + 1 < USize.size) : (a + 1).toNat = a.toNat + 1 := by
  rw [USize.toNat_add, USize.toNat_one]
  exact Nat.mod_eq_of_lt h

theorem toNat_two_mul {a : USize} (h : 2 * a.toNat < USize.size) : (2 * a).toNat = 2 * a.toNat := by
  rw [USize.toNat_mul, USize.toNat_ofNat, Nat.mod_eq_of_lt (a := 2)
    (Nat.lt_of_lt_of_le (by norm_num) USize.le_size)]
  exact Nat.mod_eq_of_lt h

theorem toNat_ofNat_of_lt {n : ℕ} (h : n < USize.size) : (USize.ofNat n).toNat = n :=
  USize.toNat_ofNat_of_lt' h

theorem rd_eq (a : Array α) (i : USize) : rd a i = a[i.toNat]! := by
  unfold rd
  split
  · rename_i h
    simp [Array.uget, getElem!_pos a i.toNat h]
  · rename_i h
    rw [getElem!_neg a i.toNat h]

omit [Inhabited α] in
theorem wr_eq (a : Array α) (i : USize) (v : α) : wr a i v = a.set! i.toNat v := by
  unfold wr
  split
  · rename_i h
    simp [Array.uset_eq_set, Array.setIfInBounds, h]
  · rename_i h
    simp [Array.setIfInBounds, h]

omit [Inhabited α] in
@[simp] theorem size_wr (a : Array α) (i : USize) (v : α) : (wr a i v).size = a.size := by
  simp [wr_eq]

theorem getElem!_set! (a : Array α) (i j : ℕ) (v : α) (hi : i < a.size) :
    (a.set! i v)[j]! = if i = j then v else a[j]! := by
  by_cases h : i = j
  · subst h
    rw [ite_eq_left rfl, Array.getElem!_set!_self a i v hi]
  · rw [ite_eq_right h, Array.getElem!_set!_ne a i j v h]

theorem getElem!_ofFn {n : ℕ} (f : Fin n → α) (k : Fin n) : (Array.ofFn f)[k.val]! = f k := by
  rw [getElem!_pos (Array.ofFn f) k.val (by simp)]
  simp

end Access

/-! ## The fold -/

section Fold

variable {R : Type} [CommRing R] [Inhabited R]

@[simp] theorem size_foldRound (r : R) :
    ∀ (cnt : ℕ) (j : USize) (a : Array R), (foldRound r cnt j a).size = a.size
  | 0, _, _ => rfl
  | cnt + 1, j, a => by
    simp only [foldRound]
    rw [size_foldRound r cnt, size_wr]

/-- One fold round from `j`: entry `k` of the window becomes `a[2k] + r (a[2k] + a[2k+1])`. -/
theorem foldRound_getElem (r : R) :
    ∀ (cnt : ℕ) (j : USize) (a : Array R), 2 * (j.toNat + cnt) ≤ USize.size →
      j.toNat + cnt ≤ a.size → ∀ k,
      (foldRound r cnt j a)[k]! =
        if j.toNat ≤ k ∧ k < j.toNat + cnt then a[2 * k]! + r * (a[2 * k]! + a[2 * k + 1]!)
        else a[k]!
  | 0, j, a, _, _, k => by
    simp only [foldRound]
    rw [ite_eq_right (by omega)]
  | cnt + 1, j, a, hu, ha, k => by
    simp only [foldRound]
    have h2 : (2 * j).toNat = 2 * j.toNat := toNat_two_mul (by omega)
    have h21 : (2 * j + 1).toNat = 2 * j.toNat + 1 := by
      rw [toNat_add_one (by omega), h2]
    have h1 : (j + 1).toNat = j.toNat + 1 := toNat_add_one (by omega)
    rw [foldRound_getElem r cnt (j + 1) _ (by omega) (by rw [size_wr]; omega) k, h1]
    simp only [rd_eq, wr_eq, h2, h21]
    have hj : j.toNat < a.size := by omega
    simp only [getElem!_set! a _ _ _ hj]
    by_cases hk : j.toNat + 1 ≤ k ∧ k < j.toNat + 1 + cnt
    · rw [ite_eq_left hk, ite_eq_left (show j.toNat ≤ k ∧ k < j.toNat + (cnt + 1) by omega),
        ite_eq_right (show ¬j.toNat = 2 * k by omega), ite_eq_right (show ¬j.toNat = 2 * k + 1 by omega)]
    · rw [ite_eq_right hk]
      by_cases hkj : j.toNat = k
      · subst hkj
        rw [ite_eq_left rfl, ite_eq_left (by omega)]
      · rw [ite_eq_right hkj, ite_eq_right (by omega)]

omit [Inhabited R] in
/-- Binding the low variable: the extension at `cons x u` is the extension at `u` of the table
`j ↦ f[2j] + x (f[2j] + f[2j+1])`. -/
theorem mleAt_cons [CharP R 2] {n : ℕ} (x : R) (u : Fin n → R) (f : Fin (2 ^ (n + 1)) → R) :
    EvalContext.mleAt (Fin.cons x u : Fin (n + 1) → R) f =
      EvalContext.mleAt u fun j =>
        f ⟨2 * j.val, by have := j.isLt; rw [pow_succ]; omega⟩ +
          x * (f ⟨2 * j.val, by have := j.isLt; rw [pow_succ]; omega⟩ +
            f ⟨2 * j.val + 1, by have := j.isLt; rw [pow_succ]; omega⟩) := by
  unfold EvalContext.mleAt
  let e : Fin (2 ^ n) × Fin 2 ≃ Fin (2 ^ (n + 1)) :=
    finProdFinEquiv.trans (finCongr (pow_succ 2 n).symm)
  have he : ∀ p : Fin (2 ^ n) × Fin 2, (e p).val = p.2.val + 2 * p.1.val := fun p => by
    simp [e, finProdFinEquiv_apply_val]
  rw [← e.sum_comp, Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [Fin.sum_univ_two]
  have hb : ∀ b : Fin 2, (bits (e (j, b)) : Fin (n + 1) → R) =
      Fin.cons (if b.val = 1 then 1 else 0) (bits j) := by
    intro b
    funext i
    refine Fin.cases ?_ (fun i => ?_) i
    · simp only [bits, he, Fin.cons_zero]
      by_cases h : b.val = 1
      · simp [h]
      · have hb0 : b.val = 0 := by have := b.isLt; omega
        simp [hb0]
    · simp only [bits, he, Fin.cons_succ, Fin.val_succ, Nat.testBit_succ]
      have : (b.val + 2 * j.val) / 2 = j.val := by have := b.isLt; omega
      rw [this]
  rw [hb, hb, eq_cons, eq_cons]
  have e0 : e (j, 0) = ⟨2 * j.val, by have := j.isLt; rw [pow_succ]; omega⟩ :=
    Fin.ext (by rw [he]; simp)
  have e1 : e (j, 1) = ⟨2 * j.val + 1, by have := j.isLt; rw [pow_succ]; omega⟩ :=
    Fin.ext (by rw [he]; simp; omega)
  rw [e0, e1]
  have h11 : (1 : R) + 1 = 0 := CharTwo.add_self_eq_zero 1
  simp only [Fin.val_zero, Fin.val_one, ite_eq_right zero_ne_one, ↓reduceIte, add_zero]
  linear_combination (eq u (bits j) * f ⟨2 * j.val + 1, by
      have := j.isLt; rw [pow_succ]; omega⟩) * h11

/-- Rounds `i, …, i + m - 1` of the fold of a table of length $2^m$ compute its extension at
the coordinates `u[i], …, u[i + m - 1]`. -/
theorem foldAll_getElem_zero [CharP R 2] (u : Array R) :
    ∀ (m : ℕ) (i : USize) (a : Array R) (v : Fin m → R) (f : Fin (2 ^ m) → R),
      i.toNat + m < USize.size → 2 ^ m ≤ USize.size → 2 ^ m ≤ a.size →
      (∀ t : Fin m, u[i.toNat + t.val]! = v t) →
      (∀ k (hk : k < 2 ^ m), a[k]! = f ⟨k, hk⟩) →
      (foldAll u m i (2 ^ m) a)[0]! = EvalContext.mleAt v f
  | 0, i, a, v, f, _, _, _, _, hf => by
    simp only [foldAll]
    rw [hf 0 (by simp)]
    simp [EvalContext.mleAt, eq]
  | m + 1, i, a, v, f, hi, hu, ha, hv, hf => by
    simp only [foldAll]
    have hhalf : 2 ^ (m + 1) / 2 = 2 ^ m := by rw [pow_succ]; omega
    rw [hhalf]
    have hm : 2 ^ m * 2 = 2 ^ (m + 1) := (pow_succ 2 m).symm
    have hrd : rd u i = v 0 := by rw [rd_eq, ← hv 0]; rfl
    rw [hrd]
    have h1 : (i + 1).toNat = i.toNat + 1 := toNat_add_one (by omega)
    conv_rhs => rw [← Fin.cons_self_tail v, mleAt_cons]
    refine foldAll_getElem_zero u m (i + 1) _ (Fin.tail v) _ (by omega) ?_ ?_ ?_ ?_
    · have : 2 ^ m ≤ 2 ^ (m + 1) := Nat.pow_le_pow_right (by norm_num) (by omega)
      omega
    · rw [size_foldRound]
      have : 2 ^ m ≤ 2 ^ (m + 1) := Nat.pow_le_pow_right (by norm_num) (by omega)
      omega
    · intro t
      rw [h1, show i.toNat + 1 + t.val = i.toNat + (t.succ : Fin (m + 1)).val by
        simp; omega, hv]
      rfl
    · intro k hk
      rw [foldRound_getElem (v 0) (2 ^ m) 0 a (by simp; omega) (by simp; omega) k]
      simp only [USize.toNat_zero, zero_add, Nat.zero_le, true_and, ite_eq_left hk]
      rw [hf (2 * k) (by omega), hf (2 * k + 1) (by omega)]

/-- The fold computes the spec's multilinear extension, for tables of at most `USize.size`
entries. -/
theorem mle_eq_mleAt [CharP R 2] {n : ℕ} (hn : 2 ^ n ≤ USize.size) (u : Fin n → R)
    (f : Fin (2 ^ n) → R) : mle (Array.ofFn u) (Array.ofFn f) = EvalContext.mleAt u f := by
  unfold mle
  rw [rd_eq, Array.size_ofFn, Array.size_ofFn, USize.toNat_zero]
  have : n < 2 ^ n := Nat.lt_two_pow_self
  refine foldAll_getElem_zero _ n 0 _ u f (by simp; omega) (by omega) (by simp) ?_ ?_
  · intro t
    simp
  · intro k hk
    exact getElem!_ofFn f ⟨k, hk⟩

end Fold

/-! ## Doubling -/

section Double

variable {R : Type} [CommRing R] [Inhabited R]

omit [CommRing R] in
@[simp] theorem size_dblRound (lo : R → R → R) (hi : R → R) (step : USize) :
    ∀ (cnt : ℕ) (k : USize) (t : Array R), (dblRound lo hi step cnt k t).size = t.size
  | 0, _, _ => rfl
  | cnt + 1, k, t => by
    simp only [dblRound]
    rw [size_dblRound lo hi step cnt, size_wr, size_wr]

omit [CommRing R] in
/-- One doubling round from `k`: entry `j` of the window becomes `lo t[j] (hi t[j])` and entry
`j + step` becomes `hi t[j]`. -/
theorem dblRound_getElem (lo : R → R → R) (hi : R → R) (step : USize) :
    ∀ (cnt : ℕ) (k : USize) (t : Array R), k.toNat + cnt ≤ step.toNat →
      k.toNat + step.toNat + cnt ≤ t.size → t.size < USize.size → ∀ j,
      (dblRound lo hi step cnt k t)[j]! =
        if k.toNat ≤ j ∧ j < k.toNat + cnt then lo t[j]! (hi t[j]!)
        else if k.toNat + step.toNat ≤ j ∧ j < k.toNat + step.toNat + cnt then
          hi t[j - step.toNat]!
        else t[j]!
  | 0, k, t, _, _, _, j => by
    simp only [dblRound]
    rw [ite_eq_right (by omega), ite_eq_right (by omega)]
  | cnt + 1, k, t, hs, ht, hU, j => by
    simp only [dblRound]
    have h1 : (k + 1).toNat = k.toNat + 1 := toNat_add_one (by omega)
    have hks : (k + step).toNat = k.toNat + step.toNat := toNat_add_of_lt (by omega)
    rw [dblRound_getElem lo hi step cnt (k + 1) _ (by omega) (by simp only [size_wr]; omega)
      (by simp only [size_wr]; omega) j, h1]
    simp only [rd_eq, wr_eq, hks]
    have hk : k.toNat < (t.set! (k.toNat + step.toNat) (hi t[k.toNat]!)).size := by simp; omega
    have hks' : k.toNat + step.toNat < t.size := by omega
    have ht' : ∀ i, ((t.set! (k.toNat + step.toNat) (hi t[k.toNat]!)).set! k.toNat
        (lo t[k.toNat]! (hi t[k.toNat]!)))[i]! = if k.toNat = i then lo t[k.toNat]! (hi t[k.toNat]!)
          else if k.toNat + step.toNat = i then hi t[k.toNat]! else t[i]! := by
      intro i
      rw [getElem!_set! _ _ _ _ hk, getElem!_set! _ _ _ _ hks']
    by_cases low : k.toNat = j
    · subst j
      rw [ite_eq_right (by omega), ite_eq_right (by omega), ht', ite_eq_left rfl,
        ite_eq_left (by omega)]
    by_cases high : k.toNat + step.toNat = j
    · subst j
      rw [ite_eq_right (by omega), ite_eq_right (by omega), ht', ite_eq_right low,
        ite_eq_left rfl, ite_eq_right (by omega), ite_eq_left (by omega), Nat.add_sub_cancel]
    have left : (k.toNat + 1 ≤ j ∧ j < k.toNat + 1 + cnt) ↔
        (k.toNat ≤ j ∧ j < k.toNat + (cnt + 1)) := by omega
    have right : (k.toNat + 1 + step.toNat ≤ j ∧ j < k.toNat + 1 + step.toNat + cnt) ↔
        (k.toNat + step.toNat ≤ j ∧ j < k.toNat + step.toNat + (cnt + 1)) := by omega
    simp only [left, right, ht' j, ite_eq_right low, ite_eq_right high]
    split
    · rfl
    split
    · rw [ht', ite_eq_right (by omega), ite_eq_right (by omega)]
    · rfl

end Double

/-! ## The `eq` table -/

section EqTable

variable {R : Type} [CommRing R] [Inhabited R]

/-- The `eq` weight of the low `i` coordinates of `u` at the bits of `k`. -/
def eqPrefix (u : Array R) (i k : ℕ) : R :=
  ∏ l ∈ Finset.range i, (1 + u[l]! + if k.testBit l then 1 else 0)

theorem eqPrefix_succ (u : Array R) (i k : ℕ) :
    eqPrefix u (i + 1) k = eqPrefix u i k * (1 + u[i]! + if k.testBit i then 1 else 0) :=
  Finset.prod_range_succ _ _

theorem eqPrefix_low (u : Array R) (i k : ℕ) (hk : k < 2 ^ i) :
    eqPrefix u (i + 1) k = eqPrefix u i k * (1 + u[i]!) := by
  rw [eqPrefix_succ, Nat.testBit_lt_two_pow hk]
  simp

theorem eqPrefix_shift (u : Array R) (i k : ℕ) : eqPrefix u i (k + 2 ^ i) = eqPrefix u i k := by
  unfold eqPrefix
  refine Finset.prod_congr rfl fun l hl => ?_
  rw [add_comm k, Nat.testBit_two_pow_add_gt (Finset.mem_range.mp hl)]

theorem eqPrefix_high [CharP R 2] (u : Array R) (i k : ℕ) (hk : k < 2 ^ i) :
    eqPrefix u (i + 1) (k + 2 ^ i) = eqPrefix u i k * u[i]! := by
  rw [eqPrefix_succ, eqPrefix_shift, add_comm k, Nat.testBit_two_pow_add_eq,
    Nat.testBit_lt_two_pow hk]
  simp only [Bool.not_false, ↓reduceIte]
  have h11 : (1 : R) + 1 = 0 := CharTwo.add_self_eq_zero 1
  linear_combination eqPrefix u i k * h11

omit [CommRing R] in
@[simp] theorem size_eqAll [Add R] [Mul R] (u : Array R) :
    ∀ (r : ℕ) (i : USize) (len : ℕ) (t : Array R), (eqAll u r i len t).size = t.size
  | 0, _, _, _ => rfl
  | r + 1, i, len, t => by
    simp only [eqAll]
    rw [size_eqAll u r, size_dblRound]

/-- Doubling rounds `i, …, N - 1` turn the `eq` weights of the low `i` coordinates on the first
`2^i` entries into those of all `N` coordinates on all `2^N` entries. -/
theorem eqAll_getElem [CharP R 2] (u : Array R) (N : ℕ) (hN : 2 ^ N < USize.size) :
    ∀ (r : ℕ) (i : USize) (t : Array R), i.toNat + r = N → t.size = 2 ^ N →
      (∀ k < 2 ^ i.toNat, t[k]! = eqPrefix u i.toNat k) →
      ∀ k < 2 ^ N, (eqAll u r i (2 ^ i.toNat) t)[k]! = eqPrefix u N k
  | 0, i, t, hr, _, ht, k, hk => by
    simp only [eqAll]
    have : i.toNat = N := by omega
    rw [this] at ht
    exact ht k hk
  | r + 1, i, t, hr, hs, ht, k, hk => by
    simp only [eqAll]
    have hNlt : N < 2 ^ N := Nat.lt_two_pow_self
    have h1 : (i + 1).toNat = i.toNat + 1 := toNat_add_one (by omega)
    have hpow : 2 ^ (i.toNat + 1) = 2 ^ i.toNat * 2 := pow_succ 2 i.toNat
    have hle : 2 ^ (i.toNat + 1) ≤ 2 ^ N := Nat.pow_le_pow_right (by norm_num) (by omega)
    have hlen : (2 ^ i.toNat).toUSize.toNat = 2 ^ i.toNat := by
      rw [Nat.toUSize_eq]
      exact toNat_ofNat_of_lt (by omega)
    rw [show 2 * 2 ^ i.toNat = 2 ^ (i + 1).toNat by rw [h1, hpow]; ring]
    refine eqAll_getElem u N hN r (i + 1) _ (by omega) (by rw [size_dblRound]; exact hs) ?_ k hk
    intro j hj
    rw [h1] at hj ⊢
    rw [dblRound_getElem _ _ _ _ 0 t (by simp [hlen]) (by simp [hlen]; omega) (by omega) j]
    simp only [USize.toNat_zero, zero_add, hlen, rd_eq]
    by_cases hlo : j < 2 ^ i.toNat
    · rw [ite_eq_left ⟨Nat.zero_le _, hlo⟩, ht j hlo, eqPrefix_low u _ _ hlo]
      ring
    · rw [ite_eq_right (by omega), ite_eq_left ⟨by omega, by omega⟩]
      obtain ⟨k', rfl⟩ : ∃ k', j = k' + 2 ^ i.toNat := ⟨j - 2 ^ i.toNat, by omega⟩
      rw [Nat.add_sub_cancel, ht k' (by omega), eqPrefix_high u _ _ (by omega)]

theorem eqPrefix_ofFn {n : ℕ} (u : Fin n → R) (k : Fin (2 ^ n)) :
    eqPrefix (Array.ofFn u) n k.val = eq u (bits k) := by
  unfold eqPrefix eq bits
  rw [← Fin.prod_univ_eq_prod_range]
  refine Finset.prod_congr rfl fun l _ => ?_
  rw [getElem!_ofFn u l]

/-- The `eq` table has `2^n` entries. -/
theorem eqTable_size {n : ℕ} (u : Fin n → R) : (eqTable (Array.ofFn u)).size = 2 ^ n := by
  simp [eqTable]

/-- Entry `k` of the `eq` table is $\mathrm{eq}(u,k)$, for tables indexed below `USize.size`. -/
theorem eqTable_getElem [CharP R 2] {n : ℕ} (hn : 2 ^ n < USize.size) (u : Fin n → R)
    (k : Fin (2 ^ n)) : (eqTable (Array.ofFn u))[k.val]! = eq u (bits k) := by
  rw [← eqPrefix_ofFn]
  have h := eqAll_getElem (Array.ofFn u) n hn n 0
    ((Array.replicate (2 ^ n) (0 : R)).set! 0 1) (by simp) (by simp) ?_ k.val k.isLt
  · simpa [eqTable] using h
  · intro j hj
    simp only [USize.toNat_zero, pow_zero, Nat.lt_one_iff] at hj
    subst hj
    rw [getElem!_set! _ _ _ _ (by simp)]
    simp [eqPrefix]

end EqTable

/-! ## Inner products with the `eq` table -/

section Dot

variable {R : Type} [CommRing R] [Inhabited R]

theorem dotFrom_eq (e f : Array R) :
    ∀ (cnt : ℕ) (k : USize) (acc : R), k.toNat + cnt < USize.size →
      dotFrom e f cnt k acc = acc + ∑ j ∈ Finset.range cnt, e[k.toNat + j]! * f[k.toNat + j]!
  | 0, _, acc, _ => by simp [dotFrom]
  | cnt + 1, k, acc, h => by
    simp only [dotFrom]
    have h1 : (k + 1).toNat = k.toNat + 1 := toNat_add_one (by omega)
    rw [dotFrom_eq e f cnt (k + 1) _ (by omega), h1, Finset.sum_range_succ', rd_eq, rd_eq]
    simp only [Nat.add_zero, show ∀ j, k.toNat + 1 + j = k.toNat + (j + 1) from fun j => by omega]
    rw [add_assoc, add_comm (e[k.toNat]! * f[k.toNat]!)]

/-- The inner product with the `eq` table computes the spec's multilinear extension. -/
theorem mleViaEq_eq_mleAt [CharP R 2] {n : ℕ} (hn : 2 ^ n < USize.size) (u : Fin n → R)
    (f : Fin (2 ^ n) → R) :
    mleViaEq (Array.ofFn u) (Array.ofFn f) = EvalContext.mleAt u f := by
  unfold mleViaEq EvalContext.mleAt
  rw [dotFrom_eq _ _ _ _ _ (by simpa using hn), Array.size_ofFn, zero_add, USize.toNat_zero,
    ← Fin.sum_univ_eq_sum_range]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [zero_add, eqTable_getElem hn u k, getElem!_ofFn f k]

theorem boolFrom_eq (e : Array R) (f : ℕ → Bool) :
    ∀ (cnt : ℕ) (k : USize) (acc : R), k.toNat + cnt < USize.size →
      boolFrom e f cnt k acc =
        acc + ∑ j ∈ Finset.range cnt, if f (k.toNat + j) then e[k.toNat + j]! else 0
  | 0, _, acc, _ => by simp [boolFrom]
  | cnt + 1, k, acc, h => by
    simp only [boolFrom]
    have h1 : (k + 1).toNat = k.toNat + 1 := toNat_add_one (by omega)
    have hstep : (if f k.toNat then acc + rd e k else acc) =
        acc + (if f k.toNat then e[k.toNat]! else 0) := by
      rw [rd_eq]
      split <;> simp
    rw [hstep, boolFrom_eq e f cnt (k + 1) _ (by omega), h1, Finset.sum_range_succ']
    simp only [Nat.add_zero, show ∀ j, k.toNat + 1 + j = k.toNat + (j + 1) from fun j => by omega]
    ring

/-- `mleBool` on the `eq` table of `u` is the extension of the 0/1 table at `u`. -/
theorem mleBool_eq_mleAt [CharP R 2] {n : ℕ} (hn : 2 ^ n < USize.size) (u : Fin n → R)
    (f : Fin (2 ^ n) → Bool) :
    mleBool (eqTable (Array.ofFn u)) (fun k => if h : k < 2 ^ n then f ⟨k, h⟩ else false) =
      EvalContext.mleAt u (fun k => Tables.ofBool (f k)) := by
  unfold mleBool EvalContext.mleAt
  rw [boolFrom_eq _ _ _ _ _ (by rw [eqTable_size]; simpa using hn), eqTable_size, zero_add,
    USize.toNat_zero, ← Fin.sum_univ_eq_sum_range]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [zero_add, dite_eq_left k.isLt, eqTable_getElem hn u k]
  cases h : f k <;> simp [Tables.ofBool, h]

end Dot

/-! ## `lt` and `next` in one pass -/

section Points

variable {R : Type} [CommRing R]

theorem ltEqFast_eq : ∀ {t : ℕ} (x y : Fin t → R),
    ltEqFast (List.ofFn x) (List.ofFn y) = (lt x y, eq x y)
  | 0, x, y => by simp [ltEqFast, lt, eq]
  | t + 1, x, y => by
    rw [List.ofFn_succ, List.ofFn_succ]
    simp only [ltEqFast]
    rw [ltEqFast_eq (fun i => x i.succ) (fun i => y i.succ)]
    conv_rhs => rw [← Fin.cons_self_tail x, ← Fin.cons_self_tail y, lt_cons, eq_cons]
    rfl

/-- `ltFast` is the spec's `lt`. -/
theorem ltFast_eq {t : ℕ} (x y : Fin t → R) : ltFast (List.ofFn x) (List.ofFn y) = lt x y := by
  rw [ltFast, ltEqFast_eq]

theorem nextEqFast_eq : ∀ {t : ℕ} (x y : Fin t → R),
    nextEqFast (List.ofFn x) (List.ofFn y) = (next x y, eq x y)
  | 0, x, y => by simp [nextEqFast, next, eq]
  | t + 1, x, y => by
    rw [List.ofFn_succ, List.ofFn_succ]
    simp only [nextEqFast]
    rw [nextEqFast_eq (fun i => x i.succ) (fun i => y i.succ)]
    conv_rhs => rw [← Fin.cons_self_tail x, ← Fin.cons_self_tail y, next_cons, eq_cons]
    rfl

/-- `nextFast` is the spec's `next`. -/
theorem nextFast_eq {t : ℕ} (x y : Fin t → R) :
    nextFast (List.ofFn x) (List.ofFn y) = next x y := by
  rw [nextFast, nextEqFast_eq]

end Points

/-! ## The word lift through byte tables -/

section Lift

variable {R : Type} [CommRing R] [Inhabited R]

/-- The sum of `e[8m + l]` over the set bits `l < i` of `k`. -/
def bytePrefix (e : Array R) (m i k : ℕ) : R :=
  ∑ l ∈ Finset.range i, if k.testBit l then e[8 * m + l]! else 0

theorem bytePrefix_succ (e : Array R) (m i k : ℕ) :
    bytePrefix e m (i + 1) k =
      bytePrefix e m i k + if k.testBit i then e[8 * m + i]! else 0 :=
  Finset.sum_range_succ _ _

theorem bytePrefix_shift (e : Array R) (m i k : ℕ) :
    bytePrefix e m i (k + 2 ^ i) = bytePrefix e m i k := by
  unfold bytePrefix
  refine Finset.sum_congr rfl fun l hl => ?_
  rw [add_comm k, Nat.testBit_two_pow_add_gt (Finset.mem_range.mp hl)]

omit [CommRing R] in
@[simp] theorem size_sumAll [Add R] [Mul R] (e : Array R) (m : USize) :
    ∀ (r : ℕ) (i : USize) (len : ℕ) (t : Array R), (sumAll e m r i len t).size = t.size
  | 0, _, _, _ => rfl
  | r + 1, i, len, t => by
    simp only [sumAll]
    rw [size_sumAll e m r, size_dblRound]

/-- Doubling rounds `i, …, 7` of the byte table of byte `m`. -/
theorem sumAll_getElem (e : Array R) (m : USize) (hm : m.toNat < 8) :
    ∀ (r : ℕ) (i : USize) (t : Array R), i.toNat + r = 8 → t.size = 256 →
      (∀ k < 2 ^ i.toNat, t[k]! = bytePrefix e m.toNat i.toNat k) →
      ∀ k < 256, (sumAll e m r i (2 ^ i.toNat) t)[k]! = bytePrefix e m.toNat 8 k
  | 0, i, t, hr, _, ht, k, hk => by
    simp only [sumAll]
    have : i.toNat = 8 := by omega
    rw [this] at ht
    exact ht k (by simpa using hk)
  | r + 1, i, t, hr, hs, ht, k, hk => by
    simp only [sumAll]
    have hU : 2 ^ 32 ≤ USize.size := USize.le_size
    have h1 : (i + 1).toNat = i.toNat + 1 := toNat_add_one (by omega)
    have hpow : 2 ^ (i.toNat + 1) = 2 ^ i.toNat * 2 := pow_succ 2 i.toNat
    have hle : 2 ^ (i.toNat + 1) ≤ 2 ^ 8 := Nat.pow_le_pow_right (by norm_num) (by omega)
    have hlen : (2 ^ i.toNat).toUSize.toNat = 2 ^ i.toNat := by
      rw [Nat.toUSize_eq]
      exact toNat_ofNat_of_lt (by omega)
    have h8 : (8 * m + i).toNat = 8 * m.toNat + i.toNat := by
      have h8m : (8 * m).toNat = 8 * m.toNat := by
        rw [USize.toNat_mul, USize.toNat_ofNat,
          Nat.mod_eq_of_lt (a := 8) (Nat.lt_of_lt_of_le (by norm_num) USize.le_size)]
        exact Nat.mod_eq_of_lt (Nat.lt_of_lt_of_le (by omega : 8 * m.toNat < 2 ^ 32) USize.le_size)
      rw [toNat_add_of_lt (by rw [h8m]; omega), h8m]
    rw [show 2 * 2 ^ i.toNat = 2 ^ (i + 1).toNat by rw [h1, hpow]; ring]
    refine sumAll_getElem e m hm r (i + 1) _ (by omega) (by rw [size_dblRound]; exact hs) ?_ k hk
    intro j hj
    rw [h1] at hj ⊢
    rw [dblRound_getElem _ _ _ _ 0 t (by simp [hlen]) (by simp [hlen]; omega) (by omega) j]
    simp only [USize.toNat_zero, zero_add, hlen, rd_eq, h8]
    by_cases hlo : j < 2 ^ i.toNat
    · rw [ite_eq_left ⟨Nat.zero_le _, hlo⟩, ht j hlo, bytePrefix_succ, Nat.testBit_lt_two_pow hlo]
      simp
    · rw [ite_eq_right (by omega), ite_eq_left ⟨by omega, by omega⟩]
      obtain ⟨k', rfl⟩ : ∃ k', j = k' + 2 ^ i.toNat := ⟨j - 2 ^ i.toNat, by omega⟩
      rw [Nat.add_sub_cancel, ht k' (by omega), bytePrefix_succ, bytePrefix_shift, add_comm k',
        Nat.testBit_two_pow_add_eq, Nat.testBit_lt_two_pow (by omega)]
      simp

theorem byteTable_getElem (e : Array R) (m : USize) (hm : m.toNat < 8) (v : ℕ) (hv : v < 256) :
    (byteTable e m)[v]! = bytePrefix e m.toNat 8 v := by
  have h := sumAll_getElem e m hm 8 0 (Array.replicate 256 0) (by simp) (by simp) ?_ v hv
  · simpa [byteTable] using h
  · intro j hj
    simp only [USize.toNat_zero, pow_zero, Nat.lt_one_iff] at hj
    subst hj
    simp [bytePrefix]

theorem liftTables_getElem (p : Array R) (m v : ℕ) (hm : m < 8) (hv : v < 256) :
    (liftTables p)[256 * m + v]! = (byteTable (eqTable p) m.toUSize)[v]! := by
  unfold liftTables
  rw [getElem!_ofFn _ ⟨256 * m + v, by omega⟩]
  simp only [show (256 * m + v) / 256 = m by omega, show (256 * m + v) % 256 = v by omega]
  rw [getElem!_pos _ m (by simp; omega)]
  simp

omit [Inhabited R] in
theorem foldl_range'_add (g : ℕ → R) :
    ∀ n s init, (List.range' s n).foldl (fun acc m => acc + g m) init =
      init + ∑ m ∈ Finset.range n, g (s + m)
  | 0, _, _ => by simp
  | n + 1, s, init => by
    rw [List.range'_succ, List.foldl_cons, foldl_range'_add g n (s + 1), Finset.sum_range_succ',
      add_zero, add_assoc, add_comm (g s)]
    simp only [Nat.add_assoc, Nat.add_comm 1]

/-- `liftFast` adds the eight byte lookups. -/
theorem liftFast_eq_sum (tables : Array R) (U : UInt64) :
    liftFast tables U =
      ∑ m ∈ Finset.range 8, tables[256 * m + ((U >>> (8 * m).toUInt64) &&& 0xFF).toNat]! := by
  rw [liftFast, foldl_range'_add, Finset.sum_range_succ' _ 7, add_comm]
  congr 1
  simp

/-- Bit `l < 8` of byte `m` of a word is bit `8 m + l` of the word. -/
theorem testBit_byte (U : UInt64) (m l : ℕ) (hm : m < 8) (hl : l < 8) :
    ((U >>> (8 * m).toUInt64) &&& 0xFF).toNat.testBit l = U.toNat.testBit (8 * m + l) := by
  rw [UInt64.toNat_and, UInt64.toNat_shiftRight, Nat.testBit_and, Nat.testBit_shiftRight]
  have h8 : (8 * m).toUInt64.toNat % 64 = 8 * m := by
    rw [Nat.toUInt64_eq, UInt64.toNat_ofNat']
    omega
  have hff : (0xFF : UInt64).toNat = 2 ^ 8 - 1 := rfl
  rw [h8, hff, Nat.testBit_two_pow_sub_one]
  simp [hl]

theorem byte_lt (U : UInt64) (m : ℕ) : ((U >>> (8 * m).toUInt64) &&& 0xFF).toNat < 256 := by
  rw [UInt64.toNat_and]
  exact Nat.lt_of_le_of_lt Nat.and_le_right (by decide)

/-- `liftFast` is the spec's `lift`. -/
theorem liftFast_eq [CharP R 2] (p : Fin 6 → R) (U : UInt64) :
    liftFast (liftTables (Array.ofFn p)) U = lift U.toBitVec p := by
  have hU : 2 ^ 32 ≤ USize.size := USize.le_size
  have h64 : 2 ^ 6 < USize.size := by omega
  rw [liftFast_eq_sum]
  unfold lift
  have hterm : ∀ m < 8,
      (liftTables (Array.ofFn p))[256 * m + ((U >>> (8 * m).toUInt64) &&& 0xFF).toNat]! =
        ∑ l ∈ Finset.range 8, if U.toNat.testBit (8 * m + l) then
          (eqTable (Array.ofFn p))[8 * m + l]! else 0 := by
    intro m hm
    have hmU : (m.toUSize).toNat = m := by
      rw [Nat.toUSize_eq]
      exact toNat_ofNat_of_lt (by omega)
    rw [liftTables_getElem _ _ _ hm (byte_lt U m),
      byteTable_getElem _ _ (by rw [hmU]; exact hm) _ (byte_lt U m), hmU]
    unfold bytePrefix
    refine Finset.sum_congr rfl fun l hl => ?_
    rw [testBit_byte U m l hm (Finset.mem_range.mp hl)]
  rw [Finset.sum_congr rfl fun m hm => hterm m (Finset.mem_range.mp hm)]
  let e : Fin 8 × Fin 8 ≃ Fin (2 ^ 6) := finProdFinEquiv.trans (finCongr (by norm_num))
  have he : ∀ q : Fin 8 × Fin 8, (e q).val = q.2.val + 8 * q.1.val := fun _ => rfl
  rw [← e.sum_comp, Fintype.sum_prod_type, ← Fin.sum_univ_eq_sum_range]
  refine Finset.sum_congr rfl fun m _ => ?_
  rw [← Fin.sum_univ_eq_sum_range]
  refine Finset.sum_congr rfl fun l _ => ?_
  have hm := m.isLt
  have hl := l.isLt
  have hel : e (m, l) = ⟨8 * m.val + l.val, by omega⟩ := Fin.ext (by rw [he]; show l.val + 8 * m.val = 8 * m.val + l.val; omega)
  have hk : (eqTable (Array.ofFn p))[8 * m.val + l.val]! =
      eq p (bits (⟨8 * m.val + l.val, by omega⟩ : Fin (2 ^ 6))) :=
    eqTable_getElem h64 p ⟨8 * m.val + l.val, by omega⟩
  rw [hel, hk]
  change _ = _ * if U.toNat.testBit (8 * m.val + l.val) then 1 else 0
  split_ifs <;> simp

end Lift

end BinaryJoltQed.Exec
