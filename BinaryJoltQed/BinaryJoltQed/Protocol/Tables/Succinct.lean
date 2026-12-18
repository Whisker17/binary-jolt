module

public import BinaryJoltQed.Protocol.Tables.OneHotMirror

/-!
# Succinct polynomials

The public multilinear weights and the scalar chunk evaluation,
as computable functions over any commutative ring `R`. Points are `Fin n → R` with coordinate 0
the low bit, the order of every function in `crates/binary-jolt-verifier/src/points.rs`.
We write `1 + x` for `1 - x`; in characteristic two they agree.

ArkLib's `MvPolynomial.eqTilde` and `OneHotMirror.target` are noncomputable. This file defines
computable twins and proves them equal to those (`eq_eq_eqTilde`,
`mirrorTarget_eq_eval_target`). It also proves the closed forms of `lt`, `next` and `lift` on
Boolean inputs (`lt_bits`, `next_bits`, `lift_bits`).

The proofs peel the low coordinate: on `Fin (n + 1)`, `eq`, `lt` and `next` are the low
factor combined with the same function of the remaining coordinates (`eq_cons`, `lt_cons`,
`next_cons`), and `bits` splits the same way into the low bit and the bits of `a / 2`.
-/

@[expose] public section

open scoped BigOperators

namespace BinaryJoltQed.Protocol

section Definitions

variable {R : Type*} [CommRing R]

/-- The equality weight $\mathrm{eq}(x,y)=\prod_i(1+x_i+y_i)$, with the empty
product equal to one. In characteristic two it is ArkLib's `MvPolynomial.eqTilde`
(`eq_eq_eqTilde`). Rust: `points::eq`. -/
def eq {n : ℕ} (x y : Fin n → R) : R := ∏ i, (1 + x i + y i)

/-- The low-first Boolean vector of `a`, cast into `R`: coordinate `i` is bit `i` of `a`.
This is how an integer index stands for its fixed-width Boolean vector. -/
def bits {n : ℕ} (a : Fin (2 ^ n)) : Fin n → R :=
  fun i => if a.val.testBit i.val then 1 else 0

/-- The weight $\mathrm{lt}(x,y)=\sum_{i<t}(1+x_i)y_i\prod_{i<\ell<t}(1+x_\ell+y_\ell)$. On Boolean
inputs it is $[x<y]$ (`lt_bits`). Rust: `points::lt`. -/
def lt {t : ℕ} (x y : Fin t → R) : R :=
  ∑ i, (1 + x i) * y i * ∏ l ∈ Finset.Ioi i, (1 + x l + y l)

/-- The weight
$\mathrm{next}(x,y)=\sum_{i<t}\left(\prod_{\ell<i}x_\ell(1+y_\ell)\right)(1+x_i)y_i
\prod_{i<\ell<t}(1+x_\ell+y_\ell)$. On Boolean inputs it is $[y=x+1]$ without
wraparound (`next_bits`). Rust: `points::next`. -/
def next {t : ℕ} (x y : Fin t → R) : R :=
  ∑ i, (∏ l ∈ Finset.Iio i, x l * (1 + y l)) * (1 + x i) * y i *
    ∏ l ∈ Finset.Ioi i, (1 + x l + y l)

/-- The word lift $\mathrm{lift}(U,p)=\sum_{i<64}\mathrm{eq}(p,i)U_i$, for a
six-coordinate low-first bit point `p`. The sum runs over `Fin (2 ^ 6)`, which is `Fin 64`.
Rust: `points::lift`. -/
def lift (U : BitVec 64) (p : Fin 6 → R) : R :=
  ∑ i : Fin (2 ^ 6), eq p (bits i) * if U.getLsbD i.val then 1 else 0

/-- Digit zero of a chunk with `k` index bits. -/
def chunkZero (k : ℕ) : Fin (2 ^ k) := ⟨0, Nat.two_pow_pos k⟩

/-- The digit $v=j+1$ of the stored entry with index `j`. A chunk with `k` index bits stores
the entries $e_{c,v}$ for $1\le v<2^k$, and `chunkEval` indexes them by
`j = v - 1 : Fin (2 ^ k - 1)`, the order of the chunk's committed columns $s_c+v-1$. -/
def chunkDigit {k : ℕ} (j : Fin (2 ^ k - 1)) : Fin (2 ^ k) :=
  ⟨j.val + 1, Nat.add_lt_of_lt_sub j.isLt⟩

/-- The scalar chunk evaluation $A_c$ at one cycle,
$$A_c(u)=\mathrm{eq}(u,0)+\sum_{v=1}^{2^k-1}\bigl(\mathrm{eq}(u,v)+\mathrm{eq}(u,0)\bigr)e_v,$$
where `e j` is the stored entry $e_{c,j+1}$ (see `chunkDigit`). Digit zero is not stored; the
formula restores $e_{c,0}=1+\sum_{v>0}e_{c,v}$. Rust: `points::chunk`. -/
def chunkEval {k : ℕ} (e : Fin (2 ^ k - 1) → R) (u : Fin k → R) : R :=
  eq u (bits (chunkZero k)) +
    ∑ j, (eq u (bits (chunkDigit j)) + eq u (bits (chunkZero k))) * e j

/-- The mirror target $\pi_k(u)=\prod_{h<k}u_h(1+u_h)$, the evaluation of
`OneHotMirror.target` (`mirrorTarget_eq_eval_target`). -/
def mirrorTarget {k : ℕ} (u : Fin k → R) : R := ∏ h, u h * (1 + u h)

end Definitions

section Theorems

variable {R : Type*} [CommRing R]

/-- `eq` is ArkLib's equality polynomial value `eqTilde` in characteristic two,
where $xy+(1-x)(1-y)=1+x+y$. -/
theorem eq_eq_eqTilde [CharP R 2] {n : ℕ} (x y : Fin n → R) :
    eq x y = MvPolynomial.eqTilde x y := by
  rw [MvPolynomial.eqTilde_eq_prod, eq]
  refine Finset.prod_congr rfl fun i _ => ?_
  have h : x i * y i + (1 - x i) * (1 - y i) = 1 + x i + y i - 2 * (x i + y i - x i * y i) := by
    ring
  rw [h, CharTwo.two_eq_zero, zero_mul, sub_zero]

/-- `mirrorTarget` is the evaluation of `OneHotMirror.target` ($\pi_k$). -/
theorem mirrorTarget_eq_eval_target {F : Type*} [Field F] [CharP F 2] {k : ℕ}
    (u : Fin k → F) : mirrorTarget u = MvPolynomial.eval u OneHotMirror.target := by
  simp [mirrorTarget, OneHotMirror.target, map_prod]

/-- Peeling the low coordinate of `eq`. -/
theorem eq_cons {n : ℕ} (x₀ y₀ : R) (x y : Fin n → R) :
    eq (Fin.cons x₀ x : Fin (n + 1) → R) (Fin.cons y₀ y) = (1 + x₀ + y₀) * eq x y := by
  simp [eq, Fin.prod_univ_succ]

private theorem prod_Iio_zero {M : Type*} [CommMonoid M] {n : ℕ} (f : Fin (n + 1) → M) :
    ∏ l ∈ Finset.Iio (0 : Fin (n + 1)), f l = 1 :=
  Finset.prod_eq_one fun l hl => absurd (Finset.mem_Iio.mp hl) (Fin.not_lt_zero l)

private theorem prod_Iio_succ {M : Type*} [CommMonoid M] {n : ℕ} (f : Fin (n + 1) → M)
    (i : Fin n) : ∏ l ∈ Finset.Iio i.succ, f l = f 0 * ∏ l ∈ Finset.Iio i, f l.succ := by
  rw [← Finset.filter_gt_eq_Iio, ← Finset.filter_gt_eq_Iio, Finset.prod_filter,
    Finset.prod_filter, Fin.prod_univ_succ]
  simp [Fin.succ_pos, Fin.succ_lt_succ_iff]

/-- Peeling the low coordinate of `lt`: either the low bit decides with equal high parts, or
the high parts decide. -/
theorem lt_cons {n : ℕ} (x₀ y₀ : R) (x y : Fin n → R) :
    lt (Fin.cons x₀ x : Fin (n + 1) → R) (Fin.cons y₀ y) =
      (1 + x₀) * y₀ * eq x y + lt x y := by
  unfold lt
  rw [Fin.sum_univ_succ, Fin.prod_Ioi_zero]
  simp only [Fin.cons_zero, Fin.cons_succ, Fin.prod_Ioi_succ]
  rfl

/-- Peeling the low coordinate of `next`: either the low bit goes from 0 to 1 with equal high
parts, or it goes from 1 to 0 and the high parts are successors. -/
theorem next_cons {n : ℕ} (x₀ y₀ : R) (x y : Fin n → R) :
    next (Fin.cons x₀ x : Fin (n + 1) → R) (Fin.cons y₀ y) =
      (1 + x₀) * y₀ * eq x y + x₀ * (1 + y₀) * next x y := by
  unfold next
  rw [Fin.sum_univ_succ, Fin.prod_Ioi_zero, prod_Iio_zero]
  simp only [Fin.cons_zero, Fin.cons_succ, Fin.prod_Ioi_succ, prod_Iio_succ, Finset.mul_sum]
  congr 1
  · simp [eq]
  · refine Finset.sum_congr rfl fun i _ => ?_
    ring

/-- The low-first bits of a natural number, cast into `R`. -/
private def natBits (n a : ℕ) : Fin n → R := fun i => if a.testBit i.val then 1 else 0

private theorem bits_eq_natBits {n : ℕ} (a : Fin (2 ^ n)) :
    (bits a : Fin n → R) = natBits n a.val := rfl

private theorem natBits_succ (n a : ℕ) :
    (natBits (n + 1) a : Fin (n + 1) → R) =
      Fin.cons (if a % 2 = 1 then 1 else 0) (natBits n (a / 2)) := by
  funext i
  refine Fin.cases ?_ (fun i => ?_) i
  · simp [natBits]
  · simp [natBits, Nat.testBit_div_two]

private theorem div_two_lt {n a : ℕ} (h : a < 2 ^ (n + 1)) : a / 2 < 2 ^ n := by
  rw [pow_succ] at h
  omega

private theorem eq_natBits [CharP R 2] :
    ∀ (n a b : ℕ), a < 2 ^ n → b < 2 ^ n →
      eq (natBits n a : Fin n → R) (natBits n b) = if a = b then 1 else 0
  | 0, a, b, ha, hb => by
      simp only [pow_zero, Nat.lt_one_iff] at ha hb
      subst ha hb
      simp [eq]
  | n + 1, a, b, ha, hb => by
      rw [natBits_succ, natBits_succ, eq_cons,
        eq_natBits n _ _ (div_two_lt ha) (div_two_lt hb)]
      split_ifs <;> first
        | (exfalso; omega)
        | simp [CharTwo.add_self_eq_zero]

/-- On Boolean points, `eq` is the indicator of equality. -/
theorem eq_bits [CharP R 2] {n : ℕ} (a b : Fin (2 ^ n)) :
    eq (bits a : Fin n → R) (bits b) = if a = b then 1 else 0 := by
  rw [bits_eq_natBits, bits_eq_natBits, eq_natBits n _ _ a.isLt b.isLt]
  simp [Fin.ext_iff]

private theorem lt_natBits [CharP R 2] :
    ∀ (n a b : ℕ), a < 2 ^ n → b < 2 ^ n →
      lt (natBits n a : Fin n → R) (natBits n b) = if a < b then 1 else 0
  | 0, a, b, ha, hb => by
      simp only [pow_zero, Nat.lt_one_iff] at ha hb
      subst ha hb
      simp [lt]
  | n + 1, a, b, ha, hb => by
      rw [natBits_succ, natBits_succ, lt_cons,
        eq_natBits n _ _ (div_two_lt ha) (div_two_lt hb),
        lt_natBits n _ _ (div_two_lt ha) (div_two_lt hb)]
      split_ifs <;> first
        | (exfalso; omega)
        | simp [CharTwo.add_self_eq_zero]

private theorem next_natBits [CharP R 2] :
    ∀ (n a b : ℕ), a < 2 ^ n → b < 2 ^ n →
      next (natBits n a : Fin n → R) (natBits n b) = if b = a + 1 then 1 else 0
  | 0, a, b, ha, hb => by
      simp only [pow_zero, Nat.lt_one_iff] at ha hb
      subst ha hb
      simp [next]
  | n + 1, a, b, ha, hb => by
      rw [natBits_succ, natBits_succ, next_cons,
        eq_natBits n _ _ (div_two_lt ha) (div_two_lt hb),
        next_natBits n _ _ (div_two_lt ha) (div_two_lt hb)]
      split_ifs <;> first
        | (exfalso; omega)
        | simp [CharTwo.add_self_eq_zero]

/-- On Boolean points, `lt` is the indicator of `a < b`. -/
theorem lt_bits [CharP R 2] {t : ℕ} (a b : Fin (2 ^ t)) :
    lt (bits a : Fin t → R) (bits b) = if a < b then 1 else 0 := by
  rw [bits_eq_natBits, bits_eq_natBits, lt_natBits t _ _ a.isLt b.isLt]
  simp only [Fin.lt_def]

/-- On Boolean points, `next` is the indicator of `b = a + 1` without wraparound. -/
theorem next_bits [CharP R 2] {t : ℕ} (a b : Fin (2 ^ t)) :
    next (bits a : Fin t → R) (bits b) = if b.val = a.val + 1 then 1 else 0 := by
  rw [bits_eq_natBits, bits_eq_natBits, next_natBits t _ _ a.isLt b.isLt]

private theorem lift_bits_pow [CharP R 2] (U : BitVec 64) (i : Fin (2 ^ 6)) :
    lift U (bits i : Fin 6 → R) = if U.getLsbD i.val then 1 else 0 := by
  rw [lift, Finset.sum_eq_single i]
  · simp [eq_bits]
  · intro j _ hj
    simp [eq_bits, Ne.symm hj]
  · intro h
    exact absurd (Finset.mem_univ _) h

/-- At the Boolean point of bit index `i`, `lift U` is bit `i` of `U`. The index
`i : Fin 64` is passed to `bits` as an element of `Fin (2 ^ 6)`, which is the same type. -/
theorem lift_bits [CharP R 2] (U : BitVec 64) (i : Fin 64) :
    lift U (bits i : Fin 6 → R) = if U.getLsbD i then 1 else 0 :=
  lift_bits_pow U i

end Theorems

section MLE

/-! ### `lt` and `next` as multilinear extensions

`lt_eq_MLE` and `next_eq_MLE` say that `lt` and `next` are the evaluations of ArkLib's `MLE` of
the two indicators at the concatenated point $x\Vert y$ (`Fin.append x y`). The
indicator reads a Boolean vector `ab : Fin (t + t) → Fin 2` as the pair of low-first integers
`a = finFunctionFinEquiv (ab ∘ Fin.castAdd t)` and `b = finFunctionFinEquiv (ab ∘ Fin.natAdd t)`
in `Fin (2 ^ t)`, the same type as in `lt_bits` and `next_bits`. The proofs expand the `MLE` in
the `eqTilde` basis and peel the low coordinate of both halves, as for `lt_bits`. -/

variable {R : Type*} [CommRing R]

private theorem finFunctionFinEquiv_cons {t : ℕ} (a₀ : Fin 2) (a : Fin t → Fin 2) :
    (finFunctionFinEquiv (Fin.cons a₀ a : Fin (t + 1) → Fin 2) : ℕ) =
      (a₀ : ℕ) + 2 * (finFunctionFinEquiv a : ℕ) := by
  simp only [finFunctionFinEquiv_apply, Fin.sum_univ_succ, Fin.cons_zero, Fin.cons_succ,
    Fin.val_zero, pow_zero, mul_one, Fin.val_succ, pow_succ, Finset.mul_sum]
  congr 1
  exact Finset.sum_congr rfl fun i _ => by ring

private theorem coe_cons {t : ℕ} (a₀ : Fin 2) (a : Fin t → Fin 2) :
    ((Fin.cons a₀ a : Fin (t + 1) → Fin 2) : Fin (t + 1) → R) =
      Fin.cons ((a₀ : ℕ) : R) (a : Fin t → R) := by
  funext i
  refine Fin.cases ?_ (fun i => ?_) i <;> rfl

private theorem sum_cons_split {M : Type*} [AddCommMonoid M] {t : ℕ}
    (f : (Fin (t + 1) → Fin 2) → M) :
    ∑ a, f a = ∑ a₀ : Fin 2, ∑ a : Fin t → Fin 2, f (Fin.cons a₀ a) := by
  rw [← Fintype.sum_prod_type']
  exact (Fintype.sum_equiv (Fin.consEquiv fun _ => Fin 2) _ _ fun _ => rfl).symm

private theorem sum_sum_cons_split {M : Type*} [AddCommMonoid M] {t : ℕ}
    (f : (Fin (t + 1) → Fin 2) → (Fin (t + 1) → Fin 2) → M) :
    ∑ a, ∑ b, f a b =
      ∑ a : Fin t → Fin 2, ∑ b : Fin t → Fin 2, ∑ a₀ : Fin 2, ∑ b₀ : Fin 2,
        f (Fin.cons a₀ a) (Fin.cons b₀ b) := by
  have h : ∀ a, ∑ b, f a b = ∑ b₀ : Fin 2, ∑ b : Fin t → Fin 2, f a (Fin.cons b₀ b) :=
    fun a => sum_cons_split (f a)
  simp only [h]
  rw [sum_cons_split, Finset.sum_comm]
  exact Finset.sum_congr rfl fun a _ =>
    (Finset.sum_congr rfl fun _ _ => Finset.sum_comm).trans Finset.sum_comm

private theorem weight_zero (x₀ : R) :
    ((((0 : Fin 2) : ℕ) : R) * x₀ + (1 - (((0 : Fin 2) : ℕ) : R)) * (1 - x₀)) = 1 - x₀ := by
  simp

private theorem weight_one (x₀ : R) :
    ((((1 : Fin 2) : ℕ) : R) * x₀ + (1 - (((1 : Fin 2) : ℕ) : R)) * (1 - x₀)) = x₀ := by
  simp

/-- The `eqTilde` basis is orthonormal: summing the product of two basis weights over the
Boolean cube gives `eqTilde`. -/
private theorem sum_eqTilde_mul_eqTilde :
    ∀ {t : ℕ} (x y : Fin t → R),
      ∑ a : Fin t → Fin 2, MvPolynomial.eqTilde (a : Fin t → R) x *
        MvPolynomial.eqTilde (a : Fin t → R) y = MvPolynomial.eqTilde x y
  | 0, x, y => by simp [MvPolynomial.eqTilde_eq_prod]
  | t + 1, x, y => by
      obtain ⟨x₀, x, rfl⟩ : ∃ x₀ x', x = Fin.cons x₀ x' := ⟨_, _, (Fin.cons_self_tail x).symm⟩
      obtain ⟨y₀, y, rfl⟩ : ∃ y₀ y', y = Fin.cons y₀ y' := ⟨_, _, (Fin.cons_self_tail y).symm⟩
      have h : ∀ c d : R, ∑ a : Fin t → Fin 2,
          c * MvPolynomial.eqTilde (a : Fin t → R) x *
            (d * MvPolynomial.eqTilde (a : Fin t → R) y) = c * d * MvPolynomial.eqTilde x y := by
        intro c d
        rw [← sum_eqTilde_mul_eqTilde x y, Finset.mul_sum]
        exact Finset.sum_congr rfl fun _ _ => by ring
      rw [sum_cons_split, Fin.sum_univ_two]
      simp only [coe_cons, MvPolynomial.eqTilde_cons, weight_zero, weight_one, h]
      ring

/-- `eqTilde` as a double sum over the Boolean cube with the equality indicator. -/
private theorem eqTilde_eq_sum_sum {t : ℕ} (x y : Fin t → R) :
    MvPolynomial.eqTilde x y =
      ∑ a : Fin t → Fin 2, ∑ b : Fin t → Fin 2,
        MvPolynomial.eqTilde (a : Fin t → R) x * MvPolynomial.eqTilde (b : Fin t → R) y *
          if finFunctionFinEquiv a = finFunctionFinEquiv b then 1 else 0 := by
  rw [← sum_eqTilde_mul_eqTilde x y]
  refine Finset.sum_congr rfl fun a _ => ?_
  simp

private theorem lt_eq_sum_sum [CharP R 2] :
    ∀ {t : ℕ} (x y : Fin t → R),
      lt x y = ∑ a : Fin t → Fin 2, ∑ b : Fin t → Fin 2,
        MvPolynomial.eqTilde (a : Fin t → R) x * MvPolynomial.eqTilde (b : Fin t → R) y *
          if finFunctionFinEquiv a < finFunctionFinEquiv b then 1 else 0
  | 0, x, y => by simp [lt]
  | t + 1, x, y => by
      obtain ⟨x₀, x, rfl⟩ : ∃ x₀ x', x = Fin.cons x₀ x' := ⟨_, _, (Fin.cons_self_tail x).symm⟩
      obtain ⟨y₀, y, rfl⟩ : ∃ y₀ y', y = Fin.cons y₀ y' := ⟨_, _, (Fin.cons_self_tail y).symm⟩
      rw [lt_cons, eq_eq_eqTilde, ← CharTwo.sub_eq_add 1 x₀, eqTilde_eq_sum_sum,
        lt_eq_sum_sum x y, sum_sum_cons_split, Finset.mul_sum, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun a _ => ?_
      rw [Finset.mul_sum, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun b _ => ?_
      simp only [Fin.sum_univ_two, coe_cons, MvPolynomial.eqTilde_cons,
        Fin.lt_def, Fin.ext_iff, finFunctionFinEquiv_cons, Fin.val_zero, Fin.val_one, zero_add]
      generalize (finFunctionFinEquiv a).val = left
      generalize (finFunctionFinEquiv b).val = right
      rcases lt_trichotomy left right with low | same | high
      · simp only [ite_eq_left low, ite_eq_right (ne_of_lt low),
          ite_eq_left (show 2 * left < 2 * right by omega),
          ite_eq_left (show 2 * left < 1 + 2 * right by omega),
          ite_eq_left (show 1 + 2 * left < 2 * right by omega),
          ite_eq_left (show 1 + 2 * left < 1 + 2 * right by omega)]
        ring
      · subst right
        simp [add_comm]
        ring
      · simp only [ite_eq_right (not_lt_of_ge high.le), ite_eq_right (ne_of_gt high),
          ite_eq_right (show ¬2 * left < 2 * right by omega),
          ite_eq_right (show ¬2 * left < 1 + 2 * right by omega),
          ite_eq_right (show ¬1 + 2 * left < 2 * right by omega),
          ite_eq_right (show ¬1 + 2 * left < 1 + 2 * right by omega), mul_zero, zero_add]

private theorem next_eq_sum_sum [CharP R 2] :
    ∀ {t : ℕ} (x y : Fin t → R),
      next x y = ∑ a : Fin t → Fin 2, ∑ b : Fin t → Fin 2,
        MvPolynomial.eqTilde (a : Fin t → R) x * MvPolynomial.eqTilde (b : Fin t → R) y *
          if (finFunctionFinEquiv b : ℕ) = (finFunctionFinEquiv a : ℕ) + 1 then 1 else 0
  | 0, x, y => by simp [next]
  | t + 1, x, y => by
      obtain ⟨x₀, x, rfl⟩ : ∃ x₀ x', x = Fin.cons x₀ x' := ⟨_, _, (Fin.cons_self_tail x).symm⟩
      obtain ⟨y₀, y, rfl⟩ : ∃ y₀ y', y = Fin.cons y₀ y' := ⟨_, _, (Fin.cons_self_tail y).symm⟩
      rw [next_cons, eq_eq_eqTilde, ← CharTwo.sub_eq_add 1 x₀, ← CharTwo.sub_eq_add 1 y₀,
        eqTilde_eq_sum_sum, next_eq_sum_sum x y, sum_sum_cons_split, Finset.mul_sum,
        Finset.mul_sum, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun a _ => ?_
      rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun b _ => ?_
      simp only [Fin.sum_univ_two, coe_cons, MvPolynomial.eqTilde_cons,
        Fin.ext_iff, finFunctionFinEquiv_cons, Fin.val_zero, Fin.val_one, zero_add]
      generalize (finFunctionFinEquiv a).val = left
      generalize (finFunctionFinEquiv b).val = right
      simp only [show (1 + 2 * right = 2 * left + 1) ↔ left = right by omega,
        show (2 * right = 1 + 2 * left + 1) ↔ right = left + 1 by omega,
        ite_eq_right (show 2 * right ≠ 2 * left + 1 by omega),
        ite_eq_right (show 1 + 2 * right ≠ 1 + 2 * left + 1 by omega), mul_zero, zero_add, add_zero]
      ring

private theorem coe_append {t : ℕ} (a b : Fin t → Fin 2) :
    ((Fin.append a b : Fin (t + t) → Fin 2) : Fin (t + t) → R) =
      Fin.append (a : Fin t → R) (b : Fin t → R) := by
  funext i
  refine Fin.addCases (fun i => ?_) (fun i => ?_) i <;>
    simp only [Fin.append_left, Fin.append_right]

private theorem eval_MLE_append {t : ℕ} (x y : Fin t → R) (f : (Fin (t + t) → Fin 2) → R) :
    MvPolynomial.eval (Fin.append x y) (MvPolynomial.MLE f) =
      ∑ a : Fin t → Fin 2, ∑ b : Fin t → Fin 2,
        MvPolynomial.eqTilde (a : Fin t → R) x * MvPolynomial.eqTilde (b : Fin t → R) y *
          f (Fin.append a b) := by
  rw [MvPolynomial.MLE_eval, ← (Fin.appendEquiv t t).sum_comp, Fintype.sum_prod_type]
  simp only [Fin.appendEquiv_apply, coe_append, MvPolynomial.eqTilde_append]
  rfl

/-- `lt` is the evaluation at $x\Vert y$ of the multilinear extension of the indicator
$[a<b]$ on `Fin (t + t) → Fin 2`, where `a` and `b` are the low-first integers of the two
halves. -/
theorem lt_eq_MLE [CharP R 2] {t : ℕ} (x y : Fin t → R) :
    lt x y = MvPolynomial.eval (Fin.append x y)
      (MvPolynomial.MLE fun ab : Fin (t + t) → Fin 2 =>
        if finFunctionFinEquiv (fun i => ab (Fin.castAdd t i)) <
            finFunctionFinEquiv (fun i => ab (Fin.natAdd t i)) then (1 : R) else 0) := by
  rw [eval_MLE_append, lt_eq_sum_sum]
  simp only [Fin.append_left, Fin.append_right]

/-- `next` is the evaluation at $x\Vert y$ of the multilinear extension of the indicator
$[b=a+1]$ on `Fin (t + t) → Fin 2`, where `a` and `b` are the low-first integers of the two
halves. -/
theorem next_eq_MLE [CharP R 2] {t : ℕ} (x y : Fin t → R) :
    next x y = MvPolynomial.eval (Fin.append x y)
      (MvPolynomial.MLE fun ab : Fin (t + t) → Fin 2 =>
        if (finFunctionFinEquiv (fun i => ab (Fin.natAdd t i)) : ℕ) =
            (finFunctionFinEquiv (fun i => ab (Fin.castAdd t i)) : ℕ) + 1 then (1 : R)
        else 0) := by
  rw [eval_MLE_append, next_eq_sum_sum]
  simp only [Fin.append_left, Fin.append_right]

end MLE

end BinaryJoltQed.Protocol
