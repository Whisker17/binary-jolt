import BinaryJoltQed.Piop.Integer.Proofs.Front.Cube
import BinaryJoltQed.Piop.Straddle.ValueCheck
import Mathlib.Algebra.MvPolynomial.CommRing
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Fintype.Pi
import Mathlib.Data.Fintype.Prod
import Mathlib.Logic.Equiv.Fin.Basic
import ToMathlib.Algebra.MvPolynomial.SchwartzZippel

/-!
# A false bit equation survives the value point rarely

The value polynomial is the multilinear extension of the residuals over the $m$ record
coordinates and the 6 or 7 bit coordinates, read on one point of $m + 6$ or $m + 7$ coordinates
that the verifier draws records first. A nonzero residual at a Boolean rank and bit makes the
extension a nonzero polynomial of total degree at most the number of coordinates, so it vanishes
on at most $(m + 6)/|F|$ or $(m + 7)/|F|$ of the points.

## Main results

* `card_prefixSum_zero_le`: the Schwartz–Zippel bound for a multilinear extension.
* `cubeWeight_append`: the equality weight of a joined point factors.
* `valuePoly_eq_prefixSum`: the value polynomial as one extension.
* `card_false_equation_le`: the bound for a false bit equation.
-/

namespace BinaryJoltQed.Piop.Straddle

open scoped BigOperators
open BinaryJoltQed.Piop.VirtualOperands
open BinaryJoltQed.Records.PublicTiles

/-- The equality weight at the joined point $(\upsilon, \theta)$ of the index
$g + 2^m i$ with $g < 2^m$ is the product of the two equality weights. -/
theorem cubeWeight_append {R : Type} [CommRing R] {m k : ℕ} (υ : Fin m → R) (θ : Fin k → R)
    {g : ℕ} (hg : g < 2 ^ m) (i : ℕ) :
    cubeWeight (Fin.append υ θ) (g + 2 ^ m * i) = cubeWeight υ g * cubeWeight θ i := by
  unfold cubeWeight
  rw [Nat.add_comm g, Fin.prod_univ_add]
  congr 1
  · refine Finset.prod_congr rfl fun j _ => ?_
    simp [Nat.testBit_two_pow_mul_add i hg, j.isLt]
  · refine Finset.prod_congr rfl fun j _ => ?_
    simp [Nat.testBit_two_pow_mul_add i hg]

/-- The value polynomial is the extension of the residuals, indexed by record then bit, at the
joined point. -/
theorem valuePoly_eq_prefixSum {R : Type} [CommRing R] {family : Family}
    (shape : ValueShape family) (w : ValueWitness R) (υ : Fin shape.logRecords → R)
    (θ : Fin family.valueBits → R) :
    valuePoly shape w υ θ =
      prefixSum (Fin.append υ θ)
        (fun k => w.residual shape (k % 2 ^ shape.logRecords) (k / 2 ^ shape.logRecords))
        (2 ^ (shape.logRecords + family.valueBits)) := by
  rw [valuePoly, Family.outputWidth, prefixSum, pow_add, Nat.mul_comm (2 ^ shape.logRecords)]
  simp only [Finset.sum_range]
  rw [← finProdFinEquiv.sum_comp, Fintype.sum_prod_type, Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun g _ => ?_
  simp only [finProdFinEquiv_apply_val, cubeWeight_append υ θ g.isLt,
    Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt g.isLt,
    Nat.add_mul_div_left _ _ (Nat.two_pow_pos _), Nat.div_eq_of_lt g.isLt, Nat.zero_add]

variable {F : Type} [Field F] [Fintype F] [DecidableEq F]

open MvPolynomial in
/-- **Schwartz–Zippel for a multilinear extension.** When some value on the cube is nonzero, its
extension vanishes on at most $n |F|^{n-1}$ of the $|F|^n$ points. -/
theorem card_prefixSum_zero_le {n : ℕ} (e : ℕ → F) (h : ∃ k < 2 ^ n, e k ≠ 0) :
    (Finset.univ.filter fun x : Fin n → F => prefixSum x e (2 ^ n) = 0).card ≤
      n * Fintype.card F ^ (n - 1) := by
  let p : MvPolynomial (Fin n) F := prefixSum X (fun i => C (e i)) (2 ^ n)
  have heval (x : Fin n → F) : eval x p = prefixSum x e (2 ^ n) := by
    simp only [p, prefixSum, cubeWeight, map_sum, map_mul, map_prod, apply_ite (eval x),
      eval_X, map_sub, map_one, eval_C]
  have hp : p ≠ 0 := by
    obtain ⟨k, hk, ne⟩ := h
    let a : Fin (2 ^ n) := ⟨k, hk⟩
    intro zero
    apply ne
    have atVertex := heval (Integer.Front.vertex a)
    rw [zero, map_zero, prefixSum, Finset.sum_range] at atVertex
    exact (Integer.Front.at_vertex a (fun i => e i)).symm.trans atVertex.symm
  have hd : p.totalDegree ≤ n := by
    unfold p prefixSum cubeWeight
    refine totalDegree_finsetSum_le fun i _ => (totalDegree_mul _ _).trans ?_
    rw [totalDegree_C, Nat.add_zero]
    refine (totalDegree_finsetProd _ _).trans ?_
    calc
      _ ≤ ∑ _j : Fin n, 1 := by
        refine Finset.sum_le_sum fun j _ => ?_
        split
        · simp
        · exact (totalDegree_sub _ _).trans (by simp)
      _ = n := by simp
  simpa only [heval, Fintype.card_fin] using card_zeros_le_of_totalDegree_le p hp hd

/-- **A false bit equation.** When some residual at a rank below $2^m$ and an output bit is
nonzero, at most $(m + b)|F|^{m + b - 1}$ of the value points make the value polynomial vanish,
with $b = 6$ for loads and $b = 7$ for stores. -/
theorem card_false_equation_le {family : Family} (shape : ValueShape family) (w : ValueWitness F)
    (hfalse : ∃ g < 2 ^ shape.logRecords, ∃ i < family.outputWidth, w.residual shape g i ≠ 0) :
    (Finset.univ.filter fun p : (Fin shape.logRecords → F) × (Fin family.valueBits → F) =>
      valuePoly shape w p.1 p.2 = 0).card ≤
        (shape.logRecords + family.valueBits) *
          Fintype.card F ^ (shape.logRecords + family.valueBits - 1) := by
  let e := fun k => w.residual shape (k % 2 ^ shape.logRecords) (k / 2 ^ shape.logRecords)
  have ne : ∃ k < 2 ^ (shape.logRecords + family.valueBits), e k ≠ 0 := by
    obtain ⟨g, hg, i, hi, hgi⟩ := hfalse
    refine ⟨g + 2 ^ shape.logRecords * i, ?_, ?_⟩
    · conv_rhs => rw [pow_add, Nat.mul_comm]
      exact (finProdFinEquiv (⟨i, hi⟩, ⟨g, hg⟩) :
        Fin (family.outputWidth * 2 ^ shape.logRecords)).isLt
    · simpa only [e, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hg,
        Nat.add_mul_div_left _ _ (Nat.two_pow_pos _), Nat.div_eq_of_lt hg, Nat.zero_add] using hgi
  let join := Fin.appendEquiv (α := F) shape.logRecords family.valueBits
  refine le_trans (Finset.card_le_card_of_injOn join ?_ join.injective.injOn)
    (card_prefixSum_zero_le e ne)
  intro p hp
  exact Finset.mem_filter.mpr ⟨Finset.mem_univ _,
    (valuePoly_eq_prefixSum shape w p.1 p.2).symm.trans (Finset.mem_filter.mp hp).2⟩

end BinaryJoltQed.Piop.Straddle
