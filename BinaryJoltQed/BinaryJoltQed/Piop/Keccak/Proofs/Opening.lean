import BinaryJoltQed.Piop.Keccak.Defs.Opening
import BinaryJoltQed.Piop.Keccak.Proofs.Claim
import BinaryJoltQed.Piop.Keccak.Proofs.Layer
import Mathlib.Algebra.Polynomial.Roots
import Mathlib.Basic.ENNReal.Operations
import Mathlib.Data.Fintype.BigOperators

/-!
# Completeness and soundness of the Keccak GKR tail

The tail turns the committed scalar and the last layer claim into boundary openings. An honest
prover makes it accept with true openings. A false last claim gives true openings with
probability at most `tailError`.

The committed scalar enters only when `1 < shape.segments`. Only then do the middle rounds run.
A false scalar then gives a true middle opening only through a sum-check collision, which the
middle rounds bound by `2 / |F|` each. With one segment the verifier uses zero and checks nothing
about the scalar.

The middle opening is an opening of the whole boundary table at a fresh slot point, segment zero
included. It authenticates the weighted sum over the segment starts after the first, because
only the committed scalar leaves out segment zero
(`crates/binary-jolt-verifier/src/stages/link/keccak.rs::Routing::finish`).

Both statements need a field of characteristic two, because each round recovers a coefficient
from the claim. They need `Params.WordTailDefined` only for more than one segment, because only
the middle opening divides by the factors $1 + \xi^{2^k}$. The input opening uses the fresh
slice point instead.

## Main statements

* `tail_complete`, `tail_sound`: the tail.
-/

namespace BinaryJoltQed.Piop.Keccak

open scoped ENNReal

section QuadraticRounds

variable {F : Type} [Field F] {n : ℕ}

/-- A function affine in each individual coordinate of an opening point. -/
private def TailLinear (f : (Fin n → F) → F) : Prop :=
  ∀ r i, ∃ a b : F, ∀ x, f (Function.update r i x) = a + b * x

/-- A function of individual degree at most two, as checked by the opening rounds. -/
private def TailQuadratic (f : (Fin n → F) → F) : Prop :=
  ∀ r i, ∃ a b c : F, ∀ x, f (Function.update r i x) = a + b * x + c * x ^ 2

variable {f g : (Fin n → F) → F}

/-- Scaling preserves multilinearity. -/
private theorem TailLinear.mul_const (hf : TailLinear f) (c : F) :
    TailLinear (fun r => f r * c) := by
  intro r i
  obtain ⟨a, b, h⟩ := hf r i
  exact ⟨a * c, b * c, fun x => by simp only [h]; ring⟩

/-- Finite sums preserve multilinearity. -/
private theorem TailLinear.sum {ι : Type} [Fintype ι] {u : ι → (Fin n → F) → F}
    (h : ∀ j, TailLinear (u j)) : TailLinear (fun r => ∑ j, u j r) := by
  intro r i
  choose a b he using fun j => h j r i
  exact ⟨∑ j, a j, ∑ j, b j, fun x => by simp only [he, Finset.sum_add_distrib, Finset.sum_mul]⟩

/-- Each coordinate of an equality weight occurs in just one factor. -/
private theorem TailLinear.eqAt (n b : ℕ) :
    TailLinear (fun r : Fin n → F => Keccak.eqAt r b) := by
  intro r i
  let w (s : Fin n → F) (j : Fin n) := if b.testBit j.val then s j else 1 - s j
  let d := ∏ j ∈ Finset.univ.erase i, w r j
  have hw (x : F) : Keccak.eqAt (Function.update r i x) b =
      d * (if b.testBit i.val then x else 1 - x) := by
    change (∏ j, w (Function.update r i x) j) = _
    rw [← Finset.prod_erase_mul _ _ (Finset.mem_univ i)]
    congr 1
    · apply Finset.prod_congr rfl
      intro j hj
      simp [w, (Finset.mem_erase.mp hj).1]
    · simp [w]
  by_cases h : b.testBit i.val
  · exact ⟨0, d, fun x => by simp [hw, h]⟩
  · exact ⟨d, -d, fun x => by simp [hw, h, mul_add, sub_eq_add_neg]⟩

/-- Two multilinear factors give a quadratic round. -/
private theorem TailLinear.mul (hf : TailLinear f) (hg : TailLinear g) :
    TailQuadratic (fun r => f r * g r) := by
  intro r i
  obtain ⟨a, b, h⟩ := hf r i
  obtain ⟨c, d, k⟩ := hg r i
  exact ⟨a * c, a * d + b * c, b * d, fun x => by simp only [h, k]; ring⟩

/-- Scaling preserves the quadratic bound. -/
private theorem TailQuadratic.mul_const (hf : TailQuadratic f) (d : F) :
    TailQuadratic (fun r => f r * d) := by
  intro r i
  obtain ⟨a, b, c, h⟩ := hf r i
  exact ⟨a * d, b * d, c * d, fun x => by simp only [h]; ring⟩

/-- Scaling on the left preserves the quadratic bound. -/
private theorem TailQuadratic.const_mul (d : F) (hf : TailQuadratic f) :
    TailQuadratic (fun r => d * f r) := by
  simpa only [mul_comm d] using hf.mul_const d

/-- Finite sums preserve the quadratic bound. -/
private theorem TailQuadratic.sum {ι : Type} [Fintype ι] {u : ι → (Fin n → F) → F}
    (h : ∀ j, TailQuadratic (u j)) : TailQuadratic (fun r => ∑ j, u j r) := by
  intro r i
  choose a b c he using fun j => h j r i
  exact ⟨∑ j, a j, ∑ j, b j, ∑ j, c j, fun x => by
    simp only [he, Finset.sum_add_distrib, Finset.sum_mul]⟩

/-- The first round polynomial sums over every remaining Boolean coordinate. -/
private def tailRoundSum (f : (Fin (n + 1) → F) → F) (x : F) : F :=
  ∑ b : Fin (2 ^ n), f (Fin.cons x (bitPoint F n b.val))

/-- The Boolean sum splits by parity of the index, hence by the first coordinate. -/
private theorem tailRoundSum_split (f : (Fin (n + 1) → F) → F) :
    ∑ b : Fin (2 ^ (n + 1)), f (bitPoint F (n + 1) b.val) =
      tailRoundSum f 0 + tailRoundSum f 1 := by
  let e : Fin (2 ^ n) × Fin 2 ≃ Fin (2 ^ (n + 1)) :=
    finProdFinEquiv.trans (finCongr (pow_succ 2 n).symm)
  have h (p : Fin (2 ^ n) × Fin 2) : bitPoint F (n + 1) (e p).val =
      Fin.cons (if p.2.val = 1 then 1 else 0) (bitPoint F n p.1.val) := by
    have he : (e p).val = p.2.val + 2 * p.1.val := rfl
    funext j
    cases j using Fin.cases with
    | zero =>
      simp only [he, bitPoint, Fin.cons_zero, Fin.val_zero, Nat.testBit_zero, decide_eq_true_eq]
      rw [show (p.2.val + 2 * p.1.val) % 2 = p.2.val by omega]
    | succ j =>
      simp only [he, bitPoint, Fin.cons_succ, Fin.val_succ, Nat.testBit_succ]
      rw [show (p.2.val + 2 * p.1.val) / 2 = p.1.val by omega]
  rw [← e.sum_comp, Fintype.sum_prod_type]
  simp only [h, Fin.sum_univ_two, Finset.sum_add_distrib]
  rfl

/-- Binding the first coordinate leaves a quadratic function of the others. -/
private theorem TailQuadratic.bindFirst {f : (Fin (n + 1) → F) → F}
    (hf : TailQuadratic f) (x : F) : TailQuadratic (fun r : Fin n → F => f (Fin.cons x r)) := by
  intro r i
  obtain ⟨a, b, c, h⟩ := hf (Fin.cons x r) i.succ
  exact ⟨a, b, c, fun t => by simp only [Fin.cons_update, h]⟩

/-- Summing out the other coordinates preserves the quadratic bound in the first. -/
private theorem TailQuadratic.firstRound {f : (Fin (n + 1) → F) → F}
    (hf : TailQuadratic f) : ∃ a b c, ∀ x, tailRoundSum f x = a + b * x + c * x ^ 2 := by
  have h (y : Fin (2 ^ n)) :
      ∃ a b c, ∀ x : F, f (Fin.cons x (bitPoint F n y.val)) = a + b * x + c * x ^ 2 := by
    obtain ⟨a, b, c, he⟩ := hf (Fin.cons 0 (bitPoint F n y.val)) 0
    refine ⟨a, b, c, fun x => (congrArg f ?_).trans (he x)⟩
    funext i
    cases i using Fin.cases <;> simp
  choose a b c he using h
  exact ⟨∑ j, a j, ∑ j, b j, ∑ j, c j, fun x => by
    simp only [tailRoundSum, he, Finset.sum_add_distrib, Finset.sum_mul]⟩

/-- An adaptive strategy for a sequence of quadratic rounds. -/
private abbrev TailStrategy (n : ℕ) (F : Type) := Fin n → (Fin n → F) → Fin 2 → F

/-- The verifier's running value at the end of a sequence of quadratic rounds. -/
private def tailFold (p : TailStrategy n F) (v : F) (r : Fin n → F) : F :=
  foldRounds (fun k x => quadRound (p k (prefixOf r k.val)) (r k) x) v

/-- A strategy after the first challenge has been fixed. -/
private def tailRest (p : TailStrategy (n + 1) F) (x : F) : TailStrategy n F :=
  fun k r => p k.succ (Fin.cons x r)

/-- The prefix seen by a later round includes the fixed first challenge. -/
private theorem tailFold_cons (p : TailStrategy (n + 1) F) (v x : F) (r : Fin n → F) :
    tailFold p v (Fin.cons x r) = tailFold (tailRest p x) (quadRound (p 0 0) x v) r := by
  have h (k : Fin n) :
      prefixOf (Fin.cons x r) k.succ.val = Fin.cons x (prefixOf r k.val) := by
    funext i
    cases i using Fin.cases <;> simp [prefixOf]
  have h0 : prefixOf (Fin.cons x r) 0 = 0 := by funext i; simp [prefixOf]
  simp only [tailFold, foldRounds, List.finRange_succ, List.foldl_cons, List.foldl_map,
    Fin.val_zero, h0, h, Fin.cons_zero, Fin.cons_succ, tailRest]

/-- The honest prover can certify the Boolean sum against every challenge. -/
private theorem TailQuadratic.complete [CharP F 2] (hf : TailQuadratic f) {v : F}
    (hv : v = ∑ b : Fin (2 ^ n), f (bitPoint F n b.val)) :
    ∃ p : Fin n → (Fin n → F) → Fin 2 → F, ∀ r : Fin n → F,
      foldRounds (fun k x => quadRound (p k (prefixOf r k.val)) (r k) x) v = f r := by
  change ∃ p : TailStrategy n F, ∀ r, tailFold p v r = f r
  induction n generalizing v with
  | zero =>
    refine ⟨0, fun r => ?_⟩
    simpa [tailFold, foldRounds, Subsingleton.elim (bitPoint F 0 0) r] using hv
  | succ n ih =>
    obtain ⟨a, b, c, h⟩ := hf.firstRound
    have hv' : v = a + (a + b + c) := by
      simpa [h] using hv.trans (tailRoundSum_split f)
    have hstep (x : F) : quadRound ![a, c] x v = tailRoundSum f x := by
      rw [hv', quadRound_eq, h]
    choose p hp using fun x => ih (hf.bindFirst x) (hstep x)
    let q : TailStrategy (n + 1) F :=
      Fin.cons (fun _ => ![a, c]) (fun i r => p (r 0) i (Fin.tail r))
    refine ⟨q, fun r => ?_⟩
    have hq (x : F) : tailRest q x = p x := by
      funext i s
      simp [tailRest, q]
    rw [← Fin.cons_self_tail r, tailFold_cons, hq]
    exact hp _ _

open Polynomial in
/-- With a wrong incoming value the verifier polynomial disagrees with the true one at
zero or one, so the difference has at most two roots. -/
private theorem tailRound_collision [Fintype F] [CharP F 2] (p : Fin 2 → F)
    (a b c v : F) (hv : v ≠ a + (a + b + c)) :
    uniformProb Finset.univ (fun x => quadRound p x v = a + b * x + c * x ^ 2) ≤
      2 / (Fintype.card F : ℝ≥0∞) := by
  classical
  let P : Polynomial F := C (p 0 - a) + C (v + p 1 - b) * X + C (p 1 - c) * X ^ 2
  have evalP (x : F) : P.eval x = quadRound p x v - (a + b * x + c * x ^ 2) := by
    simp only [P, eval_add, eval_C, eval_mul, eval_pow, eval_X, quadRound]
    ring
  have hp : P ≠ 0 := by
    intro h
    apply hv
    have he (x : F) : quadRound p x v = a + b * x + c * x ^ 2 :=
      sub_eq_zero.mp (by rw [← evalP, h, eval_zero])
    have ht : quadRound p 0 v + quadRound p 1 v = v := by
      unfold quadRound
      linear_combination (p 0 + p 1) * CharTwo.two_eq_zero (R := F)
    simpa using ht.symm.trans (congrArg₂ (· + ·) (he 0) (he 1))
  have hd : P.natDegree ≤ 2 := by
    apply natDegree_add_le_of_degree_le
    · apply natDegree_add_le_of_degree_le
      · simp
      · exact (natDegree_C_mul_le _ _).trans (by simp)
    · exact (natDegree_C_mul_le _ _).trans (by simp)
  unfold uniformProb
  rw [Finset.card_univ]
  apply ENNReal.div_le_div_right
  rw [← show ((2 : ℕ) : ℝ≥0∞) = 2 by simp, Nat.cast_le]
  refine (card_le_degree_of_subset_roots (p := P) ?_).trans hd
  intro x hx
  exact (mem_roots hp).mpr (show P.eval x = 0 by
    rw [evalP, (Finset.mem_filter.mp hx).2, sub_self])

omit [Field F] in
/-- Splitting off coordinate zero preserves the uniform measure on challenge vectors. -/
private theorem uniformProb_cons [Fintype F] [DecidableEq F] (P : (Fin (n + 1) → F) → Prop) :
    uniformProb Finset.univ P =
      uniformProb (Finset.univ ×ˢ Finset.univ) (fun p : F × (Fin n → F) => P (Fin.cons p.1 p.2)) := by
  let e := Fin.consEquiv (fun _ : Fin (n + 1) => F)
  rw [Finset.univ_product_univ]
  unfold uniformProb
  have h := Fintype.card_congr e
  rw [Finset.card_univ, Finset.card_univ, h]
  congr 2
  exact (Finset.card_equiv e fun x => by simp [e]).symm

/-- For a false Boolean sum, each new round costs at most two roots over the field. -/
private theorem TailQuadratic.sound [Fintype F] [DecidableEq F] [CharP F 2]
    (hf : TailQuadratic f) {v : F} (hv : v ≠ ∑ b : Fin (2 ^ n), f (bitPoint F n b.val))
    (p : Fin n → (Fin n → F) → Fin 2 → F) :
    uniformProb Finset.univ (fun r : Fin n → F =>
      foldRounds (fun k x => quadRound (p k (prefixOf r k.val)) (r k) x) v = f r) ≤
        ((2 * n : ℕ) : ℝ≥0∞) / (Fintype.card F : ℝ≥0∞) := by
  change uniformProb Finset.univ (fun r => tailFold p v r = f r) ≤ _
  induction n generalizing v with
  | zero =>
    have h (r : Fin 0 → F) : tailFold p v r ≠ f r := by
      simpa [tailFold, foldRounds, Subsingleton.elim (bitPoint F 0 0) r] using hv
    simp [uniformProb, h]
  | succ n ih =>
    obtain ⟨a, b, c, h⟩ := hf.firstRound
    have hv' : v ≠ a + (a + b + c) := by
      rw [tailRoundSum_split] at hv
      simpa [h] using hv
    rw [uniformProb_cons, show 2 * (n + 1) = 2 + 2 * n by omega, Nat.cast_add, ENNReal.add_div]
    refine uniformProb_prod _ (by simpa using tailRound_collision (p 0 0) a b c v hv') ?_
    intro x hx
    simp only [tailFold_cons]
    apply ih (hf.bindFirst x)
    exact fun he => hx (he.trans (h x))

end QuadraticRounds

variable {F : Type} [Field F] {shape : Shape}

/-- A lane in a segment occupies one of the 32 slots reserved for that segment. -/
private def slotIndex (m : ℕ) (l : Fin 25) : ℕ := l.val + 32 * m

/-- A real slot always fits the padded table. -/
private theorem slotIndex_lt {m : ℕ} (hm : m < shape.segments) (l : Fin 25) :
    slotIndex m l < 2 ^ shape.slotLog := by
  have := shape.segments_le
  rw [Shape.slotLog, pow_add]
  unfold slotIndex
  omega

/-- Slot evaluation of a table with zero padding outside real segments and lanes. -/
private def slotEval (shape : Shape) (t : ℕ → Fin 25 → F) (s : Fin shape.slotLog → F) : F :=
  ∑ m : Fin shape.segments, ∑ l : Fin 25, eqAt s (slotIndex m l) * t m l

/-- One unbatched bit slice of the table of segment starts. -/
private def boundarySlice (shape : Shape) (start : States) (p : Fin shape.nLog → F)
    (s : Fin shape.slotLog → F) (z : Fin 64) : F :=
  slotEval shape (fun m l =>
    ∑ i : Fin (2 ^ shape.nLog), eqAt p i.val * bitValue (start i m (position l z))) s

/-- The low index, slot and bit coordinates read back the corresponding boundary entry. -/
private theorem boundary_index (shape : Shape) (start : States) (z : Fin 64)
    (m : Fin (2 ^ shape.segLog)) (l : Fin 32) (i : Fin (2 ^ shape.nLog)) :
    boundaryTable shape start (i.val + 2 ^ shape.nLog * (l.val + 32 * m.val) +
        2 ^ (shape.nLog + shape.slotLog) * z.val) =
      if h : l.val < 25 ∧ m.val < shape.segments then
        start i m (position ⟨l.val, h.1⟩ z)
      else 0 := by
  have hi := i.isLt
  have hs : l.val + 32 * m.val < 2 ^ shape.slotLog := by
    rw [Shape.slotLog, pow_add]
    omega
  have hb := packed_index_lt i.isLt hs
  have hp : 0 < 2 ^ shape.nLog := by positivity
  have hz : 0 < (2 : ℕ) ^ (shape.nLog + shape.slotLog) := by positivity
  unfold boundaryTable
  simp only [Nat.add_mul_div_left _ _ hz, Nat.div_eq_of_lt hb, zero_add]
  have hidx : i.val + 2 ^ shape.nLog * (l.val + 32 * m.val) +
      2 ^ (shape.nLog + shape.slotLog) * z.val =
      i.val + 2 ^ shape.nLog * (l.val + 32 * m.val + 2 ^ shape.slotLog * z.val) := by
    rw [pow_add]; ring
  simp only [hidx]
  simp only [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hi, Nat.add_mul_div_left _ _ hp,
    Nat.div_eq_of_lt hi, zero_add, Nat.mod_eq_of_lt hs, Nat.mod_eq_of_lt l.isLt,
    Nat.add_mul_div_left _ _ (show 0 < 32 by decide), Nat.div_eq_of_lt l.isLt,
    z.isLt, and_true]

/-- Each of the 64 slices is evaluated at the same instance and slot point. -/
private theorem boundary_eval (shape : Shape) (start : States) (p : Fin shape.nLog → F)
    (s : Fin shape.slotLog → F) (r : Fin 6 → F) :
    (∑ b : Fin (2 ^ (shape.nLog + shape.slotLog + 6)),
      eqAt (Fin.append (Fin.append p s) r) b.val * bitValue (boundaryTable shape start b)) =
      ∑ z : Fin 64, eqAt r z.val * boundarySlice shape start p s z := by
  let f (b : ℕ) := eqAt (Fin.append (Fin.append p s) r) b * bitValue (boundaryTable shape start b)
  rw [sum_split (shape.nLog + shape.slotLog) 6 f]
  refine Finset.sum_congr rfl fun z _ => ?_
  let g (b : ℕ) := f (b + 2 ^ (shape.nLog + shape.slotLog) * z.val)
  rw [sum_split shape.nLog shape.slotLog g, sum_split 5 shape.segLog
    (fun j => ∑ i : Fin (2 ^ shape.nLog), g (i.val + 2 ^ shape.nLog * j))]
  unfold g f
  unfold boundarySlice slotEval
  rw [Finset.mul_sum, ← sum_pad shape.segments_le]
  refine Finset.sum_congr rfl fun m _ => ?_
  by_cases hm : m.val < shape.segments
  · rw [dite_eq_left hm, Finset.mul_sum, ← sum_pad (show 25 ≤ 32 by decide)]
    refine Finset.sum_congr rfl fun l _ => ?_
    by_cases hl : l.val < 25
    · rw [dite_eq_left hl, Finset.mul_sum, Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => ?_
      have hs : l.val + 32 * m.val < 2 ^ shape.slotLog := slotIndex_lt hm ⟨l.val, hl⟩
      have hb := packed_index_lt i.isLt hs
      erw [boundary_index, dite_eq_left ⟨hl, hm⟩, eqAt_append _ _ hb, eqAt_append _ _ i.isLt]
      unfold slotIndex
      ring
    · simp [boundary_index, hl, bitValue, show (0 : ZMod 2) ≠ 1 by decide]
  · simp [boundary_index, hm, bitValue, show (0 : ZMod 2) ≠ 1 by decide]

/-- Packing the bit slices commutes with evaluating the boundary table. -/
private theorem boundary_word (params : Params F) (ht : params.WordTailDefined)
    (start : States) (p : Fin shape.nLog → F) (s : Fin shape.slotLog → F) (w : F) :
    (wordClaim params.wordBasis (Fin.append p s) w).Holds (boundaryTable shape start) ↔
      w = slotEval shape
        (fun m => laneValue params.wordBasis p (fun i => start i m)) s := by
  have hn : wordScale params.wordBasis ≠ 0 := Finset.prod_ne_zero_iff.mpr fun k _ => ht k
  simp only [Opening.Holds, wordClaim, boundary_eval, wordClaim_value _ ht,
    mul_assoc, ← Finset.mul_sum, mul_right_inj' (inv_ne_zero hn)]
  unfold boundarySlice slotEval laneValue word
  simp only [Finset.mul_sum]
  rw [Finset.sum_comm]
  refine iff_of_eq <| congrArg (w = ·) (Finset.sum_congr rfl fun m _ => ?_)
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun l _ => ?_
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun z _ => by ring

/-- The segment and lane factors together describe a single linear combination of slots. -/
private def slotWeight (shape : Shape) (segment : Fin shape.segLog → F)
    (weights : Fin 25 → F) (first count : ℕ) (s : Fin shape.slotLog → F) : F :=
  slotSegment segment s first count * ∑ l : Fin 25, eqAt (slotLane s) l.val * weights l

/-- Concatenating a lane and a segment puts the lane in the low five coordinates. -/
private theorem slotWeight_expand (shape : Shape) (segment : Fin shape.segLog → F)
    (weights : Fin 25 → F) (first count : ℕ) (s : Fin shape.slotLog → F) :
    slotWeight shape segment weights first count s =
      ∑ m : Fin count, ∑ l : Fin 25,
        eqAt s (slotIndex (first + m.val) l) * (eqAt segment m.val * weights l) := by
  have hs : Fin.append (slotLane (shape := shape) s) (slotSegmentPart (shape := shape) s) = s := by
    funext i
    refine Fin.addCases (m := 5) (n := shape.segLog) ?_ ?_ i
    · intro j
      rw [Fin.append_left]
      rfl
    · intro j
      rw [Fin.append_right]
      rfl
  unfold slotWeight slotSegment
  rw [Finset.sum_mul]
  refine Finset.sum_congr rfl fun m _ => ?_
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun l _ => ?_
  have hw := eqAt_append (slotLane (shape := shape) s) (slotSegmentPart (shape := shape) s)
    (show l.val < 2 ^ 5 by omega) (first + m.val)
  rw [hs] at hw
  rw [slotIndex, show (32 : ℕ) = 2 ^ 5 by decide, hw]
  ring

/-- Slot interpolation recovers every real table entry. -/
private theorem slotEval_bits (t : ℕ → Fin 25 → F) {m : ℕ} (hm : m < shape.segments)
    (l : Fin 25) :
    slotEval shape t (bitPoint F shape.slotLog (slotIndex m l)) = t m l := by
  unfold slotEval
  rw [Finset.sum_eq_single_of_mem (⟨m, hm⟩ : Fin shape.segments) (Finset.mem_univ _)]
  · rw [Finset.sum_eq_single_of_mem l (Finset.mem_univ _)]
    · simp [eqAt_bitPoint (slotIndex_lt hm l) (slotIndex_lt hm l)]
    · intro k _ h
      have hn : slotIndex m l ≠ slotIndex m k := by unfold slotIndex; omega
      rw [eqAt_bitPoint (slotIndex_lt hm l) (slotIndex_lt hm k), ite_eq_right hn, zero_mul]
  · intro j _ h
    refine Finset.sum_eq_zero fun k _ => ?_
    have hj : j.val ≠ m := fun e => h (Fin.ext e)
    have hn : slotIndex m l ≠ slotIndex j k := by unfold slotIndex; omega
    rw [eqAt_bitPoint (slotIndex_lt hm l) (slotIndex_lt j.isLt k), ite_eq_right hn, zero_mul]

/-- Pairing the two multilinear extensions on the cube gives the weighted real slots. -/
private theorem slot_pair (shape : Shape) (segment : Fin shape.segLog → F)
    (weights : Fin 25 → F) (first count : ℕ)
    (h : ∀ m : Fin count, first + m.val < shape.segments) (t : ℕ → Fin 25 → F) :
    (∑ i : Fin (2 ^ shape.slotLog),
      slotWeight shape segment weights first count (bitPoint F shape.slotLog i.val) *
        slotEval shape t (bitPoint F shape.slotLog i.val)) =
      ∑ m : Fin count, eqAt segment m.val * ∑ l : Fin 25,
        weights l * t (first + m.val) l := by
  simp only [slotWeight_expand, Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun m _ => ?_
  rw [Finset.sum_comm, Finset.mul_sum]
  refine Finset.sum_congr rfl fun l _ => ?_
  have hb := slotIndex_lt (h m) l
  rw [Finset.sum_eq_single_of_mem (⟨_, hb⟩ : Fin (2 ^ shape.slotLog)) (Finset.mem_univ _)]
  · simp only [eqAt_bitPoint hb hb, ite_true, slotEval_bits t (h m), one_mul, mul_assoc]
  · intro j _ hj
    rw [eqAt_bitPoint j.isLt hb, ite_eq_right (fun e => hj (Fin.ext e)), zero_mul, zero_mul]

/-- Each slice supplies one summand of the quadratic slot check. -/
private def inputTarget (claim : Claim shape F) (start : States) (low : Fin 4 → F)
    (s : Fin shape.slotLog → F) : F :=
  muAt claim.mu low * ∑ z : Fin 64, slotWeight shape (segmentPoint claim.point)
    (fun l => claim.weights (position l z)) 0 shape.segments s *
      boundarySlice shape start (joinInstance low (packPoint claim.point)) s z

/-- The verifier contracts the weights and slices in lane order. -/
private theorem inputTarget_eq (claim : Claim shape F) (start : States) (low : Fin 4 → F)
    (s : Fin shape.slotLog → F) :
    inputTarget claim start low s =
      muAt claim.mu low * slotSegment (segmentPoint claim.point) s 0 shape.segments *
      atSlices claim.weights (slotLane s)
        (boundarySlice shape start (joinInstance low (packPoint claim.point)) s) := by
  simp only [inputTarget, slotWeight, atSlices, Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun l _ => Finset.sum_congr rfl fun z _ => by ring

/-- The four low coordinates still occur in both the instance weights and the instance index. -/
private def lowTarget (claim : Claim shape F) (start : States) (low : Fin 4 → F) : F :=
  muAt claim.mu low * ∑ i : Fin (2 ^ shape.nLog),
    eqAt (joinInstance (shape := shape) low (packPoint claim.point)) i.val *
      ∑ m : Fin shape.segments, eqAt (segmentPoint claim.point) m.val *
        ∑ j : Fin 1600, claim.weights j * bitValue (start i m j)

/-- Summing the honest slot expression leaves the claim after four low rounds. -/
private theorem input_sum (claim : Claim shape F) (start : States) (low : Fin 4 → F) :
    (∑ i : Fin (2 ^ shape.slotLog), inputTarget claim start low (bitPoint F shape.slotLog i)) =
      lowTarget claim start low := by
  unfold inputTarget boundarySlice lowTarget
  rw [← Finset.mul_sum, Finset.sum_comm]
  congr 1
  have hb : ∀ m : Fin shape.segments, 0 + m.val < shape.segments := by intro m; omega
  simp only [slot_pair shape _ _ 0 shape.segments hb, zero_add, sum_position, Finset.mul_sum]
  rw [Finset.sum_comm]
  conv_rhs => rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun m _ => ?_
  rw [Finset.sum_comm]
  conv_rhs => rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun l _ => ?_
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun z _ => by ring

/-- The sum over the four low bits is exactly the last layer claim, including zero padding. -/
private theorem low_sum (claim : Claim shape F) (start : States) :
    claim.Holds (levelStates shape start shape.depth) ↔
      claim.value = ∑ i : Fin (2 ^ 4), lowTarget claim start (bitPoint F 4 i.val) := by
  unfold Claim.Holds lowTarget
  refine iff_of_eq <| congrArg (claim.value = ·) ?_
  simp only [Finset.mul_sum, eqAt_joinInstance]
  conv_rhs => rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => ?_
  have hm : i.val % 16 < 2 ^ 4 := Nat.mod_lt _ (by decide)
  have hp := shape.packIndex_lt i
  symm
  rw [Finset.sum_eq_single_of_mem (⟨_, hm⟩ : Fin (2 ^ 4)) (Finset.mem_univ _)]
  · have hmu : muAt claim.mu (bitPoint F 4 (i.val % 16)) = claim.mu ⟨_, hm⟩ := by
      unfold muAt
      rw [Finset.sum_eq_single_of_mem (⟨_, hm⟩ : Fin 16) (Finset.mem_univ _)]
      · simp [eqAt_bitPoint hm hm]
      · intro j _ hj
        rw [eqAt_bitPoint hm j.isLt, ite_eq_right (fun e => hj (Fin.ext e.symm)), zero_mul]
    simp only [hmu, eqAt_bitPoint hm hm, ite_true]
    rw [← sum_pad shape.segments_le]
    refine Finset.sum_congr rfl fun m _ => ?_
    by_cases h : m.val < shape.segments
    · rw [dite_eq_left h]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [eqAt_pack_segment _ hp, levelStates_depth shape start h]
      ring
    · simp [h, levelStates, bitValue, show (0 : ZMod 2) ≠ 1 by decide]
  · intro j _ hj
    simp [eqAt_bitPoint j.isLt hm, show j.val ≠ i.val % 16 from fun e => hj (Fin.ext e)]

/-- The opening of the middle word includes segment zero. -/
private def middleTable (params : Params F) (output : OutputClaim shape F) (start : States) :
    (Fin shape.slotLog → F) → F :=
  slotEval shape (fun m => laneValue params.wordBasis output.point (fun i => start i m))

/-- Only the middle weights omit segment zero. -/
private def middleTarget (params : Params F) (output : OutputClaim shape F)
    (head : HeadChallenges shape F) (start : States) (s : Fin shape.slotLog → F) : F :=
  slotWeight shape head.1 (fun l => eqAt head.2 l.val) 1 (shape.segments - 1) s *
    middleTable params output start s

/-- The middle slot sum recovers the committed scalar. -/
private theorem middle_sum (params : Params F) (output : OutputClaim shape F)
    (head : HeadChallenges shape F) (start : States) :
    (∑ i : Fin (2 ^ shape.slotLog), middleTarget params output head start
      (bitPoint F shape.slotLog i.val)) = middleValue params output start head := by
  unfold middleTarget middleTable
  rw [slot_pair shape _ _ 1 (shape.segments - 1) (by intro m; omega)]
  simp only [middleValue, Nat.add_comm 1]

/-- Value obtained by following one adaptive phase of the tail. -/
private def runPhase {n : ℕ} (p : Fin n → (Fin n → F) → Fin 2 → F)
    (v : F) (r : Fin n → F) : F :=
  foldRounds (fun k x => quadRound (p k (prefixOf r k.val)) (r k) x) v

/-- Transport the middle slot challenges when the middle check is present. -/
private def middleSlotPoint (h : 1 < shape.segments) (m : Fin shape.middleRoundCount → F) :
    Fin shape.slotLog → F :=
  fun i => m ⟨i.val, by simp [Shape.middleRoundCount, h]⟩

/-- A true middle opening authenticates the word in the terminal slot identity. -/
private def middleOK (params : Params F) (output : OutputClaim shape F)
    (head : HeadChallenges shape F) (start : States) (v : F) (p : TailProver shape F)
    (m : Fin shape.middleRoundCount → F) : Prop :=
  ∀ h : 1 < shape.segments,
    p.middleWord m ⟨0, by simp [Shape.middleCount, h]⟩ =
        middleTable params output start (middleSlotPoint h m) ∧
      runPhase p.middleRound v m = middleTarget params output head start (middleSlotPoint h m)

/-- The input check as a pair of identities, independent of the middle check. -/
private def inputOK (claim : Claim shape F) (start : States) (p : TailProver shape F)
    (m : Fin shape.middleRoundCount → F) (low : Fin 4 → F) (s : Fin shape.slotLog → F)
    (r : Fin 6 → F) : Prop :=
  muAt claim.mu low * slotSegment (segmentPoint claim.point) s 0 shape.segments *
      atSlices claim.weights (slotLane s) (p.slices m low s) =
    runPhase (p.slotRound m low) (runPhase (p.lowRound m) claim.value low) s ∧
  (∑ z : Fin 64, eqAt r z.val * p.slices m low s z) =
    ∑ z : Fin 64, eqAt r z.val *
      boundarySlice shape start (joinInstance low (packPoint claim.point)) s z

/-- A guarded verifier result satisfies its postcondition exactly when both checks hold. -/
private theorem guarded_result {A : Type} (P : Prop) [Decidable P] (v : A) (Q : A → Prop) :
    (∃ x, (if P then some v else none) = some x ∧ Q x) ↔ P ∧ Q v := by
  by_cases h : P <;> simp [h]

/-- Accepting the middle phase with a true opening is equivalent to the two middle identities. -/
private theorem middle_iff [DecidableEq F] (params : Params F)
    (htail : 1 < shape.segments → params.WordTailDefined) (output : OutputClaim shape F)
    (head : HeadChallenges shape F) (start : States) (v : F) (p : TailProver shape F)
    (m : Fin shape.middleRoundCount → F) (low : Fin 4 → F) (s : Fin shape.slotLog → F)
    (r : Fin 6 → F) :
    (∃ result, verifyMiddle params output head v (p.messages (m, low, s, r)) m = some result ∧
      ∀ opening ∈ result, opening.Holds (boundaryTable shape start)) ↔
      middleOK params output head start v p m := by
  by_cases h : 1 < shape.segments
  · simp only [verifyMiddle, dite_eq_left h, middleOK, forall_prop_of_true h,
      middleTarget, middleTable, slotWeight, runPhase]
    rw [guarded_result]
    simp only [TailProver.messages, Option.mem_def, Option.some.injEq, forall_eq',
      boundary_word params (htail h)]
    unfold middleSlotPoint
    constructor
    · rintro ⟨he, hw⟩
      exact ⟨hw, by rw [← hw, he]⟩
    · rintro ⟨hw, he⟩
      exact ⟨by rw [hw, he], hw⟩
  · simp [verifyMiddle, middleOK, h]

/-- Unpack the middle and input checks before analyzing the adaptive challenges. -/
private theorem tail_iff [DecidableEq F] (params : Params F)
    (htail : 1 < shape.segments → params.WordTailDefined) (output : OutputClaim shape F)
    (head : HeadChallenges shape F) (start : States) (v : F) (claim : Claim shape F)
    (p : TailProver shape F) (m : Fin shape.middleRoundCount → F) (low : Fin 4 → F)
    (s : Fin shape.slotLog → F) (r : Fin 6 → F) :
    (∃ claims, verifyTail params output head v claim (p.messages (m, low, s, r)) (m, low, s, r) =
      some claims ∧ claims.BoundaryHolds start) ↔
      middleOK params output head start v p m ∧ inputOK claim start p m low s r := by
  rw [← middle_iff params htail output head start v p m low s r]
  simp only [verifyTail]
  cases hv : verifyMiddle params output head v (p.messages (m, low, s, r)) m with
  | none => simp
  | some a =>
    simp only [Option.some.injEq, exists_eq_left', inputOK, runPhase]
    rw [guarded_result]
    simp only [TailProver.messages, Claims.BoundaryHolds, Opening.Holds, boundary_eval]
    exact and_left_comm

/-- A slot lookup is multilinear before any products are taken. -/
private theorem slotEval_linear (shape : Shape) (t : ℕ → Fin 25 → F) :
    TailLinear (slotEval shape t) := by
  unfold slotEval
  refine TailLinear.sum fun m => TailLinear.sum fun l => ?_
  exact (TailLinear.eqAt _ _).mul_const _

/-- The factored slot weights are also multilinear, by their joint expansion. -/
private theorem slotWeight_linear (shape : Shape) (seg : Fin shape.segLog → F)
    (w : Fin 25 → F) (first count : ℕ) : TailLinear (slotWeight shape seg w first count) := by
  rw [show slotWeight shape seg w first count = _ from
    funext (slotWeight_expand shape seg w first count)]
  refine TailLinear.sum fun m => TailLinear.sum fun l => ?_
  exact (TailLinear.eqAt _ _).mul_const _

/-- Each term in the input check pairs two multilinear slot tables. -/
private theorem input_quad (claim : Claim shape F) (start : States) (low : Fin 4 → F) :
    TailQuadratic (inputTarget claim start low) := by
  unfold inputTarget
  refine TailQuadratic.const_mul _ <| TailQuadratic.sum fun z => ?_
  exact (slotWeight_linear _ _ _ _ _).mul (slotEval_linear _ _)

/-- The low check pairs the instance weights with the weighted bit table. -/
private theorem low_quad (claim : Claim shape F) (start : States) :
    TailQuadratic (lowTarget claim start) := by
  unfold lowTarget muAt
  simp only [eqAt_joinInstance]
  refine TailLinear.mul (TailLinear.sum fun i => (TailLinear.eqAt _ _).mul_const _) ?_
  exact TailLinear.sum fun i => ((TailLinear.eqAt _ _).mul_const _).mul_const _

/-- Transporting a quadratic to an equal number of variables preserves its Boolean sum. -/
private theorem retag_quad {n k : ℕ} (h : n = k) {f : (Fin k → F) → F}
    (hq : TailQuadratic f) (v : F) (hs : (∑ i : Fin (2 ^ k), f (bitPoint F k i.val)) = v) :
    let g := fun r : Fin n → F => f (fun i => r ⟨i.val, by omega⟩)
    TailQuadratic g ∧ (∑ i : Fin (2 ^ n), g (bitPoint F n i.val)) = v := by
  subst n
  exact ⟨hq, hs⟩

/-- When present, the middle phase is the quadratic slot check of the committed scalar. -/
private theorem middle_quad (params : Params F) (output : OutputClaim shape F)
    (head : HeadChallenges shape F) (start : States) (h : 1 < shape.segments) :
    let g := fun m : Fin shape.middleRoundCount → F =>
      middleTarget params output head start (middleSlotPoint h m)
    TailQuadratic g ∧ (∑ i : Fin (2 ^ shape.middleRoundCount),
      g (bitPoint F shape.middleRoundCount i.val)) = middleValue params output start head := by
  apply retag_quad (show shape.middleRoundCount = shape.slotLog by simp [Shape.middleRoundCount, h])
    _ _ (middle_sum params output head start)
  exact (slotWeight_linear _ _ _ _ _).mul (slotEval_linear _ _)

/-- An honest prover makes the tail accept against every challenge with true boundary openings.
The last claim must hold on the segment starts. For more than one segment, the committed scalar
must equal `middleValue` and the word tail must be defined
(`crates/binary-jolt-keccak-gkr/src/backend.rs::ProvingClaim::prove_tail`). -/
theorem tail_complete [DecidableEq F] [CharP F 2] (params : Params F)
    {shape : Shape} (htail : 1 < shape.segments → params.WordTailDefined)
    (output : OutputClaim shape F)
    (head : HeadChallenges shape F) (committed : F) (claim : Claim shape F) (start : States)
    (hclaim : claim.Holds (levelStates shape start shape.depth))
    (hmiddle : 1 < shape.segments → committed = middleValue params output start head) :
    ∃ prover : TailProver shape F,
      ∀ challenges : TailChallenges shape F,
        ∃ claims, verifyTail params output head committed claim (prover.messages challenges)
            challenges = some claims ∧
          claims.BoundaryHolds start := by
  obtain ⟨pl, hl⟩ := (low_quad claim start).complete ((low_sum claim start).mp hclaim)
  choose ps hs using fun low =>
    (input_quad claim start low).complete (input_sum claim start low).symm
  have mid : ∃ pm : Fin shape.middleRoundCount → (Fin shape.middleRoundCount → F) → Fin 2 → F,
      ∀ m : Fin shape.middleRoundCount → F, ∀ h : 1 < shape.segments,
        runPhase pm committed m = middleTarget params output head start (middleSlotPoint h m) := by
    by_cases h : 1 < shape.segments
    · obtain ⟨hq, hv⟩ := middle_quad params output head start h
      obtain ⟨pm, hp⟩ := hq.complete ((hmiddle h).trans hv.symm)
      exact ⟨pm, fun m _ => hp m⟩
    · exact ⟨0, fun _ hh => (h hh).elim⟩
  obtain ⟨pm, hm⟩ := mid
  let p : TailProver shape F := {
    middleRound := pm
    middleWord := fun m _ => if h : 1 < shape.segments then
      middleTable params output start (middleSlotPoint h m) else 0
    lowRound := fun _ => pl
    slotRound := fun _ => ps
    slices := fun _ low => boundarySlice shape start (joinInstance low (packPoint claim.point)) }
  refine ⟨p, ?_⟩
  rintro ⟨m, low, s, r⟩
  rw [tail_iff params htail]
  refine ⟨fun h => ⟨by simp [p, h], hm m h⟩, ?_, rfl⟩
  change _ = runPhase (ps low) (runPhase pl claim.value low) s
  unfold runPhase
  rw [hl, hs, inputTarget_eq]

/-- Suppose the last claim fails on the segment starts, or there is more than one segment and the
committed scalar is not `middleValue`. Then against uniform challenges any adaptive prover gets
accepted true boundary openings with probability at most `tailError`. The word tail must be
defined for more than one segment
(`crates/binary-jolt-keccak-gkr/src/verify.rs::VerificationClaim::verify_tail_inner`). -/
theorem tail_sound [Fintype F] [DecidableEq F] [CharP F 2] (params : Params F)
    {shape : Shape} (htail : 1 < shape.segments → params.WordTailDefined)
    (output : OutputClaim shape F)
    (head : HeadChallenges shape F) (committed : F) (claim : Claim shape F) (start : States)
    (prover : TailProver shape F)
    (hfalse : ¬ claim.Holds (levelStates shape start shape.depth) ∨
      (1 < shape.segments ∧ committed ≠ middleValue params output start head)) :
    uniformProb (tailSpace shape)
        (fun challenges => ∃ claims,
          verifyTail params output head committed claim (prover.messages challenges)
              challenges = some claims ∧
            claims.BoundaryHolds start) ≤
      tailError F shape := by
  let q : ℝ≥0∞ := Fintype.card F
  have he : tailError F shape = ((2 * shape.middleRoundCount : ℕ) : ℝ≥0∞) / q +
      (((2 * 4 : ℕ) : ℝ≥0∞) / q + (((2 * shape.slotLog : ℕ) : ℝ≥0∞) / q + 6 / q)) := by
    unfold tailError
    rw [Nat.mul_add]
    simp only [Nat.cast_add, ENNReal.add_div, add_assoc, q, Nat.cast_ofNat]
  rw [he, tailSpace, ← Finset.univ_product_univ]
  rcases hfalse with hf | ⟨h, hf⟩
  · refine uniformProb_prod (fun _ => False) (by simp [uniformProb]) ?_
    intro m _
    rw [← Finset.univ_product_univ]
    have hl := (low_quad claim start).sound (mt (low_sum claim start).mpr hf) (prover.lowRound m)
    refine uniformProb_prod _ hl ?_
    intro low hlow
    rw [← Finset.univ_product_univ]
    have hs := (input_quad claim start low).sound
      (fun e => hlow (e.trans (input_sum claim start low))) (prover.slotRound m low)
    refine uniformProb_prod _ hs ?_
    intro s hslot
    let bits := boundarySlice shape start (joinInstance low (packPoint claim.point)) s
    by_cases hb : prover.slices m low s = bits
    · have bad (r : Fin 6 → F) : ¬ inputOK claim start prover m low s r := by
        intro hh
        apply hslot
        rw [inputTarget_eq]
        simpa only [hb, runPhase, bits] using hh.1.symm
      simp [uniformProb, tail_iff params htail, bad]
    · have hc := eqAt_collision (show 64 ≤ 2 ^ 6 by decide) _ _ hb
      refine (uniformProb_mono ?_).trans (by simpa using hc)
      intro r hw
      exact ((tail_iff params htail output head start committed claim prover m low s r).mp hw).2.2
  · obtain ⟨hq, hv⟩ := middle_quad params output head start h
    have hm := hq.sound (fun e => hf (e.trans hv)) prover.middleRound
    refine uniformProb_prod _ hm ?_
    intro m hbad
    have hnot : ¬ middleOK params output head start committed prover m :=
      fun hh => hbad (hh h).2
    simp [uniformProb, tail_iff params htail, hnot]

end BinaryJoltQed.Piop.Keccak
