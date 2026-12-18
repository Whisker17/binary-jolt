import BinaryJoltQed.Piop.Integer.SharedCycleStatements

/-!
# Coordinate restrictions and the mirror identity for pointer digits

On a face with one bit fixed to zero or one, the mirror target is zero.
`faceProduct` varies the other coordinates one at a time to separate the two
factors. This rules out two selected vertices differing in the fixed bit.
The same coordinate degree bounds also apply before any validity check.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.SharedDigits

open Interactive Bridge Records Verifier.Transcript Polynomial Function

variable {bundle : OracleBundle} {view : BridgeView bundle} {n : ℕ}

/-- A restriction to a line, with a bound on the degree of its representative. -/
def Line (d : ℕ) (f : F128 → F128) : Prop :=
  ∃ p : F128[X], p.natDegree ≤ d ∧ ∀ t, p.eval t = f t

variable {d e : ℕ} {f g : F128 → F128}

/-- A constant uses no degree. -/
theorem Line.const (a : F128) (d : ℕ) : Line d (fun _ => a) :=
  ⟨C a, by simp, by simp⟩

/-- Sums of restrictions preserve the common bound. -/
theorem Line.add (hf : Line d f) (hg : Line d g) : Line d (fun t => f t + g t) := by
  obtain ⟨p, hp, ep⟩ := hf
  obtain ⟨q, hq, eq⟩ := hg
  exact ⟨p + q, natDegree_add_le _ _ |>.trans (max_le hp hq), by simp [ep, eq]⟩

/-- Differences of restrictions preserve the common bound. -/
theorem Line.sub (hf : Line d f) (hg : Line d g) : Line d (fun t => f t - g t) := by
  obtain ⟨p, hp, ep⟩ := hf
  obtain ⟨q, hq, eq⟩ := hg
  exact ⟨p - q, natDegree_sub_le _ _ |>.trans (max_le hp hq), by simp [ep, eq]⟩

/-- Multiplying two restrictions adds their degree bounds. -/
theorem Line.mul (hf : Line d f) (hg : Line e g) : Line (d + e) (fun t => f t * g t) := by
  obtain ⟨p, hp, ep⟩ := hf
  obtain ⟨q, hq, eq⟩ := hg
  exact ⟨p * q, natDegree_mul_le.trans (Nat.add_le_add hp hq), by simp [ep, eq]⟩

/-- Finite sums preserve the common bound. -/
theorem Line.sum {ι : Type} [Fintype ι] {a : F128 → ι → F128}
    (h : ∀ i, Line d (fun t => a t i)) : Line d (fun t => ∑ i, a t i) := by
  choose p hp ep using h
  exact ⟨∑ i, p i, natDegree_sum_le_of_forall_le _ _ fun i _ => hp i,
    by simp [eval_finsetSum, ep]⟩

/-- Disjoint factors spend at most the sum of their coordinate degrees. -/
theorem Line.prod {ι : Type} [Fintype ι] {a : F128 → ι → F128}
    (cost : ι → ℕ) (budget : ∑ i, cost i ≤ d)
    (h : ∀ i, Line (cost i) (fun t => a t i)) : Line d (fun t => ∏ i, a t i) := by
  choose p hp ep using h
  refine ⟨∏ i, p i, (natDegree_prod_le _ _).trans
    ((Finset.sum_le_sum fun i _ => hp i).trans budget), ?_⟩
  simp [eval_prod, ep]

/-- A restriction with a nonzero value has at most its degree many roots. -/
theorem Line.roots {t : F128} (hf : Line d f) (hne : f t ≠ 0) :
    ∃ s : Finset F128, s.card ≤ d ∧ ∀ z, f z = 0 → z ∈ s := by
  classical
  obtain ⟨p, hp, ep⟩ := hf
  have nz : p ≠ 0 := by intro h; simp [← ep, h] at hne
  exact ⟨p.roots.toFinset, (Multiset.toFinset_card_le _).trans ((card_roots' _).trans hp),
    fun z hz => Multiset.mem_toFinset.mpr ((mem_roots nz).mpr ((ep z).trans hz))⟩

/-- Exactly the updated coordinate can cost one degree. -/
theorem updateLine (x : Fin n → F128) (i j : Fin n) :
    Line (if j = i then 1 else 0) (fun t => update x i t j) := by
  by_cases h : j = i
  · subst j
    exact ⟨X, by simp, by simp⟩
  · simp only [update_of_ne h]
    exact Line.const _ _

/-- The Boolean weight spends one degree per varying coordinate. -/
theorem weightLine {x : F128 → Fin n → F128} (cost : Fin n → ℕ)
    (h : ∀ j, Line (cost j) (fun t => x t j)) (k : ℕ) :
    Line (∑ j, cost j) (fun t => cubeWeight (x t) k) := by
  unfold cubeWeight
  refine Line.prod cost le_rfl fun j => ?_
  by_cases b : k.testBit j
  · simp only [b, ↓reduceIte]; exact h j
  · simp only [b]; exact (Line.const 1 _).sub (h j)

/-- Every multilinear extension is affine along a coordinate. -/
theorem tableLine (x : Fin n → F128) (i : Fin n) (table : Fin (2 ^ n) → F128) :
    Line 1 (fun t => multilinearAt (update x i t) table) := by
  unfold multilinearAt
  refine Line.sum fun k => ?_
  simpa using (weightLine (x := update x i) _ (updateLine x i) k).mul (Line.const (table k) 0)

/-- A Boolean point is the little-endian bit vector of an index. -/
def vertex (k : ℕ) : Fin n → F128 := fun i => bitValue k i

/-- Equality on the low bits identifies bounded indices. -/
theorem bits_ext {a b : ℕ} (ha : a < 2 ^ n) (hb : b < 2 ^ n)
    (h : ∀ i : Fin n, a.testBit i = b.testBit i) : a = b := by
  apply Nat.eq_of_testBit_eq
  intro i
  by_cases hi : i < n
  · exact h ⟨i, hi⟩
  · have le := Nat.pow_le_pow_right (by decide : 0 < 2) (Nat.le_of_not_lt hi)
    rw [Nat.testBit_eq_false_of_lt (ha.trans_le le), Nat.testBit_eq_false_of_lt (hb.trans_le le)]

/-- Equality weights at Boolean points are Kronecker deltas. -/
theorem weightVertex {a b : ℕ} (ha : a < 2 ^ n) (hb : b < 2 ^ n) :
    cubeWeight (vertex (n := n) a) b = if b = a then 1 else 0 := by
  unfold cubeWeight
  split
  · subst b
    refine Finset.prod_eq_one fun i _ => ?_
    unfold vertex bitValue
    cases a.testBit i <;> simp
  · rename_i h
    obtain ⟨i, hi⟩ := not_forall.mp (mt (bits_ext hb ha) h)
    apply Finset.prod_eq_zero (Finset.mem_univ i)
    unfold vertex bitValue
    cases ea : a.testBit i <;> cases eb : b.testBit i <;> simp_all

/-- A table is recovered by evaluating its extension at a vertex. -/
theorem tableVertex (k : Fin (2 ^ n)) (table : Fin (2 ^ n) → F128) :
    multilinearAt (vertex k) table = table k := by
  unfold multilinearAt
  simp only [fun j : Fin (2 ^ n) => weightVertex k.isLt j.isLt, Fin.val_inj, ite_mul,
    one_mul, zero_mul, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]

/-- Coordinatewise affine functions are determined by their Boolean values. -/
theorem interpolate (a : (Fin n → F128) → F128)
    (ha : ∀ x i, Line 1 (fun t => a (update x i t))) (x : Fin n → F128) :
    a x = multilinearAt x (fun k => a (vertex k)) := by
  let table := fun k : Fin (2 ^ n) => a (vertex k)
  suffices ∀ s : Finset (Fin n), ∀ y : Fin n → F128, (∀ i ∉ s, y i = 0 ∨ y i = 1) →
      a y = multilinearAt y table from this Finset.univ x (by simp)
  intro s
  induction s using Finset.induction_on with
  | empty =>
    intro y hy
    let bits : Fin n → Fin 2 := fun i => if y i = 0 then 0 else 1
    let k := finFunctionFinEquiv bits
    have eq : y = vertex k := by
      funext i
      simp only [vertex, bitValue, Nat.testBit_eq_decide_div_mod_eq, decide_eq_true_eq,
        ← finFunctionFinEquiv_symm_apply_val, k, Equiv.symm_apply_apply]
      rcases hy i (by simp) with h | h <;> simp [bits, h]
    rw [eq, tableVertex]
  | @insert i s _ ih =>
    intro y hy
    obtain ⟨p, hp, ep⟩ := (ha y i).sub (tableLine y i table)
    have zero := eq_zero_of_natDegree_lt_card_of_eval_eq_zero' p {0, 1} (by
      intro z hz
      rw [ep, sub_eq_zero]
      apply ih
      intro j hj
      by_cases h : j = i
      · simpa [h] using hz
      · rw [update_of_ne h]; exact hy j (by simp [h, hj])) (by simp; omega)
    simpa [zero, sub_eq_zero] using (ep (y i)).symm

variable (columns : PointerColumns view) (data : bundle.Data)
  (rank : Fin (2 ^ view.logRecords)) (chunk : Fin columns.digits)

/-- The restored digit has the same degree budget as a single weight. -/
theorem digitLine {x : F128 → Fin (columns.width chunk) → F128}
    (cost : Fin (columns.width chunk) → ℕ) (h : ∀ j, Line (cost j) (fun t => x t j)) :
    Line (∑ j, cost j) (fun t => columns.digitAt data rank chunk (x t)) := by
  unfold PointerColumns.digitAt
  have weight := weightLine (x := x) cost h
  refine (weight 0).add (Line.sum fun k => ?_)
  by_cases stored : columns.stored data rank chunk k
  · simp only [stored, ↓reduceIte]; exact (weight _).add (weight 0)
  · simp only [stored]; exact Line.const 0 _

/-- Positive segment lengths give strictly increasing partial sums. -/
theorem increasing (w : Fin n → ℕ) (hw : ∀ i, 0 < w i) : StrictMono (Fin.partialSum w) := by
  apply Fin.strictMono_iff_lt_succ.mpr
  intro i
  rw [Fin.partialSum_succ]
  exact Nat.lt_add_of_pos_right (hw i)

/-- Every digit is wholly inside the cycle window. -/
theorem fits : columns.offset chunk + columns.width chunk ≤ view.logT := by
  have mono := increasing columns.width fun i => (Finset.mem_Icc.mp (columns.widths i)).1
  have h := mono.monotone (Fin.le_last chunk.succ)
  rw [Fin.partialSum_succ] at h
  have length : (List.ofFn columns.width).length ≤ columns.digits := by simp
  simpa [Fin.partialSum, List.take_of_length_le length, List.sum_ofFn, columns.total,
    PointerColumns.offset] using h

/-- Each local coordinate has its own global coordinate. -/
def position (j : Fin (columns.width chunk)) : Fin view.logT :=
  ⟨columns.offset chunk + j.val, by have := fits columns chunk; omega⟩

/-- The coordinate embedding gives the intended restriction. -/
theorem sub_eq (x : Fin view.logT → F128) (j : Fin (columns.width chunk)) :
    subPoint x (columns.offset chunk) (columns.width chunk) j =
      x (position columns chunk j) := by
  unfold subPoint
  rw [dite_eq_left (show columns.offset chunk + j.val < view.logT from
    (position columns chunk j).isLt)]
  rfl

/-- The chunks use pairwise disjoint coordinates. -/
theorem position_injective : Injective (fun a : Σ i, Fin (columns.width i) =>
    position columns a.1 a.2) := by
  have before (i k : Fin columns.digits) (lt : i < k) :
      columns.offset i + columns.width i ≤ columns.offset k := by
    rw [show columns.offset i = Fin.partialSum columns.width i.castSucc from rfl,
      ← Fin.partialSum_succ]
    exact (increasing columns.width fun l => (Finset.mem_Icc.mp (columns.widths l)).1).monotone
      (show i.succ ≤ k.castSucc from lt)
  rintro ⟨i, j⟩ ⟨k, l⟩ eq
  have val : columns.offset i + j.val = columns.offset k + l.val := congrArg Fin.val eq
  rcases lt_trichotomy i k with lt | rfl | gt
  · have := before i k lt; omega
  · have : j = l := Fin.ext (Nat.add_left_cancel val)
    subst l
    rfl
  · have := before k i gt; omega

/-- Restricting a point update to a digit charges only its matching coordinate. -/
def cost (i : Fin view.logT) (j : Fin (columns.width chunk)) : ℕ :=
  if position columns chunk j = i then 1 else 0

/-- One global update has total cost at most one. -/
theorem totalCost (i : Fin view.logT) :
    (∑ k, ∑ j, cost columns k i j) ≤ 1 := by
  rw [← Fintype.sum_sigma']
  by_cases h : ∃ a : Σ k, Fin (columns.width k), position columns a.1 a.2 = i
  · obtain ⟨a, rfl⟩ := h
    simp [cost, (position_injective columns).eq_iff]
  · push Not at h
    simp [cost, h]

/-- The restriction of the update to one chunk spends at most one degree. -/
theorem chunkCost (i : Fin view.logT) : (∑ j, cost columns chunk i j) ≤ 1 :=
  (Finset.single_le_sum (f := fun k => ∑ j, cost columns k i j)
    (fun _ _ => Nat.zero_le _) (Finset.mem_univ chunk)).trans (totalCost columns i)

/-- A restricted coordinate is constant unless it is the updated one. -/
theorem subLine (x : Fin view.logT → F128) (i : Fin view.logT) (j : Fin (columns.width chunk)) :
    Line (cost columns chunk i j) (fun t =>
      subPoint (update x i t) (columns.offset chunk) (columns.width chunk) j) := by
  simp only [sub_eq]
  exact updateLine _ _ _

/-- Disjointness keeps the whole pointer multilinear for arbitrary indicators. -/
theorem pointerLine (x : Fin view.logT → F128) (i : Fin view.logT) :
    Line 1 (fun t => columns.pointerAt data rank (update x i t)) := by
  unfold PointerColumns.pointerAt
  refine Line.prod _ (totalCost columns i) fun k => ?_
  exact digitLine columns data rank k (x := fun t =>
    subPoint (update x i t) (columns.offset k) (columns.width k)) _ (subLine columns k x i)

/-- A mirror uses both the direct and reflected copy of the updated coordinate. -/
theorem mirrorLine (x : Fin view.logT → F128) (i : Fin view.logT) :
    Line 2 (fun t => columns.mirrorAt data rank (update x i t) chunk) := by
  let y := fun t => subPoint (update x i t) (columns.offset chunk) (columns.width chunk)
  let c := cost columns chunk i
  have direct (j) : Line (c j) (fun t => y t j) := subLine columns chunk x i j
  have reflected (j) := (Line.const 1 _).add (direct j)
  have budget : (∑ j, c j) + (∑ j, c j) ≤ 2 :=
    Nat.add_le_add (chunkCost columns chunk i) (chunkCost columns chunk i)
  have product := (digitLine columns data rank chunk (x := y) c direct).mul
    (digitLine columns data rank chunk (x := fun t j => 1 + y t j) c reflected)
  have widen {f} (h : Line ((∑ j, c j) + ∑ j, c j) f) : Line 2 f := by
    obtain ⟨p, hp, ep⟩ := h
    exact ⟨p, hp.trans budget, ep⟩
  unfold PointerColumns.mirrorAt
  refine (widen product).add (Line.prod (fun j => c j + c j) ?_ fun j =>
    (direct j).mul (reflected j))
  rwa [Finset.sum_add_distrib]

/-- A zero product on a face stays zero when the two factors use different points of that face. -/
theorem faceProduct (a b : (Fin n → F128) → F128)
    (ha : ∀ x i, Line 1 (fun t => a (update x i t)))
    (hb : ∀ x i, Line 1 (fun t => b (update x i t)))
    (i : Fin n) (v : F128) (zero : ∀ x, x i = v → a x * b x = 0)
    (x y : Fin n → F128) (hx : x i = v) (hy : y i = v) : a x * b y = 0 := by
  suffices ∀ s : Finset (Fin n), i ∉ s → ∀ u w : Fin n → F128,
      u i = v → w i = v → (∀ j ∉ s, u j = w j) → a u * b w = 0 by
    apply this (Finset.univ.erase i) (by simp) x y hx hy
    intro j hj
    simp at hj
    subst j
    exact hx.trans hy.symm
  intro s
  induction s using Finset.induction_on with
  | empty =>
    intro _ u w hu _ h
    rw [← show u = w from funext fun j => h j (by simp)]
    exact zero u hu
  | @insert k s _ ih =>
    intro hi u w hu hw h
    have hk : i ≠ k := fun h => hi (by simp [h])
    have hs : i ∉ s := fun h => hi (by simp [h])
    obtain ⟨p, hp, ep⟩ := ha u k
    obtain ⟨q, hq, eq⟩ := hb w k
    have vanish (t : F128) : (p * q).eval t = 0 := by
      rw [eval_mul, ep, eq]
      apply ih hs
      · rwa [update_of_ne hk]
      · rwa [update_of_ne hk]
      intro j hj
      by_cases he : j = k
      · simp [he]
      · rw [update_of_ne he, update_of_ne he]; exact h j (by simp [he, hj])
    have small : (p * q).natDegree < Fintype.card F128 := by
      refine natDegree_mul_le.trans_lt ?_
      rw [show Fintype.card F128 = 2 ^ 128 from field_card_eq_two_pow_128]
      omega
    rcases mul_eq_zero.mp (eq_zero_of_natDegree_lt_card_of_eval_eq_zero _
      injective_id vanish small) with h | h
    · have az : a u = 0 := by simpa [h] using (ep (u k)).symm
      rw [az, zero_mul]
    · have bz : b w = 0 := by simpa [h] using (eq (w k)).symm
      rw [bz, mul_zero]

/-- A stored indicator is recovered at its own nonzero vertex. -/
theorem digitVertex (k : Fin (2 ^ columns.width chunk - 1))
    (hk : columns.stored data rank chunk k = true) :
    columns.digitAt data rank chunk (vertex (k.val + 1)) = 1 := by
  have bound (j : Fin (2 ^ columns.width chunk - 1)) : j.val + 1 < 2 ^ columns.width chunk :=
    by omega
  unfold PointerColumns.digitAt
  simp only [weightVertex (bound k) (Nat.two_pow_pos _), Nat.zero_ne_add_one, ↓reduceIte,
    zero_add, add_zero, fun j => weightVertex (bound k) (bound j), Nat.add_right_cancel_iff,
    Fin.val_inj]
  rw [Finset.sum_eq_single_of_mem k (Finset.mem_univ _)]
  · simp [hk]
  · intro j _ ne
    simp [ne]

/-- Every local point extends to the full cycle window. -/
theorem extend (x : Fin (columns.width chunk) → F128) :
    ∃ y : Fin view.logT → F128, subPoint y (columns.offset chunk) (columns.width chunk) = x := by
  refine ⟨fun i => if h : i.val - columns.offset chunk < columns.width chunk then
    x ⟨i.val - columns.offset chunk, h⟩ else 0, ?_⟩
  funext j
  rw [sub_eq]
  simp [position]

/-- Two distinct nonzero entries would occupy opposite faces in a differing bit. -/
theorem uniqueStored (h : ∀ x, 1 < columns.width chunk → columns.mirrorAt data rank x chunk = 0)
    (k l : Fin (2 ^ columns.width chunk - 1)) (hk : columns.stored data rank chunk k = true)
    (hl : columns.stored data rank chunk l = true) : k = l := by
  by_cases wide : 1 < columns.width chunk
  swap
  · have le := Nat.pow_le_pow_right (by decide : 0 < 2) (Nat.le_of_not_lt wide)
    omega
  let a := columns.digitAt data rank chunk
  let b := fun x : Fin (columns.width chunk) → F128 => a (fun j => 1 + x j)
  have ha (x i) : Line 1 (fun t => a (update x i t)) := by
    simpa using digitLine columns data rank chunk (x := update x i) _ (updateLine x i)
  have hb (x i) : Line 1 (fun t => b (update x i t)) := by
    simpa using digitLine columns data rank chunk (x := fun t j => 1 + update x i t j)
      _ (fun j => (Line.const 1 _).add (updateLine x i j))
  have bound (j : Fin (2 ^ columns.width chunk - 1)) : j.val + 1 < 2 ^ columns.width chunk :=
    by omega
  apply Fin.ext
  refine Nat.add_right_cancel (show k.val + 1 = l.val + 1 from ?_)
  apply bits_ext (bound k) (bound l)
  intro i
  by_contra ne
  let x : Fin (columns.width chunk) → F128 := vertex (k.val + 1)
  let y : Fin (columns.width chunk) → F128 :=
    fun j => 1 + vertex (n := columns.width chunk) (l.val + 1) j
  have same : y i = x i := by
    unfold x y vertex bitValue
    cases ek : (k.val + 1).testBit i <;> cases el : (l.val + 1).testBit i <;>
      simp [ek, el, CharTwo.add_self_eq_zero] at ne ⊢
  have zero (z : Fin (columns.width chunk) → F128) (hz : z i = x i) : a z * b z = 0 := by
    obtain ⟨p, hp⟩ := extend columns chunk z
    have mirror := h p wide
    unfold PointerColumns.mirrorAt at mirror
    rw [hp] at mirror
    have target : (∏ j, z j * (1 + z j)) = 0 := by
      apply Finset.prod_eq_zero (Finset.mem_univ i)
      rw [hz]
      unfold x vertex bitValue
      split <;> simp [CharTwo.add_self_eq_zero]
    simpa only [target, add_zero] using mirror
  have bad := faceProduct a b ha hb i (x i) zero x y rfl same
  have byOne : b y = 1 := by
    simp only [b, y, ← add_assoc, CharTwo.add_self_eq_zero, zero_add]
    exact digitVertex columns data rank chunk l hl
  rw [byOne, mul_one, show a x = 1 from digitVertex columns data rank chunk k hk] at bad
  exact one_ne_zero bad

/-- A single selected entry cancels the restored zero weight in characteristic two. -/
theorem digitWeight (v : ℕ) (hv : v < 2 ^ columns.width chunk)
    (encoded : ∀ j, columns.stored data rank chunk j = decide (j.val + 1 = v))
    (x : Fin (columns.width chunk) → F128) :
    columns.digitAt data rank chunk x = cubeWeight x v := by
  unfold PointerColumns.digitAt
  cases v with
  | zero => simp [encoded]
  | succ v =>
    rw [Finset.sum_eq_single_of_mem (⟨v, by omega⟩ : Fin (2 ^ columns.width chunk - 1))
      (Finset.mem_univ _)]
    · simp [encoded]
      rw [add_left_comm, CharTwo.add_self_eq_zero, add_zero]
    · intro j _ ne
      have diff : j.val ≠ v := fun he => ne (Fin.ext he)
      simp [encoded, diff]

/-- A Boolean equality weight times its reflection equals the mirror target. -/
theorem reflected (x : Fin n → F128) (k : ℕ) :
    cubeWeight x k * cubeWeight (fun j => 1 + x j) k = ∏ j, x j * (1 + x j) := by
  unfold cubeWeight
  rw [← Finset.prod_mul_distrib]
  refine Finset.prod_congr rfl fun j _ => ?_
  split
  · rfl
  · rw [CharTwo.sub_eq_add, CharTwo.sub_eq_add, ← add_assoc, CharTwo.add_self_eq_zero,
      zero_add, mul_comm]

/-- The low-bit-first concatenation of bounded digits is in range and splits back. -/
theorem pack (w v : Fin n → ℕ) (hv : ∀ j, v j < 2 ^ w j) :
    let a := ∑ j, 2 ^ Fin.partialSum w j.castSucc * v j
    a < 2 ^ (∑ j, w j) ∧ ∀ j, a / 2 ^ Fin.partialSum w j.castSucc % 2 ^ w j = v j := by
  induction n with
  | zero => simp
  | succ n ih =>
    let b := ∑ j : Fin n, 2 ^ Fin.partialSum (Fin.tail w) j.castSucc * v j.succ
    obtain ⟨hb, split⟩ := ih (Fin.tail w) (Fin.tail v) fun j => hv j.succ
    change b < 2 ^ (∑ j : Fin n, w j.succ) at hb
    have eq : (∑ j, 2 ^ Fin.partialSum w j.castSucc * v j) = v 0 + 2 ^ w 0 * b := by
      rw [Fin.sum_univ_succ, Fin.castSucc_zero, Fin.partialSum_zero, pow_zero, one_mul]
      unfold b
      simp only [Fin.castSucc_succ, Fin.partialSum_succ', pow_add, Finset.mul_sum, mul_assoc]
    have div : (v 0 + 2 ^ w 0 * b) / 2 ^ w 0 = b := by
      rw [Nat.add_mul_div_left _ _ (Nat.two_pow_pos _), Nat.div_eq_of_lt (hv 0), zero_add]
    dsimp only
    rw [eq, Fin.sum_univ_succ w, pow_add]
    constructor
    · rw [mul_comm (2 ^ w 0) (2 ^ ∑ j : Fin n, w j.succ),
        ← Nat.div_lt_iff_lt_mul (Nat.two_pow_pos _), div]
      exact hb
    intro j
    cases j using Fin.cases with
    | zero => simp [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt (hv 0)]
    | succ j =>
      rw [Fin.castSucc_succ, Fin.partialSum_succ', pow_add, ← Nat.div_div_eq_div_mul, div]
      exact split j

/-- Splitting into chunks and concatenating returns a bounded input unchanged. -/
theorem unpack (w : Fin n → ℕ) (a : ℕ) (ha : a < 2 ^ (∑ j, w j)) :
    (∑ j, 2 ^ Fin.partialSum w j.castSucc * (a / 2 ^ Fin.partialSum w j.castSucc % 2 ^ w j)) = a := by
  induction n generalizing a with
  | zero => simp at ha ⊢; omega
  | succ n ih =>
    rw [Fin.sum_univ_succ, Fin.castSucc_zero, Fin.partialSum_zero, pow_zero, one_mul, Nat.div_one]
    simp only [Fin.castSucc_succ, Fin.partialSum_succ', pow_add, ← Nat.div_div_eq_div_mul,
      mul_assoc, ← Finset.mul_sum]
    have bound : a / 2 ^ w 0 < 2 ^ (∑ j, Fin.tail w j) := by
      rw [Nat.div_lt_iff_lt_mul (Nat.two_pow_pos _), mul_comm]
      rw [Fin.sum_univ_succ, pow_add] at ha
      exact ha
    erw [ih (Fin.tail w) _ bound, Nat.mod_add_div]


/-- Vanishing mirrors select one digit, possibly the omitted zero. -/
theorem selected (h : ∀ x, 1 < columns.width chunk → columns.mirrorAt data rank x chunk = 0) :
    ∃ v < 2 ^ columns.width chunk,
      ∀ j, columns.stored data rank chunk j = decide (j.val + 1 = v) := by
  by_cases any : ∃ j, columns.stored data rank chunk j = true
  · obtain ⟨k, hk⟩ := any
    refine ⟨k.val + 1, by omega, fun j => ?_⟩
    rw [Bool.eq_iff_iff, decide_eq_true_eq, Nat.add_right_cancel_iff, Fin.val_inj]
    exact ⟨fun hj => uniqueStored columns data rank chunk h j k hj hk, fun e => e.symm ▸ hk⟩
  · push Not at any
    exact ⟨0, Nat.two_pow_pos _, by simp [any]⟩

/-- The padding sum detects any selected nonzero digit after the mirror check. -/
theorem dead (h : ∀ x, 1 < columns.width chunk → columns.mirrorAt data rank x chunk = 0)
    (pad : columns.paddingAt data rank chunk = 0) (j) :
    columns.stored data rank chunk j = false := by
  by_contra! neStored
  have hj := Bool.eq_true_of_not_eq_false neStored
  unfold PointerColumns.paddingAt at pad
  rw [Finset.sum_eq_single_of_mem j (Finset.mem_univ _)] at pad
  · simp [hj] at pad
  · intro k _ ne
    have absent := mt (fun hk => uniqueStored columns data rank chunk h k j hk hj) ne
    simp [absent]

/-- The omitted-zero convention and concatenation recover the encoded index. -/
theorem decode {a : Fin (2 ^ view.logT)} (enc : columns.Encodes data rank a) :
    columns.decodedCycle data rank = a.val := by
  unfold PointerColumns.decodedCycle
  refine Eq.trans ?_ (unpack columns.width a.val (by rw [columns.total]; exact a.isLt))
  refine Finset.sum_congr rfl fun k _ => congrArg (2 ^ columns.offset k * ·) ?_
  simp only [enc k, decide_eq_true_eq]
  let v := a.val / 2 ^ columns.offset k % 2 ^ columns.width k
  have hv : v < 2 ^ columns.width k := Nat.mod_lt _ (Nat.two_pow_pos _)
  change (∑ j : Fin (2 ^ columns.width k - 1), if j.val + 1 = v then j.val + 1 else 0) = v
  by_cases zero : v = 0
  · simp [zero]
  rw [Finset.sum_eq_single_of_mem (⟨v - 1, by omega⟩ : Fin (2 ^ columns.width k - 1))
    (Finset.mem_univ _)]
  · simp [show v - 1 + 1 = v by omega]
  · intro j _ ne
    exact ite_eq_right (fun he => ne (Fin.ext (by dsimp; omega)))

/-- At a Boolean cycle the product for a valid pointer tests equality with its index. -/
theorem pointerVertex {a : Fin (2 ^ view.logT)} (enc : columns.Encodes data rank a)
    (b : Fin (2 ^ view.logT)) :
    columns.pointerAt data rank (vertex b) = if b.val = a.val then 1 else 0 := by
  let digit (v : ℕ) (k : Fin columns.digits) := v / 2 ^ columns.offset k % 2 ^ columns.width k
  have bound (v k) : digit v k < 2 ^ columns.width k := Nat.mod_lt _ (Nat.two_pow_pos _)
  have eval (k) : columns.digitAt data rank k
      (subPoint (vertex (n := view.logT) b) (columns.offset k) (columns.width k)) =
      if digit a k = digit b k then 1 else 0 := by
    have vertexEq : subPoint (vertex (n := view.logT) b) (columns.offset k) (columns.width k) =
        vertex (digit b k) := by
      funext j
      rw [sub_eq]
      simp [vertex, bitValue, position, digit, Nat.testBit_mod_two_pow, j.isLt,
        Nat.testBit_div_two_pow, add_comm]
    rw [vertexEq, digitWeight columns data rank k _ (bound a k) (enc k),
      weightVertex (bound b k) (bound a k)]
  unfold PointerColumns.pointerAt
  simp only [eval]
  split
  · rename_i h; simp [h]
  · rename_i h
    have diff : ¬ ∀ k, digit a k = digit b k := by
      intro eq
      apply h
      have reconstruct (v : Fin (2 ^ view.logT)) :
          (∑ j, 2 ^ columns.offset j * digit v j) = v.val :=
        unpack columns.width v.val (by rw [columns.total]; exact v.isLt)
      exact (reconstruct b).symm.trans ((Finset.sum_congr rfl fun j _ =>
        congrArg (2 ^ columns.offset j * ·) (eq j).symm).trans (reconstruct a))
    obtain ⟨j, hj⟩ := not_forall.mp diff
    exact Finset.prod_eq_zero (Finset.mem_univ j) (ite_eq_right hj)

end BinaryJoltQed.Piop.Integer.SharedDigits
