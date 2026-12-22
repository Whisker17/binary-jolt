import BinaryJoltQed.Piop.Field
import BinaryJoltQed.Piop.Straddle.Proofs.KeyLink.Agreement
import ToMathlib.Algebra.MvPolynomial.SchwartzZippel

/-!
# The pair link against random draws

A key mismatch at a live record makes the difference of the two sides a nonzero polynomial in the
draws. In the coefficients and the record point it has degree at most $m + 1$: one for the
coefficients and at most $m$ for the multilinear record weight. The address is lifted at a bit point $b$, and a
nonzero word lifts to a nonzero multilinear polynomial of degree at most six in $b$.

## Main results

* `card_keyLink_bad_le`: the bad draws of the key link over a finite field at a fixed bit point.
* `card_lift_zero_le`: the bit points at which a nonzero word lifts to zero.
* `card_tableKeyLink_bad_le`: the bad draws of a decoded table's key link.
-/

namespace BinaryJoltQed.Piop.Straddle

open scoped BigOperators
open BinaryJoltQed.Protocol (lift)
open BinaryJoltQed.Piop.VirtualOperands (RecordTable)
open BinaryJoltQed.Verifier.Transcript (F128)

open BinaryJoltQed.Records.PublicTiles (cubeWeight)
open MvPolynomial

section Polynomial

variable {ι F : Type} [Field F]

/-- Count zeros after identifying the verifier's grouped draws with polynomial coordinates. -/
private theorem card_draws_le [Fintype F] [DecidableEq F] [Fintype ι] [DecidableEq ι]
    {D : Type} [Fintype D] (flatten : D ≃ (ι → F)) (p : MvPolynomial ι F)
    {d n : ℕ} (size : Fintype.card ι = n + 1) (degree : p.totalDegree ≤ d)
    {holds : D → Prop} [DecidablePred holds]
    (test : ∀ draw, eval (flatten draw) p = 0 ↔ holds draw) (bad : ¬∀ draw, holds draw) :
    (Finset.univ.filter holds).card ≤ d * Fintype.card F ^ n := by
  have hp : p ≠ 0 := by
    intro h
    exact bad fun draw => (test draw).mp (by rw [h, map_zero])
  have bound := schwartz_zippel_counting p hp (fun _ => Finset.univ) d
    (Fintype.card F) degree (fun _ => le_rfl)
  have count : (Finset.univ.filter holds).card =
      (Finset.univ.filter fun x => eval x p = 0).card :=
    Finset.card_equiv flatten fun draw => by simp only [Finset.mem_filter, Finset.mem_univ, test]
  rw [count]
  simp only [Fintype.piFinset_univ, Finset.prod_const, Finset.card_univ, size, pow_succ,
    ← mul_assoc] at bound
  exact Nat.le_of_mul_le_mul_right bound Fintype.card_pos

/-- The two sides use the same coefficients and record point. The addresses can themselves be
polynomials in the bit point. -/
private noncomputable def keyDifference (logT : ℕ) (T : RecordTable)
    (a : Fin 2 → ι) (u : Fin T.logRecords → ι) (tc rc : ℕ → F)
    (ta ra : ℕ → MvPolynomial ι F) : MvPolynomial ι F :=
  let α := KeyCoefficients.ofVector (fun i => X (a i))
  keyCycleSum logT T (fun j => C (tc j)) ta α (fun i => X (u i)) -
    keyRecordSum T (fun g => C (rc g)) ra α (fun i => X (u i))

private theorem eval_keyDifference (logT : ℕ) (T : RecordTable)
    (a : Fin 2 → ι) (u : Fin T.logRecords → ι) (tc rc : ℕ → F)
    (ta ra : ℕ → MvPolynomial ι F) (x : ι → F) :
    eval x (keyDifference logT T a u tc rc ta ra) = 0 ↔
      KeyLinkAt logT T tc (fun j => eval x (ta j)) rc (fun g => eval x (ra g))
        (KeyCoefficients.ofVector (x ∘ a)) (x ∘ u) := by
  simp only [keyDifference, KeyLinkAt, keyCycleSum, keyRecordSum, pushWeight, RecordTable.push,
    KeyCoefficients.combine, KeyCoefficients.ofVector, cubeWeight, Function.comp_apply,
    map_sub, map_sum, map_mul, map_add, map_prod, apply_ite (eval x), map_zero, map_one,
    eval_X, eval_C, sub_eq_zero]

private theorem keyDifference_degree (logT : ℕ) (T : RecordTable)
    (a : Fin 2 → ι) (u : Fin T.logRecords → ι) (tc rc : ℕ → F)
    (ta ra : ℕ → MvPolynomial ι F) {k : ℕ}
    (ht : ∀ j, (ta j).totalDegree ≤ k) (hr : ∀ g, (ra g).totalDegree ≤ k) :
    (keyDifference logT T a u tc rc ta ra).totalDegree ≤ T.logRecords + (1 + k) := by
  have weight (g : ℕ) :
      (cubeWeight (fun i => X (u i) : Fin T.logRecords → MvPolynomial ι F) g).totalDegree ≤
        T.logRecords := by
    refine (totalDegree_finsetProd _ _).trans ?_
    calc
      _ ≤ ∑ _i : Fin T.logRecords, 1 := by
        refine Finset.sum_le_sum fun i _ => ?_
        split
        · simp
        · exact (totalDegree_sub _ _).trans (by simp)
      _ = T.logRecords := by simp
  have term (c : F) (v : MvPolynomial ι F) (hv : v.totalDegree ≤ k) :
      (X (a 0) * C c + X (a 1) * v).totalDegree ≤ 1 + k := by
    refine (totalDegree_add _ _).trans (max_le ((totalDegree_mul _ _).trans ?_)
      ((totalDegree_mul _ _).trans ?_))
    · simp
    · simpa using hv
  unfold keyDifference keyCycleSum keyRecordSum
  refine (totalDegree_sub _ _).trans (max_le ?_ ?_)
  · refine totalDegree_finsetSum_le fun j _ =>
      (totalDegree_mul _ _).trans (Nat.add_le_add ?_ (term (tc j) _ (ht j)))
    unfold pushWeight RecordTable.push
    refine totalDegree_finsetSum_le fun g _ => ?_
    split
    · exact weight g
    · simp
  · exact totalDegree_finsetSum_le fun g _ =>
      (totalDegree_mul _ _).trans (Nat.add_le_add (weight g) (term (rc g) _ (hr g)))

private theorem lift_degree (b : Fin 6 → ι) (d : BitVec 64) :
    (lift d (fun i => X (b i) : Fin 6 → MvPolynomial ι F)).totalDegree ≤ 6 := by
  unfold lift
  refine totalDegree_finsetSum_le fun i _ => (totalDegree_mul _ _).trans ?_
  have hbit : (if d.getLsbD i.val then (1 : MvPolynomial ι F) else 0).totalDegree = 0 := by
    split <;> simp
  rw [hbit, Nat.add_zero]
  unfold Protocol.eq
  refine (totalDegree_finsetProd _ _).trans ?_
  calc
    _ ≤ ∑ _j : Fin 6, 1 := by
      refine Finset.sum_le_sum fun j _ => (totalDegree_add _ _).trans
        (max_le ((totalDegree_add _ _).trans (by simp)) ?_)
      unfold Protocol.bits
      split <;> simp
    _ = 6 := by simp

private theorem eval_lift (b : Fin 6 → ι) (d : BitVec 64) (x : ι → F) :
    eval x (lift d (fun i => X (b i))) = lift d (x ∘ b) := by
  simp only [lift, Protocol.eq, Protocol.bits, map_sum, map_mul, map_prod, map_add,
    apply_ite (eval x), map_one, map_zero, eval_X, Function.comp_apply]

end Polynomial

/-- **The key link at random draws.** If the trace key at some live record's cycle differs from
the record key, at most $(m + 1)\,|F|^{m+1}$ of the $|F|^{m+2}$ draws of the coefficient pair and
the record point satisfy the key link. -/
theorem card_keyLink_bad_le {F : Type} [Field F] [Fintype F] [DecidableEq F] (logT : ℕ)
    (T : RecordTable) {traceCode traceAddress recordCode recordAddress : ℕ → F}
    (inside : ∀ g < T.live, T.pointer g < 2 ^ logT) (fits : T.live ≤ 2 ^ T.logRecords)
    (bad : ∃ g < T.live, traceCode (T.pointer g) ≠ recordCode g ∨
      traceAddress (T.pointer g) ≠ recordAddress g) :
    (Finset.univ.filter fun draw : (Fin 2 → F) × (Fin T.logRecords → F) =>
        keyCycleSum logT T traceCode traceAddress (KeyCoefficients.ofVector draw.1) draw.2 =
          keyRecordSum T recordCode recordAddress (KeyCoefficients.ofVector draw.1) draw.2).card ≤
      (T.logRecords + 1) * Fintype.card F ^ (T.logRecords + 1) := by
  let flatten := (Equiv.sumArrowEquivProdArrow (Fin 2) (Fin T.logRecords) F).symm
  let p := keyDifference logT T Sum.inl Sum.inr traceCode recordCode
    (fun j => C (traceAddress j)) (fun g => C (recordAddress g))
  refine card_draws_le flatten p (by simp; omega)
    (keyDifference_degree _ _ _ _ _ _ _ _ (k := 0) (by simp) (by simp)) ?_ ?_
  · intro draw
    rw [eval_keyDifference]
    simp only [eval_C]
    rfl
  · intro allDraws
    obtain ⟨g, live, mismatch⟩ := bad
    have agree := keyLink_agrees logT T (traceCode := traceCode) (traceAddress := traceAddress)
      (recordCode := recordCode) (recordAddress := recordAddress) inside fits
      (fun α u => allDraws (![α.kind, α.address], u)) g live
    exact mismatch.elim (fun h => h agree.1) (fun h => h agree.2)

/-- A nonzero word lifts to zero on at most $6\,|F|^5$ of the $|F|^6$ bit points. -/
theorem card_lift_zero_le {d : BitVec 64} (nonzero : d ≠ 0) :
    (Finset.univ.filter fun b : Fin 6 → F128 => lift d b = 0).card ≤
      6 * Fintype.card F128 ^ 5 := by
  refine card_draws_le (Equiv.refl (Fin 6 → F128)) (lift d (fun i => X (id i)))
    (by simp) (lift_degree id d) (fun b => by rw [eval_lift]; rfl) ?_
  intro allBits
  apply nonzero
  refine BitVec.eq_of_getLsbD_eq fun i hi => ?_
  have h := allBits (Protocol.bits (⟨i, hi⟩ : Fin 64))
  rw [Protocol.lift_bits] at h
  change (if d.getLsbD i then (1 : F128) else 0) = 0 at h
  cases hb : d.getLsbD i <;> simp_all

variable {family : Family}

/-- **The pair link at random draws.** If some live record of a valid table points outside the
trace or disagrees with its cycle's key words, at most $(m + 7)\,|F|^{m+7}$ of the $|F|^{m+8}$
draws of the coefficient pair, the bit point and the record point satisfy the key link. -/
theorem card_tableKeyLink_bad_le (logT : ℕ) (table : Table family) (valid : table.Valid)
    (cycles : ℕ → KeyCycle)
    (bad : ∃ g < table.census.live, ∃ pair, table.pairAt g = some pair ∧
      ¬((table.row g).cycle < 2 ^ logT ∧
        KeyAgrees (cycles (table.row g).cycle) pair (table.row g).baseWord)) :
    (Finset.univ.filter fun draw :
        (Fin 2 → F128) × (Fin 6 → F128) × (Fin table.logRecords → F128) =>
        keyCycleSum logT table.records (fun j => (cycles j).code)
            (fun j => lift (cycles j).address draw.2.1) (KeyCoefficients.ofVector draw.1)
            draw.2.2 =
          keyRecordSum table.records table.recordCode (table.recordAddress draw.2.1)
            (KeyCoefficients.ofVector draw.1) draw.2.2).card ≤
      (table.logRecords + 7) * Fintype.card F128 ^ (table.logRecords + 7) := by
  let ι := Fin 2 ⊕ Fin 6 ⊕ Fin table.logRecords
  let b : Fin 6 → ι := fun i => .inr (.inl i)
  let u : Fin table.logRecords → ι := fun i => .inr (.inr i)
  let tail := (Equiv.sumArrowEquivProdArrow (Fin 6) (Fin table.logRecords) F128).symm
  let flatten := ((Equiv.refl (Fin 2 → F128)).prodCongr tail).trans
    (Equiv.sumArrowEquivProdArrow _ _ F128).symm
  let word (d : BitVec 64) : MvPolynomial ι F128 := lift d (fun i => X (b i))
  let address (g : ℕ) : MvPolynomial ι F128 :=
    ((table.pairAt g).map fun pair =>
      word (BitVec.ofNat 64 (8 * (table.row g).baseWord)) +
        word (BitVec.ofNat 64 pair.offset)).getD 0
  have degree (g : ℕ) : (address g).totalDegree ≤ 6 := by
    unfold address
    cases table.pairAt g with
    | none => simp
    | some pair => exact (totalDegree_add _ _).trans (max_le (lift_degree b _) (lift_degree b _))
  have evaluate (x : ι → F128) (g : ℕ) :
      eval x (address g) = table.recordAddress (x ∘ b) g := by
    unfold address Table.recordAddress
    cases table.pairAt g <;> simp [word, eval_lift]
  let p := keyDifference logT table.records Sum.inl u (fun j => (cycles j).code)
    table.recordCode (fun j => word (cycles j).address) address
  refine card_draws_le flatten p (by simp; omega)
    (keyDifference_degree _ _ _ _ _ _ _ _ (fun j => lift_degree b _) degree) ?_ ?_
  · intro draw
    have h := eval_keyDifference logT table.records Sum.inl u (fun j => (cycles j).code)
      table.recordCode (fun j => word (cycles j).address) address (flatten draw)
    simp only [evaluate, word, eval_lift] at h
    exact h
  · intro allDraws
    obtain ⟨g, live, pair, hp, mismatch⟩ := bad
    have agree := tableKey_agrees logT table valid cycles
      (fun α bit r => allDraws (![α.kind, α.address], bit, r)) g live
    exact mismatch ⟨agree.1, agree.2 pair hp⟩

end BinaryJoltQed.Piop.Straddle
