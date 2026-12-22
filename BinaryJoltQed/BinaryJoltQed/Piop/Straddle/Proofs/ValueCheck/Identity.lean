import BinaryJoltQed.Piop.Straddle.Proofs.BitMap
import BinaryJoltQed.Piop.Straddle.Proofs.ValueCheck.Tiles
import BinaryJoltQed.Piop.VirtualOperands.Proofs.Discrepancy

/-!
# The value identity and the coefficient step

The true values of the three weights and of the store increment sum to the value polynomial:
the tiles restrict each weight to the live ranks, the push moves the trace weight to the records'
cycles, and the transpose turns the three tables back into each record's output equations.

The verifier accepts only values that sum to zero. When the value polynomial is nonzero, some
accepted value is therefore false. A false store increment value makes the committed functional
false, which the reduction tests. A false trace or old-word value is a nonzero discrepancy of the
registration, which the three coefficients drawn after the values hide for at most $|F|^2$ of
their $|F|^3$ values, whatever the prior value.

## Main results

* `trueFields_total`: the true values sum to the value polynomial.
* `readValues_total`, `readValues_delta`, `trueFields_delta`: the accepted and true values.
* `ValueFields.false_term`, `accepted_values_false`: an accepted value is false.
* `delta_false_committed`: a false increment value is a false committed functional.
* `registeredResidual_eq`, `card_registered_bad_le`: the coefficient step.
-/

namespace BinaryJoltQed.Piop.Straddle

open scoped BigOperators
open BinaryJoltQed.Piop.VirtualOperands
open BinaryJoltQed.Records.PublicTiles

section Ring

variable {F : Type} [CommRing F]

private theorem trace_eq_sum {family : Family} (logT : ℕ) (shape : ValueShape family)
    (w : ValueWitness F) (fits : shape.census.live ≤ 2 ^ shape.logRecords)
    (inside : ∀ i < shape.census.live, w.pointer i < 2 ^ logT)
    (υ : Fin shape.logRecords → F) (θ : Fin family.valueBits → F) :
    (trueFields logT shape w υ θ).trace =
      ∑ g ∈ Finset.range (2 ^ shape.logRecords), ∑ b ∈ Finset.range 64,
        Omega.eval (tileWeights family shape.census υ θ .trace) g b *
          w.sources family.valueSource (w.pointer g) b := by
  dsimp only [trueFields]
  rw [RecordTable.pair_push (T := shape.table w) inside]
  apply Finset.sum_subset (Finset.range_mono fits)
  intro g _ hg
  have absent : shape.census.unrank g = none := by
    cases hu : shape.census.unrank g with
    | none => rfl
    | some p => exact (hg (Finset.mem_range.mpr
        ((shape.census.unrank_isSome_iff g).mp (by simp [hu])))).elim
  apply Finset.sum_eq_zero
  intro b hb
  rw [tileWeights_eval _ fits υ θ _ (Finset.mem_range.mp hb), absent]
  exact zero_mul _

private theorem delta_eq_sum {family : Family} (logT : ℕ) (shape : ValueShape family)
    (w : ValueWitness F) (valid : shape.Valid)
    (υ : Fin shape.logRecords → F) (θ : Fin family.valueBits → F) :
    (trueFields logT shape w υ θ).delta.getD 0 =
      ∑ g ∈ Finset.range (2 ^ shape.logRecords), ∑ i ∈ Finset.range family.outputWidth,
        cubeWeight υ g * cubeWeight θ i *
          (if family = .store ∧ g < shape.ranks then w.committed shape.deltaView g i else 0) := by
  cases family with
  | load => simp [trueFields]
  | store =>
    simp only [trueFields, ite_true, Option.getD_some, deltaReads, List.map_singleton,
      List.sum_singleton, true_and]
    symm
    rw [← Finset.sum_subset (Finset.range_mono valid.2)]
    · apply Finset.sum_congr rfl
      intro g hg
      simp only [ite_eq_left (Finset.mem_range.mp hg)]
      rfl
    · intro g _ hg
      simp [show ¬g < shape.ranks from mt Finset.mem_range.mpr hg]

private theorem component_eq_sum {family : Family} (shape : ValueShape family)
    (fits : shape.census.live ≤ 2 ^ shape.logRecords)
    (υ : Fin shape.logRecords → F) (θ : Fin family.valueBits → F)
    (g : ℕ) (k : Component) (word : ℕ → F) :
    ∑ b ∈ Finset.range 64, Omega.eval (tileWeights family shape.census υ θ k) g b * word b =
      ∑ b ∈ Finset.range 64, ((shape.census.unrank g).map fun p =>
        cubeWeight υ g * backward family (family.pair p.1) (cubeWeight θ) k b).getD 0 * word b := by
  apply Finset.sum_congr rfl
  intro b hb
  rw [tileWeights_eval _ fits υ θ k (Finset.mem_range.mp hb)]

/-- **The value identity.** On a valid table whose live pointers lie in the trace, the true
values of the three weights and of the store increment sum to the value polynomial. -/
theorem trueFields_total {family : Family} (logT : ℕ) (shape : ValueShape family)
    (w : ValueWitness F) (valid : shape.Valid)
    (inside : ∀ i < shape.census.live, w.pointer i < 2 ^ logT)
    (υ : Fin shape.logRecords → F) (θ : Fin family.valueBits → F) :
    (trueFields logT shape w υ θ).total = valuePoly shape w υ θ := by
  have fits := valid.1.trans valid.2
  rw [ValueFields.total, trace_eq_sum logT shape w fits inside, delta_eq_sum logT shape w valid]
  simp only [valuePoly, ValueWitness.residual, mul_add, Finset.sum_add_distrib]
  rw [add_comm, add_right_inj]
  dsimp only [trueFields, ramValue]
  rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro g _
  rw [component_eq_sum shape fits υ θ g .trace (w.sources family.valueSource (w.pointer g)),
      component_eq_sum shape fits υ θ g .low (w.oldWords g 0),
      component_eq_sum shape fits υ θ g .high (w.oldWords g 1)]
  cases h : shape.census.unrank g with
  | none => simp
  | some p =>
    have member : family.pair p.1 ∈ family.pairs := List.get_mem _ _
    simp only [Option.map_some, Option.getD_some, backward, mul_assoc, ← Finset.mul_sum,
      ← mul_add]
    rw [transpose member, Finset.sum_range_succ _ 1, Finset.sum_range_one, add_assoc]

private theorem readValues_spec [DecidableEq F] {family : Family} {values : List F}
    {sent : ValueFields F} (h : readValues family values = some sent) :
    sent.total = 0 ∧ sent.delta.isSome = decide (family = .store) := by
  unfold readValues at h
  split at h <;> try contradiction
  all_goals
    split at h <;> try contradiction
    cases h
    simp_all [ValueFields.total]

/-- Accepted values sum to zero. -/
theorem readValues_total [DecidableEq F] {family : Family} {values : List F}
    {sent : ValueFields F} (h : readValues family values = some sent) : sent.total = 0 := by
  exact (readValues_spec h).1

/-- Accepted values carry an increment value exactly for a store. -/
theorem readValues_delta [DecidableEq F] {family : Family} {values : List F}
    {sent : ValueFields F} (h : readValues family values = some sent) :
    sent.delta.isSome = decide (family = .store) := by
  exact (readValues_spec h).2

/-- The true values carry an increment value exactly for a store. -/
theorem trueFields_delta {family : Family} (logT : ℕ) (shape : ValueShape family)
    (w : ValueWitness F) (υ : Fin shape.logRecords → F) (θ : Fin family.valueBits → F) :
    (trueFields logT shape w υ θ).delta.isSome = decide (family = .store) := by
  cases family <;> rfl

/-- When sent values sum to zero and the true ones do not, a registered value or the increment
value is false. -/
theorem ValueFields.false_term {sent truth : ValueFields F} (accepted : sent.total = 0)
    (false_total : truth.total ≠ 0) :
    (∃ k, sent.discrepancy truth k ≠ 0) ∨ sent.delta ≠ truth.delta := by
  by_contra h
  have same := not_or.mp h
  have agree := fun k => not_ne_iff.mp (fun hk => same.1 ⟨k, hk⟩)
  have ht : truth.trace = sent.trace := sub_eq_zero.mp (agree 0)
  have hl : truth.low = sent.low := sub_eq_zero.mp (agree 1)
  have hh : truth.high = sent.high := sub_eq_zero.mp (agree 2)
  apply false_total
  rw [ValueFields.total, ht, hl, hh, ← not_ne_iff.mp same.2]
  exact accepted

/-- **An accepted value is false** whenever the value polynomial is nonzero at the drawn point. -/
theorem accepted_values_false [DecidableEq F] {family : Family} (logT : ℕ)
    (shape : ValueShape family) (w : ValueWitness F) (valid : shape.Valid)
    (inside : ∀ i < shape.census.live, w.pointer i < 2 ^ logT)
    {υ : Fin shape.logRecords → F} {θ : Fin family.valueBits → F}
    (nonzero : valuePoly shape w υ θ ≠ 0) {values : List F} {sent : ValueFields F}
    (h : readValues family values = some sent) :
    (∃ k, sent.discrepancy (trueFields logT shape w υ θ) k ≠ 0) ∨
      sent.delta ≠ (trueFields logT shape w υ θ).delta :=
  ValueFields.false_term (readValues_total h) <| by
    rw [trueFields_total logT shape w valid inside]
    exact nonzero

/-- A false increment value of an accepted store makes the trace claim's committed functional
false, which the family's reduction tests. -/
theorem delta_false_committed [DecidableEq F] (logT : ℕ) (shape : ValueShape .store)
    (w : ValueWitness F) (υ : Fin shape.logRecords → F) (θ : Fin Family.store.valueBits → F)
    {values : List F} {sent : ValueFields F} (h : readValues .store values = some sent)
    (false_delta : sent.delta ≠ (trueFields logT shape w υ θ).delta) :
    ∃ claim ∈ (traceClaim shape υ θ sent).committed, claim.trueValue w.committed ≠ claim.value := by
  have present := readValues_delta h
  obtain ⟨d, hd⟩ := Option.isSome_iff_exists.mp (show sent.delta.isSome from present)
  refine ⟨⟨deltaReads .store shape (cubeWeight υ) θ, d⟩, ?_, ?_⟩
  · simp [traceClaim, hd]
  · intro he
    exact false_delta (hd.trans (congrArg some he.symm))

/-- **The registered residual** is the combination of the three discrepancies under the trace
coefficient and the two lane coefficients. -/
theorem registeredResidual_eq {family : Family} (logT : ℕ) (shape : ValueShape family)
    (w : ValueWitness F) (υ : Fin shape.logRecords → F) (θ : Fin family.valueBits → F)
    (sent : ValueFields F)
    (checked : validate shape.logRecords [traceClaim shape υ θ sent] = .ok ()) (χ : Fin 3 → F) :
    registeredResidual logT shape w υ θ sent checked χ =
      ∑ k, χ k * sent.discrepancy (trueFields logT shape w υ θ) k := by
  let r : Registered F :=
    ⟨shape.table w, ⟨[traceClaim shape υ θ sent], checked⟩, fun _ => χ 0⟩
  have trace : residual logT w.sources r.gathers =
      χ 0 * ((trueFields logT shape w υ θ).trace - sent.trace) := by
    rw [residual_register, Registered.combination]
    simp only [r, List.length_singleton, Fin.sum_univ_one, List.get_eq_getElem, Fin.val_zero,
      List.getElem_cons_zero, MixedClaim.discrepancy, traceSum_traceClaim]
    rfl
  unfold registeredResidual
  rw [Fin.sum_univ_three]
  change residual logT w.sources r.gathers + _ = _
  rw [trace, add_assoc]
  simp only [ramEndpoints, List.zipWith, List.sum_cons, List.sum_nil, add_zero]
  rfl

end Ring

section Field

variable {F : Type} [Field F] [Fintype F] [DecidableEq F]

/-- **The coefficient step.** When a registered value is false, at most $|F|^2$ of the $|F|^3$
coefficient vectors make the prior value plus the registered residual vanish. This is the linear
loss of one charged to the gather draw. -/
theorem card_registered_bad_le {family : Family} (logT : ℕ) (shape : ValueShape family)
    (w : ValueWitness F) (υ : Fin shape.logRecords → F) (θ : Fin family.valueBits → F)
    (sent : ValueFields F)
    (checked : validate shape.logRecords [traceClaim shape υ θ sent] = .ok ())
    (hfalse : ∃ k, sent.discrepancy (trueFields logT shape w υ θ) k ≠ 0) (prior : F) :
    (Finset.univ.filter fun χ : Fin 3 → F =>
      prior + registeredResidual logT shape w υ θ sent checked χ = 0).card ≤
        Fintype.card F ^ 2 := by
  simp_rw [registeredResidual_eq]
  exact card_badChallenges_le prior _ hfalse

end Field

end BinaryJoltQed.Piop.Straddle
