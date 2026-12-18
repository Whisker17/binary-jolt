import BinaryJoltQed.Piop.Router.Slots.Proofs.Interpolation

/-!
# Proofs of the identity, the meaning of the languages and the record of the router slots batch

## Main results

* `routing_identity`: proof of `RoutingIdentity`.
* `slotResidual_at_point`: proof of `SlotResidualAtPoint`.
* `inputLanguage_iff_spartanOuter_output`: proof of `InputLanguageIffSpartanOuterOutput`.
* `outputLanguage_iff_openings`: proof of `OutputLanguageIffOpenings`.
* `updateOutput_keeps_record`: proof of `UpdateOutputKeepsRecord`.
-/

namespace BinaryJoltQed.Piop.Router.Slots

open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Protocol
open BinaryJoltQed.Verifier.Stages.Router

/-- RV64I reads just the trace oracle and has no straddle records. -/
private def baseTables (adm : Admitted) :
    MachineTables (domain := adm) ⟨bitsOracle adm, id⟩ where
  configuration := .rv64i
  widths := adm.widths
  pub := adm.pub
  lowestAddress := adm.lowestAddress.toBitVec
  protectedWords := adm.protectedWords
  records _ := []

/-- With no records, the Variant counts and all extra RAM increments vanish. -/
private theorem base_source (adm : Admitted) (bits : BitTable adm) (r : Tables.LaneRouter)
    (s : Fin (2 ^ Constraints.Run.sourceBits false r)) (j : Fin (2 ^ adm.logT)) :
    Constraints.Run.source adm.widths (fieldTable bits) [] adm.pub false false r s j =
      Tables.source adm.widths (fieldTable bits) adm.pub r (Fin.cast (by cases r <;> rfl) s) j := by
  cases r with
  | variant =>
    simp [Constraints.Run.source, Constraints.Run.familyCount, Rv64i.StraddleRecord.recordsAt]
    rfl
  | memory =>
    have bound : s.val < 128 := s.isLt
    have read : Constraints.Run.ramRead adm.widths (fieldTable bits) [] adm.pub =
        Tables.ramRead adm.widths (fieldTable bits) adm.pub := by
      funext i t
      simp [Constraints.Run.ramRead, Tables.ramRead, Constraints.Run.ramVal,
        Constraints.Run.recordIncrement, Rv64i.StraddleRecord.recordsAt]
    have word : s.val / 64 = 0 ∨ s.val / 64 = 1 := by omega
    rcases word with h | h <;>
      simp [Constraints.Run.source, Tables.source, Tables.slice, Tables.ofBool, h, read,
        CharTwo.add_self_eq_zero]
  | shift | compare | branch => rfl

/-- The configured tensor uses exactly the canonical RV64I entries when occupancy is false. -/
private theorem base_entries (ctx : Routes.Context) (r : Tables.LaneRouter) :
    routeEntries .rv64i ctx false r = Routes.canonical ctx r := by
  simp only [routeEntries, Bool.false_and, Bool.false_eq_true, ↓reduceIte,
    Routes.Configured.canonical_rv64i]

/-- The configured witness specializes to the routed inputs of Spartan's outer Sum-check. -/
private theorem base_witness (adm : Admitted) (bits : BitTable adm) :
    (baseTables adm).witness false bits = SpartanOuter.routedInputs adm bits := by
  funext c j
  unfold MachineTables.witness Constraints.Run.routedWitness SpartanOuter.routedInputs
    Tables.routedWitness
  apply congrArg (· + _)
  refine Finset.sum_congr rfl fun r _ => ?_
  simp only [baseTables, canonicalRoutes, base_entries, Routes.laneRoute]
  change (∑ s, ∑ h, _ * Constraints.Run.source adm.widths (fieldTable bits) [] adm.pub
    false false r s j * _) = _
  simp only [base_source]
  cases r <;> rfl

/-- The base geometry never uses the extra Memory coordinate. -/
private theorem base_source_slot (r : Router) (i : Fin (sourceBits false r)) :
    sourceSlot false r i = r.toLane.sourceSlot (Fin.cast (by cases r <;> rfl) i) := by
  have hi : i.val < r.toLane.sourceBits := by cases r <;> exact i.isLt
  exact dite_eq_left hi

/-- The complement of the two slot maps gives the verifier's idle factor. -/
private theorem base_idle (ctx : EvalContext F128) (r : Router) :
    idleWeight false r ctx.x = ctx.idle r.toLane := by
  let unused := Finset.univ.filter fun j : Fin slotCount =>
    ¬ ((∃ i, sourceSlot false r i = j) ∨ (∃ i, selectSlot r i = j))
  have slots : unused.image Fin.val = (Exec.idleSlots r).toFinset := by
    unfold unused
    cases r <;> decide
  have distinct : (Exec.idleSlots r).Nodup := by cases r <;> decide
  calc
    _ = ∏ j ∈ unused, (1 + ctx.x j) := by
      simp only [idleWeight, unused, Finset.prod_filter, ite_not]
    _ = ∏ j ∈ unused.image Fin.val, (1 + EvalContext.coord ctx.x j) := by
      rw [Finset.prod_image Fin.val_injective.injOn]
      exact Finset.prod_congr rfl fun j _ => by rw [EvalContext.coord, dite_eq_left j.isLt]
    _ = _ := by
      rw [slots, List.prod_toFinset _ distinct]
      cases r <;> simp [Exec.idleSlots, Protocol.Router.toLane, EvalContext.idle,
        Fin.prod_univ_succ, mul_assoc]

/-- The public context at which the executable stage evaluates the route weights. -/
private noncomputable def weightContext (adm : Admitted) (row : Fin 6 → F128)
    (coeff : Fin 2 → F128) (x : Fin slotCount → F128) : EvalContext F128 where
  logT := adm.logT
  widths := adm.widths
  dims := adm.dims
  pub := adm.pub
  inputRam := adm.inputRam
  protectedWords := adm.protectedWords
  lowestAddress := adm.lowestAddress.toBitVec
  encoded := adm.encoded
  pcRange := adm.pcRange
  θ := Protocol.Encoding.theta
  ρ₁ := row
  laneA := coeff 0
  laneB := coeff 1
  x := x
  τ := 0
  r₁ := 0
  r₃ := 0
  τOut := 0
  aRam := 0
  r₄ := 0
  r₅ := 0
  aBc := 0
  r₆ := 0
  γRead := 0
  γProtect := 0
  γRamVal := 0
  γBc := 0
  γRamRa := 0
  δ := 0
  μ := 0

/-- The closed-form evaluator and the configured tensor give the same public weight. -/
private theorem base_weight (adm : Admitted) (row : Fin 6 → F128) (coeff : Fin 2 → F128)
    (x : Fin slotCount → F128) (r : Router) :
    (NativeRouting.base adm).routeWeight row coeff x r =
      (NativeRouting.configured (baseTables adm) false).routeWeight row coeff x r := by
  let ctx := weightContext adm row coeff x
  let pts := Verifier.Stages.Router.Slots.points (Array.ofFn x) (Array.ofFn row) (coeff 0) (coeff 1)
  have exec := Weights.routeWeights_eq pts rfl adm.widths adm.lowestAddress.toNat r
  have spec := Weights.routeWeight_points (pts := pts) (ctx := ctx)
    (routes := Routes.canonical ⟨adm.widths, adm.lowestAddress.toNat⟩) rfl rfl rfl rfl rfl rfl r
  refine (exec.trans spec).trans ?_
  rw [EvalContext.routeWeight, ← base_idle]
  apply congrArg (idleWeight false r ctx.x * ·)
  simp only [baseTables, canonicalRoutes, base_entries]
  simp only [Bytecode.Configuration.rv64i, base_source_slot]
  cases r <;> rfl

/-- All three fields used by the slot protocol agree with the unoccupied RV64I routing. -/
private theorem base_eq_configured (adm : Admitted) :
    NativeRouting.base adm = NativeRouting.configured (baseTables adm) false := by
  have factors : (NativeRouting.base adm).factorTriple =
      (NativeRouting.configured (baseTables adm) false).factorTriple := by
    funext point bits
    simp only [NativeRouting.configured, base_witness]
    rfl
  have weights := funext fun row => funext fun coeff => funext fun x =>
    funext (base_weight adm row coeff x)
  have folds : (NativeRouting.base adm).foldTable =
      (NativeRouting.configured (baseTables adm) false).foldTable := by
    funext bits cyclePoint r s h
    simp only [NativeRouting.base, NativeRouting.configured, Tables.routerFold]
    refine Finset.sum_congr rfl fun j _ => ?_
    exact congrArg (fun value => cycleWeight cyclePoint j *
      (value * Tables.select adm.widths (fieldTable bits) adm.pub r.toLane h j))
      (base_source adm bits r.toLane s j).symm
  exact congr (congr (congrArg (NativeRouting.mk (domain := adm) (bundle := bitsOracle adm)
    .rv64i) factors) weights) folds

/-- The paper's identity for batch 2a holds for the base routing on every Boolean witness table. -/
theorem routing_identity : RoutingIdentity := by
  intro adm
  rw [base_eq_configured]
  exact configured_initial (baseTables adm) false

/-- For the base routing, with every slot coordinate fixed, the summand is the value of the
verifier's final check. -/
theorem slotResidual_at_point : SlotResidualAtPoint := by
  intro adm
  rw [base_eq_configured]
  exact configured_terminal (baseTables adm) false

/-- The input language is the output language of Spartan's outer Sum-check, read through
`inputOfOuter`. -/
theorem inputLanguage_iff_spartanOuter_output : InputLanguageIffSpartanOuterOutput := by
  intro adm outer bits
  have point : (inputOfOuter adm outer).outerPoint = outer.1 := by
    apply Subtype.ext
    have length := outer.1.property
    simp only [Input.outerPoint, inputOfOuter]
    apply List.ext_getElem
    · simp only [List.length_append, List.length_ofFn]
      omega
    intro i hi _
    by_cases h : i < 6
    · rw [List.getElem_append_left (by simpa using h), List.getElem_ofFn]
    · rw [List.getElem_append_right (by simp; omega), List.getElem_ofFn]
      simp only [List.length_ofFn, Nat.add_sub_of_le (Nat.le_of_not_lt h)]
  change outer.2 = SpartanOuter.factorTripleAt adm outer.1 bits ↔
    outer.2 = SpartanOuter.factorTripleAt adm (inputOfOuter adm outer).outerPoint bits
  rw [point]

/-- Low-first integer indexing and ArkLib's Boolean indexing give the same multilinear extension. -/
private theorem mleAt_eq_eval {n : ℕ} (x : Fin n → F128) (table : (Fin n → Fin 2) → F128) :
    EvalContext.mleAt x (fun k => table (finFunctionFinEquiv.symm k)) =
      MvPolynomial.eval x (MvPolynomial.MLE table) := by
  rw [MvPolynomial.MLE_eval, EvalContext.mleAt, ← Equiv.sum_comp finFunctionFinEquiv]
  refine Finset.sum_congr rfl fun b _ => ?_
  rw [Equiv.symm_apply_apply, index_bits, Protocol.eq_eq_eqTilde]
  exact congrArg (· * table b) (MvPolynomial.eqPolynomial_symm _ _)

/-- The machine opening reindexes the Boolean fold table by its low-first integer index. -/
private theorem opening_fold (ctx : EvalContext F128)
    (bits : Fin (2 ^ ctx.logT) → Fin 256 → F128) (r : Router)
    (x : Fin (r.toLane.sourceBits + r.toLane.selectBits) → F128) :
    Protocol.openingValue ctx bits x (Verifier.Stages.Router.Slots.foldId r) =
      MvPolynomial.eval x (MvPolynomial.MLE
        (Protocol.BooleanTable.ofTwo r.toLane.sourceBits r.toLane.selectBits
          (Tables.routerFold ctx.widths bits ctx.pub (cycleWeight ctx.r₁) r.toLane)).eval) := by
  unfold Protocol.openingValue
  exact (dite_eq_left rfl).trans (mleAt_eq_eval x _)

/-- The output language says that each fold is the machine model's opening of its router fold. -/
theorem outputLanguage_iff_openings : OutputLanguageIffOpenings := by
  intro adm ctx hPublic output bits hCycle
  apply forall_congr'
  intro r
  apply iff_of_eq
  apply congrArg (output.claims.folds r = ·)
  rw [opening_fold]
  have ht := hPublic.logT
  have hw := hPublic.widths
  have hp := hPublic.pub
  cases ctx
  dsimp only at ht hw hp hCycle ⊢
  subst ht
  subst hw
  cases eq_of_heq hp
  simp only [Fin.cast_eq_self] at hCycle
  subst hCycle
  simp only [NativeRouting.foldValue, NativeRouting.base, Bytecode.Configuration.rv64i,
    base_source_slot]
  cases r <;> rfl

/-- The record after the batch keeps the upstream record whole. -/
theorem updateOutput_keeps_record : UpdateOutputKeepsRecord := by
  exact fun _ _ _ _ => ⟨rfl, rfl⟩

end BinaryJoltQed.Piop.Router.Slots
