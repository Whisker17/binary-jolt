import BinaryJoltQed.Piop.Memory.Read.Statements
import BinaryJoltQed.Verifier.CodeCoverage.Proof

/-!
# What the claims of the memory read batch mean for the machine

## Main statements

* `protectedStoresKeep_iff_residual_vanishes`: proof of `ProtectedStoresKeepIffResidualVanishes`.
* `protectedStoresKeep_of_extension_vanishes`: proof of
  `ProtectedStoresKeepOfExtensionVanishes`.
* `protectedWords_keep_of_residual_vanishes`: proof of `ProtectedWordsKeepOfResidualVanishes`.
* `codeWords_keep_of_residual_vanishes`: proof of `CodeWordsKeepOfResidualVanishes`.
* `outputsAgree_iff_residual_vanishes`: proof of `OutputsAgreeIffResidualVanishes`.
* `protection_vanishes_initially_iff`, `outputs_vanish_initially_iff`,
  `protection_carries_at_bit`, `protection_carries_at_cycle`, `outputs_carry_at_bit`,
  `inputHolds_iff_carried`: proofs of the statements that carry the residuals.
* `inputHolds_of_entries`: proof of `InputHoldsOfEntries`.
* `protectedValue_splits`: proof of `ProtectedValueSplits`.
* `configuredProtection_vanishes_initially_iff`, `configuredProtection_carries_at_bit`,
  `configuredProtection_carries_at_cycle`: the combined protection residual.
* `comparisons_vanish_initially_iff`, `comparisons_carry_at_bit`, `portReads_iff_carried`:
  the old words through the bit draws and the port read identity.
* `configuredOutputs_vanish_initially_iff`, `configuredOutputs_carry_at_bit`,
  `configuredInputHolds_iff_carried`: the output residual and the fully restricted claims.
* `portWrites_vanish_initially_iff`, `portWrites_carry_at_bit`, `portWrites_carry_at_cycle`:
  proofs of the statements that carry the port-write residual.
* `portWords_keep_of_residuals_vanish`: proof of `PortWordsKeepOfResidualsVanish`.
-/

namespace BinaryJoltQed.Piop.Memory.Read

open Interactive BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Protocol.EvalContext (mleAt)

noncomputable section

section Restriction

variable {m n count : ℕ}

/-- The protocol's low-first equality weights give ArkLib's table evaluation. -/
private theorem mleAt_eval (x : Fin n → F128) (f : Fin (2 ^ n) → F128) :
    mleAt x f = CompPoly.CMlPolynomialEval.eval (Vector.ofFn f) (Vector.ofFn x) := by
  rw [CompPoly.CMlPolynomialEval.eval_ofFn_eq_MvPolynomial_MLE', MvPolynomial.MLE'_eval]
  refine Finset.sum_congr rfl fun i _ => ?_
  have digits : (Protocol.bits i : Fin n → F128) =
      fun j => ((finFunctionFinEquiv.symm i j : ℕ) : F128) := by
    funext j
    unfold Protocol.bits
    rw [Nat.testBit_eq_decide_div_mod_eq, ← finFunctionFinEquiv_symm_apply_val i j]
    generalize finFunctionFinEquiv.symm i j = b
    fin_cases b <;> simp
  rw [digits, ← eq_eq_eqTilde]
  congr 1
  exact Finset.prod_congr rfl fun _ _ => by ring

/-- An empty prefix evaluates a table at the index of its Boolean completion. -/
private theorem mleAt_empty (b : Fin n → Fin 2) (f : Fin (2 ^ n) → F128) :
    mleAt (prefixPoint (Fin.elim0 : Fin 0 → F128) b) f = f (finFunctionFinEquiv b) := by
  rw [mleAt_eval]
  exact CompPoly.CMlPolynomialEval.eval_ofFn_boolean f b

/-- Boolean completions enumerate all the indices of a table. -/
private theorem all_indices (P : Fin (2 ^ n) → Prop) :
    (∀ b, P (finFunctionFinEquiv b)) ↔ ∀ i, P i :=
  finFunctionFinEquiv.surjective.forall.symm

/-- A full prefix ignores the completion. -/
private theorem prefix_full (p : Fin n → F128) (b : Fin n → Fin 2) : prefixPoint p b = p := by
  funext i
  simp [prefixPoint, i.isLt]

/-- Appending a draw replaces exactly the first unfixed coordinate. -/
private theorem prefix_snoc (p : Fin count → F128) (b : Fin n → Fin 2) (h : count < n)
    (a : F128) :
    prefixPoint (Fin.snoc p a) b = Function.update (prefixPoint p b) ⟨count, h⟩ a := by
  funext i
  rcases lt_trichotomy i.val count with before | current | after
  · have ne : i ≠ ⟨count, h⟩ := fun e => before.ne (congrArg Fin.val e)
    rw [Function.update_of_ne ne]
    simp only [prefixPoint, dite_eq_left before, dite_eq_left (Nat.lt_succ_of_lt before)]
    change Fin.snoc (α := fun _ => F128) p a (Fin.castSucc ⟨i.val, before⟩) = _
    rw [Fin.snoc_castSucc]
  · subst count
    rw [Function.update_self]
    simp [prefixPoint]
    change Fin.snoc (α := fun _ => F128) p a (Fin.last _) = _
    rw [Fin.snoc_last]
  · have ne : i ≠ ⟨count, h⟩ := fun e => after.ne' (congrArg Fin.val e)
    rw [Function.update_of_ne ne]
    simp [prefixPoint, Nat.not_lt.mpr after, Nat.not_lt.mpr after.le]

/-- Vanishing persists under every draw, and a false claim passes at most one draw. -/
private def Carries (before : Prop) (after : F128 → Prop) : Prop :=
  (before → ∀ a, after a) ∧ (¬ before → {a | after a}.Subsingleton)

/-- Two distinct successful draws certify every member of a family of claims. -/
private theorem carries_all {ι : Sort*} {P : ι → Prop} {Q : F128 → ι → Prop}
    (each : ∀ i, Carries (P i) (fun a => Q a i)) :
    Carries (∀ i, P i) (fun a => ∀ i, Q a i) := by
  refine ⟨fun hp a i => (each i).1 (hp i) a, ?_⟩
  intro fails a ha b hb
  by_contra ne
  apply fails
  intro i
  by_contra bad
  exact ne ((each i).2 bad (ha i) (hb i))

/-- An affine function with two distinct roots vanishes everywhere. -/
private theorem affine_zero {f : F128 → F128}
    (line : ∀ x, f x = (1 - x) * f 0 + x * f 1)
    {a b : F128} (ne : a ≠ b) (ha : f a = 0) (hb : f b = 0) (x : F128) : f x = 0 := by
  have product : (a - b) * (f 1 - f 0) = 0 := by
    rw [line a] at ha
    rw [line b] at hb
    linear_combination ha - hb
  have same := sub_eq_zero.mp ((mul_eq_zero.mp product).resolve_left (sub_ne_zero.mpr ne))
  rw [line x, same]
  rw [line a, same] at ha
  linear_combination ha

/-- Boolean completions supply both endpoints of each line through the next coordinate. -/
private theorem carries_mle (p : Fin count → F128) (h : count < n)
    (f : Fin (2 ^ n) → F128) :
    Carries (∀ b, mleAt (prefixPoint p b) f = 0)
      (fun a => ∀ b, mleAt (prefixPoint (Fin.snoc p a) b) f = 0) := by
  let i : Fin n := ⟨count, h⟩
  let line := fun (b : Fin n → Fin 2) (a : F128) => mleAt (prefixPoint (Fin.snoc p a) b) f
  have affine (b) (a) : line b a = (1 - a) * line b 0 + a * line b 1 := by
    simp only [line, prefix_snoc p b h, mleAt_eval]
    exact CompPoly.CMlPolynomialEval.eval_ofFn_update f _ i a
  have endpoint (b : Fin n → Fin 2) (d : Fin 2) :
      prefixPoint (Fin.snoc p (d.val : F128)) b = prefixPoint p (Function.update b i d) := by
    rw [prefix_snoc p b h]
    funext j
    by_cases same : j = i
    · subst j
      simp [i, prefixPoint]
    · rw [Function.update_of_ne same]
      simp only [prefixPoint, Function.update_of_ne same]
  constructor
  · intro zero a b
    have ends (d : Fin 2) : line b d.val = 0 := by
      unfold line
      rw [endpoint]
      exact zero _
    have left : line b 0 = 0 := by simpa using ends 0
    have right : line b 1 = 0 := by simpa using ends 1
    exact (affine b a).trans (by rw [left, right, mul_zero, mul_zero, add_zero])
  · intro fails a ha c hc
    by_contra ne
    apply fails
    intro b
    have atRest := affine_zero (affine b) ne (ha b) (hc b) (prefixPoint p b i)
    simpa only [line, prefix_snoc p b h, i, Function.update_eq_self] using atRest

/-- A scalar multiplying a table evaluation can be absorbed into the table. -/
private theorem scale_mle (c : F128) (x : Fin n → F128) (f : Fin (2 ^ n) → F128) :
    c * mleAt x f = mleAt x (fun i => c * f i) := by
  simp only [mleAt, Finset.mul_sum, mul_left_comm c]

/-- A two-part table can be evaluated one block at a time. -/
private theorem twoPart_left (x : Fin m → F128) (y : Fin n → F128)
    (f : Fin (2 ^ m) → Fin (2 ^ n) → F128) :
    twoPartValue x y f = mleAt x (fun i => mleAt y (f i)) := by
  simp only [twoPartValue, mleAt, Finset.mul_sum, mul_assoc]

/-- The two blocks may also be evaluated in reverse order. -/
private theorem twoPart_right (x : Fin m → F128) (y : Fin n → F128)
    (f : Fin (2 ^ m) → Fin (2 ^ n) → F128) :
    twoPartValue x y f = mleAt y (fun j => mleAt x (fun i => f i j)) := by
  rw [twoPartValue, Finset.sum_comm]
  simp only [mleAt, Finset.mul_sum, mul_assoc, mul_left_comm]

/-- A weighted sum of two extensions extends the same weighted sum of tables. -/
private theorem twoPart_add_scaled (x : Fin m → F128) (y : Fin n → F128)
    (f g : Fin (2 ^ m) → Fin (2 ^ n) → F128) (c : F128) :
    twoPartValue x y f + c * twoPartValue x y g =
      twoPartValue x y (fun i j => f i j + c * g i j) := by
  simp only [twoPartValue, mul_add, Finset.sum_add_distrib, Finset.mul_sum, mul_left_comm c]

/-- Fixing a first-block coordinate carries the claim for each second-block completion. -/
private theorem carries_left {l : ℕ} (p : Fin count → F128) (r : Fin l → F128) (h : count < m)
    (f : Fin (2 ^ m) → Fin (2 ^ n) → F128) :
    Carries (∀ b d, twoPartValue (prefixPoint p b) (prefixPoint r d) f = 0)
      (fun a => ∀ b d, twoPartValue (prefixPoint (Fin.snoc p a) b) (prefixPoint r d) f = 0) := by
  simp only [twoPart_left]
  have each (d : Fin n → Fin 2) :=
    carries_mle p h (fun i => mleAt (prefixPoint r d) (f i))
  refine ⟨fun zero a b d => (each d).1 (fun b => zero b d) a b, ?_⟩
  intro fails a ha c hc
  by_contra ne
  apply fails
  intro b d
  by_contra bad
  exact ne ((each d).2 (fun zero => bad (zero b)) (fun b => ha b d) (fun b => hc b d))

/-- With neither block restricted, the two-part claim tests every entry. -/
private theorem twoPart_empty (f : Fin (2 ^ m) → Fin (2 ^ n) → F128) :
    (∀ b d, twoPartValue (prefixPoint (Fin.elim0 : Fin 0 → F128) b)
      (prefixPoint (Fin.elim0 : Fin 0 → F128) d) f = 0) ↔ ∀ i j, f i j = 0 := by
  simp only [twoPart_left, mleAt_empty]
  refine Iff.trans ?_ (all_indices (fun i => ∀ j, f i j = 0))
  exact forall_congr' fun b => all_indices (fun j => f (finFunctionFinEquiv b) j = 0)

/-- A scalar on a two-part extension scales every entry. -/
private theorem twoPart_scale (x : Fin m → F128) (y : Fin n → F128)
    (f : Fin (2 ^ m) → Fin (2 ^ n) → F128) (c : F128) :
    c * twoPartValue x y f = twoPartValue x y (fun i j => c * f i j) := by
  simp only [twoPart_left, scale_mle]

/-- With no coordinates fixed, vanishing of a table tests every entry. -/
private theorem mle_empty_iff (f : Fin (2 ^ n) → F128) :
    (∀ b, mleAt (prefixPoint (Fin.elim0 : Fin 0 → F128) b) f = 0) ↔ ∀ i, f i = 0 := by
  simp only [mleAt_empty]
  exact all_indices (fun i => f i = 0)

end Restriction

/-- The protected-write residual vanishes on the cube exactly when protected stores keep. -/
theorem protectedStoresKeep_iff_residual_vanishes : ProtectedStoresKeepIffResidualVanishes :=
  fun _ _ => Iff.rfl

/-- If the extension of the protected-write residual vanishes everywhere, protected stores
keep. -/
theorem protectedStoresKeep_of_extension_vanishes : ProtectedStoresKeepOfExtensionVanishes := by
  intro admitted bits vanishes
  apply (protectedStoresKeep_iff_residual_vanishes admitted bits).mp
  exact (twoPart_empty _).mp fun _ _ => vanishes _ _

/-- With one RAM word selected per cycle, a vanishing residual keeps every protected word. -/
theorem protectedWords_keep_of_residual_vanishes : ProtectedWordsKeepOfResidualVanishes :=
  fun _ _ hot vanishes => (Run.protectedStoresKeep_iff _ hot).mp vanishes

/-- After admission, with one RAM word selected per cycle, a vanishing residual keeps every word
that holds code. -/
theorem codeWords_keep_of_residual_vanishes : CodeWordsKeepOfResidualVanishes := by
  intro statement header admitted bits checks hot vanishes row byte word valid small holds cycle bit
  refine protectedWords_keep_of_residual_vanishes admitted bits hot vanishes cycle word
    (Verifier.admitCoversCode statement header admitted ?_ row byte word valid small holds) bit
  change (Verifier.admitChecks statement header).mapError Verifier.VerifierError.admission = _
  rw [checks]
  rfl

/-- The output residual vanishes at every bit point exactly when the outputs agree. -/
theorem outputsAgree_iff_residual_vanishes : OutputsAgreeIffResidualVanishes := by
  intro admitted bits
  simp only [outputResidual, scale_mle]
  constructor
  · intro zero k
    exact (mle_empty_iff _).mp fun _ => zero _ k
  · intro agree p k
    unfold mleAt
    exact Finset.sum_eq_zero fun i _ => mul_eq_zero_of_right _ (agree k i)

/-- With no coordinate fixed, the protected-write residual vanishes exactly when the protection
equation holds. -/
theorem protection_vanishes_initially_iff : ProtectionVanishesInitiallyIff := by
  intro admitted bits
  exact (twoPart_empty _).trans (protectedStoresKeep_iff_residual_vanishes admitted bits)

/-- With no bit coordinate fixed, the output residual vanishes exactly when the outputs agree. -/
theorem outputs_vanish_initially_iff : OutputsVanishInitiallyIff := by
  intro admitted bits
  simp only [OutputsVanishAfter, outputResidual, scale_mle, mle_empty_iff]
  rfl

/-- Fixing one more bit coordinate carries the protected-write residual. -/
theorem protection_carries_at_bit : ProtectionCarriesAtBit := by
  intro admitted bits _ _ p r bound _
  exact carries_left p r bound (protectedResidual (ReadConfig.native admitted) bits)

/-- Fixing one more cycle coordinate carries the protected-write residual. -/
theorem protection_carries_at_cycle : ProtectionCarriesAtCycle := by
  intro admitted bits _ _ p r _ bound
  simp only [ProtectionVanishesAfter, twoPart_right]
  exact carries_all fun _ => carries_mle r bound _

/-- Fixing one more bit coordinate carries the output residual. -/
theorem outputs_carry_at_bit : OutputsCarryAtBit := by
  intro admitted bits _ p bound
  simp only [OutputsVanishAfter, outputResidual, scale_mle]
  exact carries_all fun _ => carries_mle p bound _

/-- With all coordinates fixed, the carried residuals are the input claims. -/
theorem inputHolds_iff_carried : InputHoldsIffCarried := by
  intro admitted claims bits
  simp only [ProtectionVanishesAfter, OutputsVanishAfter, prefix_full, forall_const]
  constructor
  · intro holds
    refine ⟨?_, holds.protectedWrites, holds.outputs⟩
    cases claims
    simp only [trueInputStatement, ReadInput.mk.injEq]
    exact ⟨trivial, trivial, holds.rs1, holds.rs2, holds.rdPre, holds.ramRead⟩
  · rintro ⟨reads, protection, outputs⟩
    exact ⟨congrArg ReadInput.rs1Value reads, congrArg ReadInput.rs2Value reads,
      congrArg ReadInput.rdPreValue reads, congrArg ReadInput.ramReadValue reads,
      protection, outputs⟩

/-- The machine entries make the true read claims lie in the input language. -/
theorem inputHolds_of_entries : InputHoldsOfEntries := by
  intro admitted bits p r keep agree
  have outputs := (outputsAgree_iff_residual_vanishes admitted bits).mpr agree p
  refine ⟨rfl, rfl, rfl, rfl, ?_, outputs⟩
  have zero := (protectedStoresKeep_iff_residual_vanishes admitted bits).mpr keep
  simp only [twoPartValue, zero, mul_zero, Finset.sum_const_zero]

/-- The `ramVal` output is the RAM state plus the protection weight $\gamma_p C(a_{\rm ram})$
times the stored increment. -/
theorem protectedValue_splits : ProtectedValueSplits := by
  intro admitted bits p γp a r
  simp only [trueValues, Tables.protectedRamVal, threePartValue, mul_add,
    Finset.sum_add_distrib, mleAt, twoPartValue]
  rw [Finset.mul_sum _ _ γp, Finset.sum_mul]
  simp only [Finset.mul_sum]
  refine congrArg₂ (· + ·) rfl ?_
  refine Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun i _ =>
    Finset.sum_congr rfl fun j _ => ?_
  unfold readFieldTable fieldTable
  ring

/-- With disjoint write supports the combined protection equation on the cube is
equivalent to the two separate equations. -/
theorem configuredProtection_vanishes_initially_iff :
    ConfiguredProtectionVanishesInitiallyIff := by
  intro config oracle plan hooks bits data disjoint
  simp only [ConfiguredProtectionVanishesAfter, combinedProtectionResidual, portWriteResidual,
    twoPart_add_scaled, twoPart_empty]
  simp only [PortWritesVanishAfter, portWriteResidual, twoPart_scale, twoPart_empty]
  constructor
  · intro zero
    have separate (k : Fin (2 ^ config.logKRam)) (i : Fin 64) (j : Fin (2 ^ config.logT)) :
        protectedResidual config bits i j = 0 ∧
          Tables.protectedMask config.protectedWords k * portWrites config hooks data k i j = 0 := by
      have sum := zero k i j
      rcases disjoint j with native | ports
      · have noNative : protectedResidual config bits i j = 0 := by
          unfold protectedResidual
          dsimp only
          rw [mul_assoc, native i, mul_zero]
        exact ⟨noNative, by rwa [noNative, zero_add] at sum⟩
      · rw [ports k i, mul_zero, add_zero] at sum
        exact ⟨sum, by rw [ports k i, mul_zero]⟩
    exact ⟨fun i j => (separate 0 i j).1, fun k i j => (separate k i j).2⟩
  · rintro ⟨native, ports⟩ k i j
    rw [native, ports, add_zero]

/-- Fixing one more bit coordinate carries the combined protection residual. -/
theorem configuredProtection_carries_at_bit : ConfiguredProtectionCarriesAtBit := by
  intro config oracle plan hooks bits data _ _ p r bound _
  simp only [ConfiguredProtectionVanishesAfter, combinedProtectionResidual,
    portWriteResidual, twoPart_add_scaled]
  exact carries_all fun _ => carries_left p r bound _

/-- Fixing one more cycle coordinate carries the combined protection residual. -/
theorem configuredProtection_carries_at_cycle : ConfiguredProtectionCarriesAtCycle := by
  intro config oracle plan hooks bits data _ _ p r _ bound
  simp only [ConfiguredProtectionVanishesAfter, combinedProtectionResidual,
    portWriteResidual, twoPart_add_scaled]
  simp only [twoPart_right]
  exact carries_all fun _ => carries_all fun _ => carries_mle r bound _

/-- With no bit coordinate fixed the configured output residual vanishes exactly when
the outputs agree, including all port writes. -/
theorem configuredOutputs_vanish_initially_iff : ConfiguredOutputsVanishInitiallyIff := by
  intro config oracle plan hooks bits data
  simp only [ConfiguredOutputsVanishAfter, portOutputResidual, scale_mle, mle_empty_iff]
  rfl

/-- Fixing one more bit coordinate carries the configured output residual. -/
theorem configuredOutputs_carry_at_bit : ConfiguredOutputsCarryAtBit := by
  intro config oracle plan hooks bits data _ p bound
  simp only [ConfiguredOutputsVanishAfter, portOutputResidual, scale_mle]
  exact carries_all fun _ => carries_mle p bound _

/-- Before any bit draw, the comparison residuals test all bits of the recorded old words. -/
theorem comparisons_vanish_initially_iff : ComparisonsVanishInitiallyIff := by
  intro config oracle plan hooks bits data
  simp only [ComparisonsVanishAfter, mle_empty_iff, comparisonResidual, sub_eq_zero]
  rfl

/-- Fixing one more bit coordinate carries the old-word comparisons. -/
theorem comparisons_carry_at_bit : ComparisonsCarryAtBit := by
  intro config oracle plan hooks bits data _ p bound
  unfold ComparisonsVanishAfter
  exact carries_all fun _ => carries_all fun _ => carries_all fun _ =>
    carries_all fun _ => carries_all fun _ => carries_mle p bound _

section Folds

/-- Virtual-only accessors do not change the list of comparison phases. -/
private theorem comparisons_accessors (plan : PortPlan) :
    portComparisons (accessorFamilies plan) = portComparisons plan := by
  induction plan with
  | nil => rfl
  | cons family rest ih =>
    unfold portComparisons accessorFamilies at *
    cases h : family.comparison <;> cases v : family.readsVirtually <;>
      simp [h, v, ih]

/-- The number of comparisons preceding an entry of the accessor list. -/
private def slot (fs : PortPlan) (i : Fin fs.length) :=
  (portComparisons (fs.take i.val)).length

/-- Only a comparing head shifts the remaining slots. -/
private theorem slot_succ (f : PortFamily) (fs : PortPlan) (i : Fin fs.length) :
    slot (f :: fs) i.succ = if f.comparison.isSome then slot fs i + 1 else slot fs i := by
  cases h : f.comparison <;> simp [slot, portComparisons, h]

/-- A comparing entry occupies its own position in the filtered list. -/
private theorem slot_shape (fs : PortPlan) (i : Fin fs.length) (shape : ComparisonShape)
    (hi : (fs.get i).comparison = some shape) :
    (portComparisons fs)[slot fs i]? = some shape := by
  induction fs with
  | nil => exact Fin.elim0 i
  | cons f fs ih =>
    cases i using Fin.cases with
    | zero =>
      change f.comparison = some shape at hi
      simp [slot, portComparisons, hi]
    | succ i =>
      rw [slot_succ]
      have tail := ih i hi
      unfold portComparisons at *
      cases h : f.comparison <;> simp [h, tail, slot] at *

/-- Distinct comparing accessors cannot share a fold. -/
private theorem slot_unique (fs : PortPlan) (i j : Fin fs.length)
    (hi : (fs.get i).comparison.isSome) (hj : (fs.get j).comparison.isSome)
    (same : slot fs i = slot fs j) : i = j := by
  induction fs with
  | nil => exact Fin.elim0 i
  | cons f fs ih =>
    cases i using Fin.cases <;> cases j using Fin.cases
    · rfl
    · change f.comparison.isSome = true at hi
      simp [slot_succ, hi, show slot (f :: fs) 0 = 0 from rfl] at same
    · change f.comparison.isSome = true at hj
      simp [slot_succ, hj, show slot (f :: fs) 0 = 0 from rfl] at same
    · simp only [slot_succ] at same
      split at same <;> exact congrArg Fin.succ (ih _ _ hi hj (by omega))

/-- Summing over comparison slots counts each comparing accessor once. -/
private theorem sum_slots (fs : PortPlan) (g : ℕ → F128) :
    (∑ i : Fin fs.length, if (fs.get i).comparison.isSome then g (slot fs i) else 0) =
      ∑ j : Fin (portComparisons fs).length, g j.val := by
  induction fs generalizing g with
  | nil => rfl
  | cons f fs ih =>
    erw [Fin.sum_univ_succ]
    cases h : f.comparison with
    | none =>
      have rest : portComparisons (f :: fs) = portComparisons fs := by
        simp [portComparisons, h]
      rw [rest]
      simpa [slot_succ, h] using ih g
    | some shape =>
      have rest : portComparisons (f :: fs) = shape :: portComparisons fs := by
        simp [portComparisons, h]
      rw [rest, List.length_cons, Fin.sum_univ_succ]
      simpa [slot_succ, h, show slot (f :: fs) 0 = 0 from rfl] using
        congrArg (g 0 + ·) (ih (fun j => g (j + 1)))

/-- A comparison position indexes the original plan's phases. -/
private theorem position_shape {plan : PortPlan} {i : Fin (accessorCount plan)}
    {shape : ComparisonShape} (hi : ((accessorFamilies plan).get i).comparison = some shape) :
    (portComparisons plan)[comparisonPosition plan i]? = some shape := by
  have found := slot_shape (accessorFamilies plan) i shape hi
  rw [comparisons_accessors] at found
  exact found

/-- A fold vector extended by zero beyond its last coordinate. -/
private def weight {n : ℕ} (w : Fin n → F128) (i : ℕ) := (List.ofFn w).getD i 0

/-- A fold in range reads back its assigned coefficient. -/
private theorem weight_at {n : ℕ} (w : Fin n → F128) (i : Fin n) :
    weight w i.val = w i := by
  simp [weight, i.isLt]

/-- A unit fold isolates exactly the given position. -/
private theorem weight_unit {n j : ℕ} (hj : j < n) (i : ℕ) :
    weight (fun k : Fin n => if k.val = j then 1 else 0) i = if i = j then 1 else 0 := by
  by_cases hi : i < n
  · exact weight_at _ ⟨i, hi⟩
  · rw [weight, List.getD_eq_default _ _ (by simpa using Nat.le_of_not_lt hi),
      ite_eq_right (by omega)]

/-- Even for the empty plan, every vector on the available folds can be drawn. -/
private theorem folds_surjective (a : ℕ) (plan : PortPlan) :
    Function.Surjective (protectionFolds (addressBits := a) plan) := by
  intro w
  cases plan with
  | nil => exact ⟨(0 : F128), funext fun i => Fin.elim0 i⟩
  | cons f fs => exact ⟨(0, 0, w), rfl⟩

/-- There is one target per comparison phase. -/
private theorem targets_length (shapes : List ComparisonShape) (out : ComparisonOutcome shapes) :
    (comparisonTargets shapes out).length = shapes.length := by
  have len (xs : List ComparisonShape) (o : PhasesOutcome xs) :
      (phasesTargets xs o).length = xs.length := by
    induction xs with
    | nil => rfl
    | cons x xs ih => simp [phasesTargets, ih]
  cases shapes with
  | nil => rfl
  | cons s ss => exact len (s :: ss) out

/-- The memory target takes the last fold when present, and contributes zero otherwise. -/
private theorem memory_sum (plan : PortPlan) (w : Fin (foldCount plan) → F128)
    (mem : Fin (memoryReads plan) → F128) :
    (∑ i : Fin (memoryReads plan), weight w ((portComparisons plan).length + i.val) *
      weight mem i.val) = weight w (portComparisons plan).length * weight mem 0 := by
  have size : memoryReads plan = 0 ∨ memoryReads plan = 1 := by
    unfold memoryReads
    split <;> simp
  generalize memoryReads plan = m at mem size ⊢
  rcases size with rfl | rfl
  · simp [weight]
  · simp

/-- The two groups of folds in the target, indexed by accessor and by the bridge. -/
private theorem portTarget_split {a : ℕ} {plan : PortPlan} (draws : PortDraws a plan)
    (mem : Fin (memoryReads plan) → F128) :
    portTarget plan draws mem =
      (∑ i : Fin (accessorCount plan), if ((accessorFamilies plan).get i).comparison.isSome then
        weight (protectionFolds plan draws.2) (comparisonPosition plan i) *
          (comparisonTargets (portComparisons plan) draws.1).getD (comparisonPosition plan i) 0
        else 0) +
      weight (protectionFolds plan draws.2) (portComparisons plan).length * weight mem 0 := by
  let w := protectionFolds plan draws.2
  let zs := comparisonTargets (portComparisons plan) draws.1
  have reindex := sum_slots (accessorFamilies plan) (fun j => weight w j * zs.getD j 0)
  rw [comparisons_accessors] at reindex
  refine Eq.trans ?_ (congrArg₂ (· + ·) reindex.symm (memory_sum plan w mem))
  unfold portTarget
  dsimp only
  rw [targets_length]
  erw [Fin.sum_univ_add (a := (portComparisons plan).length) (b := memoryReads plan)]
  refine congrArg₂ (· + ·) (Finset.sum_congr rfl fun i _ => ?_)
    (Finset.sum_congr rfl fun i _ => ?_)
  · rw [ite_eq_left (show (Fin.castAdd (memoryReads plan) i).val < _ from i.isLt)]
    exact congrArg (· * zs.getD i.val 0) (weight_at w (Fin.castAdd _ i)).symm
  · simp only [Fin.val_natAdd, Nat.not_lt_of_ge (Nat.le_add_right _ _), ite_false,
      Nat.add_sub_cancel_left]
    exact congrArg (· * weight mem i.val) (weight_at w (Fin.natAdd _ i)).symm

end Folds

section Separation

variable {plan : PortPlan}

/-- The fold of one scalar per comparing accessor and the shared virtual read. -/
private def foldReads (plan : PortPlan) (w : Fin (foldCount plan) → F128)
    (values : Fin (accessorCount plan) → F128) (bridge : F128) : F128 :=
  (∑ i : Fin (accessorCount plan), if ((accessorFamilies plan).get i).comparison.isSome then
    weight w (comparisonPosition plan i) * values i else 0) +
    weight w (portComparisons plan).length * bridge

/-- A comparing accessor precedes the optional bridge fold. -/
private theorem position_lt {i : Fin (accessorCount plan)}
    (hi : ((accessorFamilies plan).get i).comparison.isSome) :
    comparisonPosition plan i < (portComparisons plan).length := by
  obtain ⟨shape, hs⟩ := Option.isSome_iff_exists.mp hi
  exact (List.getElem?_eq_some_iff.mp (position_shape (plan := plan) hs)).choose

/-- A unit fold on a comparison recovers that accessor's scalar. -/
private theorem fold_at_comparison (values : Fin (accessorCount plan) → F128) (bridge : F128)
    (i : Fin (accessorCount plan)) (hi : ((accessorFamilies plan).get i).comparison.isSome) :
    foldReads plan (fun j => if j.val = comparisonPosition plan i then 1 else 0)
      values bridge = values i := by
  have bound := position_lt (plan := plan) hi
  have inside : comparisonPosition plan i < foldCount plan :=
    lt_of_lt_of_le bound (Nat.le_add_right _ _)
  unfold foldReads
  rw [weight_unit inside, ite_eq_right bound.ne', zero_mul, add_zero, Finset.sum_eq_single i]
  · rw [ite_eq_left hi, weight_unit inside, ite_eq_left rfl, one_mul]
  · intro j _ ne
    split
    next hj =>
      have diff : comparisonPosition plan j ≠ comparisonPosition plan i :=
        fun same => ne (slot_unique _ _ _ hj hi same)
      rw [weight_unit inside, ite_eq_right diff, zero_mul]
    · rfl
  · simp

/-- When a bridge exists its unit fold kills all the comparisons. -/
private theorem fold_at_bridge (values : Fin (accessorCount plan) → F128) (bridge : F128)
    (hasMemory : 0 < memoryReads plan) :
    foldReads plan (fun j => if j.val = (portComparisons plan).length then 1 else 0)
      values bridge = bridge := by
  have inside : (portComparisons plan).length < foldCount plan :=
    Nat.lt_add_of_pos_right hasMemory
  unfold foldReads
  rw [weight_unit inside, ite_eq_left rfl, one_mul, add_eq_right]
  refine Finset.sum_eq_zero fun i _ => ?_
  split
  next hi => rw [weight_unit inside, ite_eq_right (position_lt (plan := plan) hi).ne, zero_mul]
  · rfl

/-- Arbitrary folds test each comparison and exactly the available memory targets. -/
private theorem foldReads_iff (actual sent : Fin (accessorCount plan) → F128)
    (bridge : F128) (memory : Fin (memoryReads plan) → F128) :
    (∀ w, foldReads plan w actual bridge = foldReads plan w sent (weight memory 0)) ↔
      (∀ i, ((accessorFamilies plan).get i).comparison.isSome → actual i = sent i) ∧
        ∀ j, memory j = bridge := by
  constructor
  · intro folded
    constructor
    · intro i hi
      exact (fold_at_comparison actual bridge i hi).symm.trans
        ((folded _).trans (fold_at_comparison sent _ i hi))
    · intro j
      have pos := Nat.zero_lt_of_lt j.isLt
      have value := (fold_at_bridge actual bridge pos).symm.trans
        ((folded _).trans (fold_at_bridge sent _ pos))
      have index : j.val = 0 := by
        have hj := j.isLt
        unfold memoryReads at hj
        split at hj <;> omega
      rw [← weight_at memory j, index, ← value]
  · rintro ⟨compare, virtual⟩ w
    refine congrArg₂ (· + ·) (Finset.sum_congr rfl fun i _ => ?_) ?_
    · split
      next hi => rw [compare i hi]
      · rfl
    · by_cases present : 0 < memoryReads plan
      · rw [show weight memory 0 = bridge from (weight_at memory ⟨0, present⟩).trans (virtual _)]
      · have out : (List.ofFn w).length ≤ (portComparisons plan).length := by
          rw [List.length_ofFn, foldCount]
          omega
        unfold weight
        rw [List.getD_eq_default _ _ out, zero_mul, zero_mul]

end Separation

section Pairing

variable {κ τ : Type} [Fintype κ] [Fintype τ]

/-- Evaluate a read-address share against a fixed RAM history. -/
private def pairing (history share : κ → τ → F128) :=
  ∑ k, ∑ j, share k j * history k j

/-- The history pairing distributes over families of read shares. -/
private theorem pairing_sum {ι : Type} [Fintype ι] (history : κ → τ → F128)
    (shares : ι → κ → τ → F128) :
    pairing history (fun k j => ∑ i, shares i k j) = ∑ i, pairing history (shares i) := by
  simp only [pairing, Finset.sum_mul]
  rw [Finset.sum_comm (f := fun i k => ∑ j, shares i k j * history k j)]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_comm

/-- Fresh coefficients factor out of a read. -/
private theorem pairing_scale (history share : κ → τ → F128) (c : F128) :
    pairing history (fun k j => c * share k j) = c * pairing history share := by
  simp only [pairing, Finset.mul_sum, mul_assoc]

/-- Comparison and virtual shares contribute additively. -/
private theorem pairing_add (history left right : κ → τ → F128) :
    pairing history (fun k j => left k j + right k j) =
      pairing history left + pairing history right := by
  simp only [pairing, add_mul, Finset.sum_add_distrib]

/-- An inactive accessor contributes nothing. -/
private theorem pairing_ite (history share : κ → τ → F128) (active : Prop) [Decidable active] :
    pairing history (fun k j => if active then share k j else 0) =
      if active then pairing history share else 0 := by
  split <;> simp_all [pairing]

end Pairing

section PortReads

variable {config : ReadConfig} {oracle : OracleBundle} {plan : PortPlan}
  (hooks : PortHooks config oracle plan) (bits : ReadBits config) (data : oracle.Data)
  (p : Fin 6 → F128)

/-- The RAM history evaluated at the shared bit point. -/
private def historyAt (k : Fin (2 ^ config.logKRam)) (j : Fin (2 ^ config.logT)) :=
  mleAt p (fun bit => portRamVal config hooks bits data k bit j)

/-- The comparison part of one accessor's share before multiplication by its fold. -/
private def phaseShare (share : (shape : ComparisonShape) → Fin (2 ^ shape.pointBits) →
    Fin shape.ports → F128) (position : ℕ) :
    (shapes : List ComparisonShape) → ComparisonOutcome shapes → F128
  | [], _ => 0
  | shape :: rest, outcome => comparisonRead share (shape :: rest) outcome position

/-- The actual comparison read of each accessor against the bit-restricted RAM history. -/
private def comparisonReads (out : ComparisonOutcome (portComparisons plan))
    (i : Fin (accessorCount plan)) :=
  pairing (historyAt hooks bits data p) fun k j =>
    phaseShare (fun s x u => hooks.comparedRead i s data x u k j)
      (comparisonPosition plan i) (portComparisons plan) out

/-- The virtual read keeps the bridge weights and sums across all active families. -/
private def bridgeRead :=
  ∑ i : Fin (accessorCount plan), if ((accessorFamilies plan).get i).readsVirtually then
    pairing (historyAt hooks bits data p) (hooks.virtualRead i data) else 0

/-- Multiplying the folded read shares by the history folds the individual reads. -/
private theorem readTable_fold (draws : PortDraws config.logKRam plan) :
    pairing (historyAt hooks bits data p)
        (fun k j => ∑ i, hooks.readTable draws i data k j) =
      foldReads plan (protectionFolds plan draws.2) (comparisonReads hooks bits data p draws.1)
        (bridgeRead hooks bits data p) := by
  let w := protectionFolds plan draws.2
  let hist := historyAt hooks bits data p
  rw [pairing_sum hist (fun i => hooks.readTable draws i data)]
  unfold foldReads bridgeRead
  rw [Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  let share := fun k j => phaseShare (fun s x u => hooks.comparedRead i s data x u k j)
    (comparisonPosition plan i) (portComparisons plan) draws.1
  let fam := (accessorFamilies plan).get i
  change pairing hist (fun k j =>
    (if fam.comparison.isSome then weight w (comparisonPosition plan i) * share k j else 0) +
    (if fam.readsVirtually then weight w (portComparisons plan).length *
      hooks.virtualRead i data k j else 0)) = _
  rw [pairing_add, pairing_ite, pairing_ite, pairing_scale, pairing_scale, mul_ite, mul_zero]
  rfl

/-- Honest messages exist for every suffix of the comparison phases. -/
private theorem phases_exist (shapes : List ComparisonShape) (offset : ℕ) :
    ∃ out, PhasesHonest hooks data p offset shapes out := by
  induction shapes generalizing offset with
  | nil => exact ⟨(0 : Fin 3 → F128), trivial⟩
  | cons shape rest ih =>
    obtain ⟨tail, honest⟩ := ih (offset + 1)
    exact ⟨((0, hooks.target offset shape 0 p data), tail), rfl, honest⟩

/-- There is an honest comparison outcome even when the plan has no phases. -/
private theorem comparisons_exist (shapes : List ComparisonShape) :
    ∃ out, ComparisonsHonest hooks data p shapes out := by
  cases shapes with
  | nil => exact ⟨(), trivial⟩
  | cons shape rest => exact phases_exist hooks data p (shape :: rest) 0

/-- A share as a function of the comparison shape, lane-record index and port. -/
private abbrev Share := (s : ComparisonShape) → Fin (2 ^ s.pointBits) → Fin s.ports → F128

/-- Evaluate a single comparison draw, before the family fold. -/
private def drawShare (s : ComparisonShape) (draw : ComparisonDraw s) (share : Share) : F128 :=
  ∑ x, Protocol.eq draw.1 (Protocol.bits x) * ∑ u, draw.2 u * share s x u

/-- At any listed phase the draw is arbitrary and the honest target is fixed by that draw. -/
private theorem phase_test (test : (Share → F128) → F128 → Prop)
    (shapes : List ComparisonShape) (offset pos : ℕ) (s : ComparisonShape)
    (found : shapes[pos]? = some s) :
    (∀ out, PhasesHonest hooks data p offset shapes out →
      test (fun share => comparisonRead share shapes out pos)
        ((phasesTargets shapes out).getD pos 0)) ↔
    ∀ draw, test (drawShare s draw) (hooks.target (offset + pos) s draw p data) := by
  induction shapes generalizing offset pos with
  | nil => simp at found
  | cons head rest ih =>
    cases pos with
    | zero =>
      simp only [List.getElem?_cons_zero, Option.some.injEq] at found
      subst head
      constructor
      · intro all draw
        obtain ⟨tail, honest⟩ := phases_exist hooks data p rest (offset + 1)
        exact all ((draw, hooks.target offset s draw p data), tail) ⟨rfl, honest⟩
      · intro all out honest
        change test (drawShare s out.1.1) out.1.2
        rw [show out.1.2 = _ from honest.1]
        exact all _
    | succ pos =>
      rw [show offset + (pos + 1) = offset + 1 + pos by omega,
        ← ih (offset + 1) pos (by simpa using found)]
      constructor
      · intro all tail honest
        exact all ((0, hooks.target offset head 0 p data), tail) ⟨rfl, honest⟩
      · intro all out honest
        exact all out.2 honest.2

/-- Test a phase in a complete outcome, which omits the register draw for an empty plan. -/
private theorem comparison_test (test : (Share → F128) → F128 → Prop)
    (shapes : List ComparisonShape) (pos : ℕ) (s : ComparisonShape)
    (found : shapes[pos]? = some s) :
    (∀ out, ComparisonsHonest hooks data p shapes out →
      test (fun share => phaseShare share pos shapes out)
        ((comparisonTargets shapes out).getD pos 0)) ↔
    ∀ draw, test (drawShare s draw) (hooks.target pos s draw p data) := by
  cases shapes with
  | nil => simp at found
  | cons head rest =>
    have phases := phase_test hooks data p test (head :: rest) 0 pos s found
    rw [Nat.zero_add] at phases
    exact phases

/-- Applying the read shares to RAM commutes with evaluation at the bit point. -/
private theorem history_pairing (i : Fin (accessorCount plan)) (s : ComparisonShape)
    (x : Fin (2 ^ s.pointBits)) (u : Fin s.ports) :
    pairing (historyAt hooks bits data p) (hooks.comparedRead i s data x u) =
      mleAt p (comparedHistoryBit config hooks bits data i s x u) := by
  simp only [pairing, historyAt, mleAt, comparedHistoryBit, Finset.mul_sum]
  conv_rhs => rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun k _ => ?_
  conv_rhs => rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => mul_left_comm _ _ _

/-- A phase reads the comparison value of the RAM-selected words. -/
private theorem draw_pairing (i : Fin (accessorCount plan)) (s : ComparisonShape)
    (draw : ComparisonDraw s) :
    pairing (historyAt hooks bits data p)
      (fun k j => drawShare s draw (fun t x u => hooks.comparedRead i t data x u k j)) =
    comparisonValue s draw p (comparedHistoryBit config hooks bits data i s) := by
  simp only [drawShare, comparisonValue, pairing_sum, pairing_scale, history_pairing]

/-- Boolean points and unit port coefficients isolate each lane, record and port. -/
private theorem comparisonValue_iff (s : ComparisonShape)
    (left right : Fin (2 ^ s.pointBits) → Fin s.ports → Fin 64 → F128) :
    (∀ draw, comparisonValue s draw p left = comparisonValue s draw p right) ↔
      ∀ x u, mleAt p (left x u) = mleAt p (right x u) := by
  constructor
  · intro all x u
    have selected := all (Protocol.bits x, fun v => if u = v then 1 else 0)
    simpa [comparisonValue, eq_bits, ite_mul] using selected
  · intro entries draw
    simp only [comparisonValue, entries]

/-- Each comparing accessor's honest target tests its bit-restricted discrepancies. -/
private theorem accessor_test (i : Fin (accessorCount plan)) (s : ComparisonShape)
    (hi : ((accessorFamilies plan).get i).comparison = some s) :
    (∀ out, ComparisonsHonest hooks data p (portComparisons plan) out →
      comparisonReads hooks bits data p out i =
        (comparisonTargets (portComparisons plan) out).getD (comparisonPosition plan i) 0) ↔
      ∀ x u, mleAt p (comparisonResidual config hooks bits data i s x u) = 0 := by
  let test := fun (evaluate : Share → F128) (z : F128) =>
    pairing (historyAt hooks bits data p)
      (fun k j => evaluate (fun t x u => hooks.comparedRead i t data x u k j)) = z
  refine (comparison_test hooks data p test _ _ s (position_shape (plan := plan) hi)).trans ?_
  simp only [test, draw_pairing, PortHooks.target, comparisonValue_iff]
  refine forall_congr' fun x => forall_congr' fun u => ?_
  simp only [mleAt, comparisonResidual, mul_sub, Finset.sum_sub_distrib, sub_eq_zero]
  exact eq_comm

/-- Separating the folds leaves the bridge equation and one test per comparing accessor. -/
private theorem folded_iff_tests (memory : Fin (memoryReads plan) → F128) :
    FoldedReadsHold config hooks bits data p memory ↔
      (∀ i : Fin (accessorCount plan), ((accessorFamilies plan).get i).comparison.isSome →
        ∀ out, ComparisonsHonest hooks data p (portComparisons plan) out →
          comparisonReads hooks bits data p out i =
            (comparisonTargets (portComparisons plan) out).getD (comparisonPosition plan i) 0) ∧
      VirtualReadsHold config hooks bits data p memory := by
  let actual := comparisonReads hooks bits data p
  let sent := fun out (i : Fin (accessorCount plan)) =>
    (comparisonTargets (portComparisons plan) out).getD (comparisonPosition plan i) 0
  let bridge := bridgeRead hooks bits data p
  have split (out : ComparisonOutcome (portComparisons plan))
      (d : ProtectionDraw config.logKRam plan) :
      (∑ k, ∑ j, (∑ i, hooks.readTable (out, d) i data k j) * historyAt hooks bits data p k j) =
          portTarget plan (out, d) memory ↔
        foldReads plan (protectionFolds plan d) (actual out) bridge =
          foldReads plan (protectionFolds plan d) (sent out) (weight memory 0) := by
    rw [portTarget_split, ← readTable_fold hooks bits data p (out, d)]
    rfl
  constructor
  · intro folded
    have tests (out) (honest : ComparisonsHonest hooks data p (portComparisons plan) out) :=
      (foldReads_iff (plan := plan) (actual out) (sent out) bridge memory).mp (by
        intro w
        obtain ⟨d, rfl⟩ := folds_surjective config.logKRam plan w
        exact (split out d).mp (folded (out, d) honest))
    obtain ⟨out, honest⟩ := comparisons_exist hooks data p (portComparisons plan)
    exact ⟨fun i hi o ho => (tests o ho).1 i hi, (tests out honest).2⟩
  · rintro ⟨compare, virtual⟩ ⟨out, d⟩ honest
    apply (split out d).mpr
    exact (foldReads_iff (plan := plan) (actual out) (sent out) bridge memory).mpr
      ⟨fun i hi => compare i hi out honest, virtual⟩ _

end PortReads

/-- At the full bit point the comparisons and the virtual reads give the folded claim. -/
theorem portReads_iff_carried : PortReadsIffCarried := by
  intro config oracle plan hooks bits data p memory
  rw [folded_iff_tests]
  simp only [ComparisonsVanishAfter, prefix_full, forall_const]
  refine and_congr_left' ?_
  constructor
  · intro tests i s hi
    exact (accessor_test hooks bits data p i s hi).mp (tests i (by simp [hi]))
  · intro vanishes i active
    obtain ⟨s, hi⟩ := Option.isSome_iff_exists.mp active
    exact (accessor_test hooks bits data p i s hi).mpr (vanishes i s hi)

/-- The read claims and the fully restricted residuals give the configured input language. -/
theorem configuredInputHolds_iff_carried : ConfiguredInputHoldsIffCarried := by
  intro config oracle bitsOf plan hooks claims memory data
  simp only [ConfiguredProtectionVanishesAfter, ConfiguredOutputsVanishAfter,
    prefix_full, forall_const]
  exact ⟨fun holds => ⟨holds.toConfiguredReadsHold, holds.protectedWrites, holds.outputs⟩,
    fun ⟨reads, protection, outputs⟩ => ⟨reads, protection, outputs⟩⟩

/-- With no coordinate fixed, the port-write residual vanishes exactly when no port write changes
a protected word. -/
theorem portWrites_vanish_initially_iff : PortWritesVanishInitiallyIff := by
  intro config oracle plan hooks data
  simp only [PortWritesVanishAfter, portWriteResidual, twoPart_scale, twoPart_empty]
  rfl

/-- Fixing one more bit coordinate carries the port-write residual. -/
theorem portWrites_carry_at_bit : PortWritesCarryAtBit := by
  intro config oracle plan hooks data _ _ p r bound _
  simp only [PortWritesVanishAfter, portWriteResidual, twoPart_scale]
  exact carries_all fun _ => carries_left p r bound _

/-- Fixing one more cycle coordinate carries the port-write residual. -/
theorem portWrites_carry_at_cycle : PortWritesCarryAtCycle := by
  intro config oracle plan hooks data _ _ p r _ bound
  simp only [PortWritesVanishAfter, portWriteResidual, twoPart_scale]
  simp only [twoPart_right]
  exact carries_all fun _ => carries_all fun _ => carries_mle r bound _

/-- The two protection residuals keep every protected word in the history with the port
writes. -/
theorem portWords_keep_of_residuals_vanish : PortWordsKeepOfResidualsVanish := by
  intro config oracle bitsOf plan hooks data hot native ports cycle k hk bit
  have keep := (Run.protectedStoresKeep_iff config.protectedWords hot).mp native cycle k hk bit
  have mask : (Tables.protectedMask config.protectedWords k : F128) = 1 := by
    have mapped := congrArg (Tables.bitHom (F := F128)) hk
    simpa only [Tables.protectedMask, map_list_sum, List.map_map, Function.comp_def, map_add,
      Tables.map_indicator, map_one] using mapped
  have noWrites (j) : portWrites config hooks data k bit j = 0 := by
    have zero := (portWrites_vanish_initially_iff config oracle plan hooks data).mp ports k bit j
    rwa [mask, one_mul] at zero
  simp only [portRamAt, keep, noWrites, mul_zero, Finset.sum_const_zero]

end

end BinaryJoltQed.Piop.Memory.Read
