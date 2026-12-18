import BinaryJoltQed.Piop.Memory.Bytecode.Statements

/-!
# The coefficient draw of the hosted bytecode batch

If the bytecode read address identity fails, the combined claim holds with probability at most
$2^{-128}$ over the coefficient draw.
-/

namespace BinaryJoltQed.Piop.Memory.Bytecode

open Interactive Interaction OracleComp
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open scoped ENNReal

variable {n : ℕ} {f g : (Fin n → F128) → F128}

/-- Expansion in the coordinate basis of the challenge vector. -/
private def Expands (f : (Fin n → F128) → F128) : Prop :=
  ∀ x, f x = ∑ i, f (Pi.single i 1) * x i

/-- Projection has just one nonzero basis coefficient. -/
private theorem expands_coord (i : Fin n) : Expands (fun x : Fin n → F128 => x i) := by
  intro x
  simp [Pi.single_apply]

/-- The absent coefficient is the zero form. -/
private theorem expands_zero : Expands (fun _ : Fin n → F128 => 0) := by
  intro x
  simp

/-- Add the basis expansions termwise. -/
private theorem Expands.add (hf : Expands f) (hg : Expands g) :
    Expands (fun x => f x + g x) := by
  intro x
  simp only [add_mul, Finset.sum_add_distrib, ← hf x, ← hg x]

/-- Multiplying a form by a fixed table entry scales its expansion. -/
private theorem Expands.mul (a : F128) (hf : Expands f) : Expands (fun x => f x * a) := by
  intro x
  dsimp only
  rw [hf x, Finset.sum_mul]
  exact Finset.sum_congr rfl fun _ _ => mul_right_comm _ _ _

/-- A finite sum of forms expands by exchanging the two finite sums. -/
private theorem expands_sum {ι : Type} [Fintype ι] (forms : (Fin n → F128) → ι → F128)
    (h : ∀ i, Expands (fun x => forms x i)) : Expands (fun x => ∑ i, forms x i) := by
  intro x
  simp only [Finset.sum_mul]
  rw [Finset.sum_comm (s := Finset.univ) (t := Finset.univ) (f := fun j i =>
    forms (Pi.single j 1) i * x j)]
  exact Finset.sum_congr rfl fun i _ => h i x

variable {admitted : Admitted} (native : NativeConfiguration admitted) (occ : Occupancy)

/-- Each named native coefficient selects a fixed coordinate or is absent. -/
private theorem expands_native (name : BytecodeChallenge) :
    Expands (fun x : Fin (17 + n) → F128 => bytecodeCoefficient (nativeCoefficients x) name) := by
  cases name <;> simp only [bytecodeCoefficient, Stages.Memory.Bytecode.coeff,
    Vector.getElem_ofFn, nativeCoefficients] <;> first | apply expands_coord | exact expands_zero

/-- An optional extra draw is zero past the end of the coefficient vector. -/
private theorem expands_added (i : ℕ) :
    Expands (fun x : Fin (17 + n) → F128 => addedCoefficient x i) := by
  unfold addedCoefficient
  split <;> first | apply expands_coord | exact expands_zero

/-- The Advice term is linear for both configurations. -/
private theorem expands_advice : Expands (adviceCoefficient native occ) := by
  unfold adviceCoefficient
  split <;> first | apply expands_added | exact expands_zero

/-- The straddle term is linear for every occupancy. -/
private theorem expands_straddle : Expands (straddleCoefficient native occ) := by
  unfold straddleCoefficient
  split <;> first | apply expands_added | exact expands_zero

/-- Both extra router terms use the same coefficients as the input claim. -/
private theorem expands_router (k : Fin (2 ^ admitted.logKBytecode)) :
    Expands (fun x => routerAddedTable native occ x k) :=
  ((expands_advice native occ).mul _).add ((expands_straddle native occ).mul _)

/-- Each fold is a linear combination of fixed public row values. -/
private theorem expands_fold (points : Points admitted) (k : Fin (2 ^ admitted.logKBytecode))
    (e : Tables.BytecodeGroup) :
    Expands (fun x => configuredFoldTable admitted native occ points x e k) := by
  cases e <;> dsimp only [configuredFoldTable]
  case' router => unfold EvalContext.factorPoint
  all_goals dsimp only [EvalContext.p, EvalContext.aReg, bytecodeContext]
  all_goals
    repeat' with_reducible first
      | apply Expands.add
      | apply expands_router
      | apply Expands.mul
      | apply expands_native

variable (record : ConfiguredInput admitted native occ) (bits : BitTable admitted)

/-- The input claim is homogeneous in the complete vector of bytecode coefficients. -/
private theorem expands_claim : Expands (configuredInputClaim admitted native occ record) := by
  unfold configuredInputClaim inputClaimOf
  dsimp only
  repeat' with_reducible first
    | apply Expands.add
    | apply Expands.mul
    | apply expands_native
    | apply expands_advice
    | apply expands_straddle

/-- The right side of the configured identity at a particular coefficient draw. -/
noncomputable def configuredRowSum (x : Fin (17 + addedDraws native occ) → F128) : F128 :=
  ∑ k, ∑ term, let factors := configuredFactors admitted native occ record.base.points x 1 bits term
    factors.1 k * factors.2 k

/-- In every product only the first factor depends on the coefficients. -/
private theorem expands_rows : Expands (configuredRowSum native occ record bits) := by
  unfold configuredRowSum
  apply expands_sum
  intro k
  apply expands_sum
  rintro (_ | e)
  · simp only [configuredFactors, one_mul]
    apply Expands.mul
    apply Expands.mul
    apply expands_native
  · simp only [configuredFactors, one_mul]
    apply Expands.mul
    apply expands_fold

/-- A false identity survives the coefficient draw except on one hyperplane. -/
theorem coefficient_error (h : ¬ ConfiguredReadAddressIdentity admitted native occ record bits) :
    Pr{let x ← $ᵗ (Fin (17 + addedDraws native occ) → F128)}[
      configuredInputClaim admitted native occ record x = configuredRowSum native occ record bits x]
      ≤ (Fintype.card F128 : ℝ≥0∞)⁻¹ := by
  let difference := fun i => configuredInputClaim admitted native occ record (Pi.single i 1) -
    configuredRowSum native occ record bits (Pi.single i 1)
  have hlinear (x) : configuredInputClaim admitted native occ record x =
      configuredRowSum native occ record bits x ↔ (∑ i, difference i * x i) = 0 := by
    simp only [difference, sub_mul, Finset.sum_sub_distrib, sub_eq_zero,
      ← expands_claim native occ record x, ← expands_rows native occ record bits x]
  have hne : difference ≠ 0 := by
    intro hz
    apply h
    intro x
    exact (hlinear x).mpr (by simp [hz])
  rw [prEvent_congr _ _ _ hlinear]
  exact (Probability.prob_dotProduct_eq_zero_eq_inv_card difference hne).le

end BinaryJoltQed.Piop.Memory.Bytecode
