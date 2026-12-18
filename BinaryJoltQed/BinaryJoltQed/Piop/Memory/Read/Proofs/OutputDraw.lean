import BinaryJoltQed.Piop.Memory.Read.Proofs.Comparisons

/-!
# The output challenge

The first draw tests the public output table. When the same draw also batches the
registers, a false claim on either side suffices to bound the probability of passing both.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Memory.Read

open Interactive Matrix OracleComp
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Protocol.EvalContext (mleAt)
open scoped ENNReal

/-- The actual register reads at the input point, in register batching order. -/
def registerValues (config : ReadConfig) (bits : ReadBits config) (claims : ReadInput config) :
    Fin 3 → F128 :=
  ![twoPartValue claims.p claims.r₃ (Tables.rs1 config.widths (readFieldTable bits) config.pub),
    twoPartValue claims.p claims.r₃ (Tables.rs2 config.widths (readFieldTable bits) config.pub),
    twoPartValue claims.p claims.r₃ (Tables.rdPre config.widths (readFieldTable bits) config.pub)]

/-- The three register claims in the order of the register coefficients. -/
def registerClaims {config : ReadConfig} (claims : ReadInput config) : Fin 3 → F128 :=
  ![claims.rs1Value, claims.rs2Value, claims.rdPreValue]

/-- The joint draw costs the larger of the output and register bounds. -/
private theorem output_bound {a : ℕ} (positive : 1 ≤ a) (shapes : List ComparisonShape)
    (P Q : Prop) (u v : Fin 3 → F128) (r : Fin (2 ^ a) → F128)
    (bad : ¬(P ∧ Q ∧ u = v ∧ ∀ k, r k = 0)) :
    letI := outputDrawSampleable a shapes
    Pr{let τ ← $ᵗ (OutputDraw a shapes)}[
      P ∧ Q ∧ registerTest shapes τ u v ∧ mleAt (outputPoint shapes τ) r = 0] ≤
      (a : ℝ≥0∞) / Fintype.card F128 := by
  by_cases zero : ∀ k, r k = 0
  · cases shapes with
    | cons s rest =>
      exact (prEvent_eq_zero_of_forall_not _ _ fun _ h =>
        bad ⟨h.1, h.2.1, h.2.2.1, zero⟩).trans_le bot_le
    | nil =>
      by_cases same : u = v
      · exact (prEvent_eq_zero_of_forall_not _ _ fun _ h =>
          bad ⟨h.1, h.2.1, same, zero⟩).trans_le bot_le
      change Pr{let τ ← $ᵗ ((Fin a → F128) × (Fin 3 → F128))}[
        P ∧ Q ∧ τ.2 ⬝ᵥ u = τ.2 ⬝ᵥ v ∧ mleAt τ.1 r = 0] ≤ _
      apply SampleableType.prEvent_uniformSample_prod_le_of_forall_fst
      intro x
      refine (prEvent_mono _ _ _ fun _ h => h.2.2.1).trans ((prob_dot_eq u v same).trans ?_)
      rw [← one_div]
      exact ENNReal.div_le_div_right (by exact_mod_cast positive) _
  · have bound := prob_mle_zero r zero
    cases shapes with
    | cons s rest =>
      exact (prEvent_mono _ _ _ fun _ h => h.2.2.2).trans bound
    | nil =>
      rw [← SampleableType.prEvent_uniformSample_fst (β := Fin 3 → F128)
        (fun x => mleAt x r = 0)] at bound
      exact (prEvent_mono _ _ _ fun _ h => h.2.2.2).trans bound

variable (config : ReadConfig) {oracle : OracleBundle} {plan : PortPlan}
  (hooks : PortHooks config oracle plan) (bits : ReadBits config) (data : oracle.Data)
  (claims : ReadInput config) (memory : Fin (memoryReads plan) → F128)

/-- The obligations of the batch before any verifier draw. -/
def beforeOutput : Prop :=
  (PortReadsDisjoint config hooks bits data ∧
    claims.ramReadValue = twoPartValue claims.p claims.r₃ (portRamRead config hooks bits data) ∧
    ∀ k, combinedProtectionResidual config hooks bits data claims.p claims.r₃ k = 0) ∧
  FoldedReadsHold config hooks bits data claims.p memory ∧
  registerValues config bits claims = registerClaims claims ∧
  ∀ k, portOutputResidual config hooks bits data claims.p k = 0

/-- The obligations after the output draw, which may also batch the register claims. -/
def afterOutput (τ : OutputDraw config.logKRam (portComparisons plan)) : Prop :=
  (PortReadsDisjoint config hooks bits data ∧
    claims.ramReadValue = twoPartValue claims.p claims.r₃ (portRamRead config hooks bits data) ∧
    ∀ k, combinedProtectionResidual config hooks bits data claims.p claims.r₃ k = 0) ∧
  FoldedReadsHold config hooks bits data claims.p memory ∧
  registerTest (portComparisons plan) τ (registerValues config bits claims) (registerClaims claims) ∧
  mleAt (outputPoint (portComparisons plan) τ) (portOutputResidual config hooks bits data claims.p) = 0

/-- The input fields are exactly the initial obligations. -/
theorem beforeOutput_iff (bitsOf : oracle.Data → ReadBits config) (data : oracle.Data)
    (claims : ReadInput config) (memory : Fin (memoryReads plan) → F128) :
    ConfiguredInputHolds config bitsOf hooks claims memory data ↔
      beforeOutput config hooks (bitsOf data) data claims memory := by
  constructor
  · intro h
    refine ⟨⟨h.activeReads, h.ramRead, h.protectedWrites⟩, h.portReads, ?_, h.outputs⟩
    funext i
    fin_cases i
    · exact h.rs1.symm
    · exact h.rs2.symm
    · exact h.rdPre.symm
  · rintro ⟨⟨active, ram, protectedWrites⟩, reads, registers, outputs⟩
    exact ⟨⟨(congrFun registers 0).symm, (congrFun registers 1).symm,
      (congrFun registers 2).symm, ram, active, reads⟩, protectedWrites, outputs⟩

/-- Every output challenge preserves the true input obligations. -/
theorem afterOutput_keep :
    beforeOutput config hooks bits data claims memory →
      ∀ τ, afterOutput config hooks bits data claims memory τ := by
  rintro ⟨ram, reads, registers, outputs⟩ τ
  refine ⟨ram, reads, ?_, ?_⟩
  · rw [registers]
    generalize portComparisons plan = shapes at τ ⊢
    cases shapes <;> rfl
  · simp only [mleAt, outputs, mul_zero, Finset.sum_const_zero]

/-- A false initial obligation survives the output draw except within the address budget. -/
theorem afterOutput_bound :
    letI := outputDrawSampleable config.logKRam (portComparisons plan)
    ¬beforeOutput config hooks bits data claims memory →
      Pr{let τ ← $ᵗ (OutputDraw config.logKRam (portComparisons plan))}[
        afterOutput config hooks bits data claims memory τ] ≤
        (config.logKRam : ℝ≥0∞) / Fintype.card F128 := by
  intro bad
  exact output_bound (le_trans (by decide : 1 ≤ 5) config.ramBound) (portComparisons plan)
    _ _ (registerValues config bits claims) (registerClaims claims)
    (portOutputResidual config hooks bits data claims.p) bad

end BinaryJoltQed.Piop.Memory.Read
