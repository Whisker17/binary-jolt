import BinaryJoltQed.Piop.Memory.Read.Proofs.OutputDraw
import BinaryJoltQed.Piop.Memory.Read.Proofs.RamTest
import BinaryJoltQed.Piop.Memory.Read.Proofs.Rounds

/-! The claims before and after each batching draw. -/

noncomputable section

namespace BinaryJoltQed.Piop.Memory.Read

open Interactive Interaction Sumcheck Matrix
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Protocol.EvalContext (mleAt)
open PFunctor FreeM OracleComp
open scoped ENNReal NNReal

attribute [local instance] fieldComparison lawfulFieldComparison

section Challenges

/-- Untouched claims share the error of the tested claim. -/
private theorem keep_bound {C : Type} [SampleableType C] {P R : Prop} {Q : C → Prop}
    {ε : ℝ≥0∞} (bound : ¬P → Pr{let x ← $ᵗ C}[Q x] ≤ ε) (bad : ¬(P ∧ R)) :
    Pr{let x ← $ᵗ C}[Q x ∧ R] ≤ ε := by
  by_cases hp : P
  · exact (prEvent_eq_zero_of_forall_not _ _ fun _ h => bad ⟨hp, h.2⟩).trans_le bot_le
  exact (prEvent_mono _ _ _ fun _ h => h.1).trans (bound hp)

variable (config : ReadConfig) {oracle : OracleBundle} {plan : PortPlan}
    (hooks : PortHooks config oracle plan) (bitsOf : oracle.Data → ReadBits config)
    (data : oracle.Data) (claims : ReadInput config) (memory : Fin (memoryReads plan) → F128)
    (M : List F128 → Prop)

/-- At the first draw the mirror predicate still refers to the empty prefix. -/
theorem output_step {X : Type} {q : OracleProtocolSpec} [Choreo.HasUniformChallenges q]
    {k : OutputDraw config.logKRam (portComparisons plan) →
      Choreo .oracle (.base oracle) oracle Unit Unit X q}
    {Q : X → Prop}
    {err : ChallengeNode oracleRoles (OracleProtocolSpec.challenge
      (OutputDraw config.logKRam (portComparisons plan)) q) → ℝ≥0∞}
    (cost : err ⟨.inl ⟨⟩, rfl⟩ = (config.logKRam : ℝ≥0∞) / Fintype.card F128)
    (next : ∀ τ, Certificate (k τ) data data
      (afterOutput config hooks (bitsOf data) data claims memory τ ∧ M []) Q
      (errChild oracleRoles err τ)) :
    letI := outputDrawSampleable config.logKRam (portComparisons plan)
    Certificate (.challenge _ k) data data
      (ConfiguredInputHolds config bitsOf hooks claims memory data ∧ M []) Q err := by
  let _ := outputDrawSampleable config.logKRam (portComparisons plan)
  rw [beforeOutput_iff config hooks bitsOf]
  refine Certificate.challenge _ ?_ ?_ next
  · exact fun h τ => ⟨afterOutput_keep config hooks _ data claims memory h.1 τ, h.2⟩
  · rw [cost]
    exact keep_bound (afterOutput_bound config hooks _ data claims memory)

/-- The RAM equation awaits protection. The other members have already been tested. -/
def beforeProtection (τ : Fin config.logKRam → F128) (γ : Fin 3 → F128)
    (out : ComparisonOutcome (portComparisons plan)) : Prop :=
  ramPremise config hooks (bitsOf data) data claims memory out ∧
    (γ ⬝ᵥ registerValues config (bitsOf data) claims = γ ⬝ᵥ registerClaims claims ∧
      mleAt τ (portOutputResidual config hooks (bitsOf data) data claims.p) = 0) ∧
    (PortReadsDisjoint config hooks (bitsOf data) data ∧
      ComparisonsHonest hooks data claims.p _ out) ∧ M []

/-- The universal quantifier in the folded claim ranges over outcomes and protection draws. -/
private theorem folded_split :
    FoldedReadsHold config hooks (bitsOf data) data claims.p memory ↔
      ∀ out, ComparisonsHonest hooks data claims.p _ out →
        ∀ d, foldGap config hooks (bitsOf data) data claims.p memory out d = 0 := by
  simp only [FoldedReadsHold, Prod.forall, foldGap, sub_eq_zero]
  exact ⟨fun h out honest d => h out d honest, fun h out d honest => h out honest d⟩

/-- Restrict the folded claim to the comparison outcomes that the verifier has seen. -/
theorem comparisons_step (τ : OutputDraw config.logKRam (portComparisons plan)) :
    letI := comparisonsUniformChallenges (portComparisons plan)
    Certificate (comparisonsProtocol oracle hooks.target claims.p (portComparisons plan) ())
      data data (afterOutput config hooks (bitsOf data) data claims memory τ ∧ M [])
      (fun out => beforeProtection config hooks bitsOf data claims memory M
        (outputPoint _ τ) (registerCoefficients _ τ out) out)
      (comparisonsError (portComparisons plan)) := by
  let _ := comparisonsUniformChallenges (portComparisons plan)
  let fixed := (PortReadsDisjoint config hooks (bitsOf data) data ∧
      claims.ramReadValue = twoPartValue claims.p claims.r₃
        (portRamRead config hooks (bitsOf data) data) ∧
      ∀ k, combinedProtectionResidual config hooks (bitsOf data) data claims.p claims.r₃ k = 0) ∧
    mleAt (outputPoint _ τ) (portOutputResidual config hooks (bitsOf data) data claims.p) = 0 ∧ M []
  refine (comparison_certificate hooks data claims.p _ τ fixed
    (registerValues config (bitsOf data) claims) (registerClaims claims)
    (fun d out => foldGap config hooks (bitsOf data) data claims.p memory out d)
    (foldGap_form config hooks (bitsOf data) data claims.p memory)).congr ?_ ?_
  · rw [afterOutput, folded_split]
    exact ⟨fun ⟨⟨a, b, c, d⟩, e⟩ => ⟨⟨a, d, e⟩, b, c⟩,
      fun ⟨⟨a, d, e⟩, b, c⟩ => ⟨⟨a, b, c, d⟩, e⟩⟩
  · intro out
    exact ⟨fun ⟨⟨⟨a, b, c⟩, d, e⟩, f, g, h⟩ => ⟨⟨b, g, c⟩, ⟨h, d⟩, ⟨a, f⟩, e⟩,
      fun ⟨⟨b, g, c⟩, ⟨h, d⟩, ⟨a, f⟩, e⟩ => ⟨⟨⟨a, b, c⟩, d, e⟩, f, g, h⟩⟩

variable (τ : Fin config.logKRam → F128) (γ : Fin 3 → F128)
    (out : ComparisonOutcome (portComparisons plan))

/-- Equality of all three member sums is the conjunction tested by the batching draw. -/
private theorem sums_eq_iff (d : ProtectionDraw config.logKRam plan) :
    readSums config hooks (bitsOf data) data claims.p claims.r₃ τ γ (out, d) =
      portTargets γ claims.rs1Value claims.rs2Value claims.rdPreValue claims.ramReadValue
        (out, d) memory ↔
    ramTest config hooks (bitsOf data) data claims memory out d ∧
      (γ ⬝ᵥ registerValues config (bitsOf data) claims = γ ⬝ᵥ registerClaims claims ∧
        mleAt τ (portOutputResidual config hooks (bitsOf data) data claims.p) = 0) := by
  rw [dotProduct, dotProduct, Fin.sum_univ_three, Fin.sum_univ_three]
  constructor
  · exact fun h => ⟨congrFun h 1, congrFun h 0, congrFun h 2⟩
  · rintro ⟨ram, registers, outputs⟩
    funext i
    fin_cases i
    · exact registers
    · exact ram
    · exact outputs

/-- Test the protection equation and batch the three resulting sums, then start Sum-check. -/
theorem batch_step {X : Type} {q : OracleProtocolSpec} [Choreo.HasUniformChallenges q]
    {k : ProtectionDraw config.logKRam plan → (Fin 3 → F128) →
      Choreo .oracle (.base oracle) oracle Unit Unit X q}
    {Q : X → Prop}
    {err : ChallengeNode oracleRoles (OracleProtocolSpec.challenge
      (ProtectionDraw config.logKRam plan) (OracleProtocolSpec.challenge (Fin 3 → F128) q)) →
      ℝ≥0∞}
    (cost : err ⟨.inl ⟨⟩, rfl⟩ = protectionError config.logKRam plan)
    (batchCost : ∀ d, errChild oracleRoles err d ⟨.inl ⟨⟩, rfl⟩ = (Fintype.card F128 : ℝ≥0∞)⁻¹)
    (next : ∀ d β, Certificate (k d β) data data
      (((β ⬝ᵥ portTargets γ claims.rs1Value claims.rs2Value claims.rdPreValue
            claims.ramReadValue (out, d) memory, (β, fun _ => initialStatement config)),
          fun _ => data) ∈
        (readBatch config oracle bitsOf hooks claims.p claims.r₃ τ γ (out, d)).language ![0, 1]
          (config.logKRam + config.logT) ∧
        (PortReadsDisjoint config hooks (bitsOf data) data ∧
          ComparisonsHonest hooks data claims.p _ out) ∧ M []) Q
      (errChild oracleRoles (errChild oracleRoles err d) β)) :
    letI := protectionDrawSampleable config.logKRam plan
    Certificate (.challenge _ fun d => .challenge _ (k d)) data data
      (beforeProtection config hooks bitsOf data claims memory M τ γ out) Q err := by
  let _ := protectionDrawSampleable config.logKRam plan
  let rest := (γ ⬝ᵥ registerValues config (bitsOf data) claims = γ ⬝ᵥ registerClaims claims ∧
        mleAt τ (portOutputResidual config hooks (bitsOf data) data claims.p) = 0) ∧
    (PortReadsDisjoint config hooks (bitsOf data) data ∧
      ComparisonsHonest hooks data claims.p _ out) ∧ M []
  refine Certificate.challenge (fun d =>
    ramTest config hooks (bitsOf data) data claims memory out d ∧ rest) ?_ ?_ ?_
  · exact fun h d => ⟨ramTest_keep config hooks _ data claims memory out h.1 d, h.2⟩
  · rw [cost]
    exact keep_bound (ramTest_bound config hooks _ data claims memory out)
  intro d
  let u := readSums config hooks (bitsOf data) data claims.p claims.r₃ τ γ (out, d)
  let v := portTargets γ claims.rs1Value claims.rs2Value claims.rdPreValue claims.ramReadValue
    (out, d) memory
  let pending := PortReadsDisjoint config hooks (bitsOf data) data ∧
    ComparisonsHonest hooks data claims.p _ out
  change Certificate _ _ _ (_ ∧ (_ ∧ _) ∧ pending ∧ M []) _ _
  rw [← and_assoc, ← sums_eq_iff config hooks bitsOf data claims memory τ γ out d]
  refine Certificate.challenge (fun β : Fin 3 → F128 => β ⬝ᵥ u = β ⬝ᵥ v ∧ pending ∧ M []) ?_ ?_ ?_
  · exact fun h β => ⟨congrArg (β ⬝ᵥ ·) h.1, h.2⟩
  · rw [batchCost]
    exact keep_bound (prob_dot_eq u v)
  intro β
  refine (next d β).congr ?_ (fun _ => Iff.rfl)
  exact ⟨fun h => ⟨(readBatch_initial_iff config oracle bitsOf hooks data claims.p claims.r₃
      τ γ (out, d) β _ h.2.1.1).mpr h.1, h.2⟩,
    fun h => ⟨(readBatch_initial_iff config oracle bitsOf hooks data claims.p claims.r₃
      τ γ (out, d) β _ h.2.1.1).mp h.1, h.2⟩⟩

end Challenges
end BinaryJoltQed.Piop.Memory.Read
