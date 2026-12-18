import BinaryJoltQed.Piop.Memory.Read.Proofs.FoldForm
import BinaryJoltQed.Piop.Memory.Read.Proofs.ProtectionDraw

/-!
# Passing the RAM claims through the protection draw

The discrepancy in the RAM member splits into a constant read discrepancy, the folded
port discrepancy and the protection coefficient times the residual at the writer point.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Memory.Read

open scoped ENNReal
open Interactive Matrix OracleComp
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Protocol.EvalContext (mleAt)

variable (config : ReadConfig) {oracle : OracleBundle} {plan : PortPlan}
  (hooks : PortHooks config oracle plan) (bits : ReadBits config) (data : oracle.Data)
  (claims : ReadInput config) (memory : Fin (memoryReads plan) → F128)
  (out : ComparisonOutcome (portComparisons plan))

/-- Before the draw the read, every folded port target and every protected word must agree. -/
def ramPremise : Prop :=
  claims.ramReadValue = twoPartValue claims.p claims.r₃ (portRamRead config hooks bits data) ∧
    (∀ d, foldGap config hooks bits data claims.p memory out d = 0) ∧
    ∀ k, combinedProtectionResidual config hooks bits data claims.p claims.r₃ k = 0

/-- After the draw the RAM member must sum to the claimed read plus the port target. -/
def ramTest (d : ProtectionDraw config.logKRam plan) : Prop :=
  twoPartValue claims.p claims.r₃ (portRamRead config hooks bits data) +
    (∑ k, ∑ cycle, (∑ accessor, hooks.readTable (out, d) accessor data k cycle) *
      mleAt claims.p (fun bit => portRamVal config hooks bits data k bit cycle)) +
    protectionCoefficient plan d * mleAt (writerAddress plan d)
      (combinedProtectionResidual config hooks bits data claims.p claims.r₃) =
        claims.ramReadValue + portTarget plan (out, d) memory

/-- Subtracting the target separates the three discrepancies of the RAM member. -/
private theorem ramTest_iff (d : ProtectionDraw config.logKRam plan) :
    ramTest config hooks bits data claims memory out d ↔
      (twoPartValue claims.p claims.r₃ (portRamRead config hooks bits data) - claims.ramReadValue) +
        foldGap config hooks bits data claims.p memory out d +
        protectionCoefficient plan d * mleAt (writerAddress plan d)
          (combinedProtectionResidual config hooks bits data claims.p claims.r₃) = 0 := by
  unfold ramTest foldGap
  rw [← sub_eq_zero]
  exact iff_of_eq (congrArg (· = (0 : F128)) (by ring))

/-- The three true premises imply the RAM test for every draw. -/
theorem ramTest_keep :
    ramPremise config hooks bits data claims memory out →
      ∀ d, ramTest config hooks bits data claims memory out d := by
  rintro ⟨hRead, hGap, hProtection⟩ d
  rw [ramTest_iff, hRead, hGap]
  simp [mleAt, hProtection]

/-- With no ports the fold vector is empty, so the same linear description covers every plan. -/
private theorem foldGap_vector :
    ∃ v : Fin (foldCount plan) → F128, ∀ d : ProtectionDraw config.logKRam plan,
      foldGap config hooks bits data claims.p memory out d = protectionFolds plan d ⬝ᵥ v := by
  cases plan with
  | nil =>
    refine ⟨0, fun d => ?_⟩
    let : IsEmpty (Fin (accessorCount [])) := ⟨Fin.elim0⟩
    let : IsEmpty (Fin (foldCount [])) := ⟨Fin.elim0⟩
    simp only [foldGap, portTarget, Fintype.sum_empty, zero_mul, Finset.sum_const_zero,
      sub_zero, dotProduct_zero]
  | cons family rest =>
    obtain ⟨v, hv⟩ := foldGap_linear config hooks bits data claims.p memory out
    exact ⟨v, fun d => hv d.1 d.2.1 d.2.2⟩

/-- The protection error bounds the chance of hiding any false RAM premise. -/
theorem ramTest_bound :
    letI := protectionDrawSampleable config.logKRam plan
    ¬ ramPremise config hooks bits data claims memory out →
      Pr{let d ← $ᵗ (ProtectionDraw config.logKRam plan)}[
        ramTest config hooks bits data claims memory out d] ≤ protectionError config.logKRam plan := by
  intro hFalse
  obtain ⟨v, hv⟩ := foldGap_vector config hooks bits data claims memory out
  let a := twoPartValue claims.p claims.r₃ (portRamRead config hooks bits data) - claims.ramReadValue
  have hBad : ¬ (a = 0 ∧ v = 0 ∧
      ∀ k, combinedProtectionResidual config hooks bits data claims.p claims.r₃ k = 0) := by
    rintro ⟨ha, hZero, hProtection⟩
    apply hFalse
    refine ⟨(sub_eq_zero.mp ha).symm, fun d => ?_, hProtection⟩
    rw [hv, hZero, dotProduct_zero]
  refine le_trans ?_ (protection_bound config plan hooks bits data claims.p claims.r₃ a v hBad)
  apply prEvent_mono
  intro d hTest
  rw [ramTest_iff, hv] at hTest
  exact hTest

end BinaryJoltQed.Piop.Memory.Read
