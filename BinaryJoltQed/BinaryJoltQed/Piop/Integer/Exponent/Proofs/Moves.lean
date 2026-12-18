import BinaryJoltQed.Piop.Integer.Exponent.Statements
import VCVio.OracleComp.Constructions.SampleableType.Measure

/-!
# Security of point draws and vector sends, including empty vectors

The collision bound for a point draw still applies to an empty point, and sending a vector
preserves any false predicate on unchanged oracle data.
-/

namespace BinaryJoltQed.Piop.Integer.ExponentModel

open scoped ENNReal
open Interactive Interaction OracleComp Choreo

local notation "F" => BF128Ghash.ConcreteBF128Ghash

variable {B : OracleBundle} {X : Type}

/-- A point draw with the stated collision bound is sound even if the point is empty. -/
theorem draw_sound (n : ℕ) (L : B.Data → Prop) (M : (Fin n → F) → B.Data → Prop)
    (h : ∀ d, ¬ L d → Pr{let x ← $ᵗ (Fin n → F)}[M x d] ≤ (n : ℝ≥0∞) * fieldAtom) :
    (oracleVerifier (drawPoint X B n)).rbrSoundnessUsing {input | L input.2}
      {output | M output.1 output.2} ⟨uniformDraw (pointProtocolSpec n)⟩
      (fun _ => (n : ℝ≥0∞) * fieldAtom) := by
  refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨stmt,d⟩ hn => ?_
  cases n with
  | zero =>
    have hz := h d hn
    rw [Nat.cast_zero, zero_mul, nonpos_iff_eq_zero,
      SampleableType.prEvent_uniformSample_eq_zero_iff] at hz
    refine .done fun _ ha => hz Fin.elim0 ?_
    exact ((oracleVerifier_validAcceptance_iff (drawPoint X B 0) stmt d ⟨⟩ _).mp ha).2
  | succ n =>
    refine .oracleChallenge (fun x => M x d) (fun _ => h d hn) fun x =>
      .done fun hbad ha => hbad ?_
    exact ((oracleVerifier_validAcceptance_iff (drawPoint X B (n+1)) stmt d ⟨x, ⟨⟩⟩ _).mp ha).2

/-- Sending any vector preserves falsity of a predicate on the unchanged oracle data. -/
theorem send_sound (n : ℕ) (honest : B.Data → Fin n → F) (L : B.Data → Prop) :
    (oracleVerifier (sendFieldValues X B n honest)).rbrSoundnessUsing {input | L input.2}
      {output | L output.2} ⟨uniformDraw (fieldValuesProtocolSpec n)⟩ (fun _ => 0) := by
  refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨stmt,d⟩ hn => ?_
  cases n with
  | zero =>
    refine .done fun _ ha => hn ?_
    exact ((oracleVerifier_validAcceptance_iff (sendFieldValues X B 0 honest) stmt d ⟨⟩ _).mp ha).2
  | succ n =>
    refine .messageKeep fun x => .done fun _ ha => hn ?_
    exact ((oracleVerifier_validAcceptance_iff (sendFieldValues X B (n+1) honest)
      stmt d ⟨x, ⟨⟩⟩ _).mp ha).2

/-- Perfect completeness of a point draw follows from the predicate at every point. -/
theorem draw_complete (n : ℕ) (L : B.Data → Prop) (M : (Fin n → F) → B.Data → Prop)
    (h : ∀ d, L d → ∀ x, M x d) :
    PerfectlyComplete (drawPoint X B n) {input | L input.1.2}
      {output | M output.1.1 output.1.2} := by
  rintro ⟨stmt,d⟩ w hd obs ho
  cases n with
  | zero =>
    simp only [jointRun, pointProtocolSpec, drawPoint, withInputOracles, jointRunAux_finish] at ho
    obtain rfl := OracleComp.eq_of_mem_support_pure _ ho
    exact ⟨rfl, h d hd Fin.elim0⟩
  | succ n =>
    simp only [jointRun, pointProtocolSpec, drawPoint, withInputOracles, jointRunAux_challenge,
      jointRunAux_finish, simulateQ_pure, pure_bind] at ho
    obtain ⟨x, _, hx⟩ := OracleComp.mem_support_bind_peel _ _ ho
    obtain rfl := OracleComp.eq_of_mem_support_pure _ hx
    exact ⟨rfl, h d hd x⟩

end BinaryJoltQed.Piop.Integer.ExponentModel
