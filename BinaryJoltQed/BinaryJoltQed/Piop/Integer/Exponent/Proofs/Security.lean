import BinaryJoltQed.Piop.Integer.Exponent.Statements
import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Argument
import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Arithmetic
import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Full.Completeness
import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Full.Soundness
import ArkLib.Interactive.Security.RoundByRound.KnowledgeOfSoundness

/-!
# Security of the exponent argument and the whole front

The logical and physical proofs share a field-valued forest. Products and parity recover
each Boolean partial. On physical advice the first level instead proves the two equations
directly. To keep the ledger errors, each layer tracks a false node claim or one false
parity equation. The same Sum-check draws test both.

The whole-front proofs compose this reduction with the modular front. They use the
modular completeness and context soundness theorems, and the sampled case also uses
the interval bound for successful draws.

## Main results

* `exponentFront_perfectly_complete`: `ExponentFrontPerfectlyComplete`.
* `exponentFront_round_by_round_sound`: `ExponentFrontRoundByRoundSound`.
* `exponentFront_knowledge_sound`: `ExponentFrontKnowledgeSound`.
* `fullBitzFront_complete`: `FullBitzFrontComplete`.
* `fullBitzFront_round_by_round_sound`: `FullBitzFrontRoundByRoundSound`.
* `fullBitzFront_knowledge_sound`: `FullBitzFrontKnowledgeSound`.
* `idealFullBitzFront_perfectly_complete`: `IdealFullBitzFrontPerfectlyComplete`.
* `idealFullBitzFront_round_by_round_sound`: `IdealFullBitzFrontRoundByRoundSound`.
* `idealFullBitzFront_knowledge_sound`: `IdealFullBitzFrontKnowledgeSound`.
* `fullBitzFront_preserves`: `FullBitzFrontPreserves`.
* `idealFullBitzFront_preserves`: `IdealFullBitzFrontPreserves`.
* `physicalExponentFront_round_by_round_sound`: `PhysicalExponentFrontRoundByRoundSound`.
* `projectedExponentFront_round_by_round_sound`: `ProjectedExponentFrontRoundByRoundSound`.
* `physicalExponentFront_knowledge_sound`: `PhysicalExponentFrontKnowledgeSound`.
* `fullBitzFront_eval_agrees_ideal`: `FullBitzFrontEvalAgreesIdeal`.
-/

namespace BinaryJoltQed.Piop.Integer

open Interactive

/-- The exponent argument is perfectly complete. -/
theorem exponentFront_perfectly_complete : ExponentFrontPerfectlyComplete := by
  exact ExponentModel.front_complete

/-- The exponent argument is round-by-round sound with the ledger errors. -/
theorem exponentFront_round_by_round_sound : ExponentFrontRoundByRoundSound := by
  intro s a
  exact ExponentModel.front_sound s a none

/-- The exponent argument is round-by-round knowledge sound with the ledger errors. -/
theorem exponentFront_knowledge_sound : ExponentFrontKnowledgeSound := by
  intro s a
  exact OracleVerifier.rbrKnowledgeSoundnessUsing_of_rbrSoundnessUsing
    (exponentFront_round_by_round_sound s a)

/-- The whole front with Rust's prime source is complete up to the sampler's abort. -/
theorem fullBitzFront_complete : FullBitzFrontComplete := by
  exact FullFront.complete exponentFront_perfectly_complete

/-- The whole front with Rust's prime source is round-by-round sound. -/
theorem fullBitzFront_round_by_round_sound : FullBitzFrontRoundByRoundSound := by
  exact FullFront.sound exponentFront_round_by_round_sound

/-- The whole front with Rust's prime source is round-by-round knowledge sound. -/
theorem fullBitzFront_knowledge_sound : FullBitzFrontKnowledgeSound := by
  intro s a ctx source hlarge
  exact OracleVerifier.rbrKnowledgeSoundnessUsing_of_rbrSoundnessUsing
    (fullBitzFront_round_by_round_sound s a ctx source hlarge)

/-- The whole front with the ideal sampler is perfectly complete. -/
theorem idealFullBitzFront_perfectly_complete : IdealFullBitzFrontPerfectlyComplete := by
  exact FullFront.ideal_complete exponentFront_perfectly_complete

/-- The whole front with the ideal sampler is round-by-round sound. -/
theorem idealFullBitzFront_round_by_round_sound : IdealFullBitzFrontRoundByRoundSound := by
  exact FullFront.ideal_sound exponentFront_round_by_round_sound

/-- The whole front with the ideal sampler is round-by-round knowledge sound. -/
theorem idealFullBitzFront_knowledge_sound : IdealFullBitzFrontKnowledgeSound := by
  intro s a ctx interval
  exact OracleVerifier.rbrKnowledgeSoundnessUsing_of_rbrSoundnessUsing
    (idealFullBitzFront_round_by_round_sound s a ctx interval)

/-- The front preserves the preceding statement and configured witness. -/
theorem fullBitzFront_preserves : FullBitzFrontPreserves := by
  exact FullFront.preserves

/-- The ideal front preserves the preceding statement and configured witness. -/
theorem idealFullBitzFront_preserves : IdealFullBitzFrontPreserves := by
  exact FullFront.ideal_preserves

/-- The exponent argument is round-by-round sound for the physical product and parity equations. -/
theorem physicalExponentFront_round_by_round_sound : PhysicalExponentFrontRoundByRoundSound := by
  intro s a placement
  exact ExponentModel.front_sound s a (some placement)

/-- The projected languages equal the physical ones by `adviceQuery_iff` and
`adviceClaims_iff`, so the physical soundness carries over with the same errors. -/
theorem projectedExponentFront_round_by_round_sound :
    ProjectedExponentFrontRoundByRoundSound := by
  intro s sch a
  have input : a.projectedQueryLanguage sch = a.queryLanguage sch := by
    ext input
    constructor
    · rintro ⟨logical, physical⟩
      by_cases h : a.ProjectsAdvice input.2 ∧ 0 < input.1.prime ∧ sch.AdmitsModulus input.1.prime
      · exact (adviceQuery_iff s sch a input.1 input.2 h.1 h.2.1 h.2.2).mpr (logical h)
      · exact physical h
    · intro mem
      exact ⟨fun h => (adviceQuery_iff s sch a input.1 input.2 h.1 h.2.1 h.2.2).mp mem,
        fun _ => mem⟩
  have output : a.projectedOutputLanguage sch = a.outputLanguage sch := by
    ext output
    constructor
    · rintro ⟨logical, physical⟩
      by_cases h : a.ProjectsAdvice (configuredData s sch sch.hasAuxiliary output.2)
      · exact (adviceClaims_iff s sch a output.1 _
          (auxiliaryData s sch sch.hasAuxiliary output.2) h).mpr (logical h)
      · exact physical h
    · intro mem
      exact ⟨fun h => (adviceClaims_iff s sch a output.1 _
          (auxiliaryData s sch sch.hasAuxiliary output.2) h).mp mem, fun _ => mem⟩
  rw [input, output]
  exact physicalExponentFront_round_by_round_sound s sch a

/-- The same physical relations give round-by-round knowledge soundness. -/
theorem physicalExponentFront_knowledge_sound : PhysicalExponentFrontKnowledgeSound := by
  intro s a placement
  exact OracleVerifier.rbrKnowledgeSoundnessUsing_of_rbrSoundnessUsing
    (physicalExponentFront_round_by_round_sound s a placement)

/-- The full fronts agree on the checks and outputs once the sampler returns the ideal prime. -/
theorem fullBitzFront_eval_agrees_ideal : FullBitzFrontEvalAgreesIdeal := by
  exact FullFront.eval_agrees

end BinaryJoltQed.Piop.Integer
