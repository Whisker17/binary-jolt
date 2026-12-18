import BinaryJoltQed.Piop.Composition.Configured.Proofs.Integer.Coverage
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Integer.Identities
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Flow

/-!
# Soundness of the M batches

`m_batches_sound` covers the BitZ and shared batches. For configurations in scope
with M disabled, admission rules out integer records and the configuration rules out
advice rows.
-/

namespace BinaryJoltQed.Piop.Composition.Configured

open Spec

/-- With M disabled, no in-scope variant selector can name an advice row, even on an
arbitrary committed table. The decoded integer list is empty by admission. -/
private theorem integerIdentities_of_disabled {shape : Shape}
    (scope : shape.configuration.InScope = true) (off : shape.configuration.m = false)
    (inst : Instance shape) (sheets : Witness shape) : IntegerIdentities inst sheets := by
  have inactive : shape.configuration.adv = false := by
    simp only [Bytecode.Configuration.InScope, Bool.and_eq_true, Bool.not_eq_true'] at scope
    simp [Bytecode.Configuration.adv_eq, off, scope.1.1.1, scope.1.1.2, scope.1.2, scope.2]
  apply ((m_disabled shape inst off).2.2 sheets).2.mpr
  intro j selected
  simp only [Constraints.Run.laneRow] at selected
  obtain ⟨_, _, found⟩ := Option.bind_eq_some_iff.mp selected
  have enabled := ((shape.configuration.mem_variants_iff .ADVICE).mp
    (List.mem_of_getElem? found)).2.2 rfl
  exact Bool.false_ne_true (inactive.symm.trans enabled)

/-- With M enabled, coverage rules out advice rows when there is no reservation.
Every reservation requires the arithmetic and coverage checks, even at zero live count.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic_stream`,
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::check_coverage` -/
theorem m_batches_sound : BatchesSound .m := by
  intro shape scope primeCount
  by_cases off : shape.configuration.m = false
  · apply Interactive.RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing
    intro input invalid
    exact False.elim (invalid (integerIdentities_of_disabled scope off input.1 input.2.2))
  have enabled := Bool.eq_true_of_not_eq_false off
  refine sound_of_suffix shape scope IntegerIdentities ?_
  intro inst sheets
  exact Coverage.afterCommit_of_reserved inst scope enabled sheets fun live =>
    live.integerIdentities primeCount sheets

end BinaryJoltQed.Piop.Composition.Configured
