import BinaryJoltQed.Piop.Composition.Configured.Proofs.Base.RouterSound
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Flow

/-!
# Soundness of the base batches

`base_batches_sound` proves round-by-round soundness for the base identities
on arbitrary committed sheets for every configuration in scope.
-/

namespace BinaryJoltQed.Piop.Composition.Configured

/-- The batches after the commitment check the base identities.
`crates/binary-jolt-verifier/src/verifier.rs::verify_body` -/
theorem base_batches_sound : BatchesSound .base := by
  intro shape scope _
  exact sound_of_suffix shape scope BaseIdentities (BaseResiduals.base_suffix scope)

end BinaryJoltQed.Piop.Composition.Configured
