import BinaryJoltQed.Piop.Composition.Configured.Proofs.Base
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Base.Sound
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Integer
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Integer.Sound
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm

/-!
# The obligations of all three families

## Main results

* `familyObligations` collects the obligations of every family.
-/

namespace BinaryJoltQed.Piop.Composition.Configured

open Spec

/-- The base family is enabled in every configuration. Its disabled case is therefore empty. -/
theorem base_disabled : FamilyDisabled .base := trivial

/-- Every family meets its six obligations. -/
theorem familyObligations : ∀ family, FamilyObligations family
  | .base => ⟨base_encodes, base_extracts, base_disabled, base_placed,
      ⟨batches_complete, base_batches_sound⟩, base_ledger⟩
  | .m => ⟨m_encodes, m_extracts, m_disabled, m_placed, m_batches_sound, m_ledger⟩
  | .zicclsm => ⟨zicclsm_encodes, zicclsm_extracts, zicclsm_disabled, zicclsm_placed,
      zicclsm_batches_sound, zicclsm_ledger⟩

end BinaryJoltQed.Piop.Composition.Configured
