import BinaryJoltQed.Piop.Composition.Configured.Defs.Router
import BinaryJoltQed.Spec.Defs.Relation

/-!
# Comparing runs across configurations

Two instances can describe the same public run under different configurations. The comparison
needs every public input that an admissible run reads, apart from the configuration.

## Main definitions

`SamePublicRun` lists those inputs.
-/

namespace BinaryJoltQed.Piop.Composition.Configured

open Spec

/-- Two instances fix the same start, program, halt, protection, outputs and RAM window.
Their configurations may differ.
`crates/binary-jolt-verifier/src/statement.rs::CheckedInputs::entry_pc` -/
structure SamePublicRun {shape shape' : Shape} (inst : Instance shape) (inst' : Instance shape') :
    Prop where
  /-- Both runs start from the same Sail state. -/
  init : sailInit inst = sailInit inst'
  /-- Both programs list the same instruction at every PC. -/
  source : inst.source = inst'.source
  /-- Both statements select the same halt instruction. -/
  panic : inst.statement.panic = inst'.statement.panic
  /-- Both instances protect the same bytes. -/
  keeps : ∀ state next, KeepsProtected inst.base state next ↔ KeepsProtected inst'.base state next
  /-- Both instances check the same final bytes. -/
  outputs : ∀ state, OutputsAre inst.base state ↔ OutputsAre inst'.base state
  /-- Both RAM windows have the same number of words. -/
  ramSize : inst.base.logKRam = inst'.base.logKRam
  /-- Both RAM windows start at the same address. -/
  lowestAddress : inst.base.lowestAddress = inst'.base.lowestAddress

end BinaryJoltQed.Piop.Composition.Configured
