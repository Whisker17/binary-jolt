import BinaryJoltQed.Spec.Defs.Instance.Declaration
import BinaryJoltQed.Spec.Proofs.Instance.Admission

/-!
# Honest input at an admitted epoch-1 instance

The instance selects the placement before the prover supplies the sheets. The step
count witnesses a relation on those sheets. The header uses the same execution
and the specified capacity policy, including any reserved but idle classes.
-/

open Sail Sail.ConcurrencyInterfaceV1 LeanRV64D LeanRV64D.Functions

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1

open Protocol.Tables (PublicRows logKRam logKBytecode)
open Rv64i (Window)
open Spec.Epoch1 (Shape Instance HaltingSailRun CapacityPolicy)

section

variable {s : Shape} (i : Instance s)

/-- Reindex the public tables by the two address dimensions of the selected layout. -/
def rows : PublicRows (logKRam i.frame.widths) (logKBytecode i.frame.widths) :=
  cast (congrArg₂ PublicRows i.selectedLayout.2.2.1.symm i.selectedLayout.2.2.2.symm) i.base.pub

/-- The same RAM window at the selected RAM dimension. -/
def window : Window (2 ^ logKRam i.frame.widths) :=
  cast (congrArg (fun a => Window (2 ^ a)) i.selectedLayout.2.2.1.symm)
    (Spec.ramWindow s.configuration i.base)

/-- The bounded execution before reading back its terminal PC. One sequence
supplies the successful Sail prefixes and the capacity checks. -/
def PreHeaderRun (n : ℕ) : Prop :=
  n ≤ 2 ^ s.logT ∧ ∃ st : Fin (n + 1) → SailState,
    st 0 = Spec.Epoch1.initial i.base ∧
    Machine.Run.AdmissibleSailRun i.source (Spec.ramImage i.base)
      (Spec.ramWindow s.configuration i.base) i.base.pub i.statement.panic
      (Protocol.ProtectedWord i.base.protectedWords) n st ∧
    Spec.Epoch1.FitsCapacity i.header s.bitzPlan i.source st ∧
    ∀ j : Fin (n + 1), WholeRun.sailRun j.val (Spec.Epoch1.initial i.base) = .ok () (st j)

/-- The run fixes the step index. Encoding covers the entire padded trace.
`crates/binary-jolt-prover/src/plane.rs::BinaryJoltWitness::prepare_with_ram` -/
structure HonestTable (steps : ℕ) (sheets : s.Sheets) : Prop where
  /-- The first commitment contains the placed native rows and both record lists. -/
  encoding : ∃ table rs ms,
    Constraints.Run.Epoch1.HonestEncoding s.configuration Integer.encodeIntegerFields
      i.frame.widths (rows i) i.source (window i) (Run.initialState (rows i))
      (2 ^ s.logT) table rs ms ∧ sheets = i.frame.placeRecords table rs ms

/-- The default completeness language uses the ladder at this exact public header.
The only witness supplied to the protocol is the original sheet bundle.
`crates/binary-jolt-prover/src/prover/admission.rs::admit_typed_with_records` -/
structure HonestProverInput (sheets : s.Sheets) where
  /-- Number of retired instructions before the halt. -/
  steps : ℕ
  /-- Successful indexed execution with the reported PC. -/
  run : HaltingSailRun i steps
  /-- Full header equality, including the ordered record block. -/
  header : Spec.Epoch1.IndexedHonest.header i steps = some i.header
  /-- Trace length counts cycles in one sheet. -/
  traceExponent : Spec.honestTraceExponent (Spec.cycleCount sheets) = some s.logT
  /-- An encoding at the selected placement. -/
  table : HonestTable i steps sheets

end

/-- A fixed policy may reserve additional capacity only through its own matching header.
`crates/binary-jolt-prover/src/family/counts.rs::FamilyCallCounts::declarations` -/
def Policy.Input (p : CapacityPolicy) {s : Shape} (i : Instance s) (sheets : s.Sheets) : Prop :=
  ∃ n, HaltingSailRun i n ∧ Spec.Epoch1.IndexedHonest.header i n p = some i.header ∧
    HonestTable i n sheets

end BinaryJoltQed.Piop.Composition.Epoch1
