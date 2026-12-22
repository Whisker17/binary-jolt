import BinaryJoltQed.Machine.Run.Defs
import BinaryJoltQed.Spec.Defs.Relation.Epoch1

/-!
# Successful public Sail execution for epoch 1

The witness is the number of retired instructions before the halt. The public
base fixes the initial state and the address domains. One sequence of Sail states
witnesses execution, record usage and the terminal PC.
-/

open Sail Sail.ConcurrencyInterfaceV1 LeanRV64D LeanRV64D.Functions

noncomputable section

namespace BinaryJoltQed.Spec.Epoch1

open Rv64i (Program Word)
open Protocol (ProtectedWord)

/-- Start at the public entry PC with zero registers, empty advice, HTIF disabled
and the base's initial memory.
`crates/binary-jolt-verifier/src/statement.rs::CheckedInputs::entry_pc` -/
def initial {cfg : Bytecode.Configuration} (base : BaseAdmitted cfg) : SailState :=
  let entry : Word := base.statement.program.entryPc.toBitVec
  let joltState := init_state entry #[] initialDevice ⟨#[], 0⟩
  let registers := Step.setReg (WholeRun.sailRegs joltState entry 0 false)
    Register.htif_tohost_base none
  { registers with mem := initialMemory base }

/-- The successful Sail prefixes reach the reported halt within the trace bound.
The same header supplies the live class counts and the capacities that select
the shared slot plan.
`crates/binary-jolt-verifier/src/proof/execution_header.rs::RegisteredHeaderLayout::read`,
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::from_shared`,
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::check_public_halt` -/
def PublicRun {cfg : Bytecode.Configuration} {t : ℕ}
    (h : Header cfg t) (b : BaseAdmitted cfg) (src : Program) (n : ℕ) : Prop :=
  n ≤ 2 ^ t ∧ ∃ st : Fin (n + 1) → SailState,
    st 0 = initial b ∧
    Machine.Run.AdmissibleSailRun src (ramImage b) (ramWindow cfg b)
      b.pub b.statement.panic (ProtectedWord b.protectedWords) n st ∧
    FitsCapacity h (selectedPlan h.integerCapacity) src st ∧
    (∀ j : Fin (n + 1), WholeRun.sailRun j.val (initial b) = .ok () (st j)) ∧
    sailPc (st (Fin.last n)) = some h.finalPc.toBitVec

end BinaryJoltQed.Spec.Epoch1
