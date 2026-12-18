import BinaryJoltQed.Refinement.Relation

/-!
# Sail refinement for the M instructions: the statements

`StepRefinesM` and `StepOfSailM` relate machine steps to Sail steps for the thirteen
M instructions. They correspond to `step_refines_shift` and `step_of_sail_shift`
(`Refinement/Shift.lean`) with `i.inM = true` in place of the shift test `i.inS2 = true`.

The statements need no configuration premise. Sail's `ext_decode` accepts the M encodings under
`Represents.misa`, since `Decode.resetMisa` sets the M bit, so the refinement holds for every
listed M instruction. A configuration without M is excluded one level up, by `Program.Admits`.

`step_refines_of_not_access` and `step_of_sail_of_not_access` (`Refinement/NonAccess.lean`) need
no new statement: they quantify over every instruction other than the loads, the stores, `ECALL`
and the halts, which now includes M. Their proofs case on
`Instr.inS1_or_inS2_or_isAccess_or_inM` and use the two statements below for the M case.

The `StaysInside` premise of `StepOfSailM` is a fact about the program alone: an M instruction
always executes and falls through, so it stays inside exactly when the program lists the next PC
(`staysInside_iff_of_inM`). A whole-run lift starts from the Sail successor instead, and
`SailFallsThroughM` says that its PC is that next PC.
-/

open Sail Sail.ConcurrencyInterfaceV1 LeanRV64D LeanRV64D.Functions

noncomputable section

namespace BinaryJoltQed.Rv64i

/-- A machine step of an M instruction gives a Sail `try_step` that returns `false`
and preserves `Represents`. -/
def StepRefinesM : Prop :=
  ∀ {K : Nat} {prog : Program} {image : Nat → Option (BitVec 8)} {w : Window K}
    {σ σ' : State K} {s : SailState} {i : Instr},
    Represents prog image w σ s → prog σ.pc = some i → i.inM = true →
    step prog w σ = some σ' →
    ∃ s', try_step 0 false s = .ok false s' ∧ Represents prog image w σ' s'

/-- Conversely, a Sail step of an M instruction whose machine successor stays inside an aligned
program is a machine step. `Program.Aligned` supplies both PC alignments and `StaysInside` the
successor's program entry; the Sail state represents the machine's successor with the hart still
active. -/
def StepOfSailM : Prop :=
  ∀ {K : Nat} {prog : Program} {image : Nat → Option (BitVec 8)} {w : Window K}
    {σ : State K} {s s' : SailState} {i : Instr} {r : Bool},
    prog.Aligned → Represents prog image w σ s → prog σ.pc = some i → i.inM = true →
    try_step 0 false s = .ok r s' → StaysInside prog w σ i →
    ∃ σ', step prog w σ = some σ' ∧ Represents prog image w σ' s' ∧ r = false

/-- A Sail step of an M instruction falls through, with no premise on the successor: the hart
stays active and the successor's PC is `σ.pc + 4`. A whole-run lift that finds the Sail successor
`s'` at a listed PC uses this to get `(prog (σ.pc + 4)).isSome`, then `staysInside_iff_of_inM`
for the `StaysInside` premise of `StepOfSailM`.

The proof goes through an execution simulation for M, `ExecuteSimulates prog image w σ τ i` from
`i.inM = true` and `exec w i σ = some τ`, as `execute_simulates_shift` gives for the shifts.
`exec` of an M instruction always returns some `τ` with `τ.pc = σ.pc + 4`. With
`Program.Aligned` for the PC alignment, `try_step_simulates_of` then gives a Sail step
`try_step 0 false s = .ok false t` with `Represents prog image w τ t`. `try_step` is a function,
so `r = false` and `s' = t`, and `Represents.pc` gives the PC of `s'`. -/
def SailFallsThroughM : Prop :=
  ∀ {K : Nat} {prog : Program} {image : Nat → Option (BitVec 8)} {w : Window K}
    {σ : State K} {s s' : SailState} {i : Instr} {r : Bool},
    prog.Aligned → Represents prog image w σ s → prog σ.pc = some i → i.inM = true →
    try_step 0 false s = .ok r s' →
    r = false ∧ s'.regs.get? Register.PC = some (σ.pc + 4)

/-- An M instruction stays inside the program exactly when the program lists the next PC. -/
theorem staysInside_iff_of_inM {K : Nat} {prog : Program} {w : Window K} {σ : State K}
    {i : Instr} (hi : i.inM = true) :
    StaysInside prog w σ i ↔ (prog (σ.pc + 4)).isSome = true := by
  cases i with
  | mulDiv => simp [StaysInside, exec, State.next]
  | mulDivW => simp [StaysInside, exec, State.next]
  | _ => simp [Instr.inM] at hi

end BinaryJoltQed.Rv64i
