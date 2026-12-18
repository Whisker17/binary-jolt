import BinaryJoltQed.Refinement
import BinaryJoltQed.Refinement.M
import BinaryJoltQed.Refinement.Shift

/-!
# Sail refinement for every instruction other than loads, stores, ECALL and the halts

`step_refines_of_not_access` maps a machine step to a Sail step.
`step_of_sail_of_not_access` gives the converse under `Program.Aligned` and `StaysInside`.
Both exclude loads, stores, `ECALL`, `EBREAK` and `jolt.success`. They combine the results for
base instructions other than shifts and memory accesses (`Instr.inS1`), the twelve shifts
(`Instr.inS2`) and the thirteen M instructions (`Instr.inM`).

Loads and stores are left out of these two theorems because they access RAM.
`step_refines_load` and `step_of_sail_load` (`Refinement/Load.lean`) now cover the loads; they
use `Represents.mprv`, which fixes `mstatus.MPRV = 0` so that Sail's data accesses run under
machine privilege, as fetch does. Stores are still not covered: the machine lets a store inside
the RAM window change a byte of a listed instruction, and the successor would then have to agree
with the changed RAM byte and, through `CodeIntact`, with the original instruction byte at the
same address. A store refinement needs code-word protection, which has to land in Rust first.
-/

open Sail Sail.ConcurrencyInterfaceV1 LeanRV64D LeanRV64D.Functions

noncomputable section

namespace BinaryJoltQed.Rv64i

variable {K : Nat}

/-- For an instruction other than a load, store, `ECALL` or halt, a machine step gives
a Sail `try_step` that returns `false` and preserves `Represents`. -/
theorem step_refines_of_not_access {prog : Program} {image : Nat → Option (BitVec 8)}
    {w : Window K} {σ σ' : State K} {s : SailState} {i : Instr}
    (hrep : Represents prog image w σ s)
    (hfetch : prog σ.pc = some i) (hacc : i.isAccess = false)
    (hsys : i ≠ .ecall ∧ i.isHalt = false)
    (hstep : step prog w σ = some σ') :
    ∃ s', try_step 0 false s = .ok false s' ∧ Represents prog image w σ' s' := by
  rcases Instr.inS1_or_inS2_or_isAccess_or_inM i with hi | hi | hi | hi
  · exact step_refines hrep hfetch hi hsys hstep
  · exact step_refines_shift hrep hfetch hi hstep
  · simp [hi] at hacc
  · exact step_refines_m hrep hfetch hi hstep

/-- Conversely, for an aligned program (`Program.Aligned`), a Sail step from a represented
state at an instruction that neither loads nor stores, other than `ECALL` and the halts, is a
machine step when the machine's successor stays inside the program, and Sail keeps the hart
active. -/
theorem step_of_sail_of_not_access {prog : Program} {image : Nat → Option (BitVec 8)}
    {w : Window K} {σ : State K} {s s' : SailState} {i : Instr} {r : Bool}
    (hprog : prog.Aligned) (hrep : Represents prog image w σ s)
    (hfetch : prog σ.pc = some i) (hacc : i.isAccess = false)
    (hsys : i ≠ .ecall ∧ i.isHalt = false)
    (hsail : try_step 0 false s = .ok r s') (hin : StaysInside prog w σ i) :
    ∃ σ', step prog w σ = some σ' ∧ Represents prog image w σ' s' ∧ r = false := by
  rcases Instr.inS1_or_inS2_or_isAccess_or_inM i with hi | hi | hi | hi
  · exact step_of_sail hprog hrep hfetch hi hsys hsail hin
  · exact step_of_sail_shift hprog hrep hfetch hi hsail hin
  · simp [hi] at hacc
  · exact step_of_sail_m hprog hrep hfetch hi hsail hin

end BinaryJoltQed.Rv64i
