import BinaryJoltQed.Refinement.Simulation

/-!
# Machine and Sail state agreement for RV64I steps excluding shifts, accesses and system instructions

For the instructions selected by `Instr.inS1` other than ECALL and the two halts,
`step_refines` gives a state `s'` with `try_step 0 false s = .ok false s'` that
represents the machine successor. A trap can also return `false`. For successful
retirement, see `SailStepOfExec` in `Machine/Run/Statements.lean` and
`sailStep_of_exec` in `Machine/Run/Proofs/Statements.lean`. That result requires
an aligned program, aligned starting and successor PCs, a represented state,
a listed instruction other than ECALL or a halt, successful execution and
preservation of all code words.

The converse, `step_of_sail`, assumes an aligned program and `StaysInside`.
The latter requires `exec` to succeed with a listed successor PC.
`Refinement/Instructions.lean` relates the source listing to the local decoder
(`Decode.joltDecode`, `SourceDecodes`) and Sail.
`Refinement/Relation.lean` defines `Represents`, `Refinement/Execute.lean` runs Sail's
`execute`, and `Refinement/Preservation.lean` shows that writes preserve `Represents`.
`Refinement/Simulation.lean` assembles fetch, decode, execution and retirement into one
Sail step (`try_step_simulates`). `Refinement/Shift.lean` and `Refinement/Load.lean` extend
the result to shifts and loads. `Refinement/M.lean` proves `step_refines_m` and
`step_of_sail_m` for all thirteen M instructions. `Refinement/Store/Step.lean` proves
`Run.stepRefinesStore` for stores that keep every code word. `Refinement/NonAccess.lean`
combines the S1, shift and M results for every instruction other than loads, stores,
ECALL and the halts.
-/

open Sail Sail.ConcurrencyInterfaceV1 LeanRV64D LeanRV64D.Functions

noncomputable section

namespace BinaryJoltQed.Rv64i

/-- From matching states, a successful machine step gives a Sail `try_step` that
returns `false` and a state representing the machine successor. -/
theorem step_refines {K : Nat} {prog : Program} {image : Nat → Option (BitVec 8)}
    {w : Window K} {σ σ' : State K}
    {s : SailState} {i : Instr}
    (hrep : Represents prog image w σ s)
    (hfetch : prog σ.pc = some i) (hi : i.inS1 = true) (hsys : i ≠ .ecall ∧ i.isHalt = false)
    (hstep : step prog w σ = some σ') :
    ∃ s', try_step 0 false s = .ok false s' ∧ Represents prog image w σ' s' := by
  obtain ⟨hpc, j, hj, he, halign, _⟩ := (step_eq_some_iff prog w σ σ').mp hstep
  have hij := Option.some.inj (hfetch.symm.trans hj)
  subst j
  exact try_step_simulates hpc hrep i hfetch hi hsys he halign

/-- `StaysInside` supplies the successor's program entry. `Program.Aligned` supplies both
PC alignments, and the Sail step leaves the hart active. -/
theorem step_of_sail {K : Nat} {prog : Program} {image : Nat → Option (BitVec 8)}
    {w : Window K} {σ : State K}
    {s s' : SailState} {i : Instr} {r : Bool}
    (hprog : prog.Aligned) (hrep : Represents prog image w σ s)
    (hfetch : prog σ.pc = some i) (hi : i.inS1 = true) (hsys : i ≠ .ecall ∧ i.isHalt = false)
    (hsail : try_step 0 false s = .ok r s') (hin : StaysInside prog w σ i) :
    ∃ σ', step prog w σ = some σ' ∧ Represents prog image w σ' s' ∧ r = false := by
  obtain ⟨τ, he, hsucc⟩ := hin
  obtain ⟨j, hj⟩ := Option.isSome_iff_exists.mp hsucc
  have hpc := (hprog σ.pc i hfetch).1
  have halign := (hprog τ.pc j hj).1
  obtain ⟨t, ht, hrt⟩ := try_step_simulates hpc hrep i hfetch hi hsys he halign
  obtain ⟨hr, rfl⟩ := eStateM_deterministic hsail ht
  exact ⟨τ, (step_eq_some_iff prog w σ τ).mpr
    ⟨hpc, i, hfetch, he, halign, hsucc⟩, hrt, hr⟩

end BinaryJoltQed.Rv64i
