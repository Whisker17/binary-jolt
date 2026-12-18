import BinaryJoltQed.Refinement.Store.Execute
import BinaryJoltQed.Run.Statements.RV64I

/-!
# One store step refines one Sail step

`stepRefinesStore` lifts the store simulation through Sail's fetch and retirement.
`store_refines` states the same step for any set of protected doublewords that contains the
doublewords holding listed code, so that RAM protection can discharge its premise.

## Main definitions

* `StoreRefines`: a store that keeps every protected doubleword refines one Sail step.

## Main results

* `stepRefinesStore`: the store step refinement when the store keeps every code doubleword.
* `store_refines`: the machine satisfies `StoreRefines`.
-/

namespace BinaryJoltQed.Run

open BinaryJoltQed.Rv64i

/-- A successful machine store that preserves every code word retires in Sail and
preserves the representation of the successor. -/
theorem stepRefinesStore : StepRefinesStore := by
  intro K prog image w σ τ s i hrep hf hi hs hk
  obtain ⟨hpc, j, hj, he, -, -⟩ := (step_eq_some_iff prog w σ τ).mp hs
  have hij := Option.some.inj (hf.symm.trans hj)
  subst j
  cases i with
  | store op rs2 rs1 imm =>
    exact try_step_simulates_of hpc hrep _ hf (by simp)
      (execute_simulates_store op rs2 rs1 imm he hk)
  | _ => simp [Instr.isStore] at hi

/-- **A store that keeps the protected words refines Sail.** Let `isProtected` be a set of
window doublewords that contains every doubleword holding a byte of a listed instruction
(`CodeWord`). Suppose the machine state `before` represents the Sail state `sailState`, fetches a
store, and steps to `after`, and the step leaves every protected doubleword unchanged
(`KeepsWords`). Then one Sail step (`try_step`) succeeds, keeps the hart running, and reaches a
state that represents `after`.

The store may be misaligned, and with Zicclsm it may span two doublewords; the protection
premise then applies to both. The premises are needed as follows. `Represents` requires Sail's
copy of each listed instruction byte to keep its value, while the machine lets a store
overwrite code; the coverage and protection premises exclude that. A successful machine step
places every byte of the store inside the window. `isProtected` is arbitrary so that the RAM
protection the constraints check, a set of protected doublewords, can discharge the premise. -/
def StoreRefines : Prop :=
  ∀ {wordCount : Nat} (program : Program) (image : Nat → Option (BitVec 8))
    (window : Window wordCount) (isProtected : Fin wordCount → Prop)
    (before after : State wordCount) (sailState : SailState)
    (operation : StoreOp) (source base : Reg) (immediate : BitVec 12),
    Represents program image window before sailState →
    program before.pc = some (.store operation source base immediate) →
    step program window before = some after →
    (∀ index, CodeWord program window index → isProtected index) →
    KeepsWords isProtected before after →
      ∃ successor, LeanRV64D.Functions.try_step 0 false sailState = .ok false successor ∧
        Represents program image window after successor

/-- A store that keeps a set of protected doublewords containing every code doubleword refines
one Sail step. -/
theorem store_refines : StoreRefines := by
  intro wordCount program image window isProtected before after sailState operation source
    base immediate hRep hFetch hStep hCoverage hPreserved
  exact stepRefinesStore _ _ _ _ _ _ _ _ hRep hFetch rfl hStep
    (fun index hCode => hPreserved index (hCoverage index hCode))

end BinaryJoltQed.Run
