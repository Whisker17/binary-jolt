import BinaryJoltQed.Spec.Defs.Instance.Admission
import BinaryJoltQed.Spec.Defs.HonestHeader.Epoch1

/-!
# Declaring an epoch-1 header from Sail

The public base and source determine the execution. The declaration uses the requested
number of steps and the capacity policy, independently of the admitted PC and record block.
Registration and placement are checked separately.
-/

open Sail Sail.ConcurrencyInterfaceV1 LeanRV64D LeanRV64D.Functions

noncomputable section

namespace BinaryJoltQed.Spec.Epoch1.IndexedHonest

open Rv64i
open Full.Epoch1 (RecordType RecordEntries)

variable {s : Shape}

/-- The state after exactly `j` Sail steps, absent on failure. -/
def stateAt (i : Instance s) (j : ℕ) : Option SailState :=
  match WholeRun.sailRun j (initial i.base) with
  | .ok () state => some state
  | .error _ _ => none

/-- Count the pre-states of the first `n` steps. M writes to x0 are inactive, whereas
discarded loads can cross. Failed prefixes and missing instructions contribute no hit.
`crates/binary-jolt-prover/src/family/counts.rs::FamilyCallCounts::declarations`,
`crates/binary-jolt-prover/src/stages/link/ports/straddle.rs::straddle_counts` -/
def count (i : Instance s) (n : ℕ) : RecordType → ℕ
  | .m op =>
    let opcode : Fin Verifier.mClassCount := op
    ((Finset.range n).filter fun j =>
      ((stateAt i j).bind (fetchedInstruction i.source)).bind Instr.mClass = some opcode).card
  | .straddleLoad pair =>
    ((Finset.range n).filter fun j =>
      (stateAt i j).bind (straddleClassOf i.source) = some (.straddleLoad pair)).card
  | .straddleStore pair =>
    ((Finset.range n).filter fun j =>
      (stateAt i j).bind (straddleClassOf i.source) = some (.straddleStore pair)).card
  | _ => 0

/-- Visit every type in wire order. A zero capacity omits the entry. A positive capacity
keeps the entry even when its live count is zero. Any rejected class fails the declaration.
`crates/binary-jolt-prover/src/family/counts.rs::FamilyCallCounts::declarations` -/
def records (i : Instance s) (n : ℕ) (p : CapacityPolicy) : Option RecordEntries :=
  RecordType.all.filterMapM fun t => do
    let live := count i n t
    let cap ← p.capacity t live
    pure (if cap = 0 then none
      else some ⟨t, cap, if t.hasCount then some live else none⟩)

/-- Use the PC after the last step. The zero fallback for a failed prefix or missing
PC carries no evidence of a halt.
`crates/binary-jolt-prover/src/prover/admission.rs::admit_typed_with_records` -/
def header (i : Instance s) (n : ℕ) (p : CapacityPolicy := .ladder) :
    Option (Header s.configuration s.logT) :=
  (records i n p).map fun es =>
    ⟨s.logKRam, UInt64.ofBitVec (((stateAt i n).bind sailPc).getD 0), es⟩

end BinaryJoltQed.Spec.Epoch1.IndexedHonest
