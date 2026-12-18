import BinaryJoltQed.Spec.Proofs.Counts
import BinaryJoltQed.Spec.Proofs.SlotBound

/-!
# Exact counts and the final PC of an admissible run

The honest header reads back the exact M counts, its capacities cover the run, and the
observed halt lies in the checked range of program counters.
-/

open Sail Sail.ConcurrencyInterfaceV1 LeanRV64D LeanRV64D.Functions

namespace BinaryJoltQed.Spec

open Rv64i Run Verifier
open Piop.Integer.Records (MOpcode)

variable {shape : Shape} {inst : Instance shape} {n : ℕ} {states : Fin (n + 1) → SailState}

/-- Every wire class has a representative in the opcode catalogue. -/
private theorem classRepresentative (i : Fin mClassCount) : ∃ op : MOpcode, op.index = i := by
  let index : MOpcode → Fin mClassCount := MOpcode.index
  have order : MOpcode.all.map index = List.finRange mClassCount := by decide
  have h : i ∈ MOpcode.all.map index := by rw [order]; simp
  obtain ⟨op, _, he⟩ := List.mem_map.mp h
  exact ⟨op, he⟩

/-- The honest integer field reads back exactly the live count of each class. -/
theorem exactInteger (run : AdmissibleRun inst n states) (bound : n ≤ 2 ^ shape.logT)
    {header : Header shape.configuration shape.logT} (honest : honestHeader inst n = some header)
    (i : Fin mClassCount) : header.integerCount i = integerCount inst.source states i := by
  obtain ⟨op, rfl⟩ := classRepresentative i
  exact ((honestCountsRead bound honest).1 _).trans (integerCensus run bound op).2.1

/-- The honest family capacity covers the crossings of the run. The ladder rule rounds the
count up, so another header may declare fewer slots.
`crates/binary-jolt-prover/src/family/capacity.rs::CapacityRule::round` -/
theorem exactFamily (run : AdmissibleRun inst n states) (bound : n ≤ 2 ^ shape.logT)
    {header : Header shape.configuration shape.logT} (honest : honestHeader inst n = some header)
    (f : StraddleFamily) :
    straddleCount inst.source states f ≤ header.familySlots f := by
  apply le_trans _ ((honestCountsRead bound honest).2 f)
  cases f
  · exact (crossingCensus run bound .load).2.1.symm.le
  · exact (crossingCensus run bound .store).2.1.symm.le

/-- The counts of a canonical run round to 32-bit capacities. The verifier checks their
sum separately.
`crates/binary-jolt-arith/src/family/capacity.rs::ladder_k` -/
theorem headerExists (canonical : CanonicalMask3 shape.registration)
    (bound : n ≤ 2 ^ shape.logT) (run : AdmissibleRun inst n states)
    (fits : FitsCapacity inst.admitted.header inst.admitted.bitzPlan inst.source states) :
    ∃ header, honestHeader inst n = some header := by
  obtain ⟨h, eq, _⟩ := honestRecordFacts inst bound
  exact ⟨h, eq⟩

/-- The source precondition puts the observed halt in the checked PC range. -/
theorem haltChecked (run : AdmissibleRun inst n states) :
    FinalPcChecked inst.base.statement.program.pcBase inst.base.logKBytecode (haltPc inst n) := by
  obtain ⟨pc, hp, _, halt⟩ := run.halts
  obtain ⟨_, _, index, _⟩ := inst.sourceProgram.lowers _ _ halt
  rw [loopFinal run.initial (fun j => (run.retires j).2.2) hp]
  unfold rowIndex at index
  split at index
  · exact ‹_ ∧ _ ∧ _›
  · contradiction

end BinaryJoltQed.Spec
