import BinaryJoltQed.Spec.Proofs.Machine

/-!
# The committed projection at the selected geometry

Only the cycle and advice are committed for an M record. Replacing its other fields
by the native fields at that cycle leaves both the packing and the projection unchanged.

## Main definitions

* `MRecord.committed` retains the opcode, cycle and low advice bits.
* `TraceFieldsAgree` identifies the remaining fields with the native trace.

## Main results

* `selected_lawful` supplies the geometry contract of the honest writer for a live M table.
-/

namespace BinaryJoltQed.Piop.Integer.Records

open Spec Constraints.Run Protocol

variable {shape : Spec.Shape} (inst : Instance shape)

-- CHECK: crates/binary-jolt-prover/src/bitz/placement.rs::write_blocks writes only
-- the cycle and advice. `witnessGeometry_lawful` recovers records with native trace fields.
/-- The projection contract concerns the committed part of each record, even when a
caller supplies other values for its virtual fields. -/
theorem selected_lawful :
    inst.witnessGeometry.Lawful (2 ^ Tables.logKRam inst.admitted.widths) := by
  obtain ⟨_, admitted, _, project⟩ := witnessGeometry_lawful shape inst
  refine ⟨admitted, ?_⟩
  intro table straddle integer _ fits rep
  let native := fun r : Constraints.Run.MRecord =>
    { r with fields := traceFields inst.admitted.widths table r.cycle r.fields.advice }
  have same (r : Constraints.Run.MRecord) : (native r).fields.advice = r.fields.advice := by
    simp only [native, traceFields]
    split <;> rfl
  have committed (r : Constraints.Run.MRecord) : (native r).committed = r.committed := by
    unfold Constraints.Run.MRecord.committed
    rw [same]
  have filtered (op : MOp) :
      ((integer.map native).filter fun r => r.op = op) =
        (integer.filter fun r => r.op = op).map native := by
    rw [List.filter_map]; rfl
  have fit : inst.witnessGeometry.Fits straddle (integer.map native) := by
    refine ⟨fun op => ?_, fits.2⟩
    rw [filtered, List.length_map, fits.1]
  have valid : RecordsRepresentable (2 ^ shape.logT) (2 ^ Tables.logKRam inst.admitted.widths)
      straddle (integer.map native) := by
    refine ⟨rep.1, ?_⟩
    intro r mem
    obtain ⟨s, hs, rfl⟩ := List.mem_map.mp mem
    exact rep.2 s hs
  have agree : TraceFieldsAgree inst.admitted.widths table (integer.map native) := by
    intro r mem
    obtain ⟨s, _, rfl⟩ := List.mem_map.mp mem
    rw [same]
  have stored : inst.recordBit straddle (integer.map native) = inst.recordBit straddle integer := by
    funext cell
    cases cell <;> try rfl
    all_goals
      rename_i rank bit
      simp only [Instance.recordBit]
      cases inst.integerRanks[rank]? with
      | none => rfl
      | some pair =>
        rcases pair with ⟨op, index⟩
        simp only [Option.bind_some, filtered, List.getElem?_map]
        cases (integer.filter fun r => decide (r.op = op))[index]? <;>
          simp only [Option.map_none, Option.map_some, Option.any_some]; first | rfl | rw [committed]
  have packed : inst.placeRecords table straddle (integer.map native) =
      inst.placeRecords table straddle integer := by
    unfold Instance.placeRecords
    rw [stored]
  have projects := project table straddle (integer.map native) fit valid agree
  change inst.witnessGeometry.Projects (inst.placeRecords table straddle (integer.map native))
    table straddle (integer.map native) at projects
  rw [packed] at projects
  obtain ⟨trace, accesses, records⟩ := projects
  rw [List.map_map, show Constraints.Run.MRecord.committed ∘ native =
    Constraints.Run.MRecord.committed from funext committed] at records
  exact ⟨trace, accesses, records⟩

end BinaryJoltQed.Piop.Integer.Records
