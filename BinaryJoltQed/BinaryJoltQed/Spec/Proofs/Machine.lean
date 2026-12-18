import BinaryJoltQed.Spec.Statements.Machine
import BinaryJoltQed.Spec.Proofs.Counts
import BinaryJoltQed.Spec.Proofs.Integer
import BinaryJoltQed.Run.Complete.Step
import BinaryJoltQed.Run.Complete.Decode

/-!
# Proofs connecting the public instance to the machine

## Main definitions

This module defines nothing.

## Main results

* `validInstance_of_admission`, `source_rows_and_code_protected` give the public premises.
* `represents_sailInit`, `admissibleRun_iff_machine` relate the initial states and runs.
* `witnessGeometry_lawful`, `honestEncoding_trace_fields` give the record projection.
* `counts_of_honestHeader` gives exact M counts and sufficient straddle capacities.
-/

namespace BinaryJoltQed.Spec

open Rv64i Run Protocol
open Constraints.Run (MRecord mRecordsAt activeMOp)

/-- The admitted public rows form a valid instance at the selected widths. -/
theorem validInstance_of_admission : ValidInstanceOfAdmission := by
  intro shape inst
  obtain ⟨ram, bytecode⟩ := selectedDimensions inst
  have layout := inst.admitted.placementValid.2.1
  exact ⟨ram, bytecode, validAtWidths inst _ ram bytecode layout.1 layout.2.1⟩

/-- The source and the valid rows agree, and all code words are protected. -/
theorem source_rows_and_code_protected : SourceRowsAndCodeProtected := by
  intro shape inst
  obtain ⟨rows, lists⟩ := sourceCoverage inst
  have protectedRows := publicCodeProtected inst
  refine ⟨rows, lists, protectedRows, ?_⟩
  rintro word ⟨pc, i, hi, b, hb, hw⟩
  obtain ⟨k, _, hpc, _, stored⟩ := rows pc i hi
  exact protectedRows k b word stored.valid hb (by rw [hpc]; exact hw)

/-- The initial Sail state represents the initial machine state. -/
theorem represents_sailInit : RepresentsSailInit := by
  exact fun _ inst => initialRepresentation inst

/-- The run predicates agree at the specified initial state and final PC. -/
theorem admissibleRun_iff_machine : AdmissibleRunIffMachine := by
  intro shape inst n states
  exact ⟨fun ⟨h, final⟩ => ⟨h.initial, machineOfPublic h final⟩,
    fun ⟨start, h⟩ => publicOfMachine start h⟩

-- CHECK: crates/binary-jolt-arith/src/cycle.rs::CycleFacts::stall
/-- At the final Sail prefix, the machine fetches the same selected halt. -/
theorem machineHalt_of_sailRelation : MachineHaltOfSailRelation := by
  intro shape inst steps relation
  obtain ⟨states, execution, _⟩ := relation.run
  exact paddedHalt execution steps le_rfl

/-- Placing records that agree with their native cycles preserves their committed parts. -/
theorem witnessGeometry_lawful : WitnessGeometryLawful := by
  intro shape inst widths geometry memorySize
  have admitted : geometry.Admitted := fun op =>
    capacityBound inst (Piop.Integer.Records.MOpcode.index op)
  have project (table : Fin (2 ^ shape.logT) → Fin 256 → Bool)
      (straddle : List StraddleRecord) (integer : List MRecord)
      (fits : geometry.Fits straddle integer)
      (rep : Constraints.Run.RecordsRepresentable (2 ^ shape.logT) memorySize straddle integer)
      (agree : TraceFieldsAgree widths table integer) :
      geometry.Projects (geometry.place table straddle integer) table straddle integer := by
    refine ⟨?_, straddleDecoded inst table straddle integer fits rep,
      integerDecoded inst table straddle integer fits rep agree⟩
    intro j c native
    exact ite_eq_left ⟨rfl, native⟩
  refine ⟨(nativeWidth inst).ge, admitted, ?_, project⟩
  intro zero
  refine ⟨admitted, ?_⟩
  intro table straddle integer _ fits rep
  apply project table straddle integer fits rep
  intro r member
  have hit : r ∈ integer.filter (fun x => x.op = r.op) :=
    List.mem_filter.mpr ⟨member, by simp⟩
  have live := List.length_pos_of_mem hit
  rw [fits.1, zero] at live
  exact False.elim (Nat.lt_irrefl _ live)

/-- An honest encoding writes the M positions and flags into the native table. -/
theorem honestEncoding_trace_fields : HonestEncodingTraceFields := by
  intro shape inst encode widths rows window finalState table straddle integer reached honest
    record member
  have inside := honest.integerInTrace record member
  let j : Fin (2 ^ shape.logT) := ⟨record.cycle, inside⟩
  obtain ⟨σ, state⟩ := run_prefix _ _ _ _ reached j.isLt.le
  obtain ⟨i, bc, base, parts, _, _, obligations, _, _, row, fields, _⟩ := honest.cycles j σ state
  have hit : record ∈ mRecordsAt integer j.val := List.mem_filter.mpr ⟨member, by simp [j]⟩
  have decoded := laneParts_committedRow widths inst.admitted.placementValid.2.1.2.1
    table j _ parts row obligations.ramIndex obligations.pos
  split at fields
  · obtain ⟨write, records⟩ := fields
    rw [records, List.mem_singleton] at hit
    have hw := congrArg (fun r : MRecord => r.fields) hit
    dsimp only at hw
    rw [traceFields, dite_eq_left inside, decoded, hw]
    conv_lhs => rw [← write]
    have position (p : Fin 64) : Fin.ofNat 64 (BitVec.ofNat 8 p.val).toNat = p := by
      apply Fin.ext
      simp only [Fin.ofNat, BitVec.toNat_ofNat]
      omega
    simp only [Constraints.Run.IntegerFields.writeTo, position]
  · rw [fields] at hit
    contradiction

/-- The padded run has the honest header's M counts and fits its straddle tables. -/
theorem counts_of_honestHeader : CountsOfHonestHeader := by
  intro shape inst n states bound runOk header
  constructor
  · intro op
    have same := (integerCensus runOk bound op).1
    exact ⟨same, same.trans (honestIntegerLive runOk bound header op)⟩
  · intro fam
    have same := (crossingCensus runOk bound fam).1
    exact ⟨same, same.trans_le (honestStraddleSlots runOk bound header fam)⟩

end BinaryJoltQed.Spec
