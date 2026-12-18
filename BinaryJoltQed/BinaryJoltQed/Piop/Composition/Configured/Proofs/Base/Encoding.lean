import BinaryJoltQed.Piop.Composition.Configured.Proofs.Base.EncodingReplay
import BinaryJoltQed.Spec.Proofs.Statements

/-!
# Honest tables for the base family

The ordered producer gives one table of the padded execution. Projection to the
committed sheets preserves the checks for every honest encoding of that execution.
-/

namespace BinaryJoltQed.Piop.Composition.Configured

open Spec Protocol Verifier.Transcript Constraints.Run

variable {shape : Shape} {inst : Instance shape} {sheets : Witness shape}

/-- Every honest input satisfies the configured equations and protects the designated words. -/
theorem honestEquations (input : HonestProverInput inst sheets) :
    let bits := traceBits (shape := shape) sheets
    let records := inst.decodeStraddle sheets
    let widths := inst.admitted.widths
    (∀ point : Fin shape.logT → F128,
      Constraints.Run.ConstraintEquations shape.configuration widths bits records
        (publicRows inst) inst.base.lowestAddress.toBitVec (routes inst) inst.statement.panic
        point (Run.columnRow bits point)) ∧
    Constraints.Run.ProtectionHolds widths bits records (publicRows inst)
      inst.base.protectedWords := by
  obtain ⟨valid, _, capacities, state, premises, keeps⟩ := input.padded
  obtain ⟨table, integer, encoding, agree⟩ := input.projected
  have realize : RoutesRealize shape.configuration inst.admitted.widths (publicRows inst)
      (machineWindow inst).lowestAddress (routes inst) := by
    rw [machineWindow_low]
    exact (Router.Slots.canonical_routes_realize_witness _ _ _ _
      inst.admitted.validRegistration.1 _).2
  have absent : (routes inst).straddleLoad = false →
      crossingCount inst.source (machineWindow inst) (Run.initialState (publicRows inst))
        (2 ^ shape.logT) .load = 0 := by
    intro empty
    change decide (0 < inst.header.familySlots .load) = false at empty
    exact Nat.eq_zero_of_le_zero ((capacities .load).trans (Nat.le_of_not_gt
      (of_decide_eq_false empty)))
  have normal := MachineProof.noExpansion (cfg := shape.configuration)
    inst.admitted.validRegistration.1
  let native := fun j c => (Tables.ofBool (table j c) : F128)
  have checks : ∀ point : Fin shape.logT → F128,
      ConstraintEquations shape.configuration inst.admitted.widths native
        (inst.decodeStraddle sheets) (publicRows inst) (machineWindow inst).lowestAddress
        (routes inst) inst.statement.panic point (Run.columnRow native point) := by
    cases enabled : shape.configuration.zicclsm with
    | true => exact Machine.Run.Replay.equations ⟨enabled, normal⟩ premises encoding F128 realize absent
    | false =>
      exact Machine.Run.AlignedEncoding.equations
        ⟨⟨enabled, normal⟩, valid.programAligned⟩ premises encoding F128 realize
  have protectedStores : ProtectionHolds inst.admitted.widths native
      (inst.decodeStraddle sheets) (publicRows inst) inst.base.protectedWords := by
    cases enabled : shape.configuration.zicclsm with
    | true => exact Machine.Run.Replay.protection ⟨enabled, normal⟩ premises encoding F128 _ keeps
    | false =>
      exact Machine.Run.AlignedEncoding.protection
        ⟨⟨enabled, normal⟩, valid.programAligned⟩ premises encoding F128 _ keeps
  constructor
  · intro point
    have equations := agree.equations (checks point)
    rw [machineWindow_low] at equations
    exact equations
  · obtain ⟨stores, records⟩ := protectedStores
    have reads := agree.reads F128
    refine ⟨?_, records⟩
    unfold ProtectedStoresKeep Tables.store traceBits
    rw [reads.ramEq, reads.incEq, reads.fetchEq]
    exact stores

/-- The ordered table encodes the run, and every honest table satisfies the base identities. -/
theorem baseEncoding : FamilyEncodes .base := by
  constructor
  · intro shape inst steps run header
    obtain ⟨states, execution, _⟩ := run.run
    have bound : steps ≤ 2 ^ shape.logT := run.withinTrace
    have finalPc : haltPc inst steps = inst.finalPc := by
      obtain ⟨counts, _, eq⟩ := Option.map_eq_some_iff.mp header
      exact congrArg (fun h : Header shape.configuration shape.logT => h.finalPc) eq
    have sail := ((admissibleRun_iff_machine shape inst steps states).mp ⟨execution, finalPc⟩).2
    have selected := (MachineProof.atDimensions inst (fun w rows =>
      Machine.Run.AdmissibleSailRun inst.source (ramImage inst.base) w rows inst.statement.panic
        (ProtectedWord inst.base.protectedWords) steps states)).mpr sail
    have cover := (MachineProof.atDimensions inst (fun window _ =>
      ∀ k, Rv64i.CodeWord inst.source window k → ProtectedWord inst.base.protectedWords k)).mpr
      (source_rows_and_code_protected shape inst).2.2.2
    have valid := (MachineProof.selectedRows inst).2
    obtain ⟨σ, trace, reps, kept⟩ := Machine.Run.machine_trace valid.programAligned cover selected
    have pc := Option.some.inj ((reps (Fin.last steps)).pc.symm.trans selected.halts.1)
    obtain ⟨runs, padded⟩ :=
      Machine.Run.pad_trace trace (by rw [pc]; exact selected.halts.2.1) kept bound
    obtain ⟨low, flag⟩ := MachineProof.windowFields inst
    have prem : Constraints.Run.HonestPremises (logT := shape.logT) shape.configuration
        inst.admitted.widths (publicRows inst) inst.source (machineWindow inst) inst.statement.panic
        (σ (Fin.last steps)) :=
      ⟨flag, valid.admissible, valid.pcRange, by rw [low]; exact valid.rows,
        valid.rows.admitted, runs, trace.halts, pc.symm, trace.outputs⟩
    obtain ⟨haltState, reached, halt⟩ := machine_halt_of_sail_relation inst steps run
    have enc := MachineProof.configuredEncoding inst inst.admitted.validRegistration.1
      steps valid.programAligned reached halt prem
    exact ⟨_, _, _, enc, rfl⟩
  · intro shape inst steps sheets run header table
    let input : HonestProverInput inst sheets :=
      ⟨steps, run, header, traceExponent_of_witness inst sheets, table⟩
    obtain ⟨checks, protection⟩ := honestEquations input
    have eqs := checks 0
    exact ⟨(MachineProof.residualsIff eqs.routedWitness eqs.straddleRecords).mpr eqs.laneRows,
      eqs.chunksOneHot, eqs.entryPc, eqs.outputs, protection, eqs.finalRow⟩

end BinaryJoltQed.Piop.Composition.Configured
