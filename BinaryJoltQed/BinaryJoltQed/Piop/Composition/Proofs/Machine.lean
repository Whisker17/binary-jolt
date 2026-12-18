import BinaryJoltQed.Piop.Composition.Statements
import BinaryJoltQed.Constraints.Run.Defs.Premises
import BinaryJoltQed.Piop.Composition.Proofs.Machine.Replay
import BinaryJoltQed.Piop.Composition.Proofs.Machine.Cycles

/-!
# The honest table and the extracted run

The witness contains both the native trace and the configured records.

## Main definitions

`honestTable`, `identitiesRelation` and `replay` are in `Defs/Witness.lean`.

## Main results

* `integer_bucket_order` and `straddle_family_order` give the order within each live prefix.
* `machine_halt_of_sail_relation` recovers the halt at the selected widths.
* `honestProverInput_iff` gives the execution and encoding conditions for completeness.
* `honestTable_of_run` relates the ordered encoding to the run.
* `constraintEquations_of_identities` supplies the configured equations at the last point.
* `soundPremises_of_identities` gives the source-program premises for extraction.
* `replay_of_identities` recovers the Sail run and the public final PC.
-/

namespace BinaryJoltQed.Piop.Composition

open Spec Protocol Verifier.Transcript

variable {shape : Shape} (inst : Instance shape) (mask : shape.configuration.mask = 3)

/-- Collecting at most one record per cycle preserves strict cycle order. The cycle
stored in each record must be the one at which the producer returned it. -/
private theorem records_in_cycle_order {Record : Type} (pointer : Record → ℕ)
    (produce : (cycle : ℕ) → Option {record : Record // pointer record = cycle})
    (cycles : ℕ) :
    ((List.range cycles).filterMap fun cycle => (produce cycle).map Subtype.val).Pairwise
      (fun earlier later => pointer earlier < pointer later) := by
  apply List.pairwise_filterMap.mpr
  apply List.pairwise_lt_range.imp
  intro first second lt earlier firstRecord later secondRecord
  obtain ⟨firstValue, _, rfl⟩ := Option.map_eq_some_iff.mp firstRecord
  obtain ⟨secondValue, _, rfl⟩ := Option.map_eq_some_iff.mp secondRecord
  rwa [firstValue.property, secondValue.property]

-- CHECK: crates/binary-jolt-prover/src/integer.rs::IntegerRecords::new
/-- The producer supplies strictly increasing cycle pointers before classification. -/
theorem integer_records_order (steps : ℕ) :
    (honestIntegerRecords inst steps).Pairwise (fun earlier later => earlier.cycle < later.cycle) :=
  records_in_cycle_order Constraints.Run.MRecord.cycle
    (fun cycle => (honestCycle inst steps cycle).bind CycleWitness.integer) _

-- CHECK: crates/binary-jolt-prover/src/integer.rs::IntegerRecords::new
/-- The records in each opcode bucket have strictly increasing cycle pointers. -/
theorem integer_bucket_order (steps : ℕ) (opcode : Constraints.Run.MOp) :
    ((honestIntegerRecords inst steps).filter fun record => record.op = opcode).Pairwise
      (fun earlier later => earlier.cycle < later.cycle) := by
  exact (integer_records_order inst steps).filter _

-- CHECK: crates/binary-jolt-prover/src/stages/link/ports/straddle.rs::straddle_records
/-- Each family numbers crossing accesses in strictly increasing cycle order. -/
theorem straddle_family_order (steps : ℕ) (family : Spec.StraddleFamily) :
    ((honestStraddleRecords inst steps).filter fun record =>
      headerFamily record.family = family).Pairwise
        (fun earlier later => earlier.cycle < later.cycle) := by
  apply List.Pairwise.filter
  exact records_in_cycle_order Rv64i.StraddleRecord.cycle
    (fun cycle => (honestCycle inst steps cycle).bind CycleWitness.straddle) _

-- CHECK: crates/binary-jolt-arith/src/cycle.rs::CycleFacts::stall
/-- At the selected chunk widths the executable machine reaches the halt of the
Sail run. Reindexing the public rows and RAM window preserves every step. -/
theorem machine_halt_of_sail_relation (steps : ℕ) (relation : SailRelation inst steps) :
    ∃ state, Rv64i.run inst.source (machineWindow inst) steps
      (Run.initialState (publicRows inst)) = some state ∧
      inst.source state.pc = some (Run.haltInstr inst.statement.panic) := by
  have reindex (ram bytecode : ℕ) (ramEq : ram = inst.base.logKRam)
      (bytecodeEq : bytecode = inst.base.logKBytecode) :
      ∃ state, Rv64i.run inst.source
        (cast (congrArg (fun bits => Rv64i.Window (2 ^ bits)) ramEq.symm)
          (ramWindow shape.configuration inst.base)) steps
        (Run.initialState (cast (congrArg₂ Tables.PublicRows ramEq.symm bytecodeEq.symm)
          inst.base.pub)) = some state ∧
        inst.source state.pc = some (Run.haltInstr inst.statement.panic) := by
    subst ram bytecode
    exact machineHalt_of_sailRelation shape inst steps relation
  exact reindex _ _ (selectedDimensions inst).1 (selectedDimensions inst).2

-- CHECK: crates/binary-jolt-prover/src/plane.rs::BinaryJoltWitness::prepare_with_ram
/-- The named completeness relation is equivalent to checking the Sail run, header,
trace exponent, machine halt and encoding together. The Sail run supplies the halt. -/
theorem honestProverInput_iff (sheets : Witness shape) :
    Nonempty (HonestProverInput inst sheets) ↔
      ∃ steps, SailRelation inst steps ∧ honestHeader inst steps = some inst.header ∧
        honestTraceExponent (cycleCount sheets) = some inst.header.logT ∧
        (∃ state, Rv64i.run inst.source (machineWindow inst) steps
          (Run.initialState (publicRows inst)) = some state ∧
          inst.source state.pc = some (Run.haltInstr inst.statement.panic)) ∧
        ∃ table straddles integer,
          Constraints.Run.HonestEncoding shape.configuration Integer.encodeIntegerFields
            inst.admitted.widths (publicRows inst) inst.source (machineWindow inst)
            (Run.initialState (publicRows inst)) (2 ^ shape.logT) table straddles integer ∧
          sheets = inst.placeRecords table straddles integer := by
  constructor
  · rintro ⟨input⟩
    exact ⟨input.steps, input.run, input.header, input.traceExponent,
      machine_halt_of_sail_relation inst input.steps input.run, input.table.encoding⟩
  · rintro ⟨steps, run, header, exponent, _, encoding⟩
    exact ⟨⟨steps, run, header, exponent, ⟨encoding⟩⟩⟩

namespace MachineProof

open Constraints.Run
open Rv64i (StraddleRecord)
open Rv64i.StraddleRecord (recordsAt)
open Machine.Run

variable {table : Fin (2 ^ shape.logT) → Fin 256 → Bool}
  {rs : List StraddleRecord} {ms : List MRecord}
  {final : Rv64i.State (2 ^ Tables.logKRam inst.admitted.widths)}
  (prem : HonestPremises (logT := shape.logT) shape.configuration inst.admitted.widths
    (publicRows inst) inst.source (machineWindow inst) inst.statement.panic final)
  (enc : HonestEncoding shape.configuration Integer.encodeIntegerFields inst.admitted.widths
    (publicRows inst) inst.source (machineWindow inst) (Run.initialState (publicRows inst))
    (2 ^ shape.logT) table rs ms)

include enc in
/-- A straddle bucket may reorder the cycles and omit the unused source of a load. -/
private theorem decodedEncoding {ds : List StraddleRecord}
    (perm : ds.Perm (rs.map StraddleRecord.committed)) :
    HonestEncoding shape.configuration Integer.encodeIntegerFields inst.admitted.widths
      (publicRows inst) inst.source (machineWindow inst) (Run.initialState (publicRows inst))
      (2 ^ shape.logT) table ds ms := by
  have pointer (r : StraddleRecord) : r.committed.cycle = r.cycle := by
    unfold StraddleRecord.committed
    split <;> rfl
  refine ⟨?_, ?_, enc.integerInTrace⟩
  · intro j σ before
    obtain ⟨i, bc, b, p, fetch, lower, ob, lane, int, row, integer, ports⟩ :=
      enc.cycles j σ before
    refine ⟨i, bc, b, p, fetch, lower, ob, lane, int, row, integer, ?_⟩
    have localPerm : (recordsAt ds j.val).Perm
        ((recordsAt rs j.val).map StraddleRecord.committed) := by
      have filtered := perm.filter (fun r => r.cycle == j.val)
      simp only [List.filter_map, Function.comp_def, pointer] at filtered
      exact filtered
    cases family : crossingFamily (machineWindow inst) σ i <;> rw [family] at ports
    · rw [ports, List.map_nil] at localPerm
      exact List.perm_nil.mp localPerm
    · obtain ⟨r, one, kind, agree⟩ := ports
      rw [one, List.map_singleton] at localPerm
      refine ⟨r.committed, List.perm_singleton.mp localPerm, ?_, committedAgrees agree⟩
      rw [← kind]
      unfold StraddleRecord.committed
      split <;> rfl
  · intro r mem
    obtain ⟨original, member, rfl⟩ := List.mem_map.mp (perm.mem_iff.mp mem)
    rw [pointer]
    exact enc.straddleInTrace _ member

include mask prem enc

/-- Each advice row produces exactly one record with the opcode in the immediate. -/
private theorem adviceAt (j : Fin (2 ^ shape.logT)) :
    let row := Constraints.Run.laneRow shape.configuration table inst.admitted.widths
      (publicRows inst) j
    (∀ r ∈ mRecordsAt ms j.val, row.variant = some .ADVICE ∧
      row.imm.toNat = (Integer.Records.MOpcode.index r.op).val) ∧
    (mRecordsAt ms j.val).length % 2 = (decide (row.variant = some .ADVICE)).toNat := by
  obtain ⟨σ, τ, i, bc, b, p, k, cycle⟩ := Replay.cycle (lines_of_three mask) prem enc j
  obtain ⟨i', bc', _, _, fetch, lower, _, _, _, _, records, _⟩ := enc.cycles j σ cycle.before
  cases Option.some.inj (cycle.fetch.symm.trans fetch)
  cases Option.some.inj (cycle.lower.symm.trans lower)
  have code := adviceCode cycle.lower
  dsimp only
  rw [(Replay.selection prem cycle).1]
  cases active : activeMOp i <;> rw [active] at code records
  · simp [records, code]
  · simp [records.2, code.1, code.2]

/-- Decoding preserves the cycle multiset, and the placed advice passes the integer checks. -/
private theorem placedInteger (sheets : Witness shape)
    (cover : Layout.usedColumns inst.admitted.widths ≤ inst.witnessGeometry.nativeColumns)
    (proj : inst.witnessGeometry.Projects sheets table rs ms) :
    IntegerIdentities inst sheets := by
  let A := sheets ⟨0, Nat.two_pow_pos _⟩
  have agree : NativeAgree inst.admitted.widths A table :=
    fun j c hc => proj.native j c (hc.trans_le cover)
  have perm : ((inst.decodeInteger sheets).map MRecord.committed).Perm
      (ms.map MRecord.committed) := proj.integer
  obtain ⟨arg, encode, holds⟩ := Integer.integerArgument_exists
  have honest : HonestEncoding shape.configuration arg.encode inst.admitted.widths
      (publicRows inst) inst.source (machineWindow inst) (Run.initialState (publicRows inst))
      (2 ^ shape.logT) table rs ms := by rw [encode]; exact enc
  have checked := honest_placed_m_records _ mask arg _ _ _ _ _ _ _ _ _ _ inst.witnessGeometry
    sheets prem honest cover proj
  rw [holds] at checked
  unfold IntegerIdentities
  dsimp only
  rw [agree.row (publicRows inst) shape.configuration]
  constructor
  · intro r mem
    have member : r.committed ∈ (inst.decodeInteger sheets).map MRecord.committed :=
      List.mem_map_of_mem mem
    obtain ⟨bound, ok⟩ := checked r.committed member
    obtain ⟨orig, horig, same⟩ := List.mem_map.mp (perm.mem_iff.mp member)
    have pointer : orig.cycle = r.cycle := congrArg CommittedMRecord.cycle same
    have opcode : orig.op = r.op := congrArg CommittedMRecord.op same
    have here : orig ∈ mRecordsAt ms r.cycle := by simp [mRecordsAt, horig, pointer]
    obtain ⟨variant, imm⟩ := (adviceAt inst mask prem enc ⟨r.cycle, bound⟩).1 orig here
    rw [opcode] at imm
    exact ⟨bound, variant, imm, ok⟩
  · intro j
    have length := (perm.filter (fun r => r.cycle == j.val)).length_eq
    simp only [List.filter_map, Function.comp_def, MRecord.committed, List.length_map] at length
    exact (congrArg (· % 2) length).trans (adviceAt inst mask prem enc j).2

/-- Placement changes only spare columns and the ordering of the committed records. -/
private theorem placedIdentities (fits : inst.witnessGeometry.Fits rs ms)
    (absent : (routes inst).straddleLoad = false →
      crossingCount inst.source (machineWindow inst) (Run.initialState (publicRows inst))
        (2 ^ shape.logT) .load = 0)
    (kept : Rv64i.RunKeeps inst.source (machineWindow inst) (2 ^ shape.logT)
      (Run.initialState (publicRows inst)) (ProtectedWord inst.base.protectedWords)) :
    identitiesRelation inst (inst.placeRecords table rs ms) := by
  let sheets := inst.placeRecords table rs ms
  obtain ⟨cover, _, _, project⟩ := witnessGeometry_lawful shape inst
  have proj := project table rs ms fits
    (honest_records_representable _ _ _ _ _ _ _ _ _ _ _ _ prem.runs enc)
    (honestEncoding_trace_fields shape inst _ _ _ _ _ _ _ prem.runs enc)
  have agree : NativeAgree inst.admitted.widths (sheets ⟨0, Nat.two_pow_pos _⟩) table :=
    fun j c hc => proj.native j c (hc.trans_le cover)
  have decoded := decodedEncoding inst enc (ds := inst.decodeStraddle sheets) proj.straddle
  have realize := realizes inst
  rw [← (windowFields inst).1] at realize
  have lines := lines_of_three mask
  have allPoints := Replay.equations lines prem decoded F128 realize absent
  obtain ⟨placed, _, protection⟩ := constraintEquations_of_native_agree F128 _ _ _ _ _ _ _ _ _ _
    agree allPoints
  have eqs := placed (fun _ => 0)
  have protectedStores := (protection inst.base.protectedWords).mpr
    (Replay.protection lines prem decoded F128 _ kept)
  exact ⟨(residualsIff eqs.routedWitness eqs.straddleRecords).mpr eqs.laneRows,
    eqs.chunksOneHot, placedInteger inst mask prem enc sheets cover proj, eqs.straddleRecords,
    eqs.entryPc, eqs.outputs, protectedStores, eqs.finalRow⟩

end MachineProof

include mask

-- CHECK: crates/binary-jolt-prover/src/plane.rs::BinaryJoltWitness::prepare_with_ram
/-- The honest mask-3 header has room for exactly the records of the padded execution.
The native rows and the records in cycle order encode that run and satisfy the identities
on the committed sheets. -/
theorem honestTable_of_run (steps : ℕ) (run : SailRelation inst steps)
    (header : honestHeader inst steps = some inst.header) :
    HonestTable inst steps (honestTable inst steps) ∧
      identitiesRelation inst (honestTable inst steps) := by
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
  have enc := MachineProof.orderedEncoding inst mask steps valid.programAligned reached halt prem
  refine ⟨⟨_, _, _, enc, rfl⟩, ?_⟩
  obtain ⟨mCount, sCount⟩ := MachineProof.census inst execution bound
  obtain ⟨integer, straddle⟩ := counts_of_honestHeader shape inst steps states bound execution header
  have capacity (fam : Constraints.Run.StraddleFamily) :=
    (sCount fam).trans_le ((straddle fam).1.symm.trans_le (straddle fam).2)
  obtain ⟨mi, ms, _⟩ :=
    Constraints.Run.honest_record_counts _ _ _ _ _ _ _ _ _ _ _ _ prem.runs enc
  have fits : inst.witnessGeometry.Fits (honestStraddleRecords inst steps)
      (honestIntegerRecords inst steps) :=
    ⟨fun op => (mi op).trans ((mCount op).trans ((integer op).1.symm.trans (integer op).2)),
      fun fam => (ms fam).trans_le (capacity fam)⟩
  apply MachineProof.placedIdentities inst mask prem enc fits _ padded
  intro off
  have no : ¬0 < inst.header.familySlots .load := of_decide_eq_false off
  exact Nat.eq_zero_of_le_zero ((capacity .load).trans (Nat.le_of_not_gt no))

variable (sheets : Witness shape)

-- CHECK: crates/binary-jolt-verifier/src/stages/reduce/cycles/columns.rs::bits_at
/-- The identities on the committed mask-3 table imply the configured equations.
The point is arbitrary. Its claimed row must be the answers from the original columns. -/
theorem constraintEquations_of_identities (identities : identitiesRelation inst sheets)
    (point : Fin shape.logT → F128) (row : Fin Layout.width → F128)
    (opened : ColumnClaimsCorrect (traceBits (shape := shape) sheets) point row) :
    Constraints.Run.ConstraintEquations shape.configuration inst.admitted.widths
      (traceBits (shape := shape) sheets) (inst.decodeStraddle sheets) (publicRows inst)
      inst.base.lowestAddress.toBitVec (routes inst) inst.statement.panic point row := by
  exact MachineProof.equations inst sheets mask identities point row opened

-- CHECK: crates/binary-jolt-verifier/src/statement/registration.rs::validate_registration_header
/-- The public rows list the source program of this mask-3 instance. The identities
supply the remaining premise of configured extraction. -/
theorem soundPremises_of_identities (identities : identitiesRelation inst sheets) :
    Constraints.Run.SoundPremises shape.configuration inst.admitted.widths
      (traceBits (shape := shape) sheets) (inst.decodeStraddle sheets) (publicRows inst)
      inst.base.lowestAddress.toBitVec (routes inst) inst.statement.panic inst.source := by
  refine Constraints.Run.soundPremises_of_validInstance F128 _ _ _ _ _ _ _ _ _ _
    (MachineProof.selectedRows inst).2 ?_
  let point : Fin shape.logT → F128 := fun _ => 0
  let row := Run.columnRow (traceBits (shape := shape) sheets) point
  exact ⟨point, row, constraintEquations_of_identities inst mask sheets identities point row
    (fun _ => rfl)⟩

-- CHECK: crates/binary-jolt-verifier/src/verifier.rs::verify_body
/-- The first halt of the mask-3 trace gives a Sail execution within the trace bound.
The selected final row binds the halt PC to this instance's header. -/
theorem replay_of_identities (identities : identitiesRelation inst sheets) :
    HaltingSailRun inst (replay inst sheets) := by
  exact MachineProof.replaySound inst sheets mask identities
    (soundPremises_of_identities inst mask sheets identities)

end BinaryJoltQed.Piop.Composition
