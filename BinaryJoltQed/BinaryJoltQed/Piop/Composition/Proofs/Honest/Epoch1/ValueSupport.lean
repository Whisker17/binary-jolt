import BinaryJoltQed.Piop.Composition.Defs.Reduction.Suffix
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Batches
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Memory
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.RecordValueChecked

/-!
# Honest value evaluation on the original sheets

The read report supplies the three history openings and the protection weight.
The record lift keeps its native projection, while the batch continuation keeps
the entire configured report, including the comparisons and the writer at $r_4$.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.ValueSupport

open Interactive Interaction OracleComp Verifier Verifier.Transcript Memory Reduce.Ports
open Protocol.EvalContext (mleAt)
open Router.Cycles (ConfiguredOracles)
open Integer.Bridge (JoinHost)
open Reduce.Cycles (TableView perfect_of_complete)
open private reported_read_values from BinaryJoltQed.Piop.Composition.Proofs.Interfaces
open private RecordValueChecked.register_point RecordValueChecked.cast_opening from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.RecordValueChecked

/-- The common word point identifies the router restriction. The history uses
the same writer list for the strict prefix and for the final RAM value.
`crates/binary-jolt-verifier/src/stages/memory/value/verify.rs::from_upstream_with_evaluators` -/
theorem input_of_read {a : Admitted} {B : OracleBundle} (g : PortGeometry)
    (native : Bytecode.NativeConfiguration a) (view : TableView a B) (src : MemorySources B)
    (reads : Read.ReadSources (readConfig native)) (bits : BitTable a) (d : B.Data)
    (r : Read.ReadOutput (readConfig native))
    (same : (valueTables (geometry := g) native view src).trace d = fieldTable bits)
    (point : r.p = reads.toInput.p)
    (opened : r.values = Read.portTrueValues (readConfig native)
      (readHooks (geometry := g) native src) bits d r.p r.γp r.aRam r.r₄) :
    (Value.projectInput (valueView (geometry := g) native view src reads) r, d) ∈
      Value.inputLanguage (valueTables (geometry := g) native view src) := by
  have history := RecordValueChecked.protected_history g native view src r d bits same
  obtain ⟨addr, cycle, bit, _⟩ := RecordValueChecked.projected_points g native view src reads r
  apply (Value.inputLanguage_iff_portValueClaims _ _ _).mpr
  rw [Value.ValueInput.aReg, addr, cycle, bit, ← point, RecordValueChecked.register_point]
  change (r.values.registersVal = _) ∧ (r.values.ramVal = _) ∧ (r.values.ramFinal = _)
  rw [opened]
  simp only [Read.portTrueValues, Read.trueValues, history, Value.portRamFinalTable,
    same, Read.portRamFinal, Read.threePartValue, Read.twoPartValue, mleAt,
    Finset.mul_sum, mul_assoc]
  exact ⟨rfl, rfl, rfl⟩

private theorem record_honest (cfg : Value.ValueConfig) {R : Type}
    (v : Value.UpstreamView cfg R) (r : R) (d : cfg.Oracle.Data)
    (valid : (Value.projectInput v r, d) ∈ Value.inputLanguage cfg) :
    ∀ o ∈ support ((Value.recordProtocol cfg v r).jointRunAux () d true),
      o.2.2 = some o.2.1.1 ∧ o.2.1.1.2 = d ∧ o.2.1.1.1.1 = r ∧
      (Value.pendingOutput v (r, o.2.1.1.1.2), d) ∈ Value.outputLanguage cfg := by
  intro o ho
  have perfect := perfect_of_complete (Value.record_complete cfg R v
    (fun record data => record = r ∧ data = d))
  obtain ⟨accepted, values, sameRead, sameData⟩ :=
    perfect (r, d) () ⟨valid, rfl, rfl⟩ o ho
  refine ⟨accepted, sameData, sameRead, ?_⟩
  rw [← sameRead, ← sameData]
  exact values

private theorem reported_endpoints {B : OracleBundle} {cfg : Read.ReadConfig}
    {plan : Read.PortPlan} {trace : B.Data → Read.ReadBits cfg}
    {hooks : Read.PortHooks cfg B plan} {out : Read.ConfiguredOutput cfg plan} {d : B.Data}
    (reported : (out, d) ∈ Read.configuredOutputLanguage cfg B trace plan hooks) :
    let r := Read.ConfiguredOutput.native plan out
    let report := Composition.MemoryClaims.portReport (config := cfg) plan out
    report.endpoints = Read.portEndpoints cfg hooks d r.p report.draws r.aRam r.r₄ := by
  cases plan with
  | nil =>
    intro r report
    funext i
    exact Fin.elim0 i
  | cons _ _ => exact reported.endpoints

/-- The first writer follows *all* accessors, including a load when present. -/
private theorem first_writer {B : OracleBundle} {cfg : Read.ReadConfig}
    {plan : Read.PortPlan} (hooks : Read.PortHooks cfg B plan) (d : B.Data)
    (r : Read.ReadOutput cfg) (report : Read.PortOutput cfg plan)
    (endpoints : report.endpoints = Read.portEndpoints cfg hooks d r.p report.draws r.aRam r.r₄)
    (i : Fin (Read.writerCount plan)) (zero : i.val = 0) :
    (List.ofFn report.endpoints).getD (Read.accessorCount plan) 0 =
      Read.threePartValue r.aRam r.p r.r₄ (hooks.writeTable i d) := by
  have atIndex (j : Fin (Read.endpointCount plan)) :
      (List.ofFn report.endpoints).getD j.val 0 = report.endpoints j := by
    simp only [List.getD, List.getElem?_ofFn, j.isLt, ↓reduceDIte, Option.getD_some]
  specialize atIndex (Fin.natAdd (Read.accessorCount plan) i)
  rw [Fin.val_natAdd, zero, Nat.add_zero] at atIndex
  refine atIndex.trans ?_
  rw [endpoints, Read.portEndpoints, Fin.append_right]

section Cycle

variable {a : Admitted} {oracles : ConfiguredOracles a} {host : JoinHost a oracles}
    {view : TableView a oracles.bundle} {p : Placement view}
    (source : CycleSource host p) (cycle : CycleResult host source.links p)
    (data : oracles.bundle.Data)

/-- Both fields of the allocated store refer to the same committed increments,
even if there are no live store records.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs::PortBatchInputs::new` -/
def StoreEndpoints (m : MemoryClaims (geometry := portGeometry p.frame) source.native view
    ((Crossings.fromRouter cycle.after).sources source.records)) : Prop :=
  let input := cycle.ports source.records m
  let share := fun t : Fin p.frame.logT → F128 =>
    Read.threePartValue input.shared.address input.shared.wordBits t fun k z j =>
      Read.Epoch1.writeBits (source.records .store data) k.val z.val j.val
  (portGeometry p.frame).occupied .store = true →
    (input.family .store).memory.writeClaims.protectedShare = share input.shared.read ∧
    (input.family .store).memory.writeClaims.written = share input.shared.value

private theorem store_endpoints
    (m : MemoryClaims (geometry := portGeometry p.frame) source.native view
      ((Crossings.fromRouter cycle.after).sources source.records)) :
    let g := portGeometry p.frame
    let plan := (readPlan g).toPortPlan
    let src := (Crossings.fromRouter cycle.after).sources source.records
    let r := Read.ConfiguredOutput.native plan m.read
    let report := Composition.MemoryClaims.portReport (config := readConfig source.native) plan m.read
    report.endpoints = Read.portEndpoints (readConfig source.native)
      (readHooks (geometry := g) source.native src) data r.p report.draws r.aRam r.r₄ →
    RecordValueChecked.StoreOpening g source.native view src data r.aRam r.p m.value →
    StoreEndpoints source cycle data m := by
  intro g plan src r report endpoints opened
  unfold StoreEndpoints
  intro input share occupied
  obtain ⟨entry, found⟩ := cycle.has_crossing .store occupied
  let sent : StoreWriteClaims := ⟨(List.ofFn m.value.portValues).getD 0 0,
    (List.ofFn report.endpoints).getD (Read.accessorCount plan) 0⟩
  have fields : (input.family .store).memory.writeClaims = sent := by
    simp only [input, CycleResult.ports, found, MemoryClaims.familyMemory, occupied, ↓reduceIte,
      KeyOutput.familyInput]
    rfl
  have bound : 0 < Read.writerCount plan := by
    change 0 < Read.writerCount (readPlan g).toPortPlan
    rw [RecordValueChecked.writer_count, ite_eq_left occupied]
    exact Nat.zero_lt_one
  have protectedEq := first_writer (readHooks (geometry := g) source.native src) data r report
    endpoints ⟨0, bound⟩ rfl
  rw [fields]
  exact ⟨protectedEq.trans (RecordValueChecked.cast_opening p.ram p.trace r.aRam r.p r.r₄
      (Read.Epoch1.writeBits (source.records .store data))).symm,
    (opened occupied).trans (RecordValueChecked.cast_opening p.ram p.trace r.aRam r.p m.value.r₅
      (Read.Epoch1.writeBits (source.records .store data))).symm⟩

/-- Facts available to the joint bytecode and port host about its actual arguments. -/
structure Reports (m : MemoryClaims (geometry := portGeometry p.frame) source.native view
    ((Crossings.fromRouter cycle.after).sources source.records)) : Prop where
  reads : m.reads = cycle.reads source.native
  target : m.memoryTarget = slotTarget (portGeometry p.frame) cycle.fields
  point : (Read.ConfiguredOutput.native (readPlan (portGeometry p.frame)).toPortPlan m.read).p =
    (cycle.reads source.native).toInput.p
  reported :
    let g := portGeometry p.frame
    let src := (Crossings.fromRouter cycle.after).sources source.records
    (m.read, data) ∈ Read.configuredOutputLanguage (readConfig source.native) oracles.bundle
      source.trace (readPlan g).toPortPlan (readHooks (geometry := g) source.native src)
  values :
    let g := portGeometry p.frame
    let src := (Crossings.fromRouter cycle.after).sources source.records
    let r := Read.ConfiguredOutput.native (readPlan g).toPortPlan m.read
    r.values = Read.portTrueValues (readConfig source.native)
      (readHooks (geometry := g) source.native src) (source.trace data) data r.p r.γp r.aRam r.r₄
  endpoints :
    let g := portGeometry p.frame
    let plan := (readPlan g).toPortPlan
    let src := (Crossings.fromRouter cycle.after).sources source.records
    let r := Read.ConfiguredOutput.native plan m.read
    let report := Composition.MemoryClaims.portReport (config := readConfig source.native) plan m.read
    report.endpoints = Read.portEndpoints (readConfig source.native)
      (readHooks (geometry := g) source.native src) data r.p report.draws r.aRam r.r₄
  pending :
    let g := portGeometry p.frame
    let src := (Crossings.fromRouter cycle.after).sources source.records
    let r := Read.ConfiguredOutput.native (readPlan g).toPortPlan m.read
    (Value.pendingOutput (valueView (geometry := g) source.native view src m.reads)
      (r, m.value), data) ∈ Value.outputLanguage (valueTables (geometry := g) source.native view src)
  openings :
    let g := portGeometry p.frame
    let src := (Crossings.fromRouter cycle.after).sources source.records
    let r := Read.ConfiguredOutput.native (readPlan g).toPortPlan m.read
    RecordValueChecked.Openings g source.native view src r data m.value
  store : StoreEndpoints source cycle data m

/-- Start at the configured read postcondition. Only the native sheet is needed
for trace agreement, and the store hooks use the very same crossing records. -/
theorem cycle_value_input (binary : ∀ i j, view.cells data i j = 0 ∨ view.cells data i j = 1) :
    let g := portGeometry p.frame
    let plan := (readPlan g).toPortPlan
    let config := readConfig source.native
    let src := (Crossings.fromRouter cycle.after).sources source.records
    let reads := cycle.reads source.native
    ∀ out : Read.ConfiguredOutput config plan,
      (Read.ConfiguredOutput.native plan out).p = reads.toInput.p →
      (out, data) ∈ Read.configuredOutputLanguage config oracles.bundle source.trace plan
        (readHooks (geometry := g) source.native src) →
      (Value.projectInput (valueView (geometry := g) source.native view src reads)
        (Read.ConfiguredOutput.native plan out), data) ∈
        Value.inputLanguage (valueTables (geometry := g) source.native view src) := by
  intro g plan config src reads out point reported
  exact input_of_read g source.native view src reads (source.trace data) data
    (Read.ConfiguredOutput.native plan out) (RecordValueChecked.same_trace source cycle data binary)
    point (reported_read_values reported)

/-- Every supported value path accepts, retaining the native read and the original
datum. The outgoing claims also retain the full configured read. -/
theorem cycle_value_honest (binary : ∀ i j, view.cells data i j = 0 ∨ view.cells data i j = 1) :
    let g := portGeometry p.frame
    let plan := (readPlan g).toPortPlan
    let config := readConfig source.native
    let src := (Crossings.fromRouter cycle.after).sources source.records
    let reads := cycle.reads source.native
    let v := valueView (geometry := g) source.native view src reads
    ∀ out : Read.ConfiguredOutput config plan,
      (Read.ConfiguredOutput.native plan out).p = reads.toInput.p →
      (out, data) ∈ Read.configuredOutputLanguage config oracles.bundle source.trace plan
        (readHooks (geometry := g) source.native src) →
      ∀ o ∈ support ((Value.recordProtocol _ v (Read.ConfiguredOutput.native plan out)).jointRunAux
          () data true),
        o.2.2 = some o.2.1.1 ∧ o.2.1.1.2 = data ∧
        o.2.1.1.1.1 = Read.ConfiguredOutput.native plan out ∧
        Reports source cycle data
          ⟨reads, slotTarget g cycle.fields, slotTarget_present g cycle.fields, out, o.2.1.1.1.2⟩ := by
  intro g plan config src reads v out point reported o ho
  let r := Read.ConfiguredOutput.native plan out
  have valid := cycle_value_input source cycle data binary out point reported
  obtain ⟨accepted, kept, retained, pending⟩ := record_honest _ v r data valid o ho
  have openings := (RecordValueChecked.output_iff g source.native view src reads r data
    point o.2.1.1.1.2).mp pending
  have endpoints := reported_endpoints reported
  refine ⟨accepted, kept, retained, ?_⟩
  refine ⟨rfl, rfl, point, reported, reported_read_values reported, endpoints, pending, openings, ?_⟩
  exact store_endpoints source cycle data _ endpoints openings.2

/-- The value continuation of the read batch, with the actual slot target and
the original configured output carried all the way to the port input. -/
theorem complete_value
    (rest : MemoryClaims (geometry := portGeometry p.frame) source.native view
      ((Crossings.fromRouter cycle.after).sources source.records) →
        Reduce.Ports.Epoch1.Input (.ofPlaced p.frame) → Batches oracles.bundle)
    (binary : ∀ i j, view.cells data i j = 0 ∨ view.cells data i j = 1)
    (next : ∀ m, Reports source cycle data m →
      (rest m (cycle.ports source.records m)).CompleteAt data) :
    let g := portGeometry p.frame
    let plan := (readPlan g).toPortPlan
    let config := readConfig source.native
    let src := (Crossings.fromRouter cycle.after).sources source.records
    let h := readHooks (geometry := g) source.native src
    let reads := cycle.reads source.native
    let memoryTarget := slotTarget g cycle.fields
    ∀ out : Read.ConfiguredOutput config plan,
      (Read.ConfiguredOutput.native plan out).p = reads.toInput.p →
      (out, data) ∈ Read.configuredOutputLanguage config oracles.bundle source.trace plan h →
      (Batches.applyBatch
        (Value.recordProtocol _ (valueView (geometry := g) source.native view src reads))
        (Read.ConfiguredOutput.native plan out) (PhaseMap.hosted .memoryValue 2) fun values =>
          let claims : MemoryClaims (geometry := g) source.native view src :=
            ⟨reads, memoryTarget, slotTarget_present g cycle.fields, out, values.2⟩
          rest claims (cycle.ports source.records claims)).CompleteAt data := by
  intro g plan config src h reads memoryTarget out point reported
  unfold Batches.applyBatch
  refine Batches.complete_step fun o ho => ?_
  obtain ⟨accepted, kept, _, reports⟩ :=
    cycle_value_honest source cycle data binary out point reported o ho
  refine ⟨accepted, ?_⟩
  rw [kept]
  exact next _ reports

end Cycle

/-- On an unreserved path the only handoffs are honest support of the actual
read and completeness of the joint host and its finish on the resulting reports.
The original sheet interface discharges the cell condition for every datum. -/
theorem complete_withoutInteger {a : Admitted} {frame : Spec.Epoch1.PlacedHeader}
    {time : frame.logT = a.logT} {ram : frame.logKRam = a.logKRam}
    {widths : frame.widths = a.widths}
    {host : JoinHost a (Original.oracles frame a time)}
    (source : CycleSource host (Original.placement frame a time ram widths))
    (cycle : CycleResult host source.links (Original.placement frame a time ram widths))
    (data : frame.Sheets) (absent : frame.placement.integer.isSome = false) :
    let g := portGeometry frame
    let plan := readPlan g
    let config := readConfig source.native
    let src := (Crossings.fromRouter cycle.after).sources source.records
    let h := readHooks (geometry := g) source.native src
    let reads := cycle.reads source.native
    let memoryTarget := slotTarget g cycle.fields
    (∀ o ∈ support ((Read.Epoch1.readProtocol config (Original.bundle frame) source.trace
        plan h (reads.toInput, memoryTarget)).jointRunAux () data true),
      o.2.2 = some o.2.1.1 ∧ o.2.1.1.2 = data ∧
      (Read.ConfiguredOutput.native plan.toPortPlan o.2.1.1.1).p = reads.toInput.p ∧
      (o.2.1.1.1, data) ∈ Read.configuredOutputLanguage config (Original.bundle frame)
        source.trace plan.toPortPlan h) →
    (∀ m, Reports source cycle data m →
      (source.withBytecode cycle m [] fun output =>
        source.finish cycle m output.address
          (fun present => False.elim (Bool.false_ne_true (absent.symm.trans present)))
          output.ports.draws output.ports.point output.ports.fields
          (.original (Original.access frame a))).CompleteAt data) →
    (withoutInteger source absent (Original.access frame a) cycle).CompleteAt data := by
  intro g plan config src h reads memoryTarget read next
  let rest := fun (m : MemoryClaims (geometry := g) source.native (Original.table frame a) src)
      (_ : Reduce.Ports.Epoch1.Input (.ofPlaced frame)) =>
    source.withBytecode cycle m [] fun output =>
      source.finish cycle m output.address
        (fun present => False.elim (Bool.false_ne_true (absent.symm.trans present)))
        output.ports.draws output.ports.point output.ports.fields (.original (Original.access frame a))
  have second := complete_value source cycle data rest (Original.binary frame a data) next
  unfold withoutInteger CycleSource.withMemory CycleResult.withMemory memory Batches.applyBatch
  refine Batches.complete_step fun o ho => ?_
  obtain ⟨accepted, kept, point, reported⟩ := read o ho
  refine ⟨accepted, ?_⟩
  rw [kept]
  exact second o.2.1.1.1 point reported

end BinaryJoltQed.Piop.Composition.Epoch1.ValueSupport
