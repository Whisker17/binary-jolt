import BinaryJoltQed.Piop.Composition.Proofs.Reduction.CheckedPorts
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.EpochReadChecked
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.RecordValueChecked
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.StoreEndpoints

/-!
# Store writes at the two memory returns

The late equations vary the protection coefficient with the memory record
fixed. They recover the written share at the value point in shared coordinates
and the protected share in the read endpoint vector. The value batch carries
that vector and the earlier obligations through its own draws.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.WriterLink

open Interactive Interaction PFunctor FreeM Protocol Verifier Verifier.Transcript
open Memory
open Router.Cycles (ConfiguredOracles)
open Router.Slots (Checked Errors)
open Integer.Bridge (JoinHost)
open Reduce.Cycles (TableView CanonicalClaimsHold)
open Reduce.Ports (StraddleFamily occupiedFamilies)
open Reduce.Ports.Epoch1 (RanksDecode placedRows)
open CrossingRegistration (Decode)
open Memory.Bytecode.HostComposition (errors)
open private CycleSource.claim_endpoints from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.StoreEndpoints

variable {a : Admitted} {oracles : ConfiguredOracles a} {host : JoinHost a oracles}
    {view : TableView a oracles.bundle} {p : Placement view}
    (source : CycleSource host p) (y : CycleResult host source.links p)
    (data : oracles.bundle.Data)

/-- Only a reserved store needs decoding. Its two openings use the same live
increments, including when there are no live records.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/members.rs::member_target` -/
theorem writer_of_members
    (m : MemoryClaims (geometry := portGeometry p.frame) source.native view
      ((Crossings.fromRouter y.after).sources source.records))
    (store : StraddleFamily.store ∈ occupiedFamilies (portGeometry p.frame) →
      RanksDecode (.ofPlaced p.frame) .store (placedRows p.frame (p.bit data) .store)
        (source.tables data .store).table.row)
    (all : ∀ z, EqAt (y.ports source.records m) (placedRows p.frame (p.bit data)) z) :
    RecordValueChecked.WriterEndpoint source y data m := by
  unfold RecordValueChecked.WriterEndpoint
  intro input occupied
  have mem : StraddleFamily.store ∈ occupiedFamilies (portGeometry p.frame) :=
    List.mem_filter.mpr ⟨by decide, occupied⟩
  let bits := Read.Epoch1.writeBits (source.records .store data)
  let share := fun r : Fin p.frame.logT → F128 =>
    Read.threePartValue input.shared.address input.shared.wordBits r
      (fun k z j => bits k.val z.val j.val)
  have both := LateParameters.separate_write all mem (share input.shared.value)
    (share input.shared.read) (fun params =>
      source.write_eq y m data occupied (placedRows p.frame (p.bit data)) params (store mem))
  exact both.1.symm

variable (trRead : OracleTranscript (Read.configuredProtocolSpec
    (readPlan (portGeometry p.frame)).toPortPlan a.logKRam a.logT))

/-- The read report keeps folded accessors in family order, then the protected
writer if present. The value writer has index zero with or without a load.
Both projections use the full read return and the claims appended to it.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs::PortBatchInputs::new` -/
theorem writer_and_endpoints
    (trValue : OracleTranscript (Value.valueEvaluationProtocolSpec a.logT
      (Read.writerCount (readPlan (portGeometry p.frame)).toPortPlan)))
    (dec : Decode source data) :
    let g := portGeometry p.frame
    let plan := (readPlan g).toPortPlan
    let src := (Crossings.fromRouter y.after).sources source.records
    let reads := y.reads source.native
    let target := slotTarget g y.fields
    let rd := (Read.Epoch1.readProtocol (readConfig source.native) oracles.bundle
      source.trace (readPlan g) (readHooks (geometry := g) source.native src)
      (reads.toInput, target)).eval data trRead
    let r := Read.ConfiguredOutput.native plan rd.2.1
    let v := valueView (geometry := g) source.native view src reads
    let result := (Value.recordProtocol _ v r).eval rd.2.2 trValue
    let m : MemoryClaims (geometry := g) source.native view src :=
      ⟨reads, target, slotTarget_present g y.fields, rd.2.1, result.2.1.2⟩
    let report := Composition.MemoryClaims.portReport (config := readConfig source.native)
      plan rd.2.1
    (∀ z, EqAt (y.ports source.records m) (placedRows p.frame (p.bit data)) z) →
    RecordValueChecked.WriterEndpoint source y data m ∧
      report.endpoints = Read.portEndpoints (readConfig source.native)
        (readHooks (geometry := g) source.native src) data r.p report.draws r.aRam r.r₄ := by
  exact fun all =>
    ⟨writer_of_members source y data _ (dec .store) all,
      (source.endpoints_of_members y data trRead trValue dec all).1⟩

private theorem reports_of_before
    (m : MemoryClaims (geometry := portGeometry p.frame) source.native view
      ((Crossings.fromRouter y.after).sources source.records))
    (dec : Decode source data) {d : oracles.bundle.Data} (stable : d = data) (C : Prop) :
    let g := portGeometry p.frame
    let plan := (readPlan g).toPortPlan
    let src := (Crossings.fromRouter y.after).sources source.records
    let r := Read.ConfiguredOutput.native plan m.read
    let report := Composition.MemoryClaims.portReport (config := readConfig source.native)
      plan m.read
    (CheckedPorts.BeforeCoefficients source y m data ∧
      (∃ out, CanonicalClaimsHold (source.nativeInput y m out) (fieldTable (source.trace data))) ∧
      C) →
    RecordValueChecked.Reports source y d m ∧
      report.endpoints = Read.portEndpoints (readConfig source.native)
        (readHooks (geometry := g) source.native src) data r.p report.draws r.aRam r.r₄ ∧ C := by
  subst d
  intro g plan src r report h
  have parts := (CheckedPorts.before_iff source y m data).mp h.1
  exact ⟨⟨parts.1.2.1.1, h.2.1, writer_of_members source y data m (dec .store) parts.2⟩,
    (CycleSource.claim_endpoints source y m data dec parts.2).1, h.2.2⟩

set_option maxHeartbeats 800000 in
/-- Bind the value batch at the evaluated read. The continuation protects
the pre-coefficient claims, the canonical witness and any fixed restrictions
in `C`. The read openings are returned at the original datum and word point.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
theorem checked_value_bind (C : Prop)
    {q : OracleProtocolSpec} [Choreo.HasUniformChallenges q]
    (rest : MemoryClaims (geometry := portGeometry p.frame) source.native view
      ((Crossings.fromRouter y.after).sources source.records) → Batches oracles.bundle)
    (runs : ∀ m, (rest m).Follows q) (later : Errors q)
    (binary : ∀ i j, view.cells data i j = 0 ∨ view.cells data i j = 1)
    (dec : Decode source data) :
    let g := portGeometry p.frame
    let plan := (readPlan g).toPortPlan
    let src := (Crossings.fromRouter y.after).sources source.records
    let reads := y.reads source.native
    let target := slotTarget g y.fields
    let rd := (Read.Epoch1.readProtocol (readConfig source.native) oracles.bundle
      source.trace (readPlan g) (readHooks (geometry := g) source.native src)
      (reads.toInput, target)).eval data trRead
    let r := Read.ConfiguredOutput.native plan rd.2.1
    let report := Composition.MemoryClaims.portReport (config := readConfig source.native)
      plan rd.2.1
    let v := valueView (geometry := g) source.native view src reads
    let attach := fun values => (⟨reads, target, slotTarget_present g y.fields, rd.2.1, values⟩ :
      MemoryClaims (geometry := g) source.native view src)
    let batch := Batches.applyBatch (Value.recordProtocol _ v) r (PhaseMap.hosted .memoryValue 2)
      (fun u => rest (attach u.2))
    let spec := Value.valueEvaluationProtocolSpec a.logT (Read.writerCount plan)
    let schedule := FreeM.append spec fun _ => q
    (∀ tr : OracleTranscript spec,
      let result := (Value.recordProtocol _ v r).eval rd.2.2 tr
      let m := attach result.2.1.2
      (∀ check ∈ result.1, check.holds = true) → result.2.1.1 = r → result.2.2 = data →
      Checked ((rest m).run q (runs m)) result.2.2
        (CheckedPorts.BeforeCoefficients source y m data ∧
          (∃ out, CanonicalClaimsHold (source.nativeInput y m out) (fieldTable (source.trace data))) ∧
          C) (fun _ _ => True) later) →
    ∀ h : batch.Follows schedule, Checked (batch.run schedule h) rd.2.2
      (r.values = Read.portTrueValues (readConfig source.native)
        (readHooks (geometry := g) source.native src) (source.trace data) data
          reads.toInput.p r.γp r.aRam r.r₄ ∧
        report.endpoints = Read.portEndpoints (readConfig source.native)
          (readHooks (geometry := g) source.native src) data reads.toInput.p report.draws r.aRam r.r₄ ∧
        C)
      (fun _ _ => True)
      (errors (Value.valueEvaluationRoundError a.logT (Read.writerCount plan)) later) := by
  intro g plan src reads target rd r report v attach batch spec schedule next h
  have stable : rd.2.2 = data :=
    EpochReadChecked.read_stable (readConfig source.native) oracles.bundle source.trace
      (readPlan g) (readHooks (geometry := g) source.native src) reads.toInput target data trRead
  have point : r.p = reads.toInput.p :=
    readProtocol_point (readConfig source.native) oracles.bundle source.trace (readPlan g)
      (readHooks (geometry := g) source.native src) (reads.toInput, target) data trRead
  have cells : ∀ i j, view.cells rd.2.2 i j = 0 ∨ view.cells rd.2.2 i j = 1 := by
    rw [stable]
    exact binary
  let endpoints := report.endpoints = Read.portEndpoints (readConfig source.native)
    (readHooks (geometry := g) source.native src) data r.p report.draws r.aRam r.r₄
  refine Checked.weaken (RecordValueChecked.checked_return_bind source y data trRead
    (endpoints ∧ C) rest runs later cells ?_ h) ?_ (fun _ _ ok => ok)
  · intro tr result m passed kept same
    exact (next tr passed kept (same.trans stable)).weaken
      (reports_of_before source y data m dec stable C) (fun _ _ ok => ok)
  · rintro ⟨values, vector, fixed⟩
    unfold endpoints at vector
    rw [stable, point] at values
    rw [point] at vector
    exact ⟨values, vector, fixed⟩

end BinaryJoltQed.Piop.Composition.Epoch1.WriterLink
