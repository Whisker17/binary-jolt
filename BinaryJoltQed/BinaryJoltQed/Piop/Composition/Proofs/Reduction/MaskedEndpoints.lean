import BinaryJoltQed.Piop.Composition.Proofs.Reduction.MaskedStores
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.WriterLink

/-!
# Memory endpoints before physical store padding

The late equations transfer to Boolean sums on the logical rows. Their live
records are the original records, so the memory fold, both write points and
all returned fields still refer to the same datum.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.MaskedEndpoints

open Interactive Interaction Verifier Verifier.Transcript Memory
open Router.Cycles (ConfiguredOracles)
open Integer.Bridge (JoinHost)
open Reduce.Cycles (TableView)
open Reduce.Ports (StraddleFamily occupiedFamilies)
open Reduce.Ports.Epoch1 (Tables RanksDecode parameters placedRows portAccessMember)
open Memory.Read (accessorCount writerCount portEndpoints twoPartValue threePartValue)
open Memory.Read.Epoch1 (memoryFold readShare writeBits)
open private CycleSource.reader_count CycleSource.store_index CycleSource.endpoint_at
  CycleSource.cast_access CycleSource.cast_write CycleSource.access_table_at from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.StoreEndpoints

variable {a : Admitted} {oracles : ConfiguredOracles a} {host : JoinHost a oracles}
    {view : TableView a oracles.bundle} {p : Placement view}
    (source : CycleSource host p) (y : CycleResult host source.links p)
    (data : oracles.bundle.Data)
    (claims : MemoryClaims (geometry := portGeometry p.frame) source.native view
      ((Crossings.fromRouter y.after).sources source.records))

private theorem accessor (T : Tables (.ofPlaced p.frame))
    (decodes : ∀ f ∈ occupiedFamilies (portGeometry p.frame),
      RanksDecode (.ofPlaced p.frame) f (T f) (source.tables data f).table.row)
    (all : ∀ z, EqAt (y.ports source.records claims) T z)
    (i : Fin (accessorCount (readPlan (portGeometry p.frame)).toPortPlan)) :
    let g := portGeometry p.frame
    let plan := (readPlan g).toPortPlan
    let sources := (Crossings.fromRouter y.after).sources source.records
    let rd := Read.ConfiguredOutput.native plan claims.read
    let report := Composition.MemoryClaims.portReport (config := readConfig source.native)
      plan claims.read
    let index := Fin.castAdd (writerCount plan) i
    report.endpoints index =
      portEndpoints (readConfig source.native) (readHooks (geometry := g) source.native sources)
        data rd.p report.draws rd.aRam rd.r₄ index := by
  intro g plan sources rd report index
  let f := readerFamily g i
  have lt : i.val < (occupiedFamilies g).length := i.isLt.trans_eq (CycleSource.reader_count g)
  have lookup : f = (occupiedFamilies g)[i.val] := List.getD_eq_getElem _ _ lt
  have mem : f ∈ occupiedFamilies g := by
    rw [lookup]
    exact List.getElem_mem lt
  have unique : (occupiedFamilies g).Nodup :=
    List.Nodup.filter _ (by decide : [StraddleFamily.load, StraddleFamily.store].Nodup)
  have pos : (occupiedFamilies g).idxOf f = i.val := by
    rw [lookup]
    exact unique.idxOf_getElem _ lt
  have occupied : (portGeometry p.frame).occupied f = true := (List.mem_filter.mp mem).2
  obtain ⟨entry, found⟩ := y.has_crossing f occupied
  let I := y.ports source.records claims
  have fields : (I.family f).memory.accessClaim =
        (List.ofFn report.endpoints).getD i.val 0 ∧
      (I.family f).memory.fold = memoryFold (readPlan g) report.draws.2 := by
    simp only [I, CycleResult.ports, found, MemoryClaims.familyMemory, occupied, ↓reduceIte,
      KeyOutput.familyInput]
    exact ⟨congrArg (fun j => (List.ofFn report.endpoints).getD j 0) pos, rfl⟩
  let q := parameters (.ofPlaced p.frame) 0 f
  have member : (portAccessMember (.ofPlaced p.frame) f I q).sum T =
      (I.family f).memory.accessClaim :=
    all 0 f mem .portAccess (by cases f <;> decide)
  let reads := sources.reads f data
  have sum : (I.family f).memory.accessClaim =
      (I.family f).memory.fold * twoPartValue I.shared.address I.shared.read
        (fun k j => readShare reads.records reads.memoryWeight k.val j.val) :=
    member.symm.trans (source.access_eq y claims data f occupied T q (decodes f mem))
  rw [fields.1, fields.2] at sum
  refine (CycleSource.endpoint_at report.endpoints index).symm.trans (sum.trans ?_)
  refine Eq.trans ?_ (CycleSource.access_table_at g source.native sources data rd report i)
  exact congrArg (memoryFold (readPlan g) report.draws.2 * ·)
    (CycleSource.cast_access p.ram p.trace rd.aRam rd.r₄
      (readShare reads.records reads.memoryWeight))

private theorem writer (T : Tables (.ofPlaced p.frame))
    (store : StraddleFamily.store ∈ occupiedFamilies (portGeometry p.frame) →
      RanksDecode (.ofPlaced p.frame) .store (T .store) (source.tables data .store).table.row)
    (all : ∀ z, EqAt (y.ports source.records claims) T z) :
    let g := portGeometry p.frame
    let plan := (readPlan g).toPortPlan
    let sources := (Crossings.fromRouter y.after).sources source.records
    let rd := Read.ConfiguredOutput.native plan claims.read
    let report := Composition.MemoryClaims.portReport (config := readConfig source.native)
      plan claims.read
    RecordValueChecked.WriterEndpoint source y data claims ∧
      ∀ i : Fin (writerCount plan),
        report.endpoints (Fin.natAdd (accessorCount plan) i) =
          portEndpoints (readConfig source.native) (readHooks (geometry := g) source.native sources)
            data rd.p report.draws rd.aRam rd.r₄ (Fin.natAdd (accessorCount plan) i) := by
  intro g plan sources rd report
  let I := y.ports source.records claims
  let bits := writeBits (source.records .store data)
  let share := fun r : Fin p.frame.logT → F128 =>
    threePartValue I.shared.address I.shared.wordBits r (fun k z j => bits k.val z.val j.val)
  have both (occupied : (portGeometry p.frame).occupied .store = true) :
      share I.shared.value = (I.family .store).memory.writeClaims.written ∧
      share I.shared.read = (I.family .store).memory.writeClaims.protectedShare := by
    have mem : StraddleFamily.store ∈ occupiedFamilies (portGeometry p.frame) :=
      List.mem_filter.mpr ⟨by decide, occupied⟩
    exact LateParameters.separate_write all mem (share I.shared.value) (share I.shared.read)
      (fun q => source.write_eq y claims data occupied T q (store mem))
  refine ⟨fun occupied => (both occupied).1.symm, ?_⟩
  intro i
  obtain ⟨occupied, index⟩ := CycleSource.store_index g i
  change (portGeometry p.frame).occupied .store = true at occupied
  obtain ⟨entry, found⟩ := y.has_crossing .store occupied
  have field : (I.family .store).memory.writeClaims.protectedShare =
      (List.ofFn report.endpoints).getD (accessorCount plan) 0 := by
    dsimp only [report, plan, g]
    simp only [I, CycleResult.ports, found, MemoryClaims.familyMemory, occupied, ↓reduceIte,
      KeyOutput.familyInput]
  refine (CycleSource.endpoint_at report.endpoints
    (Fin.natAdd (accessorCount plan) i)).symm.trans ?_
  rewrite [Fin.val_natAdd, index, Nat.add_zero, portEndpoints, Fin.append_right]
  exact field.symm.trans ((both occupied).2.symm.trans
    (CycleSource.cast_write p.ram p.trace rd.aRam rd.p rd.r₄ bits))

/-- Recover the shared writer target and both endpoint vectors from the
original member equations. The logical table is local to the sum proofs.
An occupied family can have zero live records, and the fold may vanish.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/members.rs::member_target` -/
theorem endpoints_of_members
    (cycles : BadCycle.Valid p data) (base : ∀ address, BasePoint p.frame (p.bit data) address)
    (all : ∀ z, EqAt (y.ports source.records claims) (placedRows p.frame (p.bit data)) z) :
    let g := portGeometry p.frame
    let plan := (readPlan g).toPortPlan
    let sources := (Crossings.fromRouter y.after).sources source.records
    let rd := Read.ConfiguredOutput.native plan claims.read
    let report := Composition.MemoryClaims.portReport (config := readConfig source.native)
      plan claims.read
    RecordValueChecked.WriterEndpoint source y data claims ∧
      report.endpoints = portEndpoints (readConfig source.native)
        (readHooks (geometry := g) source.native sources) data rd.p report.draws rd.aRam rd.r₄ ∧
      claims.value.portValues = Value.portValuesAt (valueTables (geometry := g) source.native view
        sources) rd.aRam rd.p claims.value.r₅ data := by
  intro g plan sources rd report
  let U := MaskedStores.mask (placedRows p.frame (p.bit data))
  have ranks := MaskedStores.ranksDecode source data cycles base
  have sums : ∀ z, EqAt (y.ports source.records claims) U z :=
    fun z => MaskedStores.eqAt (all z)
  have access := accessor source y data claims U ranks sums
  have writes := writer source y data claims U (ranks .store) sums
  refine ⟨writes.1, ?_, ?_⟩
  · funext i
    exact Fin.addCases (fun j => access j) (fun j => writes.2 j) i
  · exact (RecordValueChecked.writer_iff g source.native view sources data rd.aRam rd.p
      claims.value).mpr (RecordValueChecked.store_of_endpoint source y data claims writes.1)

/-- The value protocol consumes the native read and its returned datum. Attach
its claims to the full read output before projecting the protected equations.
Accessors come first in reservation order. A store follows them at the read
point and has value index zero, even when a load precedes it.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs::PortBatchInputs::new` -/
theorem writer_and_endpoints
    (trRead : OracleTranscript (Read.configuredProtocolSpec
      (readPlan (portGeometry p.frame)).toPortPlan a.logKRam a.logT))
    (trValue : OracleTranscript (Value.valueEvaluationProtocolSpec a.logT
      (Read.writerCount (readPlan (portGeometry p.frame)).toPortPlan)))
    (cycles : BadCycle.Valid p data) (base : ∀ address, BasePoint p.frame (p.bit data) address) :
    let g := portGeometry p.frame
    let plan := (readPlan g).toPortPlan
    let sources := (Crossings.fromRouter y.after).sources source.records
    let reads := y.reads source.native
    let target := slotTarget g y.fields
    let rd := (Read.Epoch1.readProtocol (readConfig source.native) oracles.bundle
      source.trace (readPlan g) (readHooks (geometry := g) source.native sources)
      (reads.toInput, target)).eval data trRead
    let r := Read.ConfiguredOutput.native plan rd.2.1
    let upstream := valueView (geometry := g) source.native view sources reads
    let values := (Value.recordProtocol _ upstream r).eval rd.2.2 trValue
    let m : MemoryClaims (geometry := g) source.native view sources :=
      ⟨reads, target, slotTarget_present g y.fields, rd.2.1, values.2.1.2⟩
    let report := Composition.MemoryClaims.portReport (config := readConfig source.native)
      plan rd.2.1
    CheckedPorts.BeforeCoefficients source y m data →
    RecordValueChecked.WriterEndpoint source y data m ∧
      report.endpoints = portEndpoints (readConfig source.native)
        (readHooks (geometry := g) source.native sources) data r.p report.draws r.aRam r.r₄ ∧
      values.2.1.2.portValues = Value.portValuesAt (valueTables (geometry := g) source.native view
        sources) r.aRam r.p values.2.1.2.r₅ data := by
  intro g plan sources reads target rd r upstream values m report before
  clear_value values
  clear_value rd
  exact endpoints_of_members source y data m cycles base before.2

end BinaryJoltQed.Piop.Composition.Epoch1.MaskedEndpoints
