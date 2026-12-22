import BinaryJoltQed.Piop.Composition.Defs.Memory
import BinaryJoltQed.Piop.Memory.Value.Defs.Epoch1
import BinaryJoltQed.Piop.Memory.Read.Defs.Epoch1.Protocol
import BinaryJoltQed.Piop.Router.Slots.Defs.Virtual
import BinaryJoltQed.Spec.Defs.Machine.Epoch1

/-!
# The epoch-1 memory batches

The batches run on an admitted epoch-1 header (`Placement`). Its placement passed admission, so
each crossing family occupies the rectangles of `Spec.Epoch1.straddleSegments`: the store's
increment segment, then the cycle and base pointer blocks. An absent family has no rectangle.

In epoch 1 the two crossing families read their words virtually and only the store writes. The
read batch runs at the comparison-free plan `readPlan`: it draws the output point with the
register coefficients, then the protection draw $(q, \gamma_p, f)$ as one phase. The slot exit
supplies $c_{\rm mem}$ exactly when a family reads virtually. Its presence check therefore always
passes, even for dishonest field values (`slotTarget_present`). The port tables come from the
committed records of the families and the weights of the bridge's `RamPre` endpoints.
The value batch reads the same port writes. A family hands `reduce.ports` its fold, its
read-address opening at $r_4$, and for the store the two write-address openings at $r_5$ and
$r_4$. No family hands it a comparison or an increment target from this batch. An absent
family passes nothing.

## Main definitions

* `portGeometry`, `Placement`: the port geometry of an admitted epoch-1 header.
* `readPlan`, `readerFamily`: the plan of the occupied families and the family of each reader.
* `memoryExitShape`, `slotTarget`: the memory target from the slot exit.
* `MemorySources`, `MemorySources.reads`: the committed records and endpoint weights of each
  family.
* `readHooks`, `valueTables`: the port tables of the two batches.
* `MemoryClaims`, `valueView`, `memory`: the two batches and their results.
* `FamilyMemory`, `MemoryClaims.familyMemory`: what each family passes to `reduce.ports`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1

open Interactive Interaction Verifier.Transcript Memory Reduce.Ports
open Read.Epoch1 (ReadPlan crossingFamily FamilyReads RecordWeights crossingReads recordHooks
  memoryFold targetPresent readProtocol)
open Ports.Epoch1 (CommittedRecord)
open VirtualOperands (ExitShape PortExit)
open Reduce.Cycles (TableView)

variable {admitted : Verifier.Admitted} {bundle : OracleBundle}

/-- **The port geometry of an epoch-1 header**: the trace and RAM exponents of the header, and
each crossing family's reserved ranks. A family with no reserved rank is absent.
`crates/binary-jolt-verifier/src/statement/straddle.rs::FamilyDescriptor::straddle_table` -/
def portGeometry (frame : Spec.Epoch1.PlacedHeader) : PortGeometry where
  logCycles := frame.logT
  logRamWords := frame.logKRam
  recordCapacity := frame.ranks
  occupied family := frame.ranks family != 0

/-- **The admitted epoch-1 header of the memory batches.** Its placement passed admission, so the
rectangle sizes are the epoch-1 crossing prefix (`Spec.Epoch1.Header.prefix`) followed by the M
segments. The memory batches use the header's trace and RAM exponents and its committed sheets.
`crates/binary-jolt-verifier/src/statement/straddle.rs::placed_straddles`,
`crates/binary-jolt-arith/src/straddle/geometry.rs::Family::segments` -/
structure Placement (view : TableView admitted bundle) where
  /-- The admitted header and its placement. -/
  frame : Spec.Epoch1.PlacedHeader
  /-- The memory batches use the header's trace exponent. -/
  trace : frame.logT = admitted.logT
  /-- The memory batches use the header's RAM exponent. -/
  ram : frame.logKRam = admitted.logKRam
  /-- The memory batches read the columns of the header's selected chunk widths.
  `crates/binary-jolt-verifier/src/statement.rs::CheckedInputs::layout` -/
  widths : frame.widths = admitted.widths
  /-- The committed sheets contain exactly the rows of the placement. -/
  sheets : view.logCommittedSheets = frame.placement.logSheets

-- One reserved load at trace exponent 8 and RAM exponent 10 occupies 8 cycle and 10 base pointer
-- rectangles, as in Rust.
#guard (Spec.Epoch1.Header.prefix (configuration := Bytecode.Configuration.rv64imZicclsm)
  (logT := 8) ⟨10, 0, [⟨.straddleLoad 0, 1, some 1⟩]⟩).segments.length == 18

variable {geometry : PortGeometry}

/-- **The epoch-1 read plan**: one family per occupied crossing family, in key order, reading
virtually, with only the store writing.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamPortPlan::with_straddle` -/
def readPlan (geometry : PortGeometry) : ReadPlan :=
  (occupiedFamilies geometry).map fun family => crossingFamily (family == .store)

/-- The slot exit for masks 0–3. There are no post-state providers. Either occupied crossing
family requires the single joint RAM target.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` -/
def memoryExitShape (geometry : PortGeometry) : ExitShape :=
  .slots 0 (geometry.occupied .load || geometry.occupied .store)

/-- The memory target from the port fields that the prover sent in the slot prefix. Without
a prefix the port field vector is empty.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_inputs` -/
def slotTarget (geometry : PortGeometry)
    (fields : Fin (memoryExitShape geometry).fieldCount → F128) : Option F128 :=
  (PortExit.ofFields (memoryExitShape geometry) (List.ofFn fields)).memory

/-- The memory batch uses the same field as the slot prefix. -/
theorem slotTarget_eq_memory {domain : Router.Slots.TraceDomain}
    (output : Router.Slots.Virtual.VirtualOutput domain (memoryExitShape geometry)) :
    slotTarget geometry output.port = output.portExit.memory := rfl

/-- The target presence check succeeds for every slot message of the admitted shape. In
particular, Rust cannot reject between $\gamma_p$ and $f$ on this path.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamReadPorts::read_memory` -/
theorem slotTarget_present (geometry : PortGeometry)
    (fields : Fin (memoryExitShape geometry).fieldCount → F128) :
    targetPresent (readPlan geometry).toPortPlan (slotTarget geometry fields) = true := by
  revert fields
  simp only [slotTarget, memoryExitShape, readPlan, occupiedFamilies, List.filter_cons,
    List.filter_nil]
  cases geometry.occupied .load <;> cases geometry.occupied .store <;> intro fields <;> rfl

/-- The crossing family of each virtual reader. Every occupied family reads virtually, so the
readers are the occupied families in order. -/
def readerFamily (geometry : PortGeometry)
    (reader : Fin (Read.accessorCount (readPlan geometry).toPortPlan)) : StraddleFamily :=
  (occupiedFamilies geometry).getD reader.val .load

/-- **The record data of the crossing families**: the committed records of each family and the
record weights of its lane-0 and lane-1 `RamPre` endpoints. The bridge registers the endpoints
before the read batch, so the weights are fixed data here.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint::register` -/
structure MemorySources (bundle : OracleBundle) where
  /-- The committed records of each family, read from the committed data. -/
  records : StraddleFamily → bundle.Data → List CommittedRecord
  /-- The lane-0 and lane-1 endpoint weights of each family, by record. -/
  weights : StraddleFamily → (ℕ → F128) × (ℕ → F128)

/-- The reads of one crossing family: its records with its two `RamPre` endpoints. -/
def MemorySources.reads (sources : MemorySources bundle) (family : StraddleFamily)
    (data : bundle.Data) : FamilyReads :=
  crossingReads (sources.records family data) (sources.weights family).1
    (sources.weights family).2

variable (native : Bytecode.NativeConfiguration admitted) (view : TableView admitted bundle)
  (sources : MemorySources bundle)

/-- **The epoch-1 read hooks**: each reader's share from its family's records and summed
endpoint weights, and the store's write-address share from its records. -/
def readHooks : Read.PortHooks (readConfig native) bundle (readPlan geometry).toPortPlan :=
  recordHooks (readPlan geometry)
    (fun reader data => sources.reads (readerFamily geometry reader) data)
    (fun _ data => sources.records .store data)

/-- **The epoch-1 value tables**: the native trace columns of sheet zero, and the store's committed
port writes as the only port write table. No old-word table is committed. -/
def valueTables : Value.ValueConfig :=
  Value.ValueConfig.withRecords
    { logT := admitted.logT
      widths := admitted.widths
      pub := native.pub
      protectedWords := admitted.protectedWords
      Oracle := bundle
      trace data cycle := Reduce.Cycles.sheetZero (view.traceRow data cycle)
      portCount := 0
      portWrite := Fin.elim0 }
    (Read.writerCount (readPlan geometry).toPortPlan) fun _ data => sources.records .store data

/-- **The results of the two epoch-1 memory batches**: the router claims they read, the bridge
target, the read output and the value claims.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
structure MemoryClaims where
  /-- The router point and the four router values that the read batch reduces. -/
  reads : Read.ReadSources (readConfig native)
  /-- The bridge target $c_{\rm mem}$ of the crossing reads, present exactly when a family is
  occupied. -/
  memoryTarget : Option F128
  /-- The slot exit and the virtual read plan agree on presence. -/
  present : targetPresent (readPlan geometry).toPortPlan memoryTarget = true
  /-- The read point, openings and protection draw. -/
  read : Read.ConfiguredOutput (readConfig native) (readPlan geometry).toPortPlan
  /-- The cycle point and openings of the value batch. -/
  value : Value.ValueClaims (valueTables (geometry := geometry) native view sources)

/-- The value batch reads the three value claims and the protection coefficient of the read
batch, at its point in address-first order.
`crates/binary-jolt-verifier/src/stages/memory/value/verify.rs::from_upstream_with_evaluators` -/
def valueView (reads : Read.ReadSources (readConfig native)) :
    Value.UpstreamView (valueTables (geometry := geometry) native view sources)
      (Read.ReadOutput (readConfig native)) where
  registersVal read := read.values.registersVal
  ramVal read := read.values.ramVal
  ramFinal read := read.values.ramFinal
  readPoint read := Fin.append read.aRam read.r₄
  routerPoint _ := reads.x
  γp read := read.γp

/-- **Run the epoch-1 memory batches** on the geometry of an admitted header. The read batch
takes $c_{\rm mem}$ from the slot fields of that header. Its presence check always passes by
`slotTarget_present`, so the protection coefficient and the optional fold form one phase.
The three draws are the output, protection and batching draws. The rounds follow, then the
value batch.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
def memory (placement : Placement view) (trace : bundle.Data → BitTable admitted)
    (reads : Read.ReadSources (readConfig native))
    (portFields : Fin (memoryExitShape (portGeometry placement.frame)).fieldCount → F128)
    (rest : MemoryClaims (geometry := portGeometry placement.frame) native view sources →
      Batches bundle) : Batches bundle :=
  let geometry := portGeometry placement.frame
  let memoryTarget := slotTarget geometry portFields
  let plan := (readPlan geometry).toPortPlan
  Batches.applyBatch
    (readProtocol (readConfig native) bundle trace (readPlan geometry) (readHooks native sources))
    (reads.toInput, memoryTarget) (PhaseMap.hosted .memoryRead 3) fun result =>
      Batches.applyBatch
        (Value.recordProtocol _ (valueView (geometry := geometry) native view sources reads))
        (Read.ConfiguredOutput.native plan result) (PhaseMap.hosted .memoryValue 2) fun values =>
          rest ⟨reads, memoryTarget, slotTarget_present geometry portFields, result, values.2⟩

-- With no occupied family, a supplied bridge target fails the presence check.
example (target : F128) :
    targetPresent (readPlan ⟨8, 10, fun _ => 0, fun _ => false⟩).toPortPlan (some target) = false :=
      rfl

/-- **What one crossing family passes to `reduce.ports`**: the fold $f$ of $c_{\rm mem}$, its
read-address opening $\mathrm{RA}_P(a_{\rm ram}, r_4)$, and for the store its write-address
openings at $r_5$ and $r_4$. It passes no comparison and no increment target.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/members.rs::FamilyBound` -/
structure FamilyMemory (family : StraddleFamily) where
  /-- The fold $f$ of the virtual read. -/
  fold : F128
  /-- $\mathrm{RA}_P(a_{\rm ram}, r_4)$. -/
  accessClaim : F128
  /-- The store's write-address openings. -/
  writeClaims : WriteClaims family

namespace MemoryClaims

variable {native view sources} (claims : MemoryClaims (geometry := geometry) native view sources)

/-- **The memory claims of one occupied crossing family**, and none for an absent family. The
readers are the occupied families in order, so the family's position is its read-address
opening, and the store's write-address opening at $r_4$ follows every read-address opening.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs::PortBatchInputs::new` -/
def familyMemory (family : StraddleFamily) : Option (FamilyMemory family) :=
  let plan := (readPlan geometry).toPortPlan
  let report := Composition.MemoryClaims.portReport (config := readConfig native) plan claims.read
  let endpoints := List.ofFn report.endpoints
  if geometry.occupied family then
    some { fold := memoryFold (readPlan geometry) report.draws.2
           accessClaim := endpoints.getD ((occupiedFamilies geometry).idxOf family) 0
           writeClaims := match family with
             | .load => ()
             | .store => (⟨(List.ofFn claims.value.portValues).getD 0 0,
                 endpoints.getD (Read.accessorCount plan) 0⟩ : StoreWriteClaims) }
  else none

end MemoryClaims

end BinaryJoltQed.Piop.Composition.Epoch1
