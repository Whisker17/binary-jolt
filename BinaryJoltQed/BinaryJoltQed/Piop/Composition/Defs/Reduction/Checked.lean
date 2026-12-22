import BinaryJoltQed.Piop.Composition.Defs.Reduction.FromMemory

/-!
# Checked crossing batches

The cycle check and reduction read the same key draws and claims. The memory reads and
the pushed cycle weights use the same decoded crossing tables.

## Main definitions

* `CycleSource.links` reads both coefficients and the target from the linked statement.
* `CycleSource.run` runs the checked batch, then draws the crossing coefficients.
* `CycleSource.withMemory` projects the same records for the two memory checks.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1

open scoped Interactive.Choreo.ProtocolNotation
open Interactive Interaction PFunctor FreeM Protocol Verifier Verifier.Transcript Router.Cycles Integer.Bridge
open Reduce.Ports
open Reduce.Ports.Epoch1 (Geometry)
open Ports.Epoch1 (CommittedRecord ofCrossing)
open Reduce.Cycles (TableView)
open BinaryJoltQed.Records.PublicTiles (cubeWeight)

variable {admitted : Admitted} {oracles : ConfiguredOracles admitted}
    {host : JoinHost admitted oracles}
    {view : TableView admitted oracles.bundle} {placement : Placement view}

/-- The registered crossings use the occupied families in order and the admitted table sizes. -/
def registrationLayout {bundle : OracleBundle} (geometry : Geometry)
    (entries : List (Join.CrossingGather bundle)) : Prop :=
  entries.map (·.family) = occupiedFamilies geometry.ports ∧
    ∀ c ∈ entries, c.shape.census = geometry.census c.family ∧
      c.shape.ranks = geometry.ports.recordCapacity c.family ∧
      c.table.logRecords = geometry.recordBits c.family

/-- The post-batch draws and openings preserve every registration in order. -/
theorem crossingLayout_iff (geometry : Geometry) (after : host.AfterBatch) :
    crossingLayout geometry (host.crossingInputs after.output after.betas) ↔
      registrationLayout geometry host.registered.crossings := by
  rw [← (host.crossingInputs_order after).1]
  simp only [crossingLayout, registrationLayout, List.map_map, Function.comp_def,
    List.forall_mem_map]

/-- The table projections and the static layout of a registered host. -/
structure CycleSource (host : JoinHost admitted oracles) (placement : Placement view) where
  /-- The native output preserves the input slot, the sampled cycle and the link draws. -/
  contract : host.native.OutputContract
  /-- The native columns for the kind and address. -/
  native : Memory.Bytecode.NativeConfiguration admitted
  /-- The registration and the native bytecode use the same instruction set. -/
  configuration : native.configuration = placement.frame.registration.configuration
  /-- The host includes the key links in the admitted order. -/
  families : host.families = cycleFamilies (portGeometry placement.frame)
    placement.frame.placement.integer.isSome
  /-- The crossing registrations match the placement before the cycle batch runs. -/
  layout : registrationLayout (.ofPlaced placement.frame) host.registered.crossings

namespace Placement

variable {bundle : OracleBundle} {v : TableView admitted bundle} (p : Placement v)

/-- The same committed cells, indexed at the dimensions in the placed header. -/
def field (data : bundle.Data) (i : Fin (2 ^ p.frame.logT))
    (j : Fin (256 * 2 ^ p.frame.placement.logSheets)) : F128 :=
  v.cells data (Fin.cast (congrArg (2 ^ ·) p.trace) i)
    (Fin.cast (congrArg (fun n => 256 * 2 ^ n) p.sheets.symm) j)

/-- The Boolean projection of the committed cells. Its field interpretation is
exact when each committed entry is binary. -/
def bit (data : bundle.Data) (i : Fin (2 ^ p.frame.logT))
    (j : Fin (256 * 2 ^ p.frame.placement.logSheets)) : Bool :=
  decide (p.field data i j = 1)

/-- Read each sheet in the order used by the cycle reduction. -/
def witness (data : bundle.Data) : p.frame.Sheets :=
  fun sheet cycle column => p.bit data cycle ⟨sheet.val * 256 + column.val, by omega⟩

end Placement

namespace CycleSource

variable (source : CycleSource host placement)

/-- The native trace is sheet zero of the same committed witness. -/
def trace (_source : CycleSource host placement) (data : oracles.bundle.Data) : BitTable admitted :=
  fun cycle column => placement.witness data ⟨0, Nat.two_pow_pos _⟩
    (Fin.cast (congrArg (2 ^ ·) placement.trace.symm) cycle) column

/-- Decode the live pointers and increments directly from the placed cells. -/
def tables (_source : CycleSource host placement) (data : oracles.bundle.Data)
    (family : StraddleFamily) : ReservedTable (portGeometry placement.frame) family :=
  ⟨placement.frame.decodeTable (placement.witness data) family, rfl⟩

/-- The decoded table uses the admitted census. -/
theorem census (data : oracles.bundle.Data) (family : StraddleFamily) :
    (source.tables data family).table.census = placement.frame.census family := rfl

/-- The decoded table has one entry per physical rank. -/
theorem ranks (data : oracles.bundle.Data) (family : StraddleFamily) :
    (source.tables data family).table.ranks = placement.frame.ranks family := rfl

include source in
/-- The points and link data read by memory and reduction are those of the checked router. -/
theorem output_points (output : host.Output) :
    host.native.batch.outputSlotPoint (host.nativeOut output) =
        (host.native.view output.linked.statement).slotPoint ∧
      host.cyclePoint output = output.point ∧
      host.native.batch.outputLinks (host.nativeOut output) = output.linked.links :=
  source.contract output.linked output.point output.nativeOpening

include source in
/-- Without a slot gather no crossing is occupied, so the native slot exit has no fields. -/
theorem empty (h : host.registered.gathers = []) : host.exit.fieldCount = 0 := by
  have hc : host.registered.crossings = [] := by
    rw [Join.Registered.gathers] at h
    have hz := (List.append_eq_nil_iff.mp h).2
    unfold Join.Registered.ram Join.Registered.scalar Join.Registered.crossings at hz
    unfold Join.Registered.crossings
    revert hz
    cases host.registered.load <;> cases host.registered.store <;> intro hz
    · rfl
    all_goals
      change _ :: _ = [] at hz
      contradiction
  have ho : occupiedFamilies (portGeometry placement.frame) = [] := by
    change occupiedFamilies (Geometry.ofPlaced placement.frame).ports = []
    rw [← source.layout.1, hc]
    rfl
  rw [JoinHost.exit, source.families, cycleFamilies_exit]
  unfold memoryExitShape
  cases hl : (portGeometry placement.frame).occupied .load <;>
    cases hs : (portGeometry placement.frame).occupied .store <;>
      simp [occupiedFamilies, List.filter_cons, hl, hs] at ho <;> rfl

/-- Read the links at the host phase. In particular, the target is the very field
that the prover sent before the cycle batch.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleDraws` -/
def links : CycleKeys host :=
  let g := portGeometry placement.frame
  let fit : MatchesGeometry host (.ofPlaced placement.frame) :=
    matchesGeometry_of_families host source.families
  let draw := fun (linked : LinkedStatement host.Statement host.phase) =>
    cast (congrArg LinkData fit.phase) linked.links
  { claim := fun linked index => (linkTargets (draw linked)).getD index.val 0
    coefficients := fun linked index =>
      keyCoefficients g (List.ofFn (draw linked).draws) ((occupiedFamilies g).getD index.val .load)
    shared := fun linked data column cycle =>
      let input := host.native.view linked.statement
      let point := EvalContext.slice input.slotPoint 0 6
      match column with
      | .code => Tables.fetch admitted.widths (fieldTable (source.trace data))
          (Memory.Bytecode.straddleRowTable source.native) cycle
      | .address => addressValue admitted.widths point (source.trace data cycle)
      | .weight | .rdPre | .inc => 0
    weight := fun linked data index cycle =>
      let family := (occupiedFamilies g).getD index.val .load
      let reserved := source.tables data family
      Straddle.pushWeight reserved.table.records
        (cubeWeight (reserved.point (List.ofFn (draw linked).draws))) cycle.val }

/-- RAM reads and writes follow exactly the live records used in the key weights. -/
def records (family : StraddleFamily) (data : oracles.bundle.Data) : List CommittedRecord :=
  (source.tables data family).table.live.map fun entry => ofCrossing entry.1 entry.2

/-- The honest prover computes the record targets at the slot point in the statement.
The number of entries is the length of the phase's target vector. -/
def honestClaims :
    (phase : Option LinkPhase) → HonestLinkClaims host.Statement oracles.bundle.Data phase
  | none => ()
  | some _ => fun statement draws data index =>
      let g := portGeometry placement.frame
      let point := EvalContext.slice (host.native.view statement).slotPoint 0 6
      keyTarget g point (source.tables data) (List.ofFn draws)
        ((occupiedFamilies g).getD index.val .load)

/-- The pending claims are the targets of the checked record tables, in link order. -/
def pending (slot : Fin 17 → F128) (links : LinkData host.phase)
    (data : oracles.bundle.Data) : Prop :=
  let g := portGeometry placement.frame
  ∀ family ∈ occupiedFamilies g,
    (linkTargets links).getD ((occupiedFamilies g).idxOf family) 0 =
      keyTarget g (EvalContext.slice slot 0 6) (source.tables data) (List.ofFn links.draws) family

/-- On an honest input each record target also equals its trace-side sum.
This condition concerns only the two key columns, without a value coefficient. -/
def keySums (statement : host.Statement) (data : oracles.bundle.Data) : Prop :=
  let g := portGeometry placement.frame
  let slot := (host.native.view statement).slotPoint
  ∀ family ∈ occupiedFamilies g, ∀ linked : LinkedStatement host.Statement host.phase,
    linked.statement = statement →
    let draws := List.ofFn linked.links.draws
    let reserved := source.tables data family
    keyTarget g (EvalContext.slice slot 0 6) (source.tables data) draws family =
      ∑ cycle : Fin (2 ^ admitted.logT),
        let columns := fun column => source.links.shared linked data column cycle
        Straddle.pushWeight reserved.table.records (cubeWeight (reserved.point draws)) cycle.val *
          (keyCoefficients g draws family).combine (columns .code) (columns .address)

/-- Keep the native input conditions and instantiate both sides of the link relation. -/
def checkedBatch : host.Batch :=
  { (keyBatch host source.links).toBatch with
    view := host.native.view
    linkClaimsAt := source.honestClaims host.phase
    pendingLinks := source.pending
    familyHolds := fun statement data =>
      host.native.familyHolds statement data ∧ source.keySums statement data }

/-- Run the checked router, retain its openings, and draw the crossing coefficients
before the product rounds. The post-batch result keeps the original router output. -/
def run : Choreo.OracleScript host.Statement oracles.bundle
    (CycleResult host source.links placement) oracles.bundle
    (FreeM.append (host.runSpec (keyBatch host source.links).toBatch) fun _ =>
      FreeM.append host.afterBatchSpec fun _ => OracleProtocolSpec.done) Unit Unit :=
  protocol
    input statement
    run checked, oracles _first : oracles.bundle ← fun _ =>
      host.runWith source.checkedBatch statement
    run post, oracles next : oracles.bundle ← fun _ =>
      host.afterBatch ((keyBatch host source.links).toBatch.result checked)
    output (⟨(keyBatch host source.links).batch.nativeOut admitted none checked,
      { post with output := (keyBatch host source.links).toBatch.result checked },
      rfl, source.families, source.empty,
      (crossingLayout_iff _ (host := host)
        { post with output := (keyBatch host source.links).toBatch.result checked }).mpr
        source.layout⟩ :
        CycleResult host source.links placement), oracles next

/-- Run both memory checks using the same trace and the records of the checked key links. -/
def withMemory (cycle : CycleResult host source.links placement)
    (rest : MemoryClaims (geometry := portGeometry placement.frame) source.native view
      ((Crossings.fromRouter cycle.after).sources source.records) →
        Reduce.Ports.Epoch1.Input (.ofPlaced placement.frame) → Batches oracles.bundle) :
    Batches oracles.bundle :=
  cycle.withMemory source.records source.native source.trace rest

end CycleSource

end BinaryJoltQed.Piop.Composition.Epoch1
