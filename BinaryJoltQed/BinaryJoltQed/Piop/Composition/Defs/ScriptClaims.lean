import BinaryJoltQed.Piop.Composition.Defs.Protocol

/-!
# The claims passed between the batches of the script

The batches of `binaryJoltScript` read the claims of earlier batches. The definitions here
compute those claims and the fixed data of each instance. None of them sends or draws.

## Main definitions

* `LastOpening.script` checks the last openings and discards the oracle handles.
* `MemoryClaims.reductionShape` and `MemoryClaims.reductionInput` set up the cycle reduction.
* `NoRecords.claims` collects the router and RAM claims without an M reservation.
* `Registration` holds the data that registration fixes, and `Registration.claims` collects
  the router and RAM claims after it.
* `LivePlan.registration` reads that data at the joint outer report.
* `LivePlan.levelMoves` gives the windows for single-level and multilevel plans.
* `livePlan` is the plan that admission selects from the header.

## Main results

The windows of the batches are in `Proofs/ScriptWindows.lean`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition

open scoped Interactive.Choreo.ProtocolNotation
open Interactive Interaction PFunctor FreeM Verifier.Transcript Protocol Hosted Integer
open Integer.Bridge Router Reduce.Ports Reduce.Cycles Openings

variable {shape : Spec.Shape}

section

variable {admitted : Verifier.Admitted} {bundle : OracleBundle}
  {view : TableView admitted bundle} {geometry : PortGeometry}
  {placement : PortPlacement geometry view} {native : Memory.Bytecode.NativeConfiguration admitted}

/-- The messages of the last opening, with the auxiliary queries when present. -/
def LastOpening.spec (shape : BatchShape admitted) : LastOpening view → OracleProtocolSpec
  | .original _ => FreeM.append (openingProtocolSpec view (familyDeferred view shape)) fun _ =>
    OracleProtocolSpec.done
  | .both _ _ _ => FreeM.append (withAuxiliaryProtocolSpec view (familyDeferred view shape))
    fun _ => OracleProtocolSpec.done

/-- When there are family claims and the placement adds sheets, the verifier runs
the column sum-check. Otherwise it queries the original commitment directly.
Any pending auxiliary queries follow the original opening.
`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` -/
def LastOpening.script (shape : BatchShape admitted) :
    (opening : LastOpening view) →
      Choreo.OracleScript (CyclesOutput view shape) bundle Unit .empty (opening.spec shape)
  | .original access =>
    protocol
      input _
      run _ ← configuredOpening view shape access
      output ()
  | .both access claim auxiliary =>
    protocol
      input _
      run _ ← fun result => openingWithAuxiliary view shape access id auxiliary (claim, result)
      output ()

namespace MemoryClaims

variable (claims : MemoryClaims native placement) {occupancy : Memory.Bytecode.Occupancy}
  (output : Memory.Bytecode.ConfiguredOutput admitted native occupancy)
  (bridge : Option (AddedColumnClaim 256)) (integer ports : List (TensorClaim view))

/-- The cycle reduction has one added column per extra cycle claim and one family claim
per tensor claim. -/
def reductionShape : BatchShape admitted :=
  Composition.reductionShape admitted (addedColumns claims.router bridge).length
    (integer ++ ports).length

/-- The native, added-column and family claims of the cycle reduction.
`crates/binary-jolt-verifier/src/verifier/reduce.rs::verify_stream` -/
def reductionInput :
    Reduce.Cycles.ConfiguredInput view (claims.reductionShape bridge integer ports) :=
  let added := addedColumns claims.router bridge
  let families := integer ++ ports
  { base := claims.nativeInput output
    added := fun index =>
      let claim := added.get index
      ⟨fun column => if within : column.val < 256 then claim.columnWeight ⟨column, within⟩
        else 0, claim.value⟩
    family := fun index => families.get (Fin.cast (by
      simp [families, reductionShape, Composition.reductionShape, familySize]
      split <;> simp_all) index) }

end MemoryClaims

end

namespace NoRecords

variable (inst : Spec.Instance shape)

/-- The load and store descriptors of the header. -/
def geometry : PortGeometry := PortGeometry.ofAdmitted inst.admitted

/-- The native trace sheets of the original commitment. -/
def view : TableView (nativeContext inst) (original shape) := traceView shape (nativeContext inst)

/-- The admitted port rectangles. -/
def placement : PortPlacement (geometry inst) (view inst) :=
  portPlacement (native_rows inst) (view inst) rfl (geometry inst) rfl

/-- The trace is the first sheet of the original commitment. -/
def trace : (original shape).Data → BitTable (nativeContext inst) := fun data cycle =>
  data ⟨0, Nat.two_pow_pos _⟩ (Fin.cast (congrArg (2 ^ ·) (native_rows inst).1) cycle)

/-- The routed tables of the configured program. -/
def tables :=
  machineTables (bundle := original shape) (nativeConfiguration inst) (trace inst)
    inst.decodeStraddle

/-- The windows of the native batches. -/
def windows : NativeWindows := tableWindows (nativeConfiguration inst) (view inst) (geometry inst)

/-- The slot routers read the native point and values of the outer batch. -/
abbrev SlotOutput : Type := Slots.ConfiguredOutput ⟨(nativeContext inst).logT⟩ []

/-- The slot point and folds that the cycle routers start from. -/
def cycleInput (slots : SlotOutput inst) : Cycles.Input (nativeContext inst) :=
  ⟨slots.input.cyclePoint, slots.claims.slotPoint,
    fun index => slots.claims.folds (Cycles.memberCatalogueRouter index)⟩

/-- The cycle point, router openings and link data of the five routers and the links. -/
abbrev CycleOutput : Type :=
  let load := (geometry inst).occupied .load
  let store := (geometry inst).occupied .store
  ((Fin (nativeContext inst).logT → F128) × CycleValues false load store ×
      Cycles.LinkData (linkPhase (geometry inst))) ×
    Cycles.LinkedStatement Unit (linkPhase (geometry inst)) ×
    (Fin (nativeContext inst).logT → F128) × StraddleOpening load store

/-- The router openings and link claims. -/
def router (slots : SlotOutput inst) (cycles : CycleOutput inst) :
    RouterClaims (nativeContext inst) (geometry inst) :=
  routerClaims (geometry inst) (cycleInput inst slots) cycles.2.2.1 cycles.1.2.1 cycles.2.1
    cycles.2.2.2

/-- With no M reservation, the advice coverage check uses zero for the M contribution.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
def preparation (slots : SlotOutput inst) (cycles : CycleOutput inst) :
    RecordPreparationInput 0 0 :=
  ⟨Fin.elim0, Fin.elim0, (router inst slots cycles).advice, 0⟩

/-- The RAM read point, openings and comparison claims. -/
abbrev ReadOutput : Type :=
  Memory.Read.ConfiguredOutput (readConfig (nativeConfiguration inst)) (memoryPlan (geometry inst))

/-- The value claims next to the read claims they start from. -/
abbrev ValueOutput : Type :=
  Memory.Read.ReadOutput (readConfig (nativeConfiguration inst)) ×
    Memory.Value.ValueClaims (valueTables (nativeConfiguration inst) (placement inst))

/-- The router and RAM claims that the bytecode batch and the cycle reduction read. -/
def claims (slots : SlotOutput inst) (cycles : CycleOutput inst) (read : ReadOutput inst)
    (value : ValueOutput inst) : MemoryClaims (nativeConfiguration inst) (placement inst) :=
  ⟨router inst slots cycles, read, value.2⟩

/-- The bytecode host carries the port checks without an integer member. -/
def host (mask : shape.configuration.mask = 3) : PortsOnlyHost (original shape) :=
  ⟨nativeContext inst, nativeConfiguration inst, (configured (native_rows inst) mask).1,
    (nativeContext inst).dims.bytecode.1, trace inst, schedule (placement inst),
    congrArg PortGeometry.logCycles (placement inst).dimensions, (placement inst).ram,
    fun _ => (configured (native_rows inst) mask).2⟩

/-- The port claims at the ends of the bytecode windows. -/
def tensors (mask : shape.configuration.mask = 3)
    (claims : MemoryClaims (nativeConfiguration inst) (placement inst))
    (output : (host inst mask).batch.Output) : List (TensorClaim (view inst)) :=
  portTensors (placement inst) claims.ports output.2.2.1.2 0
    (shape := (host inst mask).batch.shape) (shapes := (host inst mask).batch.shapes) output.2.2.2

/-- The original commitment includes any extra sheets for the occupied ports. -/
def opening : LastOpening (view inst) := .original (originalAccess (view inst))

end NoRecords

/-- The data that registration fixes after the joint outer batch. The fields are the
arguments of `LivePlan.registered`. -/
structure Registration (inst : Spec.Instance shape) (bundle : OracleBundle) where
  /-- The layout, sources and committed table of the registered endpoints. -/
  view : BridgeView bundle
  /-- The port rectangles of the committed table. -/
  placement : PortPlacement (portGeometry inst view.straddleLoad view.straddleStore)
    (committedTable view)
  /-- The pointer certificate of the registered placement. -/
  certificate : PointerCertificateView view
  /-- The column reads of the gather in source order. -/
  reads : List BridgeRead
  /-- The primitive endpoints reported at the joint outer point. -/
  endpoints : MEndpoints
  /-- The native point and values of the joint outer batch. -/
  input : Slots.Input ⟨view.logT⟩
  /-- The last opening, with the auxiliary queries when present. -/
  opening : LastOpening (committedTable view)

namespace Registration

variable {inst : Spec.Instance shape} {bundle : OracleBundle} (reg : Registration inst bundle)

/-- The load and store descriptors of the registered view. -/
def geometry : PortGeometry := portGeometry inst reg.view.straddleLoad reg.view.straddleStore

/-- The routed tables of the committed trace. -/
def tables :=
  machineTables (bundle := bundle) reg.view.bytecode reg.view.trace reg.view.straddles

/-- The slot routers of the committed trace. -/
def routing := Slots.NativeRouting.configured reg.tables reg.view.straddleLoad

/-- The windows of the native batches. -/
def windows : NativeWindows :=
  tableWindows reg.view.bytecode (committedTable reg.view) reg.geometry

/-- The windows of the gather and the record member. -/
def records : RecordWindows := registeredWindows reg.view reg.reads reg.endpoints

/-- The membership point, coefficients and gathers of the coverage batch. -/
abbrev Coverage : Type :=
  CoverageOutput reg.view.logRecords reg.view.sourceCount reg.view.registration.endpointCount

/-- The cycle batch with the gather between the native routers and the straddle links. -/
def host (coverage : reg.Coverage) (record : SlotRecord reg.view) : CycleHost bundle :=
  gatherHost inst reg.view reg.placement coverage record reg.reads

/-- The cycle point, router openings, gather openings and link data. -/
abbrev CycleOutput (coverage : reg.Coverage) (record : SlotRecord reg.view) : Type :=
  ((reg.host coverage record).configured.batch.withHosted reg.view.admitted none).Out

/-- The router openings and link claims. -/
def router (coverage : reg.Coverage) (record : SlotRecord reg.view)
    (cycles : reg.CycleOutput coverage record) : RouterClaims reg.view.admitted reg.geometry :=
  routerClaims reg.geometry record.projectInput cycles.2.2.1 cycles.1.native.2.1 cycles.2.1
    cycles.2.2.2

/-- The gather openings and the certificate and read coefficients. -/
abbrev Prepared : Type :=
  RecordPreparationInput reg.view.sourceCount reg.reads.length ×
    RecordPreparation reg.view reg.certificate reg.reads.length

/-- The RAM read point, openings and comparison claims. -/
abbrev ReadOutput : Type :=
  Memory.Read.ConfiguredOutput (readConfig reg.view.bytecode) (memoryPlan reg.geometry)

/-- The value claims next to the read claims they start from. -/
abbrev ValueOutput : Type :=
  Memory.Read.ReadOutput (readConfig reg.view.bytecode) ×
    Memory.Value.ValueClaims (valueTables reg.view.bytecode reg.placement)

/-- The router and RAM claims that the bytecode batch and the cycle reduction read. -/
def claims (coverage : reg.Coverage) (record : SlotRecord reg.view)
    (cycles : reg.CycleOutput coverage record) (read : reg.ReadOutput) (value : reg.ValueOutput) :
    MemoryClaims reg.view.bytecode reg.placement :=
  ⟨reg.router coverage record cycles, read, value.2⟩

/-- The record member precedes the port members even when it has zero rounds. -/
def bytecodeHost (coverage : reg.Coverage) (record : SlotRecord reg.view)
    (prepared : reg.Prepared) : BytecodeHost bundle :=
  ⟨reg.view, reg.view.admitted.dims.bytecode.1, reg.certificate,
    (reg.host coverage record).weights, prepared.2.pointerDraws, schedule reg.placement,
    congrArg PortGeometry.logCycles reg.placement.dimensions, reg.placement.ram, rfl, rfl⟩

/-- The bytecode input and the optional column claim of the gather reads. -/
def projected (coverage : reg.Coverage) (record : SlotRecord reg.view)
    (cycles : reg.CycleOutput coverage record) (prepared : reg.Prepared) (read : reg.ReadOutput)
    (value : reg.ValueOutput) :=
  let claims := reg.claims coverage record cycles read value
  let host := reg.bytecodeHost coverage record prepared
  host.projectInput (claims.bytecode host.occupancy) claims.ports reg.reads.get prepared

/-- The port claims after the record member's report. -/
def tensors (coverage : reg.Coverage) (record : SlotRecord reg.view)
    (cycles : reg.CycleOutput coverage record) (prepared : reg.Prepared) (read : reg.ReadOutput)
    (value : reg.ValueOutput) (output : (reg.bytecodeHost coverage record prepared).batch.Output) :
    List (TensorClaim (committedTable reg.view)) :=
  let host := reg.bytecodeHost coverage record prepared
  portTensors reg.placement (reg.claims coverage record cycles read value).ports output.2.2.1.2 1
    (shape := host.batch.shape) (shapes := host.batch.shapes) output.2.2.2

/-- The pointer claims, then the advice claims at the joint outer point. -/
def integer (live : LivePlan inst) (coverage : reg.Coverage) (record : SlotRecord reg.view)
    (prepared : reg.Prepared) (output : (reg.bytecodeHost coverage record prepared).batch.Output) :
    List (TensorClaim (committedTable reg.view)) :=
  (List.ofFn ((reg.bytecodeHost coverage record prepared).finish output) :
      List (TensorClaim (committedTable reg.view))) ++
    reg.endpoints.advice.map (live.physical.adviceClaim (committedTable reg.view))

end Registration

namespace LivePlan

variable {inst : Spec.Instance shape} (live : LivePlan inst)

/-- The registration at the joint outer point. The endpoint order is unique, so choosing it
loses nothing. -/
def registration {bundle : OracleBundle} {read : bundle.Data → Witness shape}
    (view : BridgeView bundle) (matched : live.Matches read view)
    (certificate : PointerCertificateView view) (split : live.front.stage.Split)
    (prologue : Records.SparseOutput Unit (live.front.stage.sparseShape split).drawCount)
    (opening : ∀ view : BridgeView bundle,
      HostOutput (outerShape view.logT) (live.members split prologue).shapes →
        LastOpening (committedTable view))
    (result : HostOutput (outerShape view.logT) (live.members split prologue).shapes) :
    Registration inst bundle :=
  let orderExists := live.order_exists matched split prologue result
  let stage := live.front.stage
  let placement := portPlacement matched.native (committedTable view) matched.sheets _
    (live.geometry_eq matched)
  ⟨(Classical.choice orderExists.choose_spec.2.2).registeredView, placement,
    ⟨certificate.ranks, certificate.ranks_eq, certificate.placed⟩, orderExists.choose.reads,
    stage.endpoints (nativeShape := outerShape view.logT) split (stage.sparseShape split)
      (stage.prologueOutput split prologue).2 (live.members split prologue) result,
    slotInput (domain := ⟨view.logT⟩) (shapes := (live.members split prologue).shapes) result,
    opening view result⟩

/-- The pointer certificate of the committed bridge on the original projection. -/
def bridgeCertificate {bundle : OracleBundle} (read : bundle.Data → Witness shape) :
    PointerCertificateView (live.bridge read) :=
  ⟨(live.bridge read).registration.placement.ranks, rfl, live.certificate_placed read⟩

/-- The windows from the front to the openings. The `auxiliary` flag selects
whether to include the payload commitment and its opening. -/
def levelMoves (auxiliary : Bool) : Moves :=
  let windows := headerWindows shape ⟨inst⟩
  (frontMoves live.plan live.sparse live.valid.bounded auxiliary).followedBy <|
  (Moves.batch (Records.sparseDrawProtocolSpec live.sparse.shape.drawCount)).followedBy <|
  (windows.outer (sparseWindows live.sparse.shape)).followedBy <|
  windows.registered (recordWindows shape live.integer live.sparse) auxiliary

/-- A single-level plan opens only the original commitment, including any extra sheets. -/
def originalOpening (split : live.front.stage.Split)
    (prologue : Records.SparseOutput Unit (live.front.stage.sparseShape split).drawCount)
    (view : BridgeView (original shape))
    (_ : HostOutput (outerShape view.logT) (live.members split prologue).shapes) :
    LastOpening (committedTable view) :=
  .original (originalAccess (committedTable view))

/-- The opening with the auxiliary queries, used by a multilevel plan. The outer report
fixes the pending partials.
`crates/binary-jolt-verifier/src/bitz/auxiliary/reduce.rs::AuxCommitted::into_pending` -/
def auxiliaryOpening (multiple : live.front.levels.nonterminalCount ≠ 0)
    (split : live.front.stage.Split)
    (prologue : Records.SparseOutput Unit (live.front.stage.sparseShape split).drawCount)
    (view : BridgeView live.front.stage.extended)
    (result : HostOutput (outerShape view.logT) (live.members split prologue).shapes) :
    LastOpening (committedTable view) :=
  let stage := live.front.stage
  let present := live.auxiliary_present multiple split prologue
    (nativeShape := outerShape view.logT) result
  let pending := (stage.pendingOpening (nativeShape := outerShape view.logT) split
    (live.members split prologue) result).get (Option.isSome_iff_exists.mpr present)
  let coordinates := List.ofFn pending.columns ++ List.ofFn pending.rows
  let projection := OracleMap.snd stage.bundle
    (OracleBundle.of stage.levels.Payload stage.levels.payloadInterface)
  .both (highBits := stage.levels.payloadVariables - 7) (extendedAccess live view)
    ⟨fun index => coordinates.getD (7 + index.val) 0, pending.partials⟩
    ((partialMap stage.levels).comp projection)

end LivePlan

/-- The plan for the reserved M ranks, including when the live prefix is empty.
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_selected` -/
def livePlan (inst : Spec.Instance shape) (mask : shape.configuration.mask = 3)
    (plan : Spec.BitzPlan) (selected : shape.bitzPlan = some plan) : LivePlan inst :=
  let recovered := plan_recovered inst plan selected
  ⟨mask, plan, shape.placement.integer.get (Option.isSome_iff_exists.mpr recovered.1),
    (Records.arithmeticPlan inst.header.integerCapacity inst.header.integerCount plan).get
      (Option.isSome_iff_exists.mpr recovered.2),
    selected, (Option.some_get _).symm, (Option.some_get _).symm⟩

end BinaryJoltQed.Piop.Composition
