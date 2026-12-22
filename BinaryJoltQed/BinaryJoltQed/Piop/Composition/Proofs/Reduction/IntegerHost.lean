import BinaryJoltQed.Piop.Composition.Defs.Reduction.Native
import BinaryJoltQed.Piop.Composition.Proofs.Interfaces
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.CrossingRegistrationPlaced
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.Prices

/-!
# Native cycle batch for a reserved M table

M contributes a provider to the joined member and an Advice cell to the native
opening. The five router folds still come from the single registered slot output.
The load and store reservations determine the key links independently of M.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration.IntegerHost

open Interactive Protocol Verifier Verifier.Transcript Router.Cycles Integer.Bridge Reduce.Ports
open Router.Slots.Virtual (RoutedGather)
open BinaryJoltQed.Records.PublicTiles (cubeWeight)
open private bridge_mle from BinaryJoltQed.Piop.Composition.Proofs.Interfaces
open private Native.noPorts from BinaryJoltQed.Piop.Composition.Defs.Reduction.Native

variable {bundle : OracleBundle}

section Batch

variable (bridge : BridgeView bundle) (placed : Placement (committedTable bridge))

private def tables (data : bundle.Data) (family : StraddleFamily) :
    ReservedTable (portGeometry placed.frame) family :=
  ⟨Placed.table placed data family, rfl⟩

private def factors (input : Input bridge.admitted) (index : Fin 5) (data : bundle.Data) :
    Fin 5 → Fin (2 ^ bridge.logT) → F128 :=
  let router := memberCatalogueRouter index
  let z := bridge.bytecode.configuration.zicclsm
  let source := Constraints.Run.Epoch1.source bridge.admitted.widths (fieldTable (bridge.trace data))
    (Placed.rows placed data) bridge.bytecode.pub z ((portGeometry placed.frame).occupied .load)
    router.toLane
  let point := fun i => input.slotPoint (Router.Slots.sourceSlot z router i)
  let selected := selectors bridge.bytecode input.slotPoint (bridge.trace data) router.toLane
  ![equalityTable bridge.admitted input.outerCyclePoint, cycleFactor bridge.admitted source point,
    selected 0, selected 1, selected 2]

private def member (input : Input bridge.admitted) (index : Fin 5) :
    CycleMember bridge.admitted bundle where
  poly fixed data := Router.Cycles.cycleProduct fixed (factors bridge placed input index data)
  degreeOf_le fixed data := cycleProduct_degreeOf_le fixed (factors bridge placed input index data)
  partialEvalFirst_poly fixed data :=
    partialEvalFirst_cycleProduct fixed (factors bridge placed input index data)

private abbrev Cells (frame : Spec.Epoch1.PlacedHeader) :=
  NativeCells (families frame).advice (families frame).load.isSome (families frame).store.isSome false

/-- RAM includes earlier store increments. Only the load link needs the trace increment.
`crates/binary-jolt-verifier/src/proof/router_cycle/stream.rs::CycleInputs::read_native` -/
private def opening (input : Input bridge.admitted) (point : Fin bridge.logT → F128)
    (data : bundle.Data) : Cells placed.frame :=
  let bits := fieldTable (bridge.trace data)
  let b := EvalContext.slice input.slotPoint 0 6
  let rows := Placed.rows placed data
  let ram := Constraints.Run.Epoch1.ramRead bridge.admitted.widths bits rows bridge.bytecode.pub
  let base := nativeValues bridge.bytecode [] input.slotPoint point (bridge.trace data)
  { cells := {
      base := { base with ramRead := tableAt bridge.admitted ram b point }
      advice := fun _ => EvalContext.mleAt point (bridge.adviceTable data)
      loadCount := fun _ => EvalContext.mleAt point (Constraints.Run.Epoch1.familyCount rows false)
      storeCount := fun _ => EvalContext.mleAt point (Constraints.Run.Epoch1.familyCount rows true)
      increment := fun _ => tableAt bridge.admitted (Tables.incTable bits) b point }
    exit := nofun }

variable (gs : List (RoutedGather bundle))

private abbrev Statement := SlotResult bridge.admitted placed.frame gs

private def input := inputOf bridge.admitted placed.frame gs

private def routers : NativeBatch bridge.admitted (cycleOracles bridge)
    (Statement bridge placed gs) (families placed.frame).phase where
  count := 5
  member linked := member bridge placed (input bridge placed gs linked.statement)
  claim linked := (input bridge placed gs linked.statement).folds
  Opening := Cells placed.frame
  openingAt linked := opening bridge placed (input bridge placed gs linked.statement)
  terminal linked point values index :=
    let slot := input bridge placed gs linked.statement
    Protocol.eq slot.outerCyclePoint point *
      Configured.routerTerm bridge.bytecode.configuration.zicclsm slot.slotPoint values.cells index
  Out := LinkedStatement (Statement bridge placed gs) (families placed.frame).phase ×
    (Fin bridge.logT → F128) × Cells placed.frame
  output linked point values := (linked, point, values)
  outputClaims := {q | q.1.2.2 =
    opening bridge placed (input bridge placed gs q.1.1.statement) q.1.2.1 q.2}
  routers_le := le_rfl
  outputSlotPoint out := (input bridge placed gs out.1.statement).slotPoint
  outputCyclePoint out := out.2.1
  outputLinks out := out.1.links

private def targets : (phase : Option LinkPhase) →
    HonestLinkClaims (Statement bridge placed gs) bundle.Data phase
  | none => ()
  | some phase => fun output draws data =>
    keyHonestTargets (portGeometry placed.frame)
      (EvalContext.slice (input bridge placed gs output).slotPoint 0 6)
      (tables bridge placed) (some phase) () draws data

private def configurationAt : NativeConfiguration bridge.admitted (cycleOracles bridge)
    (Statement bridge placed gs) (families placed.frame).phase where
  view := input bridge placed gs
  batch := routers bridge placed gs
  linkClaimsAt := targets bridge placed gs _
  pendingLinks slot links data :=
    let g := portGeometry placed.frame
    ∀ family ∈ occupiedFamilies g,
      (linkTargets links).getD ((occupiedFamilies g).idxOf family) 0 =
        keyTarget g (EvalContext.slice slot 0 6) (tables bridge placed data)
          (List.ofFn links.draws) family
  familyHolds _ data := ∀ family ∈ occupiedFamilies (portGeometry placed.frame),
    (tables bridge placed data family).table.Valid

private def keys : KeyLinks bridge.admitted bundle
    (LinkedStatement (Statement bridge placed gs) (families placed.frame).phase)
    (families placed.frame).load.isSome (families placed.frame).store.isSome where
  claim linked index := (linkTargets linked.links).getD index.val 0
  coefficients linked index :=
    let g := portGeometry placed.frame
    keyCoefficients g (List.ofFn linked.links.draws) ((occupiedFamilies g).getD index.val .load)
  shared linked data column cycle :=
    let b := EvalContext.slice (input bridge placed gs linked.statement).slotPoint 0 6
    match column with
    | .code => Tables.fetch bridge.admitted.widths (fieldTable (bridge.trace data))
        (Memory.Bytecode.straddleRowTable bridge.bytecode) cycle
    | .address => addressValue bridge.admitted.widths b (bridge.trace data cycle)
    | .weight | .rdPre | .inc => 0
  weight linked data index cycle :=
    let family := (occupiedFamilies (portGeometry placed.frame)).getD index.val .load
    let reserved := tables bridge placed data family
    Straddle.pushWeight reserved.table.records
      (cubeWeight (reserved.point (List.ofFn linked.links.draws))) cycle.val

private theorem noGroups (frame : Spec.Epoch1.PlacedHeader) :
    let f := families frame
    portFlagsOf f.phase = 0 ∧ portClassesOf f.phase = 0 ∧
      incOwnedOf f.load.isSome f.phase = false := by
  intro f
  have flags : portFlagsOf f.phase = 0 := by
    change portFlagsOf (keyPhase (portGeometry frame)) = 0
    unfold keyPhase Join.CrossingLinks.phase
    split <;> rfl
  have classes : portClassesOf f.phase = 0 := by
    change portClassesOf (keyPhase (portGeometry frame)) = 0
    unfold keyPhase Join.CrossingLinks.phase
    split <;> rfl
  exact ⟨flags, classes, by simp [incOwnedOf, flags, classes]⟩

private def forGathers : CycleParts (cycleOracles bridge) placed.frame gs where
  native := configurationAt bridge placed gs
  contract _ _ _ := ⟨rfl, rfl, rfl⟩
  wire := rfl
  ports := Native.noPorts (noGroups placed.frame).1 (noGroups placed.frame).2.1
    (noGroups placed.frame).2.2
  straddles := (keys bridge placed gs).toStraddleLinks

end Batch

variable {bridge : BridgeView bundle} {placed : Placement (committedTable bridge)}
    (front : IntegerLayout placed) (pointer : ℕ → ℕ) (route : Straddle.Family → ℕ → ℕ)

/-- The builder for `fromCoverage`. The M pointer routes the earlier gathers, while
the two crossing routes apply only to the corresponding placed tables. -/
def parts (coverage : Coverage bridge) (samples : Selections placed.frame) :
    CycleParts (cycleOracles bridge) placed.frame
      (register (fromM front pointer coverage) (Placed.fixed placed bridge.bytecode route)
        samples).gathers :=
  forGathers bridge placed _

/-- Only the cycle fragment is used here. It is independent of the BitZ sampler
and auxiliary commitment schedule. The reservation fixes the pointer chunks. -/
def cycleReplay (metadata : Ledger.Epoch1.FrontShape) : Ledger.Epoch1.ReplayShape :=
  let frame := placed.frame
  let plan : Ledger.BridgePlan :=
    ⟨bridge.logRecords, Protocol.Layout.balancedWidths frame.logT front.reservation.pointerChunks,
      bridge.registration.endpointCount, bridge.sourceCount, (Integer.Bridge.readPlan bridge).length⟩
  { Ledger.Epoch1.baseShape frame.logT frame.logKRam frame.logKBytecode frame.widths with
    zicclsm := bridge.bytecode.configuration.zicclsm
    m := .reserved plan { metadata with capacities := frame.placement.integerCapacity }
    load := if frame.ranks .load != 0 then some (frame.logRecords .load) else none
    store := if frame.ranks .store != 0 then some (frame.logRecords .store) else none
    logCommittedSheets := frame.placement.logSheets }

set_option maxHeartbeats 800000 in
/-- Coverage and the sampled crossings determine one ordered slot batch. Its five
folds feed the native routers, whose honest opening includes the bridge's Advice.
For a compatible program and crossing flags the checked batch adds one joined
member and one key per reservation, with the corresponding cycle draws.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::cycle_batch` -/
theorem reserved_cycle_host (point : Fin bridge.logRecords → F128)
    (coeffs : Fin (bridge.registration.endpointCount + 2) → F128)
    (samples : Selections placed.frame) (metadata : Ledger.Epoch1.FrontShape) :
    let cov : Coverage bridge := ⟨point, coeffs,
      gatherValue bridge.registration bridge.live point coeffs bridge.registration.endpointValues⟩
    let first := fromM front pointer cov
    let s := Placed.fixed placed bridge.bytecode route
    let gs := (register first s samples).gathers
    let pieces := parts front pointer route cov samples
    let host := cycleHost (oracles := cycleOracles bridge) first s samples pieces
    let shape := cycleReplay front metadata
    (∀ data : bundle.Data, (coverageProtocol bridge bridge.registration.endpointValues).eval
      data ⟨point, coeffs, ⟨⟩⟩ = ([], cov, data)) ∧
    gs = first.provider.toList.flatMap Join.Provider.gathers ++
      (register first s samples).crossings.flatMap (fun c => [c.gather, c.ram]) ∧
    shape.reserved = some ⟨bridge.logRecords, List.ofFn bridge.pointer.width,
      bridge.registration.endpointCount, bridge.sourceCount, (Integer.Bridge.readPlan bridge).length⟩ ∧
    CycleDimensions host shape ∧
    host.native.OutputContract ∧ host.advicePresent = true ∧ host.registered.joins = true ∧
    host.registered.bigintFits = true ∧ host.membersOpen = true ∧
    (∀ linked : LinkedStatement (SlotResult bridge.admitted placed.frame gs) host.phase,
      host.native.batch.claim linked = (inputOf bridge.admitted placed.frame gs linked.statement).folds ∧
      ∀ (r : Fin bridge.logT → F128) (data : bundle.Data),
        (host.values (host.native.batch.openingAt linked r data)).adviceValue =
          Integer.multilinearAt r (bridge.adviceTable data)) ∧
    ∀ fit : BridgeShape placed,
      let m : MJoin bridge := ⟨host, cov, pointer, rfl, ⟨fit.load, fit.store⟩⟩
      let integer : IntegerSource m placed :=
        ⟨pieces.contract, fit.configuration, rfl, layout first s samples⟩
      (keyBatch host integer.checked.links).batch.count = 6 + shape.crossings.length ∧
      BinaryDraws integer.checked.checkedSpec (cycleRows (checkedCycleEvents shape)) := by
  intro cov first s gs pieces host shape
  have present : placed.frame.placement.integer.isSome = true :=
    congrArg Option.isSome front.selected
  have advice : host.advicePresent = true := by
    change (families placed.frame).advice = true
    simp [families, cycleFamilies, Join.Families.advice, present]
  have dims : CycleDimensions host shape :=
    ⟨rfl, placed.trace.symm, rfl, rfl, present, rfl, rfl⟩
  refine ⟨fun _ => rfl, gather_order s first samples, ?_, dims, pieces.contract, advice,
    rfl, rfl, ?_, ?_, ?_⟩
  · exact congrArg (fun widths => some (⟨bridge.logRecords, widths,
      bridge.registration.endpointCount, bridge.sourceCount, (Integer.Bridge.readPlan bridge).length⟩ :
        Ledger.BridgePlan)) front.digits.symm
  · simp only [JoinHost.membersOpen, advice, Bool.or_true]
  · intro linked
    refine ⟨rfl, ?_⟩
    intro r data
    unfold CycleValues.adviceValue
    split
    · exact (bridge_mle r (bridge.adviceTable data)).symm
    · rename_i absent
      exact (absent advice).elim
  · intro fit m integer
    refine ⟨?_, integer.checked.run_prices dims⟩
    refine (integer.checked.key_count dims).trans ?_
    simp only [Ledger.Epoch1.ReplayShape.cycleMembers, List.length_replicate]
    exact (Nat.add_assoc 5 1 shape.crossings.length).symm

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration.IntegerHost
