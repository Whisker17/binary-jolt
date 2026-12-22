import BinaryJoltQed.Piop.Composition.Configured.Defs.Router
import BinaryJoltQed.Piop.Composition.Defs.Reduction.Prefix

/-!
# The five native routers with crossing registrations

Without an integer reservation, the full slot output suffices as the cycle statement.
The crossing registrations determine the physical wire. The routers read the trace,
live counts and RAM history from the same sheets as the crossing key checks.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1

open Interactive Protocol Verifier Verifier.Transcript Router.Cycles Integer.Bridge Reduce.Ports
open Reduce.Cycles (TableView)
open BinaryJoltQed.Records.PublicTiles (cubeWeight)

variable {admitted : Admitted}

/-- The public bytecode and the results of the crossing registrations before the slot draw.
The placement fixes which registrations are present and their record dimensions. -/
structure Native (oracles : ConfiguredOracles admitted)
    {view : TableView admitted oracles.bundle} (placement : Placement view) where
  /-- The columns of the registered program. -/
  program : Memory.Bytecode.NativeConfiguration admitted
  /-- The route tensors use the placed configuration. -/
  configuration : program.configuration = placement.frame.registration.configuration
  /-- Only masks 0–3 use this crossing-only host without other extensions. -/
  scope : program.configuration.InScope = true
  /-- There is no M coverage registration on this branch. -/
  absent : placement.frame.placement.integer.isSome = false
  /-- The load value check, when occupied. -/
  load : Option (Join.CrossingGather oracles.bundle)
  /-- The store value check, when occupied. -/
  store : Option (Join.CrossingGather oracles.bundle)
  /-- Only a load reads the post-write destination. -/
  loadKind : ∀ c ∈ load, c.family = .load
  /-- A store reads the pre-write destination. -/
  storeKind : ∀ c ∈ store, c.family = .store
  /-- Both registrations refer to the reserved tables in placement order. -/
  layout : registrationLayout (.ofPlaced placement.frame) (load.toList ++ store.toList)

namespace Native

variable {oracles : ConfiguredOracles admitted} {view : TableView admitted oracles.bundle}
    {placement : Placement view} (plan : Native oracles placement)

/-- The scalar trace and both old-word weights come from the same value checks. -/
def registered : Join.Registered oracles.bundle admitted.logT
    (Join.Families.crossingOnly plan.load plan.store) :=
  Join.Registered.crossingOnly plan.load plan.store plan.loadKind plan.storeKind

/-- Keep the port vector and pending gather in the statement, including for a store alone. -/
abbrev Statement := Router.Slots.Virtual.ConfiguredOutput ⟨admitted.logT⟩
  (Join.Families.crossingOnly plan.load plan.store).exitShape plan.registered.gathers

/-- The common slot point, outer cycle point and five wire folds.
`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::from_upstream` -/
def input (output : plan.Statement) : Input admitted :=
  Join.cycleInput admitted (Join.slotOutput plan.registered.gathers output)

/-- Read the base sheet at the admitted cycle index. -/
def trace (_plan : Native oracles placement) (data : oracles.bundle.Data) : BitTable admitted :=
  fun cycle column => placement.witness data ⟨0, Nat.two_pow_pos _⟩
    (Fin.cast (congrArg (2 ^ ·) placement.trace.symm) cycle) column

/-- Decode the pointers and store increments before constructing the cycle host. -/
def tables (_plan : Native oracles placement) (data : oracles.bundle.Data)
    (family : StraddleFamily) : ReservedTable (portGeometry placement.frame) family :=
  ⟨placement.frame.decodeTable (placement.witness data) family, rfl⟩

/-- The live rows of the two families in registration order. -/
def rows (data : oracles.bundle.Data) :=
  (plan.tables data .load).table.live ++ (plan.tables data .store).table.live

/-- Factor the epoch-1 fold into the equality, source and three selector tables. -/
def factors (input : Input admitted) (index : Fin 5) (data : oracles.bundle.Data) :
    Fin 5 → Fin (2 ^ admitted.logT) → F128 :=
  let router := memberCatalogueRouter index
  let z := plan.program.configuration.zicclsm
  let source := Constraints.Run.Epoch1.source admitted.widths (fieldTable (plan.trace data))
    (plan.rows data) plan.program.pub z ((portGeometry placement.frame).occupied .load) router.toLane
  let point := fun i => input.slotPoint (Router.Slots.sourceSlot z router i)
  let selected := selectors plan.program input.slotPoint (plan.trace data) router.toLane
  ![equalityTable admitted input.outerCyclePoint, cycleFactor admitted source point,
    selected 0, selected 1, selected 2]

/-- Each of the five products has degree at most five per cycle coordinate. -/
def member (input : Input admitted) (index : Fin 5) : CycleMember admitted oracles.bundle where
  poly fixed data := Router.Cycles.cycleProduct fixed (plan.factors input index data)
  degreeOf_le fixed data := cycleProduct_degreeOf_le fixed (plan.factors input index data)
  partialEvalFirst_poly fixed data :=
    partialEvalFirst_cycleProduct fixed (plan.factors input index data)

/-- The native wire has no Advice or AP exit and one count per reservation. -/
abbrev Cells := NativeCells false (plan.load.map (·.table.logRecords)).isSome
  (plan.store.map (·.table.logRecords)).isSome false

/-- The common trace columns are unchanged. The RAM opening includes the earlier committed
store increments, and each count interpolates the live rows of its own family.
`crates/binary-jolt-verifier/src/proof/router_cycle/stream.rs::CycleInputs::read_native` -/
def opening (input : Input admitted) (point : Fin admitted.logT → F128)
    (data : oracles.bundle.Data) : plan.Cells :=
  let bits := fieldTable (plan.trace data)
  let b := EvalContext.slice input.slotPoint 0 6
  let ram := Constraints.Run.Epoch1.ramRead admitted.widths bits (plan.rows data) plan.program.pub
  let base := nativeValues plan.program [] input.slotPoint point (plan.trace data)
  { cells := {
      base := { base with ramRead := tableAt admitted ram b point }
      advice := nofun
      loadCount := fun _ => EvalContext.mleAt point
        (Constraints.Run.Epoch1.familyCount (plan.rows data) false)
      storeCount := fun _ => EvalContext.mleAt point
        (Constraints.Run.Epoch1.familyCount (plan.rows data) true)
      increment := fun _ => tableAt admitted (Tables.incTable bits) b point }
    exit := nofun }

/-- The native report retains the linked statement, the common cycle point and every cell. -/
def routers : NativeBatch admitted oracles plan.Statement
    (Join.Families.crossingOnly plan.load plan.store).phase where
  count := 5
  member linked := plan.member (plan.input linked.statement)
  claim linked := (plan.input linked.statement).folds
  Opening := plan.Cells
  openingAt linked := plan.opening (plan.input linked.statement)
  terminal linked point values index :=
    let input := plan.input linked.statement
    Protocol.eq input.outerCyclePoint point *
      Configured.routerTerm plan.program.configuration.zicclsm input.slotPoint values.cells index
  Out := LinkedStatement plan.Statement (Join.Families.crossingOnly plan.load plan.store).phase ×
    (Fin admitted.logT → F128) × plan.Cells
  output linked point values := (linked, point, values)
  outputClaims := {q | q.1.2.2 = plan.opening (plan.input q.1.1.statement) q.1.2.1 q.2}
  routers_le := le_rfl
  outputSlotPoint out := (plan.input out.1.statement).slotPoint
  outputCyclePoint out := out.2.1
  outputLinks out := out.1.links

/-- Draw each key target from the decoded family table in the public registration order. -/
def targets : (phase : Option LinkPhase) → HonestLinkClaims plan.Statement oracles.bundle.Data phase
  | none => ()
  | some phase => fun output draws data =>
    keyHonestTargets (portGeometry placement.frame)
      (EvalContext.slice (plan.input output).slotPoint 0 6) plan.tables (some phase) () draws data

/-- Each record-side claim uses the full linked draw and the original slot point. -/
def configurationAt : NativeConfiguration admitted oracles plan.Statement
    (Join.Families.crossingOnly plan.load plan.store).phase where
  view := plan.input
  batch := plan.routers
  linkClaimsAt := plan.targets _
  pendingLinks slot links data :=
    let g := portGeometry placement.frame
    ∀ family ∈ occupiedFamilies g,
      (linkTargets links).getD ((occupiedFamilies g).idxOf family) 0 =
        keyTarget g (EvalContext.slice slot 0 6) (plan.tables data) (List.ofFn links.draws) family
  familyHolds _ data := ∀ family ∈ occupiedFamilies (portGeometry placement.frame),
    (plan.tables data family).table.Valid

/-- The common host interface also exposes the crossing links before attachment.
The two key coefficients and the pushed weights are the ones of the checked batch. -/
def keys : KeyLinks admitted oracles.bundle
    (LinkedStatement plan.Statement (Join.Families.crossingOnly plan.load plan.store).phase)
    (plan.load.map (·.table.logRecords)).isSome (plan.store.map (·.table.logRecords)).isSome where
  claim linked index := (linkTargets linked.links).getD index.val 0
  coefficients linked index :=
    let g := portGeometry placement.frame
    keyCoefficients g (List.ofFn linked.links.draws) ((occupiedFamilies g).getD index.val .load)
  shared linked data column cycle :=
    let b := EvalContext.slice (plan.input linked.statement).slotPoint 0 6
    match column with
    | .code => Tables.fetch admitted.widths (fieldTable (plan.trace data))
        (Memory.Bytecode.straddleRowTable plan.program) cycle
    | .address => addressValue admitted.widths b (plan.trace data cycle)
    | .weight | .rdPre | .inc => 0
  weight linked data index cycle :=
    let family := (occupiedFamilies (portGeometry placement.frame)).getD index.val .load
    let reserved := plan.tables data family
    Straddle.pushWeight reserved.table.records
      (cubeWeight (reserved.point (List.ofFn linked.links.draws))) cycle.val

private def portCells {flags classes : ℕ} {flavours : Fin flags → ℕ} {owned : Bool}
    (hf : flags = 0) (hc : classes = 0) (ho : owned = false) :
    PortLinkCells flags flavours classes owned :=
  ⟨fun i => Fin.elim0 (Fin.cast hf i), fun i => Fin.elim0 (Fin.cast hc i),
    fun h => (Bool.false_ne_true (ho.symm.trans h)).elim⟩

private def noPorts {bundle : OracleBundle} {S : Type} {flags classes : ℕ}
    {flavours : Fin flags → ℕ} {owned : Bool} (hf : flags = 0) (hc : classes = 0)
    (ho : owned = false) : PortLinks admitted bundle S flags classes flavours owned where
  count := 0
  count_eq := by rw [hf, hc]
  member _ := Fin.elim0
  claim _ := Fin.elim0
  Opening := PortLinkCells flags flavours classes owned
  wire := rfl
  openingAt _ _ _ := portCells hf hc ho
  cellTerminal _ _ _ _ := Fin.elim0
  Out := PortLinkCells flags flavours classes owned
  output _ _ values := values
  outputClaims := {q | q.1 = portCells hf hc ho}

private theorem noPortGroups {bundle : OracleBundle} (load store : Option (Join.CrossingGather bundle)) :
    let families := Join.Families.crossingOnly load store
    portFlagsOf families.phase = 0 ∧ portClassesOf families.phase = 0 ∧
      incOwnedOf families.load.isSome families.phase = false := by
  intro families
  unfold incOwnedOf portFlagsOf portClassesOf Join.Families.phase Join.CrossingLinks.phase
  split <;> simp [families, Join.Families.links, Join.Families.crossingOnly]

/-- The crossing providers supply the only possible joined member. Port links and binary
products have empty index types, even when the crossing draw is nonempty.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::cycle_batch` -/
def host : JoinHost admitted oracles where
  families := Join.Families.crossingOnly plan.load plan.store
  Statement := plan.Statement
  native := plan.configurationAt
  ports := noPorts (noPortGroups plan.load plan.store).1 (noPortGroups plan.load plan.store).2.1
    (noPortGroups plan.load plan.store).2.2
  straddles := plan.keys.toStraddleLinks
  registered := plan.registered
  slots := id
  sharedInput _ := rfl
  nativeWire := rfl
  productCountTables := Fin.elim0

/-- Neither of the two opening checks in the cycle protocol can fail on this wire. -/
theorem opening_checks : plan.host.registered.bigintFits = true ∧ plan.host.membersOpen = true := by
  refine ⟨rfl, ?_⟩
  obtain ⟨hf, hc, _⟩ := noPortGroups plan.load plan.store
  change (portFlagsOf (Join.Families.crossingOnly plan.load plan.store).phase +
    portClassesOf (Join.Families.crossingOnly plan.load plan.store).phase == 0 ||
      plan.host.advicePresent) = true
  simp only [hf, hc, Nat.add_zero, beq_self_eq_true, Bool.true_or]

/-- The statement is the actual slot result, with no reconstruction from the five folds. -/
def binding : SlotBinding plan.host := ⟨id, fun _ => rfl⟩

end Native

end BinaryJoltQed.Piop.Composition.Epoch1
