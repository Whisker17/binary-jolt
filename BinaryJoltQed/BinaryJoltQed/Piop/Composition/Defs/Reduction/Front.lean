import BinaryJoltQed.Piop.Composition.Defs.Reduction.Joint
import BinaryJoltQed.Piop.Integer.Proofs.PreparedEndpoints

/-!
# From the exponent split to the registered outer output

The placement and the two oracle projections are fixed before the arithmetic draws.
The split determines the sparse input. The sparse challenge determines the hosted
members, and the joint report determines the endpoints for coverage.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1

open Interactive Interaction Verifier.Transcript Integer Integer.Bridge Hosted

variable {bundle : OracleBundle} {stage : IntegerStage}

/-- A single level keeps the original oracle. No auxiliary message is available. -/
def FrontOracles.single (stage : IntegerStage) (one : stage.levels.nonterminalCount = 0) :
    FrontOracles stage.bundle stage where
  original := OracleMap.id stage.bundle
  payload many := False.elim (many one)

/-- The auxiliary message is the right component added by the exponent front. -/
def FrontOracles.multiple (stage : IntegerStage) : FrontOracles stage.extended stage where
  original := OracleMap.fst stage.bundle
    (OracleBundle.of stage.levels.Payload stage.levels.payloadInterface)
  payload _ := OracleMap.snd stage.bundle
    (OracleBundle.of stage.levels.Payload stage.levels.payloadInterface)

/-- Keep the split even when the prologue has no coordinates. The same coordinates
determine the hosted checks and the sign claims registered after the outer batch.
`crates/binary-jolt-verifier/src/verifier/outer.rs::verify_batch` -/
def Prologue.ofSparse (queries : FrontOracles bundle stage) (split : stage.Split)
    (out : Integer.Records.SparseOutput stage.Stage (stage.sparseShape split).drawCount) :
    Prologue bundle :=
  let draws := (stage.prologueOutput split out).2
  let members := sparseBatch_exists stage.extended (stage.sparseShape split)
    (stage.sparseInput split) (stage.sourcesForSparse (stage.sparseShape split)) draws
    (configured_routing stage split).1.valid
  ⟨stage, split, draws, members.choose, members.choose_spec, queries⟩

/-- The public placement and the cycle host constructor for one commitment schedule.
The constructor sees the registered endpoints and coverage, but cannot choose either.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer` -/
structure FrontSetup (front : CommittedFront) (queries : FrontOracles bundle front.stage) where
  /-- The original program and pointer table. -/
  bridge : BridgeView bundle
  /-- The epoch-1 header for those columns. -/
  placed : Placement (committedTable bridge)
  /-- The increment opening uses the load reservation of this placement. -/
  load : bridge.straddleLoad = (portGeometry placed.frame).occupied .load
  /-- The store count follows the store reservation of the same placement. -/
  store : bridge.straddleStore = (portGeometry placed.frame).occupied .store
  /-- The M reservation on this header. -/
  reservation : Spec.IntegerPlacement
  /-- The reservation exists even if all class counts are zero. -/
  selected : placed.frame.placement.integer = some reservation
  /-- The prepared reads depend on capacities, before any claim values are known. -/
  sources : bridge.composition = Integer.Records.preparedComposition front.stage.plan.layout.capacities
  /-- The two readers use the same program, trace and pointer digits. -/
  commitment : front.packing.placement.SameCommitment queries.original.f bridge
  /-- The original commitment has exactly the selected sheets. -/
  sheets : front.stage.plan.geometry.logSheets = placed.frame.placement.logSheets
  /-- All cells agree, including padding and growth sheets. -/
  cells : ∀ data sheet cycle column,
    front.stage.witness (queries.original.f data) sheet cycle column =
      placed.witness data (Fin.cast (congrArg (2 ^ ·) sheets) sheet)
        (Fin.cast (congrArg (2 ^ ·) (placed.trace.trans commitment.traceLength).symm) cycle) column
  /-- The class counts are the live counts of this header. -/
  census : ∀ opcode, front.stage.plan.layout.counts opcode =
    placed.frame.header.integerCount opcode.index
  /-- Reserved classes determine the arithmetic layout. -/
  capacities : ∀ opcode, front.stage.plan.layout.capacities opcode =
    placed.frame.placement.integerCapacity opcode.index
  /-- Padding extends the integer table to the selected reservation. -/
  ranks : front.packing.placement.ranks = reservation.ranks
  /-- The arithmetic reader starts after the entire crossing prefix. -/
  suffix : front.packing.placement.rectangles =
    placed.frame.placement.rects.drop placed.frame.header.prefix.segments.length
  /-- Both physical readers use the same word interleaving. -/
  interleaved : front.packing.placement.interleaved = reservation.inWord
  /-- Shared and separate upper words occupy exactly the selected spans. -/
  shared : front.packing.placement.sharedSpans = Integer.Records.recordSpans reservation.ranks
    (2 ^ (reservation.adviceWidth + if reservation.inWord then 1 else 0))
  /-- The upper segment is absent for an interleaved layout. -/
  upper : front.packing.placement.upperSpans = reservation.upper.toList.flatMap fun pair =>
    Integer.Records.recordSpans pair.1 (2 ^ pair.2)
  /-- Both readers split the pointer into the same number of chunks. -/
  chunks : front.packing.placement.pointerChunks = reservation.pointerChunks
  /-- The bridge uses the selected pointer chunks. -/
  digits : List.ofFn bridge.pointer.width =
    Protocol.Layout.balancedWidths placed.frame.logT reservation.pointerChunks
  /-- The certificate reads the pointer rectangles of the M suffix. -/
  rectangles : bridge.pointer.spans = bridgeSpans (physicalAt placed.frame reservation front.stage.plan)
  /-- The pointer check is fixed before the first draw. -/
  certificate : PointerCertificateView bridge
  /-- Access to the original sheets, also in the extended bundle. -/
  original : Openings.ColumnAccess (committedTable bridge)
  /-- The final column query interpolates the actual table. -/
  agrees : original.Agrees
  /-- Construct the cycle host on the registered source order and sampled coverage. -/
  register : ∀ (claims : MEndpoints) (plan : CyclePlan bridge) (order : EndpointOrder plan claims),
    List.ofFn plan.source = claims.sources → plan.hasIncrement = bridge.straddleLoad →
    ∀ coverage, RegisteredHost (bridge := order.registeredView) placed coverage

namespace FrontSetup

variable {front : CommittedFront} {queries : FrontOracles bundle front.stage}
    (setup : FrontSetup front queries) (split : front.stage.Split)
    (out : Integer.Records.SparseOutput front.stage.Stage (front.stage.sparseShape split).drawCount)
    (output : HostOutput (outerShape setup.bridge.logT) (Prologue.ofSparse queries split out).batch.shapes)

/-- Registration replaces the endpoints but leaves the prepared read plan unchanged. -/
def registeredPlan {bridge : BridgeView bundle} {claims : MEndpoints} {plan : CyclePlan bridge}
    (order : EndpointOrder plan claims) : CyclePlan order.registeredView :=
  ⟨plan.source, plan.ordered, plan.hasIncrement, rfl⟩

/-- The same source indices also witness the registration in the updated view. -/
def registeredOrder {bridge : BridgeView bundle} {claims : MEndpoints} {plan : CyclePlan bridge}
    (order : EndpointOrder plan claims) : EndpointOrder (registeredPlan order) claims :=
  ⟨order.index, order.source, order.advice, order.immediate, order.advice_eq,
    order.immediate_eq, order.distinct, order.registered⟩

/-- The source comparison succeeds on every typed joint report, including reports
with false values. Acceptance still requires the outer terminal check.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer` -/
theorem order_exists :
    let result := (Prologue.ofSparse queries split out).finish (logT := setup.bridge.logT) output
    ∃ plan : CyclePlan setup.bridge, List.ofFn plan.source = result.endpoints.sources ∧
      plan.hasIncrement = setup.bridge.straddleLoad ∧ Nonempty (EndpointOrder plan result.endpoints) := by
  intro result
  let stage := front.stage
  let sparse := Prologue.ofSparse queries split out
  apply (endpoint_order_exists stage split (stage.sparseShape split) sparse.draws sparse.batch
    (outerShape setup.bridge.logT) output setup.bridge setup.bridge.straddleLoad).mp
  exact (stage.prepared_sources ⟨fun _ _ _ => false, fun _ => false⟩ split
    (stage.sparseShape split) (stage.sparseInput split) sparse.draws sparse.batch
    (outerShape setup.bridge.logT) output rfl sparse.represents).trans setup.sources.symm

/-- The auxiliary report is absent exactly on the branch without a second message. -/
theorem pending_iff :
    let sparse := Prologue.ofSparse queries split out
    front.stage.pendingOpening (nativeShape := outerShape setup.bridge.logT)
      split sparse.batch output = none ↔ front.levels.nonterminalCount = 0 := by
  let sparse := Prologue.ofSparse queries split out
  exact (auxiliary_host_endpoint front.stage split ⟨fun _ _ _ => false, fun _ => false⟩
    sparse.draws sparse.batch (outerShape setup.bridge.logT) output sparse.represents).1

/-- Reuse the public placement and the pointer certificate. Only the native endpoints
change. The final opening uses the same outer report as the slot and advice claims.
`crates/binary-jolt-verifier/src/verifier/outer.rs::verify_batch`,
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer` -/
def rebind : Rebinding setup.placed
    ((Prologue.ofSparse queries split out).finish (logT := setup.bridge.logT) output) :=
  let result := (Prologue.ofSparse queries split out).finish (logT := setup.bridge.logT) output
  let existsOrder := setup.order_exists split out output
  let plan := existsOrder.choose
  let order := Classical.choice existsOrder.choose_spec.2.2
  let layout : IntegerLayout (bridge := order.registeredView) setup.placed :=
    { front := result
      sources := order.registeredView_composition.trans setup.sources
      cyclePlan := registeredPlan order
      order := registeredOrder order
      registered := rfl
      reservation := setup.reservation
      selected := setup.selected
      trace := (setup.placed.trace.trans setup.commitment.traceLength).symm
      sheets := setup.sheets
      cells := setup.cells
      configuration := setup.commitment.configuration.symm
      counts := funext fun opcode => (front.packing.live opcode).symm.trans
        (congrFun setup.commitment.counts.symm opcode)
      census := setup.census
      capacities := setup.capacities
      ranks := setup.commitment.ranks.trans setup.ranks
      digits := setup.digits
      rectangles := setup.rectangles }
  { plan := plan
    order := order
    layout := layout
    same := rfl
    register := setup.register result.endpoints plan order existsOrder.choose_spec.1
      existsOrder.choose_spec.2.1
    certificate := ⟨setup.certificate.ranks, setup.certificate.ranks_eq, setup.certificate.placed⟩
    access := ⟨setup.original, setup.agrees, fun many =>
      Option.isSome_iff_ne_none.mpr ((setup.pending_iff split out output).not.mpr many)⟩ }

/-- The next challenge is Spartan's equality point, even for an empty prologue. -/
def afterDraw : Batches bundle :=
  fromPrologue setup.placed (Prologue.ofSparse queries split out) (setup.rebind split out)

end FrontSetup

/-- Only the branch selected by the exponent schedule needs a placement and cycle host. -/
structure FrontBranches (front : CommittedFront) where
  /-- One level leaves the oracle bundle unchanged. -/
  single : ∀ one, FrontSetup front (FrontOracles.single front.stage one)
  /-- Further levels use the extended bundle through the last opening. -/
  multiple : front.levels.nonterminalCount ≠ 0 → FrontSetup front (FrontOracles.multiple front.stage)

/-- Run the selected prime, modular and exponent checks, then the sparse draw and
the epoch-1 outer batch. The reservation selects this path even at zero live count.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic_stream`,
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer` -/
def fromArithmetic {shape : Spec.Shape} {inst : Spec.Instance shape} (live : LivePlan inst)
    (branches : FrontBranches live.front) : Batches (original shape) :=
  live.arithmetic (fun one => (branches.single one).afterDraw)
    (fun many => (branches.multiple many).afterDraw)

end BinaryJoltQed.Piop.Composition.Epoch1
