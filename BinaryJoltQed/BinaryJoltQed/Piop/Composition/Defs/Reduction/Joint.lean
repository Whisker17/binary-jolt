import BinaryJoltQed.Piop.Composition.Defs.Reduction.Prefix

/-!
# The joint outer batch after the arithmetic front

The outer batch runs before endpoint registration. The native member therefore
reads the immutable program and placed rows directly. Registration changes only
the list of endpoints. The checked host for the resulting list uses the same rows.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1

open Interactive Interaction Verifier.Transcript Integer Integer.Bridge Hosted

variable {bundle : OracleBundle} {bridge : BridgeView bundle}
    (placed : Placement (committedTable bridge))

/-- Routing before the coverage draws. The native witness does not depend on the
values that will be opened at the end of the outer batch. -/
def jointWitness (data : bundle.Data) : Fin 448 → Fin (2 ^ bridge.logT) → F128 :=
  let rows := fun family => (placed.frame.decodeTable (placed.witness data) family).live
  let routes := Router.Slots.canonicalRoutes bridge.bytecode.configuration bridge.admitted.widths
    bridge.admitted.lowestAddress.toBitVec ((portGeometry placed.frame).occupied .load)
  Constraints.Run.Epoch1.routedWitness bridge.admitted.widths (fieldTable (bridge.trace data))
    (rows .load ++ rows .store) bridge.bytecode.pub routes

/-- The native slot routing has the very witness used by the preceding outer batch. -/
theorem jointWitness_eq {m : MJoin bridge} (integer : IntegerSource m placed)
    (data : bundle.Data) : jointWitness placed data = integer.checked.routed data := by
  unfold CycleSource.routed
  rw [integer.same_trace]
  rfl

/-- A sparse prologue and its hosted batch before the joint point has been sampled. -/
structure Prologue (bundle : OracleBundle) where
  /-- The checked integer stage. -/
  stage : IntegerStage
  /-- The claims from the last exponent layer. -/
  split : stage.Split
  /-- The prologue challenge. -/
  draws : Fin (stage.sparseShape split).drawCount → F128
  /-- The members for that split and challenge. -/
  batch : SparseBatch stage.extended
  /-- These members realize the selected sparse checks. -/
  represents : batch.Represents (stage.sparseShape split) (stage.sparseInput split)
    (stage.sourcesForSparse (stage.sparseShape split)) draws
  /-- The projections used again by the last opening. -/
  queries : FrontOracles bundle stage

/-- Normalize only the endpoints of the actual joint result. -/
def Prologue.finish (front : Prologue bundle) {logT : ℕ}
    (output : HostOutput (outerShape logT) front.batch.shapes) : FrontResult bundle logT :=
  ⟨front.stage, front.queries, front.split, front.draws, front.batch, front.represents, output⟩

/-- Rebind the native endpoints on the same bridge after the joint batch. -/
structure Rebinding (result : FrontResult bundle bridge.logT) where
  /-- Source identities in prepared order. -/
  plan : CyclePlan bridge
  /-- The registration of precisely these endpoints. -/
  order : EndpointOrder plan result.endpoints
  /-- The public layout after rebinding. -/
  layout : IntegerLayout (bridge := order.registeredView) placed
  /-- The advice claims, slot claims and any pending opening use this result. -/
  same : layout.front = result
  /-- Register the cycle host on the coverage output of this bridge. -/
  register : ∀ coverage, RegisteredHost (bridge := order.registeredView) placed coverage
  /-- The pointer check for the rebound native sources. -/
  certificate : PointerCertificateView order.registeredView
  /-- The original and any auxiliary queries. -/
  access : FrontAccess layout

/-- Host the sparse members with the native zero claim. Use this joint output for
coverage, the registered slot and cycle batches, memory, reduction and openings.
`crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream` -/
def fromPrologue (front : Prologue bundle)
    (rebind : ∀ output : HostOutput (outerShape bridge.logT) front.batch.shapes,
      Rebinding placed (front.finish (logT := bridge.logT) output)) : Batches bundle :=
  let members := projectMembers (bundle := bundle) (extended := front.stage.extended)
    front.queries.extend front.batch.members
  Batches.step (Choreo.challenge (Fin (6 + bridge.logT) → F128) fun tau =>
    hostProtocol (routedPart (bundle := bundle) (jointWitness placed) tau)
      members (Fin.append ![0] front.batch.claims))
    (PhaseMap.hosted .spartanOuter 2) fun output =>
      let next := rebind output
      next.layout.fromCoverage next.register next.certificate next.access

end BinaryJoltQed.Piop.Composition.Epoch1
