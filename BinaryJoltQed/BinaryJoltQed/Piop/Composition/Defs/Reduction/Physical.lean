import BinaryJoltQed.Piop.Composition.Defs.Memory.Bytecode
import BinaryJoltQed.Piop.Composition.Defs.Selection
import BinaryJoltQed.Piop.Composition.Defs.Outer

/-!
# The M suffix of the epoch-1 placement

The crossing families occupy the first rectangles. M uses the remaining rectangles
in shared-word, upper-word and pointer order. The widths and spans depend on the
reservation even when a class has no live record.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1

open Interactive Interaction Verifier.Transcript Integer Integer.Bridge

/-- The word and pointer rectangles after both crossing families.
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::with_live_counts`,
`crates/binary-jolt-verifier/src/statement/integer.rs::FamilyDescriptor::place_native_prefix` -/
def physicalAt (frame : Spec.Epoch1.PlacedHeader) (reservation : Spec.IntegerPlacement)
    (layout : ConfiguredLayout) : MPlacement layout :=
  let rectangles := frame.placement.rects.drop frame.header.prefix.segments.length
  let stride := reservation.adviceWidth + if reservation.inWord then 1 else 0
  let shared := Integer.Records.recordSpans reservation.ranks (2 ^ stride)
  let upper := reservation.upper.toList.flatMap fun pair =>
    Integer.Records.recordSpans pair.1 (2 ^ pair.2)
  let pointers := Integer.Records.recordSpans reservation.ranks
    (Spec.pointerCells frame.logT reservation.pointerChunks)
  let afterWords := rectangles.drop shared.length
  { advice := spans shared rectangles
    pointers := spans pointers (afterWords.drop upper.length)
    allowInWord := reservation.inWord
    capacities := fun opcode => frame.placement.integerCapacity opcode.index
    upper := spans upper afterWords }

/-- The pointer verifier uses the same rectangles as the physical advice layout. -/
def bridgeSpans {layout : ConfiguredLayout} (physical : MPlacement layout) :
    List Integer.Bridge.RecordSpan :=
  physical.pointers.map fun span =>
    ⟨span.first, span.logRecords, span.offset, span.logWidth, span.rectangle.row,
      span.rectangle.column, span.rectangle.logColumns⟩

variable {bundle : OracleBundle} {bridge : BridgeView bundle}

/-- The original commitment and the additional message of a multilevel front.
The sparse members and the final partials query the same auxiliary payload. -/
structure FrontOracles (bundle : OracleBundle) (stage : IntegerStage) where
  /-- The original message viewed by the integer stage. -/
  original : OracleMap bundle stage.bundle
  /-- A nonterminal layer contributes the second message. -/
  payload : stage.levels.nonterminalCount ≠ 0 →
    OracleMap bundle (OracleBundle.of stage.levels.Payload stage.levels.payloadInterface)

/-- Project the sparse witness. A single level never reads the auxiliary coordinates. -/
def FrontOracles.extend {stage : IntegerStage} (queries : FrontOracles bundle stage)
    (data : bundle.Data) : stage.extended.Data :=
  (queries.original.f data, if one : stage.levels.nonterminalCount = 0 then fun _ => false
    else (queries.payload one).f data)

/-- The data used to normalize the front and sparse endpoints after the outer batch.
The same output also gives the three claims at the start of the slot batch. -/
structure FrontResult (bundle : OracleBundle) (logT : ℕ) where
  /-- The integer front selected by the verifier. -/
  stage : IntegerStage
  /-- The oracle projections used by the sparse members. -/
  queries : FrontOracles bundle stage
  /-- Original and auxiliary leaf claims. -/
  split : stage.Split
  /-- The joint prologue draws. -/
  draws : Fin (stage.sparseShape split).drawCount → F128
  /-- The sparse members hosted with Spartan. -/
  batch : SparseBatch stage.extended
  /-- The batch checks the selected front with this split and these draws. -/
  represents : batch.Represents (stage.sparseShape split) (stage.sparseInput split)
    (stage.sourcesForSparse (stage.sparseShape split)) draws
  /-- The openings and host point returned by the joint check. -/
  output : Hosted.HostOutput (outerShape logT) batch.shapes

/-- Both the advice tensors and the native registrations come from the same leaf split
and the same joint outer output. -/
def FrontResult.endpoints {logT : ℕ} (front : FrontResult bundle logT) : MEndpoints :=
  front.stage.endpoints (nativeShape := outerShape logT) front.split
    (front.stage.sparseShape front.split) front.draws front.batch front.output

/-- The slot statement from the native tail of the joint check. -/
def FrontResult.slots {logT : ℕ} (front : FrontResult bundle logT) : Router.Slots.Input ⟨logT⟩ :=
  slotInput (domain := ⟨logT⟩) (shapes := front.batch.shapes) front.output

/-- The public equalities needed to use the front's endpoints on this placement.
The order fixes the bridge's native endpoints as well as the two membership sources. -/
structure IntegerLayout (placed : Placement (committedTable bridge)) where
  /-- The front and outer output on the admitted cycle domain. -/
  front : FrontResult bundle bridge.logT
  /-- All reserved M classes contribute their sources in prepared order. -/
  sources : bridge.composition = Integer.Records.preparedComposition front.stage.plan.layout.capacities
  /-- The registration of their native part. -/
  cyclePlan : CyclePlan bridge
  /-- The index of each primitive source. -/
  order : EndpointOrder cyclePlan front.endpoints
  /-- This bridge uses those endpoints and their values. -/
  registered : bridge.registration = order.registration
  /-- The selected M reservation. -/
  reservation : Spec.IntegerPlacement
  /-- The reservation belongs to this header. -/
  selected : placed.frame.placement.integer = some reservation
  /-- The trace exponent used to address each rectangle. -/
  trace : front.stage.plan.logT = placed.frame.logT
  /-- The integer witness contains exactly the selected sheets. -/
  sheets : front.stage.plan.geometry.logSheets = placed.frame.placement.logSheets
  /-- The sparse witness uses every cell of the same original commitment. -/
  cells : ∀ data sheet cycle column,
    front.stage.witness (front.queries.original.f data) sheet cycle column =
      placed.witness data (Fin.cast (congrArg (2 ^ ·) sheets) sheet)
        (Fin.cast (congrArg (2 ^ ·) trace) cycle) column
  /-- The front and bytecode use the same configuration. -/
  configuration : front.stage.plan.configuration = bridge.bytecode.configuration
  /-- The live ranks used for the advice weights are those of the bridge. -/
  counts : front.stage.plan.layout.counts = bridge.registration.placement.counts
  /-- The registration uses the header's live counts. -/
  census : ∀ opcode, front.stage.plan.layout.counts opcode = placed.frame.header.integerCount opcode.index
  /-- The front and advice tables reserve the same classes. -/
  capacities : ∀ opcode, front.stage.plan.layout.capacities opcode =
    placed.frame.placement.integerCapacity opcode.index
  /-- The record certificate includes every reserved rank. -/
  ranks : bridge.registration.placement.ranks = reservation.ranks
  /-- The digits use the selected pointer chunks, low bits first. -/
  digits : List.ofFn bridge.pointer.width =
    Protocol.Layout.balancedWidths placed.frame.logT reservation.pointerChunks
  /-- The certificate uses the rectangles after the advice words. -/
  rectangles : bridge.pointer.spans = bridgeSpans (physicalAt placed.frame reservation front.stage.plan)

variable {placed : Placement (committedTable bridge)} (selected : IntegerLayout placed)

/-- Build the physical reader from the selected rectangles. -/
def IntegerLayout.physical : MPlacement selected.front.stage.plan :=
  physicalAt placed.frame selected.reservation selected.front.stage.plan

/-- Advice weights and the certificate agree on the exact list of pointer spans. -/
theorem IntegerLayout.pointer_spans : bridge.pointer.spans = bridgeSpans selected.physical :=
  selected.rectangles

/-- The front's live population equals the length of the registered live prefix. -/
theorem IntegerLayout.live_eq :
    bridge.live = (Integer.Records.MOpcode.all.map selected.front.stage.plan.layout.counts).sum := by
  rw [selected.counts, bridge.live_eq]

end BinaryJoltQed.Piop.Composition.Epoch1
