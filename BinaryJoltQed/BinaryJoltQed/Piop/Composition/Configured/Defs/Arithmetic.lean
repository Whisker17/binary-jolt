import BinaryJoltQed.Piop.Composition.Configured.Proofs.Plan

/-!
# The BitZ front and physical placement of a configured plan with M records

The arithmetic front, the sparse members and the physical M rectangles depend on the plan
only through its admitted layout. These definitions copy the mask-3 ones for a configured plan.

## Main definitions

* `LivePlan.front` projects the original sheets onto the logical bits.
* `LivePlan.arithmetic` runs the selected front and the joint sparse draw.
* `LivePlan.physical` and `LivePlan.pointerSpans` give the advice and pointer rectangles.
* `LivePlan.Matches` identifies a bridge view with the admitted layout.

## Main results

The source and auxiliary lemmas are in `Proofs/Sources.lean`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Configured

open Interactive Interaction Integer Integer.Records Integer.Bridge Spec Verifier.Transcript

variable {shape : Spec.Shape} {inst : Instance shape} {bundle : OracleBundle}

namespace LivePlan

variable (live : LivePlan inst)

-- CHECK: crates/binary-jolt-verifier/src/bitz/leaves.rs::planned_classes
/-- The order of the source classes is the order of the first primitive reads. -/
def catalogue :
    SourceCatalogue (live.layout live.valid) live.sparse.leafSources := by
  have count := LeafProof.piece_count (admitted_sparse inst _ live.admitted_plan)
  refine Integer.Bridge.admittedCatalogue (live.layout live.valid) _ count ?_
  intro index
  have bound : index.val < live.sparse.layout.originalClasses.length := by
    rw [← count]
    exact index.isLt
  change ((live.sparse.layout.originalClasses[index.val]?).map fun entry => entry.2.kind).getD
    .native = _
  rw [List.getElem?_eq_getElem bound]
  rfl

/-- The logical projection of the original sheets, as in `Composition.LivePlan.front`.
`crates/binary-jolt-verifier/src/bitz/prepared.rs::PreparedInteger::with_arithmetic` -/
def front : CommittedFront :=
  MachineProofs.committedFront (live.packing live.valid) live.placement_admitted
    live.sparse.schedule live.sparse.leafSources live.catalogue
    Unit Set.univ

/-- The sparse member descriptions determined by the split and the prologue draw.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::verify` -/
def members (split : live.front.stage.Split)
    (prologue : SparseOutput Unit (live.front.stage.sparseShape split).drawCount) :=
  let stage := live.front.stage
  sparseBatch_exists stage.extended (stage.sparseShape split) (stage.sparseInput split)
    (stage.sourcesForSparse (stage.sparseShape split)) (stage.prologueOutput split prologue).2
    (configured_routing stage split).1.valid |>.choose

/-- Run the selected front followed by the joint sparse draw, as in
`Composition.LivePlan.arithmetic`.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic_stream`,
`crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream` -/
def arithmetic
    (single : live.front.levels.nonterminalCount = 0 → (split : live.front.stage.Split) →
      SparseOutput Unit (live.front.stage.sparseShape split).drawCount → Batches (original shape))
    (multiple : live.front.levels.nonterminalCount ≠ 0 → (split : live.front.stage.Split) →
      SparseOutput Unit (live.front.stage.sparseShape split).drawCount →
        Batches live.front.stage.extended) : Batches (original shape) :=
  let stage := live.front.stage
  if one : live.front.levels.nonterminalCount = 0 then
    let next := fun result : Unit × stage.Split =>
      Batches.applyBatch (sparseDraw Unit stage.bundle (stage.sparseShape result.2).drawCount)
        result.1 (fun _ => some (Ledger.bridgeId .sparsePrologue)) (single one result.2)
    match live.plan.prime with
    | .fixed => Batches.applyBatch (stage.singleFront one (fixedSource live.plan.rank)) ()
        (PhaseMap.single stage (PhaseMap.fixed stage.plan.system live.plan.rank)) next
    | .sampled choice => Batches.applyBatch
        (stage.idealSingleFront one (idealInterval live.plan.rank choice)) ()
        (PhaseMap.single stage (PhaseMap.sampled stage.plan.system
          (idealInterval live.plan.rank choice))) next
  else
    let next := fun result : Unit × stage.Split =>
      Batches.applyBatch (sparseDraw Unit stage.extended (stage.sparseShape result.2).drawCount)
        result.1 (fun _ => some (Ledger.bridgeId .sparsePrologue)) (multiple one result.2)
    match live.plan.prime with
    | .fixed => Batches.applyBatch (stage.bitzFront (fixedSource live.plan.rank)) ()
        (PhaseMap.multiple stage (PhaseMap.fixed stage.plan.system live.plan.rank)) next
    | .sampled choice => Batches.applyBatch
        (stage.idealBitzFront (idealInterval live.plan.rank choice)) ()
        (PhaseMap.multiple stage (PhaseMap.sampled stage.plan.system
          (idealInterval live.plan.rank choice))) next

/-- The advice words, the pointer rectangles, the upper rectangles of a separate segment
and the reserved capacities.
`crates/binary-jolt-verifier/src/bitz/front.rs::advice_claims` -/
def physical : MPlacement live.front.stage.plan :=
  let placement := live.front.packing.placement
  let afterWords := placement.rectangles.drop placement.sharedSpans.length
  { advice := spans placement.sharedSpans placement.rectangles
    pointers := spans placement.pointerSpans (afterWords.drop placement.upperSpans.length)
    allowInWord := placement.interleaved
    capacities := placement.capacity
    upper := spans placement.upperSpans afterWords }

/-- The same pointer spans, in the address format of the record certificate. -/
def pointerSpans : List Bridge.RecordSpan :=
  live.physical.pointers.map fun block =>
    ⟨block.first, block.logRecords, block.offset, block.logWidth,
      block.rectangle.row, block.rectangle.column, block.rectangle.logColumns⟩

-- CHECK: crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer
/-- The view uses the digits, addresses, sources, occupancy and cells of the admitted layout.
The fields are those of `Composition.LivePlan.Matches`.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
structure Matches (read : bundle.Data → Witness shape) (view : BridgeView bundle) : Prop where
  /-- The program and protection intervals belong to this instance. -/
  native : NativeRows inst view.bytecode
  /-- An occupied load family adds the increment opening. -/
  load : view.straddleLoad = (Reduce.Ports.PortGeometry.ofAdmitted inst.admitted).occupied .load
  /-- An occupied store family adds its count. -/
  store : view.straddleStore = (Reduce.Ports.PortGeometry.ofAdmitted inst.admitted).occupied .store
  /-- The straddle decoder reads the original sheets. -/
  records : view.straddles = inst.decodeStraddle ∘ read
  /-- The native columns and pointer indicators agree on every input. -/
  commitment : live.front.packing.placement.SameCommitment read view
  /-- The verifier prepares reads for every reserved M class.
  `crates/binary-jolt-verifier/src/bitz/prepared.rs::PreparedInteger::with_arithmetic` -/
  sources : view.composition = Records.preparedComposition live.front.packing.placement.capacity
  /-- The pointer digits have the admitted widths in low-to-high order. -/
  digits : List.ofFn view.pointer.width = live.front.packing.placement.pointerWidths
  /-- The pointer table uses the entire commitment. -/
  sheets : view.pointer.committedSheetsLog = shape.placement.logSheets
  /-- The pointer spans follow the advice words. -/
  rectangles : view.pointer.spans = live.pointerSpans
  /-- The physical cell numbering agrees with the witness interface. -/
  cells : ∀ data cycle column, view.pointer.cell data cycle column =
    cell (shape := shape) (read data) cycle column

end LivePlan

end BinaryJoltQed.Piop.Composition.Configured
