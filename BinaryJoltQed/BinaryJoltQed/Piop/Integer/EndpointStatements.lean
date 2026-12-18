import BinaryJoltQed.Piop.Integer.Defs.Endpoints

/-!
# The claims registered after the outer Sum-check

The claims on live sources must account for every reported value and every direct
sign check. The auxiliary partials go to their own opening. Membership checks the
opcode and selector at the same ranks as the native claims.

## Main definitions

* `RegisteredEndpointsExact` compares the two lists to the primitive and sparse claims.
* `EndpointOrderExists` gives the ordered gathers for the generated claims.
* `CoverageInputOfEndpoints` transfers the native list to the bridge's input language.

## Main results

The proofs are in `Piop/Integer/Proofs/Endpoints.lean`.
-/

namespace BinaryJoltQed.Piop.Integer

open Interactive Hosted Records Bridge Verifier.Transcript

/-- **The registered lists are true exactly when the primitive and sparse claims hold.**
The batch fixes the number and order of outputs. Its last member may be the auxiliary
reduction, whose partials are checked separately. The block list fixes the live ranks
and the dummy records. The equivalence covers honest outputs and arbitrary reports,
including a W block with only a sign-extension claim.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::register`,
`crates/binary-jolt-verifier/src/bitz/leaves.rs::NormalizedLeaves::append_sparse` -/
def RegisteredEndpointsExact : Prop :=
  ∀ (stage : IntegerStage) (data : stage.extended.Data) (shape : SparseShape)
    (input : PrologueInput shape) (draws : Fin shape.drawCount → F128)
    (batch : SparseBatch stage.extended) (nativeShape : NativeShape)
    (output : HostOutput nativeShape batch.shapes)
    (split : stage.Split),
    shape.blocks = stage.plan.layout.classBlocks →
    batch.Represents shape input (stage.sourcesForSparse shape) draws →
    let sources := stage.sourcesForSparse shape data
    let records := stage.plan.recordsOf (stage.witness data.1)
    let claims := stage.endpoints (nativeShape := nativeShape) split shape draws batch output
    claims.Holds stage.plan records ↔
      (∀ piece, (stage.sources.kind piece).IsDecoder = false →
        split.values.1 piece = ∑ bit,
          stage.catalogue.binding.weight (stage.originalWeight split) piece bit *
          bitValue (stage.bits data.1 bit)) ∧
      (∀ index : Fin batch.shapes.length, index.val < (sparseBlocks shape).length →
        output.2.2.2.1 index = (batch.members index).outputs data
          (tailPoint (batch.shapes.get index).windowLength output.1)) ∧
      ∀ value ∈ shape.signExtensionClaims sources draws, value = 0

-- CHECK: crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register
-- compares the full source list. `endpoint_order_exists` constructs the plan on success.
/-- **The prepared read plan applies exactly when the ordered sources agree.**
Each distinct source, including both membership sources, must occur in its prepared
position. The native router fixes the increment flag.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
def EndpointOrderExists : Prop :=
  ∀ (stage : IntegerStage) (split : stage.Split) (shape : SparseShape)
    (draws : Fin shape.drawCount → F128) (batch : SparseBatch stage.extended)
    (nativeShape : NativeShape) (output : HostOutput nativeShape batch.shapes)
    {bundle : OracleBundle} (view : BridgeView bundle) (hasIncrement : Bool),
    let claims := stage.endpoints (nativeShape := nativeShape) split shape draws batch output
    claims.sources.map CycleSource.sourceId = view.composition ↔
    ∃ plan : CyclePlan view, List.ofFn plan.source = claims.sources ∧
      plan.hasIncrement = hasIncrement ∧ Nonempty (EndpointOrder plan claims)

-- CHECK: crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register
-- reads the original tiles from the same placement as the committed pointers.
/-- **Coverage checks exactly the native claims and membership.** Each source bit
with nonzero weight must be the corresponding bit of the virtualized record. The
live count fixes how many ranks to map. The advice claims remain for the family member.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
def CoverageInputOfEndpoints : Prop :=
  ∀ {bundle : OracleBundle} (view : BridgeView bundle) (plan : CyclePlan view)
    (layout : ConfiguredLayout) (claims : MEndpoints) (order : EndpointOrder plan claims)
    (data : bundle.Data) (records : MOpcode → ℕ → MRecord),
    view.registration.placement.tiles = recordTiles layout.layout.counts →
    view.live = (MOpcode.all.map layout.layout.counts).sum →
    (∀ (endpoint : Fin claims.native.length) (rank : Fin (2 ^ view.logRecords)), rank.val < view.live →
      let claim := claims.native.get endpoint
      ∀ index, layout.rankRecord rank.val = some (claim.opcode, index) →
      ∀ bit, claim.weight index bit ≠ 0 →
        order.registeredView.virtualSource (order.index endpoint) data rank bit =
          claim.source.read (records claim.opcode index) bit) →
    ((claims.values, data) ∈ coverageInputLanguage order.registeredView ↔
      MembershipHolds order.registeredView data ∧
        ∀ claim ∈ claims.native, claim.value = claim.evaluate layout records)

end BinaryJoltQed.Piop.Integer
