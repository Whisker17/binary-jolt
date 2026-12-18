import BinaryJoltQed.Piop.Integer.Bridge.Defs.Records
import BinaryJoltQed.Protocol.Tables.Layout

/-!
# The cycle gather with the router's native values

The slot prefix leaves a single residual. Its cycle member sends one pushed weight per source,
then the authenticated column reads. The verifier reconstructs every source value from the
native values and these reads at the same cycle point.

## Main definitions

* `CycleSource.reads`, `CycleSource.value` give the reads and the formula for each source.
* `CyclePlan.member` is the degree-two member of the cycle batch.
* `CyclePlan.NativeTablesAgree` specifies the native tables and the committed columns.
* `CyclePlan.recordInput` sends the weights and reads on to record preparation.

## Main results

The statements are in `Piop/Integer/CycleStatements.lean`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer

open Interactive Hosted Bridge Verifier.Transcript
open Protocol.Layout (jalrLowBitColumn keysDifferColumn posColumn)

/-- The source identities of the M bridge, including the native words used to reconstruct
a destination and the two encodings of each position digit.
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::SourceId` -/
inductive CycleSource
  | rs1
  | rs2
  | rdPre
  | branch
  | rdOut
  | shouldBranch
  | jalrLowBit
  | keysDiffer
  | position (chunk : Fin 2)
  | advice
  | immediate
  | positionOneHot (chunk : Fin 2)

/-- The code that orders the registered sources and therefore their pushed weights and reads.
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::SourceId::code` -/
def CycleSource.code : CycleSource → ℕ
  | .rs1 => 0
  | .rs2 => 1
  | .rdPre => 2
  | .branch => 3
  | .rdOut => 4
  | .shouldBranch => 5
  | .jalrLowBit => 6
  | .keysDiffer => 7
  | .position chunk => 8 + chunk.val
  | .advice => 10
  | .immediate => 11
  | .positionOneHot chunk => 12 + chunk.val

/-- The cycle router uses the same source codes as the M bridge.
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::SourceId::code` -/
def CycleSource.sourceId : CycleSource → SourceId
  | .rs1 => .rs1
  | .rs2 => .rs2
  | .rdPre => .rdPre
  | .branch => .branch
  | .rdOut => .rdOut
  | .shouldBranch => .shouldBranch
  | .jalrLowBit => .jalrLowBit
  | .keysDiffer => .keysDiffer
  | .position chunk => .position chunk
  | .advice => .advice
  | .immediate => .imm
  | .positionOneHot chunk => .positionOneHot chunk

/-- The column reads of one source, in proof order. Both position encodings read the
seven stored indicators of the same three-bit chunk.
`crates/binary-jolt-verifier/src/bitz/bridge/reads.rs::SourceId::reads` -/
def CycleSource.reads : CycleSource → List BridgeRead
  | .rdOut => [.increment]
  | .jalrLowBit => [.column ⟨jalrLowBitColumn, by decide⟩]
  | .keysDiffer => [.column ⟨keysDifferColumn, by decide⟩]
  | .position chunk | .positionOneHot chunk =>
      List.ofFn fun digit : Fin 7 =>
        .column ⟨posColumn chunk digit, by unfold posColumn; omega⟩
  | .rs1 | .rs2 | .rdPre | .branch | .shouldBranch | .advice | .immediate => []

/-- **The source at the shared word-bit point.** `weight` is its Boolean equality table.
The reserved M table requires advice at index ten. Each occupied straddle family
adds one count before the shift outputs. A load also adds an increment before
the branch values. `read` starts at this source's first read. Indicator zero equals one plus the sum of the seven stored indicators.
`crates/binary-jolt-verifier/src/proof/router_cycle/stream.rs::CycleInputs::read_native`,
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::SourceId::native_claim` -/
def CycleSource.value (extraCells : ℕ) (weight native read : ℕ → F128) :
    CycleSource → F128
  | .rs1 => native 0
  | .rs2 => native 1
  | .rdPre => native 2
  | .immediate => native 3
  | .advice => native 10
  | .branch => native (17 + extraCells)
  | .shouldBranch => native (18 + extraCells)
  | .rdOut => native 2 + read 0
  | .jalrLowBit | .keysDiffer => read 0
  | .position _ =>
      ∑ digit : Fin 7, read digit *
        ∑ bit : Fin 3, if (digit.val + 1).testBit bit then weight bit else 0
  | .positionOneHot _ =>
      weight 0 + ∑ digit : Fin 7, read digit * (weight (digit.val + 1) + weight 0)

variable {bundle : OracleBundle} {view : BridgeView bundle}

-- CHECK: crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register
-- reuses the read plan only for the composition checked in `endpoint_order_exists`.
/-- A cycle gather's sources in registration order and the presence of the native
increment cell, as determined by the configured router.
`crates/binary-jolt-verifier/src/bitz/bridge/reads.rs::ReadPlan::new` -/
structure CyclePlan (view : BridgeView bundle) where
  /-- One identity per gather, in source-code order. -/
  source : Fin view.sourceCount → CycleSource
  /-- Each source appears once, in the order used for the gather coefficients. -/
  ordered : StrictMono fun index => (source index).code
  /-- Whether the router's memory member sends an increment. -/
  hasIncrement : Bool
  /-- Each gather has the identity prescribed by the prepared read plan at that index. -/
  prepared : List.ofFn (fun index => (source index).sourceId) = view.composition

namespace CyclePlan

variable (plan : CyclePlan view)

/-- The verifier reads one count per occupied straddle family and the optional increment.
`crates/binary-jolt-verifier/src/proof/router_cycle/stream.rs::CycleInputs::read_native` -/
def extraCells : ℕ :=
  view.straddleLoad.toNat + view.straddleStore.toNat + plan.hasIncrement.toNat

/-- Concatenate the reads in source order, including repeated reads.
`crates/binary-jolt-verifier/src/bitz/bridge/reads.rs::ReadPlan::new` -/
def reads : List BridgeRead :=
  (List.finRange view.sourceCount).flatMap fun index => (plan.source index).reads

/-- The first read of this source follows all reads of preceding sources.
`crates/binary-jolt-verifier/src/bitz/bridge/reads.rs::ReadPlan::of` -/
def start (index : Fin view.sourceCount) : ℕ :=
  (((List.finRange view.sourceCount).take index.val).flatMap fun previous =>
    (plan.source previous).reads).length

/-- The member occupies every cycle round and sends only weights and reads.
`crates/binary-jolt-verifier/src/bitz/bridge/gather.rs::CycleGather::new` -/
def shape : MemberShape where
  windowLength := view.logT
  degrees := fun _ => 2
  degrees_pos := fun _ => Nat.zero_lt_succ 1
  outputCount := view.sourceCount + plan.reads.length
  defers := false

/-- **The cycle gather of the M records.** The host receives the prefix residual as this
member's input claim. The terminal combines the pushed weights with the reconstructed source
values using the prefix coefficients. Every read comes from the suffix of the output vector.
`crates/binary-jolt-verifier/src/bitz/bridge/gather.rs::CycleGather::expected_final_claim` -/
def member
    (weights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
    (pending : PendingCycleClaim view.sourceCount) : HostedMember bundle plan.shape where
  summand := fun data => boundedPolynomial 2 (cycleGatherSummand view weights pending data)
  degreeOf_summand_le := fun data round =>
    degreeOf_boundedPolynomial_le 2 (cycleGatherSummand view weights pending data) round
  outputs := fun data point => Fin.append
    (fun index : Fin view.sourceCount => multilinearAt point
      (atBitPoint pending.bitPoint (pushedWeightTable view (weights index) data)))
    (fun read : Fin plan.reads.length =>
      readValue view data pending.bitPoint point (plan.reads.get read))
  expectedFinalClaim := fun host =>
    let native := fun index => host.nativeValues.getD index 0
    ∑ index : Fin view.sourceCount,
      let read := fun offset =>
        if hRead : plan.start index + offset < plan.reads.length then
          host.ownOutputs (Fin.natAdd view.sourceCount
            (⟨plan.start index + offset, hRead⟩ : Fin plan.reads.length))
        else 0
      pending.alphas index * host.ownOutputs (Fin.castAdd plan.reads.length index) *
        (plan.source index).value plan.extraCells (cubeWeight pending.bitPoint) native read

/-- **The router and bridge use the same tables.** Each source entry at a Boolean vertex
uses the native word bits and committed columns of that cycle. The router opens the native
words at the shared word-bit point and its own cycle point, while each committed column
has its own multilinear extension. These are identities of the individual input tables,
before the gathers are weighted or summed.
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::SourceId::native_claim` -/
def NativeTablesAgree (pending : PendingCycleClaim view.sourceCount)
    {nativeShape : NativeShape} (native : NativePart bundle nativeShape) : Prop :=
  ∃ hRounds : nativeShape.rounds = view.logT,
    19 + plan.extraCells ≤ nativeShape.valueCount ∧
    ∀ data : bundle.Data,
      ∃ (words : ℕ → Fin (2 ^ wordBits) → Fin (2 ^ view.logT) → F128)
        (columns : ℕ → Fin (2 ^ view.logT) → F128),
        (∀ (index : Fin view.sourceCount) (bit : Fin (2 ^ wordBits)) (cycle : Fin (2 ^ view.logT)),
          let read := fun offset : ℕ =>
            match (plan.source index).reads[offset]? with
            | some .increment => columns bit.val cycle
            | some (.column column) => columns column cycle
            | none => 0
          view.sourceTable index data bit cycle =
            (plan.source index).value plan.extraCells (fun position =>
              if position = bit.val then 1 else 0) (fun cell => words cell bit cycle) read) ∧
        (∀ column point, view.bitsColumnAt data column point = multilinearAt point (columns column)) ∧
        (∀ bit cycle, words 10 bit cycle = view.adviceTable data cycle) ∧
        ∀ point : Fin view.logT → F128,
          ∀ cell ∈ [0, 1, 2, 3, 10, 17 + plan.extraCells, 18 + plan.extraCells],
            (List.ofFn (native.values data (point ∘ Fin.cast hRounds))).getD cell 0 =
              multilinearAt point (atBitPoint pending.bitPoint (words cell))

/-- The record input uses the host's advice value and exactly the two blocks that the gather
sends. No other advice family is present in the supported configurations.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::prepare` -/
def recordInput {nativeShape : NativeShape} (output : HostOutput nativeShape [plan.shape]) :
    RecordPreparationInput view.sourceCount plan.reads.length where
  pushed := fun index => output.2.2.2.1 0 (Fin.castAdd plan.reads.length index)
  reads := fun read => output.2.2.2.1 0 (Fin.natAdd view.sourceCount read)
  advice := (List.ofFn output.2.2.1).getD 10 0
  otherCounts := 0

end CyclePlan

end BinaryJoltQed.Piop.Integer
