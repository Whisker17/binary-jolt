import BinaryJoltQed.Piop.Integer.Records.Defs.Witness

/-!
# From the integer leaves and sparse reports to coverage registration

The exponent argument and the first Sum-check batch leave claims on local indices of
one opcode. The bridge uses global ranks in the shared pointer table. Only native claims
move to these ranks. Advice and auxiliary claims keep their own commitment coordinates.

## Main definitions

* `SparsePending.nativeEndpoints` selects the claims that go to the bridge, in order.
* `NativeEndpoint.onTiles` moves a local weight to the live ranks of its opcode.
* `BridgeSources.registration` and `BridgeSources.values` give the input to coverage.
* `BridgeSources.prepare` checks the ordered sources before reusing the configured reads.

## Main results

`BridgeRegistrationExists` and `BridgeRegistrationIff` in `Statements.lean` describe the
source order, the support of the weights and the input language of coverage registration.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.Records

open Interactive
open BinaryJoltQed.Protocol.Layout (posColumn readColumn)

/-- The trace sources used by M. The selector of an ADVICE row and its immediate serve
membership. The advice word itself lives in a separate rectangle.
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::SourceId` -/
inductive BridgeSource
  /-- First register operand. -/
  | rs1
  /-- Second register operand. -/
  | rs2
  /-- Destination before the cycle plus the increment, bit by bit. -/
  | rdOut
  /-- The reused branch, low-bit or comparison flag. -/
  | flag (source : RecordFlag)
  /-- The eight indicators of one position digit. -/
  | positionOneHot (digit : Fin 2)
  /-- The ADVICE selector. -/
  | advice
  /-- The class code on an ADVICE row. -/
  | imm

/-- The order of the gathers. Both position sources follow the two membership sources.
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::SourceId::code` -/
def BridgeSource.code : BridgeSource → ℕ
  | .rs1 => 0
  | .rs2 => 1
  | .rdOut => 4
  | .flag .zeroDivisor => 5
  | .flag .overflow => 6
  | .flag .keysDiffer => 7
  | .advice => 10
  | .imm => 11
  | .positionOneHot digit => 12 + digit.val

/-- A native endpoint before the verifier moves its weight to shared ranks.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::PrimitiveEndpoint` -/
structure NativeEndpoint where
  /-- The opcode determines which tiles receive the weight. -/
  opcode : MOpcode
  /-- The trace source selected by the pointer. -/
  source : BridgeSource
  /-- The number of live local indices in the claim. -/
  records : ℕ
  /-- The coefficient of each bit at each local index. -/
  weight : ℕ → Fin 64 → SparseField
  /-- The claimed sum after the public dummy correction. -/
  value : SparseField

/-- Select a native claim. A position claim uses the one-hot indicators, not the
binary expansion of the digit.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::PositionDigitEndpoint::normalize` -/
def SparsePending.native? : SparsePending → Option NativeEndpoint
  | .auxiliary .. => none
  | .linear opcode column records weight value => do
      let source ← match column with
        | .word .rs1 => some BridgeSource.rs1
        | .word .rs2 => some BridgeSource.rs2
        | .word .rd => some BridgeSource.rdOut
        | .word .advice => none
        | .flag flag => some (BridgeSource.flag flag)
        | .position digit => some (BridgeSource.positionOneHot digit)
      return ⟨opcode, source, records, weight, value⟩

/-- The normalized native leaves followed by the native reports, including repeated
sources. Each claim gets its own gather coefficient.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::NormalizedLeaves::append_sparse` -/
def SparsePending.nativeEndpoints (pending : List SparsePending) : List NativeEndpoint :=
  pending.filterMap SparsePending.native?

/-- The advice claims that still need openings on the advice rectangles. -/
def SparsePending.adviceClaims (pending : List SparsePending) : List SparsePending :=
  pending.filter fun
    | .linear _ (.word .advice) .. => true
    | _ => false

/-- The partial evaluations that still need an opening on the auxiliary commitment. -/
def SparsePending.auxiliaryClaims (pending : List SparsePending) : List SparsePending :=
  pending.filter fun
    | .auxiliary .. => true
    | _ => false

/-- The verifier registers each reserved class with its exact live count, even when zero.
A scalar claim places its entire weight at bit zero because the flag is constant across bits.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::m_blocks` and
`crates/binary-jolt-verifier/src/bitz/leaves.rs::NormalizedLeaves::append_sparse` -/
def NativeEndpoint.Fits (endpoint : NativeEndpoint) (placement : RecordPlacement) : Prop :=
  0 < placement.capacity endpoint.opcode ∧ endpoint.records = placement.counts endpoint.opcode ∧
  ∀ flag, endpoint.source = .flag flag → ∀ index < endpoint.records, ∀ bit : Fin 64,
    bit.val ≠ 0 → endpoint.weight index bit = 0

/-- The opcode and local index at a global rank. The shared pointer table uses the
same tiles even when the logical vector uses per-class rectangles.
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::tiles` -/
def RecordPlacement.atRank (placement : RecordPlacement) (rank : ℕ) : Option (MOpcode × ℕ) :=
  ((canonicalTiles placement.counts).find? fun tile =>
    decide (tile.offset ≤ rank ∧ rank < tile.offset + 2 ^ tile.logSize)).map fun tile =>
      (tile.opcode, tile.localStart + (rank - tile.offset))

/-- The weight is zero outside the live tiles of its opcode. Within one of those tiles,
the local index gives the coefficient of the corresponding bit.
`crates/binary-jolt-verifier/src/bitz/bridge/weights.rs::Omega::on_tiles` -/
def NativeEndpoint.onTiles (endpoint : NativeEndpoint) (placement : RecordPlacement)
    (rank : ℕ) (bit : Fin 64) : SparseField :=
  match placement.atRank rank with
  | some (opcode, index) => if opcode = endpoint.opcode then endpoint.weight index bit else 0
  | none => 0

/-- The distinct sources of the native endpoints and membership, in source-code order.
The indices identify the gather to which each claim contributes.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
structure BridgeSources (endpoints : List NativeEndpoint) (count : ℕ) where
  /-- The source of each gather. -/
  source : Fin count → BridgeSource
  /-- Rust sorts the gathers by source code after combining the claims. -/
  ordered : StrictMono fun index => (source index).code
  /-- The gather for each native claim, in claim order. -/
  endpointSource : Fin endpoints.length → Fin count
  /-- The gather reads the named source. -/
  endpoint_eq : ∀ index, source (endpointSource index) = (endpoints.get index).source
  /-- The gather for the selector. -/
  adviceSource : Fin count
  /-- The selector is the ADVICE lane. -/
  advice_eq : source adviceSource = .advice
  /-- The gather for the immediate. -/
  immSource : Fin count
  /-- The immediate is the row's class code. -/
  imm_eq : source immSource = .imm
  /-- The membership claims go to different gathers. -/
  advice_ne_imm : adviceSource ≠ immSource
  /-- The bridge has no gather for an unclaimed source. -/
  sources_registered : ∀ index, (∃ endpoint, endpointSource endpoint = index) ∨
    index = adviceSource ∨ index = immSource

/-- The native table of one source. Scalar sources are constant in the bit coordinates.
The zero indicator of each position digit is one plus the seven stored indicators.
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::SourceId::native_claim`,
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::indicator_one_hot` -/
def RecordPlacement.sourceBit (placement : RecordPlacement) (witness : placement.Witness)
    (source : BridgeSource) (bit : Fin 64) (cycle : Fin (2 ^ placement.logT)) : SparseField :=
  let table := placement.native witness
  let base := Protocol.laneBase table placement.widths placement.publicRows cycle
  let parts := Protocol.laneParts table placement.widths cycle
  let row := placement.row witness cycle
  match source with
  | .rs1 => boolField (base.rs1Value.getLsbD bit.val)
  | .rs2 => boolField (base.rs2Value.getLsbD bit.val)
  | .rdOut => boolField ((placement.rdOut witness cycle).getLsbD bit.val)
  | .flag .zeroDivisor => boolField parts.shouldBranch
  | .flag .overflow => boolField parts.jalrLowBit
  | .flag .keysDiffer => boolField parts.keysDiffer
  | .positionOneHot digit =>
      let stored := fun column : Fin 7 => boolField (readColumn (table cycle) (posColumn digit column))
      if bit.val = 0 then 1 + ∑ column, stored column
      else if hColumn : bit.val - 1 < 7 then stored ⟨bit.val - 1, hColumn⟩ else 0
  | .advice => boolField (row.variant = some .ADVICE)
  | .imm => boolField (row.imm.getLsbD bit.val)

/-- The product of pointer indicators for the digits of a cycle. Each digit stores
only its nonzero indicators, so digit zero uses the affine correction.
`crates/binary-jolt-arith/src/family/pointer.rs::Pointer::indicators` -/
def RecordPlacement.pointerIndicator (placement : RecordPlacement) (witness : placement.Witness)
    (rank : ℕ) (cycle : Fin (2 ^ placement.logT)) : SparseField :=
  ∏ chunk : Fin placement.pointerWidths.length,
    let size := 2 ^ placement.pointerWidths[chunk]
    let digit := cycle.val / 2 ^ (placement.pointerWidths.take chunk.val).sum % size
    let stored := fun value => boolField (placement.pointerBit witness rank chunk.val value)
    if digit = 0 then 1 + ∑ index ∈ Finset.range (size - 1), stored (index + 1)
    else stored digit

-- CHECK: crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::SourceId::native_claim
-- uses the same three native flag columns as the integer argument.
/-- The router source of a native M claim. The three flags reuse native trace columns.
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::SourceId::native_claim` -/
def BridgeSource.sourceId : BridgeSource → Bridge.SourceId
  | .rs1 => .rs1
  | .rs2 => .rs2
  | .rdOut => .rdOut
  | .flag .zeroDivisor => .shouldBranch
  | .flag .overflow => .jalrLowBit
  | .flag .keysDiffer => .keysDiffer
  | .positionOneHot digit => .positionOneHot digit
  | .advice => .advice
  | .imm => .imm

-- CHECK: crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer
-- reads the placement and the original commitment from the same integer context.
/-- The sparse front and the bridge read the same configured trace and packed digits.
Both decoders use the public program and every column of sheet zero. The indicator equality compares
the digit products before either argument establishes that they select a single cycle.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer` -/
structure RecordPlacement.SameCommitment (placement : RecordPlacement) {bundle : OracleBundle}
    (read : bundle.Data → placement.Witness) (context : Bridge.BridgeView bundle) : Prop where
  /-- The cycle indices have the same range. -/
  traceLength : context.logT = placement.logT
  /-- Registration uses the header's live counts. -/
  counts : context.registration.placement.counts = placement.counts
  /-- The packed table preserves all reserved ranks. -/
  ranks : context.registration.placement.ranks = placement.ranks
  /-- The program uses the same variant numbering. -/
  configuration : context.bytecode.configuration = placement.registration.configuration
  /-- The same address chunks select the public rows. -/
  widths : context.admitted.widths = placement.widths
  /-- The program and initial memory agree at those widths. -/
  publicRows : HEq context.bytecode.pub placement.publicRows
  /-- All native sources read the original trace columns on sheet zero. -/
  trace : ∀ data, HEq (context.trace data) (placement.native (read data))
  /-- Both representations read the pointer digits from the same rectangles. -/
  indicators : ∀ data rank cycle, context.pointerIndicator data rank cycle =
    placement.pointerIndicator (read data) rank.val (Fin.ofNat _ cycle.val)

namespace BridgeSources

variable {endpoints : List NativeEndpoint} {count : ℕ} (sources : BridgeSources endpoints count)
    {logRecords : ℕ} (table : Bridge.RecordPlacement logRecords)

-- CHECK: crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register
-- maps each endpoint onto live tiles and sorts the combined gathers by source code.
/-- Coverage registers the class-local endpoints and the two membership sources.
The table supplies the live tiles and the number of reserved ranks.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
def registration : Bridge.Registration logRecords count where
  placement := table
  endpointCount := endpoints.length
  endpoint index :=
    let endpoint := endpoints.get index
    ⟨endpoint.opcode, endpoint.source.sourceId, endpoint.weight, endpoint.value⟩
  source index := (sources.source index).sourceId
  sorted := by
    have code (source : BridgeSource) : source.sourceId.code = source.code := by
      rcases source with _ | _ | _ | (_ | _ | _) | _ | _ | _ <;> rfl
    intro left right earlier
    simp only [code]
    exact sources.ordered earlier
  endpointSource := sources.endpointSource
  endpoint_eq index := congrArg BridgeSource.sourceId (sources.endpoint_eq index)
  adviceSource := sources.adviceSource
  advice_eq := congrArg BridgeSource.sourceId sources.advice_eq
  immSource := sources.immSource
  imm_eq := congrArg BridgeSource.sourceId sources.imm_eq
  sources_registered := sources.sources_registered

-- CHECK: crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register
-- changes the weights and preserves the endpoint values.
/-- The reported values in the order in which the front left the claims. -/
def values : Fin (sources.registration table).endpointCount → SparseField :=
  (sources.registration table).endpointValues

-- CHECK: crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer
-- compares every gather identity with the corresponding entry of the prepared composition.
/-- The sparse front and the read plan use the same ordered list of sources. -/
def Prepared {bundle : OracleBundle} (context : Bridge.BridgeView bundle) : Prop :=
  List.ofFn (fun index => (sources.source index).sourceId) = context.composition

-- CHECK: crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer
-- reuses the read plan only after the comparison in `BridgeSources.prepare_iff`.
/-- Register the pending sources on the configured commitment. The new gathers share
the placement, public rows and packed pointers of the admitted integer argument.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer` -/
def view {bundle : OracleBundle} (context : Bridge.BridgeView bundle)
    (_checked : sources.Prepared context) : Bridge.BridgeView bundle :=
  { context with
    sourceCount := count
    registration := sources.registration context.registration.placement }

-- CHECK: crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer
-- rejects a different source even when the number of gathers agrees.
/-- Compare the registered sources before using the prepared context. -/
def prepare {bundle : OracleBundle} (context : Bridge.BridgeView bundle) :
    Option (Bridge.BridgeView bundle) :=
  if checked : List.ofFn (fun index => (sources.source index).sourceId) = context.composition then
    some (sources.view context checked)
  else none

end BridgeSources

end BinaryJoltQed.Piop.Integer.Records
