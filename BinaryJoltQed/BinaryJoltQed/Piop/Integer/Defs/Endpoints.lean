import BinaryJoltQed.Piop.Integer.Defs.Phases

/-!
# Registering the M endpoints after the outer Sum-check

A sparse member reports evaluations on a padded block. The verifier subtracts the
known dummy contribution and maps the live records to their ranks in the commitment.
The bridge checks the native claims. Advice stays separate for the joint family member.

## Main definitions

* `frontEndpoints` gives the primitive claims from the original leaf split.
* `sparseEndpoints` adds sign extensions, comparison and decoder outputs, then position digits.
* `MEndpoints.sources` lists each gather source once in increasing code order.
* `EndpointOrder.registration` maps the native weights to the committed tiles.
* `EndpointOrder.run` registers the claims together with class membership.

## Main results

The statements are in `Piop/Integer/EndpointStatements.lean`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer

open Interactive Hosted Records Bridge Verifier.Transcript

/-- An endpoint of the M argument reads a word, a scalar flag or one of the two
three-bit digits of the comparison position.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::SparseEndpoints` -/
inductive MSource
  | word (field : RecordWord)
  | flag (field : RecordFlag)
  | digit (chunk : Fin 2)

/-- The router checks every source except the advice word. -/
def MSource.router : MSource → Option CycleSource
  | .word field => (RecordSource.word field).router
  | .flag field => (RecordSource.flag field).router
  | .digit chunk => some (.positionOneHot chunk)

/-- A digit is a one-hot table with eight entries. A flag has weight only at bit zero.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::PositionDigitEndpoint::normalize` -/
def MSource.read (record : MRecord) (bit : Fin (2 ^ wordBits)) : MSource → F128
  | .word field => boolField ((record.word field).testBit bit)
  | .flag field => if bit.val = 0 then boolField (record.flag field) else 0
  | .digit chunk =>
    if record.position.val / 2 ^ (3 * chunk.val) % 8 = bit.val then 1 else 0

/-- A linear claim over one opcode's live records, indexed locally before tiling.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::PrimitiveEndpoint` -/
structure MEndpoint where
  /-- The block that owns the local record indices. -/
  opcode : MOpcode
  /-- The word, flag or position digit to read. -/
  source : MSource
  /-- The weight of each bit of each local record. -/
  weight : ℕ → Fin (2 ^ wordBits) → F128
  /-- The value claimed for the live prefix. -/
  value : F128

/-- The value of an endpoint on the live records, excluding all padding. -/
def MEndpoint.evaluate (endpoint : MEndpoint) (plan : ConfiguredLayout)
    (records : MOpcode → ℕ → MRecord) : F128 :=
  ∑ index ∈ Finset.range (plan.layout.counts endpoint.opcode), ∑ bit,
    endpoint.weight index bit * endpoint.source.read (records endpoint.opcode index) bit

/-- The two lists consumed by the bridge and the family reduction, in verifier order.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::NormalizedLeaves` -/
structure MEndpoints where
  /-- Native claims, including the position digits. -/
  native : List MEndpoint
  /-- Claims on the committed advice words. -/
  advice : List MEndpoint

/-- Separate advice from native claims, preserving order within each list. -/
def MEndpoints.ofList (claims : List MEndpoint) : MEndpoints :=
  ⟨claims.filter fun claim => claim.source.router.isSome,
    claims.filter fun claim => claim.source.router.isNone⟩

/-- The claims from the front precede the claims from the outer Sum-check.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::NormalizedLeaves::append_sparse` -/
def MEndpoints.append (front sparse : MEndpoints) : MEndpoints :=
  ⟨front.native ++ sparse.native, front.advice ++ sparse.advice⟩

/-- Both lists give the true values of their live sources. -/
def MEndpoints.Holds (claims : MEndpoints) (plan : ConfiguredLayout)
    (records : MOpcode → ℕ → MRecord) : Prop :=
  ∀ claim ∈ claims.native ++ claims.advice, claim.value = claim.evaluate plan records

/-- Turn each original leaf piece into a primitive weight on the local records.
Quotient and gap pieces go to the decoder and have no direct opening.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::BoundLeaves::normalize_endpoints` -/
def frontEndpoints (stage : IntegerStage) (weight : Fin (2 ^ stage.plan.system.logBits) → F128)
    (values : Fin stage.sources.pieceCount → F128) : MEndpoints :=
  MEndpoints.ofList <| (List.finRange stage.sources.pieceCount).filterMap fun piece =>
    let entry := stage.catalogue.entry piece
    let make := fun source : MSource =>
      some (⟨entry.1, source, fun index bit =>
        sourceSum stage.plan weight entry fun _ localIndex column =>
          if localIndex = index ∧ column = bit.val then 1 else 0, values piece⟩ : MEndpoint)
    match entry.2 with
    | .word field => make (.word field)
    | .flag field => make (.flag field)
    | .gap | .quotient => none

-- CHECK: crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs::word restricts only
-- raw advice to live indices. Native weights retain the full record point until tiling.
/-- Remove the public dummy contribution. A flag uses just bit zero and a digit's
dummy value is the indicator of position zero.
`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs::word`,
`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs::positions` -/
def liveEndpoint (block : Block) (source : MSource) (record : Fin block.logCapacity → F128)
    (weights : Fin (2 ^ wordBits) → F128) (padded : F128) : MEndpoint :=
  let suffix := 1 + ∑ index ∈ Finset.range block.records, cubeWeight record index
  let dummy := ∑ bit, weights bit * source.read (dummyRecord block.opcode) bit
  let limit := if source.router.isSome then 2 ^ block.logCapacity else block.records
  ⟨block.opcode, source, fun index bit =>
    if index < limit then cubeWeight record index * weights bit else 0,
    padded + suffix * dummy⟩

/-- A comparison key reads only the low word. The complemented divisor also
adds the sum of the low weights to its own sign bit.
`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs::key` -/
def keyEndpoint (block : Block) (record : Fin block.logCapacity → F128)
    (point : Fin wordBits → F128) (key : ComparisonKey) (value : F128) : MEndpoint :=
  let low := fun bit : Fin (2 ^ wordBits) =>
    if bit.val < block.opcode.width then cubeWeight point bit else 0
  match key with
  | .word field => liveEndpoint block (.word field) record low value
  | .complement field _ =>
    liveEndpoint block (.word field) record
      (fun bit => low bit + if bit.val = block.opcode.width - 1 then ∑ index, low index else 0)
      value

-- CHECK: crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs::sign_extension
-- binds the record point on the block's capacity, as for the other native endpoints.
/-- Every W operation contributes a zero claim on the high destination bits
minus the sign bit, even when the block contributes no hosted member.
`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs::sign_extension` -/
def signEndpoints (shape : SparseShape) (draws : Fin shape.drawCount → F128) :
    List MEndpoint :=
  shape.blocks.zipIdx.filterMap fun entry => do
    let block := entry.1
    let sign ← block.opcode.integerClass.signExtension
    let start := shape.blockStart entry.2 + SparseShape.comparisonDraws block +
      shape.decoderDraws block
    let record := drawRange draws start block.logCapacity
    let point := drawRange draws (start + block.logCapacity) wordBits
    let upper := ∑ bit ∈ (Finset.range 64).filter (sign < ·), cubeWeight point bit
    return ⟨block.opcode, .word .rd, fun index bit =>
      if index < 2 ^ block.logCapacity then cubeWeight record index *
        (if bit.val = sign then upper else if sign < bit.val then cubeWeight point bit else 0)
      else 0, 0⟩

/-- The sparse members of the M catalogue. A signed remainder uses the decoder,
and the other divisions use a comparison. -/
def sparseBlocks (shape : SparseShape) : List Block :=
  shape.blocks.filter fun block =>
    SparseShape.hasComparison block.opcode || SparseShape.hasDecoder block.opcode

/-- Convert a member's outputs to word and scalar claims and two position claims.
The typed host fixes the length of each output vector. The first three comparison
values are the two keys and the right key at the position point.
`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs::register` -/
def memberEndpoints {rounds : ℕ} (point : Fin rounds → F128) (block : Block)
    (values : List F128) : List MEndpoint × List MEndpoint :=
  let value := fun index => values.getD index 0
  let decoder := SparseShape.hasDecoder block.opcode
  let bitCount := if decoder then decoderBitVariables block.opcode else wordBits
  let window := tailPoint (bitCount + 6 + block.logCapacity) point
  let position := subPoint window bitCount 6
  let record := subPoint window (bitCount + 6) block.logCapacity
  let digits := List.ofFn fun chunk : Fin 2 =>
    let digitPoint := subPoint position (3 * chunk.val) 3
    liveEndpoint block (.digit chunk) record
      (fun bit => if bit.val < 8 then cubeWeight digitPoint bit else 0)
      (value ((if decoder then 1 else 3) + chunk.val))
  if decoder then
    let bitPoint := subPoint window 0 bitCount
    ([liveEndpoint block (.word .advice) record
      (fun bit => if bit.val < block.opcode.width then cubeWeight bitPoint bit else 0)
      (value 0)], digits)
  else
    let bitPoint := subPoint window 0 wordBits
    let comparison := comparisonOf block.opcode
    let scalar := fun bit : Fin (2 ^ wordBits) => if bit.val = 0 then (1 : F128) else 0
    let sign := if comparison.target = .signedDivisor then
      [liveEndpoint block (.word .rs2) record
        (fun bit => if bit.val = block.opcode.width - 1 then 1 else 0) (value 7)]
      else []
    ([keyEndpoint block record bitPoint comparison.left (value 0),
      keyEndpoint block record bitPoint comparison.right (value 1),
      keyEndpoint block record position comparison.right (value 2),
      liveEndpoint block (.flag .keysDiffer) record scalar (value 5),
      liveEndpoint block (.flag .zeroDivisor) record scalar (value 6)] ++ sign, digits)

/-- Register the sign claims first, then the host's comparison and decoder outputs
in block order, then the normalized position digits. The auxiliary member, if present,
is last and leaves its own opening outside these two lists.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::register`,
`crates/binary-jolt-verifier/src/bitz/leaves.rs::NormalizedLeaves::append_sparse` -/
def sparseEndpoints {bundle : OracleBundle} {nativeShape : NativeShape} (shape : SparseShape)
    (draws : Fin shape.drawCount → F128) (batch : SparseBatch bundle)
    (output : HostOutput nativeShape batch.shapes) : MEndpoints :=
  let values := List.ofFn fun index => List.ofFn (output.2.2.2.1 index)
  let members := List.zipWith (memberEndpoints output.1) (sparseBlocks shape) values
  MEndpoints.ofList (signEndpoints shape draws ++ members.flatMap Prod.fst ++
    members.flatMap Prod.snd)

/-- The normalized claims in the order in which the verifier passes them to the bridge
and the advice reduction. The weight and values are the original part of the leaf split.
`crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream` -/
def IntegerStage.endpoints (stage : IntegerStage) {nativeShape : NativeShape}
    (split : stage.Split) (shape : SparseShape)
    (draws : Fin shape.drawCount → F128) (batch : SparseBatch stage.extended)
    (output : HostOutput nativeShape batch.shapes) : MEndpoints :=
  (frontEndpoints stage (stage.originalWeight split) split.values.1).append
    (sparseEndpoints (nativeShape := nativeShape) shape draws batch output)

/-- The membership sources and the native sources, each listed once. The verifier
sorts the resulting gathers by source code before drawing the router coefficients.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
def MEndpoints.sources (claims : MEndpoints) : List CycleSource :=
  let catalogue : List CycleSource :=
    [.rs1, .rs2, .rdPre, .branch, .rdOut, .shouldBranch, .jalrLowBit, .keysDiffer,
      .position 0, .position 1, .advice, .immediate, .positionOneHot 0, .positionOneHot 1]
  let used : List CycleSource := [.advice, .immediate] ++ claims.native.filterMap (fun claim => claim.source.router)
  catalogue.filter fun source => used.any fun entry => entry.code == source.code

/-- The public indices of all sources named by the native endpoints and membership
claims. The cycle plan lists each identity once in increasing source-code order.
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::SourceComposition::of` -/
structure EndpointOrder {bundle : OracleBundle} {view : BridgeView bundle}
    (plan : CyclePlan view) (claims : MEndpoints) where
  /-- The index of each native source. -/
  index : Fin claims.native.length → Fin view.sourceCount
  /-- Each source agrees with the primitive endpoint. -/
  source : ∀ endpoint,
    (claims.native.get endpoint).source.router = some (plan.source (index endpoint))
  /-- The two public membership source indices. -/
  advice : Fin view.sourceCount
  /-- The immediate source carries the opcode. -/
  immediate : Fin view.sourceCount
  /-- The advice membership source reads the selector. -/
  advice_eq : plan.source advice = .advice
  /-- The class membership source reads the immediate. -/
  immediate_eq : plan.source immediate = .immediate
  /-- The membership claims have different sources. -/
  distinct : advice ≠ immediate
  /-- No gather can be added without a corresponding claim. -/
  registered : ∀ source, (∃ endpoint, index endpoint = source) ∨ source = advice ∨ source = immediate

variable {bundle : OracleBundle} {view : BridgeView bundle} {plan : CyclePlan view}
  {claims : MEndpoints}

/-- Move an endpoint to the committed rank of each live record of its opcode. -/
def MEndpoint.onTiles (layout : ConfiguredLayout) (endpoint : MEndpoint)
    (rank : ℕ) (bit : Fin (2 ^ wordBits)) : F128 :=
  match layout.rankRecord rank with
  | some (opcode, index) => if opcode = endpoint.opcode then endpoint.weight index bit else 0
  | none => 0

-- CHECK: crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register
-- maps each local claim onto the admitted tiles before grouping claims by source.
/-- Register the class-local weights and values on the original record placement.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
def EndpointOrder.registration (order : EndpointOrder plan claims) :
    Registration view.logRecords view.sourceCount where
  placement := view.registration.placement
  endpointCount := claims.native.length
  endpoint index :=
    let claim := claims.native.get index
    ⟨claim.opcode, (plan.source (order.index index)).sourceId, claim.weight, claim.value⟩
  source index := (plan.source index).sourceId
  sorted := by
    have code (source : CycleSource) : source.sourceId.code = source.code := by
      cases source <;> rfl
    intro left right earlier
    simp only [code]
    exact plan.ordered earlier
  endpointSource := order.index
  endpoint_eq _ := rfl
  adviceSource := order.advice
  advice_eq := congrArg CycleSource.sourceId order.advice_eq
  immSource := order.immediate
  imm_eq := congrArg CycleSource.sourceId order.immediate_eq
  sources_registered := order.registered

-- CHECK: crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register
-- uses the prepared source order established by `endpoint_order_exists`.
/-- The registered gathers use the same commitment, public rows, sources and record placement.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
def EndpointOrder.registeredView (order : EndpointOrder plan claims) : BridgeView bundle :=
  { view with registration := order.registration }

/-- Endpoint values precede membership values in the order used by the bridge. -/
def MEndpoints.values (endpoints : MEndpoints) : Fin endpoints.native.length → F128 :=
  fun index => (endpoints.native.get index).value

/-- Draw membership and gather coefficients for exactly the registered endpoints.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
def EndpointOrder.run (order : EndpointOrder plan claims) (nonce : Option UInt64) :=
  runCoverage order.registeredView claims.values nonce

end BinaryJoltQed.Piop.Integer
