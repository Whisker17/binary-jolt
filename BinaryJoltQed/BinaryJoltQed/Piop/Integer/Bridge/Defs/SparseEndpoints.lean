import BinaryJoltQed.Piop.Integer.Bridge.Defs.CommittedFront

/-!
# Native claims of the sparse members

A comparison or decoder reports values on a padded block of one opcode. Registration
subtracts the public suffix and gathers the remaining values over the live pointers.
The sign-extension checks come first, followed by the native comparison values and then
the normalized position digits. Advice and auxiliary claims have their own reductions.

## Main definitions

* `SparseOpenings` records the draws and terminal values of the sparse members.
* `SparseOpenings.NativeHolds` specifies the pending native equalities on the records.
* `ArithmeticWitness.endpoints` appends the sparse endpoints to the exponent leaves.
* `ArithmeticWitness.ListsEndpoints` checks the exact endpoint list of the bridge.

## Main results

`EndpointRegistrationIff` identifies the claims consumed by coverage.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.Bridge

open Interactive Verifier.Transcript Records

/-- The end of the sparse Sum-check for one block. Only fields for members present
in the catalogue are read. As in `comparisonMember`, the eighth comparison value is
unused for unsigned division.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::EndpointValues` -/
structure BlockOpenings (block : Block) where
  /-- The bit, position and record coordinates of the comparison. -/
  comparisonPoint : Fin (12 + block.logCapacity) → F128
  /-- The two keys, the right key at the position, the two position digits and the flags. -/
  comparisonValues : Fin 8 → F128
  /-- The bit, position and record coordinates of the decoder. -/
  decoderPoint : Fin (decoderBitVariables block.opcode + 6 + block.logCapacity) → F128
  /-- The advice bit and the two position digits. -/
  decoderValues : Fin 3 → F128

/-- The sparse prologue's draws and the endpoints left by the outer batch.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::register` -/
structure SparseOpenings (shape : SparseShape) where
  /-- The draws include the sign-extension points of every W block. -/
  draws : Fin shape.drawCount → F128
  /-- The terminal data indexed by block in the order of the arithmetic layout. -/
  block : (index : Fin shape.blocks.length) → BlockOpenings (shape.blocks.get index)

/-- A word or scalar claim after removing the public dummy records. The table gives
a scalar weight at bit zero, or the coefficients of the bits of a word.
`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs::word`,
`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs::scalar` -/
def sparseEndpoint (block : Block) (source : SourceId)
    (recordPoint : Fin block.logCapacity → F128) (table : Fin 64 → F128)
    (padded dummyValue : F128) : PrimitiveEndpoint where
  opcode := block.opcode
  source := source
  weight index bit :=
    if index < 2 ^ block.logCapacity then cubeWeight recordPoint index * table bit else 0
  value := padded + (1 + liveMass recordPoint block.records) * dummyValue

/-- The right comparison key is the divisor. For signed division each bit also
reads the sign, so its coefficient gains the mass of the truncated word table.
`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs::key` -/
def divisorWeights (opcode : MOpcode) (point : Fin 6 → F128) (bit : Fin 64) : F128 :=
  (if bit.val < opcode.width then cubeWeight point bit else 0) +
    if (comparisonOf opcode).target = .signedDivisor ∧ bit.val = opcode.width - 1 then
      ∑ index ∈ Finset.range opcode.width, cubeWeight point index
    else 0

/-- The native comparison claims in wire order. The left key is native only for
unsigned remainder, where it is the destination. All dummy keys, sign bits and
keys-differ flags vanish. The dummy zero-divisor flag is one.
`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs::register` -/
def comparisonEndpoints (block : Block) (opening : BlockOpenings block) :
    List PrimitiveEndpoint :=
  let bitPoint := subPoint opening.comparisonPoint 0 6
  let positionPoint := subPoint opening.comparisonPoint 6 6
  let recordPoint := subPoint opening.comparisonPoint 12 block.logCapacity
  let values := opening.comparisonValues
  let scalar := fun bit : Fin 64 => if bit = 0 then (1 : F128) else 0
  let left := if block.opcode.shape = .remu then
      [sparseEndpoint block .rdOut recordPoint (divisorWeights block.opcode bitPoint) (values 0) 0]
    else []
  let sign := if (comparisonOf block.opcode).target = .signedDivisor then
      [sparseEndpoint block .rs2 recordPoint
        (fun bit => if bit.val = block.opcode.width - 1 then 1 else 0) (values 7) 0]
    else []
  left ++
    [sparseEndpoint block .rs2 recordPoint (divisorWeights block.opcode bitPoint) (values 1) 0,
     sparseEndpoint block .rs2 recordPoint (divisorWeights block.opcode positionPoint) (values 2) 0,
     sparseEndpoint block .keysDiffer recordPoint scalar (values 5) 0,
     sparseEndpoint block .shouldBranch recordPoint scalar (values 6) 1] ++ sign

/-- Both digits read the one-hot position source. The dummy position is zero, and
the weight table is zero beyond the first eight word bits.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::PositionDigitEndpoint::normalize` -/
def positionEndpoints (block : Block) (position : Fin 6 → F128)
    (recordPoint : Fin block.logCapacity → F128) (values : Fin 2 → F128) :
    List PrimitiveEndpoint :=
  (List.finRange 2).map fun digit =>
    let point := subPoint position (3 * digit.val) 3
    sparseEndpoint block (.positionOneHot digit) recordPoint
      (fun bit => if bit.val < 8 then cubeWeight point bit else 0)
      (values digit) (cubeWeight point 0)

/-- The native sign-extension claim for a W opcode. The selected upper bits must
sum to the same weighted copies of bit 31. The dummy word is already sign-extended.
`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs::sign_extension` -/
def signEndpoints (shape : SparseShape) (draws : Fin shape.drawCount → F128)
    (index : ℕ) (block : Block) : List PrimitiveEndpoint :=
  match block.opcode.integerClass.signExtension with
  | none => []
  | some sign =>
    let start := shape.blockStart index + SparseShape.comparisonDraws block +
      shape.decoderDraws block
    let recordPoint := drawRange draws start block.logCapacity
    let bitPoint := drawRange draws (start + block.logCapacity) 6
    let table := fun bit : Fin 64 =>
      if bit.val = sign then
        ∑ upper ∈ (Finset.range 64).filter (sign < ·), cubeWeight bitPoint upper
      else if sign < bit.val then cubeWeight bitPoint bit else 0
    [sparseEndpoint block .rdOut recordPoint table 0 0]

namespace SparseOpenings

variable {shape : SparseShape} (reported : SparseOpenings shape)

/-- The position endpoints of the members present in a block, in member order. -/
def positions (index : Fin shape.blocks.length) : List PrimitiveEndpoint :=
  let block := shape.blocks.get index
  let opening := reported.block index
  let comparison := if SparseShape.hasComparison block.opcode then
      positionEndpoints block (subPoint opening.comparisonPoint 6 6)
        (subPoint opening.comparisonPoint 12 block.logCapacity)
        ![opening.comparisonValues 3, opening.comparisonValues 4]
    else []
  let width := decoderBitVariables block.opcode
  let decoder := if SparseShape.hasDecoder block.opcode then
      positionEndpoints block (subPoint opening.decoderPoint width 6)
        (subPoint opening.decoderPoint (width + 6) block.logCapacity)
        ![opening.decoderValues 1, opening.decoderValues 2]
    else []
  comparison ++ decoder

/-- Sign extensions precede the native outputs of the hosted members. Rust appends
the normalized positions only after all other native claims.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::register`,
`crates/binary-jolt-verifier/src/bitz/leaves.rs::NormalizedLeaves::append_sparse` -/
def endpoints : List PrimitiveEndpoint :=
  let indices := List.finRange shape.blocks.length
  (indices.flatMap fun index =>
    signEndpoints shape reported.draws index.val (shape.blocks.get index)) ++
    (indices.flatMap fun index =>
      let block := shape.blocks.get index
      if SparseShape.hasComparison block.opcode then
        comparisonEndpoints block (reported.block index)
      else []) ++ indices.flatMap reported.positions

/-- The sparse obligations sent to the bridge. The comparison and decoder endpoints
are independent of their input weights, so zero weights suffice to read the source
tables. Advice outputs and the unsigned member's unused sign are excluded. -/
def NativeHolds (sources : SparseSources shape) : Prop :=
  (∀ claim ∈ shape.signExtensionClaims sources reported.draws, claim = 0) ∧
    ∀ index : Fin shape.blocks.length,
      let block := shape.blocks.get index
      let opening := reported.block index
      let records := sources.records index
      (SparseShape.hasComparison block.opcode = true →
        let member := comparisonMember block.opcode block.logCapacity records 0 0 0 0 block.records
        ∀ entry : Fin 8, (entry = 0 → block.opcode.shape = .remu) →
          (entry = 7 → (comparisonOf block.opcode).target = .signedDivisor) →
          opening.comparisonValues entry = drawAt (member.endpoints opening.comparisonPoint) entry.val) ∧
      (SparseShape.hasDecoder block.opcode = true →
        let member := decoderMember block.opcode block.logCapacity records [] block.records
        ∀ entry : Fin 3, entry ≠ 0 →
          opening.decoderValues entry = member.endpoints opening.decoderPoint entry)

end SparseOpenings

namespace ArithmeticWitness

variable {O : OracleBundle} {view : BridgeView O} (witness : ArithmeticWitness view)

-- CHECK: crates/binary-jolt-verifier/src/bitz/leaves.rs::NormalizedLeaves::append_sparse
-- appends the sparse endpoints after binding the original weight.
/-- The bridge reads the normalized exponent leaves before any sparse endpoints.
`crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream` -/
def endpoints (stage : IntegerStage) (split : stage.Split) (reported : SparseOpenings witness.sparse) :
    List PrimitiveEndpoint :=
  nativeEndpoints stage split ++ reported.endpoints

-- CHECK: crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer
-- keeps the prepared sources. `registration_of_composition` constructs the registration.
/-- Registration uses the configured placement and every native endpoint in order.
The exponent split determines the live weights and values of the original leaves. -/
def ListsEndpoints (stage : IntegerStage) (split : stage.Split)
    (reported : SparseOpenings witness.sparse) : Prop :=
  witness.layout = stage.plan.layout ∧
    List.ofFn view.registration.endpoint = witness.endpoints stage split reported

end ArithmeticWitness

-- CHECK: crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer
-- uses the same front and commitment. `registered_front` attaches the ordered claims to that view.
/-- Registration uses the split, sparse geometry and commitment of the original front. -/
def FrontOn.Registered {O : OracleBundle} {view : BridgeView O} (context : FrontOn view)
    (split : context.front.stage.Split) (reported : SparseOpenings (context.witness split).sparse) :
    Prop :=
  (context.witness split).ListsEndpoints context.front.stage split reported

end BinaryJoltQed.Piop.Integer.Bridge
