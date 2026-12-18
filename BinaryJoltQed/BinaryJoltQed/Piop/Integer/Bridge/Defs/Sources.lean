import BinaryJoltQed.Piop.Integer.Records.Defs.Layout
import BinaryJoltQed.Verifier.Transcript.Encode

/-!
# The sources and placement of integer endpoints

An endpoint names its source and gives its weights in the local numbering of one opcode.
The placement maps those weights to the live slots of the common record table. The verifier
adds two sources for membership and orders all distinct sources by their wire codes.

## Main definitions

* `SourceId`, `PrimitiveEndpoint`, `SourceOrder` describe the endpoints in registration order.
* `RecordPlacement` gives the tile and local index of each live slot.
* `Registration.endpointWeight` and `Registration.recordCode` use that same placement.

## Main results

The consequences for membership and the gather are in `Bridge.Statements`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.Bridge

open Verifier.Transcript Records

/-- A 64-bit word has six word-bit coordinates.
`crates/binary-jolt-verifier/src/bitz/bridge/weights.rs::WORD_BITS` -/
abbrev wordBits : ℕ := 6

/-- The sources that the cycle router can open, either directly or through column reads.
The memory-call sources need separate family claims and cannot occur on an M endpoint.
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::SourceId::native_claim` -/
inductive SourceId where
  | rs1 | rs2 | rdPre | branch | rdOut | shouldBranch | jalrLowBit | keysDiffer
  | position (chunk : Fin 2)
  | advice | imm
  | positionOneHot (chunk : Fin 2)
  | ramPre | ramPost
  deriving DecidableEq

/-- The source code determines the order of gathers, independently of endpoint order.
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::SourceId::code` -/
def SourceId.code : SourceId → ℕ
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
  | .imm => 11
  | .positionOneHot chunk => 12 + chunk.val
  | .ramPre => 14
  | .ramPost => 15

/-- A claim left by the integer argument before the verifier maps it onto the live tiles.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::PrimitiveEndpoint` -/
structure PrimitiveEndpoint where
  /-- The opcode whose local records the claim uses. -/
  opcode : MOpcode
  /-- The native source named by the claim. -/
  source : SourceId
  /-- The coefficient of a bit of a class-local record, after summing the weight tensors. -/
  weight : ℕ → Fin (2 ^ wordBits) → F128
  /-- The claimed value after subtracting the public padding contribution. -/
  value : F128

/-- The class-local endpoints together with the sorted, duplicate-free enumeration of their
sources and the two membership sources. The index equations and exhaustiveness determine
this enumeration uniquely, including when several endpoints name the same source.
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::SourceComposition` -/
structure SourceOrder (sourceCount : ℕ) where
  /-- The number of endpoints, excluding membership. -/
  endpointCount : ℕ
  /-- The endpoints in the order left by the integer argument. -/
  endpoint : Fin endpointCount → PrimitiveEndpoint
  /-- The source at each position in the gather list. -/
  source : Fin sourceCount → SourceId
  /-- Codes increase strictly in the gather list. -/
  sorted : StrictMono fun index => (source index).code
  /-- The gather index of each endpoint. -/
  endpointSource : Fin endpointCount → Fin sourceCount
  /-- Each index names the endpoint's own source. -/
  endpoint_eq : ∀ index, source (endpointSource index) = (endpoint index).source
  /-- The gather index of the advice selector. -/
  adviceSource : Fin sourceCount
  /-- The index names the advice selector. -/
  advice_eq : source adviceSource = .advice
  /-- The gather index of the immediate word. -/
  immSource : Fin sourceCount
  /-- The index names the immediate word. -/
  imm_eq : source immSource = .imm
  /-- No source without a claim enters the batch. -/
  sources_registered : ∀ index,
    (∃ endpointIndex, endpointSource endpointIndex = index) ∨
      index = adviceSource ∨ index = immSource

-- CHECK: crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::log_records
-- uses the allocated advice ranks. RecordPlacement::with_live_counts changes only the tiles
-- and counts, so crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register
-- keeps the same number of record coordinates.
/-- The live tiles of the pointer table. They cover the live prefix without gaps, even if the
integer equations use separate padded blocks for the different opcodes.
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement` -/
structure RecordPlacement (logRecords : ℕ) where
  /-- The record count of each opcode. -/
  counts : MOpcode → ℕ
  /-- The tiles, with a global offset and a class-local start for each. -/
  tiles : List SharedTile
  /-- The tiles are aligned, disjoint and cover each opcode's local records exactly once. -/
  admitted : TilesAdmitted counts logRecords tiles
  /-- The number of advice and pointer ranks reserved before binding the live counts. -/
  ranks : ℕ
  /-- The live tiles fit in the allocated ranks. -/
  live_le : (MOpcode.all.map counts).sum ≤ ranks
  /-- The pointer table rounds the reserved ranks up to a power of two. -/
  height : logRecords = Nat.clog 2 ranks
  /-- Exactly the live prefix lies in tiles. -/
  packed : ∀ slot : ℕ, slot < (MOpcode.all.map counts).sum ↔
    ∃ tile ∈ tiles, tile.offset ≤ slot ∧ slot < tile.offset + 2 ^ tile.logSize

/-- The opcode and local index at a global record slot, absent in the padding. -/
def RecordPlacement.recordAt {logRecords : ℕ} (placement : RecordPlacement logRecords)
    (slot : Fin (2 ^ logRecords)) : Option (MOpcode × ℕ) :=
  (placement.tiles.find? fun tile =>
    decide (tile.offset ≤ slot.val ∧ slot.val < tile.offset + 2 ^ tile.logSize)).map
    fun tile => (tile.opcode, tile.localStart + (slot.val - tile.offset))

/-- The public data for coverage registration. The membership codes and endpoint weights both
come from the same tiles.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
structure Registration (logRecords sourceCount : ℕ) extends SourceOrder sourceCount where
  /-- The common placement for all endpoints. -/
  placement : RecordPlacement logRecords

variable {logRecords sourceCount : ℕ}

/-- The endpoint weight on a global slot. Only tiles of the endpoint's opcode contribute,
and the weight uses the slot's index within that opcode.
`crates/binary-jolt-verifier/src/bitz/bridge/weights.rs::Omega::on_tiles` -/
def Registration.endpointWeight (registration : Registration logRecords sourceCount)
    (index : Fin registration.endpointCount) (slot : Fin (2 ^ logRecords))
    (bit : Fin (2 ^ wordBits)) : F128 :=
  let endpoint := registration.endpoint index
  match registration.placement.recordAt slot with
  | some (opcode, localIndex) => if opcode = endpoint.opcode then endpoint.weight localIndex bit else 0
  | none => 0

/-- The immediate of the live slot's opcode. Padding has zero weight in membership.
`crates/binary-jolt-arith/src/bytecode/mode.rs::Mode::code`,
`crates/binary-jolt-verifier/src/bitz/bridge/classes.rs::membership_at` -/
def Registration.recordCode (registration : Registration logRecords sourceCount)
    (slot : Fin (2 ^ logRecords)) : ℕ :=
  match registration.placement.recordAt slot with
  | some (opcode, _) => (MOpcode.index opcode).val
  | none => 0

/-- The values passed to coverage in the order of the actual endpoints. -/
def Registration.endpointValues (registration : Registration logRecords sourceCount) :
    Fin registration.endpointCount → F128 :=
  fun index => (registration.endpoint index).value

end BinaryJoltQed.Piop.Integer.Bridge
