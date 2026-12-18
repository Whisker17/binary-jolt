import BinaryJoltQed.Verifier.ProofHeader
import BinaryJoltQed.Verifier.Stages.Configured

/-!
# Record checks hosted by the program-table batch

The program-table Sum-check also checks records for groups of extension instructions called
*families*. Keccak calls use separate tables for short and sponge inputs. Xgf128 and Zbc
check binary-field and carry-less multiplication, respectively. Families that access RAM
through ports also send the final evaluations of their memory-access checks, called *port
exits*. The header's exponents and Xbigint class counts determine which record checks and port
exits the prover sends.

## Main definitions

* `HostedRecords.KeccakRecord`: the record check of one occupied Keccak partition.
* `HostedRecords.BinaryRecords`: the binary-field family outputs.
* `HostedRecords.PortExits`: the port families' exit values.
* `HostedRecords.ExtendedProgramTableBatch`: the program-table batch off the base path.

## Main results

This module states no theorems.
-/

namespace BinaryJoltQed.Verifier.Stages.Memory.HostedRecords

open Bytecode Transcript

/-- The record check of one occupied Keccak partition, which may cover many Keccak calls: the
claimed record address, sent after the verifier's record draws, and the record outputs. The
record draws take no proof-of-work nonce, because each of their challenge groups enters a
distinct relation linearly and Rust prices such a phase at zero bits.
`crates/binary-jolt-verifier/src/stages/link/keccak_port/link.rs::KeccakPortRecordProof`,
`crates/binary-jolt-verifier/src/stages/link/keccak_port/link.rs::KeccakPortShape::record_phase` -/
structure KeccakRecord where
  /-- The claimed address evaluation for this partition, sent after the verifier draws the
  record challenges.
  `crates/binary-jolt-verifier/src/stages/link/keccak_port/link.rs::KeccakPortRecordProof` -/
  address : F128
  /-- The two flags followed by the evaluations for the cycle pointer. Placement determines the
  list length, which the decoder must check.
  `crates/binary-jolt-verifier/src/stages/link/keccak_port/link.rs::KeccakPortShape::link_outputs` -/
  outputs : List F128

/-- The joint record check for the `familyCount` occupied binary-field families.
`crates/binary-jolt-verifier/src/stages/link/binary.rs::BinaryProof` at `9780f8d31a` -/
structure BinaryRecords (familyCount : Nat) where
  /-- The evaluations for each family in catalogue order. Placement determines the
  length of each list, which the decoder must check.
  `crates/binary-jolt-verifier/src/stages/link/binary.rs::PreparedRecords::read_outputs` at `9780f8d31a` -/
  outputs : Vector (List F128) familyCount

/-- The final evaluations for the families that access RAM through ports, with the optional
proof-of-work nonce for their joint challenge phase.
`crates/binary-jolt-verifier/src/proof/ports.rs::PortBatchProof` -/
structure PortExits where
  /-- The single port challenge phase requires a nonce only at positive difficulty.
  `crates/binary-jolt-verifier/src/grinding.rs::PhaseTable::insert_memory_ingress` -/
  drawNonce : Option UInt64
  /-- The evaluations at the end of the memory-access checks, grouped by family in key order.
  `crates/binary-jolt-verifier/src/proof/ports.rs::PortBatchProof` -/
  exitValues : List (List F128)

/-- The program-table batch outside the base path. The enabled instructions in `configuration`
determine which exponents and class counts the header supplies. For a trace of
$2^{\mathrm{logT}}$ cycles, `exponents` and `counts` identify the occupied families, as in
Lean's epoch-4 header. Epoch 5 changes this. See docs/trust.md. In epoch 5,
the declared capacities, not the live counts, decide occupancy. A reserved Xbigint class can
therefore require port checks when its live count is zero.
The separate fields hold the Keccak, binary-field and port messages. The decoder must still
check the widths of their output lists and the order of messages within this batch.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
structure ExtendedProgramTableBatch (configuration : Configuration) {logT : Nat}
    (exponents : FamilyExponents configuration) (counts : ClassCounts configuration logT) where
  /-- One address and output group per occupied Keccak partition, short before sponge.
  `crates/binary-jolt-verifier/src/stages/link/keccak/framework.rs::KeccakChain::draw_records`
  reads each address, and
  `crates/binary-jolt-verifier/src/stages/link/keccak/framework.rs::KeccakChain::read_records`
  later reads the output groups. -/
  keccakRecords : When exponents.keccakOccupied
    (Vector KeccakRecord
      ((exponents.keccakShort.satisfies (· != 0)).toNat +
       (exponents.keccakSponge.satisfies (· != 0)).toNat))
  /-- One output group per occupied binary-field family, Xgf128 before Zbc.
  `crates/binary-jolt-verifier/src/stages/link/binary.rs::PreparedRecords::read_outputs` at `9780f8d31a` -/
  binaryRecords : When exponents.binaryOccupied
    (BinaryRecords
      ((exponents.gfMultiply.satisfies (· != 0)).toNat +
       (exponents.carrylessMultiply.satisfies (· != 0)).toNat))
  /-- The final evaluations for families that read or write RAM through ports.
  They are sent if a Keccak partition, an Xbigint class or a straddling load or
  store has records.
  `crates/binary-jolt-verifier/src/statement/ports.rs::FamilyDescriptor::key_port_plan` -/
  portExits : When (exponents.keccakOccupied || counts.bigintLive ||
    exponents.straddleLoad.satisfies (· != 0) ||
    exponents.straddleStore.satisfies (· != 0)) PortExits
  /-- The remaining rounds, nonces and transmitted values, including any M coverage outputs
  and Xbigint record indicators.
  `crates/binary-jolt-verifier/src/proof.rs::BatchProof` -/
  batch : ExtendedBatchPlaceholder

end BinaryJoltQed.Verifier.Stages.Memory.HostedRecords
