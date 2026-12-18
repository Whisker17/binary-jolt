import BinaryJoltQed.Bytecode.Table.Configuration
import BinaryJoltQed.Verifier.ProofForm

/-!
# The family sizes in the proof header

An *instruction family* is a group of extension instructions that the proof checks together in
one table of records. The proof header tells the verifier how many records each family that the
configuration (`Bytecode.Configuration`) enables has, before the trace commitment, because those
sizes fix where the records sit in the committed trace table and which messages the proof
contains. Rust's catalogue lists the families in a fixed order: multiplication in
$\mathbb{F}_{2^{128}}$ (Xgf128), the Keccak permutation (Xkeccak, with two partitions), integer
multiplication and division (M), carry-less multiplication (Zbc), wide-integer arithmetic
(Xbigint), and the loads and stores that cross an eight-byte word (Zicclsm, two families).

The epoch-4 header that Lean models gives the sizes in two forms. Most families send one
*exponent* byte each: zero for an absent family, and $1 + e$ for a family of $2^e$ record slots.
The M and Xbigint families instead send one record count per instruction class, because their
records are checked over a prime field by class. The epoch-4 proof type stored one exponent per
family slot, with a fixed zero at each class-counted slot that was not on the wire. Epoch 5 changes
this. See docs/trust.md. The epoch-5 header sends a canonical record block
instead. In it each present record type declares a capacity, and each integer type also declares
a live count (`crates/binary-jolt-verifier/src/format.rs::RecordBlock::read_checked`). Rust derives
an internal exponent vector from those entries and never reads exponent bytes from the stream
(`crates/binary-jolt-verifier/src/proof/execution_header.rs::RegisteredHeaderLayout::read_exponents`).

## Main definitions

* `FamilyExponents`: the exponent bytes that the epoch-4 header transmits for a configuration,
  with `FamilyExponents.expanded`, the vector with one entry per family slot, and the occupancy
  tests `FamilyExponents.keccakOccupied` and `FamilyExponents.binaryOccupied`.
* `familySlotCount`: the length of that vector.
* `mClassCount`, `bigintClassCount`, `ClassCounts`: the class record counts, with
  `ClassCounts.integerLive` and `ClassCounts.bigintLive`.

## Main results

This module states no theorems.
-/

namespace BinaryJoltQed.Verifier

open Bytecode

/-- The exponent bytes that the epoch-4 proof header sends for the families that
`configuration` enables and that are not counted by class, in catalogue order. A byte of zero
means that the family has no records; a byte $1 + e$ means $2^e$ record slots. The type checks no
value; the verifier checks each exponent against the admitted registration row and the trace
budget. Epoch 5 changes this. See docs/trust.md. The epoch-5 header sends
canonical record entries, and Rust derives an internal exponent vector from their flags without
reading these bytes from the stream
(`crates/binary-jolt-verifier/src/proof/execution_header.rs::RegisteredHeaderLayout::read_exponents`).
`crates/binary-jolt-arith/src/family/catalogue.rs::FAMILIES` -/
structure FamilyExponents (configuration : Configuration) where
  /-- The exponent of multiplication in $\mathbb{F}_{2^{128}}$, sent when the configuration has
  Xgf128. -/
  gfMultiply : When configuration.xgf128 UInt8
  /-- The exponent of the Keccak family's partition for short inputs, sent when the
  configuration has Xkeccak. -/
  keccakShort : When configuration.xkeccak UInt8
  /-- The exponent of the Keccak family's partition for sponge inputs, sent when the
  configuration has Xkeccak. -/
  keccakSponge : When configuration.xkeccak UInt8
  /-- The exponent of carry-less multiplication, sent when the configuration has Zbc. -/
  carrylessMultiply : When configuration.zbc UInt8
  /-- The exponent of the loads that cross an eight-byte word, sent when the configuration has
  Zicclsm. -/
  straddleLoad : When configuration.zicclsm UInt8
  /-- The exponent of the stores that cross an eight-byte word, sent when the configuration has
  Zicclsm. -/
  straddleStore : When configuration.zicclsm UInt8

/-- The number of family slots of `configuration`: one per family that it enables, two for the
Keccak family. This is the length of Rust's exponent vector, which includes the M and Xbigint
slots that the header does not send. No configuration enables the read-modify-write or trap
families, which have no extension.
`crates/binary-jolt-arith/src/configuration.rs::Configuration::family_slots`,
`crates/binary-jolt-arith/src/family/catalogue.rs::FamilyKind::exponent_slots` -/
def familySlotCount (configuration : Configuration) : Nat :=
  configuration.xgf128.toNat + 2 * configuration.xkeccak.toNat + configuration.m.toNat +
    configuration.zbc.toNat + configuration.xbigint.toNat + 2 * configuration.zicclsm.toNat

namespace FamilyExponents

variable {configuration : Configuration}

/-- Rust's exponent vector: one byte per family slot in catalogue order, with a fixed zero at the
M and Xbigint slots, which the header does not send. Its length is
`familySlotCount configuration`. `crates/binary-jolt-verifier/src/proof/execution_header/stream.rs::Header::exponents`,
`crates/binary-jolt-verifier/src/proof/execution_header.rs::RegisteredHeaderLayout::read_exponents` -/
def expanded (exponents : FamilyExponents configuration) : List UInt8 :=
  exponents.gfMultiply.toOption.toList ++ exponents.keccakShort.toOption.toList ++
    exponents.keccakSponge.toOption.toList ++ (if configuration.m then [0] else []) ++
    exponents.carrylessMultiply.toOption.toList ++
    (if configuration.xbigint then [0] else []) ++ exponents.straddleLoad.toOption.toList ++
    exponents.straddleStore.toOption.toList

/-- Whether the Keccak family has records in some partition: in Lean's epoch-4 header, the
configuration has Xkeccak and one of its two exponents is nonzero. With both exponents zero the
family has no tables, and the proof sends no Keccak messages. Epoch 5 changes this. See docs/trust.md.
In epoch 5, Rust derives each exponent from the declared capacity
(`crates/binary-jolt-verifier/src/statement/records.rs::Flags::exponent`). A partition with a
positive capacity and no live record is therefore occupied.
`crates/binary-jolt-verifier/src/stages/link/binary/descriptor/retained.rs::RetainedShape::present`,
`crates/binary-jolt-verifier/src/stages/link/keccak/stream.rs::verify_reduction_stream` -/
def keccakOccupied (exponents : FamilyExponents configuration) : Bool :=
  exponents.keccakShort.satisfies (· != 0) || exponents.keccakSponge.satisfies (· != 0)

/-- Whether a binary-field family (multiplication in $\mathbb{F}_{2^{128}}$ or carry-less
multiplication) has records: in Lean's epoch-4 header, the proof sends the family's exponent, and
it is nonzero. The proof then sends the joint record check of these families. Epoch 5 changes this.
See docs/trust.md. The epoch-5 header sends a capacity for each record type,
and `crates/binary-jolt-verifier/src/proof/execution_header.rs::RegisteredHeaderLayout::read_exponents`
derives the internal exponent vector from the record flags.
`crates/binary-jolt-verifier/src/stages/link/binary/descriptor/retained.rs::RetainedShape::present`
consumes those derived exponents, and
`crates/binary-jolt-verifier/src/stages/link/binary.rs::shapes` builds the record shapes of these
families. -/
def binaryOccupied (exponents : FamilyExponents configuration) : Bool :=
  exponents.gfMultiply.satisfies (· != 0) || exponents.carrylessMultiply.satisfies (· != 0)

end FamilyExponents

/-- The number of instruction classes of the M extension, one per RV64M opcode.
`crates/binary-jolt-arith/src/integer/rv64m.rs::MOpcode` -/
def mClassCount : Nat := 13

/-- The number of instruction classes of the Xbigint extension: a modular multiplication and a
modular inversion for each of the five supported prime moduli.
`crates/binary-jolt-xbigint/src/lib.rs::BigintFlavour` -/
def bigintClassCount : Nat := 10

/-- The record count of each instruction class of the M and Xbigint extensions, as Lean's epoch-4
header sends them for a trace of $2^{\mathrm{logT}}$ cycles: one count per class, in class order,
for each of the two extensions that the configuration enables. The epoch-4 wire sends only the
nonzero counts, each as a 32-bit word after its class identifier. Every record is one cycle, which
bounds the counts of both extensions together by the number of cycles. The verifier also checks
them against the admitted registration row. In this model the counts fix where the records sit in
the committed trace table and the shape of the integer-arithmetic argument. Epoch 5 changes this. See docs/trust.md.
The epoch-5 header sends one record entry with a positive capacity for each present record type.
Each M and Xbigint class entry also carries its live count, which may be zero
(`crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordEntries`). Rust charges the
capacities against the $2^{\mathrm{logT}}$ cycles, places the records by capacity
(`crates/binary-jolt-verifier/src/proof/execution_header/stream.rs::NativeExecutionHeader::admit_stream`)
and binds the live counts separately
(`crates/binary-jolt-verifier/src/proof/execution_header/stream.rs::NativeExecutionHeader::bind_counts`).
`crates/binary-jolt-verifier/src/proof/execution_header.rs::RegisteredHeaderLayout::read`,
`crates/binary-jolt-verifier/src/proof/class_header.rs::ClassFamily`,
`crates/binary-jolt-verifier/src/bitz/bigint.rs::BigintHeader` -/
structure ClassCounts (configuration : Configuration) (logT : Nat) where
  /-- The record counts of the M classes, sent when the configuration has M. -/
  integer : When configuration.m (Vector UInt32 mClassCount)
  /-- The record counts of the Xbigint classes, sent when the configuration has Xbigint. -/
  bigint : When configuration.xbigint (Vector UInt32 bigintClassCount)
  /-- All counts together are at most the $2^{\mathrm{logT}}$ cycles of the trace, the budget
  that Rust's header reader enforces. -/
  withinTrace :
    (integer.toOption.map fun counts => (counts.toList.map UInt32.toNat).sum).getD 0 +
      (bigint.toOption.map fun counts => (counts.toList.map UInt32.toNat).sum).getD 0 ≤
      2 ^ logT

namespace ClassCounts

variable {configuration : Configuration} {logT : Nat}

/-- Whether some M class has records. With M enabled and no records, the verifier checks
empty coverage without a membership draw or an M contribution at the cycle point.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register`,
`crates/binary-jolt-verifier/src/statement/registration.rs::CheckedInputs::of_integer_header_with_registration`.
Epoch 5 changes this. See docs/trust.md. In epoch 5 the rule depends on reserved M ranks,
not on live records. The verifier registers coverage and draws the membership point whenever the
placement reserves M ranks, even when no M record is live
(`crates/binary-jolt-verifier/src/statement/integer.rs::FamilyDescriptor::has_integer_records`). -/
def integerLive (counts : ClassCounts configuration logT) : Bool :=
  counts.integer.satisfies fun classCounts => classCounts.toList.any (· != 0)

/-- Whether some Xbigint class has records, in which case the proof closes the wide-integer
records against the cycle point. Epoch 5 changes this. See docs/trust.md. In epoch 5 the
verifier closes the Xbigint records whenever the placement reserves an Xbigint class, even when
no call is live
(`crates/binary-jolt-verifier/src/statement.rs::FamilyDescriptor::has_bigint_records`,
`crates/binary-jolt-verifier/src/statement/bigint.rs::FamilyDescriptor::has_bigint_classes`). -/
def bigintLive (counts : ClassCounts configuration logT) : Bool :=
  counts.bigint.satisfies fun classCounts => classCounts.toList.any (· != 0)

end ClassCounts

end BinaryJoltQed.Verifier
