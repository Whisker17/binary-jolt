import BinaryJoltQed.Ext.Keccak.Defs
import BinaryJoltQed.Ext.Bigint.Defs
import BinaryJoltQed.Piop.Straddle.Defs.Family

/-!
# The RAM port families

A *port family* is a table of records that read or write RAM through memory ports. The two
straddle families, the two Keccak partitions and the ten Xbigint classes are the port families.
Each family has a separate record table, a RAM event index and a list of ports.

## Main definitions

* `PortId`: the port families.
* `PortId.kind`, `PortId.slot`, `PortId.familyIndex`: the RAM event index `256 · kind + slot`.
* `PortId.all`: every family, in the order of the RAM port plan.
* `keccakFlavour`, `PortId.ofKeccak`: the flavours of a Keccak partition and the partition of a call.
* `bigintCall`, `bigintFlavour`, `PortId.ofBigint`: the ten Xbigint flavours as `Fin 10`.
* `PortId.ofStraddle`, `PortId.straddle?`: the straddle families of `Piop/Reduce/Ports`.
* `PortSpan`, `PortId.spans`: the ports of a family in the order `rs1`, `rs2`, `rd`.
-/

namespace BinaryJoltQed.Piop.Ports

open BinaryJoltQed.Ext

/-- **A RAM port family.** The verifier gives every family one entry of its RAM port plan.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamPortFamily` -/
inductive PortId
  /-- The straddling loads, family `StraddleLoad`. -/
  | straddleLoad
  /-- The straddling stores, family `StraddleStore`. -/
  | straddleStore
  /-- A Keccak partition. The short partition has `sponge = false` and holds `SHA3_256_64` and
  `KECCAK256_64`. The sponge partition has `sponge = true` and holds `KECCAKF` and `KECCAKF_XOR`.
  `crates/binary-jolt-arith/src/keccak.rs::KeccakPartition` -/
  | keccak (sponge : Bool)
  /-- An Xbigint class, named by its flavour index `2 · slot + op`. The operation `op` is 0 for
  `MULMOD` and 1 for `INVMOD`.
  `crates/binary-jolt-xbigint/src/lib.rs::BigintFlavour::index` -/
  | bigint (flavour : Fin 10)
  deriving DecidableEq, Repr

namespace PortId

/-- The family kind code of the catalogue: 2 for Keccak, 6 for Xbigint, 9 for `StraddleLoad` and
10 for `StraddleStore`.
`crates/binary-jolt-arith/src/family/catalogue.rs::FamilyKind` -/
def kind : PortId → ℕ
  | .straddleLoad => 9
  | .straddleStore => 10
  | .keccak _ => 2
  | .bigint _ => 6

/-- The slot of a family inside its kind. A Keccak partition has its partition index: 0 for
short and 1 for sponge. An Xbigint class has its flavour index, and a straddle family has 0.
`crates/binary-jolt-arith/src/keccak.rs::KeccakPartition::index` -/
def slot : PortId → ℕ
  | .straddleLoad => 0
  | .straddleStore => 0
  | .keccak sponge => if sponge then 1 else 0
  | .bigint flavour => flavour.val

/-- **The RAM event index** `256 · kind + slot` of a family. The RAM port plan lists the
occupied families by this index.
`crates/binary-jolt-verifier/src/bitz/bridge/ports.rs::PortProvider::family`,
`crates/binary-jolt-arith/src/straddle.rs::Family::ram_port_id` -/
def familyIndex (id : PortId) : ℕ :=
  256 * id.kind + id.slot

/-- Every family in the order of the RAM port plan: Keccak partitions, then Xbigint classes,
then the straddle families. `RamPortPlan::with_straddle` appends the straddle families last.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamPortPlan::with_straddle` -/
def all : List PortId :=
  [.keccak false, .keccak true] ++
    (List.finRange 10).map PortId.bigint ++
    [.straddleLoad, .straddleStore]

/-- The straddle family of `Piop/Reduce/Ports` that a family is, if it is one. This adapter is
Lean only. It maps onto the Lean contract `Piop.Straddle.Family`.
`crates/binary-jolt-arith/src/straddle.rs::Family` -/
def straddle? : PortId → Option Straddle.Family
  | .straddleLoad => some .load
  | .straddleStore => some .store
  | .keccak _ => none
  | .bigint _ => none

/-- The family of a straddle family of `Piop/Reduce/Ports`. This adapter is Lean only. It maps
from the Lean contract `Piop.Straddle.Family`.
`crates/binary-jolt-arith/src/straddle.rs::Family::ram_port_id` -/
def ofStraddle : Straddle.Family → PortId
  | .load => .straddleLoad
  | .store => .straddleStore

end PortId

/-! ## Keccak partitions -/

/-- The two flavours of a Keccak partition in flag order. Flavour 1 uses every port of the
partition.
`crates/binary-jolt-arith/src/keccak.rs::KeccakPartition::flavours` -/
def keccakFlavour (sponge : Bool) (flag : Fin 2) : Keccak.Call :=
  match sponge, flag with
  | false, 0 => .sha3_256_64
  | false, 1 => .keccak256_64
  | true, 0 => .keccakF
  | true, 1 => .keccakFXor

/-- Whether a Keccak call belongs to the sponge partition.
`crates/binary-jolt-arith/src/keccak.rs::KeccakPartition::of` -/
def keccakSponge : Keccak.Call → Bool
  | .keccakF => true
  | .keccakFXor => true
  | .sha3_256_64 => false
  | .keccak256_64 => false

/-- The flag of a Keccak call inside its partition: its index in the partition's flavours.
`crates/binary-jolt-arith/src/keccak.rs::KeccakPartition::flavours` -/
def keccakFlag : Keccak.Call → Fin 2
  | .keccakF => 0
  | .keccakFXor => 1
  | .sha3_256_64 => 0
  | .keccak256_64 => 1

/-- The partition of a Keccak call.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamPortPlan::family` -/
def PortId.ofKeccak (call : Keccak.Call) : PortId :=
  .keccak (keccakSponge call)

/-! ## Xbigint classes -/

/-- The modulus in slot `slot` of the moduli table.
`crates/binary-jolt-xbigint/src/lib.rs::MODULI` -/
def bigintModulus : Fin 5 → Bigint.Modulus
  | 0 => .secp256k1Base
  | 1 => .secp256k1Scalar
  | 2 => .p256Base
  | 3 => .p256Scalar
  | 4 => .bn254Base

/-- The slot of a modulus in the moduli table.
`crates/binary-jolt-xbigint/src/lib.rs::MODULI` -/
def bigintSlot : Bigint.Modulus → Fin 5
  | .secp256k1Base => 0
  | .secp256k1Scalar => 1
  | .p256Base => 2
  | .p256Scalar => 3
  | .bn254Base => 4

/-- The Xbigint call of a flavour index: modulus slot `flavour / 2`, and `INVMOD` when the index
is odd.
`crates/binary-jolt-xbigint/src/lib.rs::BigintFlavour::from_index` -/
def bigintCall (flavour : Fin 10) : Bigint.Call :=
  let modulus := bigintModulus ⟨flavour.val / 2, by omega⟩
  if flavour.val % 2 = 0 then .mulmod modulus else .invmod modulus

/-- The flavour index `2 · slot + op` of an Xbigint call.
`crates/binary-jolt-xbigint/src/lib.rs::BigintFlavour::index` -/
def bigintFlavour : Bigint.Call → Fin 10
  | .mulmod modulus => ⟨2 * (bigintSlot modulus).val, by omega⟩
  | .invmod modulus => ⟨2 * (bigintSlot modulus).val + 1, by omega⟩

/-- The class of an Xbigint call. Each flavour forms a class of one flavour.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamPortPlan::family` -/
def PortId.ofBigint (call : Bigint.Call) : PortId :=
  .bigint (bigintFlavour call)

/-! ## Ports of a family -/

/-- The size and direction of one port, without its base register. A straddle port has no base
register because its address is `rs1 + imm`.
`crates/binary-jolt-isa/src/ports.rs::CallPort`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/direction.rs::PortLowering` -/
structure PortSpan where
  /-- The number of words. -/
  words : ℕ
  /-- Whether the record reads the words, writes them, or does both. -/
  direction : Direction
  deriving DecidableEq, Repr

/-- The span of a port of an Xkeccak or Xbigint instruction.
`crates/binary-jolt-isa/src/ports.rs::CallPort` -/
def _root_.BinaryJoltQed.Ext.Port.span (port : Port) : PortSpan :=
  ⟨port.words, port.direction⟩

/-- **The ports of a family** in the order `rs1`, `rs2`, `rd`. A Keccak partition has the ports
of its flavour 1, which uses all of them. A straddle load reads two words and a straddle store
reads and writes two words.
`crates/binary-jolt-arith/src/keccak.rs::KeccakPartition::ports`,
`crates/binary-jolt-isa/src/ports.rs::PortCall::ports`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/direction/straddle.rs::FamilyLowering::straddle` -/
def PortId.spans : PortId → List PortSpan
  | .straddleLoad => [⟨2, .read⟩]
  | .straddleStore => [⟨2, .readWrite⟩]
  | .keccak sponge => (keccakFlavour sponge 1).ports.map Port.span
  | .bigint flavour => (bigintCall flavour).ports.map Port.span

end BinaryJoltQed.Piop.Ports
