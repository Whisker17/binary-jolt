import BinaryJoltQed.Spec.Full.Defs.Registration.Epoch1

/-!
# Epoch-5 and epoch-1 record headers

An epoch-5 proof declares an exact capacity for each present record type and a record count for
each M or Xbigint class. Epoch 1 extends counts to every public class. A present class with zero
live records still reserves capacity. Both headers charge one cycle per reserved slot and check
the integer budget on these capacities.

## Main definitions

* `RecordEntry`, `RecordEntries`: the declared record types, capacities and record counts.
* `RecordEntries.encode`: the record block of the header.
* `Header`: the registered execution header of proof kinds 2 to 4.
* `capacityCharge`: the cycles that the declared capacities reserve.
* `xbigintRecordBudget`: the joint M and Xbigint budget shared by both headers.
* `sizeByte`, `KeccakNative`, `keccakNative`: the exponents derived from the capacities.
* `Registration.capacitiesAdmitted`: `RegistrationDescriptor::check_capacities`.
* `ladderK`: the prover's default rounding of a record count to a capacity.
* `Epoch1.RecordEntries`, `Epoch1.familyCapacity`, `Epoch1.familyLive`,
  `Epoch1.Registration.capacitiesAdmitted`: the epoch-1 header, whose public classes all carry
  counts.
-/

namespace BinaryJoltQed.Full

open Bytecode

/-! ### Record entries -/

/-- One present record type of the header. An integer type carries its record count.
`crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordEntry` -/
structure RecordEntry where
  /-- The record type. -/
  type : RecordType
  /-- The exact number of reserved record slots. -/
  capacity : ℕ
  /-- The record count of an M or Xbigint class, `none` for every other type. -/
  count : Option ℕ
  deriving DecidableEq, Repr

/-- The checks of `RecordEntry::new` and the 32-bit wire fields. Only integer types carry a
count. The capacity is positive and below $2^{32}$, and the count is at most the capacity.
`crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordEntry::new`,
`crates/binary-jolt-arith/src/family/capacity.rs::check_capacity` -/
def RecordEntry.valid (entry : RecordEntry) : Bool :=
  entry.type.isInteger == entry.count.isSome &&
    0 < entry.capacity &&
    entry.capacity < 2 ^ 32 &&
    entry.count.getD 0 ≤ entry.capacity

/-- The declared record types in strictly increasing ID order.
`crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordEntries` -/
abbrev RecordEntries := List RecordEntry

/-- The IDs strictly increase along the list. -/
def strictlyIncreasing : List ℕ → Bool
  | [] => true
  | [_] => true
  | first :: second :: rest => first < second && strictlyIncreasing (second :: rest)

/-- Every entry is valid, and the IDs strictly increase.
`crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordEntries::new` -/
def RecordEntries.valid (entries : RecordEntries) : Bool :=
  entries.all RecordEntry.valid && strictlyIncreasing (entries.map (·.type.id))

/-- The entry of a record type, `none` when the type is absent.
`crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordEntries::get` -/
def RecordEntries.get (entries : RecordEntries) (type : RecordType) : Option RecordEntry :=
  entries.find? (·.type == type)

/-- The capacity of a record type, zero when it is absent. -/
def RecordEntries.capacityOf (entries : RecordEntries) (type : RecordType) : ℕ :=
  ((entries.get type).map (·.capacity)).getD 0

/-- The record count of an integer type, zero when it is absent. -/
def RecordEntries.liveCount (entries : RecordEntries) (type : RecordType) : ℕ :=
  ((entries.get type).bind (·.count)).getD 0

/-- Every entry has a family that the configuration selects. The header reader rejects any other
entry. `crates/binary-jolt-verifier/src/proof/execution_header.rs::RegisteredHeaderLayout::read` -/
def RecordEntries.enabled (entries : RecordEntries) (cfg : Configuration) : Bool :=
  entries.all fun entry => entry.type.family.enabled cfg

/-- The little-endian bytes of a 32-bit word. -/
def le32 (word : ℕ) : List UInt8 :=
  (List.range 4).map fun index => UInt8.ofNat (word / 2 ^ (8 * index))

/-- The record block: the entry count, then per entry its ID, its 32-bit capacity and, for an
integer type, its 32-bit record count. Its length is `1 + 5p + 9k` for `p` other types and `k`
integer types. `crates/binary-jolt-verifier/src/format.rs::RecordBlock::write` -/
def RecordEntries.encode (entries : RecordEntries) : List UInt8 :=
  UInt8.ofNat entries.length ::
    entries.flatMap fun entry =>
      UInt8.ofNat entry.type.id :: le32 entry.capacity ++ (entry.count.map le32).getD []

/-- The transcript words of the entries: their number, then per entry `id + 256 · capacity` and,
for an integer type, the record count.
`crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordEntries::statement_words` -/
def RecordEntries.statementWords (entries : RecordEntries) : List ℕ :=
  entries.length ::
    entries.flatMap fun entry =>
      (entry.type.id + 2 ^ 8 * entry.capacity) :: (entry.count.map ([·])).getD []

/-! ### The header -/

/-- The registered execution header of proof kinds 2 to 4 after the trace exponent: the RAM
exponent, the record entries and the final PC. The trace exponent `logT` indexes the header.
`crates/binary-jolt-verifier/src/proof/execution_header.rs::RegisteredHeaderLayout::read` -/
structure Header (logT : ℕ) where
  /-- The RAM word-address exponent `log_K_ram`. -/
  logKRam : UInt8
  /-- The record entries. -/
  records : RecordEntries
  /-- The program counter that the prover claims after the last cycle. -/
  finalPc : UInt64

/-- The cycles that the declared capacities reserve: one per record slot, including each Keccak
call. `crates/binary-jolt-arith/src/family/capacity.rs::capacity_charge` -/
def capacityCharge (entries : RecordEntries) : ℕ :=
  (entries.map (·.capacity)).sum

/-- The slots reserved for all M opcodes, including slots without a live record.
`crates/binary-jolt-verifier/src/admission/descriptor/capacity.rs::RegistrationDescriptor::check_capacities` -/
def mCapacity (entries : RecordEntries) : ℕ :=
  ((List.finRange 13).map fun i => entries.capacityOf (.m i)).sum

/-- `u32::count_ones`: the number of set bits. -/
def popcount (n : ℕ) : ℕ :=
  ((List.range (bitWidth n)).filter n.testBit).length

/-- `tile_charge(capacity)`: the most set bits of a record count up to the capacity.
`crates/binary-jolt-arith/src/family/capacity.rs::tile_charge` -/
def tileCharge (capacity : ℕ) : ℕ :=
  max (popcount capacity) (if capacity = 0 then 0 else Nat.log2 capacity)

/-- The summed declared M capacities: $\sum_c \mathrm{cap}_c$.
`crates/binary-jolt-verifier/src/admission/descriptor/versions.rs::IntegerRecordBudget` -/
def mRecordCount (entries : RecordEntries) : ℕ :=
  (entries.map fun entry =>
    match entry.type with
    | .m _ => entry.capacity
    | _ => 0).sum

/-- The summed declared Xbigint capacities: $\sum_f \mathrm{cap}_f$.
`crates/binary-jolt-verifier/src/admission/descriptor/versions.rs::IntegerRecordBudget` -/
def bigintRecordCount (entries : RecordEntries) : ℕ :=
  (entries.map fun entry =>
    match entry.type with
    | .bigint _ => entry.capacity
    | _ => 0).sum

/-- The BitZ logical bits of the declared M capacities.
`crates/binary-jolt-verifier/src/admission/descriptor/versions.rs::IntegerRecordBudget` -/
def mLogicalBits (entries : RecordEntries) : ℕ :=
  (entries.map fun entry =>
    match entry.type with
    | .m opcode => mOpcodeLogicalBits opcode * entry.capacity
    | _ => 0).sum

/-- The BitZ logical bits of the declared Xbigint capacities.
`crates/binary-jolt-verifier/src/admission/descriptor/versions.rs::IntegerRecordBudget` -/
def bigintLogicalBits (entries : RecordEntries) : ℕ :=
  (entries.map fun entry =>
    match entry.type with
    | .bigint flavour => bigintFlavourLogicalBits flavour * entry.capacity
    | _ => 0).sum

/-- The widened BitZ logical bits of the declared integer capacities:
$\sum_i 2^{\lceil \log_2 b_i \rceil} \cdot \mathrm{cap}_i$.
`crates/binary-jolt-verifier/src/admission/descriptor/versions.rs::IntegerRecordBudget` -/
def integerWideLogicalBits (entries : RecordEntries) : ℕ :=
  (entries.map fun entry =>
    match entry.type with
    | .m opcode => mOpcodeWideLogicalBits opcode * entry.capacity
    | .bigint flavour => bigintFlavourWideLogicalBits flavour * entry.capacity
    | _ => 0).sum

/-- The summed tile charge of the declared integer capacities:
$\sum_i \mathrm{tile\_charge}(\mathrm{cap}_i)$.
`crates/binary-jolt-verifier/src/admission/descriptor/versions.rs::IntegerRecordBudget` -/
def integerTileCharge (entries : RecordEntries) : ℕ :=
  (entries.map fun entry =>
    match entry.type with
    | .m _ | .bigint _ => tileCharge entry.capacity
    | _ => 0).sum

/-- The seven branches of `IntegerRecordBudget::check_complete` for Xbigint configurations.
Both headers check the aggregate M cap separately for every configuration.
`crates/binary-jolt-verifier/src/admission/descriptor/versions.rs::IntegerRecordBudget::check_complete` -/
def xbigintRecordBudget (cfg : Configuration) (entries : RecordEntries) : Bool :=
  if !cfg.xbigint then
    true
  else
    let mCount := mRecordCount entries
    let bCount := bigintRecordCount entries
    let mBits := mLogicalBits entries
    let bBits := bigintLogicalBits entries
    let totalBits := mBits + bBits
    let wideBits := integerWideLogicalBits entries
    let charge := integerTileCharge entries
    decide (totalBits ≤ xbigintJointLogicalBitsMax) ||
      (decide (totalBits ≤ xbigintMidLogicalBitsMax) &&
        decide (charge ≤ xbigintMidTileChargeMax)) ||
      (decide (wideBits ≤ xbigintWideLogicalBitsMax) &&
        decide (charge ≤ xbigintWideTileChargeMax)) ||
      decide (mCount + bCount ≤ xbigintJointRecordsMax) ||
      (decide (bCount = 0) &&
        (decide (mCount ≤ xbigintMOnlyRecordsMax) ||
          decide (mBits ≤ xbigintSingleFamilyLogicalBitsMax))) ||
      (decide (mCount = 0) && decide (bBits ≤ xbigintSingleFamilyLogicalBitsMax))

/-- The header reader accepts the record block of a header: valid entries of enabled families
whose capacities fit in the $2^{\mathrm{logT}}$ cycles.
`crates/binary-jolt-verifier/src/proof/execution_header.rs::RegisteredHeaderLayout::read` -/
def Header.wellFormed {logT : ℕ} (header : Header logT) (cfg : Configuration) : Bool :=
  header.records.valid && header.records.enabled cfg && capacityCharge header.records ≤ 2 ^ logT

/-! ### Derived exponents -/

/-- The size byte of a flag family: 0 when absent, and the local reservation exponent plus one
when present. `crates/binary-jolt-arith/src/family/catalogue.rs::RecordDeclaration::size_byte` -/
def sizeByte (capacity : ℕ) : ℕ :=
  if capacity = 0 then 0 else clog2 capacity + 1

/-- The size byte of a record type in a header. An M or Xbigint type declares classes, not an
exponent, and has size byte 0.
`crates/binary-jolt-arith/src/family/catalogue.rs::RecordDeclaration::size_byte` -/
def RecordEntries.sizeByte (entries : RecordEntries) (type : RecordType) : ℕ :=
  if type.isInteger then 0 else Full.sizeByte (entries.capacityOf type)

/-- The Keccak geometry of a header. `local sponge` is the exponent of the partition's capacity.
`m` is 1 when both partitions are present. `n` is the joint GKR exponent.
`crates/binary-jolt-arith/src/keccak.rs::KeccakNative` -/
structure KeccakNative where
  /-- The local record exponent of each present partition, indexed by `sponge`. -/
  «local» : Bool → Option ℕ
  /-- One top coordinate when both partitions are present, else zero. -/
  m : ℕ
  /-- The joint exponent `max(9, m + largest local exponent)`. -/
  n : ℕ

/-- `KeccakNative::from_local_logs`: `none` when no partition is present or a local exponent
exceeds 32. `crates/binary-jolt-arith/src/keccak.rs::KeccakNative::from_local_logs` -/
def KeccakNative.ofLocal (short sponge : Option ℕ) : Option KeccakNative :=
  match [short, sponge].filterMap id |>.max? with
  | none => none
  | some largest =>
    if 32 < largest then
      none
    else
      let m := if short.isSome && sponge.isSome then 1 else 0
      some
        { «local» := fun partition => if partition then sponge else short
          m := m
          n := max 9 (m + largest) }

/-- The Keccak geometry of the entries: each present partition contributes the exponent of its
capacity. `crates/binary-jolt-arith/src/keccak.rs::KeccakNative::from_entries` -/
def keccakNative (entries : RecordEntries) : Option KeccakNative :=
  let local? := fun sponge => (entries.get (.keccak sponge)).map fun entry => clog2 entry.capacity
  KeccakNative.ofLocal (local? false) (local? true)

/-! ### Admission against a registration -/

/-- The registration accepts the trace exponent: at most `LOG_T_MAX` and in the trace mask.
`crates/binary-jolt-verifier/src/admission/descriptor/domain.rs::RegistrationDescriptor::check_trace_exponent` -/
def Registration.traceAdmitted (r : Registration) (logT : ℕ) : Bool :=
  logT ≤ logTMax && maskContains r.sizes.traceBits logT

/-- The registration accepts the trace, RAM and program-table exponents.
`crates/binary-jolt-verifier/src/admission/descriptor/domain.rs::RegistrationDescriptor::validate_dimensions` -/
def Registration.dimensionsAdmitted (r : Registration) (logT logKRam logKBytecode : ℕ) : Bool :=
  r.traceAdmitted logT &&
    maskContains r.sizes.ramBits logKRam &&
    maskContains r.sizes.bytecodeBits logKBytecode

/-- One record type passes its domain: a present type has capacity at most `maxRealRecords`, and
an absent type needs a domain that allows absence. -/
def RecordDomain.admitsType (domain : RecordDomain) (entries : RecordEntries)
    (type : RecordType) : Bool :=
  match entries.get type with
  | some entry => entry.capacity ≤ domain.maxRealRecords
  | none => domain.allowAbsent

/-- `RegistrationDescriptor::check_capacities`. The trace exponent is admitted, and each record
type of each key passes the key's domain. No entry names a type outside the keys, and the
capacities fit the trace. Together the M classes reserve at most $2^{27}$ records, and Xbigint
configurations additionally satisfy the seven-branch integer record law.
`crates/binary-jolt-verifier/src/admission/descriptor/capacity.rs::RegistrationDescriptor::check_capacities` -/
def Registration.capacitiesAdmitted (r : Registration) (logT : ℕ) (entries : RecordEntries) :
    Bool :=
  let types := (domainKeys r.configuration).flatMap DomainKey.recordTypes
  r.traceAdmitted logT &&
    (domainKeys r.configuration).all (fun key =>
      key.recordTypes.all fun type => (r.domain key).admitsType entries type) &&
    (types.filter fun type => (entries.get type).isSome).length == entries.length &&
    decide (capacityCharge entries ≤ 2 ^ logT ∧ mCapacity entries ≤ mCapacityMax ∧
      xbigintRecordBudget r.configuration entries = true)

/-! ### Prover rounding -/

/-- `ladder_k(k, count)`: the honest prover's capacity for `count` records. Zero stays zero. Below
$2^{k+1}$ the count rounds up to a power of two, and above it to a multiple of
$2^{\lfloor \log_2 \mathrm{count} \rfloor - k}$. The result is `none` when the count or the
rounded capacity does not fit in 32 bits. The verifier admits any valid capacity.
`crates/binary-jolt-arith/src/family/capacity.rs::ladder_k` -/
def ladderK (k count : ℕ) : Option ℕ :=
  if 2 ^ 32 ≤ count then
    none
  else if count = 0 then
    some 0
  else
    let shift := Nat.log2 count - k
    let rounded :=
      if shift = 0 then 2 ^ clog2 count
      else (count + 2 ^ shift - 1) / 2 ^ shift * 2 ^ shift
    if rounded < 2 ^ 32 then some rounded else none

end BinaryJoltQed.Full

/-! ### The epoch-1 header -/

namespace BinaryJoltQed.Full.Epoch1

open Bytecode

/-- One present record type of the epoch-1 header. Every public class carries a live count, even
when it is zero. `crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordEntry` -/
structure RecordEntry where
  /-- The record type. -/
  type : RecordType
  /-- The exact number of reserved record slots. -/
  capacity : ℕ
  /-- The live count, present exactly when the type has one. -/
  count : Option ℕ
  deriving DecidableEq, Repr

/-- The checks of `RecordEntry::new` and the 32-bit wire fields: the count is present exactly for
types with a count, the capacity is positive and below $2^{32}$, and the count is at most the
capacity.
`crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordEntry::new`,
`crates/binary-jolt-arith/src/family/capacity.rs::check_capacity` -/
def RecordEntry.valid (entry : RecordEntry) : Bool :=
  entry.type.hasCount == entry.count.isSome &&
    0 < entry.capacity &&
    entry.capacity < 2 ^ 32 &&
    entry.count.getD 0 ≤ entry.capacity

/-- The declared record types in strictly increasing ID order.
`crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordEntries` -/
abbrev RecordEntries := List RecordEntry

/-- Every entry is valid, and the IDs strictly increase. Like `Header.wellFormed`, it projects
acceptance only.
`crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordEntries::new` -/
def RecordEntries.valid (entries : RecordEntries) : Bool :=
  entries.all RecordEntry.valid && strictlyIncreasing (entries.map (·.type.id))

/-- The entry of a record type, `none` when the type is absent.
`crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordEntries::get` -/
def RecordEntries.get (entries : RecordEntries) (type : RecordType) : Option RecordEntry :=
  entries.find? (·.type == type)

/-- The capacity of a record type, zero when it is absent. -/
def RecordEntries.capacityOf (entries : RecordEntries) (type : RecordType) : ℕ :=
  ((entries.get type).map (·.capacity)).getD 0

/-- The live count of a record type, zero when it is absent or has no count. -/
def RecordEntries.liveCount (entries : RecordEntries) (type : RecordType) : ℕ :=
  ((entries.get type).bind (·.count)).getD 0

/-- Every entry has a family that the configuration selects.
`crates/binary-jolt-verifier/src/proof/execution_header/stream.rs::read_header` -/
def RecordEntries.enabled (entries : RecordEntries) (cfg : Configuration) : Bool :=
  entries.all fun entry => entry.type.family.enabled cfg

/-- The entries of the staged native block: every type outside M and Xbigint. The filter reads
the whole list, since the later binary and crossing IDs follow the integer IDs.
`crates/binary-jolt-verifier/src/format.rs::RecordBlock::entries` -/
def RecordEntries.native (entries : RecordEntries) : RecordEntries :=
  entries.filter fun entry => !entry.type.isInteger

/-- The M and Xbigint entries in the shared budget's representation. Binary and crossing classes
also carry counts in epoch 1, but only integer classes contribute to this budget.
`crates/binary-jolt-verifier/src/admission/descriptor/versions.rs::IntegerRecordBudget::add_record` -/
def RecordEntries.integerEntries (entries : RecordEntries) : Full.RecordEntries :=
  entries.filterMap fun entry =>
    match entry.type with
    | .m opcode => some ⟨.m opcode, entry.capacity, entry.count⟩
    | .bigint flavour => some ⟨.bigint flavour, entry.capacity, entry.count⟩
    | _ => none

/-- The record block: the entry count, then per entry its ID, its 32-bit capacity and, when
present, its 32-bit live count. `crates/binary-jolt-verifier/src/format.rs::RecordBlock::write` -/
def RecordEntries.encode (entries : RecordEntries) : List UInt8 :=
  UInt8.ofNat entries.length ::
    entries.flatMap fun entry =>
      UInt8.ofNat entry.type.id :: le32 entry.capacity ++ (entry.count.map le32).getD []

/-- The transcript words of the entries: their number, then per entry `id + 256 · capacity` and,
when present, the live count. A count of zero is still a word.
`crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordEntries::statement_words` -/
def RecordEntries.statementWords (entries : RecordEntries) : List ℕ :=
  entries.length ::
    entries.flatMap fun entry =>
      (entry.type.id + 2 ^ 8 * entry.capacity) :: (entry.count.map ([·])).getD []

/-- The reservation of a family: the sum of its class capacities.
`crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordEntries::family_capacity` -/
def familyCapacity (entries : RecordEntries) (kind : FamilyKind) : ℕ :=
  ((entries.filter (·.type.family == kind)).map (·.capacity)).sum

/-- The public population of a family: the sum of its class live counts.
`crates/binary-jolt-arith/src/family/dyadic_tiles.rs::DyadicTiledTable::live` -/
def familyLive (entries : RecordEntries) (kind : FamilyKind) : ℕ :=
  ((entries.filter (·.type.family == kind)).map (·.count.getD 0)).sum

/-- The cycles that the declared capacities reserve: one per record slot of every type, each
Keccak partition included. `crates/binary-jolt-arith/src/family/capacity.rs::capacity_charge` -/
def capacityCharge (entries : RecordEntries) : ℕ :=
  (entries.map (·.capacity)).sum

/-- The size byte of a family slot of the statement: zero for absence and $1 + \lceil\log_2 B\rceil$
for a positive reservation $B$. A Keccak slot reads its partition. Every other flag family reads
the sum over its classes. M and Xbigint have no flag slot.
`crates/binary-jolt-verifier/src/statement/records.rs::Flags::capacity`,
`crates/binary-jolt-verifier/src/statement/records.rs::Flags::exponent` -/
def familyExponent (entries : RecordEntries) (kind : FamilyKind) (sponge : Bool) : ℕ :=
  match kind with
  | .keccak => sizeByte (entries.capacityOf (.keccak sponge))
  | .integerM => 0
  | .bigint => 0
  | _ => sizeByte (familyCapacity entries kind)

/-- The Keccak geometry of the entries: each present partition contributes the exponent of its
capacity. `crates/binary-jolt-arith/src/keccak.rs::KeccakNative::from_entries` -/
def keccakNative (entries : RecordEntries) : Option KeccakNative :=
  let local? := fun sponge => (entries.get (.keccak sponge)).map fun entry => clog2 entry.capacity
  KeccakNative.ofLocal (local? false) (local? true)

/-- The registered execution header after the trace exponent: the RAM exponent, the epoch-1
record entries and the final PC.
`crates/binary-jolt-verifier/src/proof/execution_header/stream.rs::read_header` -/
structure Header (logT : ℕ) where
  /-- The RAM word-address exponent `log_K_ram`. -/
  logKRam : UInt8
  /-- The record entries. -/
  records : RecordEntries
  /-- The program counter that the prover claims after the last cycle. -/
  finalPc : UInt64

/-- The header reader accepts the record block: valid entries of enabled families whose
capacities fit in the $2^{\mathrm{logT}}$ cycles. The Boolean projects acceptance only: Rust
checks order and enablement before it reads a capacity and debits each entry at once, so the
first error Rust reports and its variant are not modeled here.
`crates/binary-jolt-verifier/src/format.rs::RecordBlock::read_checked`,
`crates/binary-jolt-verifier/src/proof/execution_header.rs::RegisteredHeaderLayout::classes`,
`crates/binary-jolt-verifier/src/proof/execution_header/stream.rs::Header::records` -/
def Header.wellFormed {logT : ℕ} (header : Header logT) (cfg : Configuration) : Bool :=
  header.records.valid && header.records.enabled cfg && capacityCharge header.records ≤ 2 ^ logT

/-- The registration accepts the trace exponent: at most `LOG_T_MAX` and in the trace mask.
`crates/binary-jolt-verifier/src/admission/descriptor/domain.rs::RegistrationDescriptor::check_trace_exponent` -/
def Registration.traceAdmitted (r : Registration) (logT : ℕ) : Bool :=
  logT ≤ logTMax && maskContains r.sizes.traceBits logT

/-- One record type passes its domain: a present type has capacity at most `maxRealRecords`, and
an absent type needs a domain that allows absence. -/
def admitsType (domain : RecordDomain) (entries : RecordEntries) (type : RecordType) : Bool :=
  match entries.get type with
  | some entry => entry.capacity ≤ domain.maxRealRecords
  | none => domain.allowAbsent

/-- `RegistrationDescriptor::check_capacities`. The trace exponent is admitted, each class of each
key passes the key's domain, no entry names a type outside the keys, and the capacities of all
types together fit the trace. M classes together reserve at most $2^{27}$ slots. Xbigint
configurations also satisfy the joint integer budget on declared capacities. Like
`Header.wellFormed`, it projects acceptance only and omits Rust's rejection order and error variants.
`crates/binary-jolt-verifier/src/admission/descriptor/capacity.rs::RegistrationDescriptor::check_capacities` -/
def Registration.capacitiesAdmitted (r : Registration) (logT : ℕ) (entries : RecordEntries) :
    Bool :=
  let types := (domainKeys r.configuration).flatMap DomainKey.recordTypes
  r.traceAdmitted logT &&
    (domainKeys r.configuration).all (fun key =>
      key.recordTypes.all fun type => admitsType (r.domain key) entries type) &&
    (types.filter fun type => (entries.get type).isSome).length == entries.length &&
    decide (capacityCharge entries ≤ 2 ^ logT ∧ familyCapacity entries .integerM ≤ mCapacityMax ∧
      xbigintRecordBudget r.configuration entries.integerEntries = true)

end BinaryJoltQed.Full.Epoch1
