import BinaryJoltQed.Bytecode.Table.Configuration
import BinaryJoltQed.Piop.Ports.Defs.Id

/-!
# Epoch-5 registrations

A registration fixes the hash suite, the commitment parameters, the configuration and the program
mode. It also fixes the size masks, one record domain per record key, the native limits, the
resource caps, the statement caps and the continuation scope. The verifier admits a proof only under
a registration that passes `RegistrationDescriptor::new`. This module models the epoch-5 descriptor.

Masks are 64-bit words, as in Rust: bit `e` of a mask is set when the mask accepts exponent `e`.
Every function here is executable. This lets `decide` evaluate the Node row.

## Main definitions

* `bitWidth`, `clog2`, `exponentMask`, `maskContains`: the integer helpers of the Rust checks.
* `FamilyKind`, `familyKinds`, `familyCodes`: the catalogue rows of a configuration.
* `RecordType`: the 29 record types of the record header, in wire order.
* `DomainKey`, `domainKeys`: the record keys of a configuration, in descriptor order.
* `RecordDomain`, `recordDomain`, `Registration`: the descriptor fields.
* `Registration.valid`: the parameter checks of `RegistrationDescriptor::new`.
* `Route`, `Registration.route`, `Registration.supportsSingleAdvice`: the route of a row.
* `nodeFields`: the Node row.
-/

namespace BinaryJoltQed.Full

open Bytecode Piop.Ports

/-! ### Integer helpers -/

/-- `u64::bit_width`: the number of bits of `n`, zero for zero. -/
def bitWidth (n : ℕ) : ℕ :=
  if n = 0 then 0 else Nat.log2 n + 1

/-- The exponent of the least power of two at or above `n`, and zero for zero and one. Rust writes
it as `(n - 1).bit_width()` or as `n.next_power_of_two().ilog2()`.
`crates/binary-jolt-arith/src/keccak.rs::KeccakNative::new` -/
def clog2 (n : ℕ) : ℕ :=
  bitWidth (n - 1)

/-- `u64::is_power_of_two`. -/
def isPow2 (n : ℕ) : Bool :=
  n != 0 && n &&& (n - 1) == 0

/-- `exponent_mask(minimum, maximum)`: bits `minimum` to `maximum` of a 64-bit word. The mask is
zero when the range is empty or reaches bit 64.
`crates/binary-jolt-verifier/src/admission/descriptor/mod.rs::exponent_mask` -/
def exponentMask (minimum maximum : ℕ) : ℕ :=
  if maximum < minimum ∨ 64 ≤ maximum then 0 else 2 ^ (maximum + 1) - 2 ^ minimum

/-- `contains(mask, bits)`: the 64-bit mask has bit `bits` set.
`crates/binary-jolt-verifier/src/admission/descriptor/mod.rs::contains` -/
def maskContains (mask bits : ℕ) : Bool :=
  bits < 64 && mask.testBit bits

/-- A mask is nonzero and sets no bit outside `allowed`. `RegistrationDescriptor::check_parameters`
rejects a size mask that fails this. -/
def maskWithin (mask allowed : ℕ) : Bool :=
  mask != 0 && mask &&& allowed == mask

/-- `trailing_zeros` of a 64-bit word: 64 for zero. -/
def trailingZeros64 (n : ℕ) : ℕ :=
  ((List.range 64).find? n.testBit).getD 64

/-! ### Constants -/

/-- `LOG_T_MAX`, the largest trace exponent.
`crates/binary-jolt-verifier/src/statement.rs::LOG_T_MAX` -/
def logTMax : ℕ := 31

/-- `StaticGeometry::MAX_SCHEDULED_LOG_ROWS`, the largest row exponent of the static table.
`crates/binary-jolt-verifier/src/commitment.rs::StaticGeometry::MAX_SCHEDULED_LOG_ROWS` -/
def maxStaticLogRows : ℕ := 29

/-- `StaticGeometry::MAX_LOG_IMAGE_WORDS`, the largest image exponent of a key.
`crates/binary-jolt-verifier/src/commitment.rs::StaticGeometry::MAX_LOG_IMAGE_WORDS` -/
def maxLogImageWords : ℕ := 26

/-- `StaticGeometry::MIN_LOG_IMAGE_WORDS`, the smallest image exponent of a key. It equals the
exponent of the four words in one static row.
`crates/binary-jolt-verifier/src/commitment.rs::StaticGeometry::MIN_LOG_IMAGE_WORDS` -/
def minLogImageWords : ℕ := 2

/-- `Configuration::max_log_bytecode`, which is 28 for every configuration.
`crates/binary-jolt-arith/src/configuration.rs::Configuration::max_log_bytecode` -/
def maxLogBytecode : ℕ := 28

/-- `Configuration::min_log_ram`, which is 5 for every configuration: the five register address
bits exceed the one bit of the two straddle words.
`crates/binary-jolt-arith/src/configuration.rs::Configuration::min_log_ram` -/
def minLogRam : ℕ := 5

/-- `MAX_COMPILATION_TILES`.
`crates/binary-jolt-verifier/src/admission/bounds.rs::MAX_COMPILATION_TILES` -/
def maxCompilationTiles : ℕ := 2 ^ 16

/-- `MAX_COMPILATION_COEFFICIENT_ENTRIES`.
`crates/binary-jolt-verifier/src/admission/bounds.rs::MAX_COMPILATION_COEFFICIENT_ENTRIES` -/
def maxCoefficientEntries : ℕ := 2 ^ 24

/-- `MAX_POINTER_READ_ENTRIES`.
`crates/binary-jolt-verifier/src/admission/bounds.rs::MAX_POINTER_READ_ENTRIES` -/
def maxPointerReadEntries : ℕ := 2 ^ 20

/-- `MAX_PUBLIC_IO_WORDS`.
`crates/binary-jolt-verifier/src/admission/bounds.rs::MAX_PUBLIC_IO_WORDS` -/
def maxPublicIoWords : ℕ := 2 ^ 22

/-- `SNAPSHOT_BITS_MAX`. `crates/binary-jolt-verifier/src/snapshot.rs::SNAPSHOT_BITS_MAX` -/
def maxSnapshotBits : ℕ := 31

/-- `MAX_EXECUTION_CHUNKS`. `CONTINUATION_ADVICE_CHUNK_CAP` has the same value.
`crates/binary-jolt-verifier/src/join.rs::MAX_EXECUTION_CHUNKS`,
`crates/binary-jolt-verifier/src/admission/descriptor/admission.rs::CONTINUATION_ADVICE_CHUNK_CAP` -/
def maxExecutionChunks : ℕ := 2 ^ 20

/-- `MAX_LOG_WORDS`, the largest exponent of an advice table.
`crates/binary-jolt-verifier/src/advice/mod.rs::MAX_LOG_WORDS` -/
def maxAdviceLogWords : ℕ := 22

/-- `MIN_LOG_WORDS`, the smallest exponent of an advice table.
`crates/binary-jolt-verifier/src/advice/mod.rs::MIN_LOG_WORDS` -/
def minAdviceLogWords : ℕ := 5

/-- `NODE_ADVICE_BYTES`, the advice cap of the Node row.
`crates/binary-jolt-verifier/src/join/union.rs::NODE_ADVICE_BYTES` -/
def nodeAdviceBytes : ℕ := 2 ^ 22

/-- `KeccakRecordShape::MAX_RECORDS`, the largest record exponent of a Keccak partition.
`crates/binary-jolt-verifier/src/stages/link/binary/descriptor/keccak.rs::KeccakRecordShape::MAX_RECORDS` -/
def keccakMaxRecords : ℕ := 32

/-- `MAX_M_RECORDS`, the aggregate M capacity cap ($2^{27}$ records).
`crates/binary-jolt-verifier/src/admission/descriptor/versions.rs::MAX_M_RECORDS` -/
def mCapacityMax : ℕ := 2 ^ 27

/-- `XBIGINT_JOINT_LOGICAL_BITS_MAX`, the Xbigint joint logical-bit cap ($2^{32}$ bits).
`crates/binary-jolt-verifier/src/admission/descriptor/versions.rs::XBIGINT_JOINT_LOGICAL_BITS_MAX` -/
def xbigintJointLogicalBitsMax : ℕ := 2 ^ 32

/-- `XBIGINT_MID_LOGICAL_BITS_MAX`, the Xbigint mid-tier logical-bit cap ($2^{33}$ bits).
`crates/binary-jolt-verifier/src/admission/descriptor/versions.rs::XBIGINT_MID_LOGICAL_BITS_MAX` -/
def xbigintMidLogicalBitsMax : ℕ := 2 ^ 33

/-- `XBIGINT_MID_TILE_CHARGE_MAX`, the Xbigint mid-tier tile-charge cap ($350$).
`crates/binary-jolt-verifier/src/admission/descriptor/versions.rs::XBIGINT_MID_TILE_CHARGE_MAX` -/
def xbigintMidTileChargeMax : ℕ := 350

/-- `XBIGINT_WIDE_LOGICAL_BITS_MAX`, the Xbigint widened logical-bit cap ($2^{35}$ bits).
`crates/binary-jolt-verifier/src/admission/descriptor/versions.rs::XBIGINT_WIDE_LOGICAL_BITS_MAX` -/
def xbigintWideLogicalBitsMax : ℕ := 2 ^ 35

/-- `XBIGINT_WIDE_TILE_CHARGE_MAX`, the Xbigint widened-tier tile-charge cap ($232$).
`crates/binary-jolt-verifier/src/admission/descriptor/versions.rs::XBIGINT_WIDE_TILE_CHARGE_MAX` -/
def xbigintWideTileChargeMax : ℕ := 232

/-- `XBIGINT_JOINT_RECORDS_MAX`, the Xbigint joint record-count cap ($2^{23}$ records).
`crates/binary-jolt-verifier/src/admission/descriptor/versions.rs::XBIGINT_JOINT_RECORDS_MAX` -/
def xbigintJointRecordsMax : ℕ := 2 ^ 23

/-- `XBIGINT_M_ONLY_RECORDS_MAX`, the Xbigint M-only record-count cap ($2^{26}$ records).
`crates/binary-jolt-verifier/src/admission/descriptor/versions.rs::XBIGINT_M_ONLY_RECORDS_MAX` -/
def xbigintMOnlyRecordsMax : ℕ := 2 ^ 26

/-- `XBIGINT_SINGLE_FAMILY_LOGICAL_BITS_MAX`, the Xbigint single-family logical-bit cap ($2^{34}$
bits).
`crates/binary-jolt-verifier/src/admission/descriptor/versions.rs::XBIGINT_SINGLE_FAMILY_LOGICAL_BITS_MAX` -/
def xbigintSingleFamilyLogicalBitsMax : ℕ := 2 ^ 34

/-- Logical Fq bits per record of each M opcode, in `MOpcode::ALL` order.
`crates/binary-jolt-verifier/src/bitz/plan/catalog.rs::IntegerClass::descriptor` -/
def mOpcodeLogicalBits (opcode : Fin 13) : ℕ :=
  match opcode.val with
  | 0 | 1 | 2 | 3 => 256
  | 4 => 258
  | 5 | 7 => 257
  | 6 => 320
  | 8 => 128
  | 9 => 130
  | 10 | 12 => 129
  | _ => 160

/-- Widened power-of-two logical Fq bits ($2^{\lceil \log_2 b_c \rceil}$) of each M opcode.
`crates/binary-jolt-verifier/src/bitz/plan/catalog.rs::IntegerClass::descriptor` -/
def mOpcodeWideLogicalBits (opcode : Fin 13) : ℕ :=
  match opcode.val with
  | 0 | 1 | 2 | 3 => 256
  | 4 | 5 | 6 | 7 => 512
  | 8 => 128
  | _ => 256

/-- Logical Fq bits per record of each Xbigint flavour: 1281 for `MulMod` (even index) and 1024 for
`InvMod` (odd index).
`crates/binary-jolt-verifier/src/bitz/plan/catalog.rs::IntegerClass::descriptor` -/
def bigintFlavourLogicalBits (flavour : Fin 10) : ℕ :=
  if flavour.val % 2 == 0 then 1281 else 1024

/-- Widened power-of-two logical Fq bits of each Xbigint flavour: 2048 for `MulMod` and 1024 for
`InvMod`.
`crates/binary-jolt-verifier/src/bitz/plan/catalog.rs::IntegerClass::descriptor` -/
def bigintFlavourWideLogicalBits (flavour : Fin 10) : ℕ :=
  if flavour.val % 2 == 0 then 2048 else 1024

/-- `MAX_CHUNKS`, the most digits of one native address.
`crates/binary-jolt-arith/src/layout.rs::MAX_CHUNKS` -/
def maxChunks : ℕ := 12

/-- `MAX_EXECUTION_CHUNK_BITS`, the widest native digit without M.
`crates/binary-jolt-arith/src/layout.rs::MAX_EXECUTION_CHUNK_BITS` -/
def maxExecutionChunkBits : ℕ := 6

/-- `DEFAULT_SET_ID`, the WHIR trace parameter set that a registered row may name besides set 1.
`crates/binary-jolt-verifier/src/whir/params.rs::DEFAULT_SET_ID` -/
def registeredSet : ℕ := 5

/-- `NODE_TRACE_MAX_LOG`, the largest trace exponent of the Node row.
`crates/binary-jolt-verifier/src/join/union.rs::NODE_TRACE_MAX_LOG` -/
def nodeTraceMax : ℕ := 26

/-! ### Families and record types -/

/-- A row of the family catalogue that some configuration selects. The model omits the rows `Rmw`
and `Trap`, which have no add-on and which no configuration selects.
`crates/binary-jolt-arith/src/family/catalogue.rs::FamilyKind` -/
inductive FamilyKind
  /-- The Xgf128 multiplications, code 1. -/
  | gfMultiply
  /-- The Keccak calls, code 2. -/
  | keccak
  /-- The M classes, code 3. -/
  | integerM
  /-- The Zbc multiplications, code 4. -/
  | carrylessMultiply
  /-- The Xbigint classes, code 6. -/
  | bigint
  /-- The loads that cross an eight-byte word, code 9. -/
  | straddleLoad
  /-- The stores that cross an eight-byte word, code 10. -/
  | straddleStore
  deriving DecidableEq, Repr

/-- The catalogue code of a family. `crates/binary-jolt-arith/src/family/catalogue.rs::FamilyKind::code` -/
def FamilyKind.code : FamilyKind → ℕ
  | .gfMultiply => 1
  | .keccak => 2
  | .integerM => 3
  | .carrylessMultiply => 4
  | .bigint => 6
  | .straddleLoad => 9
  | .straddleStore => 10

/-- The configuration has the add-on of the family. -/
def FamilyKind.enabled (cfg : Configuration) : FamilyKind → Bool
  | .gfMultiply => cfg.xgf128
  | .keccak => cfg.xkeccak
  | .integerM => cfg.m
  | .carrylessMultiply => cfg.zbc
  | .bigint => cfg.xbigint
  | .straddleLoad => cfg.zicclsm
  | .straddleStore => cfg.zicclsm

/-- The family declares class counts, not a size exponent. These are M and Xbigint.
`crates/binary-jolt-arith/src/family/catalogue.rs::RecordDeclaration::is_class_counted` -/
def FamilyKind.classCounted : FamilyKind → Bool
  | .integerM => true
  | .bigint => true
  | _ => false

/-- The catalogue rows in code order. `crates/binary-jolt-arith/src/family/catalogue.rs::FAMILIES` -/
def FamilyKind.all : List FamilyKind :=
  [.gfMultiply, .keccak, .integerM, .carrylessMultiply, .bigint, .straddleLoad, .straddleStore]

/-- The catalogue rows that a configuration selects, in code order.
`crates/binary-jolt-arith/src/configuration.rs::Configuration::families` -/
def familyKinds (cfg : Configuration) : List FamilyKind :=
  FamilyKind.all.filter (·.enabled cfg)

/-- The family codes of a configuration, in code order. A committed key lists exactly these.
`crates/binary-jolt-arith/src/configuration.rs::Configuration::families` -/
def familyCodes (cfg : Configuration) : List ℕ :=
  (familyKinds cfg).map FamilyKind.code

/-- A record type of the epoch-5 record header. The wire order is global and does not depend on
the configuration. `crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordType` -/
inductive RecordType
  /-- The Xgf128 multiplications, ID 0. -/
  | gfMultiply
  /-- A Keccak partition, ID 1 for the short partition and 2 for the sponge partition. -/
  | keccak (sponge : Bool)
  /-- The Zbc multiplications, ID 3. -/
  | carrylessMultiply
  /-- The straddling loads, ID 4. -/
  | straddleLoad
  /-- The straddling stores, ID 5. -/
  | straddleStore
  /-- An M class by `MOpcode` index, IDs 6 to 18. -/
  | m (opcode : Fin 13)
  /-- An Xbigint class by flavour index, IDs 19 to 28. -/
  | bigint (flavour : Fin 10)
  deriving DecidableEq, Repr

/-- The global ID of a record type.
`crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordType::id` -/
def RecordType.id : RecordType → ℕ
  | .gfMultiply => 0
  | .keccak false => 1
  | .keccak true => 2
  | .carrylessMultiply => 3
  | .straddleLoad => 4
  | .straddleStore => 5
  | .m opcode => 6 + opcode.val
  | .bigint flavour => 19 + flavour.val

/-- The record type of a global ID, `none` from ID 29 on.
`crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordType::from_id` -/
def RecordType.ofId (id : ℕ) : Option RecordType :=
  if id = 0 then some .gfMultiply
  else if id = 1 then some (.keccak false)
  else if id = 2 then some (.keccak true)
  else if id = 3 then some .carrylessMultiply
  else if id = 4 then some .straddleLoad
  else if id = 5 then some .straddleStore
  else if h : id < 19 then some (.m ⟨id - 6, by omega⟩)
  else if h' : id < 29 then some (.bigint ⟨id - 19, by omega⟩)
  else none

/-- The 29 record types in ID order. -/
def RecordType.all : List RecordType :=
  [.gfMultiply, .keccak false, .keccak true, .carrylessMultiply, .straddleLoad, .straddleStore] ++
    (List.finRange 13).map RecordType.m ++ (List.finRange 10).map RecordType.bigint

/-- The catalogue row of a record type.
`crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordType::family` -/
def RecordType.family : RecordType → FamilyKind
  | .gfMultiply => .gfMultiply
  | .keccak _ => .keccak
  | .carrylessMultiply => .carrylessMultiply
  | .straddleLoad => .straddleLoad
  | .straddleStore => .straddleStore
  | .m _ => .integerM
  | .bigint _ => .bigint

/-- The record type carries a record count besides its capacity. These are the M and Xbigint
classes. `crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordType::is_integer` -/
def RecordType.isInteger : RecordType → Bool
  | .m _ => true
  | .bigint _ => true
  | _ => false

/-- The RAM port family of a record type, `none` for a type without memory ports. -/
def RecordType.portId? : RecordType → Option PortId
  | .keccak sponge => some (.keccak sponge)
  | .bigint flavour => some (.bigint flavour)
  | .straddleLoad => some .straddleLoad
  | .straddleStore => some .straddleStore
  | _ => none

/-! ### Record domains -/

/-- The key of one record domain of a descriptor. One Keccak key covers both partitions.
`crates/binary-jolt-verifier/src/admission/descriptor/mod.rs::RecordKey` -/
inductive DomainKey
  /-- An M class, component slot 3 and class `opcode`. -/
  | m (opcode : Fin 13)
  /-- An Xbigint class, component slot 3 and class `13 + flavour`. -/
  | bigint (flavour : Fin 10)
  /-- The Keccak calls, component slot 4 and class 0. -/
  | keccak
  /-- The straddling loads, component slot 5 and class 0. -/
  | straddleLoad
  /-- The straddling stores, component slot 5 and class 1. -/
  | straddleStore
  /-- The Xgf128 multiplications, component slot 6. -/
  | gfMultiply
  /-- The Zbc multiplications, component slot 7. -/
  | carrylessMultiply
  deriving DecidableEq, Repr

/-- The record types that one domain bounds: both partitions for Keccak, one type otherwise.
`crates/binary-jolt-verifier/src/admission/descriptor/capacity.rs::RecordKey::partitions`,
`crates/binary-jolt-verifier/src/admission/descriptor/capacity.rs::RecordKey::record_type` -/
def DomainKey.recordTypes : DomainKey → List RecordType
  | .m opcode => [.m opcode]
  | .bigint flavour => [.bigint flavour]
  | .keccak => [.keccak false, .keccak true]
  | .straddleLoad => [.straddleLoad]
  | .straddleStore => [.straddleStore]
  | .gfMultiply => [.gfMultiply]
  | .carrylessMultiply => [.carrylessMultiply]

/-- The key belongs to a straddle family, whose record exponent the trace bounds. -/
def DomainKey.isStraddle : DomainKey → Bool
  | .straddleLoad => true
  | .straddleStore => true
  | _ => false

/-- The record keys of a configuration in descriptor order: M, Xbigint, Xkeccak, Zicclsm, Xgf128,
then Zbc. This order differs from the catalogue order of `familyCodes`.
`crates/binary-jolt-verifier/src/admission/descriptor/mod.rs::record_keys`,
`crates/binary-jolt-verifier/src/admission/descriptor/versions.rs::ADDONS` -/
def domainKeys (cfg : Configuration) : List DomainKey :=
  (if cfg.m then (List.finRange 13).map DomainKey.m else []) ++
    (if cfg.xbigint then (List.finRange 10).map DomainKey.bigint else []) ++
    (if cfg.xkeccak then [.keccak] else []) ++
    (if cfg.zicclsm then [.straddleLoad, .straddleStore] else []) ++
    (if cfg.xgf128 then [.gfMultiply] else []) ++
    (if cfg.zbc then [.carrylessMultiply] else [])

/-- The sizes that one record domain accepts. Epoch 5 reads `maxRealRecords` as the largest
capacity of each record type that the key bounds.
`crates/binary-jolt-verifier/src/admission/descriptor/mod.rs::RecordDomain` -/
structure RecordDomain where
  /-- The 64-bit mask of record exponents. Validity requires every exponent up to the maximum. -/
  presentLogRows : ℕ
  /-- The largest record exponent. -/
  keyLogRowsMax : ℕ
  /-- The largest capacity of a present record type. -/
  maxRealRecords : ℕ
  /-- The domain accepts a header without the record type. -/
  allowAbsent : Bool
  deriving DecidableEq, Repr

/-- The record domain that a catalogue row builds for `key`, `none` where Rust rejects the
exponent. `traceMax` is the exponent of the largest trace of the row. Each record takes one
cycle, so a class holds at most $2^{\mathrm{traceMax}}$ records; a Keccak class also stays within
$2^{32}$ records. `port_cap` rejects an exponent of 64 or more.
`crates/binary-jolt-verifier/src/admission/descriptor/versions.rs::Component::record_domain`,
`crates/binary-jolt-verifier/src/admission/descriptor/versions.rs::port_cap` -/
def recordDomain (key : DomainKey) (traceMax : ℕ) : Option RecordDomain := do
  let cycles ← if traceMax < 64 then some (2 ^ traceMax) else none
  let maxRealRecords := match key with
    | .keccak => min cycles (2 ^ keccakMaxRecords)
    | _ => cycles
  let maximum := clog2 maxRealRecords
  some
    { presentLogRows := exponentMask 0 maximum
      keyLogRowsMax := maximum
      maxRealRecords := maxRealRecords
      allowAbsent := true }

/-! ### Descriptor fields -/

/-- The hash suite of the transcript and the digests.
`crates/binary-jolt-verifier/src/hash_suite.rs::HashSuite` -/
inductive HashSuite
  /-- SHA3-256, suite 1. -/
  | sha3_256
  /-- Keccak-256, suite 2. -/
  | keccak256
  deriving DecidableEq, Repr

/-- How the verifier receives the program. A descriptor names exactly one mode.
`crates/binary-jolt-verifier/src/transcript/session.rs::ProgramMode` -/
inductive ProgramMode
  /-- A public program, `program_modes` 1. -/
  | publicProgram
  /-- A committed program, `program_modes` 2. -/
  | committed
  deriving DecidableEq, Repr

/-- The continuations a registration allows.
`crates/binary-jolt-verifier/src/admission/descriptor/mod.rs::ContinuationScope` -/
inductive ContinuationScope
  /-- Single executions only. A row with M or Xbigint still accepts the record roles of
  continuation chunks, as `Registration.permitsChunkRoles` states. -/
  | singleOnly
  /-- Advised continuation chunks. The row also accepts a single advised execution. -/
  | advised
  /-- Single advised executions. -/
  | singleAdvised
  deriving DecidableEq, Repr

/-- The six 64-bit exponent masks of a descriptor.
`crates/binary-jolt-verifier/src/admission/descriptor/mod.rs::SizeMasks` -/
structure SizeMasks where
  /-- The trace exponents. -/
  traceBits : ℕ
  /-- The RAM exponents. -/
  ramBits : ℕ
  /-- The program-table exponents. -/
  bytecodeBits : ℕ
  /-- The image exponents of a committed key. -/
  imageBits : ℕ
  /-- The row exponents of the static table. -/
  staticRowBits : ℕ
  /-- The row exponents of the committed trace table. -/
  committedRowBits : ℕ
  deriving DecidableEq, Repr

/-- The limits on the native layout.
`crates/binary-jolt-verifier/src/admission/descriptor/mod.rs::NativePolicy` -/
structure NativePolicy where
  /-- The widest address digit, in bits. -/
  digitWidthMax : ℕ
  /-- The most digits of one address. -/
  digitCountMax : ℕ
  /-- The most native sheets. -/
  nativeSheetsMax : ℕ
  deriving DecidableEq, Repr

/-- The caps on the compiled resources.
`crates/binary-jolt-verifier/src/admission/descriptor/mod.rs::ResourceCaps` -/
structure ResourceCaps where
  /-- The most tiles. -/
  tiles : ℕ
  /-- The most expanded coefficients. -/
  expandedCoefficients : ℕ
  /-- The most pointer-read entries. -/
  pointerReadEntries : ℕ
  deriving DecidableEq, Repr

/-- The caps on a statement.
`crates/binary-jolt-verifier/src/admission/descriptor/production.rs::StatementCaps` -/
structure StatementCaps where
  /-- The largest snapshot exponent of a continuation. -/
  snapshotBitsMax : ℕ
  /-- The most chunks of one execution. -/
  chunkCountMax : ℕ
  /-- The most public I/O words. -/
  publicIoWordsMax : ℕ
  /-- The most untrusted advice bytes. -/
  adviceBytesMax : ℕ
  deriving DecidableEq, Repr

/-- `StatementCaps::MAX`.
`crates/binary-jolt-verifier/src/admission/descriptor/production.rs::StatementCaps::MAX` -/
def StatementCaps.max : StatementCaps where
  snapshotBitsMax := maxSnapshotBits
  chunkCountMax := maxExecutionChunks
  publicIoWordsMax := maxPublicIoWords
  adviceBytesMax := 8 * 2 ^ maxAdviceLogWords

/-- `StatementCaps::NODE`: one chunk and `NODE_ADVICE_BYTES` advice bytes.
`crates/binary-jolt-verifier/src/admission/descriptor/production.rs::StatementCaps::NODE` -/
def StatementCaps.node : StatementCaps :=
  { StatementCaps.max with chunkCountMax := 1, adviceBytesMax := nodeAdviceBytes }

/-- `StatementCaps::check`: every cap is within `StatementCaps::MAX`, and the chunk cap is
positive. Both scopes have the same chunk ceiling.
`crates/binary-jolt-verifier/src/admission/descriptor/production.rs::StatementCaps::check` -/
def StatementCaps.valid (caps : StatementCaps) : Bool :=
  1 ≤ caps.chunkCountMax && caps.chunkCountMax ≤ maxExecutionChunks &&
    caps.adviceBytesMax ≤ StatementCaps.max.adviceBytesMax &&
    caps.publicIoWordsMax ≤ maxPublicIoWords &&
    caps.snapshotBitsMax ≤ maxSnapshotBits

/-- An epoch-5 registration descriptor. The descriptor lists one record domain per key of
`domainKeys configuration`, in that order. The model gives the domains as a function of the key,
and admission reads it only at those keys. The format epoch is always 5 and has no field.
`crates/binary-jolt-verifier/src/admission/descriptor/mod.rs::DescriptorFields` -/
structure Registration where
  /-- The hash suite of the transcript and the digests. -/
  hashSuite : HashSuite
  /-- The commitment backend: 1 for WHIR. Backend 2 exists only in tests. -/
  commitmentBackend : ℕ
  /-- The WHIR trace parameter set. -/
  parameterSet : ℕ
  /-- The configuration: the instruction extensions the program may use. -/
  configuration : Configuration
  /-- The one program mode of the row. -/
  programMode : ProgramMode
  /-- The exponent masks. -/
  sizes : SizeMasks
  /-- The record domain of each key. -/
  domain : DomainKey → RecordDomain
  /-- The native layout limits. -/
  nativePolicy : NativePolicy
  /-- The resource caps. -/
  caps : ResourceCaps
  /-- The statement caps. -/
  statementCaps : StatementCaps
  /-- The continuation scope. -/
  continuationScope : ContinuationScope

/-- The row accepts the record roles of continuation chunks. Such a row must allow every record
type to be absent.
`crates/binary-jolt-verifier/src/admission/descriptor/route.rs::DescriptorFields::permits_chunk_roles` -/
def Registration.permitsChunkRoles (r : Registration) : Bool :=
  match r.continuationScope with
  | .advised => true
  | .singleOnly => r.configuration.m || r.configuration.xbigint
  | .singleAdvised => false

/-- The WHIR parameter set is 1, or the backend is WHIR and the set is the registered set 5.
`crates/binary-jolt-verifier/src/admission/descriptor/mod.rs::supported_set` -/
def Registration.supportedSet (r : Registration) : Bool :=
  r.parameterSet == 1 || (r.commitmentBackend == 1 && r.parameterSet == registeredSet)

/-- `NativePolicy::implementation_limit`. With M, one sheet of digits of at most 5 bits. Without
M, digits of at most 6 bits and as many sheets as the committed rows leave above the least trace.
`crates/binary-jolt-verifier/src/admission/descriptor/mod.rs::NativePolicy::implementation_limit` -/
def NativePolicy.implementationLimit (cfg : Configuration) (sizes : SizeMasks) :
    Option NativePolicy :=
  if cfg.m then
    some { digitWidthMax := 5, digitCountMax := maxChunks, nativeSheetsMax := 1 }
  else if sizes.committedRowBits = 0 then
    none
  else
    let committed := Nat.log2 sizes.committedRowBits
    let trace := trailingZeros64 sizes.traceBits
    if committed < trace ∨ 64 ≤ committed - trace then
      none
    else
      some
        { digitWidthMax := maxExecutionChunkBits
          digitCountMax := maxChunks
          nativeSheetsMax := 2 ^ (committed - trace) }

/-- One record domain passes the descriptor checks.
`crates/binary-jolt-verifier/src/admission/descriptor/mod.rs::RegistrationDescriptor::check_parameters` -/
def Registration.domainValid (r : Registration) (key : DomainKey) : Bool :=
  let d := r.domain key
  d.keyLogRowsMax ≤ (if key.isStraddle then logTMax else 32) &&
    d.presentLogRows == exponentMask 0 d.keyLogRowsMax &&
    (!r.permitsChunkRoles || d.allowAbsent) &&
    0 < d.maxRealRecords &&
    d.maxRealRecords ≤ 2 ^ d.keyLogRowsMax

/-- The six size masks are nonzero and lie in their implementation ranges.
`crates/binary-jolt-verifier/src/admission/descriptor/mod.rs::RegistrationDescriptor::check_parameters` -/
def SizeMasks.valid (sizes : SizeMasks) : Bool :=
  maskWithin sizes.traceBits (exponentMask 1 logTMax) &&
    maskWithin sizes.ramBits (exponentMask minLogRam 32) &&
    maskWithin sizes.bytecodeBits (exponentMask 1 (min (maxStaticLogRows - 1) maxLogBytecode)) &&
    maskWithin sizes.imageBits (exponentMask 2 (min 32 maxLogImageWords)) &&
    maskWithin sizes.staticRowBits (exponentMask 2 maxStaticLogRows) &&
    maskWithin sizes.committedRowBits (exponentMask 1 32)

/-- The native policy is within the implementation limit of the row.
`crates/binary-jolt-verifier/src/admission/descriptor/mod.rs::RegistrationDescriptor::check_parameters` -/
def Registration.nativeValid (r : Registration) : Bool :=
  match NativePolicy.implementationLimit r.configuration r.sizes with
  | none => false
  | some limit =>
    let policy := r.nativePolicy
    1 ≤ policy.digitWidthMax && policy.digitWidthMax ≤ limit.digitWidthMax &&
      1 ≤ policy.digitCountMax && policy.digitCountMax ≤ limit.digitCountMax &&
      isPow2 policy.nativeSheetsMax && policy.nativeSheetsMax ≤ limit.nativeSheetsMax

/-- The resource caps are within the hard limits.
`crates/binary-jolt-verifier/src/admission/descriptor/mod.rs::RegistrationDescriptor::check_parameters` -/
def ResourceCaps.valid (caps : ResourceCaps) : Bool :=
  caps.tiles ≤ maxCompilationTiles &&
    caps.expandedCoefficients ≤ maxCoefficientEntries &&
    caps.pointerReadEntries ≤ maxPointerReadEntries

/-! ### Routes -/

/-- The route of a registration.
`crates/binary-jolt-verifier/src/admission/descriptor/route.rs::Route` -/
inductive Route
  /-- Single executions without advice, unless the row is committed with Xbigint. -/
  | single
  /-- Advised continuation chunks under the joint budget. -/
  | advisedChunks
  /-- One advised execution with the exact advised domains and Xbigint, the Node route. -/
  | advisedSingle
  /-- One execution that may carry advice. -/
  | singleAdvice
  deriving DecidableEq, Repr

/-- How the record domains of a row compare with the catalogue domains of its largest trace.
`crates/binary-jolt-verifier/src/admission/descriptor/route.rs::RecordForm` -/
inductive RecordForm
  /-- The configuration has no record key. -/
  | empty
  /-- Every domain is the catalogue domain of the largest trace exponent. -/
  | exact
  /-- Some domain differs from the catalogue domain. -/
  | declared
  deriving DecidableEq, Repr

/-- `DescriptorFields::record_form`.
`crates/binary-jolt-verifier/src/admission/descriptor/route.rs::DescriptorFields::record_form` -/
def Registration.recordForm (r : Registration) : RecordForm :=
  let keys := domainKeys r.configuration
  if keys.isEmpty then
    .empty
  else if r.sizes.traceBits = 0 then
    .declared
  else
    let traceMax := Nat.log2 r.sizes.traceBits
    if keys.all fun key =>
        recordDomain key traceMax == some (r.domain key) then
      .exact
    else
      .declared

/-- `DescriptorFields::classify_route`. `none` rejects the descriptor.
`crates/binary-jolt-verifier/src/admission/descriptor/route.rs::DescriptorFields::classify_route` -/
def Registration.route (r : Registration) : Option Route :=
  match r.continuationScope with
  | .singleOnly => some .single
  | .advised =>
    if r.programMode = .committed ∧ r.configuration.zicclsm = true ∧
        r.recordForm = .exact then
      some .advisedChunks
    else
      none
  | .singleAdvised =>
    if r.programMode ≠ .committed then
      none
    else if r.configuration.xbigint = true ∧ r.recordForm = .exact then
      some .advisedSingle
    else
      some .singleAdvice

/-- The route admits one execution with untrusted advice.
`crates/binary-jolt-verifier/src/admission/descriptor/route.rs::RegistrationDescriptor::supports_single_advice` -/
def Registration.supportsSingleAdvice (r : Registration) : Bool :=
  match r.route with
  | some .advisedChunks => true
  | some .advisedSingle => true
  | some .singleAdvice => true
  | some .single => r.programMode == .committed && r.configuration.xbigint
  | none => false

/-- The route requires the advised proof envelope: a proof must carry advice.
`crates/binary-jolt-verifier/src/admission/descriptor/route.rs::RegistrationDescriptor::requires_advice_envelope` -/
def Registration.requiresAdvice (r : Registration) : Bool :=
  r.route == some .advisedChunks || r.route == some .advisedSingle

/-- The route is the Node route `AdvisedSingle`.
`crates/binary-jolt-verifier/src/admission/descriptor/route.rs::RegistrationDescriptor::is_advised_single` -/
def Registration.isAdvisedSingle (r : Registration) : Bool :=
  r.route == some .advisedSingle

/-! ### Validity -/

/-- The parameter checks of `RegistrationDescriptor::new` on an epoch-5 descriptor. The hash suite
and the single program mode hold by their types, and the key list holds by `domainKeys`. The
backend must be WHIR, since backend 2 exists only in tests.
`crates/binary-jolt-verifier/src/admission/descriptor/mod.rs::RegistrationDescriptor::new`,
`crates/binary-jolt-verifier/src/admission/descriptor/mod.rs::RegistrationDescriptor::check_parameters` -/
def Registration.valid (r : Registration) : Bool :=
  r.commitmentBackend == 1 &&
    r.supportedSet &&
    r.statementCaps.valid &&
    r.sizes.valid &&
    (domainKeys r.configuration).all r.domainValid &&
    r.nativeValid &&
    r.caps.valid &&
    r.route.isSome

/-- The descriptor passes `RegistrationDescriptor::new`. -/
def Registration.Valid (r : Registration) : Prop :=
  r.valid = true

/-! ### The Node row -/

/-- The configuration of mask 63: every add-on.
`crates/binary-jolt-verifier/src/admission/descriptor/production.rs::RV64IM_ALL_XBIGINT` -/
def nodeConfiguration : Configuration :=
  { m := true, zicclsm := true, zbc := true, xgf128 := true, xkeccak := true, xbigint := true }

/-- The size masks of the Node row. Traces range from 1 to 26, RAM from 5 to 24 and program
tables from 1 to 24. Images range from 2 to 22, static rows from 2 to 25 and committed rows from 1
to 27.
`crates/binary-jolt-verifier/src/admission/descriptor/rows.rs::node_fields` -/
def nodeSizes : SizeMasks where
  traceBits := exponentMask 1 nodeTraceMax
  ramBits := exponentMask minLogRam 24
  bytecodeBits := exponentMask 1 24
  imageBits := exponentMask 2 22
  staticRowBits := exponentMask 2 25
  committedRowBits := exponentMask 1 (nodeTraceMax + 1)

/-- The Node row: mask 63, SHA3-256, WHIR set 5 and a committed program. It has the advised
domains of trace exponent 26, the Node statement caps and the scope of single advised executions.
`crates/binary-jolt-verifier/src/admission/descriptor/rows.rs::node`,
`crates/binary-jolt-verifier/src/admission/descriptor/rows.rs::fields` -/
def nodeFields : Registration where
  hashSuite := .sha3_256
  commitmentBackend := 1
  parameterSet := registeredSet
  configuration := nodeConfiguration
  programMode := .committed
  sizes := nodeSizes
  domain key := (recordDomain key nodeTraceMax).get
    (by cases key <;> rfl)
  nativePolicy := { digitWidthMax := 5, digitCountMax := maxChunks, nativeSheetsMax := 1 }
  caps :=
    { tiles := maxCompilationTiles
      expandedCoefficients := maxCoefficientEntries
      pointerReadEntries := maxPointerReadEntries }
  statementCaps := StatementCaps.node
  continuationScope := .singleAdvised

end BinaryJoltQed.Full
