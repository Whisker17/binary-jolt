import BinaryJoltQed.Spec.Defs.Program
import BinaryJoltQed.Verifier.ProofHeader
import BinaryJoltQed.Spec.Full.Defs.Header

/-!
# Registration domains and the public header

The public single-execution route fixes a configuration, size masks and record limits.
A verifier may restrict a certified domain. Only the full domains give the downward
closure used to replace a header by the honest one.

## Main definitions

* `Registration.ValidPublic` checks the implementation limits and certificate coverage.
* `CanonicalMask3` selects the full public RV64IM_Zicclsm domain.
* `Header` carries the trace and RAM exponents, final PC and the epoch-5 record entries.
* `recordsAdmitted` checks the record entries against the record domains.

## Main results

`Spec/Statements.lean` states the closure properties of the full domains.
-/

namespace BinaryJoltQed.Spec

open Bytecode Verifier Protocol Tables
open Layout (ChunkWidths)

/-- RV64IM_Zicclsm, configuration mask 3: the base RV64I instructions, integer multiplication
and division (M), and loads and stores that may cross an eight-byte word (Zicclsm).
`crates/binary-jolt-arith/src/configuration.rs::Configuration::ALL` -/
def _root_.BinaryJoltQed.Bytecode.Configuration.rv64imZicclsm : Configuration :=
  { Configuration.rv64i with m := true, zicclsm := true }

/-! ### Registrations -/

-- NOTE: Rust admits more configurations (Zbc, Xgf128 with its odd-PC expansion rows, Xkeccak,
-- Xbigint and the port calls they lower to); the relation is RV64IM_Zicclsm, and those
-- configurations are out of scope.
/-- The configurations in scope: those whose extensions are a subset of {M, Zicclsm}, namely
RV64I, RV64IM, RV64I_Zicclsm and RV64IM_Zicclsm. Admission rejects every other configuration
(`AdmissionFailure.configuration`). -/
def _root_.BinaryJoltQed.Bytecode.Configuration.InScope (configuration : Configuration) :
    Bool :=
  !configuration.zbc && !configuration.xgf128 && !configuration.xkeccak && !configuration.xbigint

/-- The two Zicclsm families have separate capacities for loads and stores that cross an
eight-byte word.
`crates/binary-jolt-arith/src/straddle.rs::Family` -/
inductive StraddleFamily
  /-- The loads that cross an eight-byte word. -/
  | load
  /-- The stores that cross an eight-byte word. -/
  | store
  deriving DecidableEq, Repr

/-- The Zicclsm families in catalogue order. -/
def StraddleFamily.all : List StraddleFamily := [.load, .store]

/-- A descriptor bounds each declared capacity by `maxRealRecords`. Its exponent mask must
contain exactly the exponents from zero through `keyLogRowsMax`. A present table can have zero
live records even if the descriptor requires the table to be present.
`crates/binary-jolt-verifier/src/admission/descriptor/capacity.rs::RegistrationDescriptor::check_capacities`,
`crates/binary-jolt-verifier/src/admission/descriptor/mod.rs::RecordDomain` -/
structure RecordDomain where
  /-- The exponent mask: the record-row exponents the domain accepts. -/
  presentLogRows : ℕ → Bool
  /-- The largest record-row exponent. -/
  keyLogRowsMax : ℕ
  /-- The largest capacity of this record type. -/
  maxRealRecords : ℕ
  /-- Whether the header may omit this type. -/
  allowAbsent : Bool

/-- The exponents from `minimum` to `maximum`, both included.
`crates/binary-jolt-verifier/src/admission/descriptor/mod.rs::exponent_mask` -/
def exponentMask (minimum maximum : ℕ) (exponent : ℕ) : Bool :=
  decide (minimum ≤ exponent ∧ exponent ≤ maximum)

/-- The exponent masks of a registration: trace, RAM, program table, image, static rows and
committed rows.
`crates/binary-jolt-verifier/src/admission/descriptor/mod.rs::SizeMasks` -/
structure SizeMasks where
  /-- The trace exponents $t$. -/
  traceBits : ℕ → Bool
  /-- The RAM exponents $a$. -/
  ramBits : ℕ → Bool
  /-- The program-table exponents $b$. -/
  bytecodeBits : ℕ → Bool
  /-- The image-region exponents `log_image_words`. -/
  imageBits : ℕ → Bool
  /-- The exponents of the static rows of a committed program. -/
  staticRowBits : ℕ → Bool
  /-- The exponents of the committed table's rows. -/
  committedRowBits : ℕ → Bool

/-- The limits on the native layout: the widest digit, the most digits of one address, and the
most sheets.
`crates/binary-jolt-verifier/src/admission/descriptor/mod.rs::NativePolicy` -/
structure NativePolicy where
  /-- The widest address digit, in bits. -/
  digitWidthMax : ℕ
  /-- The most digits of one address. -/
  digitCountMax : ℕ
  /-- The most native sheets. -/
  nativeSheetsMax : ℕ

/-- The caps on the compiled resources of the families.
`crates/binary-jolt-verifier/src/admission/descriptor/mod.rs::ResourceCaps` -/
structure ResourceCaps where
  /-- The most tiles. -/
  tiles : ℕ
  /-- The most expanded coefficients. -/
  expandedCoefficients : ℕ
  /-- The most pointer-read entries. -/
  pointerReadEntries : ℕ

/-- The caps on a statement that bind a single execution: the public I/O words and the advice
bytes. The snapshot and chunk-count caps bind only continuations.
`crates/binary-jolt-verifier/src/admission/descriptor/production.rs::StatementCaps` -/
structure StatementCaps where
  /-- The most public I/O words, `public_io_words_max`. -/
  publicIoWordsMax : ℕ
  /-- The most untrusted advice bytes, `advice_bytes_max`. -/
  adviceBytesMax : ℕ

/-- `StatementCaps::MAX`: $2^{22}$ I/O words and $8 \cdot 2^{22}$ advice bytes.
`crates/binary-jolt-verifier/src/admission/descriptor/production.rs::StatementCaps::MAX` -/
def StatementCaps.max : StatementCaps where
  publicIoWordsMax := 2 ^ 22
  adviceBytesMax := 8 * 2 ^ 22

/-- How a program is supplied: in the clear, or as a commitment. -/
inductive ProgramMode
  /-- A public program, `program_modes` bit 1. -/
  | publicProgram
  /-- A committed program, `program_modes` bit 2. -/
  | committedProgram
  deriving DecidableEq, Repr

/-- The continuations a registration allows.
`crates/binary-jolt-verifier/src/admission/descriptor/mod.rs::ContinuationScope` -/
inductive ContinuationScope
  /-- Single executions only. -/
  | singleOnly
  /-- Advised chunks only. -/
  | advised
  /-- Single executions and advised chunks. -/
  | singleAdvised
  deriving DecidableEq, Repr

-- This projects an epoch-5 WHIR descriptor with parameter set 5 and placement rule 4.
-- Both supported hash suites have the same public Single domains in scope. The record
-- indices fix key order, and the continuation-only caps take their validated defaults.
/-- The fields of a registration, with the fields that admission of a single execution reads: the
configuration, the program modes, the exponent masks, the record domain of each M class and
Zicclsm family, the native policy, the resource caps, the statement caps and the continuation
scope.
`crates/binary-jolt-verifier/src/admission/descriptor/mod.rs::DescriptorFields` -/
structure Registration where
  /-- The configuration: which instruction extensions the program may use. -/
  configuration : Configuration
  /-- The program modes the row accepts. -/
  programModes : ProgramMode → Bool
  /-- The exponent masks. -/
  sizes : SizeMasks
  /-- The record domain of each M class, in `MOpcode` order. -/
  integerDomain : Fin mClassCount → RecordDomain
  /-- The record domain of each Zicclsm family. -/
  straddleDomain : StraddleFamily → RecordDomain
  /-- The native layout limits. -/
  nativePolicy : NativePolicy
  /-- The resource caps. -/
  caps : ResourceCaps
  /-- The statement caps. -/
  statementCaps : StatementCaps
  /-- The continuation scope. -/
  continuationScope : ContinuationScope

/-- The catalogue domain for a capacity of at most $2^{\mathrm{maximum}}$ records.
It allows absence and includes every exponent from zero through `maximum`.
`crates/binary-jolt-verifier/src/admission/descriptor/versions.rs::Component::record_domain` -/
def catalogueDomain (maximum : ℕ) : RecordDomain where
  presentLogRows := exponentMask 0 maximum
  keyLogRowsMax := maximum
  maxRealRecords := 2 ^ maximum
  allowAbsent := true

/-- The row of the certificate for an in-scope configuration and a program mode,
`fixture_fields(configuration, mode, suite)`. Every row except the Node row follows this size law.
Its trace exponents run from 1 to 28, its RAM exponents from `min_log_ram = 5` to the continuation
chunk bound 31, its program-table exponents from 1 to 28, its image exponents from 2 to 26, its
static-row exponents from 2 to 29 and its committed-row exponents from 1 to the placement ceiling
32. Each M class and each Zicclsm family has the catalogue domain of 28. The M classes
together reserve at most $2^{27}$ slots. With M the native policy allows one sheet and at most
`MAX_CHUNKS = 12` digits of at most 5 bits; without M it allows $2^{31}$ sheets, the committed-row
bound over the smallest trace, and digits of at most `MAX_EXECUTION_CHUNK_BITS = 6` bits. The
resource caps are $2^{16}$ tiles, $2^{24}$ expanded coefficients and $2^{20}$ pointer-read entries;
the statement caps are `StatementCaps::MAX`; the scope is single executions only. The domains of a
class or family the configuration does not enable are never read.
`crates/binary-jolt-verifier/src/admission/descriptor/rows.rs::fixture_fields`,
`crates/binary-jolt-verifier/src/admission/descriptor/rows.rs::general_sizes`,
`crates/binary-jolt-verifier/src/admission/descriptor/versions.rs::Component::record_domain`,
`crates/binary-jolt-verifier/src/admission/descriptor/mod.rs::NativePolicy::implementation_limit`,
`crates/binary-jolt-verifier/src/admission/descriptor/mod.rs::ResourceCaps` -/
def fixtureFields (configuration : Configuration) (mode : ProgramMode) : Registration where
  configuration := configuration
  programModes := (· = mode)
  sizes :=
    { traceBits := exponentMask 1 28
      ramBits := exponentMask 5 31
      bytecodeBits := exponentMask 1 28
      imageBits := exponentMask 2 26
      staticRowBits := exponentMask 2 29
      committedRowBits := exponentMask 1 32 }
  integerDomain _ := catalogueDomain 28
  straddleDomain _ := catalogueDomain 28
  nativePolicy :=
    if configuration.m then { digitWidthMax := 5, digitCountMax := 12, nativeSheetsMax := 1 }
    else { digitWidthMax := 6, digitCountMax := 12, nativeSheetsMax := 2 ^ 31 }
  caps := { tiles := 2 ^ 16, expandedCoefficients := 2 ^ 24, pointerReadEntries := 2 ^ 20 }
  statementCaps := StatementCaps.max
  continuationScope := .singleOnly

/-- The full public mask-3 domain. A covered restriction can have holes in its masks,
so the honest-header closure statements quantify only over the full domain.
`crates/binary-jolt-verifier/src/admission/descriptor/soundness_generated.rs::domains` -/
def CanonicalMask3 (registration : Registration) : Prop :=
  registration = fixtureFields Configuration.rv64imZicclsm .publicProgram

/-- A size mask is nonempty and contains only certified exponents.
`crates/binary-jolt-verifier/src/admission/descriptor/soundness.rs::Domain::contains` -/
def MaskWithin (mask limit : ℕ → Bool) : Prop :=
  (∃ exponent, mask exponent = true) ∧ ∀ exponent, mask exponent = true → limit exponent = true

/-- The record domain must contain every exponent up to its maximum and no others.
Its capacity bound must fit that maximum and the certified domain.
`crates/binary-jolt-verifier/src/admission/descriptor/soundness.rs::RecordBound::covers`,
`crates/binary-jolt-verifier/src/admission/descriptor/mod.rs::RegistrationDescriptor::check_parameters` -/
def RecordDomain.ValidWithin (domain limit : RecordDomain) : Prop :=
  domain.keyLogRowsMax ≤ limit.keyLogRowsMax ∧
    domain.presentLogRows = exponentMask 0 domain.keyLogRowsMax ∧
    0 < domain.maxRealRecords ∧ domain.maxRealRecords ≤ 2 ^ domain.keyLogRowsMax ∧
    domain.maxRealRecords ≤ limit.maxRealRecords ∧ (domain.allowAbsent → limit.allowAbsent)

/-- The descriptor is valid for a public, unpadded single execution. The certified domain of
each configuration is its public fixture row. A restricted descriptor must still pass
the implementation limits, including the native sheet limit from its own size masks.
Single-execution rows with M permit chunk roles, so every record type must allow absence.
`crates/binary-jolt-verifier/src/admission/descriptor/route.rs::DescriptorFields::permits_chunk_roles`,
`crates/binary-jolt-verifier/src/admission/descriptor/mod.rs::RegistrationDescriptor::check_parameters`,
`crates/binary-jolt-verifier/src/admission/descriptor/route.rs::DescriptorFields::classify_route`,
`crates/binary-jolt-verifier/src/admission/descriptor/mod.rs::NativePolicy::implementation_limit`,
`crates/binary-jolt-verifier/src/admission/descriptor/policy.rs::DescriptorPolicy::admit_row` -/
def Registration.ValidPublic (registration : Registration) : Prop :=
  let configuration := registration.configuration
  let limit := fixtureFields configuration .publicProgram
  let sizes := registration.sizes
  let policy := registration.nativePolicy
  configuration.InScope = true ∧ registration.programModes .publicProgram = true ∧
    registration.programModes .committedProgram = false ∧ registration.continuationScope = .singleOnly ∧
    MaskWithin sizes.traceBits limit.sizes.traceBits ∧
    MaskWithin sizes.ramBits limit.sizes.ramBits ∧
    MaskWithin sizes.bytecodeBits limit.sizes.bytecodeBits ∧
    MaskWithin sizes.imageBits limit.sizes.imageBits ∧
    MaskWithin sizes.staticRowBits limit.sizes.staticRowBits ∧
    MaskWithin sizes.committedRowBits limit.sizes.committedRowBits ∧
    (configuration.m = true → ∀ opcode,
      (registration.integerDomain opcode).ValidWithin (limit.integerDomain opcode) ∧
        (registration.integerDomain opcode).allowAbsent = true) ∧
    (configuration.zicclsm = true → ∀ family,
      (registration.straddleDomain family).ValidWithin (limit.straddleDomain family) ∧
        (configuration.m = true → (registration.straddleDomain family).allowAbsent = true)) ∧
    1 ≤ policy.digitWidthMax ∧ policy.digitWidthMax ≤ limit.nativePolicy.digitWidthMax ∧
    1 ≤ policy.digitCountMax ∧ policy.digitCountMax ≤ limit.nativePolicy.digitCountMax ∧
    (∃ logSheets, policy.nativeSheetsMax = 2 ^ logSheets ∧
      if configuration.m then logSheets = 0 else
        ∃ trace rows, sizes.traceBits trace = true ∧ sizes.committedRowBits rows = true ∧
          trace + logSheets ≤ rows) ∧
    registration.caps.tiles ≤ limit.caps.tiles ∧
    registration.caps.expandedCoefficients ≤ limit.caps.expandedCoefficients ∧
    registration.caps.pointerReadEntries ≤ limit.caps.pointerReadEntries ∧
    registration.statementCaps.publicIoWordsMax ≤ limit.statementCaps.publicIoWordsMax ∧
    registration.statementCaps.adviceBytesMax ≤ limit.statementCaps.adviceBytesMax

/-! ### The header -/

/-- The proof header for configuration `configuration` and trace exponent `logT`: the RAM
exponent $a$ (the RAM has $2^a$ eight-byte words), the program counter after the last cycle and
the record entries. Each present record type declares its capacity, and each M class also
declares its live record count. An absent type differs from a present type with no live record.
`crates/binary-jolt-verifier/src/proof/execution_header.rs::RegisteredHeaderLayout::read`,
`crates/binary-jolt-verifier/src/format.rs::RecordBlock::read_checked` -/
structure Header (configuration : Configuration) (logT : ℕ) where
  /-- The RAM word-address exponent `log_K_ram`. -/
  logKRam : UInt8
  /-- The program counter that the prover claims after the last cycle. -/
  finalPc : UInt64
  /-- The record entries in strictly increasing type order.
  `crates/binary-jolt-verifier/src/statement/records.rs::CheckedInputs::records` -/
  records : Full.RecordEntries

-- CHECK: crates/binary-jolt-verifier/src/proof.rs::read_trace_exponent reads this byte
-- before the record block whose cycle charge depends on it.
/-- The trace exponent of the proof header. It bounds the cycle charge of the record entries. -/
abbrev Header.logT {configuration : Configuration} {trace : ℕ}
    (_header : Header configuration trace) : ℕ := trace

/-- The record type of a Zicclsm family.
`crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordType` -/
def StraddleFamily.recordType : StraddleFamily → Full.RecordType
  | .load => .straddleLoad
  | .store => .straddleStore

/-- The live record count of each M class, zero when the class is absent.
`crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordEntry::count` -/
def Header.integerCount {configuration : Configuration} {logT : ℕ}
    (header : Header configuration logT) (mClass : Fin mClassCount) : ℕ :=
  header.records.liveCount (.m mClass)

/-- The declared capacity of each M class, zero when the class is absent. The placement and
the BitZ plan depend on these capacities, not on the live counts.
`crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordEntry::capacity`,
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs::IntegerShape` -/
def Header.integerCapacity {configuration : Configuration} {logT : ℕ}
    (header : Header configuration logT) (mClass : Fin mClassCount) : ℕ :=
  header.records.capacityOf (.m mClass)

/-- The record slots that the header declares for `family`: its capacity, zero when the family
is absent. Every slot of a Zicclsm table is reserved, and slots without an access have all flags
zero. `crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordEntry::capacity` -/
def Header.familySlots {configuration : Configuration} {logT : ℕ}
    (header : Header configuration logT) (family : StraddleFamily) : ℕ :=
  header.records.capacityOf family.recordType

/-! ### The record checks -/

/-- The record types that the registration's domains cover, in type order: the two Zicclsm
families with Zicclsm, then the thirteen M classes with M. No configuration in scope has
another extension (`Configuration.InScope`).
`crates/binary-jolt-verifier/src/admission/descriptor/capacity.rs::RecordKey::record_type` -/
def Registration.recordTypes (registration : Registration) : List Full.RecordType :=
  (if registration.configuration.zicclsm then [.straddleLoad, .straddleStore] else []) ++
    (if registration.configuration.m then (List.finRange mClassCount).map Full.RecordType.m
      else [])

/-- The record domain of a record type that `Registration.recordTypes` lists. Other types have
no domain, and the default is never read.
`crates/binary-jolt-verifier/src/admission/descriptor/capacity.rs::RegistrationDescriptor::check_capacities` -/
def Registration.domainOf (registration : Registration) : Full.RecordType → RecordDomain
  | .straddleStore => registration.straddleDomain .store
  | .m mClass => registration.integerDomain mClass
  | _ => registration.straddleDomain .load

/-- One record type passes its domain: a present type has capacity at most `maxRealRecords`,
and an absent type needs a domain that allows absence. The domain's exponent mask is not read.
`crates/binary-jolt-verifier/src/admission/descriptor/capacity.rs::RegistrationDescriptor::check_capacities` -/
def RecordDomain.admitsType (domain : RecordDomain) (records : Full.RecordEntries)
    (type : Full.RecordType) : Bool :=
  match records.get type with
  | some entry => decide (entry.capacity ≤ domain.maxRealRecords)
  | none => domain.allowAbsent

/-- The record entries pass admission at trace exponent `logT`. The header reader requires
valid entries in strictly increasing type order (each capacity positive and below $2^{32}$, and
each M count at most its capacity). `check_capacities` then requires that each type of the
registration passes its domain, that no entry names another type, and that the capacities
together charge at most the $2^{\mathrm{logT}}$ cycles. M classes jointly reserve at most $2^{27}$ slots,
including any unused slots.
`crates/binary-jolt-verifier/src/format.rs::RecordBlock::read_checked`,
`crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordEntries::new`,
`crates/binary-jolt-verifier/src/admission/descriptor/capacity.rs::RegistrationDescriptor::check_capacities`,
`crates/binary-jolt-arith/src/family/capacity.rs::capacity_charge` -/
def recordsAdmitted (registration : Registration) (logT : ℕ) (records : Full.RecordEntries) :
    Bool :=
  records.valid &&
    registration.recordTypes.all (fun type =>
      (registration.domainOf type).admitsType records type) &&
    (registration.recordTypes.filter fun type => (records.get type).isSome).length ==
      records.length &&
    decide (Full.capacityCharge records ≤ 2 ^ logT ∧ Full.mCapacity records ≤ 2 ^ 27)

/-- The exponents of the binary expansion of `n`, largest first.
`crates/binary-jolt-arith/src/family/capacity.rs::spans` -/
def dyadicSpans (n : ℕ) : List ℕ := ((List.range (Nat.size n)).filter n.testBit).reverse

end BinaryJoltQed.Spec

/-! ### The epoch-1 header -/

namespace BinaryJoltQed.Spec.Epoch1

open Bytecode Verifier

/-- The epoch-1 proof header for configuration `configuration` and trace exponent `logT`: the
RAM exponent, the final PC and the epoch-1 record entries. Every public class carries a live
count, possibly zero, beside its capacity.
`crates/binary-jolt-verifier/src/proof/execution_header/stream.rs::read_header`,
`crates/binary-jolt-verifier/src/format.rs::RecordBlock::read_checked` -/
structure Header (configuration : Configuration) (logT : ℕ) where
  /-- The RAM word-address exponent `log_K_ram`. -/
  logKRam : UInt8
  /-- The program counter that the prover claims after the last cycle. -/
  finalPc : UInt64
  /-- The record entries in strictly increasing type order. -/
  records : Full.Epoch1.RecordEntries

/-- The trace exponent of the header. -/
abbrev Header.logT {configuration : Configuration} {trace : ℕ}
    (_header : Header configuration trace) : ℕ := trace

/-- The live record count of each M class, zero when the class is absent. -/
def Header.integerCount {configuration : Configuration} {logT : ℕ}
    (header : Header configuration logT) (mClass : Fin mClassCount) : ℕ :=
  header.records.liveCount (.m mClass)

/-- The declared capacity of each M class, zero when the class is absent. -/
def Header.integerCapacity {configuration : Configuration} {logT : ℕ}
    (header : Header configuration logT) (mClass : Fin mClassCount) : ℕ :=
  header.records.capacityOf (.m mClass)

/-- The live population of a family: the sum of its class counts.
`crates/binary-jolt-arith/src/family/dyadic_tiles.rs::DyadicTiledTable::live` -/
def Header.familyLive {configuration : Configuration} {logT : ℕ}
    (header : Header configuration logT) (kind : Full.FamilyKind) : ℕ :=
  Full.Epoch1.familyLive header.records kind

/-- The reservation of a family: the sum of its class capacities. Slots between the live
population and the reservation are stored inactive.
`crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordEntries::family_capacity` -/
def Header.familyReserved {configuration : Configuration} {logT : ℕ}
    (header : Header configuration logT) (kind : Full.FamilyKind) : ℕ :=
  Full.Epoch1.familyCapacity header.records kind

/-- The epoch-1 record entries pass admission at trace exponent `logT`: the header reader's
checks and the registration's capacity checks.
`crates/binary-jolt-verifier/src/format.rs::RecordBlock::read_checked`,
`crates/binary-jolt-verifier/src/admission/descriptor/capacity.rs::RegistrationDescriptor::check_capacities` -/
def recordsAdmitted (registration : Full.Epoch1.Registration) (logT : ℕ)
    (records : Full.Epoch1.RecordEntries) : Bool :=
  records.valid && registration.capacitiesAdmitted logT records

end BinaryJoltQed.Spec.Epoch1
