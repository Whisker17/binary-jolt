import BinaryJoltQed.Verifier.Transcript.Session

/-!
# Proof decoding: the header and the nonce codec

The front of a native proof on the admitted path (public, single-sheet `RV64I`), in Rust's order,
and the eight-byte reader for the proof-of-work nonces of the body. `header` reads the format
prefix, registration digest, `log_T`, `log_K_ram`, the record block, `final_pc`, the zero padding
to the body and the 32-byte transparent commitment that starts the body. `fixtureHeader` also
checks the transparent registration's trace mask. `readNonce` reads one nonce, and
`readNonce_writeNonce` and `writeNonce_of_readNonce` prove that it accepts exactly the encodings
of `writeNonce`. `Verifier/Chain/Defs/Body.lean` (`Decode.body`) reads the rest of the body.
Paths are under `crates/binary-jolt-verifier/src/` unless they say otherwise.

**Header.** Rust's stream reader (`crates/binary-jolt-verifier/src/proof/execution_header/stream.rs::read_header`,
`crates/binary-jolt-verifier/src/proof/execution_header.rs::read_native_fields`) reads:

1. the 9-byte format prefix: the magic `BJPF`, the format epoch as a little-endian `u32`, which
   must equal `formatEpoch`, and the kind byte, which must be `RegisteredNative = 2` for a public
   `RV64I` program (`ProofKind::inspect`, which the macro `format.rs::kinds` generates,
   `format.rs::read_epoch`, `format.rs::FORMAT_EPOCH`; the expected kind is
   `proof/execution_header.rs::expected_execution_kind`). Rust reports a prefix that ends early as
   `Wire { at, Truncated }`, with `at` rounded down to the start of the missing field: 0, 4 or 8
   (`proof/execution_header/stream.rs::format_error`). The 32-byte registration digest follows
   the prefix (`admission/descriptor/admission/identity.rs::Prefix::read`);
2. the `log_T` byte (`crates/binary-jolt-verifier/src/proof.rs::read_trace_exponent`): a byte
   above `LOG_T_MAX` is `TraceExponentTooLarge` (`statement.rs::LOG_T_MAX`,
   `crates/binary-jolt-arith/src/trace_exponent.rs::TraceExponent`), zero is `Dimensions`, and an
   exponent outside the registration's trace mask is `Descriptor(Dimension("trace"))`
   (`crates/binary-jolt-verifier/src/proof.rs::check_trace_exponent`). Then the `log_K_ram` byte
   (`crates/binary-jolt-verifier/src/proof.rs::Cursor::ram_exponent`),
   rejecting a `log_K_ram` outside `5..=32` (`ram_exponent_admitted`,
   `crates/binary-jolt-verifier/src/proof.rs::ram_exponent_admitted`; `MIN_LOG_K_RAM` and
   `MAX_LOG_K_RAM`, `crates/binary-jolt-arith/src/layout.rs::MIN_LOG_K_RAM`,
   `crates/binary-jolt-arith/src/layout.rs::MAX_LOG_K_RAM`);
3. the record block, a count byte and its entries (`format.rs::RecordBlock::read_checked`,
   called by `proof/execution_header.rs::RegisteredHeaderLayout::read`). A count above
   `RecordType::COUNT = 68` is `ProofShape`. Each entry is a type id, a capacity and, for every
   type except the two Keccak partitions, a live count (`format.rs::RecordBlock::read_entry`).
   `RV64I` enables no record type (`crates/binary-jolt-arith/src/configuration.rs::families`), so
   the count must be zero: a missing entry byte is `Truncated` and any entry is `ProofShape`;
4. `final_pc`, a little-endian `u64` (`crates/binary-jolt-verifier/src/proof.rs::Cursor::word`);
5. zero bytes up to the next multiple of 8 of the proof offset
   (`proof/execution_header/stream.rs::padded`): `Truncated` when they are missing and
   `ProofShape` when one is not zero. The header of a registered `RV64I` proof is 56 bytes;
6. the transparent commitment, the body's first 32 bytes
   (`crates/binary-jolt-verifier/src/commitment.rs::BitsCommitmentScheme::read_stream_commitment`,
   `crates/binary-jolt-prover/src/commitment/transparent.rs::TransparentBits::read_stream_commitment`,
   which reads them with `proof/stream.rs::Stream::digest`).

Admission checks `log_K_ram` and `final_pc` against the statement and preprocessing later. This
module only parses.

**Nonces.** A proof-of-work nonce of difficulty `bits ∈ 1..=25` (`GrindBits::new` and
`MAX_GRINDING_BITS`, `crates/binary-jolt-keccak/src/nonce.rs::MAX_GRINDING_BITS`,
`crates/binary-jolt-keccak/src/nonce.rs::GrindBits::new`) is one little-endian `u64` below
$2^{\mathrm{bits}+7}$, and a difficulty of zero has no nonce bytes. `readNonce` models the
standalone reader (`crates/binary-jolt-keccak/src/nonce.rs::read`, which
`crates/binary-jolt-verifier/src/native_nonce.rs::read_checked` wraps): it compares the whole
64-bit word with the bound, fewer than eight remaining bytes are `Truncated`, a word at or above
the bound is `ProofShape`, and a failed read leaves the cursor unchanged. The body stream reads its
nonces differently: `proof/stream.rs::Stream::nonce`, at a grinding site, and
`proof/stream.rs::Stream::read_round`, after a round's coefficients, take the whole eight-byte
word from the stream before `proof/stream.rs::checked_nonce` compares it with the bound, so a
nonce at or above the bound fails after the cursor has passed it. Every such failure ends
verification, so both readers accept the same bytes and reject the rest with the same error.
-/

namespace BinaryJoltQed.Verifier.Decode

open Transcript

/-- The decoding errors of the admitted path (`ProofDecodeError`,
`crates/binary-jolt-verifier/src/error.rs::ProofDecodeError`). Rust wraps every truncation of
the header in `BinaryJoltVerifierError::Wire` with its offset
(`crates/binary-jolt-verifier/src/proof/execution_header/stream.rs::at_field`). This type keeps
the offset only for the format prefix. -/
inductive DecodeError where
  /-- `Wire { at, Truncated }`: the bytes end inside the format prefix, in the field that starts at
  `offset`, which is 0, 4 or 8
  (`crates/binary-jolt-verifier/src/proof/execution_header/stream.rs::format_error`). -/
  | prefixTruncated (offset : Nat)
  /-- `Format(WrongMagic)`: the first four bytes are not `BJPF`. -/
  | wrongMagic
  /-- `Format(WrongEpoch)`: the format epoch is not `FORMAT_EPOCH`. -/
  | wrongEpoch (received : UInt32)
  /-- `Format(UnknownKind)`: the kind byte names no proof kind. -/
  | unknownKind (kind : UInt8)
  /-- `Format(DisallowedKind)`: the kind is a proof kind other than `RegisteredNative`. -/
  | disallowedKind (kind : UInt8)
  /-- The header digest differs from the admitted registration (`DomainError::Context`). -/
  | registrationMismatch
  /-- `Dimensions`: `log_T` is zero or `log_K_ram` is outside the protocol's domain. -/
  | dimensions
  /-- `TraceExponentTooLarge`: the `log_T` byte exceeds `LOG_T_MAX`
  (`crates/binary-jolt-arith/src/trace_exponent.rs::TraceExponentError`). -/
  | traceExponentTooLarge (logT : Nat)
  /-- `Descriptor(Dimension(name))`: the registration descriptor rejects the dimension
  `name`, such as a trace exponent outside its trace mask
  (`crates/binary-jolt-verifier/src/proof.rs::check_trace_exponent`). -/
  | descriptorDimension (name : String)
  /-- `Truncated`: the bytes end inside a field. -/
  | truncated
  /-- `Length`: a length prefix exceeds the remaining bytes. -/
  | length
  /-- `ProofShape`: a value is not canonically encoded. -/
  | proofShape
  /-- `TrailingBytes`: bytes remain after the proof. -/
  | trailingBytes
  deriving DecidableEq, Repr

/-! ## Header

Reading a header constant below takes constant time. `proofMagic` is a four-byte list.
-/

/-- `LOG_T_MAX` (`crates/binary-jolt-verifier/src/statement.rs::LOG_T_MAX`). -/
def logTMax : Nat := 31

/-- The public RV64I fixture permits trace exponents from 1 through 20.
`crates/binary-jolt-verifier/src/admission/descriptor/rows.rs::fixture_fields`,
`crates/binary-jolt-verifier/src/admission/descriptor/versions.rs::fixture_trace_max` -/
def fixtureTraceMax : Nat := 20

/-- The proof magic `BJPF` of `ProofKind` (`crates/binary-jolt-verifier/src/format.rs::kinds`). -/
def proofMagic : List UInt8 := [0x42, 0x4a, 0x50, 0x46]

/-- The kind byte of `ProofKind::RegisteredNative` (`crates/binary-jolt-verifier/src/format.rs::kinds`). -/
def nativeKind : UInt8 := 2

/-- The largest proof kind byte. The registered native kind is the smallest
(`ProofKind`, `crates/binary-jolt-verifier/src/format.rs::kinds`). -/
def proofKinds : Nat := 7

/-- The length of the format prefix (`crates/binary-jolt-verifier/src/format.rs::PREFIX_BYTES`). -/
def prefixBytes : Nat := 9

/-- The registration digest of the public RV64I row for `TransparentBits` in the Rust runs
(`crates/binary-jolt-verifier/src/admission/descriptor/admission.rs::Admission::fixture`): bytes 9
to 40 of every epoch-1 fixture proof. -/
def transparentRegistration : Vector UInt8 32 :=
  ⟨#[0xdf, 0x19, 0x4a, 0x98, 0x62, 0xbe, 0x36, 0x99,
    0x5b, 0xdc, 0x7f, 0xed, 0x50, 0x5c, 0xd2, 0x18,
    0x2a, 0x02, 0x61, 0x9a, 0x5e, 0x95, 0x34, 0x5e,
    0x4d, 0x7c, 0xf6, 0x41, 0x1d, 0x76, 0xc7, 0xc6], by decide⟩

/-- `RecordType::COUNT`, the number of epoch-1 record types
(`crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordType::COUNT`). A record block
declaring more entries is malformed. -/
def recordTypeCount : Nat := 68

/-- An epoch-1 record type, in Rust's global wire order, which does not depend on the
configuration (`crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordType`). The
statement layer `Spec/Full/Defs/Registration.lean` still names the 29 types of an older format, so
this module defines the epoch-1 table of 68 types. -/
inductive RecordType where
  /-- An Xgf128 multiplication class: ID 0 for class 0, IDs 29 and 30 for classes 1 and 2. -/
  | gfMultiply (cls : Fin 3)
  /-- A Keccak partition: ID 1 for the short partition, ID 2 for the sponge partition. -/
  | keccak (sponge : Bool)
  /-- A Zbc carry-less multiplication class: ID 3 for class 0, IDs 31 and 32 for classes 1 and 2. -/
  | carrylessMultiply (cls : Fin 3)
  /-- A straddling-load class: ID 4 for class 0, IDs 33 to 57 for classes 1 to 25. -/
  | straddleLoad (cls : Fin 26)
  /-- A straddling-store class: ID 5 for class 0, IDs 58 to 67 for classes 1 to 10. -/
  | straddleStore (cls : Fin 11)
  /-- An M class by `MOpcode` index, IDs 6 to 18. -/
  | m (opcode : Fin 13)
  /-- An Xbigint class by flavour index, IDs 19 to 28. -/
  | bigint (flavour : Fin 10)
  deriving DecidableEq, Repr

/-- The wire id of a record type
(`crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordType::id`). Class 0 of the first
five families keeps its original id. -/
def RecordType.id : RecordType → Nat
  | .gfMultiply i => if i.val = 0 then 0 else 28 + i.val
  | .keccak sponge => if sponge then 2 else 1
  | .carrylessMultiply i => if i.val = 0 then 3 else 30 + i.val
  | .straddleLoad i => if i.val = 0 then 4 else 32 + i.val
  | .straddleStore i => if i.val = 0 then 5 else 57 + i.val
  | .m opcode => 6 + opcode.val
  | .bigint flavour => 19 + flavour.val

/-- The 68 record types in id order. `Tests/Verifier/Decode.lean` checks that their ids are
`0, 1, …, 67`. -/
def RecordType.all : List RecordType :=
  [.gfMultiply 0, .keccak false, .keccak true, .carrylessMultiply 0, .straddleLoad 0,
      .straddleStore 0] ++
    (List.finRange 13).map .m ++ (List.finRange 10).map .bigint ++
    [.gfMultiply 1, .gfMultiply 2, .carrylessMultiply 1, .carrylessMultiply 2] ++
    (List.finRange 25).map (fun i => .straddleLoad i.succ) ++
    (List.finRange 10).map (fun i => .straddleStore i.succ)

/-- The record type of a wire id, `none` from id 68 on
(`crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordType::from_id`). Cost: one scan
of the 68 types. -/
def RecordType.ofId? (id : Nat) : Option RecordType :=
  RecordType.all.find? (·.id = id)

/-- Every record type except the two Keccak partitions carries a live count besides its capacity
(`crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordType::has_count`). -/
def RecordType.hasCount : RecordType → Bool
  | .keccak _ => false
  | _ => true

/-- The bytes of the registered `RV64I` header before the body: the prefix, the digest, the two
exponents, the empty record block, `final_pc` and four padding bytes. -/
def headerBytes : Nat := 56

/-- The bytes of a transparent commitment (`TransparentCommitment`,
`crates/binary-jolt-prover/src/commitment/transparent.rs::TransparentCommitment`). -/
def commitmentBytes : Nat := 32

/-- `MIN_LOG_K_RAM`, the `RV64I` register exponent
(`crates/binary-jolt-arith/src/layout.rs::MIN_LOG_K_RAM`).
-/
def minLogKRam : Nat := 5

/-- `MAX_LOG_K_RAM` (`crates/binary-jolt-arith/src/layout.rs::MAX_LOG_K_RAM`). -/
def maxLogKRam : Nat := 32

/-- `RamExponentAdmitted logKRam` says that a RAM of $2^{\mathrm{logKRam}}$ words is in the
protocol's domain: `minLogKRam ≤ logKRam ≤ maxLogKRam`. This is the RAM check of `header`, and
it mirrors `crates/binary-jolt-verifier/src/proof.rs::ram_exponent_admitted`. Admission
checks the RAM size further against the statement's memory layout. -/
def RamExponentAdmitted (logKRam : Nat) : Prop :=
  minLogKRam ≤ logKRam ∧ logKRam ≤ maxLogKRam

instance : DecidablePred RamExponentAdmitted :=
  fun _ => inferInstanceAs (Decidable (_ ∧ _))

-- CHECK: crates/binary-jolt-verifier/src/proof/execution_header/stream.rs::Header carries both
-- exponents.
/-- The header of a native `RV64I` proof, with the transparent commitment that starts the body. -/
structure Header where
  /-- The trace exponent, the first byte after the registration digest. -/
  logT : UInt8
  /-- The RAM word-address exponent, a byte in `minLogKRam..=maxLogKRam`. -/
  logKRam : UInt8
  /-- The final PC, unchecked until admission. -/
  finalPc : UInt64
  /-- The commitment's 32 wire bytes. -/
  commitment : ByteArray

/-- The little-endian `u64` at `off`, or `truncated` (`Cursor::word`). -/
def readWord (b : ByteArray) (off : Nat) : Except DecodeError UInt64 :=
  if off + 8 ≤ b.size then .ok (readLE b off 8).toUInt64 else .error .truncated

/-- Reads the format prefix of `b` (`ProofKind::inspect`, then the kind check of
`check_kind`, `crates/binary-jolt-verifier/src/proof/execution_header.rs::check_kind`): the magic, the epoch and the `RegisteredNative` kind. Cost: it reads at most the
9 prefix bytes, a constant. -/
def readPrefix (b : ByteArray) : Except DecodeError Unit := do
  unless 4 ≤ b.size do .error (.prefixTruncated 0)
  unless (b.extract 0 4).toList = proofMagic do .error .wrongMagic
  unless 8 ≤ b.size do .error (.prefixTruncated 4)
  let epoch := (readLE b 4 4).toUInt32
  unless epoch = formatEpoch do .error (.wrongEpoch epoch)
  let some kind := b[8]? | .error (.prefixTruncated 8)
  unless nativeKind.toNat ≤ kind.toNat ∧ kind.toNat ≤ proofKinds do .error (.unknownKind kind)
  unless kind = nativeKind do .error (.disallowedKind kind)

/-- Reads the record entry at `off` and returns it with the offset after it
(`crates/binary-jolt-verifier/src/format.rs::RecordBlock::read_entry` for `RecordBlock::All`). The
id byte must name a record type in `accepts`. A little-endian `u32` capacity follows,
which must be positive. Every type except the two Keccak partitions then carries its live count,
a little-endian `u32` at most the capacity
(`crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordEntry::new`,
`crates/binary-jolt-arith/src/family/capacity.rs::check_capacity`). A missing byte is `truncated`
and every other failure is `proofShape`. Cost: at most nine byte reads and one scan of the 68
record types. -/
def readEntry (accepts : RecordType → Bool) (b : ByteArray) (off : Nat) :
    Except DecodeError (RecordEntry × Nat) := do
  let some id := b[off]? | .error .truncated
  let some ty := RecordType.ofId? id.toNat | .error .proofShape
  unless accepts ty do .error .proofShape
  unless off + 5 ≤ b.size do .error .truncated
  let capacity := (readLE b (off + 1) 4).toUInt32
  if capacity = 0 then .error .proofShape
  if ty.hasCount then
    unless off + 9 ≤ b.size do .error .truncated
    let count := (readLE b (off + 5) 4).toUInt32
    unless count ≤ capacity do .error .proofShape
    pure (⟨id, capacity, some count⟩, off + 9)
  else
    pure (⟨id, capacity, none⟩, off + 5)

/-- Reads the record block at `off`: a count byte, then that many entries in strictly increasing
type id, each of a type that `enabled` accepts
(`crates/binary-jolt-verifier/src/format.rs::RecordBlock::read_checked`). A count above
`recordTypeCount` is `proofShape` before any entry is read. Returns the entries and the offset
after the block. Admission charges the capacities against the cycle budget later
(`crates/binary-jolt-verifier/src/proof/execution_header.rs::RegisteredHeaderLayout::read`).
Cost: at most `recordTypeCount` calls of `readEntry`. -/
def readRecords (enabled : RecordType → Bool) (b : ByteArray) (off : Nat) :
    Except DecodeError (List RecordEntry × Nat) := do
  let some count := b[off]? | .error .truncated
  unless count.toNat ≤ recordTypeCount do .error .proofShape
  let mut entries : Array RecordEntry := #[]
  let mut cursor := off + 1
  let mut previous : Option Nat := none
  for _ in [0:count.toNat] do
    let (entry, next) ← readEntry (fun ty => previous.all (· < ty.id) && enabled ty) b cursor
    entries := entries.push entry
    previous := some entry.id.toNat
    cursor := next
  pure (entries.toList, cursor)

/-- Checks the trace exponent `logT` against `LOG_T_MAX`, zero and the registration's largest
admitted exponent `traceLimit`, in Rust's order
(`crates/binary-jolt-verifier/src/proof.rs::read_trace_exponent`,
`crates/binary-jolt-verifier/src/proof.rs::check_trace_exponent`). -/
def checkTraceExponent (traceLimit logT : Nat) : Except DecodeError Unit := do
  unless logT ≤ logTMax do .error (.traceExponentTooLarge logT)
  unless 1 ≤ logT do .error .dimensions
  unless logT ≤ traceLimit do .error (.descriptorDimension "trace")

/-- Checks the zero padding of `b` from `off` to the next multiple of 8
(`crates/binary-jolt-verifier/src/proof/execution_header/stream.rs::padded`) and returns the
offset after it. -/
def readPadding (b : ByteArray) (off : Nat) : Except DecodeError Nat := do
  let stop := off + wordPadding off
  unless stop ≤ b.size do .error .truncated
  unless (b.extract off stop).data.all (· = 0) do .error .proofShape
  pure stop

-- CHECK: crates/binary-jolt-verifier/src/proof/execution_header/stream.rs::read_header checks
-- the registration and the trace byte before the RAM exponent and the record block.
/-- Parses the header of `b` and returns it with the offset of the first byte after the
commitment. Checks the public RV64I registration before reading the trace exponent
(`crates/binary-jolt-verifier/src/admission/descriptor/admission/identity.rs::Prefix::check`).
Cost: `readPrefix`, at most one entry read of `readRecords`, one word read and one copy of the
32-byte commitment, a constant. -/
private def readHeader (traceLimit : Nat) (b : ByteArray) : Except DecodeError (Header × Nat) := do
  readPrefix b
  let traceOffset := prefixBytes + 32
  unless traceOffset ≤ b.size do .error .truncated
  unless (b.extract prefixBytes traceOffset).data = transparentRegistration.toArray do
    .error .registrationMismatch
  let some traceByte := b[traceOffset]? | .error .truncated
  checkTraceExponent traceLimit traceByte.toNat
  let some logKRam := b[traceOffset + 1]? | .error .truncated
  unless RamExponentAdmitted logKRam.toNat do .error .dimensions
  let (_, pcOffset) ← readRecords (fun _ => false) b (traceOffset + 2)
  let finalPc ← readWord b pcOffset
  let start ← readPadding b (pcOffset + 8)
  let stop := start + commitmentBytes
  unless stop ≤ b.size do .error .truncated
  .ok (⟨traceByte, logKRam, finalPc, b.extract start stop⟩, stop)

/-- Parse a header at the wire format's exponent bound. The fixture verifier also
checks the selected row's trace mask in `fixtureHeader`. -/
def header (b : ByteArray) : Except DecodeError (Header × Nat) :=
  readHeader logTMax b

-- CHECK: crates/binary-jolt-verifier/src/proof.rs::check_trace_exponent checks the
-- selected row before the decoder reads the RAM exponent.
/-- Read the registered RV64I fixture header with the trace bound of its descriptor.
`crates/binary-jolt-verifier/src/admission/descriptor/admission/identity.rs::Prefix::check` -/
def fixtureHeader (b : ByteArray) : Except DecodeError (Header × Nat) :=
  readHeader fixtureTraceMax b

-- CHECK: crates/binary-jolt-verifier/src/proof/execution_header/stream.rs::write_header writes
-- the trace exponent of this proof immediately before the RAM exponent.
/-- The registered header under the caller's descriptor digest, followed by the commitment: the
prefix, the digest, the exponents, an empty record block, `final_pc` and four zero bytes, 56 bytes
in all (`write_header`,
`crates/binary-jolt-verifier/src/proof/execution_header/stream.rs::write_header`,
`crates/binary-jolt-verifier/src/format.rs::RecordBlock::write`). -/
def Header.encode (h : Header) (digest : Vector UInt8 32) : ByteArray :=
  ⟨proofMagic.toArray⟩ ++ le32 formatEpoch ++ ⟨#[nativeKind]⟩ ++ ⟨digest.toArray⟩ ++
    ⟨#[h.logT, h.logKRam, 0]⟩ ++ le64 h.finalPc ++ ⟨Array.replicate 4 0⟩ ++ h.commitment

/-! ## Nonces -/

/-- `MAX_GRINDING_BITS` (`crates/binary-jolt-keccak/src/nonce.rs::MAX_GRINDING_BITS`). -/
def maxGrindBits : Nat := 25

/-- A nonzero wire difficulty (`GrindBits`,
`crates/binary-jolt-keccak/src/nonce.rs::GrindBits::new`,
`crates/binary-jolt-keccak/src/nonce.rs::GrindBits::get`,
`crates/binary-jolt-keccak/src/nonce.rs::GrindBits::nonce_bound`). -/
structure GrindBits where
  /-- The difficulty. -/
  bits : Nat
  pos : 1 ≤ bits
  le : bits ≤ maxGrindBits

/-- The difficulty `bits` when it is in `1..=25` (`GrindBits::new`,
`crates/binary-jolt-keccak/src/nonce.rs::GrindBits::new`). -/
def GrindBits.new? (bits : Nat) : Option GrindBits :=
  if h : 1 ≤ bits ∧ bits ≤ maxGrindBits then some ⟨bits, h.1, h.2⟩ else none

/-- The exclusive nonce bound $2^{\mathrm{bits}+7}$ (`GrindBits::nonce_bound`). -/
def GrindBits.bound (g : GrindBits) : Nat := 2 ^ (g.bits + 7)

/-- The bytes of one nonce word (`nonce::read`, `crates/binary-jolt-keccak/src/nonce.rs::read`). -/
def nonceBytes : Nat := 8

/-- The `k` little-endian bytes of `n` modulo $256^k$. -/
def leBytes : Nat → Nat → List UInt8
  | 0, _ => []
  | k + 1, n => (n % 256).toUInt8 :: leBytes k (n / 256)

/-- The little-endian value of a byte list. -/
def leValue : List UInt8 → Nat
  | [] => 0
  | x :: xs => x.toNat + 256 * leValue xs

/-- The encoding of `n`, or `none` at or above the bound (`nonce::write`,
`crates/binary-jolt-keccak/src/nonce.rs::write`). -/
def writeNonce (g : GrindBits) (n : Nat) : Option (List UInt8) :=
  if n < g.bound then some (leBytes nonceBytes n) else none

/-- The `k` bytes at `off` through the byte reader `get`, or `none` when one is missing. -/
def readBytes (get : Nat → Option UInt8) (off : Nat) : Nat → Option (List UInt8)
  | 0 => some []
  | k + 1 => do
    let x ← get off
    let xs ← readBytes get (off + 1) k
    pure (x :: xs)

/-- Reads one nonce at `off` through the byte reader `get`, returning the nonce and the offset
after it (`nonce::read`, `crates/binary-jolt-keccak/src/nonce.rs::read`). -/
def readNonceAt (get : Nat → Option UInt8) (g : GrindBits) (off : Nat) :
    Except DecodeError (Nat × Nat) :=
  match readBytes get off nonceBytes with
  | none => .error .truncated
  | some w => if leValue w < g.bound then .ok (leValue w, off + nonceBytes) else .error .proofShape

/-- `readNonceAt` on a byte array. -/
def readNonce (b : ByteArray) (g : GrindBits) (off : Nat) : Except DecodeError (Nat × Nat) :=
  readNonceAt (fun i => b[i]?) g off

/-! ## Nonce codec theorems -/

/-- The bytes `w` sit at `off` in the reader `get`. -/
def BytesAt (get : Nat → Option UInt8) (off : Nat) (w : List UInt8) : Prop :=
  ∀ i (h : i < w.length), get (off + i) = some w[i]

/-- `BytesAt` of a nonempty list: its head at `off` and its tail from `off + 1`. -/
theorem bytesAt_cons {get : Nat → Option UInt8} {off : Nat} {x : UInt8} {w : List UInt8} :
    BytesAt get off (x :: w) ↔ get off = some x ∧ BytesAt get (off + 1) w := by
  constructor
  · intro h
    refine ⟨h 0 (Nat.succ_pos _), fun i hi => ?_⟩
    have := h (i + 1) (by simpa using hi)
    simpa [Nat.add_assoc, Nat.add_comm 1 i] using this
  · rintro ⟨h0, h⟩ i hi
    cases i with
    | zero => simpa using h0
    | succ i =>
      have := h i (by simpa using hi)
      simpa [Nat.add_assoc, Nat.add_comm 1 i] using this

/-- Converting a byte to `Nat` and back gives the byte. -/
theorem toUInt8_toNat (b : UInt8) : b.toNat.toUInt8 = b := UInt8.ofNat_toNat

/-- A number below 256 survives the round trip through `UInt8`. -/
theorem toNat_toUInt8_of_lt {n : Nat} (h : n < 256) : n.toUInt8.toNat = n := by
  rw [Nat.toUInt8_eq, UInt8.toNat_ofNat', Nat.mod_eq_of_lt h]

/-- `leBytes k n` has `k` bytes. -/
theorem length_leBytes (k n : Nat) : (leBytes k n).length = k := by
  induction k generalizing n with
  | zero => rfl
  | succ k ih => simp [leBytes, ih]

/-- `leValue` inverts `leBytes k` below $256^k$. -/
theorem leValue_leBytes {k n : Nat} (h : n < 256 ^ k) : leValue (leBytes k n) = n := by
  induction k generalizing n with
  | zero => simp at h; subst h; rfl
  | succ k ih =>
    have hq : n / 256 < 256 ^ k := by
      rw [Nat.div_lt_iff_lt_mul (by decide)]; rwa [← Nat.pow_succ]
    simp only [leBytes, leValue, ih hq, toNat_toUInt8_of_lt (Nat.mod_lt n (by decide))]
    omega

/-- `leBytes` at the list length inverts `leValue`. -/
theorem leBytes_leValue (w : List UInt8) : leBytes w.length (leValue w) = w := by
  induction w with
  | nil => rfl
  | cons x xs ih =>
    have hx := x.toNat_lt
    simp only [List.length_cons, leBytes, leValue]
    rw [show (x.toNat + 256 * leValue xs) % 256 = x.toNat by omega,
      show (x.toNat + 256 * leValue xs) / 256 = leValue xs by omega, toUInt8_toNat, ih]

/-- When the bytes `w` sit at `off`, `readBytes` reads exactly `w`. -/
theorem readBytes_of_bytesAt {get : Nat → Option UInt8} {w : List UInt8} {off : Nat}
    (h : BytesAt get off w) : readBytes get off w.length = some w := by
  induction w generalizing off with
  | nil => rfl
  | cons x xs ih =>
    obtain ⟨hx, hxs⟩ := bytesAt_cons.mp h
    simp [readBytes, hx, ih hxs]

/-- What `readBytes` returns sits at `off` and has the requested length. -/
theorem bytesAt_of_readBytes {get : Nat → Option UInt8} {k off : Nat} {w : List UInt8}
    (h : readBytes get off k = some w) : BytesAt get off w ∧ w.length = k := by
  induction k generalizing off w with
  | zero => simp [readBytes] at h; subst h; exact ⟨fun i hi => absurd hi (by simp), rfl⟩
  | succ k ih =>
    simp only [readBytes, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def,
      Option.some.injEq] at h
    obtain ⟨x, hx, xs, hxs, rfl⟩ := h
    obtain ⟨hb, hl⟩ := ih hxs
    exact ⟨bytesAt_cons.mpr ⟨hx, hb⟩, by simp [hl]⟩

/-- Every nonce bound is below $256^8$, so an in-range nonce fits its eight bytes. -/
theorem bound_lt_word (g : GrindBits) : g.bound < 256 ^ nonceBytes := by
  have := g.le
  unfold GrindBits.bound
  unfold maxGrindBits at this
  calc 2 ^ (g.bits + 7) ≤ 2 ^ 32 := Nat.pow_le_pow_right (by decide) (by omega)
    _ < 256 ^ nonceBytes := by decide

/-- The reader accepts every encoding: at `off`, the bytes of `writeNonce g n` read back as `n`,
ending right after them. -/
theorem readNonce_writeNonce {get : Nat → Option UInt8} {g : GrindBits} {n : Nat}
    {w : List UInt8} {off : Nat} (hw : writeNonce g n = some w) (hb : BytesAt get off w) :
    readNonceAt get g off = .ok (n, off + w.length) := by
  unfold writeNonce at hw
  split at hw
  · rename_i hn
    simp only [Option.some.injEq] at hw
    subst hw
    have hr := readBytes_of_bytesAt hb
    rw [length_leBytes] at hr
    have hv := leValue_leBytes (Nat.lt_trans hn (bound_lt_word g))
    simp [readNonceAt, hr, hv, hn, length_leBytes]
  · simp at hw

/-- The reader accepts only encodings: a successful read at `off` returns a value `n` whose
encoding `writeNonce g n` is exactly the bytes it consumed. -/
theorem writeNonce_of_readNonce {get : Nat → Option UInt8} {g : GrindBits} {off n c : Nat}
    (h : readNonceAt get g off = .ok (n, c)) :
    ∃ w, writeNonce g n = some w ∧ BytesAt get off w ∧ c = off + w.length := by
  unfold readNonceAt at h
  split at h
  · simp at h
  · rename_i w hw
    split at h
    · rename_i hlt
      simp only [Except.ok.injEq, Prod.mk.injEq] at h
      obtain ⟨rfl, rfl⟩ := h
      obtain ⟨hb, hl⟩ := bytesAt_of_readBytes hw
      refine ⟨w, ?_, hb, by rw [hl]⟩
      simp only [writeNonce, hlt, ite_true]
      rw [← hl, leBytes_leValue]
    · simp at h

end BinaryJoltQed.Verifier.Decode
