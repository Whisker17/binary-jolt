import BinaryJoltQed.Verifier.Decode

/-!
# Header and nonce decoding tests

`#guard` tests of the nonce reader `readNonce` and of `header`. The nonce cases are Rust's
(`crates/binary-jolt-verifier/src/native_nonce.rs::canonical_bounded_word_vectors`,
`crates/binary-jolt-verifier/src/native_nonce.rs::malformed_nonce_does_not_consume_input`,
`crates/binary-jolt-verifier/src/native_nonce.rs::nonce_truncation_is_distinct_from_bound_failure`):
the canonical little-endian words at difficulty 25, the largest nonce and the bound at every
difficulty from 1 to 25, the short encodings behind a one-byte prefix, the out-of-range word, and
the `usize::MAX` start offset. Rust has no unit vectors for a whole header, so the header cases
start from hand-written wire bytes, checked against both `header` and `Header.encode`, then
round-trip headers through `Header.encode`, and check that each field fails with Rust's error: the
format prefix (`crates/binary-jolt-verifier/src/format.rs::read_epoch`, and `ProofKind::inspect`
and `ProofKind::read`, which the macro `format.rs::kinds` generates), the exponents
(`crates/binary-jolt-verifier/src/proof.rs::read_trace_exponent`,
`crates/binary-jolt-verifier/src/proof.rs::Cursor::ram_exponent`), the record
block (`crates/binary-jolt-verifier/src/format.rs::RecordBlock::read_checked`), `final_pc`
(`crates/binary-jolt-verifier/src/proof.rs::Cursor::word`), the
padding (`crates/binary-jolt-verifier/src/proof/execution_header/stream.rs::padded`) and the
commitment (`crates/binary-jolt-verifier/src/commitment.rs::BitsCommitmentScheme::read_stream_commitment`,
`crates/binary-jolt-verifier/src/proof/tests/envelope.rs::native_rejects_a_truncated_commitment_at_its_offset`),
including Rust's unknown kinds and foreign epoch.
-/

namespace BinaryJoltQed.Tests.Verifier

open BinaryJoltQed.Verifier.Decode BinaryJoltQed.Verifier.Transcript

/-- The error of a failed decode. -/
def errorOf {α : Type} : Except DecodeError α → Option DecodeError
  | .error e => some e
  | .ok _ => none

/-- Difficulty 25, Rust's `GrindBits::new(25)`. -/
def g25 : GrindBits := ⟨25, by decide, by decide⟩

/-- Reads a nonce from a byte list at `off`. -/
def readList (bytes : List UInt8) (g : GrindBits) (off : Nat) : Except DecodeError (Nat × Nat) :=
  readNonce ⟨bytes.toArray⟩ g off

/-! ## Nonces -/

/-- The nonces of `canonical_bounded_word_vectors`
(`crates/binary-jolt-verifier/src/native_nonce.rs::canonical_bounded_word_vectors`). -/
def canonicalVectors : List Nat := [0, 1, 127, 128, 255, 16383, 16384, 4294967295]

-- Each nonce is written as its little-endian `u64` and read back to the end.
#guard canonicalVectors.all fun n =>
  let w := (le64 n.toUInt64).toList
  writeNonce g25 n == some w && (readList w g25 0).toOption == some (n, 8)

-- Every difficulty: the largest nonce round-trips and the bound has no encoding
-- (`crates/binary-jolt-verifier/src/native_nonce.rs::canonical_bounded_word_vectors`; Rust skips
-- the bound at 25, where it exceeds `u32`).
#guard (List.range' 1 25).all fun b =>
  match GrindBits.new? b with
  | none => false
  | some g =>
    match writeNonce g (g.bound - 1) with
    | none => false
    | some w => (readList w g 0).toOption == some (g.bound - 1, w.length) &&
        writeNonce g g.bound == none

-- `malformed_nonce_does_not_consume_input`
-- (`crates/binary-jolt-verifier/src/native_nonce.rs::malformed_nonce_does_not_consume_input`):
-- behind the byte `0x42`, each encoding is shorter than a word and fails at offset 1 with
-- `Truncated`.
#guard [[], [0x80], [0x80, 0], [0x81, 0], [0x80, 0x80, 0], [0xff, 0xff, 0xff, 0xff, 0x10],
    [0xff, 0xff, 0xff, 0xff, 0x8f], [0x80, 0x80, 0x80, 0x80, 0x80, 1]].all fun (w : List UInt8) =>
  errorOf (readList (0x42 :: w) g25 1) == some .truncated

-- Two bytes at difficulty 1 are short, and the word 256 is at its bound $2^8$.
#guard (GrindBits.new? 1).any fun g => errorOf (readList [0x80, 2] g 0) == some .truncated
#guard (GrindBits.new? 1).any fun g =>
  errorOf (readList (le64 256).toList g 0) == some .proofShape

-- A start offset of `usize::MAX` on empty input
-- (`crates/binary-jolt-verifier/src/native_nonce.rs::malformed_nonce_does_not_consume_input`), and
-- past the end of nonempty input.
#guard errorOf (readList [] g25 (2 ^ 64 - 1)) == some .truncated
#guard errorOf (readList [0, 1] g25 (2 ^ 64 - 1)) == some .truncated

-- One word is read, leaving the ninth byte.
#guard (readList (List.replicate 9 0) g25 0).toOption == some (0, 8)

#guard (GrindBits.new? 0).isNone && (GrindBits.new? 26).isNone

-- `nonce_truncation_is_distinct_from_bound_failure`
-- (`crates/binary-jolt-verifier/src/native_nonce.rs::nonce_truncation_is_distinct_from_bound_failure`,
-- `crates/binary-jolt-keccak/src/nonce.rs::read`, `crates/binary-jolt-verifier/src/native_nonce.rs::read_checked`).
#guard errorOf (readList [] g25 0) == some .truncated
#guard errorOf (readList [0x80] g25 0) == some .truncated
#guard errorOf (readList (List.replicate 8 0xff) g25 0) == some .proofShape

/-! ## Header -/

/-- The format prefix of a native proof: the magic `BJPF`, epoch 1 as a little-endian `u32`, and
the kind `RegisteredNative = 2`, followed by the registration digest. -/
def nativePrefix : List UInt8 :=
  [0x42, 0x4a, 0x50, 0x46, 1, 0, 0, 0, 2] ++ transparentRegistration.toList

/-- A 32-byte commitment, bytes `0xa0` to `0xbf`. -/
def commitmentWire : List UInt8 := (List.range 32).map fun i => (0xa0 + i).toUInt8

/-- A hand-written header: the native prefix, `log_T = 10`, `log_K_ram = 20`, no records,
`final_pc = 0x0102030405060708`, four padding bytes and the commitment, every multi-byte field
little-endian. -/
def wire : List UInt8 :=
  nativePrefix ++ [10, 20, 0, 0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01, 0, 0, 0, 0] ++
    commitmentWire

#guard wire.length == headerBytes + commitmentBytes
#guard (match header ⟨wire.toArray⟩ with
  | .ok (h, off) => h.logT == 10 && h.logKRam == 20 && h.finalPc == 0x0102030405060708 &&
      h.commitment.toList == commitmentWire && off == 88
  | .error _ => false)
#guard (Header.encode ⟨10, 20, 0x0102030405060708, ⟨commitmentWire.toArray⟩⟩
    transparentRegistration).toList == wire

-- `native_payload_has_no_inner_version_byte`
-- (`crates/binary-jolt-verifier/src/proof/tests/envelope.rs::native_payload_has_no_inner_version_byte`):
-- the payload starts with the trace and RAM exponents and the record count right after the digest.
#guard (Header.encode ⟨10, 5, 0x80000000, .empty⟩ transparentRegistration).toList.take 44 ==
  nativePrefix ++ [10, 5, 0]

-- Bytes after the commitment are left for the body.
#guard (match header ⟨(wire ++ [9, 9]).toArray⟩ with
  | .ok (h, off) => h.commitment.toList == commitmentWire && off == 88
  | .error _ => false)

-- Kind bytes outside the kinds, from Rust's
-- `native_envelope_rejects_invalid_kinds_and_overflowed_scheme_lengths`
-- (`crates/binary-jolt-verifier/src/proof/tests/envelope.rs::native_envelope_rejects_invalid_kinds_and_overflowed_scheme_lengths`).
#guard [(0 : UInt8), 1, 255].all fun k =>
  errorOf (header ⟨(nativePrefix.set 8 k ++ [10, 20]).toArray⟩) == some (.unknownKind k)

-- A known kind other than `RegisteredNative`, as `every_kind_rejects_a_kind_outside_its_trusted_route`
-- (`crates/binary-jolt-verifier/src/proof/tests/envelope.rs::every_kind_rejects_a_kind_outside_its_trusted_route`)
-- sets it, and every other kind.
#guard (List.range' 3 5).all fun k =>
  errorOf (header ⟨(nativePrefix.set 8 k.toUInt8 ++ [10, 20]).toArray⟩) ==
    some (.disallowedKind k.toUInt8)

-- Epoch 37 in the low byte, as `every_kind_rejects_a_wrong_epoch_before_allocation`
-- (`crates/binary-jolt-verifier/src/proof/tests/envelope.rs::every_kind_rejects_a_wrong_epoch_before_allocation`)
-- sets it, and a nonzero high byte, as `native_cross_epoch_precedes_commitment`
-- (`crates/binary-jolt-verifier/src/proof/tests/envelope.rs::native_cross_epoch_precedes_commitment`)
-- sets it.
#guard errorOf (header ⟨(nativePrefix.set 4 37 ++ [10, 20]).toArray⟩) == some (.wrongEpoch 37)
#guard errorOf (header ⟨(nativePrefix.set 7 1 ++ [10, 20]).toArray⟩) == some (.wrongEpoch 0x01000001)
-- A wrong magic, and a prefix cut short in each of its three fields, which Rust reports at the
-- start of that field
-- (`crates/binary-jolt-verifier/src/proof/execution_header/stream.rs::format_error`).
#guard errorOf (header ⟨(nativePrefix.set 0 0x41 ++ [10, 20]).toArray⟩) == some .wrongMagic
#guard [(0, 0), (3, 0), (4, 4), (7, 4), (8, 8)].all fun (n, offset) =>
  errorOf (header ⟨(nativePrefix.take n).toArray⟩) == some (.prefixTruncated offset)

/-- A header with the commitment `commitmentWire`. -/
def sample : Header := ⟨10, 20, 0x80000124, ⟨commitmentWire.toArray⟩⟩

private def sampleBytes := sample.encode transparentRegistration

/-- The header's fields and end offset, for comparison. -/
def fields : Except DecodeError (Header × Nat) → Option (UInt8 × UInt8 × UInt64 × List UInt8 × Nat)
  | .ok (h, off) => some (h.logT, h.logKRam, h.finalPc, h.commitment.toList, off)
  | .error _ => none

#guard sampleBytes.size == 88
#guard fields (header sampleBytes) == some (10, 20, 0x80000124, commitmentWire, 88)
-- The boundary exponents: `LOG_T_MAX = 31` and `MAX_LOG_K_RAM = 32`.
#guard (fields (header ({ sample with logT := 1, logKRam := 5 }.encode transparentRegistration))).isSome
#guard (fields (header ({ sample with logT := 31, logKRam := 32 }.encode transparentRegistration))).isSome
-- keep: (e) the registered decoder checks the fixture bound before reading the RAM byte. An
-- exponent outside the row's mask is `Descriptor(Dimension("trace"))`, as in
-- `crates/binary-jolt-verifier/src/proof/tests/envelope.rs::registered_trace_ceiling_precedes_allocation`,
-- and one above `LOG_T_MAX` is `TraceExponentTooLarge`.
#guard [(29 : UInt8), 31].all fun traceByte =>
  errorOf (fixtureHeader ⟨(nativePrefix ++ [traceByte]).toArray⟩) ==
    some (.descriptorDimension "trace")
#guard errorOf (fixtureHeader ⟨(nativePrefix ++ [32]).toArray⟩) ==
  some (.traceExponentTooLarge 32)
#guard errorOf (fixtureHeader ⟨(nativePrefix ++ [0]).toArray⟩) == some .dimensions
#guard errorOf (fixtureHeader ⟨(nativePrefix ++ [28]).toArray⟩) == some .truncated

#guard errorOf (header .empty) == some (.prefixTruncated 0)
-- keep: (e) the digest must be complete and match the admitted row before RAM is read.
#guard errorOf (header ⟨(wire.set 9 0).toArray⟩) == some .registrationMismatch
#guard [9, 40, 41].all fun n =>
  errorOf (header ⟨(nativePrefix.take n).toArray⟩) == some .truncated
#guard errorOf (header ⟨(nativePrefix ++ [10]).toArray⟩) == some .truncated
-- keep: (d) the trace byte selects the dimension, and an invalid one fails before RAM.
-- CHECK: crates/binary-jolt-verifier/src/proof.rs::read_trace_exponent checks the proof's
-- exponent before the RAM byte. An in-range exponent needs no second input.
#guard errorOf (header ⟨(nativePrefix ++ [9]).toArray⟩) == some .truncated
#guard fields (header ⟨(wire.set 41 9).toArray⟩) ==
  some (9, 20, 0x0102030405060708, commitmentWire, 88)
#guard errorOf (header ⟨(nativePrefix ++ [0]).toArray⟩) == some .dimensions
#guard [(32 : UInt8), 255].all fun traceByte =>
  errorOf (header ⟨(nativePrefix ++ [traceByte]).toArray⟩) ==
    some (.traceExponentTooLarge traceByte.toNat)
#guard errorOf (header ({ sample with logT := 0 }.encode transparentRegistration)) == some .dimensions
#guard errorOf (header ({ sample with logT := 32 }.encode transparentRegistration)) ==
  some (.traceExponentTooLarge 32)
#guard errorOf (header ({ sample with logKRam := 4 }.encode transparentRegistration)) ==
  some .dimensions
#guard errorOf (header ({ sample with logKRam := 33 }.encode transparentRegistration)) ==
  some .dimensions
-- keep: (e) `RV64I` enables no record type: a missing count byte or entry is `Truncated`, and an
-- entry or a count above `RecordType::COUNT = 68` is `ProofShape`
-- (`crates/binary-jolt-verifier/src/format.rs::RecordBlock::read_checked`).
#guard errorOf (header (sampleBytes.extract 0 43)) == some .truncated
#guard [(1 : UInt8), 30, 68].all fun count =>
  errorOf (header ((sampleBytes.extract 0 44).set! 43 count)) == some .truncated
#guard errorOf (header (sampleBytes.set! 43 1)) == some .proofShape
#guard errorOf (header ((sampleBytes.extract 0 44).set! 43 69)) == some .proofShape
-- `final_pc` cut short.
#guard errorOf (header (sampleBytes.extract 0 50)) == some .truncated
-- keep: (e) the padding to the 8-byte boundary must be present and zero.
#guard [52, 53, 54, 55].all fun n => errorOf (header (sampleBytes.extract 0 n)) == some .truncated
#guard [52, 53, 54, 55].all fun n => errorOf (header (sampleBytes.set! n 1)) == some .proofShape
-- keep: (e) a partial commitment is `Truncated`, as in
-- `native_rejects_a_truncated_commitment_at_its_offset`.
#guard (List.range' 56 32).all fun n => errorOf (header (sampleBytes.extract 0 n)) == some .truncated

/-! ## Record types and the record block -/

-- keep: (d) the 68 epoch-1 types have the ids 0 to 67, `ofId?` inverts `id`, and only the two
-- Keccak partitions omit the live count
-- (`crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordType::from_id`,
-- `crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordType::has_count`).
#guard RecordType.all.map RecordType.id == List.range recordTypeCount
#guard RecordType.all.all fun ty => RecordType.ofId? ty.id == some ty
#guard RecordType.ofId? recordTypeCount == none
#guard (RecordType.all.filter (!·.hasCount)) == [.keccak false, .keccak true]

/-- The record block bytes of `entries`: the entry count, then per entry the id, the capacity and
any live count as little-endian `u32`s
(`crates/binary-jolt-verifier/src/format.rs::RecordBlock::write`). -/
def recordBlock (entries : List RecordEntry) : List UInt8 :=
  entries.length.toUInt8 :: entries.flatMap fun e =>
    e.id :: (le32 e.capacity).toList ++ (e.count.map fun c => (le32 c).toList).getD []

/-- The 68 entries of `record_block_round_trip`
(`crates/binary-jolt-verifier/src/format_tests.rs::record_block_round_trip`): capacity 1 for a
counted non-integer type and `u32::MAX` otherwise, and live count 0 for every counted type. -/
def roundTripEntries : List RecordEntry :=
  RecordType.all.map fun ty =>
    ⟨ty.id.toUInt8, if ty.hasCount && !(ty matches .m _ | .bigint _) then 1 else 0xffffffff,
      if ty.hasCount then some 0 else none⟩

/-- `readRecords` with every type enabled, on a byte list. -/
def readAll (bytes : List UInt8) : Except DecodeError (List RecordEntry × Nat) :=
  readRecords (fun _ => true) ⟨bytes.toArray⟩ 0

/-- The entries and end offset of a successful read, for comparison. -/
def entriesOf : Except DecodeError (List RecordEntry × Nat) →
    Option (List (UInt8 × UInt32 × Option UInt32) × Nat)
  | .ok (es, off) => some (es.map fun e => (e.id, e.capacity, e.count), off)
  | .error _ => none

-- keep: (d) `record_block_round_trip`: the 68 entries take 605 bytes, two Keccak entries of 5
-- bytes and 66 counted entries of 9, the reader stops before a trailing byte, and every proper
-- prefix fails.
#guard (recordBlock roundTripEntries).length == 605
#guard entriesOf (readAll (recordBlock roundTripEntries ++ [42])) ==
  some (roundTripEntries.map fun e => (e.id, e.capacity, e.count), 605)
#guard (List.range 605).all fun n =>
  (errorOf (readAll ((recordBlock roundTripEntries).take n))).isSome

/-- The types of `Configuration::RV64I.with(Addon::M).with(Addon::Xkeccak)`. -/
def mKeccak : RecordType → Bool
  | .keccak _ => true
  | .m _ => true
  | _ => false

-- keep: (e) `record_block_rejects_bad_declarations`
-- (`crates/binary-jolt-verifier/src/format_tests.rs::record_block_rejects_bad_declarations`): a
-- count above 68, an unknown id, a disabled type, a zero capacity, a count above its capacity, and
-- a repeated or decreasing id are each `ProofShape`. A straddle entry without its count is
-- `Truncated`.
#guard [[69], [1, 68], [1, 0, 1, 0, 0, 0], [1, 1, 0, 0, 0, 0], [1, 6, 17, 0, 0, 0, 18, 0, 0, 0],
    [2, 2, 1, 0, 0, 0, 2, 1, 0, 0, 0], [2, 2, 1, 0, 0, 0, 1, 1, 0, 0, 0]].all fun bytes =>
  errorOf (readRecords mKeccak ⟨(bytes : List UInt8).toArray⟩ 0) == some .proofShape
#guard errorOf (readAll [1, 33, 1, 0, 0, 0]) == some .truncated
#guard (match readRecords mKeccak ⟨#[1, 6, 20, 0, 0, 0, 17, 0, 0, 0]⟩ 0 with
  | .ok (es, 10) => recordWords es == [1, 0x1406, 17]
  | _ => false)

end BinaryJoltQed.Tests.Verifier
