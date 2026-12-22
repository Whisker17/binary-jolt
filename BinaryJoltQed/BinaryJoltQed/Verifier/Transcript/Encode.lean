import CompPoly.Fields.Binary.BF128Ghash.Arithmetic

/-!
# Transcript messages and their byte encodings

The messages of the binary verifier's transcript that Lean encodes, and their bytes
(`crates/binary-jolt-verifier/src/transcript/session.rs::Payload`,
`crates/binary-jolt-verifier/src/transcript/session.rs::Word::encode`,
`crates/binary-jolt-verifier/src/transcript/session.rs::ProtocolTag::encode`,
`crates/binary-jolt-verifier/src/transcript/session.rs::Digest256::encode`,
`crates/binary-jolt-verifier/src/transcript/session.rs::Fields128::encode`,
`crates/binary-jolt-verifier/src/transcript/session.rs::PaddedBytes::encode`,
`crates/binary-jolt-verifier/src/transcript/session.rs::absorb` and
`crates/jolt-transcript/src/codec.rs::TAG_BYTES`,
`crates/jolt-transcript/src/codec.rs::word_padding`,
`crates/jolt-transcript/src/codec.rs::protocol_tag`). `Msg` has five of Rust's six payload kinds:
protocol tags, words, 256-bit digests, `F128` arrays and padded byte strings. It has no
`Integers128` (`crates/binary-jolt-verifier/src/transcript/session.rs::Integers128::encode`).
`ProtocolTag` is Rust's whole inventory (`ProtocolTag::ALL`), the `continuation` and
`advised-exec` tags. The native execution schedule absorbs no tag. Every encoding is a
whole number of 8-byte words, and the transcript adds no framing of its own between messages.
The encodings are these:

- a protocol tag is its ASCII name zero-padded to 32 bytes (`protocol_tag`,
  `codec.rs::protocol_tag`);
- a word is one little-endian `u64` (`Word`, `session.rs::Word`, `session.rs::Word::new`,
  `session.rs::Word::encode`);
- a 256-bit digest is its 32 raw bytes (`Digest256`, `session.rs::Digest256`,
  `session.rs::Digest256::encode`);
- a field array is each `F128` as the 16 little-endian bytes of its `u128` coefficient vector
  (`Fields128`, `session.rs::Fields128`, `session.rs::Fields128::new`,
  `session.rs::Fields128::encode`), which is `ConcreteBF128Ghash.toBitVec` read as an integer;
- a padded byte string is its length as a little-endian `u64`, the body, then zeros to the next
  word (`PaddedBytes`, `session.rs::PaddedBytes`, `session.rs::PaddedBytes::new`,
  `session.rs::PaddedBytes::encode`, `session.rs::PaddedBytes::write_into`).

The range checks Rust makes when it builds a message (`Word::new`, `Fields128::new`,
`PaddedBytes::new`) belong to whoever builds the message; `PaddedBytes.checked` is the one the
statement instance needs.
-/

namespace BinaryJoltQed.Verifier.Transcript

/-- The transcript field, CompPoly's GHASH field (Rust `F128`). -/
abbrev F128 := BF128Ghash.ConcreteBF128Ghash

/-- The 8 little-endian bytes of a word. -/
def le64 (w : UInt64) : ByteArray :=
  ⟨(Array.range 8).map fun i => (w >>> (8 * i).toUInt64).toUInt8⟩

/-- The four little-endian bytes of a `u32`, with one shift and narrowing per byte. -/
def le32 (w : UInt32) : ByteArray :=
  ⟨(Array.range 4).map fun i => (w >>> (8 * i).toUInt32).toUInt8⟩

/-- `FORMAT_EPOCH` (`crates/binary-jolt-verifier/src/format.rs::FORMAT_EPOCH`), the one constant
that the proof prefix reader (`Decode.readPrefix`), the prefix writer (`Decode.Header.encode`) and
the session id (`idForDomain` of `Verifier/Transcript/Session.lean`) all read. Reading it takes
constant time. -/
def formatEpoch : UInt32 := 1

/-- The little-endian integer of `len` bytes of `b` from offset `off`. -/
def readLE (b : ByteArray) (off len : Nat) : Nat :=
  (List.range len).foldl (fun acc i => acc + (b[off + i]!.toNat <<< (8 * i))) 0

/-- The 16 little-endian bytes of an `F128` coefficient vector (Rust `to_raw().to_le_bytes()`). -/
def le128 (x : F128) : ByteArray :=
  let n := x.toBitVec.toNat
  ⟨(Array.range 16).map fun i => (n >>> (8 * i)).toUInt8⟩

/-- The `F128` whose coefficient vector is the little-endian `u128` of the 16 bytes of `b` from
offset `off` (Rust `F128::from_bytes_le_checked`,
`crates/jolt-algebra/src/binary/f128.rs::from_bytes_le_checked`; every 16-byte string decodes). -/
def ofLE128 (b : ByteArray) (off : Nat) : F128 :=
  BF128Ghash.ofBitVec (BitVec.ofNat 128 (readLE b off 16))

/-- Zero bytes that pad `n` bytes to the next word (`word_padding`,
`crates/jolt-transcript/src/codec.rs::word_padding`). -/
def wordPadding (n : Nat) : Nat := (8 - n % 8) % 8

/-- The ASCII `name` zero-padded to a 32-byte tag (`protocol_tag`,
`crates/jolt-transcript/src/codec.rs::protocol_tag`). Rust checks the name length when it
evaluates the constant. Lean's caller proves the bound. Encoding takes constant time because
the name and its padding total 32 bytes. -/
def tagBytes (name : String) (_h : name.toUTF8.size ≤ 32) : ByteArray :=
  let raw := name.toUTF8
  raw ++ ⟨Array.replicate (32 - raw.size) 0⟩

/-- A tag is 32 bytes. -/
theorem size_tagBytes (name : String) (h : name.toUTF8.size ≤ 32) :
    (tagBytes name h).size = 32 := by
  simp only [tagBytes, ByteArray.size_append]
  change name.toUTF8.size + (Array.replicate (32 - name.toUTF8.size) (0 : UInt8)).size = 32
  rw [Array.size_replicate]
  omega

/-- The protocol tags (`ProtocolTag`,
`crates/binary-jolt-verifier/src/transcript/session.rs::ProtocolTag`,
`crates/binary-jolt-verifier/src/transcript/session.rs::ProtocolTag::ALL`). A continuation block
and an advised execution absorb one each. -/
inductive ProtocolTag where
  | continuation
  | advisedExecution
  deriving DecidableEq, Repr, Inhabited

/-- The tag's fixed name (`ProtocolTag::bytes`,
`crates/binary-jolt-verifier/src/transcript/session.rs::ProtocolTag::bytes`), selected by one
match. -/
def ProtocolTag.name : ProtocolTag → String
  | .continuation => "binary-jolt/continuation/v1"
  | .advisedExecution => "binary-jolt/advised-exec/v1"

/-- Every tag name fits in 32 bytes. -/
theorem ProtocolTag.name_size (t : ProtocolTag) : t.name.toUTF8.size ≤ 32 := by
  cases t <;> decide

/-- The tag's 32 bytes, from one name lookup and one constant-time `tagBytes` call. -/
def ProtocolTag.bytes (t : ProtocolTag) : ByteArray := tagBytes t.name t.name_size

/-- One absorbed message. -/
inductive Msg where
  /-- A protocol tag. -/
  | tag (t : ProtocolTag)
  /-- One little-endian `u64`. -/
  | word (w : UInt64)
  /-- A 256-bit digest, raw. -/
  | digest (d : Vector UInt8 32)
  /-- Field elements, 16 little-endian bytes each. -/
  | fields (xs : Array F128)
  /-- A byte string with its own length word and zero padding. -/
  | paddedBytes (body : ByteArray)
  deriving Inhabited

/-- `PaddedBytes`: the length as a little-endian `u64`, the body, zeros to the next word. -/
def paddedEncoding (body : ByteArray) : ByteArray :=
  le64 body.size.toUInt64 ++ body ++ ⟨Array.replicate (wordPadding body.size) 0⟩

/-- The bytes of a message. -/
def Msg.encode : Msg → ByteArray
  | .tag t => t.bytes
  | .word w => le64 w
  | .digest d => ⟨d.toArray⟩
  | .fields xs => xs.foldl (fun acc x => acc ++ le128 x) ByteArray.empty
  | .paddedBytes body => paddedEncoding body

/-- Rejections of a message builder (Rust `PayloadError`). -/
inductive PayloadError where
  /-- A word above its maximum (`PayloadError::WordRange`). -/
  | wordRange
  /-- A byte string or field array of the wrong length (`PayloadError::Length`). -/
  | length
  deriving DecidableEq, Repr, Inhabited

/-- `Word::new` (`crates/binary-jolt-verifier/src/transcript/session.rs::Word::new`): `value` if it
is at most `maximum`. -/
def checkedWord (value maximum : UInt64) : Except PayloadError Msg :=
  if value ≤ maximum then .ok (.word value) else .error .wordRange

/-- `PaddedBytes::new` (`crates/binary-jolt-verifier/src/transcript/session.rs::PaddedBytes::new`):
`body` if its length is at most `maximum`. Rust's second condition, that the padded length does not
overflow `usize`, cannot fail for a `ByteArray` of this length. -/
def PaddedBytes.checked (body : ByteArray) (maximum : UInt64) : Except PayloadError Msg :=
  if body.size ≤ maximum.toNat then .ok (.paddedBytes body) else .error .length

end BinaryJoltQed.Verifier.Transcript

/-! ### Epoch-1 constants -/

namespace BinaryJoltQed.Verifier.Transcript.Epoch1

/-- `FORMAT_EPOCH` of the epoch-1 wire format. The prefix reader, the prefix writer and the
session id switch to it together with their test vectors.
`crates/binary-jolt-verifier/src/format.rs::FORMAT_EPOCH` -/
def formatEpoch : UInt32 := 1

/-- The epoch-1 name of a protocol tag.
`crates/binary-jolt-verifier/src/transcript/session.rs::ProtocolTag::bytes` -/
def tagName : ProtocolTag → String
  | .continuation => "binary-jolt/continuation/v1"
  | .advisedExecution => "binary-jolt/advised-exec/v1"

/-- Every epoch-1 tag name fits in 32 bytes. -/
theorem tagName_size (t : ProtocolTag) : (tagName t).toUTF8.size ≤ 32 := by
  cases t <;> decide

/-- The 32 bytes of an epoch-1 tag. -/
def protocolTagBytes (t : ProtocolTag) : ByteArray := tagBytes (tagName t) (tagName_size t)

end BinaryJoltQed.Verifier.Transcript.Epoch1
