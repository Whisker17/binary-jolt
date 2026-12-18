import BinaryJoltQed.Verifier.Defs.HashSuite
import BinaryJoltQed.Verifier.Transcript.Duplex
import BinaryJoltQed.Verifier.Transcript.Encode
import BinaryJoltQed.Bytecode.Table.Configuration

/-!
# The session id and the statement instance

The binary verifier's initial transcript is `VerifierState::new(id, instance, [])`
(`crates/binary-jolt-verifier/src/transcript/session.rs::BinaryJoltVerifierTranscript::from_session`):
the duplex initialized with the 32-byte session id
(`crates/binary-jolt-transcript/src/lane.rs::init`), then the instance bytes absorbed as one message
(`VerifierState::new` of the crates.io crate `spongefish` 0.8.0, `src/narg_verifier.rs:329-345`).
The proof carries no NARG bytes. This module computes the SHAKE128 session id and the public
statement instance, and `preamble` is the resulting state. Stage programs do not start from it:
Rust's verifier first runs the commitment scheme's `verify_commit` (`verifyCommit` in
`Verifier/Commitment/Interface.lean`), which absorbs the commitment, and the first stage,
Spartan outer, starts from the state after that (`Tests/Verifier/Stages/SpartanOuter.lean`).

- The session id (`Identity::id_for_domain`, `session.rs::id_for_domain`) is the first 32 bytes of
  SHAKE128 of the domain name, the format epoch `FORMAT_EPOCH` as a little-endian `u32`
  (`crates/binary-jolt-verifier/src/format.rs::FORMAT_EPOCH`), and four little-endian words: the
  hash suite's session word (0 for SHA3-256, 1 for Keccak-256), `Configuration::profile_word`
  (`1 + bits`, `crates/binary-jolt-arith/src/configuration.rs::Configuration::profile_word`, so 1
  for `RV64I`), the program mode (0 public, 1 committed) and the parameter set. SHAKE128 is VCVio's
  `VCVio.Algorithms.Keccak.shake128`.
- The instance (`statement_instance`,
  `crates/binary-jolt-verifier/src/transcript.rs::statement_instance`) is `log_T`,
  `log_K_bytecode`, `log_K_ram`, the lowest address and the entry PC, the 18 memory-layout words
  (`memory_layout_words`, `transcript.rs::memory_layout_words`), the inputs and outputs as padded
  byte strings bounded by the layout's maximum sizes, the panic bit, the program digest,
  `final_pc`, the registration digest when the configuration enables neither M nor Xbigint and
  the row has one, and the record words
  (`PayloadBuffer::push_records`, `transcript.rs::PayloadBuffer::push_records`). It absorbs no
  protocol tag. Continuations are out of scope. For an integer or bigint placement, Rust binds the
  registration digest outside the instance:
  `crates/binary-jolt-verifier/src/bitz/placement.rs::commit_preamble` absorbs it after the
  preamble, with the placement domain and digest. This module does not model that step.
-/

namespace BinaryJoltQed.Verifier.Transcript

/-- Rust `ProgramMode`, whose discriminant is the session word. -/
inductive ProgramMode where
  | «public»
  | committed
  deriving DecidableEq, Repr, Inhabited

/-- The session word of a program mode. -/
def ProgramMode.word : ProgramMode → UInt64
  | .public => 0
  | .committed => 1

/-- An admitted configuration, mode and parameter set (Rust `Identity`,
`crates/binary-jolt-verifier/src/transcript/session.rs::Identity`). -/
structure Identity where
  /-- `Configuration::profile_word`: `1 + bits` of the configuration's add-on mask. -/
  profileWord : UInt64
  /-- Public or committed program. -/
  mode : ProgramMode
  /-- The commitment parameter set. -/
  parameterSet : UInt8
  deriving Inhabited

/-- `Configuration::profile_word`: one plus the add-on mask
(`crates/binary-jolt-arith/src/configuration.rs::Configuration::profile_word`). The mask is below
64, so the sum does not wrap. Cost: one mask computation from the six add-on flags and one
addition. -/
def _root_.BinaryJoltQed.Bytecode.Configuration.profileWord (c : Bytecode.Configuration) : UInt64 :=
  1 + c.mask.toUInt64

/-- `Configuration::RV64I.profile_word()`: the empty add-on mask. Cost: one `profileWord`. -/
def rv64iProfileWord : UInt64 := Bytecode.Configuration.rv64i.profileWord

/-- The `RV64I` profile word is 1. -/
theorem rv64iProfileWord_eq : rv64iProfileWord = 1 := by decide

/-- The session domains whose id takes the caller's identity
(`crates/binary-jolt-verifier/src/transcript/session.rs::session_id`,
`crates/binary-jolt-verifier/src/transcript/session.rs::snapshot_certificate_session_id`). The
snapshot commit session takes a fixed identity; `snapshotCommitSessionId` is its id. -/
inductive SessionDomain where
  /-- A proof's session (`session_id(false)`). -/
  | transcript
  /-- A static-key session (`session_id(true)`). -/
  | staticKey
  /-- A snapshot certificate session (`snapshot_certificate_session_id`). -/
  | snapshotCert
  deriving DecidableEq, Repr

/-- The literal domain name, selected by one match. -/
def SessionDomain.name : SessionDomain → String
  | .transcript => "binary-jolt/transcript/v1"
  | .staticKey => "binary-jolt/static-key/v1"
  | .snapshotCert => "binary-jolt/snapshot-cert/v1"

/-- `formatEpoch` (`Verifier/Transcript/Encode.lean`) as the four little-endian bytes that the
session id hashes after the domain (`crates/binary-jolt-verifier/src/format.rs::FORMAT_EPOCH`,
absorbed by `crates/binary-jolt-verifier/src/transcript/session.rs::id_for_domain`). Encoding
takes one constant-time `le32` call. -/
def formatEpochBytes : ByteArray := le32 formatEpoch

/-- `Identity::id_for_domain`
(`crates/binary-jolt-verifier/src/transcript/session.rs::id_for_domain`): the session id of
`domain` under `id` and `suite`, the SHAKE128 hash of the domain, the format epoch and four words.
Cost: one
SHAKE128 of $|\mathit{domain}| + 36$ bytes, that is $\lfloor(|\mathit{domain}| + 36)/168\rfloor + 1$
Keccak-f permutations to absorb and none more to squeeze 32 bytes. -/
private def idForDomain (domain : String) (suite : HashSuite) (id : Identity) : ByteArray :=
  VCVio.Algorithms.Keccak.shake128
    (domain.toUTF8 ++ formatEpochBytes ++ le64 suite.sessionWord ++ le64 id.profileWord ++
      le64 id.mode.word ++ le64 id.parameterSet.toUInt64) 32

/-- The session id of `domain` under the caller's identity `id` and hash suite `suite`, by
default SHA3-256 (`session_id` and `snapshot_certificate_session_id`,
`crates/binary-jolt-verifier/src/transcript/session.rs::session_id`,
`crates/binary-jolt-verifier/src/transcript/session.rs::snapshot_certificate_session_id`; Rust
sets the suite with
`crates/binary-jolt-verifier/src/transcript/session.rs::Identity::with_hash_suite`). -/
def sessionId (domain : SessionDomain) (id : Identity) (suite : HashSuite := .sha3) :
    ByteArray :=
  idForDomain domain.name suite id

/-- `Identity::snapshot_commit_session_id`
(`crates/binary-jolt-verifier/src/transcript/session.rs::snapshot_commit_session_id`): the snapshot
commit session, always under `(RV64I, committed, parameter set 1)` and SHA3-256, whatever the
proof's identity and suite. -/
def snapshotCommitSessionId : ByteArray :=
  idForDomain "binary-jolt/snapshot/v1" .sha3 ⟨rv64iProfileWord, .committed, 1⟩

/-- Rust `MemoryLayout`, the 18 fields in the order the instance absorbs them
(`memory_layout_words`, `crates/binary-jolt-verifier/src/transcript.rs::memory_layout_words`). -/
structure MemoryLayout where
  programSize : UInt64
  maxTrustedAdviceSize : UInt64
  trustedAdviceStart : UInt64
  trustedAdviceEnd : UInt64
  maxUntrustedAdviceSize : UInt64
  untrustedAdviceStart : UInt64
  untrustedAdviceEnd : UInt64
  maxInputSize : UInt64
  maxOutputSize : UInt64
  inputStart : UInt64
  inputEnd : UInt64
  outputStart : UInt64
  outputEnd : UInt64
  stackSize : UInt64
  stackEnd : UInt64
  heapSize : UInt64
  heapEnd : UInt64
  ioEnd : UInt64
  deriving Inhabited

/-- The 18 layout words in instance order. -/
def MemoryLayout.words (m : MemoryLayout) : List UInt64 :=
  [m.programSize, m.maxTrustedAdviceSize, m.trustedAdviceStart, m.trustedAdviceEnd,
    m.maxUntrustedAdviceSize, m.untrustedAdviceStart, m.untrustedAdviceEnd, m.maxInputSize,
    m.maxOutputSize, m.inputStart, m.inputEnd, m.outputStart, m.outputEnd, m.stackSize,
    m.stackEnd, m.heapSize, m.heapEnd, m.ioEnd]

/-- One declared record type of the proof header (`RecordEntry`,
`crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordEntry`): the type id, the
declared capacity, and the live count. Every record type except the two Keccak partitions carries
a live count, including the straddle and binary multiplication classes
(`crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordType::has_count`). -/
structure RecordEntry where
  /-- `RecordType::id`. -/
  id : UInt8
  /-- The declared capacity. -/
  capacity : UInt32
  /-- The live count, `none` exactly for a Keccak partition. -/
  count : Option UInt32
  deriving Inhabited

/-- The statement words of a record list (`RecordEntries::statement_words`,
`crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordEntries::statement_words`,
`crates/binary-jolt-arith/src/family/capacity/entries.rs::StatementWords::next`): the number of
entries, then for each entry `id | (capacity << 8)` followed by its count when present. -/
def recordWords (records : List RecordEntry) : List UInt64 :=
  records.length.toUInt64 :: records.flatMap fun r =>
    (r.id.toUInt64 ||| (r.capacity.toUInt64 <<< (8 : UInt64))) :: r.count.toList.map UInt32.toUInt64

/-- The public data the instance binds after admission. The proof header supplies the
trace and RAM exponents and the record entries. Program metadata supplies the entry PC for a
single execution.
`crates/binary-jolt-verifier/src/transcript.rs::statement_instance` -/
structure PublicInstance where
  logT : UInt64
  logKBytecode : UInt64
  logKRam : UInt64
  lowestAddress : UInt64
  entryPc : UInt64
  memoryLayout : MemoryLayout
  inputs : ByteArray
  outputs : ByteArray
  panic : Bool
  programDigest : Vector UInt8 32
  finalPc : UInt64
  /-- The registration digest that the instance absorbs. It must be `none` when the
  configuration enables M or Xbigint, since `statement_instance` absorbs the digest only when
  neither is enabled. For those placements
  `crates/binary-jolt-verifier/src/bitz/placement.rs::commit_preamble` binds it. -/
  registrationDigest : Option (Vector UInt8 32)
  /-- The declared record entries in type order (`CheckedInputs::records`). -/
  records : List RecordEntry
  deriving Inhabited

/-- The bytes of a message list, concatenated (`PayloadBuffer`,
`crates/binary-jolt-verifier/src/transcript/session.rs::PayloadBuffer`,
`crates/binary-jolt-verifier/src/transcript/session.rs::PayloadBuffer::new`,
`crates/binary-jolt-verifier/src/transcript/session.rs::push`,
`crates/binary-jolt-verifier/src/transcript/session.rs::PayloadBuffer::encode`). -/
def encodeAll (msgs : List Msg) : ByteArray :=
  msgs.foldl (fun acc m => acc ++ m.encode) ByteArray.empty

-- CHECK: crates/binary-jolt-verifier/src/transcript.rs::statement_instance still
-- absorbs the trace exponent and entry PC as the first and fifth words.
/-- The instance messages (`statement_instance`,
`crates/binary-jolt-verifier/src/transcript.rs::statement_instance`, public program without
continuation). Fails as Rust does when the inputs or outputs exceed the layout's maximum sizes.
-/
def PublicInstance.messages (s : PublicInstance) : Except PayloadError (List Msg) := do
  let inputs ← PaddedBytes.checked s.inputs s.memoryLayout.maxInputSize
  let outputs ← PaddedBytes.checked s.outputs s.memoryLayout.maxOutputSize
  let words := [s.logT, s.logKBytecode, s.logKRam, s.lowestAddress, s.entryPc] ++
    s.memoryLayout.words
  pure (words.map Msg.word ++
    [inputs, outputs, .word (if s.panic then 1 else 0), .digest s.programDigest, .word s.finalPc] ++
    s.registrationDigest.toList.map Msg.digest ++ (recordWords s.records).map Msg.word)

/-- The instance bytes. -/
def PublicInstance.bytes (s : PublicInstance) : Except PayloadError ByteArray :=
  encodeAll <$> s.messages

/-- The initial transcript of a proof under hash suite `suite`, by default SHA3-256: the duplex
initialized with the session id, with the statement instance absorbed. -/
def preamble (id : Identity) (s : PublicInstance) (suite : HashSuite := .sha3) :
    Except PayloadError Duplex := do
  let inst ← s.bytes
  pure ((Duplex.init (sessionId .transcript id suite)).absorb inst)

end BinaryJoltQed.Verifier.Transcript
