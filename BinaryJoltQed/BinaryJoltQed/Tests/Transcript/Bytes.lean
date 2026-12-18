import BinaryJoltQed.Tests.Transcript.Vectors

/-!
# Byte-level transcript tests

`#guard` tests that replay values of `Tests/Transcript/Vectors.lean` with raw absorbs and
squeezes of the duplex (`crates/binary-jolt-transcript/src/lane.rs::LaneKeccak`,
`crates/binary-jolt-transcript/src/lane.rs::LaneKeccak::absorb`,
`crates/binary-jolt-transcript/src/lane.rs::LaneKeccak::squeeze`): the session ids, among them the
two snapshot session ids of `snapshot_identity_literal_preimage_vectors` and the Keccak-suite
proof session; the 768 session ids of the identity grid against their SHA3-256 digest; the native
response; the statement fixture's
instance against its digest, its preamble against its response, and the rejection of inputs
above the layout maximum; and every duplex state of the five scheduled rounds and the eleven
`device_pow` rows. No proof-of-work verdict and no
field draw is tested here; `Tests/Transcript/Programs.lean` tests those.
-/

namespace BinaryJoltQed.Tests.Transcript

open BinaryJoltQed.Verifier.Transcript

/-- The proof session seed of the scheduled rounds. -/
def seed : ByteArray := sessionId .transcript ⟨rv64iProfileWord, .committed, 3⟩

/-- The fixture instance of `generate_session_vectors.py`: one word, the padded bytes
`[2, 3, 5, 7, 11]` and 32 bytes `(7 i + 3) mod 256`. -/
def fixtureInstance : ByteArray :=
  le64 0x0123456789abcdef ++ paddedEncoding ⟨#[2, 3, 5, 7, 11]⟩ ++
    ⟨(Array.range 32).map fun i => (7 * i + 3).toUInt8⟩

/-! ## Session ids -/

#guard seed == ofHex proofSession
#guard sessionId .staticKey ⟨rv64iProfileWord, .committed, 1⟩ == ofHex staticSession
#guard snapshotCommitSessionId == ofHex snapshotSession
#guard sessionId .snapshotCert ⟨rv64iProfileWord, .committed, 3⟩ == ofHex snapshotCertSession

-- keep: (d) the Keccak-256 suite absorbs session word 1 where SHA3-256 absorbs 0
-- (`crates/binary-jolt-verifier/src/hash_suite.rs::HashSuite::session_word`,
-- `crates/binary-jolt-verifier/src/transcript/session_tests.rs::admitted_session_identifiers_are_pairwise_distinct_across_kinds`).
-- Rust's vector file has no Keccak-suite id. The prefix `988a00fc` of the proof session under
-- (RV64I, committed, parameter set 3) comes from a Rust run by the review of the epoch-1 session.
#guard (sessionId .transcript ⟨rv64iProfileWord, .committed, 3⟩ .keccak).extract 0 4 ==
  ofHex "988a00fc"
#guard sessionId .transcript ⟨rv64iProfileWord, .committed, 3⟩ .sha3 == ofHex proofSession

/-- The 768 session ids of `identity_grid_sha3`, in the generator's order. -/
def identityGrid : ByteArray := Id.run do
  let mut out := ByteArray.empty
  for domain in [SessionDomain.transcript, .staticKey] do
    for p in List.range 32 do
      for mode in [ProgramMode.«public», .committed] do
        for s in List.range 6 do
          out := out ++ sessionId domain ⟨(p + 1).toUInt64, mode, (s + 1).toUInt8⟩
  return out

#guard identityGrid.size == 768 * 32
#guard VCVio.Algorithms.Keccak.sha3Digest256 identityGrid == ofHex identityGridSha3

/-! ## Native response -/

#guard (((Duplex.init seed).absorb fixtureInstance).squeeze 16).1 == ofHex nativeResponse

/-! ## Statement preamble -/

/-- The statement fixture: `log_T` 20, `log_K_bytecode` 10, `log_K_ram` 16, lowest address
`0x7fff8000`, entry PC `0x80000000`, layout words `0x1000 + 16 i` for `i < 18` (so the input
and output maxima are `0x1070` and `0x1080`), inputs `1, …, 9`, the output `0xaa`, a panic, the
digest bytes `(11 i + 5) mod 256`, final PC `0x80000124` and no records. -/
def statementFixture : PublicInstance where
  logT := 20
  logKBytecode := 10
  logKRam := 16
  lowestAddress := 0x7fff8000
  entryPc := 0x80000000
  memoryLayout := {
    programSize := 0x1000, maxTrustedAdviceSize := 0x1010, trustedAdviceStart := 0x1020
    trustedAdviceEnd := 0x1030, maxUntrustedAdviceSize := 0x1040, untrustedAdviceStart := 0x1050
    untrustedAdviceEnd := 0x1060, maxInputSize := 0x1070, maxOutputSize := 0x1080
    inputStart := 0x1090, inputEnd := 0x10a0, outputStart := 0x10b0, outputEnd := 0x10c0
    stackSize := 0x10d0, stackEnd := 0x10e0, heapSize := 0x10f0, heapEnd := 0x1100
    ioEnd := 0x1110 }
  inputs := ⟨(Array.range 9).map fun i => (i + 1).toUInt8⟩
  outputs := ⟨#[0xaa]⟩
  panic := true
  programDigest := Vector.ofFn fun i => (11 * i.val + 5).toUInt8
  finalPc := 0x80000124
  registrationDigest := none
  records := []

/-- The identity of the statement fixture. -/
def statementIdentity : Identity := ⟨rv64iProfileWord, .public, 1⟩

#guard sessionId .transcript statementIdentity == ofHex statementSession
#guard match statementFixture.bytes with
  | .ok b => b.size == 280 && VCVio.Algorithms.Keccak.sha3Digest256 b == ofHex statementInstanceSha3
  | .error _ => false
#guard match preamble statementIdentity statementFixture with
  | .ok d => (d.squeeze 16).1 == ofHex statementResponse
  | .error _ => false
-- inputs above the layout maximum are rejected
#guard match preamble statementIdentity
    { statementFixture with memoryLayout.maxInputSize := 8 } with
  | .error .length => true
  | _ => false

/-! ## Scheduled rounds -/

/-- The state before a scheduled round: the instance, one 16-byte squeeze, then the row's filler
absorb and squeeze. -/
def ScheduledRound.start (r : ScheduledRound) : Duplex :=
  let d := (((Duplex.init seed).absorb fixtureInstance).squeeze 16).2
  let d := d.absorb ⟨Array.replicate (8 * r.absorbedWords) 0xa7⟩
  (d.squeeze (8 * r.squeezedWords)).2

/-- The round message, the row's fields encoded as `Fields128`. -/
def ScheduledRound.message (r : ScheduledRound) : ByteArray :=
  (Msg.fields (r.fields.map fieldOfHex).toArray).encode

/-- Every snapshot and squeezed value of a row, with the nonce absorbed as one little-endian word
and the check and challenge as raw squeezes. -/
def ScheduledRound.bytesMatch (r : ScheduledRound) : Bool :=
  let d₀ := r.start
  let d₁ := d₀.absorb r.message
  let (checkOk, d₂) := match r.nonce, r.check with
    | some n, some c =>
      let (out, d) := (d₁.absorb (le64 n)).squeeze 8
      (out == ofHex c, d)
    | none, none => (true, d₁)
    | _, _ => (false, d₁)
  let (ch, d₃) := d₂.squeeze 16
  r.before.matches d₀ && r.round.matches d₁ && checkOk && ch == ofHex r.challenge &&
    r.final.matches d₃

#guard scheduledRounds.length == 5
#guard scheduledRounds.all ScheduledRound.bytesMatch

/-! ## Device proof-of-work rows -/

/-- The prepared state of a `device_pow` row: the device tag and the body. -/
def DevicePow.start (r : DevicePow) : Duplex :=
  ((Duplex.init deviceSeed).absorb (tagBytes "device-pow-v2" (by decide))).absorb (ofHex r.body)

/-- The prepared state, the check word and the final state, by raw absorbs and squeezes. -/
def DevicePow.bytesMatch (r : DevicePow) : Bool :=
  let d₀ := r.start
  let (check, d₁) := (d₀.absorb (le64 r.nonce)).squeeze 8
  let (next, d₂) := d₁.squeeze 16
  r.prepared.matches d₀ && check == le64 r.check && next == ofHex r.next && r.final.matches d₂

#guard devicePow.length == 11
#guard devicePow.all DevicePow.bytesMatch

end BinaryJoltQed.Tests.Transcript
