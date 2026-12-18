/-!
# Hash suites

A registration selects SHA3-256 or Keccak-256 for WHIR Merkle trees. Both produce 32-byte
digests. The suite selector distinguishes the two session-ID preimages. Rust applies SHAKE128
to the preimage and initializes the duplex with the resulting 32-byte ID and the instance.
Rust hashes registration descriptors with SHA3-256 for both suites.

This module defines the suite and its session word. `Verifier/HashSuite.lean` defines the
digest function.

## Main definitions

* `HashSuite`: the two hashes.
* `Digest`: a 32-byte digest.
* `HashSuite.sessionWord`: the little-endian suite selector in the session-ID preimage.

## Main results

This module states no theorems.
-/

namespace BinaryJoltQed.Verifier

/-- The hash suite that a registration selects for its Merkle trees and session-ID preimage.
The descriptor digest always uses SHA3-256, whatever the suite
(`crates/binary-jolt-verifier/src/admission/descriptor/codec.rs::DescriptorDigest::of_bytes`).
`crates/binary-jolt-verifier/src/hash_suite.rs::HashSuite` -/
inductive HashSuite where
  /-- SHA3-256 as standardized in FIPS 202, with the pad byte `0x06`. -/
  | sha3
  /-- Keccak-256 with the original pad byte `0x01`, the hash Ethereum uses. -/
  | keccak
  deriving DecidableEq, Repr

/-- A 32-byte digest of either hash suite. -/
abbrev Digest := Vector UInt8 32

/-- Rust writes this 64-bit selector in little-endian order immediately after the format
epoch in the SHAKE128 session-ID preimage. SHA3-256 uses 0 and Keccak-256 uses 1.
`crates/binary-jolt-verifier/src/hash_suite.rs::HashSuite::session_word`,
`crates/binary-jolt-verifier/src/transcript/session.rs::Identity::write_preimage`,
`crates/binary-jolt-verifier/src/transcript/session.rs::Identity::id_for_domain` -/
def HashSuite.sessionWord : HashSuite → UInt64
  | .sha3 => 0
  | .keccak => 1

end BinaryJoltQed.Verifier
