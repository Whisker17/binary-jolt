import BinaryJoltQed.Verifier.Defs.HashSuite
import VCVio.Algorithms.Keccak

/-!
# Reference digests

This module gives the digest function of each hash suite by VCVio's reference implementations
of SHA3-256 and Keccak-256. The WHIR Merkle specification (`Commitment/Whir/Spec/Merkle.lean`)
hashes leaves and nodes with it.

## Main definitions

* `HashSuite.digest`: the 32-byte digest of a byte string under a suite.

## Main results

This module states no theorems.

## References

* National Institute of Standards and Technology, *SHA-3 Standard: Permutation-Based Hash and
  Extendable-Output Functions*, FIPS 202.
-/

namespace BinaryJoltQed.Verifier

open VCVio.Algorithms.Keccak in
/-- The 32-byte digest of `bytes` under `suite`: SHA3-256 or Keccak-256, as VCVio computes them.
`crates/binary-jolt-verifier/src/hash_suite.rs::HashSuite::digest` -/
def HashSuite.digest (suite : HashSuite) (bytes : ByteArray) : Digest :=
  match suite with
  | .sha3 => ⟨(sha3Digest256 bytes).data, sha3Digest256_size bytes⟩
  | .keccak => ⟨(keccak256 bytes).data, by
      show (keccak256 bytes).size = 32
      simp [keccak256]⟩

end BinaryJoltQed.Verifier
