import BinaryJoltQed.Piop.Integer.Defs.PrimeSampler

/-!
# Fixed-width carriers of residues modulo the sampled prime

The protocol of the integer argument works modulo a prime $q$ that the verifier draws during the
protocol. A protocol's message and challenge types may not depend on a challenge, so every
residue travels in a carrier type that does not mention $q$, and the verifier decodes it with
$q$ (ArkLib design record D1, "a fixed-width carrier and a decoder"):
* a prover message is a 128-bit word, which decodes to its residue when it is below $q$ and is
  rejected otherwise;
* a verifier challenge is a 320-bit draw (40 squeezed bytes), which decodes to its remainder
  modulo $q$ and never fails.

## Main definitions

* `Word`, `WideDraw`: the carriers of messages and challenges.
* `decodeWord`: the canonical decoding of a message word, failing on a word at least $q$.
* `decodeWide`: the reduction of a wide draw modulo $q$.
* `encodeResidue`: the honest prover's word for a residue.
* `decodeWordOrZero`: the residue of a word that passed the canonical check.

## Main statements

This file states no theorems. The atom bound of `decodeWide` is in
`Piop/Integer/Statements.lean`.
-/

namespace BinaryJoltQed.Piop.Integer

/-- A 128-bit message word, read as a little-endian `u128`.
`crates/binary-jolt-verifier/src/bitz/proof/wire.rs::words` -/
abbrev Word := Fin (2 ^ 128)

/-- A 320-bit challenge draw, the little-endian integer of 40 squeezed bytes.
`crates/binary-jolt-integer/src/field/algebra.rs::Residue::from_le_bytes_wide`
(upstream `jolt-transcript` constant `RUNTIME_PRIME_WIDE_BYTES = 40`) -/
abbrev WideDraw := Fin (2 ^ 320)

/-- The canonical decoding of a message word modulo `prime`: its residue when the word is below
`prime`, and `none` otherwise, which the verifier rejects.
`crates/binary-jolt-integer/src/field.rs::ProofPrime::from_canonical` -/
def decodeWord (prime : ℕ) (word : Word) : Option (ZMod prime) :=
  if (word : ℕ) < prime then some (word : ZMod prime) else none

/-- The decoding of a wide challenge draw modulo `prime`: its remainder. It never fails.
`crates/binary-jolt-integer/src/field.rs::ProofPrime::reduce_le_bytes` -/
def decodeWide (prime : ℕ) (draw : WideDraw) : ZMod prime :=
  (draw : ZMod prime)

/-- The honest prover's word for a residue modulo `prime`: its canonical representative read
modulo $2^{128}$. For $0 < q < 2^{128}$, which holds for every prime the protocol uses, this is the
canonical representative itself, and `decodeWord` returns the residue. -/
def encodeResidue (prime : ℕ) (residue : ZMod prime) : Word :=
  Fin.ofNat (2 ^ 128) residue.val

/-- The verifier's reading of a message word that passed the canonical check: its residue, and
zero for a rejected word (the verifier has already rejected, so the value is never used). -/
def decodeWordOrZero (prime : ℕ) (word : Word) : ZMod prime :=
  (decodeWord prime word).getD 0

end BinaryJoltQed.Piop.Integer
