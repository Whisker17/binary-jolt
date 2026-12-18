import BinaryJoltQed.Verifier.Defs.HashSuite

/-!
# Registrations and their size limits

A registration is the verifier's record of one accepted proof format. It holds the digest of the
registration descriptor, the hash suite, the WHIR parameter set and the largest trace exponent.
It may also bound the sizes of the program, the memory and the committed table. It may bound the
public input and output and the untrusted advice too. Most bounds are ranges of base-2 exponents.

## Main definitions

* `SizeRange`: a closed range of exponents, with the membership test `SizeRange.Has`.
* `Limits`: the optional size bounds of a registration.
* `Registration`: a registration.

## Main results

This module states no theorems.
-/

namespace BinaryJoltQed.Verifier

/-- A closed range $[\mathrm{lo}, \mathrm{hi}]$ of natural numbers. The registration limits use
it for base-2 exponents of sizes.
`crates/binary-jolt-verifier/src/admission/descriptor/mod.rs::SizeMasks` -/
structure SizeRange where
  /-- The smallest allowed value. -/
  lo : Nat
  /-- The largest allowed value. -/
  hi : Nat
  deriving DecidableEq, Repr

/-- The range `range` contains `value`: $\mathrm{lo} \le \mathrm{value} \le \mathrm{hi}$. -/
def SizeRange.Has (range : SizeRange) (value : Nat) : Prop :=
  range.lo ≤ value ∧ value ≤ range.hi

instance (range : SizeRange) (value : Nat) : Decidable (range.Has value) :=
  inferInstanceAs (Decidable (_ ∧ _))

/-- The size bounds a registration may impose on a statement. The five ranges hold base-2
exponents. The last two fields are plain counts.
`crates/binary-jolt-verifier/src/admission/descriptor/mod.rs::SizeMasks`,
`crates/binary-jolt-verifier/src/admission/descriptor/production.rs::StatementCaps` -/
structure Limits where
  /-- Allowed exponents of the number of RAM words. -/
  ram : SizeRange
  /-- Allowed exponents of the number of bytecode entries. -/
  bytecode : SizeRange
  /-- Allowed exponents of the number of words in the initial memory image. -/
  image : SizeRange
  /-- Allowed exponents of the number of rows in the static program table. -/
  staticRows : SizeRange
  /-- Allowed exponents of the number of rows in the committed trace table. -/
  committedRows : SizeRange
  /-- The cap on the public input and output, in 64-bit words. Rust charges
  $\lceil \mathrm{inputBytes}/8 \rceil + \lceil \mathrm{outputBytes}/8 \rceil + 2$ words. The
  two extra words are control words, and the input and output round up separately.
  `crates/binary-jolt-verifier/src/admission/bounds.rs::ContextBound::io_words` -/
  ioWordsMax : Nat
  /-- The largest number of bytes of untrusted advice. -/
  adviceBytesMax : Nat
  deriving DecidableEq, Repr

/-- A registration: the verifier's record of one accepted proof format. A proof names its
registration by the descriptor digest.
`crates/binary-jolt-verifier/src/admission/descriptor/mod.rs::RegistrationDescriptor` -/
structure Registration where
  /-- The digest of the registration descriptor. -/
  digest : Digest
  /-- The hash suite of the Merkle trees and the transcript session. -/
  suite : HashSuite
  /-- The identifier of the WHIR parameter set. -/
  parameterSet : UInt8
  /-- The largest base-2 exponent of the trace length. -/
  traceMax : Nat
  /-- The size bounds, or `none` for a registration without them. -/
  limits : Option Limits

end BinaryJoltQed.Verifier
