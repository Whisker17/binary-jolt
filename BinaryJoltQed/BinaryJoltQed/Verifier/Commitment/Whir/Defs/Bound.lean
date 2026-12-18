import BinaryJoltQed.Verifier.Commitment.Whir.Defs.Wire

/-!
# The WHIR opening wire bound

Admission bounds the bytes of the stream opening before the verifier draws any position
(`crates/binary-jolt-verifier/src/admission/wire_bound.rs::OpeningWireBound`). The bound charges
every field element, root and positive nonce of the schedule. For the Merkle proof of a level it
charges `Wire.capacity` leaves, the most the level may open. A Johnson level also gets $d$
siblings per leaf. An exact level opens all $2^d$ leaves and sends no sibling.

Rust also counts Merkle permutations, which depend on the hash suite's block size. This module
leaves that count to the Merkle slice. Rust's counters are `u64` words and fail on overflow. On a
valid schedule no counter comes near $2^{64}$, and the Lean counters are natural numbers.

## Main definitions

* `OpeningWireBound`, `OpeningWireBound.forSchedule`: the bound of a schedule.

## Main results

This module states no theorems. `Commitment/Whir/Stream.lean` states that a successful stream
read stays within the bound.
-/

namespace BinaryJoltQed.Verifier.Whir

/-- The admitted size of a stream opening, by part.
`crates/binary-jolt-verifier/src/admission/wire_bound.rs::OpeningWireBound` -/
structure OpeningWireBound where
  /-- All bytes of the opening. -/
  bytes : Nat
  /-- The bytes of the positive nonces, eight each. -/
  nonceBytes : Nat
  /-- The field elements, 16 bytes each. -/
  fieldElements : Nat
  /-- The bytes of the opened leaves. -/
  leafBytes : Nat
  /-- The sibling digests, 32 bytes each. -/
  digests : Nat
  deriving DecidableEq, Repr

namespace OpeningWireBound

/-- The bound of nothing. -/
def zero : OpeningWireBound := ⟨0, 0, 0, 0, 0⟩

/-- The sum of two bounds, part by part.
`crates/binary-jolt-verifier/src/admission/wire_bound.rs::OpeningWireBound::append` -/
def add (left right : OpeningWireBound) : OpeningWireBound where
  bytes := left.bytes + right.bytes
  nonceBytes := left.nonceBytes + right.nonceBytes
  fieldElements := left.fieldElements + right.fieldElements
  leafBytes := left.leafBytes + right.leafBytes
  digests := left.digests + right.digests

/-- One nonce site of difficulty `bits`: eight bytes when positive.
`crates/binary-jolt-verifier/src/admission/wire_bound.rs::OpeningWireBound::nonce` -/
def nonce (bits : Nat) : OpeningWireBound :=
  let bytes := if bits = 0 then 0 else 8
  ⟨bytes, bytes, 0, 0, 0⟩

/-- `count` field elements.
`crates/binary-jolt-verifier/src/admission/wire_bound.rs::OpeningWireBound::fields` -/
def fields (count : Nat) : OpeningWireBound := ⟨16 * count, 0, count, 0, 0⟩

/-- The Merkle proof of `level`: `Wire.capacity` leaves and, at a Johnson level, $d$ siblings
per leaf.
`crates/binary-jolt-verifier/src/admission/wire_bound.rs::OpeningWireBound::merkle` -/
def merkle (level : Level) : OpeningWireBound :=
  let leaves := Wire.capacity level
  let digests := if level.isJohnson then leaves * level.d else 0
  let leafBytes := leaves * level.leafBytes
  ⟨leafBytes + 32 * digests, 0, 0, leafBytes, digests⟩

/-- The bound of level `i` of `schedule`, whose entry is `level`. It covers the batch nonce,
the fold rounds and their nonces, the level message, the position nonce and the Merkle proof.
`crates/binary-jolt-verifier/src/admission/wire_bound.rs::OpeningWireBound::for_schedule` -/
def level (schedule : Schedule) (i : Nat) (level : Level) : OpeningWireBound :=
  let slots := if level.isJohnson then 4 else 2
  let message :=
    if i + 1 = schedule.levels.size then fields (2 ^ schedule.res)
    else add ⟨32, 0, 0, 0, 0⟩ (fields (schedule.samplesBefore (i + 1)))
  [nonce (schedule.batchBits i), fields (slots * level.k)] ++ level.foldBits.toList.map nonce ++
      [fields level.overflowLen, message, nonce level.positionBits, merkle level]
    |>.foldl add zero

/-- The bound of an opening under `schedule`: the bridge nonce, each level, and each closing
round with its nonce.
`crates/binary-jolt-verifier/src/admission/wire_bound.rs::OpeningWireBound::for_schedule` -/
def forSchedule (schedule : Schedule) : OpeningWireBound :=
  let levels := schedule.levels.toList.zipIdx.map fun (entry, i) => level schedule i entry
  let closing := schedule.closingBits.toList.map fun bits => add (fields 2) (nonce bits)
  (nonce schedule.bridgeBits :: levels ++ closing).foldl add zero

end OpeningWireBound

end BinaryJoltQed.Verifier.Whir
