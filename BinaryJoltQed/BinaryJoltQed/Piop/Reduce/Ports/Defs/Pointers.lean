import BinaryJoltQed.Piop.Reduce.Ports.Defs.Family

/-!
# The cycle and RAM pointers of a straddle record

Each digit has one committed bit per nonzero value. The verifier recovers the indicator of zero
as one plus the sum of those bits. Any function of one digit therefore gives an affine read.
The cycle check multiplies such reads, one per digit. The RAM check also adds the lane number
to the pointer. It sums over the possible positions where the carry from this addition stops.

## Main definitions

* `encodedPointer` gives the stored bits of a pointer.
* `digitRead` gives the linear coefficients and public constant of a digit function.
* `PointerReads.cycleRead` and `PointerReads.baseRead` read the cycle and the relative byte address.
* `PointerReads.headFactor` and `PointerReads.carryFactor` read the two RAM words and test overflow.

## Main results

The decoding statements are in `BinaryJoltQed.Piop.Reduce.Ports.Statements`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports

open BinaryJoltQed.Verifier.Transcript (F128)

/-- The committed indicators of a pointer. A nonzero digit $v$ sets the bit at offset $v-1$
in its block of columns. Zero sets no bit.
`crates/binary-jolt-verifier/src/stages/link/binary/descriptor.rs::PointerLayout::encoded_columns` -/
def encodedPointer (bits pointer : ℕ) (column : Fin (pointerWidth bits)) : Bool :=
  decide (∃ chunk : Fin (pointerChunks bits),
    let digit := (pointer / 2 ^ digitStart bits chunk) % 2 ^ digitWidth bits chunk
    digit ≠ 0 ∧ column.val = digitColumn bits chunk + (digit - 1))

/-- An affine read of committed bits. The prover sends only the linear part of the read.
`crates/binary-jolt-verifier/src/stages/link/pointer.rs::AuxRead` -/
structure AffineRead (width : ℕ) where
  /-- The coefficient of each committed bit. -/
  weights : Fin width → F128
  /-- The constant the verifier adds to the reported value. -/
  constant : F128

/-- The full value of an affine read on a row. -/
def AffineRead.apply {width : ℕ} (read : AffineRead width) (bits : Fin width → Bool) : F128 :=
  read.constant + ∑ index, read.weights index * bitValue (bits index)

/-- The affine read of a digit function $f$. Eliminating the indicator of zero adds $f(0)$
to each stored coefficient in this digit and leaves $f(0)$ as the public constant.
`crates/binary-jolt-verifier/src/stages/link/pointer.rs::AuxRead::digit` -/
def digitRead {bits : ℕ} (chunk : Fin (pointerChunks bits)) (coefficient : ℕ → F128) :
    AffineRead (pointerWidth bits) where
  constant := coefficient 0
  weights column :=
    let first := digitColumn bits chunk
    if first ≤ column.val ∧ column.val < first + Protocol.Layout.indicators (digitWidth bits chunk)
    then coefficient (column.val - first + 1) + coefficient 0
    else 0

/-- The coordinates of the challenge for one digit, in low-bit order.
`crates/binary-jolt-verifier/src/stages/link/pointer/shifted.rs::PointerChunk::point` -/
def digitPoint {bits : ℕ} (point : Fin bits → F128) (chunk : Fin (pointerChunks bits)) :
    Fin (digitWidth bits chunk) → F128 :=
  fun coordinate =>
    if hCoordinate : digitStart bits chunk + coordinate.val < bits then
      point ⟨digitStart bits chunk + coordinate.val, hCoordinate⟩
    else 0

/-- The direct read of a digit. On an encoded pointer it is the equality weight of that
digit at its part of the challenge.
`crates/binary-jolt-verifier/src/stages/link/pointer/shifted.rs::PointerFactor::one_slot` -/
def directRead {bits : ℕ} (point : Fin bits → F128) (chunk : Fin (pointerChunks bits)) :
    AffineRead (pointerWidth bits) :=
  digitRead (bits := bits) chunk fun digit =>
    equalityWeight (digitPoint point chunk) (indexPoint (digitWidth bits chunk) digit)

/-- The padding check reads the sum of the stored indicators. On an encoded pointer this is
one exactly when the digit is nonzero.
`crates/binary-jolt-verifier/src/stages/link/pointer.rs::AuxRead::add_padding` -/
def paddingRead {bits : ℕ} (chunk : Fin (pointerChunks bits)) : AffineRead (pointerWidth bits) :=
  digitRead (bits := bits) chunk fun digit => if digit = 0 then 0 else 1

/-- The carry into a digit on the path whose carry stops in digit `term`. The first digit
always starts with carry zero.
`crates/binary-jolt-verifier/src/stages/link/pointer/shifted.rs::PointerFactorPlan::visit_products` -/
def headIncoming (term chunk : ℕ) : Bool := decide (0 < chunk ∧ chunk ≤ term)

/-- The carry out of a digit. Once the carry stops, no higher digit can generate another
because the lane number adds at most one.
`crates/binary-jolt-verifier/src/stages/link/pointer/shifted.rs::PointerFactorPlan::visit_products` -/
def headOutgoing (term chunk : ℕ) : Bool := decide (chunk < term)

/-- The pointer reads of a straddle family. The geometry fixes every coefficient and product,
so this type has a single inhabitant.
`crates/binary-jolt-verifier/src/stages/reduce/ports/reads.rs::ReadPlan::new` -/
structure PointerReads (geometry : PortGeometry) (family : StraddleFamily) where

/-- The reads compiled from the admitted dimensions of one family. -/
def pointerReads (geometry : PortGeometry) (family : StraddleFamily) : PointerReads geometry family :=
  ⟨⟩

namespace PointerReads

variable {geometry : PortGeometry} {family : StraddleFamily}

/-- The direct read of one cycle digit at a cycle point.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle.rs::StraddleRead` -/
def cycleRead (_reads : PointerReads geometry family) (point : Fin geometry.logCycles → F128)
    (chunk : Fin (geometry.shape family).cycleChunks) : AffineRead (geometry.shape family).cycleAuxWidth :=
  directRead point chunk

/-- The cycle digit read at the reflected point, with one added to each coordinate.
`crates/binary-jolt-verifier/src/stages/link/pointer.rs::mirrored_point` -/
def cycleMirrorRead (reads : PointerReads geometry family) (point : Fin geometry.logCycles → F128)
    (chunk : Fin (geometry.shape family).cycleChunks) : AffineRead (geometry.shape family).cycleAuxWidth :=
  reads.cycleRead (fun coordinate => 1 + point coordinate) chunk

/-- The public product of a valid cycle digit's direct and mirrored reads.
`crates/binary-jolt-arith/src/mirror.rs::mirror_target` -/
def cycleMirrorTarget (_reads : PointerReads geometry family) (point : Fin geometry.logCycles → F128)
    (chunk : Fin (geometry.shape family).cycleChunks) : F128 :=
  Protocol.mirrorTarget (digitPoint point chunk)

/-- The cycle digit's contribution to the inactive-row check, before its padding weight. -/
def cyclePaddingRead (_reads : PointerReads geometry family) (_point : Fin geometry.logCycles → F128)
    (chunk : Fin (geometry.shape family).cycleChunks) : AffineRead (geometry.shape family).cycleAuxWidth :=
  paddingRead chunk

/-- The direct read of one RAM word digit at the RAM address point.
`crates/binary-jolt-verifier/src/stages/link/pointer.rs::MirrorCertificate::new_with_tables` -/
def baseDirectRead (_reads : PointerReads geometry family) (address : Fin geometry.logRamWords → F128)
    (chunk : Fin (geometry.shape family).baseChunks) : AffineRead (geometry.shape family).baseAuxWidth :=
  directRead address chunk

/-- The RAM digit read at the reflected address point.
`crates/binary-jolt-verifier/src/stages/link/pointer.rs::mirrored_point` -/
def baseMirrorRead (reads : PointerReads geometry family) (address : Fin geometry.logRamWords → F128)
    (chunk : Fin (geometry.shape family).baseChunks) : AffineRead (geometry.shape family).baseAuxWidth :=
  reads.baseDirectRead (fun coordinate => 1 + address coordinate) chunk

/-- The public product of a valid RAM digit's direct and mirrored reads.
`crates/binary-jolt-arith/src/mirror.rs::mirror_target` -/
def baseMirrorTarget (_reads : PointerReads geometry family) (address : Fin geometry.logRamWords → F128)
    (chunk : Fin (geometry.shape family).baseChunks) : F128 :=
  Protocol.mirrorTarget (digitPoint address chunk)

/-- The RAM digit's contribution to the inactive-row check, before its padding weight. -/
def basePaddingRead (_reads : PointerReads geometry family) (_address : Fin geometry.logRamWords → F128)
    (chunk : Fin (geometry.shape family).baseChunks) : AffineRead (geometry.shape family).baseAuxWidth :=
  paddingRead chunk

/-- The lift of the aligned relative byte address $8A$. The RAM frame starts at zero, so each
digit contributes its bits shifted by three places and there is no carry between digits.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle.rs::StraddleReads::bind` -/
def baseRead (_reads : PointerReads geometry family) (bitPoint : Fin 6 → F128) :
    AffineRead (geometry.shape family).baseAuxWidth where
  constant := 0
  weights column := ∑ chunk : Fin (pointerChunks geometry.logRamWords),
    (digitRead (bits := geometry.logRamWords) chunk fun digit =>
      wordLift bitPoint (BitVec.ofNat 64 (8 * digit * 2 ^ digitStart geometry.logRamWords chunk))).weights
        column

/-- A non-overflowing addition of one lane bit has one path per possible stopping digit.
The first path carries into no digit.
`crates/binary-jolt-verifier/src/stages/link/pointer/shifted.rs::PointerFactorPlan::flat_products` -/
abbrev headTermCount (_reads : PointerReads geometry family) : ℕ := (geometry.shape family).baseChunks

/-- Each path reads one factor per digit, including the digits above the carry. -/
abbrev headFactorCount (reads : PointerReads geometry family) (_term : Fin reads.headTermCount) : ℕ :=
  (geometry.shape family).baseChunks

/-- The single lane coordinate belongs to the low digit only.
`crates/binary-jolt-verifier/src/stages/reduce/ports/reads.rs::ReadPlan::new` -/
def headUsesLane (reads : PointerReads geometry family) (term : Fin reads.headTermCount)
    (factor : Fin (reads.headFactorCount term)) : Bool :=
  factor.val == 0

/-- One factor of the equality weight of $A + \ell$. Only the low digit adds the lane number.
Each factor requires the outgoing carry of its path and reads the reduced digit at the address
point. Paths ending with a carry out of RAM are absent.
`crates/binary-jolt-verifier/src/stages/link/pointer/shifted.rs::PointerFactorPlan::bind_with_tables` -/
def headFactor (reads : PointerReads geometry family) (address : Fin geometry.logRamWords → F128)
    (term : Fin reads.headTermCount) (factor : Fin (reads.headFactorCount term)) (lane : Fin 2) :
    AffineRead (geometry.shape family).baseAuxWidth :=
  let width := digitWidth geometry.logRamWords factor
  let shift := (headIncoming term factor).toNat + if reads.headUsesLane term factor then lane.val else 0
  digitRead (bits := geometry.logRamWords) factor fun digit =>
    if (digit + shift) / 2 ^ width = (headOutgoing term factor).toNat then
      equalityWeight (digitPoint address factor) (indexPoint width (digit + shift))
    else 0

/-- Adding one to the base has only one possible overflow path.
`crates/binary-jolt-verifier/src/stages/link/pointer/scalar.rs::ScalarPlan::carry_factors` -/
abbrev carryProductCount (_reads : PointerReads geometry family) : ℕ := 1

/-- Overflow requires a carry out of every RAM digit. -/
abbrev carryFactorCount (reads : PointerReads geometry family) (_product : Fin reads.carryProductCount) :
    ℕ := (geometry.shape family).baseChunks

/-- The low digit generates a carry from adding one exactly when it is maximal. Each higher
digit propagates the carry under the same condition.
`crates/binary-jolt-verifier/src/stages/link/pointer/scalar.rs::ScalarPlan::bind` -/
def carryFactor (reads : PointerReads geometry family) (product : Fin reads.carryProductCount)
    (factor : Fin (reads.carryFactorCount product)) : AffineRead (geometry.shape family).baseAuxWidth :=
  digitRead (bits := geometry.logRamWords) factor fun digit =>
    if digit + 1 = 2 ^ digitWidth geometry.logRamWords factor then 1 else 0

end PointerReads

end BinaryJoltQed.Piop.Reduce.Ports
