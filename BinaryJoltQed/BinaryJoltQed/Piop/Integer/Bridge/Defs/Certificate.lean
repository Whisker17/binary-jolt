import BinaryJoltQed.Piop.Integer.Bridge.Defs.Tables
import BinaryJoltQed.Protocol.Tables.Succinct

/-!
# The affine pointer certificate

A digit occupies consecutive cycle coordinates. The certificate reads it at those coordinates
and, for a digit wider than one bit, at the reflected point. The last read combines the stored
indicators with one padding coefficient per digit. All reads are affine in the committed cells.

## Main definitions

* `PointerCertificateView` checks the ranks and addresses of the placement.
* `readConstant`, `readWeight` and `readTable` describe the affine reads in wire order.
* `residual` combines the mirror identities with the padding check on unused records.

## Main results

The bridge statements give the degree bounds and characterize vanishing at every cycle point.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.Bridge

open Interactive Verifier.Transcript

variable {O : OracleBundle} {view : BridgeView O}

-- CHECK: crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::with_live_counts
-- keeps the allocated pointer cells even when fewer records are live.
/-- The placement allocates pointer cells for every reserved rank.
Each allocated indicator has a cell in the Boolean commitment. No unallocated rank has one.
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::record_rects` -/
structure PointerCertificateView (view : BridgeView O) where
  /-- Number of ranks with storage. -/
  ranks : ℕ
  /-- The certificate uses the same allocation as coverage registration. -/
  ranks_eq : ranks = view.registration.placement.ranks
  /-- The packed rectangles cover the allocated ranks and stay inside the commitment. -/
  placed : ∀ record digit entry,
    match view.pointer.address record digit entry with
    | none => ranks ≤ record.val
    | some (cycle, column) => record.val < ranks ∧ cycle < 2 ^ view.logT ∧
        column < 256 * 2 ^ view.pointer.committedSheetsLog

namespace PointerCertificateView

variable (certificate : PointerCertificateView view)

/-- The number of direct reads, one per chunk of cycle bits. -/
abbrev digitCount (_certificate : PointerCertificateView view) := view.pointer.digitCount

/-- Indices of the digits needing a mirror, in pointer order. A single Boolean indicator and
its affine complement already form a one-hot pair.
`crates/binary-jolt-arith/src/mirror.rs::DigitZero::needs_mirror` -/
def mirrored (certificate : PointerCertificateView view) : List (Fin certificate.digitCount) :=
  (List.finRange certificate.digitCount).filter fun digit => view.pointer.width digit != 1

/-- Each digit has a padding coefficient, preceded by a mirror coefficient for a wide digit.
`crates/binary-jolt-verifier/src/stages/link/pointer.rs::MirrorCoefficients::affine_draws` -/
abbrev mirrorCount (certificate : PointerCertificateView view) :=
  certificate.digitCount + certificate.mirrored.length

/-- The wire contains the direct digits, the mirrored digits and one padding read.
`crates/binary-jolt-verifier/src/bitz/bridge/certificate.rs::PointerCertificate::reads_for_pointer` -/
abbrev readCount (certificate : PointerCertificateView view) := certificate.mirrorCount + 1

/-- The direct read of a digit in the certificate output. -/
def digit (index : Fin certificate.digitCount) : Fin certificate.readCount :=
  Fin.castAdd 1 (Fin.castAdd certificate.mirrored.length index)

/-- The reflected read following all direct digits. -/
def reflected (index : Fin certificate.mirrored.length) : Fin certificate.readCount :=
  Fin.castAdd 1 (Fin.natAdd certificate.digitCount index)

/-- Read a coefficient by its position in the vector. The index of a digit's first draw
counts the preceding digits and the preceding mirrors.
`crates/binary-jolt-verifier/src/stages/link/pointer.rs::MirrorCoefficients::split` -/
def coefficient (draws : Fin certificate.mirrorCount → F128)
    (index : Fin certificate.digitCount) (padding : Bool) : F128 :=
  let before := (certificate.mirrored.filter fun earlier => earlier < index).length
  let position := index.val + before + if padding && view.pointer.width index != 1 then 1 else 0
  ∑ draw, if draw.val = position then draws draw else 0

/-- The coordinates of the cycle point used by this digit. -/
def chunkPoint (point : Fin view.logT → F128) (index : Fin certificate.digitCount) :
    Fin (view.pointer.width index) → F128 :=
  Records.subPoint point (view.pointer.start index) (view.pointer.width index)

/-- The coefficient of a digit value before eliminating zero. A mirror reads the
bitwise complement in the same equality table. The padding read has zero constant.
`crates/binary-jolt-verifier/src/stages/link/pointer.rs::MirrorCertificate::new_with_tables` -/
def valueWeight (point : Fin view.logT → F128) (draws : Fin certificate.mirrorCount → F128)
    (read : Fin certificate.readCount) (index : Fin certificate.digitCount) (value : ℕ) : F128 :=
  let chunk := certificate.chunkPoint point index
  if read = Fin.last certificate.mirrorCount then
    if value = 0 then 0 else certificate.coefficient draws index true
  else if read = certificate.digit index then cubeWeight chunk value
  else ∑ mirror : Fin certificate.mirrored.length,
    if read = certificate.reflected mirror ∧ certificate.mirrored.get mirror = index then
      cubeWeight chunk (2 ^ view.pointer.width index - 1 - value)
    else 0

/-- Eliminating digit zero leaves its coefficient as a public constant.
`crates/binary-jolt-verifier/src/stages/link/pointer.rs::AuxRead::constant` -/
def readConstant (point : Fin view.logT → F128) (draws : Fin certificate.mirrorCount → F128)
    (read : Fin certificate.readCount) : F128 :=
  ∑ index, certificate.valueWeight point draws read index 0

/-- Each stored entry also receives the coefficient of the omitted zero entry.
`crates/binary-jolt-verifier/src/stages/link/pointer.rs::AuxRead::digit` -/
def readWeight (point : Fin view.logT → F128) (draws : Fin certificate.mirrorCount → F128)
    (read : Fin certificate.readCount) (index : Fin certificate.digitCount)
    (entry : Fin (2 ^ view.pointer.width index - 1)) : F128 :=
  certificate.valueWeight point draws read index (entry.val + 1) +
    certificate.valueWeight point draws read index 0

/-- One affine read over all record slots, including the sampled padding read.
`crates/binary-jolt-verifier/src/stages/link/pointer.rs::AuxRead::evaluate` -/
def readTable (data : O.Data) (point : Fin view.logT → F128)
    (draws : Fin certificate.mirrorCount → F128) (read : Fin certificate.readCount)
    (record : Fin (2 ^ view.logRecords)) : F128 :=
  certificate.readConstant point draws read + ∑ index, ∑ entry,
    certificate.readWeight point draws read index entry * view.pointer.stored data record index entry

/-- Each wide digit times its reflection must equal the public mirror target.
Only unused slots contribute the padding read. The variable `none` denotes the live mask.
`crates/binary-jolt-verifier/src/stages/link/pointer.rs::MirrorCertificate::residual` -/
def residual (point : Fin view.logT → F128) (draws : Fin certificate.mirrorCount → F128) :
    MvPolynomial (Option (Fin certificate.readCount)) F128 :=
  (1 + MvPolynomial.X none) * MvPolynomial.X (some (Fin.last certificate.mirrorCount)) +
    ∑ mirror : Fin certificate.mirrored.length,
      let index := certificate.mirrored.get mirror
      MvPolynomial.C (certificate.coefficient draws index false) *
        (MvPolynomial.C (Protocol.mirrorTarget (certificate.chunkPoint point index)) +
          MvPolynomial.X (some (certificate.digit index)) *
            MvPolynomial.X (some (certificate.reflected mirror)))

end PointerCertificateView

/-- The direct digit product at the cycle point. Direct reads use no random coefficients. -/
def digitProduct (certificate : PointerCertificateView view) (data : O.Data)
    (cyclePoint : Fin view.logT → F128) (record : Fin (2 ^ view.logRecords)) : F128 :=
  ∏ digit, certificate.readTable data cyclePoint 0 (certificate.digit digit) record

/-- The partition of cycle coordinates makes the product the extension of the indicator,
even before establishing one-hotness. -/
def DigitsMatchPointer (certificate : PointerCertificateView view) (data : O.Data)
    (cyclePoint : Fin view.logT → F128) : Prop :=
  ∀ record : Fin (2 ^ view.logRecords), (record : ℕ) < view.live →
    digitProduct certificate data cyclePoint record =
      multilinearAt cyclePoint (view.pointerIndicator data record)

/-- Evaluate the certificate with the very same draws in the residual and the padding read. -/
def pointerResidual (certificate : PointerCertificateView view) (data : O.Data)
    (cyclePoint : Fin view.logT → F128) (mirror : Fin certificate.mirrorCount → F128)
    (record : Fin (2 ^ view.logRecords)) : F128 :=
  MvPolynomial.eval
    (fun read : Option (Fin certificate.readCount) => read.elim
      (if record.val < view.live then 1 else 0)
      fun index => certificate.readTable data cyclePoint mirror index record)
    (certificate.residual cyclePoint mirror)

/-- The certificate identities at one point, before the verifier batches them. -/
def PointerCertified (certificate : PointerCertificateView view) (data : O.Data)
    (cyclePoint : Fin view.logT → F128) : Prop :=
  ∀ mirror record, pointerResidual certificate data cyclePoint mirror record = 0

end BinaryJoltQed.Piop.Integer.Bridge
