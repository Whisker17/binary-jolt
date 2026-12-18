import BinaryJoltQed.Piop.Integer.Defs.Configured
import BinaryJoltQed.Piop.Integer.Defs.Cycle

/-!
# The pointer and coverage checks at the router's cycle point

Each cycle challenge binds a coordinate of the host Sum-check and of the deferred
identities. The coverage identity is multilinear. Each mirror identity has degree at
most two per coordinate, since it multiplies a digit opening by its reflected opening.
The same draws test all records. A separate coefficient per chunk checks that every
allocated padding record has a zero pointer.

## Main definitions

* `PointerColumns` restores digit zero from the stored indicators.
* `PointerColumns.ResidualsVanish` restricts the identities to the challenges drawn so far.
* `PointerColumns.withPadding` specializes the last certificate read to the padding draws.
* `PointerColumns.ReadsAgree` relates the certificate to the stored indicators.
* `SharedCycle.inputLanguage` and `SharedCycle.outputLanguage` give the claims on either
  side of the batch. The output uses the input language of record preparation.

## Main results

The statements are in `Piop/Integer/SharedCycleStatements.lean`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer

open Interactive Hosted Bridge Records Verifier.Transcript

variable {bundle : OracleBundle} {view : BridgeView bundle}

/-- The committed indicators of the cycle pointers, in increasing digit order.
Chunk zero holds the low cycle bits. Each chunk omits its zero indicator.
`crates/binary-jolt-arith/src/family/pointer.rs::Pointer` -/
structure PointerColumns (view : BridgeView bundle) where
  /-- The number of chunks in one pointer. -/
  digits : ℕ
  /-- The number of cycle coordinates in each chunk. -/
  width : Fin digits → ℕ
  /-- Every digit fits a table window. -/
  widths : ∀ chunk, width chunk ∈ Finset.Icc 1 12
  /-- The chunks cover the cycle point exactly. -/
  total : (∑ chunk, width chunk) = view.logT
  /-- Ranks with a physical span, including padding in a padded layout. -/
  allocated : Fin (2 ^ view.logRecords) → Bool
  /-- Every live rank has physical cells in the original commitment. -/
  liveAllocated : ∀ rank : Fin (2 ^ view.logRecords), rank.val < view.live → allocated rank = true
  /-- Column number `index` stores the indicator for digit value `index + 1`. -/
  committed : bundle.Data → Fin (2 ^ view.logRecords) →
    (chunk : Fin digits) → Fin (2 ^ width chunk - 1) → Bool

namespace PointerColumns

variable (columns : PointerColumns view)

/-- A padded layout stores indicators even on dead ranks. Only ranks without
a physical span have zero indicators by construction.
`crates/binary-jolt-arith/src/integer/advice.rs::AdviceLayout::padded`,
`crates/binary-jolt-verifier/src/bitz/bridge/certificate.rs::PointerCertificate::claims` -/
def stored (data : bundle.Data) (rank : Fin (2 ^ view.logRecords)) (chunk : Fin columns.digits)
    (index : Fin (2 ^ columns.width chunk - 1)) : Bool :=
  if columns.allocated rank then columns.committed data rank chunk index else false

/-- The low coordinate of a chunk at the cycle point. -/
def offset (chunk : Fin columns.digits) : ℕ :=
  ((List.ofFn columns.width).take chunk.val).sum

/-- The stored indicators encode exactly the digits of the named cycle.
`crates/binary-jolt-arith/src/family/pointer.rs::Pointer::indicators` -/
def Encodes (data : bundle.Data) (rank : Fin (2 ^ view.logRecords))
    (cycle : Fin (2 ^ view.logT)) : Prop :=
  ∀ chunk index, columns.stored data rank chunk index =
    decide (index.val + 1 = cycle.val / 2 ^ columns.offset chunk % 2 ^ columns.width chunk)

/-- Live records name cycles. The indicators of a dead record must all be zero,
including those backed by physical cells in a padded layout.
`crates/binary-jolt-verifier/src/stages/link/pointer.rs::AuxRead::add_padding` -/
def Valid (data : bundle.Data) : Prop :=
  (∀ rank : Fin (2 ^ view.logRecords), rank.val < view.live →
    ∃ cycle, columns.Encodes data rank cycle) ∧
  ∀ rank : Fin (2 ^ view.logRecords), view.live ≤ rank.val →
    ∀ chunk index, columns.stored data rank chunk index = false

/-- The extension of a digit table. Eliminating the zero digit contributes the weight
of zero to the constant and to the coefficient of every stored bit.
`crates/binary-jolt-verifier/src/stages/link/pointer.rs::AuxRead::digit` -/
def digitAt (data : bundle.Data) (rank : Fin (2 ^ view.logRecords)) (chunk : Fin columns.digits)
    (point : Fin (columns.width chunk) → F128) : F128 :=
  cubeWeight point 0 + ∑ index : Fin (2 ^ columns.width chunk - 1),
    if columns.stored data rank chunk index then
      cubeWeight point (index.val + 1) + cubeWeight point 0
    else 0

/-- The product of the direct digit evaluations. The coordinate ranges are disjoint
even for invalid pointers, so this is multilinear in the cycle point. -/
def pointerAt (data : bundle.Data) (rank : Fin (2 ^ view.logRecords))
    (point : Fin view.logT → F128) : F128 :=
  ∏ chunk, columns.digitAt data rank chunk
    (Records.subPoint point (columns.offset chunk) (columns.width chunk))

/-- The difference between the reflected product and the public mirror target.
`crates/binary-jolt-verifier/src/stages/link/pointer.rs::MirrorCertificate::residual` -/
def mirrorAt (data : bundle.Data) (rank : Fin (2 ^ view.logRecords))
    (point : Fin view.logT → F128) (chunk : Fin columns.digits) : F128 :=
  let direct := Records.subPoint point (columns.offset chunk) (columns.width chunk)
  columns.digitAt data rank chunk direct * columns.digitAt data rank chunk (fun i => 1 + direct i) +
    ∏ i, direct i * (1 + direct i)

/-- The padding check for one chunk reads the sum of its nonzero indicators.
With the mirror check this sum vanishes exactly for the zero digit.
`crates/binary-jolt-verifier/src/stages/link/pointer.rs::AuxRead::add_padding` -/
def paddingAt (data : bundle.Data) (rank : Fin (2 ^ view.logRecords))
    (chunk : Fin columns.digits) : F128 :=
  ∑ index, if columns.stored data rank chunk index then (1 : F128) else 0

/-- The coverage, mirror and padding identities at one point. A one-bit digit
needs only the padding check because either choice of its indicator is one-hot.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::check_coverage` -/
def VanishAt (data : bundle.Data) (point : Fin view.logT → F128) : Prop :=
  multilinearAt point (liveCountTable view data) = multilinearAt point (view.adviceTable data) ∧
  (∀ rank chunk, 1 < columns.width chunk → columns.mirrorAt data rank point chunk = 0) ∧
  ∀ rank : Fin (2 ^ view.logRecords), view.live ≤ rank.val →
    ∀ chunk, columns.paddingAt data rank chunk = 0

/-- After the first `bound` rounds the residuals must vanish for every continuation
of the cycle point. The remaining coordinates range over the whole field since the
mirror identities can have degree two. -/
def ResidualsVanish (data : bundle.Data) {bound : ℕ} (draws : Fin bound → F128) : Prop :=
  ∀ point : Fin view.logT → F128,
    (∀ index : Fin view.logT, ∀ earlier : index.val < bound,
      point index = draws ⟨index.val, earlier⟩) → columns.VanishAt data point

/-- The number of coefficients before a chunk. Each chunk takes a padding coefficient
and each wider chunk takes its mirror coefficient first.
`crates/binary-jolt-verifier/src/stages/link/pointer.rs::MirrorCoefficients::split` -/
def drawOffset (count : ℕ) : ℕ :=
  (((List.ofFn columns.width).take count).map fun width => if 1 < width then 2 else 1).sum

/-- The last certificate read combines the indicators of all chunks. Its coefficient
for a chunk follows the mirror coefficient when that chunk has one.
`crates/binary-jolt-verifier/src/stages/link/pointer.rs::MirrorCoefficients::split` -/
def paddingRead (data : bundle.Data) (rank : Fin (2 ^ view.logRecords))
    (coefficients : List F128) : F128 :=
  ∑ chunk : Fin columns.digits, coefficients.getD (columns.drawOffset (chunk.val + 1) - 1) 0 *
    columns.paddingAt data rank chunk

-- CHECK: crates/binary-jolt-verifier/src/stages/link/pointer.rs::MirrorCertificate::new_with_tables
-- gives the padding read its coefficients when preparing the certificate.
/-- The certificate reads at the preparation draws. Only the final read depends on
the padding coefficients. The direct and reflected reads use the cycle point alone.
`crates/binary-jolt-verifier/src/stages/link/pointer.rs::MirrorCertificate::new_with_tables` -/
def withPadding (certificate : PointerCertificateView view)
    (coefficients : Fin certificate.mirrorCount → F128) (data : bundle.Data)
    (point : Fin view.logT → F128) : Fin certificate.readCount → Fin (2 ^ view.logRecords) → F128 :=
  certificate.readTable data point coefficients

-- CHECK: crates/binary-jolt-verifier/src/bitz/bridge/certificate.rs::PointerRelation::residual
-- evaluates the mirror terms at the cycle point and uses the last read on dead ranks.
/-- **The certificate reads the committed pointer digits.** The reflected products
use the cycle point. The last read uses the padding coefficients. The residual
includes this read on every dead rank, even before testing one-hotness.
`crates/binary-jolt-verifier/src/bitz/bridge/certificate.rs::PointerRelation::residual` -/
structure ReadsAgree (certificateAt : (Fin view.logT → F128) → PointerCertificateView view) :
    Prop where
  /-- The bridge uses the product of the digit indicators at Boolean cycles. -/
  indicators : ∀ (data : bundle.Data) (rank : Fin (2 ^ view.logRecords)),
    rank.val < view.live → ∀ cycle : Fin (2 ^ view.logT),
    view.pointerIndicator data rank cycle =
      columns.pointerAt data rank (fun index => Bridge.bitValue cycle.val index.val)
  /-- The first reads are the pointer's direct digits. -/
  digitCount : ∀ point, (certificateAt point).digitCount = columns.digits
  /-- Each direct read uses precisely the cycle coordinates of its chunk. -/
  direct : ∀ point data rank chunk,
    let index := Fin.cast (digitCount point) chunk
    (certificateAt point).readTable data point 0 ((certificateAt point).digit chunk) rank =
      columns.digitAt data rank index
        (Records.subPoint point (columns.offset index) (columns.width index))
  /-- The coefficient vector contains one entry per mirror and one per padding check. -/
  mirrorCount : ∀ point, (certificateAt point).mirrorCount = columns.drawOffset columns.digits
  /-- Direct and reflected reads precede the single padding read. -/
  readCount : ∀ point, (certificateAt point).readCount = (certificateAt point).mirrorCount + 1
  /-- The mirror coefficients test the reflected products. Fixing the padding
  read separately lets the input language quantify over every possible last read. -/
  residual : ∀ point data (rank : Fin (2 ^ view.logRecords))
      (padding coefficients : Fin (certificateAt point).mirrorCount → F128),
    MvPolynomial.eval
      (fun read : Option (Fin (certificateAt point).readCount) => read.elim
        (if rank.val < view.live then 1 else 0)
        fun index => withPadding (certificateAt point) padding data point index rank)
      ((certificateAt point).residual point coefficients) =
    (if rank.val < view.live then 0 else columns.paddingRead data rank (List.ofFn padding)) +
    ∑ chunk : Fin columns.digits,
      if 1 < columns.width chunk then
        (List.ofFn coefficients).getD (columns.drawOffset chunk.val) 0 *
          columns.mirrorAt data rank point chunk
      else 0

/-- The numeric value of a pointer once each digit has at most one stored indicator.
A missing indicator contributes zero, the omitted digit.
`crates/binary-jolt-arith/src/family/pointer.rs::Pointer::indicators` -/
def decodedCycle (data : bundle.Data) (rank : Fin (2 ^ view.logRecords)) : ℕ :=
  ∑ chunk, 2 ^ columns.offset chunk *
    ∑ index : Fin (2 ^ columns.width chunk - 1),
      if columns.stored data rank chunk index then index.val + 1 else 0

-- CHECK: `crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::tiles`
-- indexes the committed records before the trace supplies their virtual operands.
/-- **The decoder and native table identities of an M placement.** The decoder need
only return records on valid pointers. The cycle test must establish validity before
using the decoded records. Class codes depend solely on the placement.
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::tiles`,
`crates/binary-jolt-verifier/src/bitz/bridge/classes.rs::membership_at` -/
structure Placement (layout : ConfiguredLayout) (witness : layout.Witness)
    (registration : Registration view.logRecords view.sourceCount) (data : bundle.Data) :
    Prop where
  /-- Cycle indices refer to the configured trace. -/
  traceLength : view.logT = layout.logT
  /-- The public census fixes the number of live ranks. -/
  live : view.live = (MOpcode.all.map layout.layout.counts).sum
  /-- On valid indicators the decoder returns the advertised numbers of records. -/
  counts : columns.Valid data → ∀ opcode,
    (layout.decoded witness opcode).length = layout.layout.counts opcode
  /-- The placement determines the class and index and the decoder reads the same digits. -/
  decode : columns.Valid data → ∀ rank : Fin (2 ^ view.logRecords), rank.val < view.live →
    ∃ (opcode : MOpcode) (index : ℕ) (record : Constraints.Run.CommittedMRecord),
      layout.rankRecord rank = some (opcode, index) ∧ index < layout.layout.counts opcode ∧
      (layout.decoded witness opcode)[index]? = some record ∧
      registration.recordCode rank = opcode.index.val ∧
      record.cycle = columns.decodedCycle data rank
  /-- The advice and immediate inputs to membership come from the fetched row. -/
  nativeSources : ∀ cycle : Fin (2 ^ view.logT),
    let time := Fin.cast (congrArg (2 ^ ·) traceLength) cycle
    let fetched := layout.row witness time
    view.adviceTable data cycle = (if fetched.variant = some .ADVICE then 1 else 0) ∧
    view.sourceTable registration.adviceSource data ⟨0, Nat.two_pow_pos _⟩ cycle =
      view.adviceTable data cycle ∧
    (∑ bit, bitPacking bit * view.sourceTable registration.immSource data bit cycle) =
      rawField fetched.imm.toNat

end PointerColumns

/-- The cycle host with the pending slot gather and the pointer certificate that
record preparation uses at the resulting cycle point.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
structure SharedCycle (view : BridgeView bundle) where
  /-- The sources and reads in registration order. -/
  plan : CyclePlan view
  /-- One weight per source from coverage registration. -/
  weights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128
  /-- Only live ranks can contribute to a pushed weight. -/
  supported : ∀ index, WeightsOnLive view.live (weights index)
  /-- The word-bit point, coefficients and residual of the slot prefix. -/
  pending : PendingCycleClaim view.sourceCount
  /-- The committed digits of the M pointers. -/
  columns : PointerColumns view
  /-- The certificate formed at the native cycle point. -/
  certificateAt : (Fin view.logT → F128) → PointerCertificateView view
  /-- The certificate and the gather use the same indicators. -/
  reads : columns.ReadsAgree certificateAt

namespace SharedCycle

variable (batch : SharedCycle view) {shape : NativeShape} (native : NativePart bundle shape)

/-- The host's true sums together with the global identities before any cycle draws.
The M table alone accounts for the advice selector in the supported configurations. -/
def inputLanguage : Set ((Fin (shape.claimCount + [batch.plan.shape].length) → F128) × bundle.Data) :=
  {input | input ∈ hostInputLanguage native (singleMember (batch.plan.member batch.weights batch.pending)) ∧
    (∀ cycle, liveCountTable view input.2 cycle = view.adviceTable input.2 cycle) ∧
    batch.columns.Valid input.2}

-- CHECK: crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::prepare
-- draws mirror and padding coefficients together. PointerCertified quantifies over that vector.
/-- The true native and gather outputs and the exact input claims of record preparation.
The host retains the native values for later batches. Record preparation reads the coverage
and the pointer certificate at the same point as the gather. Before preparation draws
coefficients, the certificate must hold for every specialization of the padding read.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::prepare` -/
def outputLanguage : Set (HostOutput shape [batch.plan.shape] × bundle.Data) :=
  {output | output ∈ hostOutputLanguage native (singleMember (batch.plan.member batch.weights batch.pending)) ∧
    let point := tailPoint view.logT output.1.1
    (batch.plan.recordInput output.1, output.2) ∈ recordPreparationInputLanguage view
      (batch.certificateAt point) batch.weights batch.pending.bitPoint point batch.plan.reads.get}

end SharedCycle

end BinaryJoltQed.Piop.Integer
