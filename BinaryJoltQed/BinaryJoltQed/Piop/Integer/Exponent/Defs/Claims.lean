import BinaryJoltQed.Piop.Integer.Exponent.Defs.ProtocolSpec

/-!
# Binding the leaf claims to the configured and auxiliary tables

The verifier assigns the split values in class order and then in level order. It separates
the quotient and gap pieces for the sparse prologue. The native and advice claims retain the
opcode, source and local weights needed to place them on the committed records.

## Main definitions

* `AuxiliaryClaim.payloadWeight`: the level weight extended to the whole commitment.
* `ExponentClaims`, `ExponentClaims.Holds`: the pending claims and their truth on the two tables.
* `ExponentClaims.decoder`, `native`, `advice`, `sparseShape`, `prologueInput`: the endpoints.
* `honestSplits`, `boundValues`, `exponentClaims`: the split message and the verifier's binding.

## Main results

`AuxiliaryClaimSumEq` in `Statements.lean` identifies each level sum with a full payload sum.
-/

namespace BinaryJoltQed.Piop.Integer

open BF128Ghash Records

/-- The pending claim on the partial bits of one nonterminal level.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::AuxiliaryEndpoint` -/
structure AuxiliaryClaim {inputLogBits : ℕ} (schedule : ExponentSchedule inputLogBits)
    (level : Fin schedule.nonterminalCount) where
  /-- The weight in local bit order, with seven low bits selecting a bit of a partial. -/
  weight : Fin (2 ^ schedule.logBits (level.val + 1)) → ConcreteBF128Ghash
  /-- The split value for this level. -/
  value : ConcreteBF128Ghash

namespace AuxiliaryClaim

variable {inputLogBits : ℕ} {schedule : ExponentSchedule inputLogBits}
    {level : Fin schedule.nonterminalCount} (claim : AuxiliaryClaim schedule level)

/-- The weight on the whole payload, zero before the level and after its last bit.
`crates/binary-jolt-verifier/src/bitz/auxiliary/reduce.rs::AuxMember` -/
def payloadWeight (index : ℕ) : ConcreteBF128Ghash :=
  let start := schedule.auxiliaryOffset level
  if start ≤ index then pointAt claim.weight (index - start) else 0

/-- The claimed value is the weighted sum of the partial bits at their planned offset. -/
def Holds (payload : schedule.AuxiliaryPayload) : Prop :=
  claim.value = ∑ index, claim.weight index * bitValue (schedule.auxiliaryBit payload level index)

end AuxiliaryClaim

variable (sources : LeafSources) (schedule : ExponentSchedule sources.system.logBits)

/-- The verifier retains the combined logical weight and exactly one value per source. This
fixes every original claim's identity and weight before routing. Auxiliary claims are indexed
by their nonterminal levels.
`crates/binary-jolt-verifier/src/bitz/front.rs::IntegerFront` -/
structure ExponentClaims where
  /-- The logical weight of table zero. -/
  weight : Fin (2 ^ sources.system.logBits) → ConcreteBF128Ghash
  /-- Each source's value in first-use order. -/
  original : Fin sources.classes.length → ConcreteBF128Ghash
  /-- The claim on each table of partial bits. -/
  auxiliary : (level : Fin schedule.nonterminalCount) → AuxiliaryClaim schedule level

namespace ExponentClaims

variable {sources schedule} (claims : ExponentClaims sources schedule)

/-- Each value is paired with the weight compiled for its own opcode and source.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::CompiledLeaves::bind` -/
def boundPiece (index : Fin sources.classes.length) : OriginalClaim sources :=
  ⟨index, sources.sourceWeight claims.weight (sources.classes.get index), claims.original index⟩

/-- Every configured source claim and every auxiliary claim holds. Indexing all the classes
before routing precludes omitting a claim or substituting one source for another. -/
def Holds (data : sources.bundle.Data) (payload : schedule.AuxiliaryPayload) : Prop :=
  (∀ index, (claims.boundPiece index).Holds data) ∧
    ∀ level, (claims.auxiliary level).Holds payload

/-- The original pieces in the order of the prover's values. -/
def boundPieces : List (OriginalClaim sources) :=
  (List.finRange sources.classes.length).map claims.boundPiece

/-- The quotient and gap claims, with the opcode and local weights used by the decoder.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::BoundLeaves::split_decoder` -/
def decoder : List (DecoderPiece × ConcreteBF128Ghash) :=
  claims.boundPieces.filterMap fun claim =>
    match claim.piece.source with
    | .decoded part => some (⟨claim.piece.opcode, part, claim.weight⟩, claim.value)
    | _ => none

/-- Native gathers, grouped later by source after `OriginalClaim.onTiles`.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::BoundLeaves::normalize_endpoints` -/
def native : List (OriginalClaim sources) :=
  claims.boundPieces.filter fun claim => claim.piece.source.nativeCode.isSome

/-- The functionals on live advice words. Sparse members add their own endpoints later.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::BoundLeaves::normalize_endpoints` -/
def advice : List (OriginalClaim sources) :=
  claims.boundPieces.filter fun claim => decide (claim.piece.source = .word .advice)

/-- The sparse prologue uses one class block per reserved opcode, including classes with
zero live records. The split order determines its decoder inputs.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::m_blocks`,
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::draw` -/
def sparseShape : SparseShape where
  blocks := sources.layout.classBlocks
  decoderPieces := claims.decoder.map fun entry =>
    let piece := entry.1
    ⟨sources.classes.idxOf ⟨piece.opcode, .decoded piece.part⟩, piece.opcode, piece.part⟩
  auxiliary := if schedule.hasAuxiliary then
    some ⟨schedule.payloadLog, schedule.nonterminalCount⟩
    else none

/-- The split values in the order of the decoder and auxiliary weights. -/
def prologueInput : PrologueInput claims.sparseShape where
  decoderValues index := (claims.decoder.get (Fin.cast (by simp [sparseShape]) index)).2
  auxiliaryValues index := pointAt (fun level => (claims.auxiliary level).value) index
  decoderWeight index := (claims.decoder.get (Fin.cast (by simp [sparseShape]) index)).1.weight
  auxiliaryWeight index := pointAt (fun level => (claims.auxiliary level).payloadWeight) index

/-- The prologue sees the same records, public padding and complete auxiliary payload. -/
def sparseSources (data : sources.bundle.Data) (payload : schedule.AuxiliaryPayload) :
    SparseSources claims.sparseShape where
  live := sources.records data
  auxiliaryTable index := bitValue (boundedBits payload index)

end ExponentClaims

/-- The honest values in split order. The prover sends this vector only for multiple pieces. -/
def honestSplits (weight : ℕ → ℕ → ConcreteBF128Ghash)
    (data : sources.bundle.Data) (payload : schedule.AuxiliaryPayload) :
    Fin (pieceCount schedule sources) → ConcreteBF128Ghash :=
  Fin.append (sources.honestSplit data (fun index => weight 0 index))
    fun level : Fin schedule.nonterminalCount =>
      ∑ index : Fin (2 ^ schedule.logBits (level.val + 1)),
        weight (level.val + 1) index * bitValue (schedule.auxiliaryBit payload level index)

/-- The verifier assigns the adjusted target to a single piece. With no pieces the sum is
empty and the check requires target zero.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::CompiledLeaves::bind` -/
def boundValues (target : ConcreteBF128Ghash)
    (sent : Fin (splitArity schedule sources) → ConcreteBF128Ghash) :
    Fin (pieceCount schedule sources) → ConcreteBF128Ghash :=
  fun index => if 1 < pieceCount schedule sources then pointAt sent index else target

/-- Original claims precede the auxiliary claims in split order. -/
def exponentClaims (weight : ℕ → ℕ → ConcreteBF128Ghash)
    (values : Fin (pieceCount schedule sources) → ConcreteBF128Ghash) :
    ExponentClaims sources schedule where
  weight index := weight 0 index
  original index := values (index.castAdd schedule.nonterminalCount)
  auxiliary level := ⟨fun index => weight (level.val + 1) index,
    values (Fin.natAdd sources.classes.length level)⟩

end BinaryJoltQed.Piop.Integer
