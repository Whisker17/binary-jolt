import BinaryJoltQed.Piop.Integer.Exponent.Defs.Protocol

/-!
# Leaf claims in logical bit order

The exponent argument weights the input bits and each level of partial bits separately.
The record layout then assigns those weights to committed sources. A complemented bit
can contribute to two sources, and a padding bit contributes a public constant.

## Main definitions

* `ExponentSchedule.AuxiliaryTables` gives each level its own coordinates.
* `LogicalSources` partitions logical bits before the change of split values.
* `LogicalClaims` separates decoder, native, advice and auxiliary claims.

## Main results

`ExponentHandoff` in `Records/Statements.lean` relates these claims to the source splits.
-/

namespace BinaryJoltQed.Piop.Integer

open Interactive Interaction OracleComp BF128Ghash

namespace ExponentSchedule

variable {inputLogBits : ℕ} (schedule : ExponentSchedule inputLogBits)

/-- **The auxiliary tables**: for each nonterminal level $k$, the $2^{c_k + 7}$ partial bits of
level $k$, which are the bits of level $k + 1$.
`crates/binary-jolt-verifier/src/bitz/plan/geometry.rs::Levels::aux_layout` -/
abbrev AuxiliaryTables : Type :=
  (level : Fin schedule.nonterminalCount) → Fin (2 ^ schedule.logBits (level.val + 1)) → Bool

/-- Query one level of the auxiliary commitment in its local coordinates.
`crates/binary-jolt-verifier/src/bitz/auxiliary/reduce.rs::AuxMember` -/
@[reducible]
def tableInterface : OracleInterface schedule.AuxiliaryTables where
  Query := (level : Fin schedule.nonterminalCount) × (Fin (schedule.logBits (level.val + 1)) →
    ConcreteBF128Ghash)
  spec := ((level : Fin schedule.nonterminalCount) × (Fin (schedule.logBits (level.val + 1)) →
    ConcreteBF128Ghash)) →ₒ ConcreteBF128Ghash
  answer tables query := multilinearAt query.2 fun index => bitValue (tables query.1 index)

/-- **The bits of each level** read from the input bits and the auxiliary tables: level 0 is the
input bits and level $k + 1$ is auxiliary table $k$. Past the terminal level every bit is false. -/
def logicalBits (bits : Fin (2 ^ inputLogBits) → Bool) (tables : schedule.AuxiliaryTables) :
    ℕ → ℕ → Bool
  | 0 => boundedBits bits
  | level + 1 =>
    if h : level < schedule.nonterminalCount then boundedBits (tables ⟨level, h⟩)
    else fun _ => false

/-- The honest auxiliary tables: the honest bits of levels $1, \dots, L - 1$. -/
def honestAuxiliaryTables {prime : ℕ} (point : Fin inputLogBits → ZMod prime)
    (bits : Fin (2 ^ inputLogBits) → Bool) : schedule.AuxiliaryTables :=
  fun level index => schedule.honestLevelBit point (boundedBits bits) (level.val + 1) index

end ExponentSchedule

/-- The kind determines which phase closes a claim. The source catalogue supplies
the opcode and the identity of the word or flag.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::PieceClass` -/
inductive PieceKind
  /-- A native word of an opcode's records (`PieceClass::Native`). -/
  | native
  /-- An advice word (`PieceClass::Advice`). -/
  | advice
  /-- A quotient word, closed by the decoder (`PieceClass::Quotient`). -/
  | quotient
  /-- A gap word, closed by the decoder (`PieceClass::Gap`). -/
  | gap
  deriving DecidableEq

/-- Whether a kind is a decoder input (quotient or gap).
`crates/binary-jolt-verifier/src/bitz/leaves.rs::BoundPiece::is_decoder` -/
def PieceKind.IsDecoder : PieceKind → Bool
  | .quotient | .gap => true
  | .native | .advice => false

/-- A partition of the input bits for the logical claim. The change of split values
accounts for the sign and padding contributions before opening the physical sources.
`crates/binary-jolt-verifier/src/bitz/leaves/compile.rs::original` -/
structure LogicalSources (logBits : ℕ) where
  /-- The number of classes. -/
  pieceCount : ℕ
  /-- The class of each input bit. -/
  pieceOf : Fin (2 ^ logBits) → Fin pieceCount
  /-- The kind of each class. -/
  kind : Fin pieceCount → PieceKind

/-- The split values of the combined claim: one per source class of the input bits and one per
auxiliary table. -/
abbrev SplitValues {inputLogBits : ℕ} (schedule : ExponentSchedule inputLogBits)
    (sources : LogicalSources inputLogBits) : Type :=
  (Fin sources.pieceCount → ConcreteBF128Ghash) × (Fin schedule.nonterminalCount → ConcreteBF128Ghash)

/-- **A pending claim on the input bits**, for one source class: the class index and kind, a
weight on the input bits (zero outside the class) and the claimed value
$\sum_s W(s) \, x_s$.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::BoundPiece` -/
structure LogicalClaim (logBits : ℕ) where
  /-- The index of the source class. -/
  piece : ℕ
  /-- The kind of the source class. -/
  kind : PieceKind
  /-- The weight on the input bits. -/
  weight : Fin (2 ^ logBits) → ConcreteBF128Ghash
  /-- The claimed value. -/
  value : ConcreteBF128Ghash

/-- A claim on the input bits holds: its value is the weighted sum of the bits. -/
def LogicalClaim.Holds {logBits : ℕ} (claim : LogicalClaim logBits)
    (bits : Fin (2 ^ logBits) → Bool) : Prop :=
  claim.value = ∑ index, claim.weight index * bitValue (bits index)

/-- A claim on an auxiliary table holds: its value is the weighted sum of the table's bits. -/
def AuxiliaryClaim.HoldsOnTable {inputLogBits : ℕ} {schedule : ExponentSchedule inputLogBits}
    {level : Fin schedule.nonterminalCount} (claim : AuxiliaryClaim schedule level)
    (table : Fin (2 ^ schedule.logBits (level.val + 1)) → Bool) : Prop :=
  claim.value = ∑ index, claim.weight index * bitValue (table index)

/-- **The normalized claims**: the native and advice claims on the input bits and one claim per
auxiliary table. `crates/binary-jolt-verifier/src/bitz/leaves.rs::NormalizedLeaves` -/
structure NormalizedClaims {inputLogBits : ℕ} (schedule : ExponentSchedule inputLogBits) where
  /-- The claims on native source classes. -/
  native : List (LogicalClaim inputLogBits)
  /-- The claims on advice source classes. -/
  advice : List (LogicalClaim inputLogBits)
  /-- The claim on each auxiliary table. -/
  auxiliary : (level : Fin schedule.nonterminalCount) → AuxiliaryClaim schedule level

/-- **The output of the exponent argument**: the decoder pieces (quotient and gap classes), which
the decoder closes, and the normalized claims.
`crates/binary-jolt-verifier/src/bitz/front.rs::IntegerFront` -/
structure LogicalClaims {inputLogBits : ℕ} (schedule : ExponentSchedule inputLogBits) where
  /-- The decoder pieces. -/
  decoder : List (LogicalClaim inputLogBits)
  /-- The normalized claims. -/
  normalized : NormalizedClaims schedule

/-- Every pending claim holds on the input bits and the auxiliary tables. -/
def LogicalClaims.Holds {inputLogBits : ℕ} {schedule : ExponentSchedule inputLogBits}
    (claims : LogicalClaims schedule) (bits : Fin (2 ^ inputLogBits) → Bool)
    (tables : schedule.AuxiliaryTables) : Prop :=
  (∀ claim ∈ claims.decoder, claim.Holds bits) ∧
    (∀ claim ∈ claims.normalized.native, claim.Holds bits) ∧
    (∀ claim ∈ claims.normalized.advice, claim.Holds bits) ∧
    ∀ level, (claims.normalized.auxiliary level).HoldsOnTable (tables level)

/-- The claims of the source classes, from the weight on the input bits and the split value of
each class: class $p$ gets the weight restricted to its bits.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::CompiledLeaves::bind` -/
def boundPieces {logBits : ℕ} (sources : LogicalSources logBits)
    (weight : Fin (2 ^ logBits) → ConcreteBF128Ghash)
    (splits : Fin sources.pieceCount → ConcreteBF128Ghash) : List (LogicalClaim logBits) :=
  (List.finRange sources.pieceCount).map fun (piece : Fin sources.pieceCount) =>
    ⟨piece.val, sources.kind piece,
      fun index => if sources.pieceOf index = piece then weight index else 0, splits piece⟩

/-- **The split of the decoder pieces**: the pieces that are not decoder inputs, and the decoder
inputs. `crates/binary-jolt-verifier/src/bitz/leaves.rs::BoundLeaves::split_decoder` -/
def splitDecoder {logBits : ℕ} (pieces : List (LogicalClaim logBits)) :
    List (LogicalClaim logBits) × List (LogicalClaim logBits) :=
  (pieces.filter fun claim => !claim.kind.IsDecoder, pieces.filter fun claim => claim.kind.IsDecoder)

/-- **The normalized claims** of the pieces that are not decoder inputs, and the auxiliary
claims: native pieces become native claims and advice pieces advice claims.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::BoundLeaves::normalize_endpoints`
-- NOTE: Rust also appends the endpoints of the sparse members, which this front passes as empty
-- (`front.rs::verify_prepared` calls `normalize_endpoints(Default::default())`). -/
def normalizeEndpoints {inputLogBits : ℕ} {schedule : ExponentSchedule inputLogBits}
    (pieces : List (LogicalClaim inputLogBits))
    (auxiliary : (level : Fin schedule.nonterminalCount) → AuxiliaryClaim schedule level) :
    NormalizedClaims schedule where
  native := pieces.filter fun claim => claim.kind = .native
  advice := pieces.filter fun claim => claim.kind = .advice
  auxiliary := auxiliary

namespace ExponentSchedule

variable {inputLogBits : ℕ} (schedule : ExponentSchedule inputLogBits)

/-- **The pending claims** from the leaf point, the equation coefficients and the split values:
the claims of the source classes on the combined weight of table 0, split into decoder pieces
and the rest, and the claim on each auxiliary table with the combined weight of table $k + 1$. -/
def logicalClaims {prime : ℕ} (sources : LogicalSources inputLogBits)
    (point : Fin inputLogBits → ZMod prime)
    (leafPoint : Fin (schedule.parentVars schedule.layerCount) → ConcreteBF128Ghash)
    (coefficients : Fin schedule.equationCount → ConcreteBF128Ghash)
    (splits : SplitValues schedule sources) : LogicalClaims schedule :=
  let pieces := splitDecoder (boundPieces sources
    (fun index => schedule.tableWeight point leafPoint coefficients 0 index) splits.1)
  ⟨pieces.2, normalizeEndpoints pieces.1 fun level =>
    ⟨fun index => schedule.tableWeight point leafPoint coefficients (level + 1) index,
      splits.2 level⟩⟩

end ExponentSchedule

section

variable (system : IntegerSystem) (levels : ExponentSchedule system.logBits)

/-- The logical bits and the live intervals of the auxiliary commitment. -/
@[reducible]
def logicalOracles : OracleBundle :=
  (integerBitsOracle system).sum (OracleBundle.of levels.AuxiliaryTables levels.tableInterface)

/-- Each split value equals the evaluation on its own logical table. -/
def logicalClaimsLanguage : Set (LogicalClaims levels × (logicalOracles system levels).Data) :=
  {output | output.1.Holds output.2.1 output.2.2}

end

end BinaryJoltQed.Piop.Integer
