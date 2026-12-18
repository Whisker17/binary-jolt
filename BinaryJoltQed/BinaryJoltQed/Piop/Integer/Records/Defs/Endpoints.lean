import BinaryJoltQed.Piop.Field
import BinaryJoltQed.Piop.Integer.Records.Defs.Layout

/-!
# From reported sparse endpoints to claims on the committed bits

The verifier registers each reported value against the source it reads. A comparison
can include public padding. Native claims range over live records, and advice weights
vanish on the inactive suffix, so registration removes the public padding contribution.
The auxiliary member sends partial evaluations on the entire committed table.

## Main definitions

* `SparseOracle`, `SparseColumn`, `SparsePending.Holds`: the bits and the claims on them.
* `registerComparison`, `registerDecoder`, `registerSignExtension`, `registerAuxiliary`:
  the claims the verifier passes to the bridge and the auxiliary opening.

## Main results

The registration statements are in `Piop/Integer/Records/Statements.lean`.
-/

namespace BinaryJoltQed.Piop.Integer.Records

open scoped BigOperators
open BF128Ghash

/-- The field of the prologue, the GHASH field (Rust `F128`). -/
abbrev SparseField := ConcreteBF128Ghash

/-- A Boolean value in the field. -/
def boolField (bit : Bool) : SparseField :=
  if bit then 1 else 0

/-- Coordinate `index` of a vector, zero past the end. -/
def drawAt {count : ℕ} (draws : Fin count → SparseField) (index : ℕ) : SparseField :=
  if hIndex : index < count then draws ⟨index, hIndex⟩ else 0

/-- The number of low variables of the auxiliary partials, giving 128 values.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/columns.rs::PARTIALS` -/
def auxiliaryPartialBits : ℕ := 7

/-- **The committed bits used by sparse claims.** The bridge reads native fields through
pointers and advice through its placement. Position indicators remain separate because
registration must check them against the actual columns, even for a dishonest report.
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::SourceId` -/
structure SparseOracle where
  /-- The native words, flags and raw advice at each opcode's local index. -/
  records : MOpcode → ℕ → MRecord
  /-- The seven stored indicators for values 1 through 7 of each three-bit digit. -/
  indicators : MOpcode → ℕ → Fin 2 → Fin 7 → Bool
  /-- The auxiliary bits, including the tail after the last table. -/
  auxiliary : ℕ → Bool

/-- The column of a linear claim. The advice word has its own commitment placement.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::SparseEndpoints` -/
inductive SparseColumn
  /-- A native word or the advice word. -/
  | word (source : RecordWord)
  /-- A scalar source at bit zero. -/
  | flag (source : RecordFlag)
  /-- A position digit expanded to eight indicators, then padded with zeros to 64. -/
  | position (digit : Fin 2)
  deriving DecidableEq

/-- **One source bit.** A digit's missing zero indicator is one plus the sum of its seven
stored indicators in characteristic two. This formula also defines the evaluation on
columns that do not encode a digit.
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::indicator_one_hot` -/
def SparseOracle.bit (oracle : SparseOracle) (opcode : MOpcode) (index : ℕ)
    (bit : Fin 64) : SparseColumn → SparseField
  | .word source => boolField (((oracle.records opcode index).word source).testBit bit)
  | .flag source => if bit.val = 0 then boolField ((oracle.records opcode index).flag source) else 0
  | .position digit =>
      let stored := oracle.indicators opcode index digit
      if bit.val = 0 then 1 + ∑ column, boolField (stored column)
      else if hColumn : bit.val - 1 < 7 then boolField (stored ⟨bit.val - 1, hColumn⟩)
      else 0

/-- **A claim left for the bridge or the auxiliary opening.** The column point has eight
coordinates. Its last coordinate and the row point index the sum in each partial.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::NormalizedLeaves`,
`crates/binary-jolt-verifier/src/bitz/auxiliary/reduce.rs::AuxCommitted::into_pending` -/
inductive SparsePending
  /-- A weighted sum of bits at one opcode's local record indices. -/
  | linear (opcode : MOpcode) (column : SparseColumn) (records : ℕ)
      (weight : ℕ → Fin 64 → SparseField) (value : SparseField)
  /-- The 128 partials at one point on the auxiliary commitment. -/
  | auxiliary (rowVariables : ℕ) (column : Fin 8 → SparseField)
      (row : Fin rowVariables → SparseField) (partials : Fin (2 ^ auxiliaryPartialBits) → SparseField)

/-- **A pending claim holds** if the indicated committed bits give its reported value.
For raw advice, the weight must itself mask all indices beyond the live count. For
auxiliary partials, all high coordinates participate, including the high column bit.
`crates/binary-jolt-verifier/src/bitz/auxiliary/reduce.rs::AuxMember` -/
def SparsePending.Holds (oracle : SparseOracle) : SparsePending → Prop
  | .linear opcode column records weight value =>
      value = ∑ index ∈ Finset.range records, ∑ bit,
        weight index bit * oracle.bit opcode index bit column
  | .auxiliary rowVariables column row partials =>
      let highPoint := fun index : Fin (1 + rowVariables) =>
        if index.val = 0 then column 7 else drawAt row (index.val - 1)
      ∀ low, partials low = multilinearAt highPoint fun high =>
        boolField (oracle.auxiliary (low.val + 2 ^ auxiliaryPartialBits * high.val))

/-- The public dummy's bit in a source column. Both position digits are zero.
`crates/binary-jolt-arith/src/integer/rv64m.rs::MOpcode::dummy` -/
def SparseColumn.dummyBit (opcode : MOpcode) (bit : Fin 64) : SparseColumn → SparseField
  | .word source => boolField (((dummyRecord opcode).word source).testBit bit)
  | .flag source => if bit.val = 0 then boolField ((dummyRecord opcode).flag source) else 0
  | .position _ => if bit.val = 0 then 1 else 0

/-- **Register a padded value** by removing the dummy contribution on the suffix.
Native reads stop at the live count. Raw advice reads span the capacity, with zero
weight on the suffix because those committed bits are unrestricted.
`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs::word`,
`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs::live_weight` -/
def registerColumn {logCapacity : ℕ} (opcode : MOpcode) (liveCount : ℕ)
    (recordPoint : Fin logCapacity → SparseField) (column : SparseColumn)
    (table : Fin 64 → SparseField) (reported : SparseField) : SparsePending :=
  let suffix := 1 + ∑ index ∈ Finset.range liveCount, cubeWeight recordPoint index
  let dummy := ∑ bit, table bit * column.dummyBit opcode bit
  let advice := column = .word .advice
  .linear opcode column (if advice then 2 ^ logCapacity else liveCount)
    (fun index bit => if advice ∧ liveCount ≤ index then 0 else cubeWeight recordPoint index * table bit)
    (reported + suffix * dummy)

/-- **Normalize the two position claims.** Each digit uses its own three coordinates.
The eight equality weights occupy bits 0 to 7 in a 64-bit source.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::PositionDigitEndpoint::normalize` -/
def registerPositions {logCapacity : ℕ} (opcode : MOpcode) (liveCount : ℕ)
    (recordPoint : Fin logCapacity → SparseField) (positionPoint : Fin 6 → SparseField)
    (low high : SparseField) : List SparsePending :=
  List.ofFn fun digit : Fin 2 =>
    let point := subPoint positionPoint (3 * digit.val) 3
    registerColumn opcode liveCount recordPoint (.position digit)
      (fun bit => if bit.val < 8 then cubeWeight point bit else 0)
      (if digit.val = 0 then low else high)

/-- **Register a comparison key.** Mask bits above the class width. The catalog's
complemented key uses the sign of the same word, so its sign bit also receives the
sum of the masked weights.
`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs::key` -/
def registerKey {logCapacity : ℕ} (opcode : MOpcode) (liveCount : ℕ)
    (recordPoint : Fin logCapacity → SparseField) (key : ComparisonKey)
    (bitPoint : Fin 6 → SparseField) (reported : SparseField) : SparsePending :=
  let table := fun bit : Fin 64 => if bit.val < opcode.width then cubeWeight bitPoint bit else 0
  match key with
  | .word source => registerColumn opcode liveCount recordPoint (.word source) table reported
  | .complement source _ =>
      registerColumn opcode liveCount recordPoint (.word source)
        (fun bit => table bit + if bit.val = opcode.width - 1 then ∑ index, table index else 0)
        reported

/-- The number of values the prover sends for a comparison. Only the signed target
needs the divisor's sign.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::EndpointValues` -/
def LessThanTarget.endpointCount : LessThanTarget → ℕ
  | .divisor => 7
  | .signedDivisor => 8

/-- **Register a comparison report** in the order $L(b), R(b), R(k), D_0, D_1, K, z$
and, for the signed target only, the divisor sign. Rust collects the position claims
separately and normalizes them after the native claims.
`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs::register` -/
def registerComparison {logCapacity : ℕ} (opcode : MOpcode) (liveCount : ℕ)
    (comparison : Comparison) (point : Fin (12 + logCapacity) → SparseField)
    (reported : Fin comparison.target.endpointCount → SparseField) : List SparsePending :=
  let bitPoint := subPoint point 0 6
  let positionPoint := subPoint point 6 6
  let recordPoint := subPoint point 12 logCapacity
  let key := registerKey opcode liveCount recordPoint
  let scalar := fun source => registerColumn opcode liveCount recordPoint (.flag source)
    (fun bit => if bit.val = 0 then 1 else 0)
  let sign := match comparison.target with
    | .divisor => []
    | .signedDivisor =>
        [registerColumn opcode liveCount recordPoint (.word .rs2)
          (fun bit => if bit.val = opcode.width - 1 then 1 else 0) (drawAt reported 7)]
  [key comparison.left bitPoint (drawAt reported 0),
   key comparison.right bitPoint (drawAt reported 1),
   key comparison.right positionPoint (drawAt reported 2),
   scalar .keysDiffer (drawAt reported 5), scalar .zeroDivisor (drawAt reported 6)] ++ sign ++
    registerPositions opcode liveCount recordPoint positionPoint (drawAt reported 3) (drawAt reported 4)

/-- **Register a decoder report** in the order masked advice, low digit, high digit.
The advice word of the public remainder dummy is zero.
`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs::register` -/
def registerDecoder {logCapacity bitVariables : ℕ} (opcode : MOpcode) (liveCount : ℕ)
    (point : Fin (bitVariables + 6 + logCapacity) → SparseField)
    (reported : Fin 3 → SparseField) : List SparsePending :=
  let bitPoint := subPoint point 0 bitVariables
  let positionPoint := subPoint point bitVariables 6
  let recordPoint := subPoint point (bitVariables + 6) logCapacity
  registerColumn opcode liveCount recordPoint (.word .advice)
    (fun bit => if bit.val < opcode.width then cubeWeight bitPoint bit else 0) (reported 0) ::
    registerPositions opcode liveCount recordPoint positionPoint (reported 1) (reported 2)

/-- **The linear destination claim** has value zero. The sign bit receives the sum of
the upper-bit weights. A sign-extended dummy contributes zero for every bit point.
`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs::sign_extension` -/
def registerSignExtension {logCapacity : ℕ} (opcode : MOpcode) (liveCount signBit : ℕ)
    (recordPoint : Fin logCapacity → SparseField) (bitPoint : Fin 6 → SparseField) :
    SparsePending :=
  let upper := ∑ bit ∈ (Finset.range 64).filter (signBit < ·), cubeWeight bitPoint bit
  .linear opcode (.word .rd) liveCount (fun index bit =>
    cubeWeight recordPoint index *
      (if bit.val = signBit then upper else if signBit < bit.val then cubeWeight bitPoint bit else 0)) 0

/-- **The auxiliary opening** keeps the first eight coordinates as the column point,
the others as the row point, and all reported partials.
`crates/binary-jolt-verifier/src/bitz/auxiliary/reduce.rs::AuxCommitted::into_pending` -/
def registerAuxiliary {variableCount : ℕ} (point : Fin variableCount → SparseField)
    (partials : Fin (2 ^ auxiliaryPartialBits) → SparseField) : List SparsePending :=
  [.auxiliary (variableCount - 8) (subPoint point 0 8) (subPoint point 8 (variableCount - 8)) partials]

end BinaryJoltQed.Piop.Integer.Records
