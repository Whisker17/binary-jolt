import BinaryJoltQed.Piop.Integer.Records.Defs.Endpoints

/-!
# The sparse prologue: comparisons, decoders, sign extensions and auxiliary claims

Before the outer Sum-check of the arithmetic stage, the verifier draws, in one phase, the
challenges of the M records' sparse checks and the coefficients of the auxiliary claims
(`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::draw`,
`crates/binary-jolt-verifier/src/bitz/auxiliary/reduce.rs::AuxDraw::new`). The verifier visits
each reserved M class once in opcode order. For capacity $B$ it uses $m = \lceil \log_2 B \rceil$
record variables, including when the live count is zero.

* For a division block the verifier draws a record point $\tau$ ($m$ values), a bit point $\xi$ (6 values) and two
  weights $\alpha, \beta$ for its *comparison member*.
* For `REM` and `REMW` the verifier draws one coefficient per bound quotient or gap piece for its *decoder
  member*.
* For a W block the verifier draws $\tau$ and $\xi$ for its *sign-extension claim*.

The verifier then draws one coefficient $\gamma_i$ per auxiliary claim for its
*auxiliary member*. The outer Sum-check hosts each member. The verifier registers the
sign-extension claim directly as a linear claim on the destination bits.

All values are in the GHASH field $\mathbb{F}_{2^{128}}$, of characteristic two.

## Main definitions

* `SparseShape`, `DecoderSource`, `AuxiliaryGeometry` give the public dimensions of the prologue.
* `PrologueInput`, `SparseSources`: the claimed piece and auxiliary values, and the records and
  auxiliary table the members read.
* `drawCount`, `prologueLoss`: the number of draws and Rust's loss of the phase.
* `HostedMemberData`, `comparisonMember`, `decoderMember`, `auxiliaryMember`, `sparseMembers`:
  the members, with summand, variables, degrees, input claim, endpoints and terminal.
* `signExtensionClaim`, `signExtensionClaims`: the linear claims of the W blocks.
* `cubeSum`, `MemberClaimHolds`, `TerminalMatchesSummand`, `DegreesBounded`.
* `SparseShape.WellFormed`: the algebraic side conditions on the shape.
* `SparseRelationsHold`, `SparseClaimsHold`: the relations before and after the draws.

## Main results

This file states no theorems. The statements are in `Piop/Integer/Records/Statements.lean`.
-/

namespace BinaryJoltQed.Piop.Integer.Records

open scoped BigOperators

/-- The two parts of the packed advice word that a decoder piece projects.
`crates/binary-jolt-verifier/src/bitz/sparse/decoder.rs::DecoderSource` -/
inductive DecoderPart
  /-- The quotient $\lfloor \bar W / 2^k \rfloor$. -/
  | quotient
  /-- The gap $\bar W \bmod 2^k$. -/
  | gap
  deriving DecidableEq, Repr

/-- One decoder input before the exponent argument assigns its weight and value.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::BoundPiece::is_decoder` -/
structure DecoderSource where
  /-- The zero-based index among all source classes, including native and advice sources. -/
  piece : ℕ
  /-- The opcode that owns the packed advice word. -/
  opcode : MOpcode
  /-- The part of the word read by this claim. -/
  part : DecoderPart
  deriving DecidableEq

/-- The dimensions of the auxiliary reduction before the exponent challenges are known.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparseGeometry` -/
structure AuxiliaryGeometry where
  /-- The number of variables of the committed payload. -/
  variableCount : ℕ
  /-- One claim for each nonterminal level. -/
  claimCount : ℕ

/-- **A bound decoder piece**: a public linear functional $\omega(i, t)$, over the local record
$i$ and bit $t$, of the quotient or the gap of one opcode's records.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::BoundPiece` -/
structure DecoderPiece where
  /-- The opcode, `REM` or `REMW`. -/
  opcode : MOpcode
  /-- The projected part. -/
  part : DecoderPart
  /-- The weight $\omega(i, t)$ of bit $t$ of local record $i$. -/
  weight : ℕ → ℕ → SparseField

/-- **The auxiliary claims**: $V$ variables and, for each claim $i$, a public weight table
$W_i$ on $\{0,1\}^V$. Claim $i$ says $v_i = \sum_s W_i(s) A(s)$ for the auxiliary table $A$.
`crates/binary-jolt-verifier/src/bitz/auxiliary/reduce.rs::AuxMember` -/
structure AuxiliaryShape where
  /-- The number $V$ of variables. -/
  variableCount : ℕ
  /-- The number of claims. -/
  claimCount : ℕ
  /-- The weight table of each claim. -/
  weight : Fin claimCount → ℕ → SparseField

/-- The prologue uses one rounded block per reserved M class, the planned decoder
sources in split order and the auxiliary dimensions, if any.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::m_blocks`,
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparseGeometry` -/
structure SparseShape where
  /-- The class blocks in opcode order, with their bound live counts. -/
  blocks : List Block
  /-- The decoder sources in split order, before the weights are known. -/
  decoderPieces : List DecoderSource
  /-- The auxiliary claims. -/
  auxiliary : Option AuxiliaryGeometry

namespace SparseShape

variable (shape : SparseShape)

/-- The number of auxiliary claims. -/
def auxiliaryClaims : ℕ :=
  (shape.auxiliary.map AuxiliaryGeometry.claimCount).getD 0

/-- Whether an opcode's class has a comparison (the divisions). -/
def hasComparison (op : MOpcode) : Bool :=
  op.integerClass.comparison.isSome

/-- Whether an opcode's class has a decoder (`REM` and `REMW`).
`crates/binary-jolt-verifier/src/bitz/plan/catalog.rs::ClassDescriptor` (`decoder`) -/
def hasDecoder (op : MOpcode) : Bool :=
  op.shape == .rem

/-- The decoder pieces of an opcode, in order. -/
def piecesOf (op : MOpcode) : List DecoderSource :=
  shape.decoderPieces.filter fun piece => decide (piece.opcode = op)

/-- The draws of the comparison of a block: $m + 8$ for a division, else none. -/
def comparisonDraws (block : Block) : ℕ :=
  if hasComparison block.opcode then block.logCapacity + 8 else 0

/-- The draws of the decoder of a block: one per piece of its opcode for a decoder class. -/
def decoderDraws (block : Block) : ℕ :=
  if hasDecoder block.opcode then (shape.piecesOf block.opcode).length else 0

/-- The draws of the sign extension of a block: $m + 6$ for a W form, else none. -/
def signExtensionDraws (block : Block) : ℕ :=
  if block.opcode.integerClass.signExtension.isSome then block.logCapacity + 6 else 0

/-- The draws of a block. -/
def blockDraws (block : Block) : ℕ :=
  comparisonDraws block + shape.decoderDraws block + signExtensionDraws block

/-- The first draw of block `index`: the draws of the blocks before it. -/
def blockStart (index : ℕ) : ℕ :=
  ((shape.blocks.take index).map shape.blockDraws).sum

/-- **The draws of the sparse checks**, before the auxiliary coefficients: the decoder pieces
plus $m + 8$ per comparison and $m + 6$ per sign extension.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparseGeometry::sparse_coordinates` -/
def sparseDraws : ℕ :=
  (shape.blocks.map shape.blockDraws).sum

/-- **The number of draws of the prologue**: the sparse draws, then one per auxiliary claim. -/
def drawCount : ℕ :=
  shape.sparseDraws + shape.auxiliaryClaims

/-- **Rust's loss of the prologue**: the largest of one (when there are decoder pieces or
auxiliary claims), $m + 7$ for each comparison block and $m + 6$ for each sign-extension block.
It is the largest Schwartz–Zippel degree of one check in the draws.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparseGeometry::prologue_loss` -/
def prologueLoss : ℕ :=
  (shape.blocks.map fun block =>
      max (if hasComparison block.opcode then block.logCapacity + 7 else 0)
        (if block.opcode.integerClass.signExtension.isSome then block.logCapacity + 6 else 0)).foldr
    max (if shape.decoderPieces.isEmpty && shape.auxiliary.isNone then 0 else 1)

end SparseShape

/-- **The input statement of the prologue**: the claimed value of each decoder piece and of each
auxiliary claim, from the stages before. -/
structure PrologueInput (shape : SparseShape) where
  /-- The claimed value of each decoder piece. -/
  decoderValues : Fin shape.decoderPieces.length → SparseField
  /-- The claimed value of each auxiliary claim. -/
  auxiliaryValues : Fin shape.auxiliaryClaims → SparseField
  /-- The original weights at the exponent argument's final point. -/
  decoderWeight : Fin shape.decoderPieces.length → ℕ → ℕ → SparseField
  /-- The normalized weights on the single committed payload. -/
  auxiliaryWeight : Fin shape.auxiliaryClaims → ℕ → SparseField

/-- Bind a planned source to its weight before drawing the decoder coefficients.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::BoundPiece` -/
def PrologueInput.piece {shape : SparseShape} (input : PrologueInput shape)
    (index : Fin shape.decoderPieces.length) : DecoderPiece :=
  let source := shape.decoderPieces[index]
  ⟨source.opcode, source.part, input.decoderWeight index⟩

/-- **The sources of the prologue's members.** The live records come from the integer
argument, and the auxiliary table includes every committed bit, including the tail.
`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs::live_weight` -/
structure SparseSources (shape : SparseShape) where
  /-- The records of each opcode in local order, before padding. -/
  live : MOpcode → ℕ → MRecord
  /-- The auxiliary table over the field. -/
  auxiliaryTable : ℕ → SparseField

/-- **The records of one block.** After the live prefix, the sparse polynomials use the
public dummy, regardless of the committed advice bits. An index outside the block list
is never queried and returns the zero record.
`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs::word` -/
def SparseSources.records {shape : SparseShape} (sources : SparseSources shape)
    (blockIndex index : ℕ) : MRecord :=
  match shape.blocks[blockIndex]? with
  | some block =>
      if index < block.records then sources.live block.opcode index else dummyRecord block.opcode
  | none => dummyRecord (.inl .mul)

section Draws

/-- Draws `start` to `start + len - 1`. -/
def drawRange {count : ℕ} (draws : Fin count → SparseField) (start len : ℕ) :
    Fin len → SparseField :=
  fun j => drawAt draws (start + j.val)

end Draws

/-- **The multilinear extension of a two-axis table** at a record point and an extra point:
$\sum_{i, j} \mathrm{eq}(r_{\text{rec}}, i) \, \mathrm{eq}(r_{\text{ext}}, j) \, T(i, j)$. -/
def jointAt {records extra : ℕ} (recordPoint : Fin records → SparseField)
    (extraPoint : Fin extra → SparseField) (table : ℕ → ℕ → SparseField) : SparseField :=
  ∑ i : Fin (2 ^ records), ∑ j : Fin (2 ^ extra),
    cubeWeight recordPoint i * cubeWeight extraPoint j * table i j

/-- **A member hosted by the outer Sum-check**: its variables, the degree of the summand in each
variable, its input claim, its summand, its endpoints (the source values Rust registers at the
final point) and its terminal (the summand's value at the final point from the endpoints).
`SparseHost.Realizes` in `Defs/Registration.lean` relates these evaluations to the polynomial
and outputs of a `Hosted.HostedMember` on the same oracle data.
`crates/binary-jolt-verifier/src/stages/hosted.rs::HostedMember` -/
structure HostedMemberData where
  /-- The number of variables. -/
  variableCount : ℕ
  /-- The degree bound of each variable. -/
  degrees : Fin variableCount → ℕ
  /-- The input claim. -/
  inputClaim : SparseField
  /-- The summand. -/
  summand : (Fin variableCount → SparseField) → SparseField
  /-- The number of endpoint values. -/
  endpointCount : ℕ
  /-- The endpoint values at a point. -/
  endpoints : (Fin variableCount → SparseField) → Fin endpointCount → SparseField
  /-- The verifier's pending claims at the member point, from the prover's reported values. -/
  register : (Fin variableCount → SparseField) → (Fin endpointCount → SparseField) → List SparsePending
  /-- The terminal value at a point from endpoint values. -/
  terminal : (Fin variableCount → SparseField) → (Fin endpointCount → SparseField) → SparseField

/-- The sum of a summand over the Boolean cube. -/
def cubeSum {variableCount : ℕ} (summand : (Fin variableCount → SparseField) → SparseField) : SparseField :=
  ∑ x : Fin (2 ^ variableCount), summand fun j => boolField (x.val.testBit j)

/-- **A member's claim holds**: its summand sums to its input claim over the cube. -/
def MemberClaimHolds (member : HostedMemberData) : Prop :=
  cubeSum member.summand = member.inputClaim

/-- **A member's terminal matches its summand**: at every point, the terminal of the endpoint
values is the summand. `SparseRegistrationIff` relates the prover's report to these values. -/
def TerminalMatchesSummand (member : HostedMemberData) : Prop :=
  ∀ point, member.terminal point (member.endpoints point) = member.summand point

/-- **A member's degrees are bounded**: with the other variables fixed, the summand is a
polynomial of degree at most `degrees j` in variable $j$. -/
def DegreesBounded (member : HostedMemberData) : Prop :=
  ∀ (point : Fin member.variableCount → SparseField) (j : Fin member.variableCount),
    ∃ p : Polynomial SparseField, p.natDegree ≤ member.degrees j ∧
      ∀ x, member.summand (Function.update point j x) = p.eval x

section Comparison

/-- The less and equal indicators of a bit point $b$ and a position point $k$, high bits first:
on Boolean points, $[b < k]$ and $[b = k]$.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::comparison_indicators` -/
def comparisonIndicators (b k : Fin 6 → SparseField) : SparseField × SparseField :=
  (List.finRange 6).reverse.foldl
    (fun acc j => (acc.1 + acc.2 * (1 + b j) * k j, acc.2 * (1 + b j + k j))) (0, 1)

/-- **Rust's comparison expression** with the masses (record equality, selected position,
position zero), the factors (less, equal, body, output) and the eight values
$(L, R, R_k, D_0, D_1, K, z, s_B)$.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::comparison_selected` -/
def comparisonSelected (signed : Bool) (recordEquality positionMass zeroMass : SparseField)
    (less equal body output : SparseField) (values : Fin 8 → SparseField) : SparseField :=
  let difference := values 0 + values 1
  let nonzero := 1 + values 6
  let target := if signed then nonzero * (1 + values 7 * (1 + values 5)) else nonzero
  let bodyTerm := body * positionMass * (values 5 * (less * difference + equal) + difference)
  let outputTerm := output * (positionMass * values 5 * values 2 + zeroMass * target)
  recordEquality * (bodyTerm + outputTerm)

/-- The comparison of an opcode, or a placeholder for an opcode with none. -/
def comparisonOf (op : MOpcode) : Comparison :=
  op.integerClass.comparison.getD ⟨.word .rs1, .word .rs1, .divisor⟩

/-- The source tables of a comparison member on a block's records $r_i$, as functions of the
local record $i$ and an extra index: the key bits $L(i, b)$, $R(i, b)$, the position chunks
$D_0(i, k_{\mathrm{lo}}) = [k \bmod 8 = k_{\mathrm{lo}}]$, $D_1(i, k_{\mathrm{hi}}) =
[\lfloor k/8 \rfloor = k_{\mathrm{hi}}]$, the flags $K$, $z$ and the sign $s_B$ of $rs_2$.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::EndpointValues::comparison_values` -/
def comparisonSource (op : MOpcode) (records : ℕ → MRecord) : Fin 8 → ℕ → ℕ → SparseField
  | 0 => fun i b => boolField (((comparisonOf op).left.view.value op.width (records i)).testBit b)
  | 1 => fun i b => boolField (((comparisonOf op).right.view.value op.width (records i)).testBit b)
  | 2 => fun i k => boolField (((comparisonOf op).right.view.value op.width (records i)).testBit k)
  | 3 => fun i k => boolField ((records i).position.val % 8 = k)
  | 4 => fun i k => boolField ((records i).position.val / 8 = k)
  | 5 => fun i _ => boolField (records i).keysDiffer
  | 6 => fun i _ => boolField (records i).zeroDivisor
  | 7 => fun i _ => boolField (signOf op.width (records i).rs2.toNat)

/-- **The comparison member of a block** with $2^m$ slots, on variables $(b, k, i)$ (6 bit, 6
position and $m$ record variables, low first) and challenges $\tau, \xi, \alpha, \beta$. The
summand is
$\mathrm{eq}(\tau, i) \{\alpha \, \mathrm{eq}(\xi, b) P (K (\mathrm{less} \cdot d +
\mathrm{equal}) + d) + \beta \, \mathrm{eq}(b, 0) (P K R(i, k) + \mathrm{eq}(k, 0) T)\}$
with $P = D_0 D_1$, $d = L + R$ and $T = 1 + z$, or $(1 + z)(1 + s_B (1 + K))$ for the signed
target. Its input claim is zero; the degrees are 3 per bit, 2 per position and 5 per record
variable. The prover sends seven values for the unsigned target and eight for the signed
target. Only the terminal evaluator extends an unsigned report with a zero sign. The live
count determines the padding correction when the verifier registers the report.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::ComparisonRelation` -/
def comparisonMember (op : MOpcode) (logCapacity : ℕ) (records : ℕ → MRecord)
    (tau : Fin logCapacity → SparseField) (xi : Fin 6 → SparseField)
    (alpha beta : SparseField) (liveCount : ℕ := 2 ^ logCapacity) : HostedMemberData :=
  let signed := (comparisonOf op).target == .signedDivisor
  let parts := fun (point : Fin (12 + logCapacity) → SparseField) =>
    (subPoint point 0 6, subPoint point 6 6, subPoint point 12 logCapacity)
  let sourceAt := fun (point : Fin (12 + logCapacity) → SparseField) (v : Fin 8) =>
    let (b, k, i) := parts point
    match v with
    | 0 | 1 => jointAt i b (comparisonSource op records v)
    | 2 => jointAt i k (comparisonSource op records 2)
    | 3 => jointAt i (subPoint k 0 3) (comparisonSource op records 3)
    | 4 => jointAt i (subPoint k 3 3) (comparisonSource op records 4)
    | 5 | 6 | 7 => jointAt i (subPoint k 0 0) (comparisonSource op records v)
  { variableCount := 12 + logCapacity
    degrees := fun j => if j.val < 6 then 3 else if j.val < 12 then 2 else 5
    inputClaim := 0
    summand := fun point =>
      let (b, k, i) := parts point
      let s := sourceAt point
      let positionMass := s 3 * s 4
      let difference := s 0 + s 1
      let target := if signed then (1 + s 6) * (1 + s 7 * (1 + s 5)) else 1 + s 6
      let indicators := comparisonIndicators b k
      pointEq tau i *
        (alpha * pointEq xi b * positionMass *
            (s 5 * (indicators.1 * difference + indicators.2) + difference) +
          beta * pointEq b 0 * (positionMass * s 5 * s 2 + pointEq k 0 * target))
    endpointCount := (comparisonOf op).target.endpointCount
    endpoints := fun point index => sourceAt point (Fin.ofNat 8 index.val)
    register := registerComparison (logCapacity := logCapacity) op liveCount (comparisonOf op)
    terminal := fun point reported =>
      let values := fun index : Fin 8 => drawAt reported index.val
      let (b, k, i) := parts point
      let indicators := comparisonIndicators b k
      comparisonSelected signed (pointEq tau i) (values 3 * values 4) (pointEq k 0)
        indicators.1 indicators.2 (alpha * pointEq xi b) (beta * pointEq b 0) values }

end Comparison

section Decoder

/-- The number $b_D = \log_2 w$ of bit variables of a decoder member. -/
def decoderBitVariables (op : MOpcode) : ℕ :=
  Nat.log 2 op.width

/-- **The decoder kernel** of an opcode's pieces with their coefficients, on local record $i$,
bit $t$ and position $k$: $[k < w]([t \ge k] \omega_Q(i, t - k) + [t < k] \omega_G(i, t))$ with
$\omega_Q$, $\omega_G$ the coefficient-weighted sums of the quotient and gap pieces.
`crates/binary-jolt-verifier/src/bitz/sparse/decoder.rs::column` -/
def decoderKernel (op : MOpcode) (pieces : List (DecoderPiece × SparseField)) (i t k : ℕ) :
    SparseField :=
  if k < op.width then
    if k ≤ t then
      ((pieces.filter fun p => p.1.part == .quotient).map fun p => p.2 * p.1.weight i (t - k)).sum
    else ((pieces.filter fun p => p.1.part == .gap).map fun p => p.2 * p.1.weight i t).sum
  else 0

/-- **The decoder member of a block** with $2^m$ slots, on variables $(t, k, i)$ ($b_D$ bit, 6
position and $m$ record variables, low first), with the pieces of its opcode, their coefficients
and their claimed values. The summand is $K_{\mathrm{dec}}(i, t, k) \bar W_i[t] D_0 D_1$ with
the advice bits $\bar W_i[t]$; the input claim is $\sum_j c_j v_j$; the degrees are 2 per bit
and position variable and 4 per record variable. The endpoints are $(\bar W, D_0, D_1)$. The
live count determines which raw advice bits the verifier includes in the registered claim.
`crates/binary-jolt-verifier/src/bitz/sparse/decoder.rs::DecoderWeights::evaluate` -/
def decoderMember (op : MOpcode) (logCapacity : ℕ) (records : ℕ → MRecord)
    (pieces : List (DecoderPiece × SparseField × SparseField))
    (liveCount : ℕ := 2 ^ logCapacity) : HostedMemberData :=
  let bitVariables := decoderBitVariables op
  let weighted := pieces.map fun p => (p.1, p.2.1)
  let parts := fun (point : Fin (bitVariables + 6 + logCapacity) → SparseField) =>
    (subPoint point 0 bitVariables, subPoint point bitVariables 6,
      subPoint point (bitVariables + 6) logCapacity)
  let kernelAt := fun (point : Fin (bitVariables + 6 + logCapacity) → SparseField) =>
    let (_, _, i) := parts point
    jointAt i (subPoint point 0 (bitVariables + 6))
      fun record index => decoderKernel op weighted record (index % 2 ^ bitVariables)
        (index / 2 ^ bitVariables)
  let sourceAt := fun (point : Fin (bitVariables + 6 + logCapacity) → SparseField)
      (v : Fin 3) =>
    let (t, k, i) := parts point
    match v with
    | 0 => jointAt i t fun record bit =>
        boolField ((truncate op.width (records record).advice.toNat).testBit bit)
    | 1 => jointAt i (subPoint k 0 3) fun record chunk =>
        boolField ((records record).position.val % 8 = chunk)
    | 2 => jointAt i (subPoint k 3 3) fun record chunk =>
        boolField ((records record).position.val / 8 = chunk)
  { variableCount := bitVariables + 6 + logCapacity
    degrees := fun j => if j.val < bitVariables + 6 then 2 else 4
    inputClaim := (pieces.map fun p => p.2.1 * p.2.2).sum
    summand := fun point => kernelAt point * sourceAt point 0 * sourceAt point 1 * sourceAt point 2
    endpointCount := 3
    endpoints := sourceAt
    register := registerDecoder (logCapacity := logCapacity) (bitVariables := bitVariables) op liveCount
    terminal := fun point values => kernelAt point * values 0 * values 1 * values 2 }

/-- **The honest value of a decoder piece** on a block's records:
$\sum_{i < 2^m} \sum_{t < w} \omega(i, t) \cdot [\text{bit } t \text{ of the quotient or gap of
record } i]$, the quotient and gap of `splitPacked`. -/
def decoderProjection (op : MOpcode) (logCapacity : ℕ) (records : ℕ → MRecord)
    (piece : DecoderPiece) : SparseField :=
  ∑ i ∈ Finset.range (2 ^ logCapacity), ∑ t ∈ Finset.range op.width,
    piece.weight i t * boolField
      ((match piece.part with
        | .quotient => (splitPacked op.width (records i).advice.toNat (records i).position).1
        | .gap => (splitPacked op.width (records i).advice.toNat (records i).position).2).testBit t)

end Decoder

section SignExtension

/-- **The sign-extension claim of a W block** with $2^m$ slots, at the challenges $\tau, \xi$:
$\sum_i \mathrm{eq}(\tau, i) \sum_{b > s} \mathrm{eq}(\xi, b) (O(i, b) + O(i, s))$ with the
destination bits $O$ and the sign bit $s$; the claim is that it is zero. Rust registers it as a
linear claim on the destination bits with value zero.
`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs::sign_extension` -/
def signExtensionClaim (signBit logCapacity : ℕ) (records : ℕ → MRecord)
    (tau : Fin logCapacity → SparseField) (xi : Fin 6 → SparseField) : SparseField :=
  ∑ i : Fin (2 ^ logCapacity), cubeWeight tau i *
    ∑ b ∈ (Finset.range 64).filter (signBit < ·), cubeWeight xi b *
      (boolField ((records i).rd.getLsbD b) + boolField ((records i).rd.getLsbD signBit))

end SignExtension

section Auxiliary

/-- **The auxiliary member** on $V$ variables with coefficients $\gamma$ and claimed values $v$:
the summand $W(s) A(s)$ with $W = \sum_i \gamma_i W_i$, of degree 2 in every variable, and the
input claim $\sum_i \gamma_i v_i$. The endpoints are the 128 partials
$P_b = \sum_z \mathrm{eq}(q_{\ge 7}, z) A(b, z)$, and the terminal is
$W(q) \sum_b \mathrm{eq}(q_{< 7}, b) P_b$.
`crates/binary-jolt-verifier/src/bitz/auxiliary/reduce.rs::AuxDraw::terminal` -/
def auxiliaryMember (aux : AuxiliaryShape) (table : ℕ → SparseField)
    (gamma values : Fin aux.claimCount → SparseField) : HostedMemberData :=
  let weightAt := fun (point : Fin aux.variableCount → SparseField) =>
    ∑ c, gamma c * multilinearAt point fun s => aux.weight c s
  { variableCount := aux.variableCount
    degrees := fun _ => 2
    inputClaim := ∑ c, gamma c * values c
    summand := fun point => weightAt point * multilinearAt point fun s => table s
    endpointCount := 2 ^ auxiliaryPartialBits
    endpoints := fun point b =>
      multilinearAt (subPoint point auxiliaryPartialBits (aux.variableCount - auxiliaryPartialBits))
        fun z => table (b.val + 2 ^ auxiliaryPartialBits * z.val)
    register := registerAuxiliary
    terminal := fun point partials =>
      weightAt point *
        multilinearAt (subPoint point 0 auxiliaryPartialBits) fun b => partials b }

end Auxiliary

namespace SparseShape

variable (shape : SparseShape)

/-- The decoder pieces of an opcode with their positions in `decoderPieces`, in order. -/
def indexedPiecesOf (op : MOpcode) : List (DecoderSource × Fin shape.decoderPieces.length) :=
  (List.finRange shape.decoderPieces.length).filterMap fun j =>
    let piece := shape.decoderPieces[j]
    if piece.opcode = op then some (piece, j) else none

/-- **The members of block `index`**: its comparison member, then its decoder member, at the
block's draws. -/
def blockMembers (input : PrologueInput shape) (sources : SparseSources shape)
    {count : ℕ} (draws : Fin count → SparseField) (index : ℕ) (block : Block) :
    List HostedMemberData :=
  let start := shape.blockStart index
  let m := block.logCapacity
  let records := sources.records index
  let comparison :=
    if hasComparison block.opcode then
      [comparisonMember block.opcode m records (drawRange draws start m)
        (drawRange draws (start + m) 6) (drawAt draws (start + m + 6))
        (drawAt draws (start + m + 7)) block.records]
    else []
  let decoderStart := start + comparisonDraws block
  let decoder :=
    if hasDecoder block.opcode then
      [decoderMember block.opcode m records
        ((shape.indexedPiecesOf block.opcode).zipIdx.map fun entry =>
          (input.piece entry.1.2, drawAt draws (decoderStart + entry.2),
            input.decoderValues entry.1.2)) block.records]
    else []
  comparison ++ decoder

/-- The verifier hosts each class's comparison and decoder in opcode order, followed by
the auxiliary member.
`crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream` -/
def sparseMembers (input : PrologueInput shape) (sources : SparseSources shape)
    (draws : Fin shape.drawCount → SparseField) : List HostedMemberData :=
  ((List.range shape.blocks.length).flatMap fun index =>
      match shape.blocks[index]? with
      | none => []
      | some block => shape.blockMembers input sources draws index block) ++
    match hAux : shape.auxiliary with
    | none => []
    | some aux =>
        have hClaims : shape.auxiliaryClaims = aux.claimCount := by
          simp [auxiliaryClaims, hAux]
        [auxiliaryMember ⟨aux.variableCount, aux.claimCount,
          fun claim => input.auxiliaryWeight (Fin.cast hClaims.symm claim)⟩ sources.auxiliaryTable
          (fun c => drawAt draws (shape.sparseDraws + c.val))
          (fun c => input.auxiliaryValues (Fin.cast hClaims.symm c))]

/-- **The sign-extension claims of the prologue**, one per W block, at the block's draws. -/
def signExtensionClaims (sources : SparseSources shape) (draws : Fin shape.drawCount → SparseField) :
    List SparseField :=
  (List.range shape.blocks.length).flatMap fun index =>
    match shape.blocks[index]? with
    | none => []
    | some block =>
        match block.opcode.integerClass.signExtension with
        | none => []
        | some signBit =>
            let start := shape.blockStart index + comparisonDraws block + shape.decoderDraws block
            [signExtensionClaim signBit block.logCapacity (sources.records index)
              (drawRange draws start block.logCapacity)
              (drawRange draws (start + block.logCapacity) 6)]

/-- **The algebraic side conditions for the sparse proofs.** The blocks have
distinct opcodes, every decoder piece belongs to the block of a decoder class, and the auxiliary
table has at least the 128 partials' variables.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::draw` -/
def WellFormed : Prop :=
  (shape.blocks.map Block.opcode).Nodup ∧
  (∀ piece ∈ shape.decoderPieces, hasDecoder piece.opcode ∧
    ∃ block ∈ shape.blocks, block.opcode = piece.opcode) ∧
  ∀ aux ∈ shape.auxiliary, auxiliaryPartialBits ≤ aux.variableCount

/-- Each slot, including the public padding, passes its comparison and sign extension
when its class requires them. These checks supplement the integer equations. -/
def RecordChecksHold (sources : SparseSources shape) : Prop :=
  ∀ (blockIndex : ℕ) (block : Block), shape.blocks[blockIndex]? = some block →
    ∀ index < 2 ^ block.logCapacity,
      SparseChecksHold block.opcode (sources.records blockIndex index)

/-- **The relations before the draws**: on every slot of every block, the comparison and the
sign extension of the block's class hold; every decoder piece's claimed value is its honest
projection on the records of its opcode's block; and every auxiliary claim's value is
$\sum_s W_i(s) A(s)$. -/
def SparseRelationsHold (input : PrologueInput shape) (sources : SparseSources shape) : Prop :=
  shape.RecordChecksHold sources ∧
  (∀ j : Fin shape.decoderPieces.length,
    ∃ (index : ℕ) (block : Block), shape.blocks[index]? = some block ∧
      block.opcode = shape.decoderPieces[j].opcode ∧ hasDecoder block.opcode ∧
      input.decoderValues j =
        decoderProjection block.opcode block.logCapacity (sources.records index)
          (input.piece j)) ∧
  ∀ (aux : AuxiliaryGeometry) (hAux : shape.auxiliary = some aux) (c : Fin aux.claimCount),
    have hClaims : shape.auxiliaryClaims = aux.claimCount := by simp [auxiliaryClaims, hAux]
    input.auxiliaryValues (Fin.cast hClaims.symm c) =
      ∑ s ∈ Finset.range (2 ^ aux.variableCount),
        input.auxiliaryWeight (Fin.cast hClaims.symm c) s * sources.auxiliaryTable s

/-- **The claims after the draws**: every member's summand sums to its input claim, and every
sign-extension claim is zero. -/
def SparseClaimsHold (input : PrologueInput shape) (sources : SparseSources shape)
    (draws : Fin shape.drawCount → SparseField) : Prop :=
  (∀ member ∈ shape.sparseMembers input sources draws, MemberClaimHolds member) ∧
    ∀ claim ∈ shape.signExtensionClaims sources draws, claim = 0

end SparseShape

end BinaryJoltQed.Piop.Integer.Records
