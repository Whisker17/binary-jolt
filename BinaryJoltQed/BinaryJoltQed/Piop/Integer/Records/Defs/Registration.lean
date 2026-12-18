import BinaryJoltQed.Piop.Hosted.Defs.Protocol
import BinaryJoltQed.Piop.Integer.Records.Defs.Sparse

/-!
# The sparse members of the outer Sum-check

The host uses a polynomial on each member's own variables. Its output claims are the
values the prover reports at the tail of the host point. The verifier registers these
claims on the native, advice and auxiliary bits. The sign-extension claims use the
prologue draws directly and precede the other native claims.

## Main definitions

* `SparseOracle.Agrees`: the live records and committed bits describe the same sources.
* `SparseHost.Realizes`: the host uses the sparse polynomials, claims and terminal checks.
* `SparseHost.InputHolds`, `SparseHost.OutputHolds`: the member parts of the host languages.
* `SparseHost.pending`: the claims left by the verifier for the bridge and opening.

## Main results

The host and registration statements are in `Piop/Integer/Records/Statements.lean`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.Records

open Interactive

/-- The live records and all seven stored indicators of each position digit agree with
the committed sources. The auxiliary table is the field embedding of the bits, including
any unused tail. The raw advice suffix is unrestricted.
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::indicator_one_hot` -/
def SparseOracle.Agrees (oracle : SparseOracle) (shape : SparseShape)
    (sources : SparseSources shape) : Prop :=
  (∀ block ∈ shape.blocks, ∀ index < block.records,
    let record := sources.live block.opcode index
    oracle.records block.opcode index = record ∧
      ∀ (digit : Fin 2) (column : Fin 7),
        oracle.indicators block.opcode index digit column =
          decide (record.position.val / 8 ^ digit.val % 8 = column.val + 1)) ∧
    ∀ index, sources.auxiliaryTable index = boolField (oracle.auxiliary index)

/-- The sign-extension claims in block order, using the draws after each block's
comparison and decoder. There is no prover report for these zero claims.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::register` -/
def SparseShape.signRegistrations (shape : SparseShape)
    (draws : Fin shape.drawCount → SparseField) : List SparsePending :=
  (List.range shape.blocks.length).filterMap fun index => do
    let block ← shape.blocks[index]?
    let signBit ← block.opcode.integerClass.signExtension
    let start := shape.blockStart index + SparseShape.comparisonDraws block + shape.decoderDraws block
    return registerSignExtension block.opcode block.records signBit
      (drawRange draws start block.logCapacity) (drawRange draws (start + block.logCapacity) 6)

/-- **The sparse part of a host batch.** Each input is a claimed sum. The registration
map uses only the public point and the report, while the honest outputs and polynomials
of the hosted members also read the oracle data.
`crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream` -/
structure SparseHost (bundle : OracleBundle) (shapes : List Hosted.MemberShape) where
  /-- The members in the order the host absorbs their claims. -/
  members : Hosted.HostedMembers bundle shapes
  /-- The claimed sums, in member order. -/
  inputs : Fin shapes.length → SparseField
  /-- The claims the verifier derives from a report at each member's point. -/
  register : (index : Fin shapes.length) → (Fin (shapes.get index).windowLength → SparseField) →
    (Fin (shapes.get index).outputCount → SparseField) → List SparsePending

namespace SparseHost

variable {bundle : OracleBundle} {shapes : List Hosted.MemberShape} (host : SparseHost bundle shapes)

/-- A hosted member evaluated on one oracle. The empty lists in its view are immaterial
because the sparse terminal depends only on its own point and report. -/
def memberData (data : bundle.Data) (index : Fin shapes.length) : HostedMemberData where
  variableCount := (shapes.get index).windowLength
  degrees := (shapes.get index).degrees
  inputClaim := host.inputs index
  summand := fun point => MvPolynomial.eval point ((host.members index).summand data)
  endpointCount := (shapes.get index).outputCount
  endpoints := (host.members index).outputs data
  register := host.register index
  terminal := fun point reported =>
    (host.members index).expectedFinalClaim ⟨point, reported, [], [], []⟩

/-- **The host implements the sparse checks.** For every oracle, the ordered evaluations,
degrees, input claims, honest endpoints, registration maps and terminals agree. No member
defers its check or uses other reports when computing the terminal.
`crates/binary-jolt-verifier/src/stages/hosted.rs::HostedMember` -/
def Realizes (shape : SparseShape) (sources : bundle.Data → SparseSources shape)
    (input : PrologueInput shape) (draws : Fin shape.drawCount → SparseField) : Prop :=
  (∀ data, List.ofFn (host.memberData data) = shape.sparseMembers input (sources data) draws) ∧
  ∀ index : Fin shapes.length, (shapes.get index).defers = false ∧
    ∀ view, (host.members index).expectedFinalClaim view =
      (host.members index).expectedFinalClaim ⟨view.windowPoint, view.ownOutputs, [], [], []⟩

/-- The member conjunct of `Hosted.hostInputLanguage`: each claimed sum is its
polynomial's sum on the Boolean cube. -/
def InputHolds (data : bundle.Data) : Prop :=
  ∀ index, host.inputs index = Hosted.cubeSum ((host.members index).summand data)

/-- **The reported values**, with one vector of the prescribed length per member.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::checks` -/
abbrev Reports (shapes : List Hosted.MemberShape) :=
  (index : Fin shapes.length) → Fin (shapes.get index).outputCount → SparseField

/-- The member conjunct of `Hosted.hostOutputLanguage`. Each report is the vector of
source evaluations on the member's suffix of the host point.
`crates/binary-jolt-verifier/src/stages/hosted.rs::HostedRounds::check_terminal` -/
def OutputHolds (data : bundle.Data) {rounds : ℕ} (point : Fin rounds → SparseField)
    (reported : Reports shapes) : Prop :=
  ∀ index, reported index = (host.members index).outputs data
    (Hosted.tailPoint (shapes.get index).windowLength point)

/-- **The pending claims.** The verifier starts with the sign extensions and registers
each member's report at its own suffix point. Within each source class, registration
preserves the order of the members. Position claims follow the other native claims.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::NormalizedLeaves::append_sparse`,
`crates/binary-jolt-verifier/src/bitz/auxiliary/reduce.rs::AuxCommitted::into_pending` -/
def pending (shape : SparseShape) (draws : Fin shape.drawCount → SparseField)
    {rounds : ℕ} (point : Fin rounds → SparseField) (reported : Reports shapes) :
    List SparsePending :=
  let claims := (List.finRange shapes.length).flatMap fun index =>
    host.register index (Hosted.tailPoint (shapes.get index).windowLength point) (reported index)
  let (auxiliary, linear) := claims.partition fun
    | .auxiliary .. => true
    | .linear .. => false
  let (advice, native) := linear.partition fun
    | .linear _ (.word .advice) .. => true
    | _ => false
  let (positions, wordsAndFlags) := native.partition fun
    | .linear _ (.position _) .. => true
    | _ => false
  shape.signRegistrations draws ++ wordsAndFlags ++ positions ++ advice ++ auxiliary

end SparseHost

end BinaryJoltQed.Piop.Integer.Records
