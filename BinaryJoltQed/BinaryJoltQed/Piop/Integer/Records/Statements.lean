import BinaryJoltQed.Piop.Integer.Records.Defs.Bridge
import BinaryJoltQed.Piop.Integer.Records.Defs.Protocol

/-!
# Statements about the M records, the M layouts and the sparse prologue

This file states what the integer argument's equations and the sparse checks mean for the
thirteen RV64M opcodes, that an admitted M layout gives an integer system whose equations are
exactly the records' class equations, that Rust's block constants and bit weights are the
system's sums over slots, and the security of the sparse prologue in ArkLib's sense
(completeness, round-by-round soundness and round-by-round knowledge soundness). Every
statement is a `def … : Prop`; the proofs are in `Piop/Integer/Records/Proofs/`.

Soundness is of the interactive protocol with uniform challenges. The Fiat–Shamir transform,
the tag absorption and grinding of the prologue, and the commitment to the bits are outside
these statements.

## Main definitions

Each definition below is a proposition. The protocols and their relations are in `Defs/`.

## Main results

* Records: `MRecordChecksSound`, `MRecordChecksComplete`, `DummyRecordChecks`,
  `IntegerRecordOfRecordChecks`, `RecordChecksOfIntegerRecord`.
* Layouts: `MLayoutResidualBounded`, `MLayoutProjectLogicalVector`,
  `MLayoutEquationsIffClassEquations`, `MLayoutIntegerRecords`, `MLayoutHonestRecords`,
  `PerClassFormConstantAt`, `PerClassCoefficientAt`, `SharedFormConstantAt`, `SharedCoefficientAt`.
* Configured witness: `ConfiguredEncoder`, `SelectedPlacementAdmitted`, `RdOutOfAdvice`,
  `BridgeHoldsOfCoverage`, `ConfiguredSparseSources`, `ConfiguredIntegerRecords`,
  `ConfiguredHonestRecords`.
* Sparse members: `ComparisonMemberClaimIff`, `DecoderMemberCubeSum`,
  `SignExtensionClaimIff`, `AuxiliaryMemberClaimHolds`, `SparseMembersTerminalMatch`,
  `SparseMembersDegreesBounded`, `ComparisonEndpointOrder`, `SparseHostExists`,
  `SparseHostInputIff`, `SparseRegistrationIff`.
* Bound leaves: `DecoderInventory`, `ExponentWeights`, `ExponentHandoff`.
* Coverage: `BridgeRegistrationExists`, `BridgeRegistrationIff`.
* Prologue: `SparsePrologueInterfaces`, `SparseProloguePerfectlyComplete`, `SparsePrologueRoundByRoundSound`,
  `SparsePrologueKnowledgeSound`, `SparsePrologueEval`, `SparseDrawsEqCoordinates`,
  `SparsePrologueReplay`, `SparsePrologueLedger`, `SparsePrologueEmpty`.
-/

namespace BinaryJoltQed.Piop.Integer.Records

open scoped ENNReal
open Interactive Interaction OracleComp
open BinaryJoltQed.Bytecode

/-! ### The M records -/

/-- **The checks of an M record give the ISA result.** If a record satisfies the integer
equations and the sparse checks of an opcode's class, its destination word is the result that
the ISA defines for the opcode on its source words, with the zero-divisor and overflow rules and
the 32-bit sign extension. -/
def MRecordChecksSound : Prop :=
  ∀ (op : MOpcode) (record : MRecord), MRecordChecks op record →
    record.rd = op.eval record.rs1 record.rs2

/-- **Every ISA result has a record that passes its class's checks**: for all source words there
is an advice word, a position and flags that make the honest record pass. -/
def MRecordChecksComplete : Prop :=
  ∀ (op : MOpcode) (a b : Rv64i.Word), ∃ record : MRecord,
    record.rs1 = a ∧ record.rs2 = b ∧ record.rd = op.eval a b ∧ MRecordChecks op record

/-- **The padding record is the honest record on zero operands**: its source words are zero, its
destination word is the ISA result on them, and it passes its class's checks. -/
def DummyRecordChecks : Prop :=
  ∀ op : MOpcode, (dummyRecord op).rs1 = 0 ∧ (dummyRecord op).rs2 = 0 ∧
    (dummyRecord op).rd = op.eval 0 0 ∧ MRecordChecks op (dummyRecord op)

/-- **The checks of a cycle's record give the cycle's integer-record obligation.** If an active
M cycle's record (its source and destination words, its position, its flags in `ShouldBranch`,
`JalrLowBit` and `KeysDiffer`, and an advice word) passes the checks of the row's opcode, the
cycle meets `Configured.IntegerRecord`. -/
def IntegerRecordOfRecordChecks : Prop :=
  ∀ (cycle : MCycle) (op : MOpcode), cycle.row.mode = some (.mul op) →
    MRecordChecks op cycle.record → Rv64i.Configured.IntegerRecord cycle.row cycle.base

/-- **An honest M cycle has a record that passes its checks**: if a cycle meets
`Configured.IntegerRecord`, some record with the cycle's source and destination words passes
the checks of the row's opcode. -/
def RecordChecksOfIntegerRecord : Prop :=
  ∀ (row : BytecodeRow) (base : BaseWords) (op : MOpcode), row.mode = some (.mul op) →
    Rv64i.Configured.IntegerRecord row base →
      ∃ record : MRecord, record.rs1 = base.rs1Value ∧ record.rs2 = base.rs2Value ∧
        record.rd = base.rdWriteValue ∧ MRecordChecks op record

/-! ### The M layouts -/

/-- **An admitted layout meets its residual bound**: on every assignment of the bits, every
residual of every slot is below $2^D$ with $D$ the largest $D_c$ of a present class. -/
def MLayoutResidualBounded : Prop :=
  ∀ layout : MLayout, layout.Admitted → layout.ResidualBounded

/-- **The projection inverts the placement**: on an admitted layout, reading logical bit $t$ of
a slot from the records' bit vector at its position gives bit $t$ of the slot's record, live or
padding. -/
def MLayoutProjectLogicalVector : Prop :=
  ∀ (layout : MLayout), layout.Admitted → ∀ (live : MOpcode → ℕ → MRecord) (slot : ℕ)
    (op : MOpcode) (index : ℕ), slot < 2 ^ layout.logSlots →
    layout.slotRecord slot = some (op, index) → ∀ bit < op.integerClass.logicalBits,
      layout.projectBit (layout.logicalVector live) slot bit =
        (recordAt layout.counts live op index).logicalBit op bit

/-- **The integer equations of an admitted layout are the live records' class equations**: the
integer language holds on the records' bit vector exactly when every live record satisfies its
class's equations. Padding records satisfy them always (`DummyRecordChecks`), and unused slots
carry zero forms. -/
def MLayoutEquationsIffClassEquations : Prop :=
  ∀ (layout : MLayout) (_ : layout.Admitted) (hBound : layout.ResidualBounded)
    (live : MOpcode → ℕ → MRecord),
    IntegerEquationsHold (layout.toIntegerSystem hBound) (layout.logicalVector live) ↔
      ∀ (op : MOpcode) (index : ℕ), index < layout.counts op → ClassEquationsHold op (live op index)

/-- **The integer and sparse checks give every active M row's integer-record obligation.** On an
admitted layout, let each live record be the record of an active M cycle of its opcode. If the
integer equations hold on the bit vector of the records and every live record passes the sparse
checks, every one of these cycles meets `Configured.IntegerRecord`. -/
def MLayoutIntegerRecords : Prop :=
  ∀ (layout : MLayout) (_ : layout.Admitted) (hBound : layout.ResidualBounded)
    (cycles : MOpcode → ℕ → MCycle),
    (∀ (op : MOpcode) (index : ℕ), index < layout.counts op →
      (cycles op index).row.mode = some (.mul op)) →
    IntegerEquationsHold (layout.toIntegerSystem hBound)
      (layout.logicalVector fun op index => (cycles op index).record) →
    (∀ (op : MOpcode) (index : ℕ), index < layout.counts op →
      SparseChecksHold op (cycles op index).record) →
    ∀ (op : MOpcode) (index : ℕ), index < layout.counts op →
      Rv64i.Configured.IntegerRecord (cycles op index).row (cycles op index).base

/-- **Honest records pass on an admitted layout**: for any source words of the live records,
there are records with these source words and the ISA results whose bit vector satisfies the
integer equations and which pass the sparse checks. -/
def MLayoutHonestRecords : Prop :=
  ∀ (layout : MLayout) (_ : layout.Admitted) (hBound : layout.ResidualBounded)
    (operands : MOpcode → ℕ → Rv64i.Word × Rv64i.Word),
    ∃ live : MOpcode → ℕ → MRecord,
      (∀ (op : MOpcode) (index : ℕ), (live op index).rs1 = (operands op index).1 ∧
        (live op index).rs2 = (operands op index).2 ∧
        (live op index).rd = op.eval (operands op index).1 (operands op index).2) ∧
      IntegerEquationsHold (layout.toIntegerSystem hBound) (layout.logicalVector live) ∧
      ∀ (op : MOpcode) (index : ℕ), index < layout.counts op → SparseChecksHold op (live op index)

/-- **Rust's block constants are the system's constants summed over slots.** On an admitted
per-class layout, the multilinear extension over the slots of the constant of one side of one
equation, at the record point $\rho$ modulo $q$, is the sum over the blocks of the block's weight
`blockWeight` times its class's constant: every slot of a block, padding included, carries the
same forms. `crates/binary-jolt-verifier/src/bitz/piop/claims.rs::block_constant`,
`crates/binary-jolt-verifier/src/bitz/piop/query.rs::block_weights` -/
def PerClassFormConstantAt : Prop :=
  ∀ (layout : MLayout) (rectangles : List Rectangle), layout.placement = .perClass rectangles →
    ∀ (_ : layout.Admitted) (hBound : layout.ResidualBounded) (prime : ℕ)
      (equation : Fin layout.equationCount) (side : FormSide)
      (point : Fin layout.logSlots → ZMod prime),
      (layout.toIntegerSystem hBound).formConstantAt prime equation side point =
        (layout.blocks.map fun block =>
          blockWeight point block * (block.opcode.integerClass.formConstant equation side : ZMod prime)).sum

/-- **Rust's bit-weight evaluation is the multilinear extension of the query weights.** On an
admitted per-class layout, the multilinear extension of `IntegerSystem.queryWeight` at the bit
point $r$, for the record point $\rho$ and the claim weights $\lambda$ modulo $q$, is
`perClassCoefficientAt`: per block, its weight times the sum of its rectangles' weights.
`crates/binary-jolt-verifier/src/bitz/piop/weight/mod.rs::coefficient_at` -/
def PerClassCoefficientAt : Prop :=
  ∀ (layout : MLayout) (rectangles : List Rectangle), layout.placement = .perClass rectangles →
    ∀ (_ : layout.Admitted) (hBound : layout.ResidualBounded) (prime : ℕ)
      (recordPoint : Fin layout.logSlots → ZMod prime)
      (claimWeight : Fin (3 * layout.equationCount) → ZMod prime)
      (bitPoint : Fin layout.logBits → ZMod prime),
      multilinearAt bitPoint
          ((layout.toIntegerSystem hBound).queryWeight prime recordPoint claimWeight) =
        perClassCoefficientAt layout rectangles recordPoint bitPoint
          fun n => if h : n < 3 * layout.equationCount then claimWeight ⟨n, h⟩ else 0

/-- **On shared rows the constant of a form is the sum of the class constants weighted by
their live masses.** Only the live tiles contribute because the unused suffix carries zero
forms. The mass for this subtraction uses just the record point.
`crates/binary-jolt-verifier/src/bitz/piop/query.rs::block_weights` -/
def SharedFormConstantAt : Prop :=
  ∀ (layout : MLayout) (logWidth : ℕ) (tiles : List SharedTile),
    layout.placement = .shared logWidth tiles →
    ∀ (_ : layout.Admitted) (hBound : layout.ResidualBounded) (prime : ℕ)
      (equation : Fin layout.equationCount) (side : FormSide)
      (point : Fin layout.logSlots → ZMod prime),
      (layout.toIntegerSystem hBound).formConstantAt prime equation side point =
        (layout.blocks.map fun block =>
          sharedMass tiles point none block.opcode *
            (block.opcode.integerClass.formConstant equation side : ZMod prime)).sum

/-- **On shared rows Rust evaluates the multilinear extension of the query weights.**
The live mass uses both the record point and the row coordinates of the bit point. The
remaining coordinates select a logical column, with zero coefficients beyond each class's
width.
`crates/binary-jolt-verifier/src/bitz/piop/weight/mod.rs::shared_coefficient` -/
def SharedCoefficientAt : Prop :=
  ∀ (layout : MLayout) (logWidth : ℕ) (tiles : List SharedTile),
    layout.placement = .shared logWidth tiles →
    ∀ (_ : layout.Admitted) (hBound : layout.ResidualBounded) (prime : ℕ)
      (recordPoint : Fin layout.logSlots → ZMod prime)
      (claimWeight : Fin (3 * layout.equationCount) → ZMod prime)
      (bitPoint : Fin layout.logBits → ZMod prime),
      multilinearAt bitPoint
          ((layout.toIntegerSystem hBound).queryWeight prime recordPoint claimWeight) =
        sharedCoefficientAt layout logWidth tiles recordPoint bitPoint
          fun index => if hIndex : index < 3 * layout.equationCount then
            claimWeight ⟨index, hIndex⟩ else 0

/-! ### The configured witness -/

/-- **The whole-run argument can use the honest encoder and these class checks.**
This includes invariance under discarding the uncommitted high advice bits of W records.
`crates/binary-jolt-arith/src/integer/encoding.rs::Recipe::encode` -/
def ConfiguredEncoder : Prop :=
  ∃ argument : Constraints.Run.IntegerArgument,
    argument.encode = encodeFields ∧ argument.Holds = runRecordChecks

/-- **The selected placement passes the M checks and protects the earlier families.**
The writer may change only the cells in the selected M rectangles. These include
any rank padding and separate upper advice spans. Disjointness protects the straddle
records, including those on the native sheet. The sparse layout agrees with both
the capacities and the live counts. Without a plan, both are zero for every opcode.
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::record_rects`,
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_selected` -/
def SelectedPlacementAdmitted : Prop :=
  ∀ (placement : RecordPlacement) (admitted : Spec.Admitted placement.registration placement.logT)
    (plan : Option SparsePlan), placement.Selected admitted plan →
    placement.Admitted ∧
    Protocol.Configured.RowsEncoded placement.registration.configuration
      admitted.base.lowestAddress.toBitVec placement.publicRows ∧
    (∀ (witness template : placement.Witness) table,
      placement.Preserves witness table template → placement.PreservesPrefix admitted witness template) ∧
    match plan with
    | none => (∀ opcode, placement.counts opcode = 0) ∧ ∀ opcode, placement.capacity opcode = 0
    | some sparse => sparse.layout.counts = placement.counts ∧ sparse.layout.capacities = placement.capacity

/-- **The bridge's destination is the machine write word on an authenticated ADVICE row.**
The bytecode chunks must select one public row. Its configured encoding makes the store
selector zero for ADVICE, so the machine uses the whole increment.
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::SourceId::affine` -/
def RdOutOfAdvice : Prop :=
  ∀ (placement : RecordPlacement) (witness : placement.Witness) (lowestAddress : Rv64i.Word),
    let native := placement.native witness
    let bits := Protocol.boolTable native
    Protocol.Configured.RowsEncoded placement.registration.configuration lowestAddress
      placement.publicRows →
    Protocol.BytecodeRowSelected placement.widths bits →
    ∀ cycle, (placement.row witness cycle).variant = some .ADVICE →
      Protocol.Tables.store placement.widths bits placement.publicRows cycle = 0 ∧
      placement.rdOut witness cycle =
        (Protocol.laneBase native placement.widths placement.publicRows cycle).rdWriteValue

-- CHECK: crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::prepare
-- checks membership and pointer coverage against the same registration.
/-- **The bridge identities give membership and odd coverage on the decoded pointers.**
The digit checks make each pointer select one cycle. The bridge must use the placement's
ranks and the native selector and immediate, so its virtual-source equalities identify the
row at that cycle. The count equality is in characteristic two.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::prepare` -/
def BridgeHoldsOfCoverage : Prop :=
  ∀ (placement : RecordPlacement) (witness : placement.Witness),
    placement.Admitted → placement.DigitsValid witness →
    ∀ (bundle : OracleBundle) (view : Bridge.BridgeView bundle) (data : bundle.Data),
      placement.ReadsBridge witness view view.registration data →
      Bridge.MembershipHolds view data → Bridge.VirtualAgreesWithTrace view data →
      (∀ cycle, Bridge.liveCountTable view data cycle + view.otherCountTable data cycle =
        view.adviceTable data cycle) → placement.BridgeHolds witness

/-- **The sparse sources agree with the committed bits.** Admission identifies each block's
live prefix with its header count. The authenticated position digits justify replacing their
stored indicators with equality tests on the decoded position. On the suffix the entire
record is public, and the decoder's advice bits vanish. The auxiliary bits come from the
second oracle when present.
`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs::live_weight` -/
def ConfiguredSparseSources : Prop :=
  ∀ front : SparseFront, front.Admitted → ∀ data : front.bundle.Data,
    let placement := front.placement
    let witness := witnessOf placement front.shape.auxiliary data
    let auxiliary := payloadOf placement front.shape.auxiliary data
    let oracle := placement.sparseOracle witness auxiliary
    let sources := front.sources data
    placement.DigitsValid witness →
      oracle.Agrees front.shape sources ∧
      ∀ (blockIndex : ℕ) (block : Block), front.shape.blocks[blockIndex]? = some block →
        block.records = placement.counts block.opcode ∧ block.records ≤ 2 ^ block.logCapacity ∧
        ∀ index < 2 ^ block.logCapacity,
          let record := sources.records blockIndex index
          record = recordAt placement.counts (placement.liveRecord witness) block.opcode index ∧
          (SparseShape.hasDecoder block.opcode → ∀ bit : Fin 64,
            boolField (record.advice.getLsbD bit.val) =
              if index < block.records then oracle.bit block.opcode index bit (.word .advice)
              else 0)

/-- **The integer and sparse checks imply the integer obligation at every trace cycle.**
Admission ties the layout to the header. Membership and coverage ensure that each active M
cycle has a record of the right class, even if several records point to it. Selecting one
encoded bytecode row makes the bridge destination agree with the register write. Straddle
increments affect only RAM.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::check_coverage` -/
def ConfiguredIntegerRecords : Prop :=
  ∀ front : SparseFront, front.Admitted → ∀ data : front.bundle.Data,
    let placement := front.placement
    let witness := witnessOf placement front.shape.auxiliary data
    Protocol.BytecodeRowSelected placement.widths (Protocol.boolTable (placement.native witness)) →
    placement.BridgeHolds witness → front.EquationsHold witness →
    front.shape.RecordChecksHold (front.sources data) →
    ∀ (straddle : List Rv64i.StraddleRecord) (cycle : Fin (2 ^ placement.logT)),
      Rv64i.Configured.IntegerRecord (placement.row witness cycle)
        (Constraints.Run.laneBase straddle (placement.native witness) placement.widths
          placement.publicRows cycle)

/-- **The honest run's records fit the committed witness and pass the checks.**
The public rows and address widths must describe this program. The run starts in the public
initial state and lasts the full trace. Its counts must match the header so every encoded
record has a live rank. The writer preserves the native columns, every earlier family's
rectangles and all other unrelated cells. It writes the pointer and advice of each record
and recovers its flags and position.
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement`,
`crates/binary-jolt-arith/src/integer/rv64m.rs::Record::write_trace_fields` -/
def ConfiguredHonestRecords : Prop :=
  ∀ front : SparseFront, front.Admitted →
    let placement := front.placement
    let configuration := placement.registration.configuration
    let initial := BinaryJoltQed.Run.initialState placement.publicRows
    let cycles := 2 ^ placement.logT
    ∀ (program : Rv64i.Program) (window : Rv64i.Window (2 ^ Protocol.Tables.logKRam placement.widths))
      (finalState : Rv64i.State (2 ^ Protocol.Tables.logKRam placement.widths))
      (table : Fin cycles → Fin 256 → Bool) (straddle : List Rv64i.StraddleRecord)
      (integer : List Constraints.Run.MRecord),
      Constraints.Run.ValidInstance configuration placement.logT placement.widths
        placement.publicRows window.lowestAddress program →
      Rv64i.run program window cycles initial = some finalState →
      Constraints.Run.HonestEncoding configuration encodeFields placement.widths
        placement.publicRows program window initial cycles table straddle integer →
      (∀ opcode, Constraints.Run.mCount program window initial cycles opcode =
        placement.counts opcode) →
      ∀ template : placement.Witness, ∃ witness : placement.Witness,
        placement.Preserves witness table template ∧
        placement.PreservesPrefix front.admitted witness template ∧ placement.Places witness integer ∧
        placement.BridgeHolds witness ∧ front.EquationsHold witness ∧
        ∀ auxiliary, front.shape.RecordChecksHold
          (placement.sparseSources front.shape witness auxiliary)

/-! ### The sparse members -/

/-- **A comparison member's claim holds for all challenges exactly when the comparison holds on
every slot.** For a division opcode and $2^m$ records, the comparison summand sums to zero over
the cube for every $\tau, \xi, \alpha, \beta$ if and only if every record passes the class's
comparison. -/
def ComparisonMemberClaimIff : Prop :=
  ∀ (op : MOpcode) (comparison : Comparison), op.integerClass.comparison = some comparison →
    ∀ (logCapacity : ℕ) (records : ℕ → MRecord),
      (∀ i < 2 ^ logCapacity, comparison.Holds op.width (records i)) ↔
        ∀ (tau : Fin logCapacity → SparseField) (xi : Fin 6 → SparseField)
          (alpha beta : SparseField),
          MemberClaimHolds (comparisonMember op logCapacity records tau xi alpha beta)

/-- **A decoder member sums to the coefficient-weighted honest projections.** For `REM` or
`REMW` and pieces of that opcode with coefficients $c_j$, the decoder summand sums over the cube
to $\sum_j c_j \cdot$ `decoderProjection` of piece $j$, whatever the claimed values. With the
claimed values equal to the projections, the member's claim holds. -/
def DecoderMemberCubeSum : Prop :=
  ∀ (op : MOpcode), op.shape = .rem → ∀ (logCapacity : ℕ) (records : ℕ → MRecord)
    (pieces : List (DecoderPiece × SparseField × SparseField)),
    (∀ piece ∈ pieces, piece.1.opcode = op) →
    cubeSum (decoderMember op logCapacity records pieces).summand =
      (pieces.map fun piece =>
        piece.2.1 * decoderProjection op logCapacity records piece.1).sum

/-- **A sign-extension claim is zero for all challenges exactly when every slot's destination
word is sign-extended** from the sign bit. -/
def SignExtensionClaimIff : Prop :=
  ∀ (signBit : ℕ), signBit < 64 → ∀ (logCapacity : ℕ) (records : ℕ → MRecord),
    (∀ i < 2 ^ logCapacity, SignExtended signBit (records i).rd) ↔
      ∀ (tau : Fin logCapacity → SparseField) (xi : Fin 6 → SparseField),
        signExtensionClaim signBit logCapacity records tau xi = 0

/-- **The auxiliary member's claim holds when the auxiliary claims do**: if every claimed value
is $\sum_s W_i(s) A(s)$, the summand $W A$ sums to $\sum_i \gamma_i v_i$ for every
$\gamma$. -/
def AuxiliaryMemberClaimHolds : Prop :=
  ∀ (aux : AuxiliaryShape) (table : ℕ → SparseField) (values : Fin aux.claimCount → SparseField),
    (∀ c, values c = ∑ s ∈ Finset.range (2 ^ aux.variableCount), aux.weight c s * table s) →
    ∀ gamma : Fin aux.claimCount → SparseField,
      MemberClaimHolds (auxiliaryMember aux table gamma values)

/-- **Every member's terminal is its summand at the endpoints**: the endpoint relation of every
member of a well-formed prologue holds at every point. -/
def SparseMembersTerminalMatch : Prop :=
  ∀ (shape : SparseShape), shape.WellFormed → ∀ (input : PrologueInput shape)
    (sources : SparseSources shape) (draws : Fin shape.drawCount → SparseField),
    ∀ member ∈ shape.sparseMembers input sources draws, TerminalMatchesSummand member

/-- **Every member's summand meets its degree schedule**: 3, 2 and 5 per bit, position and
record variable for a comparison, 2, 2 and 4 for a decoder, and 2 for the auxiliary member. -/
def SparseMembersDegreesBounded : Prop :=
  ∀ (shape : SparseShape), shape.WellFormed → ∀ (input : PrologueInput shape)
    (sources : SparseSources shape) (draws : Fin shape.drawCount → SparseField),
    ∀ member ∈ shape.sparseMembers input sources draws, DegreesBounded member

/-- **The host receives the comparison endpoints in wire order.** The first seven
are the two keys at the bit point, the right key at the position point, the two
position digits, the keys-differ flag and the zero-divisor flag. Only a signed target
adds the divisor sign. A class without a comparison sends no such report.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::EndpointValues::comparison` -/
def ComparisonEndpointOrder : Prop :=
  ∀ (block : Block) (comparison : Comparison),
    block.opcode.integerClass.comparison = some comparison →
    ∀ (records : ℕ → MRecord) (tau : Fin block.logCapacity → SparseField)
      (xi : Fin 6 → SparseField) (alpha beta : SparseField),
      let member := comparisonMember block.opcode block.logCapacity records tau xi alpha beta block.records
      ∀ point : Fin member.variableCount → SparseField,
        let bitPoint := subPoint point 0 6
        let positionPoint := subPoint point 6 6
        let recordPoint := subPoint point 12 block.logCapacity
        let source := comparisonSource block.opcode records
        let scalar := fun index => jointAt recordPoint (subPoint positionPoint 0 0) (source index)
        List.ofFn (member.endpoints point) =
          [jointAt recordPoint bitPoint (source 0), jointAt recordPoint bitPoint (source 1),
           jointAt recordPoint positionPoint (source 2),
           jointAt recordPoint (subPoint positionPoint 0 3) (source 3),
           jointAt recordPoint (subPoint positionPoint 3 3) (source 4), scalar 5, scalar 6] ++
            (if comparison.target = .signedDivisor then [scalar 7] else [])

/-- **The sparse checks give hosted members with fixed shapes.** The shapes depend
only on the public geometry, before the draws and reports. For every oracle bundle
and projection, the members use the stated polynomials and claims, and their terminal
terms agree with their summands in any native batch. Well-formedness ensures the
auxiliary point contains the coordinates of the partials.
`crates/binary-jolt-verifier/src/stages/hosted.rs::HostedRounds::check_terminal` -/
def SparseHostExists : Prop :=
  ∀ shape : SparseShape, shape.WellFormed →
    ∃ shapes : List Hosted.MemberShape, ∀ (bundle : OracleBundle)
      (sources : bundle.Data → SparseSources shape) (input : PrologueInput shape)
      (draws : Fin shape.drawCount → SparseField),
      ∃ host : SparseHost bundle shapes, host.Realizes shape sources input draws ∧
        ∀ (nativeShape : Hosted.NativeShape) (native : Hosted.NativePart bundle nativeShape),
          Hosted.MemberTermsAgree native host.members

/-- **The sparse input claims are exactly the member part of the host input language.**
Appending the sparse sums to any true native claims gives the full host input.
The sign-extension checks use no host rounds and remain separate linear claims.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparseCheck::input_claim` -/
def SparseHostInputIff : Prop :=
  ∀ (shape : SparseShape) (bundle : OracleBundle) (sources : bundle.Data → SparseSources shape)
    (input : PrologueInput shape) (draws : Fin shape.drawCount → SparseField)
    (shapes : List Hosted.MemberShape) (host : SparseHost bundle shapes),
    host.Realizes shape sources input draws → ∀ data,
      (host.InputHolds data ↔
        ∀ member ∈ shape.sparseMembers input (sources data) draws, MemberClaimHolds member) ∧
      ∀ (nativeShape : Hosted.NativeShape) (native : Hosted.NativePart bundle nativeShape)
        (claims : Fin nativeShape.claimCount → SparseField),
        (Fin.append claims host.inputs, data) ∈ Hosted.hostInputLanguage native host.members ↔
          (∀ index, claims index = Hosted.cubeSum (native.summand index data)) ∧
          host.InputHolds data

/-- **Registration checks exactly the reported values and the linear sign extensions.**
Each block's live prefix must fit its capacity, and the auxiliary point must contain
all eight column coordinates. Source agreement ties the claims to the same committed
bits. The host must have enough rounds for every member to use its own suffix. Together
with the native values these reports give the host output, with no deferred residual.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::register`,
`crates/binary-jolt-verifier/src/bitz/auxiliary/reduce.rs::AuxCommitted::into_pending` -/
def SparseRegistrationIff : Prop :=
  ∀ (shape : SparseShape), (∀ block ∈ shape.blocks, block.records ≤ 2 ^ block.logCapacity) →
    (∀ aux ∈ shape.auxiliary, 8 ≤ aux.variableCount) →
    ∀ (bundle : OracleBundle) (sources : bundle.Data → SparseSources shape)
      (input : PrologueInput shape) (draws : Fin shape.drawCount → SparseField)
      (shapes : List Hosted.MemberShape) (host : SparseHost bundle shapes),
      host.Realizes shape sources input draws → ∀ (data : bundle.Data) (oracle : SparseOracle),
      oracle.Agrees shape (sources data) →
      (∀ member ∈ shape.sparseMembers input (sources data) draws, ∀ point reported,
        (∀ claim ∈ member.register point reported, claim.Holds oracle) ↔
          reported = member.endpoints point) ∧
      (∀ (nativeShape : Hosted.NativeShape) (native : Hosted.NativePart bundle nativeShape)
        (output : Hosted.HostOutput nativeShape shapes),
        (output, data) ∈ Hosted.hostOutputLanguage native host.members ↔
          output.2.2.1 = native.values data (Hosted.tailPoint nativeShape.rounds output.1) ∧
          host.OutputHolds data output.1 output.2.2.2.1 ∧ output.2.2.2.2 = none) ∧
      ∀ rounds : ℕ, (∀ member ∈ shapes, member.windowLength ≤ rounds) →
        ∀ (point : Fin rounds → SparseField) (reported : SparseHost.Reports shapes),
          (∀ claim ∈ host.pending shape draws point reported, claim.Holds oracle) ↔
            host.OutputHolds data point reported ∧
              ∀ value ∈ shape.signExtensionClaims (sources data) draws, value = 0

/-! ### From the exponent argument to the sparse prologue -/

/-- **Every signed remainder block contributes its quotient and gap, in that order.**
The source index is the index before filtering, even if the rectangles of different
blocks interleave. Neither the transcript nor zero weights can change this inventory.
Normalization preserves the order within each of the native and advice lists.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::LeafSchedule::new`,
`crates/binary-jolt-verifier/src/bitz/leaves.rs::BoundLeaves::split_decoder` -/
def DecoderInventory : Prop :=
  ∀ plan : SparsePlan, plan.Admitted →
    let classes := plan.layout.plannedClasses plan.schedule.nonterminalCount
    let inventory := plan.shape.decoderPieces
    inventory.length = 2 * (plan.layout.classBlocks.filter fun block =>
      SparseShape.hasDecoder block.opcode).length ∧
    (inventory.map DecoderSource.piece).Pairwise (· < ·) ∧
    (∀ source ∈ inventory,
      classes[source.piece]? = some (.inl (source.opcode, .decoder source.part))) ∧
    (∀ block ∈ plan.layout.classBlocks,
      (plan.shape.piecesOf block.opcode).map DecoderSource.part =
        if SparseShape.hasDecoder block.opcode then [.quotient, .gap] else []) ∧
    ∀ leaves : LeafTranscript plan,
      let indices := fun kind : PieceKind =>
        plan.layout.originalClasses.zipIdx.filterMap fun ((_, source), index) =>
          if source.kind = kind then some index else none
      leaves.claims.decoder.map LogicalClaim.piece = inventory.map DecoderSource.piece ∧
      leaves.claims.normalized.native.map LogicalClaim.piece = indices .native ∧
      leaves.claims.normalized.advice.map LogicalClaim.piece = indices .advice ∧
      (plan.earlier leaves.claims).length = (indices .native).length + (indices .advice).length

/-- **The exponent output gives the planned decoder weights and the offset partial tables.**
The logical weights agree at each quotient and gap bit. The top bit of the gap belongs
to the native zero flag. The tensor bounds follow from the layout and schedule for every
choice of points, coefficients and split values.
`crates/binary-jolt-verifier/src/bitz/leaves/compile.rs::from_combined_terms`,
`crates/binary-jolt-verifier/src/bitz/auxiliary/reduce.rs::term_table` -/
def ExponentWeights : Prop :=
  ∀ plan : SparsePlan, plan.Admitted → ∀ leaves : LeafTranscript plan,
    let input := plan.projectInput leaves.claims
    leaves.WeightsFit ∧
    (∀ slot < 2 ^ plan.layout.logSlots, ∀ opcode record,
      plan.layout.slotRecord slot = some (opcode, record) →
        ∀ column < opcode.integerClass.logicalBits,
          plan.logicalWeight leaves.claims slot column = leaves.slotWeight slot column) ∧
    (∀ opcode source record bit,
      plan.originalWeight leaves.claims opcode source record bit =
        ∑ slot ∈ Finset.range (2 ^ plan.layout.logSlots),
          if plan.layout.slotRecord slot = some (opcode, record) then
            ∑ column ∈ Finset.range opcode.integerClass.logicalBits,
              if (source, bit) ∈ opcode.sourceReads column then leaves.slotWeight slot column else 0
          else 0) ∧
    (∀ index : Fin plan.shape.decoderPieces.length,
      let source := plan.shape.decoderPieces[index]
      ∃ claim, leaves.claims.decoder[index.val]? = some claim ∧
        claim.piece = source.piece ∧ claim.kind = (LeafSource.decoder source.part).kind ∧
        claim.value = input.decoderValues index ∧
        ∀ record bit, input.decoderWeight index record bit =
          ∑ slot ∈ Finset.range (2 ^ plan.layout.logSlots),
            if plan.layout.slotRecord slot = some (source.opcode, record) then
              ∑ column ∈ Finset.range source.opcode.integerClass.logicalBits,
                if (.decoder source.part, bit) ∈ source.opcode.sourceReads column then
                  ∑ position, if plan.layout.bitPosition slot column = some position.val then
                    claim.weight position else 0
                else 0
            else 0) ∧
    (∀ level : Fin plan.schedule.nonterminalCount,
      ∃ index : Fin plan.shape.auxiliaryClaims, index.val = level.val ∧
        input.auxiliaryValues index = (leaves.claims.normalized.auxiliary level).value ∧
        input.auxiliaryWeight index = plan.payloadWeight leaves.claims level ∧
        ∀ localIndex, input.auxiliaryWeight index (plan.offset level + localIndex.val) =
          (leaves.claims.normalized.auxiliary level).weight localIndex)

/-- **The actual exponent claims and the source claims describe the same relation.**
Changing split coordinates is reversible on each configured witness. It preserves all
decoder and auxiliary inputs and adds only the public padding constant to the total.
The equivalence includes false reports. It uses the logical bits and the individual
partial tables projected from the very oracles on which the prologue runs.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::CompiledLeaves::bind` -/
def ExponentHandoff : Prop :=
  ∀ (plan : SparsePlan), plan.Admitted → ∀ (hBound : plan.layout.ResidualBounded)
    (placement : RecordPlacement) (witness : placement.Witness) (payload : ℕ → Bool)
    (leaves : LeafTranscript plan),
    let oracle := placement.sparseOracle witness payload
    let physical := leaves.changeSplits oracle
    let projected := (placement.logicalVector plan.layout witness, plan.tables payload)
    let input := plan.projectInput physical.claims
    physical.changeSplits oracle = leaves ∧ input = plan.projectInput leaves.claims ∧
    (∑ index, physical.splits.1 index) = (∑ index, leaves.splits.1 index) +
      (plan.layout.originalClasses.map fun entry => leaves.padding entry.1 entry.2).sum ∧
    ((leaves.claims, projected) ∈
        logicalClaimsLanguage (plan.layout.toIntegerSystem hBound) plan.schedule ↔
      (∀ claim ∈ plan.earlier physical.claims, claim.Holds oracle) ∧
      (∀ index : Fin plan.shape.decoderPieces.length,
        let piece := input.piece index
        ∃ block ∈ plan.layout.classBlocks, block.opcode = piece.opcode ∧
          input.decoderValues index =
            decoderProjection piece.opcode block.logCapacity
              (recordAt plan.layout.counts oracle.records piece.opcode) piece) ∧
      ∀ index : Fin plan.shape.auxiliaryClaims,
        input.auxiliaryValues index =
          ∑ bit ∈ Finset.range (2 ^ plan.variableCount),
            input.auxiliaryWeight index bit * boolField (payload bit))

/-! ### Coverage registration -/

-- CHECK: crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::log_records
-- rounds the reserved ranks. The endpoint weights vanish on every unused rank.
/-- **Every nonempty reservation admits the ordered gathers of its endpoints and membership.**
Admission bounds the live count by the reserved ranks. On an empty table there can be
no native claim on a present class. Otherwise each endpoint weight vanishes off the
live prefix, including when the placement reserves more space than the header uses.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
def BridgeRegistrationExists : Prop :=
  ∀ placement : RecordPlacement, placement.Admitted →
    let live := (MOpcode.all.map placement.counts).sum
    live ≤ 2 ^ Nat.clog 2 placement.ranks ∧
    ∀ endpoints : List NativeEndpoint, (∀ endpoint ∈ endpoints, endpoint.Fits placement) →
      (placement.ranks = 0 → endpoints = []) ∧
      (0 < placement.ranks → (∃ count, Nonempty (BridgeSources endpoints count)) ∧
        ∃ table : Bridge.RecordPlacement (Nat.clog 2 placement.ranks),
          table.counts = placement.counts ∧ table.ranks = placement.ranks ∧
          ∀ (count : ℕ) (sources : BridgeSources endpoints count) index,
            Bridge.WeightsOnLive live ((sources.registration table).endpointWeight index))

-- CHECK: crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register
-- uses indicator-weighted virtual claims even before the pointer checks. Only the decoded
-- row needs bytecode selection from the address chunks checked by
-- crates/binary-jolt-verifier/src/stages/reduce/cycles/chunk_mirror.rs::ChunkMirror::new_shared.
-- CHECK: crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer
-- checks the complete source list. `SparseFront.committed_bridge` constructs `SameCommitment`
-- and `BridgeSources.prepare_iff` supplies the agreement after a successful comparison.
-- CHECK: crates/binary-jolt-verifier/src/bitz/leaves.rs::NormalizedLeaves::append_sparse
-- preserves every native obligation. `native_claim_iff` transfers each virtual claim
-- to the decoded oracle using the pointer indicators established by `reads_bridge`.
-- CHECK: crates/binary-jolt-verifier/src/bitz/bridge/certificate.rs::PointerCertificate::new
-- covers the unused ranks as well. `pointer_identities_iff` gives the pointer checks.
-- `Bridge.selected_chunks` uses `chunksOneHot_of_mirrorResiduals` to select the position and
-- bytecode row. `RecordPlacement.digits_valid` then recovers all the decoded digits.
/-- **Coverage checks the virtual claims and class membership.** Both the normalized
leaves of the exponent transcript and the hosted reports use the header counts and
scalar weights for flags. The verified pointer, position and bytecode checks give
the sparse digit checks on the same witness. Each native claim is then equivalent to
its pending claim on the decoded oracle.
Together with the unchanged advice and auxiliary claims, these are all the pending
claims of the preceding stage.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::NormalizedLeaves::append_sparse`,
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
def BridgeRegistrationIff : Prop :=
  ∀ front : SparseFront, front.Admitted →
    let placement := front.placement
    ∀ (stage : front.Stage) (draws : Fin front.shape.drawCount → SparseField)
      (shapes : List Hosted.MemberShape) (host : SparseHost front.bundle shapes),
      host.Realizes front.shape front.sources (front.projectInput stage) draws →
    let earlier := earlierLeaves front.plan stage.2
    ∀ (rounds : ℕ) (point : Fin rounds → SparseField) (reported : SparseHost.Reports shapes),
      let pending := earlier ++ host.pending front.shape draws point reported
      let endpoints := SparsePending.nativeEndpoints pending
      (∀ endpoint ∈ endpoints, endpoint.Fits placement) ∧
      ∀ (count : ℕ) (sources : BridgeSources endpoints count)
        (context : Bridge.BridgeView front.bundle),
        let readWitness := witnessOf placement front.shape.auxiliary
        placement.SameCommitment readWitness context →
        ∀ checked : sources.Prepared context,
        let table := context.registration.placement
        let view := sources.view context checked
        let registration := view.registration
        ∀ data : front.bundle.Data,
          let witness := readWitness data
          let oracle := placement.sparseOracle witness (payloadOf placement front.shape.auxiliary data)
          let nativeClaims := ∀ index : Fin endpoints.length,
            let endpoint := endpoints.get index
            endpoint.value = Bridge.virtualClaim (fun rank => endpoint.onTiles placement rank.val)
              (view.virtualSource (sources.endpointSource index) data)
          let adviceClaims := ∀ claim ∈ SparsePending.adviceClaims pending, claim.Holds oracle
          let auxiliaryClaims := ∀ claim ∈ SparsePending.auxiliaryClaims pending, claim.Holds oracle
          let decodedClaims :=
            (∀ claim ∈ pending, ∀ endpoint, claim.native? = some endpoint →
              (claim.Holds oracle ↔ endpoint.value = Bridge.virtualClaim
                (fun rank => endpoint.onTiles placement rank.val)
                (view.recordBit endpoint.source.sourceId data))) ∧
            (((∀ claim ∈ pending, claim.Holds oracle) ∧ Bridge.MembershipHolds view data) ↔
              (sources.values table, data) ∈ Bridge.coverageInputLanguage view ∧
              adviceClaims ∧ auxiliaryClaims)
          (placement.DigitsValid witness → Bridge.BytecodeSelected view data →
            placement.ReadsBridge witness view registration data ∧
            Bridge.VirtualAgreesWithTrace view data) ∧
          ((sources.values table, data) ∈ Bridge.coverageInputLanguage view ↔
            Bridge.MembershipHolds view data ∧ nativeClaims) ∧
          ((nativeClaims ∧ adviceClaims ∧ auxiliaryClaims) ∧ Bridge.MembershipHolds view data ↔
            (sources.values table, data) ∈ Bridge.coverageInputLanguage view ∧
            adviceClaims ∧ auxiliaryClaims) ∧
          (placement.DigitsValid witness → Bridge.BytecodeSelected view data → decodedClaims) ∧
          (view.pointer.OneHot view.live data →
            Protocol.PositionSelected (fieldTable (view.trace data)) →
            Bridge.BytecodeSelected view data → placement.DigitsValid witness ∧
            placement.ReadsBridge witness view registration data ∧ decodedClaims)

/-! ### Security of the sparse prologue -/

open PFunctor FreeM

/-- **The prologue and its neighbours use the same intermediate languages.** Admission
gives the members their algebraic side conditions. On the configured oracles, the input
language is the exponent claims together with the outstanding checks of the live records.
For any realization of the members, the output language is the member part of the host's
input language, the sign-extension claims and the unconsumed obligations.
`crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream` -/
def SparsePrologueInterfaces : Prop :=
  ∀ front : SparseFront, front.Admitted →
    front.shape.WellFormed ∧ front.frontOutputLanguage = sparseInputLanguage front ∧
    (∀ stage : front.Stage,
      ∀ endpoint ∈ SparsePending.nativeEndpoints (earlierLeaves front.plan stage.2),
        endpoint.Fits front.placement) ∧
    ∀ (stage : front.Stage) (data : front.bundle.Data)
      (draws : Fin front.shape.drawCount → SparseField)
      (shapes : List Hosted.MemberShape) (host : SparseHost front.bundle shapes),
      host.Realizes front.shape front.sources (front.projectInput stage) draws →
        ((updateOutput stage front.shape.drawCount draws, data) ∈ sparseOutputLanguage front ↔
          front.Carried stage data ∧ host.InputHolds data ∧
            ∀ value ∈ front.shape.signExtensionClaims (front.sources data) draws, value = 0)

/-- **Perfect completeness of the sparse prologue.** On an admitted front, true pending
claims and valid records give true member sums and linear claims for every draw. -/
def SparseProloguePerfectlyComplete : Prop :=
  ∀ front : SparseFront, front.Admitted →
    Choreo.PerfectlyComplete (sparsePrologue front)
      (sparseInputRelation front) (sparseOutputRelation front)

/-- **Round-by-round soundness of the sparse prologue.** The exponent transcript fixes the
decoder and auxiliary weights before the verifier draws. A false relation passes with probability at
most Rust's loss divided by $2^{128}$. -/
def SparsePrologueRoundByRoundSound : Prop :=
  ∀ front : SparseFront, front.Admitted →
    (Choreo.oracleVerifier (sparsePrologue front)).rbrSoundness
      (sparseInputLanguage front) (sparseOutputLanguage front)
      (sparsePrologueError front.shape)

/-- **Round-by-round knowledge soundness of the sparse prologue.** The configured bits
are already oracle data, so the auxiliary witness is empty and the error is the same. -/
def SparsePrologueKnowledgeSound : Prop :=
  ∀ front : SparseFront, front.Admitted →
    (Choreo.oracleVerifier (sparsePrologue front)).rbrKnowledgeSoundness
      (fun input (_ : Unit) => input ∈ sparseInputLanguage front)
      (fun _ _ output (_ : Unit) => output ∈ sparseOutputLanguage front)
      (sparsePrologueError front.shape)

/-! ### Refinement and ledger -/

/-- **The prologue makes no check and outputs its draws.** Every transcript preserves
the statement's earlier fields and the oracle data.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::draw` -/
def SparsePrologueEval : Prop :=
  ∀ (front : SparseFront) (stage : front.Stage) (data : front.bundle.Data)
    (draws : Fin front.shape.drawCount → SparseField),
    let transcript := sparseTranscript front.shape.drawCount draws
    let run := (sparsePrologue front stage).eval data transcript
    run.1 = [] ∧ run.2 = (updateOutput stage front.shape.drawCount draws, data)

/-- **Replay of the per-block draws agrees with the single interactive challenge.**
For an admitted front, the executable draw program consumes exactly the recorded
coordinates and leaves the rest of the stream for the outer batch. The interactive
output recovers the same pending leaves, coordinates and oracles.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::draw`,
`crates/binary-jolt-verifier/src/bitz/auxiliary/reduce.rs::AuxMember::draw` -/
def SparsePrologueReplay : Prop :=
  ∀ front : SparseFront, front.Admitted →
    ∀ (stage : front.Stage) (data : front.bundle.Data) (stream recorded rest : List SparseField),
      (sparseReplay front.shape).runReplay stream = .ok (recorded, rest) ↔
        ∃ draws : Fin front.shape.drawCount → SparseField,
          let transcript := sparseTranscript front.shape.drawCount draws
          let run := (sparsePrologue front stage).eval data transcript
          stream = recorded ++ rest ∧ recorded = List.ofFn draws ∧ run.1 = [] ∧
          stageOf (Stage := front.Stage) front.shape.drawCount run.2.1 = stage ∧
          drawsOf (Stage := front.Stage) front.shape.drawCount run.2.1 = draws ∧ run.2.2 = data

/-- **The sparse draws are Rust's coordinates**: on a well-formed shape, the draws before the
auxiliary coefficients are the decoder pieces plus $m + 8$ per comparison block and $m + 6$ per
sign-extension block. `crates/binary-jolt-verifier/src/bitz/sparse.rs::SparseGeometry::sparse_coordinates` -/
def SparseDrawsEqCoordinates : Prop :=
  ∀ shape : SparseShape, shape.WellFormed →
    shape.sparseDraws = shape.decoderPieces.length +
      (shape.blocks.map SparseShape.comparisonDraws).sum +
      (shape.blocks.map SparseShape.signExtensionDraws).sum

/-- **The phase contributes one challenge exactly when Rust charges a loss.** The
coordinate count includes one coefficient per nonterminal table after the sparse
coordinates. The sum of the round errors on each path charges the loss once.
`crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::arithmetic_rows` -/
def SparsePrologueLedger : Prop :=
  ∀ front : SparseFront, front.Admitted →
    let shape := front.shape
    let tables := (front.plan.map fun plan => plan.schedule.nonterminalCount).getD 0
    shape.drawLengths.sum = shape.drawCount ∧
    (shape.prologueLoss = 0 → sparsePrologueProtocolSpec shape = OracleProtocolSpec.done) ∧
    shape.decoderPieces = (front.plan.map fun plan => plan.layout.decoderInventory).getD [] ∧
    shape.drawCount = 2 * (shape.blocks.filter fun block =>
      SparseShape.hasDecoder block.opcode).length +
      (shape.blocks.map SparseShape.comparisonDraws).sum +
      (shape.blocks.map SparseShape.signExtensionDraws).sum + tables ∧
    ∀ path : Path (sparsePrologueProtocolSpec shape),
      let nodes := challengeNodesOn oracleRoles (sparsePrologueProtocolSpec shape) path
      nodes.card = (if shape.prologueLoss = 0 then 0 else 1) ∧
        (∑ node ∈ nodes, sparsePrologueError shape node) =
          (shape.prologueLoss : ℝ≥0∞) / 2 ^ 128

/-- **Without arithmetic the prologue is the identity.** No challenge node, member or
linear claim remains.
`crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream` -/
def SparsePrologueEmpty : Prop :=
  ∀ front : SparseFront, front.plan = none →
    let shape := front.shape
    shape.prologueLoss = 0 ∧ shape.drawCount = 0 ∧ sparsePrologueProtocolSpec shape = OracleProtocolSpec.done ∧
    shape.decoderPieces = [] ∧ shape.auxiliary = none ∧
    ∀ (stage : front.Stage) (data : front.bundle.Data)
      (draws : Fin shape.drawCount → SparseField),
      let run := (sparsePrologue front stage).eval data (sparseTranscript shape.drawCount draws)
      run.1 = [] ∧ stageOf (Stage := front.Stage) shape.drawCount run.2.1 = stage ∧
      run.2.2 = data ∧ shape.sparseMembers (front.projectInput stage) (front.sources data) draws = [] ∧
      shape.signExtensionClaims (front.sources data) draws = [] ∧ shape.signRegistrations draws = []

end BinaryJoltQed.Piop.Integer.Records
