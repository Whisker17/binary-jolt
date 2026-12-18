import BinaryJoltQed.Piop.Integer.Defs.Configured

/-!
# The configured integer argument and the machine

These statements identify the predicate on machine records, the two ways of evaluating the
front's weights, and the machine obligation that follows from all three parts of the argument.

## Main definitions

* `MulDivClassEquationsSound`, `MulDivClassEquationsComplete`, `IntegerArgumentExists`:
  the class checks and encoder for all M operations.
* `ConfiguredFormConstantAt`, `ConfiguredCoefficientAt`: the block formulas in the two layouts.
* `ConfiguredIntegerRecords`, `ConfiguredHonestRecords`: the two directions at the trace.

## Main results

The corresponding theorems are in `Piop/Integer/Proofs/Configured.lean`.
-/

namespace BinaryJoltQed.Piop.Integer

open Interactive Records

/-- **Every checked M record has the ISA result.** The class checks include the comparisons
and sign extension. The integer equations alone would allow an out-of-range remainder.
`crates/binary-jolt-arith/src/integer/rv64m.rs::Shape::class` -/
def MulDivClassEquationsSound : Prop :=
  ∀ record : Constraints.Run.MRecord, recordChecks record →
    record.rd = MOpcode.eval record.op record.rs1 record.rs2

/-- **The honest encoder satisfies every class check**, including the zero-divisor and signed
overflow cases. The result is the ISA word, sign-extended for W opcodes.
`crates/binary-jolt-arith/src/integer/encoding.rs::Recipe::encode` -/
def MulDivClassEquationsComplete : Prop :=
  ∀ (cycle : ℕ) (opcode : Rv64i.MulDivOp ⊕ Rv64i.MulDivWOp) (first second : Rv64i.Word),
    recordChecks ⟨cycle, opcode, first, second, MOpcode.eval opcode first second,
      encodeIntegerFields opcode first second⟩

/-- **The machine's integer argument can use this encoder and these checks.** In addition to
the two semantic directions, the machine interface requires that truncating the advice to its
committed width and restoring the virtual words preserve the checks.
`crates/binary-jolt-arith/src/integer/rv64m.rs::Record` -/
def IntegerArgumentExists : Prop :=
  ∃ argument : Constraints.Run.IntegerArgument,
    argument.encode = encodeIntegerFields ∧ argument.Holds = recordChecks

/-- **A slotwise constant equals the sum of the weighted class constants.** In the per-class
layout, each rank span contributes at its own offset, including padding. In the shared
layout, only the live tiles contribute.
The equality holds at arbitrary record points, including non-Boolean ones.
`crates/binary-jolt-verifier/src/bitz/piop/query.rs::block_weights` -/
def ConfiguredFormConstantAt : Prop :=
  ∀ (plan : ConfiguredLayout) (prime : ℕ) (equation : Fin plan.system.equationCount)
    (side : FormSide) (point : Fin plan.system.logRecords → ZMod prime),
    plan.system.formConstantAt prime equation side point =
      (plan.layout.blocks.map fun block =>
        let weight := match plan.layout.placement with
          | .perClass _ => blockWeight point block
          | .shared _ tiles => sharedMass tiles block.opcode point none
        weight * (block.opcode.integerClass.formConstant equation side : ZMod prime)).sum

/-- **The slotwise bit weights evaluate to Rust's rectangle or shared formula.** The record
point selects the equation slots. The bit point selects the column and record within each
rectangle or the common column and row of the shared layout.
`crates/binary-jolt-verifier/src/bitz/piop/weight/mod.rs::coefficient_at` -/
def ConfiguredCoefficientAt : Prop :=
  ∀ (plan : ConfiguredLayout) (prime : ℕ) (recordPoint : Fin plan.system.logRecords → ZMod prime)
    (claimWeight : Fin (3 * plan.system.equationCount) → ZMod prime)
    (bitPoint : Fin plan.system.logBits → ZMod prime),
    let weights := fun index : ℕ =>
      if hIndex : index < 3 * plan.system.equationCount then claimWeight ⟨index, hIndex⟩ else 0
    multilinearAt bitPoint (plan.system.queryWeight prime recordPoint claimWeight) =
      match plan.layout.placement with
      | .perClass rectangles =>
          perClassCoefficientAt plan.layout rectangles recordPoint bitPoint weights
      | .shared logWidth tiles =>
          sharedCoefficientAt plan.layout logWidth tiles recordPoint bitPoint weights

-- CHECK: `crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::prepare`
-- uses the registration already bound to the bridge for membership and pointer coverage.
/-- **The integer equations, sparse relations and bridge identities give every fetched row's
integer result.** The sparse blocks must be the front's blocks to constrain the same records.
One-hot pointers and membership identify the operation at each named cycle. Coverage supplies
at least one record at every active row, even if several records name that row.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::check_coverage` -/
def ConfiguredIntegerRecords : Prop :=
  ∀ (plan : ConfiguredLayout) (witness : plan.Witness) (bundle : OracleBundle)
    (view : Bridge.BridgeView bundle) (data : bundle.Data),
    plan.BridgeHolds witness view data →
    IntegerEquationsHold plan.system (plan.witnessBits witness) →
    ∀ (shape : SparseShape) (input : PrologueInput shape) (auxiliary : ℕ → SparseField),
      shape.blocks = plan.layout.classBlocks →
      shape.SparseRelationsHold input (plan.sparseSources witness shape auxiliary) →
      ∀ cycle, Rv64i.Configured.IntegerRecord (plan.row witness cycle)
        (Protocol.laneBase (plan.native witness) plan.widths plan.pub cycle)

/-- **The honest records of the named cycles satisfy both sets of checks.** The cycle assignment
places each live record on a row of its own opcode. Its machine obligation supplies the result.
The encoder then gives the advice, position and flags, including the packed remainder split.
`crates/binary-jolt-arith/src/integer/encoding.rs::Recipe::encode` -/
def ConfiguredHonestRecords : Prop :=
  ∀ (plan : ConfiguredLayout) (witness : plan.Witness)
    (pointer : MOpcode → ℕ → Fin (2 ^ plan.logT)),
    (∀ opcode index, index < plan.layout.counts opcode →
      (plan.row witness (pointer opcode index)).mode = some (.mul opcode)) →
    (∀ cycle, Rv64i.Configured.IntegerRecord (plan.row witness cycle)
      (Protocol.laneBase (plan.native witness) plan.widths plan.pub cycle)) →
    let records := fun (opcode : MOpcode) (index : ℕ) =>
      let cycle := pointer opcode index
      let base := Protocol.laneBase (plan.native witness) plan.widths plan.pub cycle
      classRecord ⟨cycle.val, opcode, base.rs1Value, base.rs2Value, base.rdWriteValue,
        encodeIntegerFields opcode base.rs1Value base.rs2Value⟩
    IntegerEquationsHold plan.system (plan.bitsOf records) ∧
      ∀ opcode index, index < plan.layout.counts opcode →
        SparseChecksHold opcode (records opcode index)

end BinaryJoltQed.Piop.Integer
