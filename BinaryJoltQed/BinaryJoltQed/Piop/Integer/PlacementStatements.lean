import BinaryJoltQed.Piop.Integer.Defs.Placement
import BinaryJoltQed.Piop.Integer.Records.Defs.Selected

/-!
# The integer argument on a placed honest witness

The geometry supplies a projection only for representable records that fit. The first
statement derives both facts from the run. The remaining statements use the same committed
sheets for the equations, the sparse checks, the bridge and the input to the front.

## Main definitions

* `HonestPlacementProjects` recovers each original record at its decoded rank.
* `HonestPlacementChecks` gives the equations and the sparse checks, including padding.
* `HonestPlacementBridge` gives agreement, membership and coverage.
* `HonestPlacementPackedBridge` constructs the shared commitment and reads its live ranks.
* `AdmittedPlacementBridge` derives the packing and program from the admitted instance.
* `HonestPlacementStage` identifies the bits in the configured input language.

## Main results

The theorems are in `Proofs/Placement.lean` and `Proofs/PlacementBridge.lean`.
`Proofs/AdmittedPlacement.lean` applies the writer to the selected layout.
-/

namespace BinaryJoltQed.Piop.Integer

open Interactive Records
open Protocol.Tables (logKRam)

/-- **The run fits, and every live rank reads back its record.** The geometry can permute
the committed lists. The counts and tile order give each local index a unique global rank
in the decoded order, and the native trace supplies the missing words, flags and position.
`crates/binary-jolt-prover/src/bitz/placement.rs::write` -/
def HonestPlacementProjects : Prop :=
  ∀ (plan : ConfiguredLayout) (execution : HonestPlacement plan),
    Constraints.Run.RecordsRepresentable (2 ^ plan.logT) (2 ^ logKRam plan.widths)
      execution.straddle execution.integer ∧
    plan.geometry.Fits execution.straddle execution.integer ∧
    plan.geometry.Projects execution.witness execution.table execution.straddle execution.integer ∧
    (∀ opcode, (plan.decoded execution.witness opcode).length = plan.layout.counts opcode) ∧
    (∀ opcode index, index < plan.layout.counts opcode →
      ∃! rank : Fin plan.liveRecords, plan.rankRecord rank = some (opcode, index)) ∧
    ∀ rank < plan.liveRecords, execution.ReadsRank rank

/-- **The projected bits satisfy all equations and sparse checks.** Matching the blocks
makes the sparse members read the front's live records and its dummy records. The auxiliary
table plays no part in the comparison or sign-extension checks.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparseGeometry` -/
def HonestPlacementChecks : Prop :=
  ∀ (plan : ConfiguredLayout) (execution : HonestPlacement plan),
    IntegerEquationsHold plan.system (plan.witnessBits execution.witness) ∧
    ∀ (shape : SparseShape) (auxiliary : ℕ → SparseField), shape.blocks = plan.layout.classBlocks →
      ∀ (index : ℕ) (block : Block), shape.blocks[index]? = some block →
        ∀ position < 2 ^ block.logCapacity, SparseChecksHold block.opcode
          ((plan.sparseSources execution.witness shape auxiliary).records index position)

-- CHECK: crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer
-- uses one committed view for the placement, membership sources and pointer reads.
-- `honestPlacement_packedBridge` supplies `placedBridge` from the physical writer.
/-- **The placed records satisfy the global bridge obligations.** The original sheets are
read from the bundle. Registration must name the two membership sources and assign each
tile its public opcode. Each active cycle has exactly one pointer in the decoded table.
`crates/binary-jolt-verifier/src/bitz/bridge/classes.rs::membership_at`,
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::check_coverage` -/
def HonestPlacementBridge : Prop :=
  ∀ (plan : ConfiguredLayout) (execution : HonestPlacement plan) (bundle : OracleBundle)
    (view : Bridge.BridgeView bundle) (data : bundle.Data),
    plan.placedBridge execution.witness view data →
    plan.BridgeHolds execution.witness view data

-- CHECK: crates/binary-jolt-prover/src/bitz/placement.rs::write_blocks writes the pointer
-- and advice of each retained record. `selected_placement_admitted` checks the physical layout,
-- `selected_program` supplies the program and `prepared_order` the sources.
-- `honestPlacement_packedBridge` constructs both `placedBridge` and `SameCommitment`.
/-- **The honest writer and the sparse front use one physical commitment.** Each class is
written in its decoded order. The live ranks recover the cycle and the committed advice of
that record. The packed sheets recover the entire logical bit vector of the run.
Padding selects zero and the native trace and unrelated cells are preserved.
The bridge checks read those very sheets for every choice of the auxiliary payload.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer` -/
def HonestPlacementPackedBridge : Prop :=
  ∀ (plan : ConfiguredLayout) (execution : HonestPlacement plan) (packing : plan.Packing),
    let placement := packing.placement
    placement.Admitted →
    ∀ (aux : Option AuxiliaryGeometry)
      (program : BridgeProgram placement (sparseBundle placement aux)),
    let read := witnessOf placement aux
    ∃ (view : Bridge.BridgeView (sparseBundle placement aux)) (witness : placement.Witness),
      program.Matches view ∧ placement.SameCommitment read view ∧
      placement.Preserves witness execution.table execution.witness ∧
      placement.DigitsValid witness ∧
      placement.logicalVector plan.layout witness = plan.witnessBits execution.witness ∧
      (∀ opcode index, index < plan.layout.counts opcode →
        ∃ record, (plan.decoded execution.witness opcode)[index]? = some record ∧
          (placement.pointer witness opcode index).val = record.cycle ∧
          placement.advice witness opcode index = record.advice.setWidth 64) ∧
      (∃ data, read data = witness) ∧
      ∀ data, read data = witness →
        plan.placedBridge execution.witness view data ∧ Bridge.BytecodeSelected view data ∧
        plan.BridgeHolds execution.witness view data

-- CHECK: crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::m_rects
-- uses the suffix recovered by `selected_packing`. `selected_program` supplies the original
-- straddle decoder and prepared order. `selected_lawful` supplies the geometry contract.
-- CHECK: crates/binary-jolt-verifier/src/bitz/prepared.rs::ArithmeticShape::from_schedule
-- uses the pinned logical layout and partial tables, both checked by `admitted_sparse`.
/-- **Admission determines the physical witness and the bridge program.** The live case
uses the selected schedule. Each earlier rectangle keeps its original contents, even
when the M records have a separate upper segment. Writing a word at its declared width
needs no assumption about the equations or the sparse claims.
`crates/binary-jolt-prover/src/bitz/placement.rs::write_blocks`,
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer` -/
def AdmittedPlacementBridge : Prop :=
  ∀ (shape : Spec.Shape) (inst : Spec.Instance shape),
    (∑ op, inst.header.integerCapacity op) ≠ 0 →
    ∃ (layout : PhysicalLayout inst) (sparse : SparsePlan),
      let p := layout.placement inst
      inst.admitted.bitzPlan.bind (arithmeticPlan inst.header.integerCapacity inst.header.integerCount) = some sparse ∧
      sparse.Admitted ∧ (∀ Rest carried, (layout.front inst sparse Rest carried).Admitted) ∧
      p.Selected inst.admitted (some sparse) ∧ p.Admitted ∧
      inst.witnessGeometry.Lawful (2 ^ logKRam inst.admitted.widths) ∧
      (∀ (bundle : OracleBundle) (read : bundle.Data → p.Witness),
        ∃ (program : BridgeProgram p bundle) (view : Bridge.BridgeView bundle),
          program.straddles = inst.decodeStraddle ∘ read ∧ program.Matches view ∧
          p.SameCommitment read view ∧ p.ReadsDigits read view) ∧
      (∀ (table : Fin (2 ^ p.logT) → Fin 256 → Bool) (template : p.Witness)
          (cycles : MOpcode → ℕ → Fin (2 ^ p.logT))
          (words : (op : MOpcode) → ℕ → BitVec op.width),
        ∃ witness : p.Witness, p.Preserves witness table template ∧
          p.PreservesPrefix inst.admitted witness template ∧
          (∀ op i, i < p.counts op → p.pointer witness op i = cycles op i ∧
            p.advice witness op i = (words op i).setWidth 64 ∧
            p.PointsTo witness (p.recordRanks op i).1 (cycles op i)) ∧
          ∀ rank < p.ranks, (MOpcode.all.map p.counts).sum ≤ rank →
            p.PointsTo witness rank ⟨0, Nat.two_pow_pos _⟩) ∧
      (∃ (plan : ConfiguredLayout) (packing : plan.Packing),
          plan.layout = sparse.layout ∧ packing.placement = p ∧
          ∀ (execution : HonestPlacement plan) (aux : Option AuxiliaryGeometry),
            let placement := packing.placement
            let read := witnessOf placement aux
            ∃ (program : BridgeProgram placement (sparseBundle placement aux))
              (view : Bridge.BridgeView (sparseBundle placement aux)) (witness : placement.Witness),
              program.Matches view ∧ placement.SameCommitment read view ∧
              placement.Preserves witness execution.table execution.witness ∧
              placement.DigitsValid witness ∧
              placement.logicalVector plan.layout witness = plan.witnessBits execution.witness ∧
              (∃ data, read data = witness) ∧
              ∀ data, read data = witness →
                plan.placedBridge execution.witness view data ∧ Bridge.BytecodeSelected view data ∧
                plan.BridgeHolds execution.witness view data)

/-- **The configured front reads the placed honest witness.** Earlier identities remain
premises because the integer argument does not establish them. The projection reads exactly
the logical bits used in the equations.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic` -/
def HonestPlacementStage : Prop :=
  ∀ (stage : IntegerStage) (execution : HonestPlacement stage.plan)
    (earlier : stage.Stage) (data : stage.bundle.Data),
    stage.witness data = execution.witness → (earlier, data) ∈ stage.carried →
    stage.projection.f data = stage.plan.witnessBits execution.witness ∧
      (earlier, data) ∈ stage.inputLanguage

end BinaryJoltQed.Piop.Integer
