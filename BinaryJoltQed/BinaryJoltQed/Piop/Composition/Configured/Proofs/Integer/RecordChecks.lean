import BinaryJoltQed.Piop.Composition.Configured.Proofs.Integer.DecodedRanks
import BinaryJoltQed.Piop.Integer.Records.Proofs.Layout

/-!
# Arithmetic checks at each live M record

The dense equations and sparse checks constrain the same opcode and local index.
The pointer and advice cells identify the virtual record at each decoded rank,
even when several ranks name the same cycle.
-/

namespace BinaryJoltQed.Piop.Composition.Configured

open Integer Integer.Records Integer.Bridge Spec
open private MachineProofs.packed_record from
  BinaryJoltQed.Piop.Integer.Bridge.Proofs.CommittedFront

variable {shape : Spec.Shape} {inst : Instance shape} (live : LivePlan inst)
  (w : Witness shape)
  (dense : IntegerEquationsHold live.front.stage.plan.system (live.front.stage.bits w))
  (sparse : ∀ op i, i < live.front.stage.plan.layout.counts op →
    SparseChecksHold op (live.front.stage.plan.recordsOf w op i))

include dense sparse in
/-- At a live class index the packed pointer selects the operands, destination and
flags on sheet zero. Only the opcode-width advice bits come from the record cells.
`crates/binary-jolt-arith/src/integer/rv64m.rs::Shape::class`,
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparseGeometry` -/
theorem LivePlan.recordChecks_at (op : MOpcode) (index : ℕ)
    (active : index < live.front.packing.placement.counts op)
    (r : Constraints.Run.MRecord)
    (packed : Bridge.packedRecord live.front.packing w op index = r.committed)
    (within : r.cycle < 2 ^ shape.logT) :
    Integer.recordChecks (r.committed.virtualize (w ⟨0, Nat.two_pow_pos _⟩)
      inst.admitted.widths (publicRows inst) within) := by
  let plan := live.front.stage.plan
  have bound : index < plan.layout.counts op := active.trans_eq (live.front.packing.live op)
  have classes := (mLayout_equations_iff_classEquations plan.layout plan.admitted plan.bounded
    (plan.recordsOf w)).mp dense
  have checks : MRecordChecks op (plan.recordsOf w op index) :=
    ⟨classes op index bound, sparse op index bound⟩
  have decoded : (plan.decoded w op)[index]? = some r.committed :=
    (MachineProofs.packed_record live.front.packing w op index bound).trans
      (congrArg some packed)
  have fits : r.committed.cycle < 2 ^ plan.logT := within
  have opcode : op = r.committed.op := congrArg Constraints.Run.CommittedMRecord.op packed
  simp only [ConfiguredLayout.recordsOf, decoded, dite_eq_left fits] at checks
  rw [opcode] at checks
  exact checks

include dense sparse in
/-- Each occurrence in the decoded list passes its own check, including duplicates.
The advice readers need only agree below the width of the opcode at that rank.
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::with_live_counts`,
`crates/binary-jolt-arith/src/integer/rv64m.rs::Record` -/
theorem LivePlan.decoded_recordChecks (valid : live.front.packing.placement.DigitsValid w)
    (cells : ∀ (op : MOpcode) (index : ℕ), index < live.front.packing.placement.counts op →
      ∀ bit < op.width, (live.front.packing.placement.advice w op index).getLsbD bit =
        inst.readRecord w (.advice (live.front.packing.placement.recordRanks op index).1 bit)) :
    ∀ r ∈ inst.decodeInteger w, ∀ within,
      Integer.recordChecks (r.committed.virtualize (w ⟨0, Nat.two_pow_pos _⟩)
        inst.admitted.widths (publicRows inst) within) := by
  intro record member within
  obtain ⟨i, rfl⟩ := List.mem_iff_get.mp member
  let r := (inst.decodeInteger w).get i
  obtain ⟨index, cycle, active, rank, _, time, _, pointer⟩ := live.decoded_index w valid i
  refine live.recordChecks_at w dense sparse r.op index active r ?_ within
  refine congrArg₂ (fun t word => Constraints.Run.CommittedMRecord.mk t r.op word)
    ((congrArg Fin.val pointer).trans time) ?_
  have entry := live.rank_entry active
  rw [rank] at entry
  have fields : r.fields.advice = BitVec.ofFnLE fun bit : Fin 64 =>
      decide (bit.val < Constraints.Run.MOp.width r.op) && inst.readRecord w (.advice i.val bit.val) :=
    (live.decoded_fields w entry (List.getElem?_eq_getElem i.isLt)).2.2
  change (live.front.packing.placement.advice w r.op index).setWidth
    (Constraints.Run.MOp.width r.op) = r.fields.advice.setWidth (Constraints.Run.MOp.width r.op)
  rw [fields]
  apply BitVec.eq_of_getLsbD_eq
  intro bit low
  have width : Constraints.Run.MOp.width r.op ≤ 64 := by
    cases r.op <;> simp [Constraints.Run.MOp.width]
  have read := cells r.op index active bit low
  rw [rank] at read
  simp only [BitVec.getLsbD_setWidth, BitVec.getLsbD_ofFnLE, dite_eq_left (low.trans_le width),
    decide_eq_true low, Bool.true_and, read]

end BinaryJoltQed.Piop.Composition.Configured
