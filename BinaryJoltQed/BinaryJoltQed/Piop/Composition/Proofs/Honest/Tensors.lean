import BinaryJoltQed.Piop.Composition.Proofs.Honest.Packed
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Widths
import BinaryJoltQed.Piop.Composition.Proofs.Honest.PhysicalCell
import BinaryJoltQed.Piop.Integer.Proofs.Physical

/-!
# Advice tensor claims on the original commitment

The physical address reads the same bit as the arithmetic front. For narrow records
in interleaved words the writer also clears every unused upper bit.
-/

namespace BinaryJoltQed.Piop.Composition

open Interactive Hosted Integer Integer.Records Integer.Bridge Verifier.Transcript
open private record_rank from BinaryJoltQed.Piop.Integer.Records.Proofs.Bridge
open private positive_wide from BinaryJoltQed.Piop.Integer.Records.Proofs.Witness.Packing
open private MachineProofs.packed_record MachineProofs.packed_advice from
  BinaryJoltQed.Piop.Integer.Bridge.Proofs.CommittedFront
open private advice_cell from BinaryJoltQed.Piop.Composition.Proofs.Honest.Packed
open private upper_advice_bit from BinaryJoltQed.Piop.Composition.Proofs.Honest.Trace
open private adviceSupport adviceEvaluation from BinaryJoltQed.Piop.Integer.Proofs.Physical

variable {shape : Spec.Shape} {inst : Spec.Instance shape} (live : LivePlan inst)
  {bundle : OracleBundle} {view : BridgeView bundle} {read : bundle.Data → Witness shape}

/-- The packed record's advice is unchanged by truncation and virtualization. -/
private theorem packed_source (sheets : live.front.packing.placement.Witness) (op : MOpcode) (i : ℕ)
    (active : i < live.front.packing.placement.counts op) (bit : Fin (2 ^ wordBits)) :
    MSource.read (live.front.stage.plan.recordsOf sheets op i) bit (.word .advice) =
      boolField ((live.front.packing.placement.advice sheets op i).getLsbD bit.val) := by
  let p := live.front.packing.placement
  have bound : i < live.front.plan.layout.counts op := active.trans_eq (live.front.packing.live op)
  have fits : (packedRecord live.front.packing sheets op i).cycle <
      2 ^ (packedPlan live.front.packing).logT := (p.pointer sheets op i).isLt
  change MSource.read ((packedPlan live.front.packing).recordsOf sheets op i) bit _ = _
  simp only [ConfiguredLayout.recordsOf, MachineProofs.packed_record live.front.packing sheets op i
    bound, dite_eq_left fits, classRecord, Constraints.Run.CommittedMRecord.virtualize,
    MSource.read, MRecord.word, MachineProofs.packed_advice, BitVec.testBit_toNat]

/-- With interleaving, the stride doubles the 32-bit shared width. -/
private theorem paired_width (inter : live.front.packing.placement.interleaved) :
    live.physical.sharedWidth = 32 ∧
      live.front.packing.placement.wordLogStride = 6 := by
  let p := live.front.packing.placement
  have mixed := (live.placement_admitted.2.2.2.2.2.2.1.2.2.1 inter).1
  have nz : p.wideCount ≠ 0 := by
    have h : p.mixed = true := mixed
    simp [Records.RecordPlacement.mixed] at h
    exact h.1
  refine ⟨live.shared_width.trans (live.half_width mixed), ?_⟩
  change p.wordLogStride = 6
  simp [Records.RecordPlacement.wordLogStride, nz, show p.interleaved = true from inter]

/-- The cell read by a nonzero advice weight is in the commitment and holds the requested bit. -/
theorem LivePlan.reads_advice (matched : live.Matches read view) (data : bundle.Data) :
    live.physical.ReadsAdvice (committedTable view) data
      (live.front.stage.plan.recordsOf (read data)) := by
  intro rank _ op index atRank bit low
  let p := live.front.packing.placement
  rw [live.rank_record_eq] at atRank
  obtain ⟨active, rfl⟩ := record_rank p atRank
  have inside := live.rank_bound (live.rank_entry active)
  have limit : bit.val < 64 := bit.isLt
  rw [packed_source live (read data) op index active,
    advice_cell p (read data) op index bit.val low]
  dsimp only [MPlacement.adviceCell]
  rw [live.in_word]
  by_cases inter : p.interleaved
  · obtain ⟨width, stride⟩ := paired_width live inter
    rw [ite_eq_left inter, ite_eq_left inter, width]
    exact live.shared_cell matched data _ _ inside (by rw [stride]; omega)
  have plain := Bool.eq_false_iff.mpr inter
  have width : live.physical.sharedWidth = 2 ^ p.wordLogStride := by
    rw [live.shared_width]
    have dims := live.integer_dimensions
    have stride := dims.1
    rw [dims.2.2.1, ite_eq_right inter, Nat.add_zero] at stride
    rw [stride]
  rw [ite_eq_right inter, ite_eq_right inter]
  by_cases separate : p.mixed && decide (32 ≤ bit.val)
  · obtain ⟨mixed, top⟩ := Bool.and_eq_true_iff.mp separate
    have high := of_decide_eq_true top
    have wide : op.width = 64 := by
      cases op <;> simp [MOpcode.width] at low ⊢
      omega
    have count := (upper_lookup p live.placement_admitted).choose_spec op index active wide
    have short := live.shared_width.trans (live.half_width mixed)
    rw [ite_eq_left separate, short, ite_eq_right (not_lt.mpr high),
      live.upper_slot op index active wide mixed]
    exact live.upper_cell matched data _ _ mixed plain count.1 (by omega)
  · have fitsCell : bit.val < 2 ^ p.wordLogStride := by
      by_cases top : 32 ≤ bit.val
      · have single : p.mixed = false := by simpa [top] using separate
        have wide : op.width = 64 := by
          cases op <;> simp [MOpcode.width] at low ⊢
          omega
        have nz : p.wideCount ≠ 0 := positive_wide live.placement_admitted op index active wide
        simp [Records.RecordPlacement.wordLogStride, nz, single, limit]
      · unfold Records.RecordPlacement.wordLogStride
        split <;> omega
    rw [ite_eq_right separate, width, ite_eq_left fitsCell]
    exact live.shared_cell matched data _ _ inside fitsCell

/-- The reported endpoints therefore give true tensor claims on the same original sheets. -/
theorem LivePlan.advice_tensors (matched : live.Matches read view) (data : bundle.Data)
    (split : live.front.stage.Split)
    (sparse : SparseShape) (draws : Fin sparse.drawCount → F128)
    (batch : SparseBatch live.front.stage.extended) {nativeShape : NativeShape}
    (output : HostOutput nativeShape batch.shapes) :
    let endpoints := live.front.stage.endpoints (nativeShape := nativeShape) split sparse draws
      batch output
    endpoints.Holds live.front.stage.plan (live.front.stage.plan.recordsOf (read data)) →
    Reduce.Ports.PortClaimsHold (committedTable view) data
      (endpoints.advice.map (live.physical.adviceClaim (committedTable view))) := by
  intro endpoints valid tensor member
  obtain ⟨claim, belongs, rfl⟩ := List.mem_map.mp member
  have support := adviceSupport live.front.stage split sparse draws batch
    (nativeShape := nativeShape) output claim belongs
  exact (adviceEvaluation (live.reads_advice matched data) claim support).trans
    (valid claim (List.mem_append_right _ belongs)).symm

end BinaryJoltQed.Piop.Composition
