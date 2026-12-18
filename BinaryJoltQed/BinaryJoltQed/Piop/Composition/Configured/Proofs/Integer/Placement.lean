import BinaryJoltQed.Piop.Composition.Configured.Proofs.Integer.CycleResiduals
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Integer.DecodedRanks
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Integer.Projection

/-!
# Placement of decoded integer records

Each occurrence in the decoded list has a live tile index and a certified cycle.
The bridge reads both operands and the destination from that cycle on sheet zero.
The arithmetic front reads the advice bits from the same cells as the list decoder.
-/

namespace BinaryJoltQed.Piop.Composition.Configured.LivePlan

open Interactive Integer Integer.Records Spec Protocol
open private covered_span positive_wide from BinaryJoltQed.Piop.Integer.Records.Proofs.Witness.Packing
open private shared_entry from BinaryJoltQed.Piop.Composition.Proofs.Honest.Advice
open private advice_cell from BinaryJoltQed.Piop.Composition.Proofs.Honest.Packed
open private word_columns from BinaryJoltQed.Piop.Composition.Configured.Proofs.Base.PackingRows
open private packed_source paired_width from BinaryJoltQed.Piop.Composition.Configured.Proofs.Base.Packing

variable {shape : Spec.Shape} {inst : Instance shape} (live : LivePlan inst) (w : Witness shape)

private theorem read_shared (rank cell : ℕ) (hr : rank < live.front.packing.placement.ranks)
    (hc : cell < 2 ^ live.front.packing.placement.wordLogStride) :
    let p := live.front.packing.placement
    p.packedBit w p.sharedSpans 0 rank cell =
      inst.readRecord w (.advice rank (if p.interleaved then cell / 2 + cell % 2 * 32 else cell)) := by
  intro p
  exact live.read_packed_entry w _ _ _ _ _ (covered_span hr hc)
    (shared_entry p shape.logT live.integer (inst.integerRanks.map Prod.fst)
      live.integer_dimensions.2.1 rank cell _ hr (word_columns live).1 ((word_columns live).2 cell hc))

private theorem read_upper (op : MOpcode) (index cell : ℕ)
    (active : index < live.front.packing.placement.counts op) (wide : op.width = 64)
    (mixed : live.front.packing.placement.mixed)
    (plain : live.front.packing.placement.interleaved = false) (hc : cell < 32) :
    let p := live.front.packing.placement
    p.packedBit w p.upperSpans p.sharedSpans.length (p.recordRanks op index).2 cell =
      inst.readRecord w (.advice (p.recordRanks op index).1 (32 + cell)) := by
  intro p
  have upper : p.upperSpans = Integer.Records.recordSpans p.wideCount (2 ^ 5) := by
    simp [RecordPlacement.upperSpans, show p.mixed = true from mixed,
      show p.interleaved = false from plain]
  have layout : live.integer.upper = some (p.wideCount, 5) := by
    rw [live.integer_dimensions.2.2.2, mixed, plain]
    rfl
  have words : (Spec.recordSpans (List.range live.integer.ranks)).length = p.sharedSpans.length := by
    simp only [Spec.recordSpans, live.integer_dimensions.2.1, shared_spans, List.length_map,
      List.length_range, p]
  have slot := ((upper_lookup p live.placement_admitted).choose_spec op index active wide).1
  have entry := congrArg (Option.map Prod.snd) (live.upper_entry op index active wide)
  rw [← List.getElem?_map, Option.map_some] at entry
  refine live.read_packed_entry w _ _ _ _ _ ?_ ?_
  · rw [upper]
    exact covered_span slot hc
  intro i span found
  rw [upper] at found
  obtain ⟨names, hit, read⟩ := upper_names _ p.wideCount 32 entry slot hc i span found
  refine ⟨names, ?_, read⟩
  rw [integerCells, List.append_assoc,
    List.getElem?_append_right (by simp only [List.length_map, words]; exact Nat.le_add_right _ _),
    List.length_map, words, Nat.add_sub_cancel_left, layout, live.half_width mixed]
  simp only [Option.toList_some, List.flatMap_cons, List.flatMap_nil, List.append_nil]
  rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hit).choose]
  exact hit

/-- On arbitrary sheets each in-range advice bit belongs to the named rank, even
when the upper half occupies a separate rectangle indexed only by wide records.
`crates/binary-jolt-arith/src/integer/advice.rs::AdviceLayout::word_cell`,
`crates/binary-jolt-arith/src/integer/advice.rs::AdviceLayout::upper_rank` -/
theorem decoded_advice_bit (op : MOpcode) (index : ℕ)
    (active : index < live.front.packing.placement.counts op) (bit : ℕ) (low : bit < op.width) :
    let p := live.front.packing.placement
    (p.advice w op index).getLsbD bit =
      inst.readRecord w (.advice (p.recordRanks op index).1 bit) := by
  intro p
  have rank := live.rank_bound (live.rank_entry active)
  have width : op.width = 64 ∨ op.width = 32 := by cases op <;> simp [MOpcode.width]
  have bound : bit < 64 := by omega
  rw [advice_cell p w op index bit low]
  by_cases inter : p.interleaved
  · have stride := (paired_width live inter).2
    rw [ite_eq_left inter, live.read_shared w _ _ rank (by rw [stride]; omega), ite_eq_left inter]
    congr 2
    omega
  rw [ite_eq_right inter]
  by_cases separate : p.mixed && decide (32 ≤ bit)
  · obtain ⟨mixed, top⟩ := Bool.and_eq_true_iff.mp separate
    have high := of_decide_eq_true top
    rw [ite_eq_left separate, live.read_upper w op index _ active (by omega)
      mixed (Bool.eq_false_iff.mpr inter) (by omega), Nat.add_sub_of_le high]
  · have fits : bit < 2 ^ p.wordLogStride := by
      by_cases top : 32 ≤ bit
      · have single : p.mixed = false := by simpa [top] using separate
        have nz : p.wideCount ≠ 0 := positive_wide live.placement_admitted op index active (by omega)
        simp [RecordPlacement.wordLogStride, nz, single, bound]
      · unfold RecordPlacement.wordLogStride
        split <;> omega
    rw [ite_eq_right separate, live.read_shared w _ _ rank fits, ite_eq_right inter]

/-- A live advice source masks unused cells even if the committed sheet sets them.
`crates/binary-jolt-verifier/src/bitz/front.rs::advice_claims` -/
theorem decoded_advice_source (op : MOpcode) (index : ℕ)
    (active : index < live.front.packing.placement.counts op) (bit : Fin (2 ^ Bridge.wordBits)) :
    MSource.read (live.front.stage.plan.recordsOf w op index) bit (.word .advice) =
      if bit.val < op.width then
        boolField (inst.readRecord w (.advice (live.front.packing.placement.recordRanks op index).1
          bit.val))
      else 0 := by
  by_cases low : bit.val < op.width
  · rw [ite_eq_left low, packed_source live w op index active,
      live.decoded_advice_bit w op index active _ low]
  · rw [ite_eq_right low]
    exact live.advice_high w op index (active.trans_eq (live.front.packing.live op)) bit
      (not_lt.mp low)

open Integer.Bridge Verifier.Transcript
open private MachineProofs.words MachineProofs.advice_iff MachineProofs.recordBit_eq from
  BinaryJoltQed.Piop.Integer.Bridge.Proofs.Bridge.Machine
open private MachineProofs.native_record_eq from
  BinaryJoltQed.Piop.Integer.Bridge.Proofs.CommittedFront

variable {bundle : OracleBundle} {read : bundle.Data → Witness shape} {view : BridgeView bundle}
  (matched : live.Matches read view) (data : bundle.Data)
  (hot : ChunksOneHot view.admitted.widths (fieldTable (view.trace data)))
  (pointers : view.pointer.OneHot view.live data)

include matched hot pointers

/-- The certificate checks the live and padding digits. The native chunks supply
the position digits on the same sheets.
`crates/binary-jolt-verifier/src/bitz/bridge/certificate.rs::PointerCertificate::new` -/
theorem decoded_digits : live.front.packing.placement.DigitsValid (read data) :=
  live.front.packing.placement.digits_valid read view matched.commitment data
    live.placement_admitted.2.2.2.2.2.2.1 pointers (selected_chunks view data hot).1

/-- Each list position gives a live bridge rank. Its certified cycle and tile
are the cycle and opcode of this occurrence, including when records repeat.
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::with_live_counts` -/
theorem decoded_placement (i : Fin (inst.decodeInteger (read data)).length) :
    let r := (inst.decodeInteger (read data)).get i
    let size := live.decoded_view_length (read data) matched
    let rank := Fin.castLE (size.le.trans view.live_le) i
    ∃ j index, j.val = r.cycle ∧ PointsTo view data rank j ∧
      view.registration.placement.recordAt rank = some (r.op, index) := by
  intro r size rank
  let p := live.front.packing.placement
  obtain ⟨index, cycle, active, placed, entry, time, _, pointer⟩ :=
    live.decoded_index (read data) (live.decoded_digits matched data hot pointers) i
  let j := Fin.cast (congrArg (2 ^ ·) matched.commitment.traceLength.symm) cycle
  refine ⟨j, index, time, ?_, ?_⟩
  · obtain ⟨positions, selected⟩ := selected_chunks view data hot
    have reads := p.checked_reads read view matched.commitment data
      live.placement_admitted.2.2.2.2.2.2.1 pointers positions selected
    have cast : Fin.ofNat (2 ^ view.logRecords) (p.recordRanks r.op index).1 = rank := by
      rw [placed]
      exact Fin.ext (Nat.mod_eq_of_lt rank.isLt)
    intro k
    have indicator := (reads.2.2.2 r.op index active).2 k
    rw [cast, pointer] at indicator
    refine indicator.trans ?_
    change boolField (decide (j.val = k.val)) = _
    simp only [boolField, decide_eq_true_eq, Fin.ext_iff, eq_comm (a := j.val)]
  · unfold Bridge.RecordPlacement.recordAt
    rw [view.registration.placement.admitted.2.2.2, matched.commitment.counts]
    exact entry

/-- The pointer product at any cycle point is the weight of the decoded cycle.
`crates/binary-jolt-verifier/src/bitz/bridge/certificate.rs::PointerCertificate` -/
theorem decoded_selected (cert : PointerCertificateView view)
    (i : Fin (inst.decodeInteger (read data)).length) :
    let r := (inst.decodeInteger (read data)).get i
    let size := live.decoded_view_length (read data) matched
    let rank := Fin.castLE (size.le.trans view.live_le) i
    ∃ j, j.val = r.cycle ∧ PointsTo view data rank j ∧
      ∀ point, digitProduct cert data point rank = cubeWeight point j := by
  intro r size rank
  obtain ⟨j, _, time, points, _⟩ := live.decoded_placement matched data hot pointers i
  obtain ⟨k, target, _, weight⟩ := CycleResiduals.selected view cert data pointers rank
  have same : j = k := by
    by_contra ne
    have eq := (points j).symm.trans (target j)
    simp [ne] at eq
  subst k
  exact ⟨j, time, points, weight (i.isLt.trans_eq size)⟩

/-- Membership excludes a store at the selected cycle, so the unmasked destination
and both operands agree with the virtual record on sheet zero.
`crates/binary-jolt-verifier/src/bitz/bridge/reads.rs::SourceId::reads`,
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::SourceId::affine` -/
theorem decoded_operands (member : MembershipHolds view data)
    (i : Fin (inst.decodeInteger (read data)).length) :
    let r := (inst.decodeInteger (read data)).get i
    let size := live.decoded_view_length (read data) matched
    let rank := Fin.castLE (size.le.trans view.live_le) i
    ∃ within : r.cycle < 2 ^ shape.logT,
      let record := r.committed.virtualize (read data ⟨0, Nat.two_pow_pos _⟩)
        inst.admitted.widths (publicRows inst) within
      view.recordWord .rs1 data rank = record.rs1 ∧
      view.recordWord .rs2 data rank = record.rs2 ∧
      view.recordWord .rdOut data rank = record.rd := by
  intro r size rank
  obtain ⟨j, _, time, points, _⟩ := live.decoded_placement matched data hot pointers i
  have within : r.cycle < 2 ^ shape.logT := by
    rw [← time, ← (show view.logT = shape.logT from matched.commitment.traceLength)]
    exact j.isLt
  have advice := (member rank (i.isLt.trans_eq size)).1
  rw [BridgeView.virtualSource, MachineProofs.recordBit_eq points, view.registration.advice_eq]
    at advice
  have fetched := MachineProofs.advice_iff (selected_chunks view data hot).2 j
  obtain ⟨left, right, result⟩ := MachineProofs.words points (fetched.2 (fetched.1.mp advice))
  have same := MachineProofs.native_record_eq matched.commitment.traceLength
    matched.commitment.widths (matched.commitment.trace data) matched.commitment.publicRows
    j ⟨r.cycle, within⟩ time r.fields.advice
  exact ⟨within, left.trans (congrArg MRecord.rs1 same), right.trans (congrArg MRecord.rs2 same),
    result.trans (congrArg MRecord.rd same)⟩

end BinaryJoltQed.Piop.Composition.Configured.LivePlan
