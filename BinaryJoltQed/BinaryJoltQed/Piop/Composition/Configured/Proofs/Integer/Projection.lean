import BinaryJoltQed.Piop.Composition.Configured.Proofs.Base.Packing
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Sparse
import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Arithmetic

/-!
# Physical advice on arbitrary committed sheets

The joint reduction and the exponent argument read the same live advice bits.
The reserved capacities and the selected placement jointly determine the storage mode.
The live tiles determine which records contribute and where their separate upper halves start.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Configured.LivePlan

open Interactive Hosted Integer Integer.Records Integer.Bridge Verifier.Transcript
open private packed_source from BinaryJoltQed.Piop.Composition.Configured.Proofs.Base.Packing
open private counts_eq from BinaryJoltQed.Piop.Composition.Configured.Proofs.Base.PackingRows
open private adviceSupport adviceEvaluation from BinaryJoltQed.Piop.Integer.Proofs.Physical
open private rank_lookup placed_index place_records tileRecords records_length from
  BinaryJoltQed.Piop.Integer.Records.Proofs.Bridge
open private cell_value from BinaryJoltQed.Piop.Composition.Proofs.Honest.PhysicalCell

variable {shape : Spec.Shape} {inst : Spec.Instance shape} (live : LivePlan inst)
  {bundle : OracleBundle} {view : BridgeView bundle} {read : bundle.Data → Witness shape}
  (matched : live.Matches read view) (data : bundle.Data)

/-- The decoded word vanishes above the opcode width even if the unused cells are set.
`crates/binary-jolt-arith/src/integer.rs::Width::truncate` -/
theorem advice_high (w : Witness shape) (op : MOpcode) (i : ℕ)
    (active : i < live.front.stage.plan.layout.counts op)
    (bit : Fin (2 ^ wordBits)) (high : op.width ≤ bit.val) :
    MSource.read (live.front.stage.plan.recordsOf w op i) bit (.word .advice) = 0 := by
  rw [← counts_eq live] at active
  rw [packed_source live w op i active]
  unfold Records.RecordPlacement.advice
  rw [Protocol.getLsbD_boolWord _ ⟨bit.val, bit.isLt⟩]
  simp [high, boolField]

private def mask (claim : MEndpoint) : MEndpoint :=
  { claim with weight := fun i bit =>
      if bit.val < claim.opcode.width then claim.weight i bit else 0 }

private theorem masked_claim {layout : ConfiguredLayout} (p : MPlacement layout)
    {admitted : Verifier.Admitted} (table : Reduce.Cycles.TableView admitted bundle)
    (claim : MEndpoint) :
    p.adviceClaim table claim = p.adviceClaim table (mask claim) := by
  simp only [MPlacement.adviceClaim, mask, Reduce.Cycles.TensorClaim.mk.injEq, and_true]
  funext cycle column
  refine Finset.sum_congr rfl fun rank _ => Finset.sum_congr rfl fun bit _ => ?_
  by_cases low : bit.val < claim.opcode.width
  · simp only [low, ↓reduceIte, MEndpoint.onTiles]
  · simp only [low, ↓reduceIte]

include matched in
/-- Every advice functional evaluates to the logical sum on the projected records.
The physical mask and the truncated word agree even for arbitrary weights.
`crates/binary-jolt-verifier/src/bitz/front.rs::advice_claims` -/
theorem advice_projection (claim : MEndpoint) (source : claim.source = .word .advice) :
    tensorAt (committedTable view) data (live.physical.adviceClaim (committedTable view) claim) =
      claim.evaluate live.front.stage.plan (live.front.stage.plan.recordsOf (read data)) := by
  rw [masked_claim, adviceEvaluation (live.reads_advice matched data) (mask claim)
    ⟨source, fun _ bit used => by
      by_contra high
      exact used (ite_eq_right high)⟩]
  simp only [MEndpoint.evaluate, mask, source]
  refine Finset.sum_congr rfl fun i hi => Finset.sum_congr rfl fun bit _ => ?_
  by_cases low : bit.val < claim.opcode.width
  · rw [ite_eq_left low]
  · rw [live.advice_high _ _ _ (Finset.mem_range.mp hi) bit (not_lt.mp low), mul_zero, mul_zero]

include matched in
/-- The advice branch of the sparse host reads the same logical column at every weight.
`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs::word` -/
theorem advice_column (op : MOpcode) (weight : PhysicalSparse.Weights) :
    (PhysicalSparse.columns view live.physical data).read op (.word .advice) weight =
      MEndpoint.evaluate ⟨op, .word .advice, weight, 0⟩ live.front.stage.plan
        (live.front.stage.plan.recordsOf (read data)) :=
  live.advice_projection matched data ⟨op, .word .advice, weight, 0⟩ rfl

include matched in
/-- The opening discharges exactly the advice part of the registered endpoints.
The native part still requires the bridge.
`crates/binary-jolt-verifier/src/bitz/front.rs::advice_claims` -/
theorem advice_tensors_iff (split : live.front.stage.Split)
    (sparse : SparseShape) (draws : Fin sparse.drawCount → F128)
    (batch : SparseBatch live.front.stage.extended) {nativeShape : NativeShape}
    (output : HostOutput nativeShape batch.shapes) :
    let stage := live.front.stage
    let endpoints := stage.endpoints (nativeShape := nativeShape) split sparse draws batch output
    Reduce.Ports.PortClaimsHold (committedTable view) data
      (endpoints.advice.map (live.physical.adviceClaim (committedTable view))) ↔
      ∀ claim ∈ endpoints.advice,
        claim.value = claim.evaluate stage.plan (stage.plan.recordsOf (read data)) := by
  intro stage endpoints
  rw [Reduce.Ports.PortClaimsHold, List.forall_mem_map]
  refine forall_congr' fun claim => forall_congr' fun mem => ?_
  have support := adviceSupport stage split sparse draws batch (nativeShape := nativeShape)
    output claim mem
  change tensorAt (committedTable view) data
    (live.physical.adviceClaim (committedTable view) claim) = claim.value ↔ _
  rw [live.advice_projection matched data claim support.1, eq_comm]

private def row (shape : Spec.Shape) :
    Fin (2 ^ shape.placement.logSheets) × Fin (2 ^ shape.logT) ≃
      Fin (2 ^ (shape.logT + shape.placement.logSheets)) :=
  finProdFinEquiv.trans (finCongr (by rw [pow_add, mul_comm]))

/-- The exponent argument decodes records after splitting each row into sheet and cycle.
`crates/binary-jolt-verifier/src/verifier/commitments.rs::commitment_geometry` -/
def adviceSources : LeafSources where
  layout := live.front.stage.plan.layout
  admitted := live.front.stage.plan.admitted
  bounded := live.front.stage.plan.bounded
  logRows := shape.logT + shape.placement.logSheets
  records bits := live.front.stage.plan.recordsOf fun sheet cycle => bits (row shape (sheet, cycle))

/-- The exponent table includes every committed sheet, in sheet-major order. -/
def adviceData (w : Witness shape) : live.adviceSources.bundle.Data :=
  fun r => w ((row shape).symm r).1 ((row shape).symm r).2

private theorem records_eq (w : Witness shape) :
    live.adviceSources.records (live.adviceData w) = live.front.stage.plan.recordsOf w := by
  simp only [adviceData, adviceSources, Equiv.symm_apply_apply]

/-- Flattening the sheets preserves the logical vector, including the public padding. -/
theorem advice_bits (w : Witness shape) :
    live.adviceSources.bitsOf (live.adviceData w) = live.front.stage.plan.witnessBits w := by
  rw [LeafSources.bitsOf, live.records_eq]
  rfl

private def address (shape : Spec.Shape) (addr : Option (ℕ × ℕ)) :
    ConfiguredCell (shape.logT + shape.placement.logSheets) :=
  let (cycle, column) := addr.getD (0, 0)
  (row shape (Fin.ofNat _ (column / 256), Fin.ofNat _ cycle), Fin.ofNat 256 column)

/-- Place the live tiles in the exponent table using the actual shared and upper spans.
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::upper_span` -/
def advicePlacement (matched : live.Matches read view) : AdvicePlacement live.adviceSources where
  logRecords := view.logRecords
  tiles := canonicalTiles live.front.packing.placement.counts
  admitted := by
    have valid := view.registration.placement.admitted
    rw [matched.commitment.counts] at valid
    change TilesAdmitted live.front.stage.plan.layout.counts _ _
    rw [← counts_eq live]
    exact ⟨valid.1, valid.2.1, valid.2.2.1, rfl⟩
  allowInterleaving := live.physical.allowInWord
  capacities := live.physical.capacities
  reserved := by
    intro tile mem
    have active := (LayoutProof.tile_mem live.front.packing.placement.counts tile.opcode
      tile.localStart).mp
      ⟨tile, mem, 0, Nat.two_pow_pos _, rfl, Nat.add_zero _⟩
    exact (Nat.zero_le _ |>.trans_lt active |>.trans_le
      (live.placement_admitted.2.2.2.2.2.2.1.1 tile.opcode)).ne'
  wordCell rank bit := address shape (packedCell live.physical.advice live.front.stage.plan.logT rank bit)
  upperCell slot bit := address shape (packedCell live.physical.upper live.front.stage.plan.logT slot bit)

private theorem width_eq (capacity : MOpcode → ℕ) :
    (if MOpcode.all.any (fun op => op.width == 32 && capacity op != 0) then 32 else 64) =
    (if ((MOpcode.all.filter fun op => op.width == 64).map capacity).sum =
      (MOpcode.all.map capacity).sum then 64 else 32) := by
  simp [MOpcode.all, MOpcode.width, List.filter]
  split_ifs <;> omega

private theorem mode_eq (matched : live.Matches read view) :
    (live.advicePlacement matched).inWord = live.physical.inWord := by
  have width : (live.advicePlacement matched).sharedWidth = live.physical.sharedWidth :=
    width_eq live.physical.capacities
  simp only [AdvicePlacement.inWord, width, MPlacement.inWord]
  apply Bool.eq_iff_iff.mpr
  by_cases narrow : live.physical.sharedWidth = 32
  · have same : (MOpcode.all.filter fun op => live.physical.sharedWidth < op.width) =
        MOpcode.all.filter fun op => op.width == 64 := by
      rw [narrow]
      decide
    rw [same]
    simp [advicePlacement, narrow, MPlacement.reservedWide, MPlacement.reservedRanks,
      Nat.pos_iff_ne_zero, and_assoc]
  · have wide : live.physical.sharedWidth = 64 := by
      unfold MPlacement.sharedWidth at narrow ⊢
      split at narrow <;> simp_all only [↓reduceIte, not_true_eq_false]
    simp [wide, MOpcode.all, MOpcode.width, List.filter]

private theorem prefix_count {α : Type} (xs : List α) (keep : α → Bool) (n : ℕ) :
    ((List.range n).filter fun i => xs[i]?.any keep).length =
      ((xs.take n).filter keep).length := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [List.range_succ, List.take_add_one, List.filter_append, List.filter_append,
      List.length_append, List.length_append, ih]
    cases hit : xs[n]? with
    | none => simp [hit]
    | some x => cases test : keep x <;> simp [hit, test]

private theorem upper_count (tiles : List SharedTile) (start rank width : ℕ) :
    ((Records.placeTiles start tiles).map fun tile => if width < tile.opcode.width then
      min (rank - tile.offset) (2 ^ tile.logSize) else 0).sum =
    (((tiles.flatMap tileRecords).take (rank - start)).filter fun entry =>
      decide (width < entry.1.width)).length := by
  induction tiles generalizing start with
  | nil => simp [Records.placeTiles]
  | cons t ts ih =>
    rw [Records.placeTiles, List.map_cons, List.sum_cons, ih, List.flatMap_cons, List.take_append,
      List.filter_append, List.length_append]
    by_cases wide : width < t.opcode.width <;>
      simp [tileRecords, ← List.map_take, List.filter_map, Function.comp_def, wide, Nat.sub_sub]

/-- Both Lean definitions count wide records before the given rank, including those
in a partial tile. For a live wide record in separate storage, Rust uses this count as
the upper slot. Interleaved storage uses the global rank. Ranks outside wide tiles have
no upper slot.
`crates/binary-jolt-arith/src/integer/advice.rs::AdviceLayout::upper_rank` -/
theorem advice_upper_slot (matched : live.Matches read view) (rank : ℕ) :
    (live.advicePlacement matched).upperSlot rank = live.physical.upperSlot rank := by
  have width : (live.advicePlacement matched).sharedWidth = live.physical.sharedWidth :=
    width_eq live.physical.capacities
  rw [AdvicePlacement.upperSlot, width, MPlacement.upperSlot]
  simp only [live.rank_record_eq, rank_lookup, prefix_count]
  change ((canonicalTiles live.front.packing.placement.counts).map _).sum = _
  unfold canonicalTiles
  rw [place_records, upper_count, Nat.sub_zero]

/-- Both coordinate systems select the same cell, including on a separate upper span.
`crates/binary-jolt-arith/src/integer/advice.rs::AdviceLayout::word_cell` -/
private theorem bit_cell (matched : live.Matches read view) (rank bit : ℕ) :
    (live.advicePlacement matched).bitCell rank bit =
      address shape (live.physical.adviceCell rank bit) := by
  have width : (live.advicePlacement matched).sharedWidth = live.physical.sharedWidth :=
    width_eq live.physical.capacities
  simp only [AdvicePlacement.bitCell, MPlacement.adviceCell, width, live.mode_eq matched,
    live.advice_upper_slot matched]
  split_ifs <;> rfl

/-- On arbitrary sheets every live tile projects its in-range bits. No pointer
validity or padding assumption is needed for advice.
`crates/binary-jolt-verifier/src/bitz/front.rs::advice_claims` -/
theorem projects_advice (matched : live.Matches read view) (data : bundle.Data) :
    (live.advicePlacement matched).ProjectsAdvice (live.adviceData (read data)) := by
  intro tile mem i hi bit low
  let p := live.front.packing.placement
  have found : ((canonicalTiles p.counts).flatMap tileRecords)[tile.offset + i]? =
      some (tile.opcode, tile.localStart + i) :=
    (placed_index _ 0 tile mem i hi).2
  have active : tile.offset + i < MPlacement.ranks live.front.stage.plan := by
    rw [MPlacement.ranks, ← counts_eq live, ← records_length]
    exact (List.getElem?_eq_some_iff.mp found).choose
  have lookup : live.front.stage.plan.rankRecord (tile.offset + i) =
      some (tile.opcode, tile.localStart + i) := by
    rw [live.rank_record_eq, rank_lookup]
    exact found
  have bound : tile.opcode.width ≤ 2 ^ wordBits := by
    cases tile.opcode <;> simp [MOpcode.width, wordBits]
  obtain ⟨⟨cycle, column, located⟩, value⟩ := live.reads_advice matched data _ active _ _
    lookup ⟨bit, low.trans_le bound⟩ low
  rw [located, cell_value] at value
  have physical := (congrArg boolField (matched.cells data cycle column)).symm.trans value
  dsimp only
  rw [live.records_eq, live.bit_cell matched, located]
  simp only [address, Option.getD_some, adviceData, Equiv.symm_apply_apply]
  exact (SparseProof.bits_eq _ _).mp (by
    change _ + boolField (cell (shape := shape) (read data) cycle column) = _
    rw [physical]
    exact CharTwo.add_self_eq_zero _)

/-- Each unit-weight physical evaluation gives the corresponding logical bit of the front.
`crates/binary-jolt-verifier/src/bitz/front.rs::advice_claims` -/
theorem advice_entry (matched : live.Matches read view) (data : bundle.Data)
    (i : Fin (2 ^ live.front.stage.plan.layout.logBits)) :
    (live.advicePlacement matched).logicalEntry (live.adviceData (read data)) i =
      Integer.bitValue (live.front.stage.plan.witnessBits (read data) i) := by
  rw [← live.advice_bits]
  exact projected_entry _ _ _ (live.projects_advice matched data) i

/-- The physical leaf claims check the logical split with the very same auxiliary payload.
`crates/binary-jolt-verifier/src/bitz/front.rs::advice_claims` -/
theorem advice_claims (matched : live.Matches read view) (data : bundle.Data)
    (schedule : ExponentSchedule live.adviceSources.system.logBits)
    (claims : ExponentClaims live.adviceSources schedule) (payload : schedule.AuxiliaryPayload) :
    (live.advicePlacement matched).ClaimsHold claims (live.adviceData (read data)) payload ↔
      claims.Holds (live.adviceData (read data)) payload :=
  adviceClaims_iff _ _ _ _ _ _ (live.projects_advice matched data)

/-- For a positive admitted modulus the physical query tests the front's logical vector.
`crates/binary-jolt-verifier/src/bitz/exponent/batch.rs::Batch::combine_opened` -/
theorem advice_query (matched : live.Matches read view) (data : bundle.Data)
    (schedule : ExponentSchedule live.adviceSources.system.logBits)
    (query : BitQuery live.adviceSources.system)
    (positive : 0 < query.prime) (fits : schedule.AdmitsModulus query.prime) :
    (query, live.adviceData (read data)) ∈ (live.advicePlacement matched).queryLanguage schedule ↔
      (query, live.front.stage.plan.witnessBits (read data)) ∈
        bitQueryLanguage live.adviceSources.system := by
  rw [← live.advice_bits]
  exact adviceQuery_iff _ _ _ _ _ (live.projects_advice matched data) positive fits

include matched in
-- keep: (c) Bit 63 of a wide word uses the last bit of its compact upper slot.
example (rank i : ℕ) (active : rank < MPlacement.ranks live.front.stage.plan)
    (found : live.front.stage.plan.rankRecord rank = some (.inl .div, i))
    (plain : live.physical.inWord = false) (width : live.physical.sharedWidth = 32) :
    cellAt (committedTable view) data
      (packedCell live.physical.upper live.front.stage.plan.logT (live.physical.upperSlot rank) 31) =
    MSource.read (live.front.stage.plan.recordsOf (read data) (.inl .div) i) 63 (.word .advice) := by
  have hit := (live.reads_advice matched data rank active _ _ found 63 (by decide)).2
  simpa [MPlacement.adviceCell, plain, width, wordBits] using hit

-- keep: (c) Setting an unused odd cell to one cannot change a narrow tensor.
example {s : LeafSources} (a : AdvicePlacement s) (claim : OriginalClaim s)
    (source : claim.piece.source = .word .advice)
    (narrow : a.readsEvenCells claim.piece.opcode) (rank j : ℕ)
    (unused : ∀ t ∈ a.tiles, t.opcode = claim.piece.opcode →
      ∀ i < 2 ^ t.logSize, ∀ b < claim.piece.opcode.width,
        a.wordCell (t.offset + i) (2 * b) ≠ a.wordCell rank (2 * j + 1)) :
    let odd := a.wordCell rank (2 * j + 1)
    a.tensorValue claim (fun r c => decide ((r, c) = odd)) =
      a.tensorValue claim (fun _ _ => false) := by
  intro odd
  refine narrowAdvice_ignores_oddCells s a claim (fun r c => decide ((r, c) = odd))
    (fun _ _ => false) source narrow ?_
  intro t mem op i hi b hb
  exact decide_eq_false (unused t mem op i hi b hb)

include matched in
-- keep: (c) The mask drops both high bits and weights on the padded record suffix.
example (w : PhysicalSparse.Weights)
    (off : ∀ i < live.front.stage.plan.layout.counts (.inr .divw),
      ∀ b : Fin (2 ^ wordBits), b.val < 32 → w i b = 0) :
    (PhysicalSparse.columns view live.physical data).read (.inr .divw) (.word .advice) w = 0 := by
  rw [live.advice_column matched data]
  refine Finset.sum_eq_zero fun i hi => Finset.sum_eq_zero fun b _ => ?_
  by_cases low : b.val < 32
  · exact mul_eq_zero_of_left (off i (Finset.mem_range.mp hi) b low) _
  · exact mul_eq_zero_of_right _ (live.advice_high _ (.inr .divw) i (Finset.mem_range.mp hi)
      b (not_lt.mp low))

include matched in
-- keep: (c) A reserved DIV class contributes zero when it has no live records.
example (w : PhysicalSparse.Weights) (empty : live.front.stage.plan.layout.counts (.inl .div) = 0) :
    (PhysicalSparse.columns view live.physical data).read (.inl .div) (.word .advice) w = 0 := by
  rw [live.advice_column matched data]
  simp [MEndpoint.evaluate, empty]

end BinaryJoltQed.Piop.Composition.Configured.LivePlan
