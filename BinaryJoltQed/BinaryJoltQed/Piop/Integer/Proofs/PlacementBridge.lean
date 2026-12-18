import BinaryJoltQed.Piop.Integer.Proofs.Placement
import BinaryJoltQed.Piop.Integer.Proofs.PlacementTiles
import BinaryJoltQed.Piop.Integer.Records.Proofs.Committed
import BinaryJoltQed.Piop.Integer.Records.Proofs.Witness.Packing
import BinaryJoltQed.Piop.Integer.Records.Proofs.Witness.Ranks

/-!
# The bridge on the honest M rectangles

The geometry recovers each class up to permutation. The writer takes that decoded order
and assigns a concrete global rank to each local index before it writes any digits.

## Main definitions

`ConfiguredLayout.Packing.placement` supplies the selected rectangles and the header counts.

## Main results

* `honestPlacement_packedBridge` realizes the sparse and bridge reads on one packed witness.
-/

namespace BinaryJoltQed.Piop.Integer

open Interactive Records
open Protocol.Layout (usedColumns)
open private rank_record rank_none record_rank opcode_mem from
  BinaryJoltQed.Piop.Integer.Records.Proofs.Bridge
open private HonestPlacement.selected HonestPlacement.recordFacts from
  BinaryJoltQed.Piop.Integer.Proofs.Placement

namespace HonestPlacement

variable {plan : ConfiguredLayout} (execution : HonestPlacement plan) (packing : plan.Packing)

/-- Every opcode count is read from the configured header. -/
private theorem counts_eq : packing.placement.counts = plan.layout.counts :=
  funext fun op => packing.live op

/-- The auxiliary commitment leaves the entire record witness available. -/
private theorem witness_available (p : RecordPlacement) (aux : Option AuxiliaryGeometry)
    (witness : p.Witness) : ∃ data, witnessOf p aux data = witness := by
  cases aux with
  | none => exact ⟨witness, rfl⟩
  | some _ => exact ⟨(witness, fun _ => false), rfl⟩

/-- Packing preserves the one-hot position chunks used by the sparse decoder. -/
private theorem position {witness : packing.placement.Witness}
    (preserved : packing.placement.Preserves witness execution.table execution.witness) :
    Protocol.PositionSelected (Protocol.boolTable (packing.placement.native witness)) := by
  have agree : Constraints.Run.NativeAgree plan.widths (packing.placement.native witness)
      execution.table := preserved.1
  unfold Protocol.PositionSelected
  erw [(agree.reads (ZMod 2)).posEq]
  apply Protocol.positionSelected_of_oneHot execution.table
  intro cycle digit
  obtain ⟨state, before⟩ := Run.run_prefix _ _ _ _ execution.runs cycle.isLt.le
  obtain ⟨_, _, _, _, _, _, _, _, _, stored, _⟩ := execution.encoding.cycles cycle state before
  rw [stored]
  apply (Run.encodes_committedRow_pos _ _ _).oneHot (Protocol.Layout.posChunkStart digit, 3)
  fin_cases digit <;> simp [Protocol.Layout.posChunks]

/-- The original class-local advice fits the allocated word, including on W operations. -/
private theorem advice_fits (op : MOpcode) (index : ℕ)
    (record : Constraints.Run.CommittedMRecord)
    (found : (plan.decoded execution.witness op)[index]? = some record) :
    (record.advice.setWidth 64).toNat < 2 ^ op.width := by
  have same := of_decide_eq_true (List.mem_filter.mp (List.mem_of_getElem? found)).2
  have width : Constraints.Run.MOp.width record.op = op.width := by
    rw [same]
    cases op <;> rfl
  rw [BitVec.toNat_setWidth, ← width]
  exact lt_of_le_of_lt (Nat.mod_le _ _) record.advice.isLt

/-- A trace equality across the two spellings of the exponent preserves every native read. -/
private theorem native_reads {witness : packing.placement.Witness}
    (preserved : packing.placement.Preserves witness execution.table execution.witness)
    (logT : ℕ) (trace : Fin (2 ^ logT) → Fin 256 → Bool)
    (lengthEq : logT = plan.logT) (same : HEq trace (packing.placement.native witness)) :
    ∀ cycle (column : Fin 256), column.val < usedColumns plan.widths →
      trace cycle column = plan.native execution.witness (Fin.ofNat _ cycle.val) column := by
  subst logT
  intro cycle column used
  rw [eq_of_heq same, preserved.1 cycle column used,
    show Fin.ofNat (2 ^ plan.logT) cycle.val = cycle from Fin.ext (Nat.mod_eq_of_lt cycle.isLt)]
  exact ((honestPlacement_projects plan execution).2.2.1.native cycle column
    (used.trans_le execution.nativeColumns)).symm

-- CHECK: crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::SourceId::affine uses the
-- increment on the ADVICE row identified by `recordFacts` and `advice_read`.
/-- On live records, the native reads and the committed advice give the same logical word.
The ADVICE selector allows the unmasked destination read used by the bridge. -/
private theorem live_record {witness : packing.placement.Witness}
    (preserved : packing.placement.Preserves witness execution.table execution.witness)
    (op : MOpcode) (i : ℕ) (hi : i < plan.layout.counts op)
    (record : Constraints.Run.CommittedMRecord)
    (found : (plan.decoded execution.witness op)[i]? = some record)
    (cycle : (packing.placement.pointer witness op i).val = record.cycle)
    (word : packing.placement.advice witness op i = record.advice.setWidth 64) :
    packing.placement.liveRecord witness op i = plan.recordsOf execution.witness op i := by
  let p := packing.placement
  let t := p.pointer witness op i
  have native := execution.native_reads packing preserved _ _ rfl HEq.rfl
  have selected : Protocol.BytecodeRowSelected plan.widths (Protocol.boolTable (p.native witness)) :=
    HonestPlacement.selected execution (ZMod 2) _ _ _ rfl rfl native
  have agree : Constraints.Run.NativeAgree plan.widths (p.native witness)
      (plan.native execution.witness) := by
    intro j c used
    have same := native j c used
    rwa [show Fin.ofNat (2 ^ plan.logT) j.val = j from Fin.ext (Nat.mod_eq_of_lt j.isLt)] at same
  obtain ⟨rank, atRank, _⟩ := (honestPlacement_projects plan execution).2.2.2.2.1 op i hi
  obtain ⟨other, index, original, _, _, slot, _, _, member, _, _, decoded, _⟩ :=
    (honestPlacement_projects plan execution).2.2.2.2.2 rank rank.isLt
  rw [atRank] at slot
  obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj slot)
  rw [decoded] at found
  obtain rfl := Option.some.inj found
  have advice : (p.row witness t).variant = some .ADVICE := by
    change (Constraints.Run.laneRow plan.configuration (p.native witness) plan.widths plan.pub t).variant = _
    rw [agree.row plan.pub plan.configuration]
    exact (HonestPlacement.recordFacts execution original member t cycle.symm).2.1
  have rd := (advice_read p witness _ execution.valid.encoded selected t advice).2
  have bound : original.committed.cycle < 2 ^ plan.logT := cycle ▸ t.isLt
  have time : (⟨_, bound⟩ : Fin (2 ^ plan.logT)) = t := Fin.ext cycle.symm
  simp only [ConfiguredLayout.recordsOf, decoded, dite_eq_left bound]
  unfold RecordPlacement.liveRecord classRecord Constraints.Run.CommittedMRecord.virtualize
  dsimp only
  have parts : Protocol.laneParts (packing.placement.native witness) packing.placement.widths =
      Protocol.laneParts (plan.native execution.witness) plan.widths := agree.parts
  have base : Protocol.laneBase (packing.placement.native witness) packing.placement.widths
      packing.placement.publicRows =
      Protocol.laneBase (plan.native execution.witness) plan.widths plan.pub :=
    (agree.words plan.pub []).1
  have pos := Protocol.laneParts_pos_lt (plan.native execution.witness) plan.widths t
  have position : Fin.ofNat 64 (Protocol.laneParts (plan.native execution.witness)
      plan.widths t).pos.toNat = ⟨_, pos⟩ := Fin.ext (Nat.mod_eq_of_lt pos)
  rw [time, word, parts, base]
  dsimp only [p, t] at rd position
  rw [rd, base, position]

-- CHECK: crates/binary-jolt-arith/src/integer/rv64m.rs::MOpcode::dummy supplies every
-- padding record. `live_record` gives equality on the remaining indices.
/-- Live equality suffices for the whole vector because every other local index is public. -/
private theorem vector_eq {witness : packing.placement.Witness}
    (same : ∀ op i, i < plan.layout.counts op →
      packing.placement.liveRecord witness op i = plan.recordsOf execution.witness op i) :
    packing.placement.logicalVector plan.layout witness = plan.witnessBits execution.witness := by
  have equal : recordAt plan.layout.counts (packing.placement.liveRecord witness) =
      recordAt plan.layout.counts (plan.recordsOf execution.witness) := by
    funext op i
    unfold recordAt
    split
    · exact same op i ‹_›
    · rfl
  unfold RecordPlacement.logicalVector ConfiguredLayout.witnessBits ConfiguredLayout.bitsOf
    MLayout.logicalVector
  have slots (slot bit : ℕ) : plan.layout.slotBit (packing.placement.liveRecord witness) slot bit =
      plan.layout.slotBit (plan.recordsOf execution.witness) slot bit := by
    unfold MLayout.slotBit
    split
    · rfl
    · rw [equal]
  funext position
  apply Bool.eq_iff_iff.mpr
  simp only [decide_eq_true_eq, slots]

/-- A lookup of a live rank in either enumeration gives the same class and index. -/
private theorem rank_eq (bound : ∀ op, plan.layout.counts op < 2 ^ 32) (rank : ℕ) :
    packing.placement.atRank rank = plan.rankRecord rank := by
  unfold RecordPlacement.atRank ConfiguredLayout.rankRecord
  rw [counts_eq, canonicalTiles_eq_recordTiles _ bound]

end HonestPlacement

open HonestPlacement

-- CHECK: crates/binary-jolt-prover/src/bitz/placement.rs::write_blocks writes the live tiles
-- in class order. `packed_witness` writes their cycle and advice bits, and `committed_bridge`
-- identifies the two reads of each cell for every payload.
/-- The bridge on the actual packed sheets reads every retained record at its assigned rank.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
theorem honestPlacement_packedBridge : HonestPlacementPackedBridge := by
  intro plan execution packing p admitted aux program read
  have counts : p.counts = plan.layout.counts := counts_eq packing
  have reserved : 0 < p.ranks := by
    have pos := plan.admitted.reserved
    rw [← plan.reservation] at pos
    simp only [RecordPlacement.ranks]
    split
    · exact Nat.two_pow_pos _
    · exact pos
  obtain ⟨view, prepared, same, digits⟩ :=
    RecordPlacement.committed_bridge p read admitted program reserved
  have census := same.counts.trans counts
  have tiles := view.registration.placement.admitted
  rw [census] at tiles
  have order := tiles.2.2.2.trans (canonicalTiles_eq_recordTiles _ tiles.1)
  have fits := view.registration.placement.live_le
  rw [same.counts, same.ranks] at fits
  let records := fun op (i : ℕ) => (plan.decoded execution.witness op)[i]?
  let cycles := fun op i => Fin.ofNat (2 ^ plan.logT)
    (((records op i).map Constraints.Run.CommittedMRecord.cycle).getD 0)
  let words := fun op i => ((records op i).map fun r => r.advice.setWidth 64).getD 0
  have words_fit (op : MOpcode) (i : ℕ) (_hi : i < p.counts op) :
      (words op i).toNat < 2 ^ op.width := by
    unfold words
    cases found : records op i with
    | none => simp
    | some r => exact execution.advice_fits op i r found
  obtain ⟨w, preserved, reads, unused⟩ :=
    packed_witness p admitted execution.table execution.witness cycles words words_fit
      p.atRank fits (rank_record p) (rank_none p) (upper_lookup p admitted)
  have recovered (op : MOpcode) (i : ℕ) (hi : i < plan.layout.counts op) :
      ∃ record, (plan.decoded execution.witness op)[i]? = some record ∧
        (p.pointer w op i).val = record.cycle ∧ p.advice w op i = record.advice.setWidth 64 := by
    obtain ⟨rank, found, _⟩ := (honestPlacement_projects plan execution).2.2.2.2.1 op i hi
    obtain ⟨other, j, record, _, inTrace, atRank, _, _, _, _, _, decoded, _⟩ :=
      (honestPlacement_projects plan execution).2.2.2.2.2 rank rank.isLt
    rw [found] at atRank
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj atRank)
    obtain ⟨pointer, advice, _⟩ := reads _ _ (counts.symm ▸ hi)
    refine ⟨_, decoded, ?_, ?_⟩
    · rw [pointer]
      simp only [cycles, records, decoded, Option.map_some, Option.getD_some, Fin.ofNat,
        Nat.mod_eq_of_lt inTrace]
    · simpa only [words, records, decoded, Option.map_some, Option.getD_some] using advice
  have vector := execution.vector_eq packing (witness := w) (by
    intro op i hi
    obtain ⟨record, found, cycle, word⟩ := recovered op i hi
    exact execution.live_record packing preserved op i hi record found cycle word)
  refine ⟨view, w, prepared, same, preserved,
    ⟨execution.position packing preserved, fun op i hi => ⟨_, (reads op i hi).2.2⟩, unused⟩,
    vector, recovered, witness_available p aux w, ?_⟩
  · intro data written
    have trace := same.trace data
    rw [written] at trace
    have native := execution.native_reads packing preserved _ _ same.traceLength trace
    have placed : plan.placedBridge execution.witness view data := by
      refine ⟨same.traceLength, same.widths, same.configuration, same.publicRows, native,
        census, order, ?_, ?_⟩
      · rw [same.ranks]
        dsimp only [RecordPlacement.ranks]
        split
        · exact Or.inr rfl
        · exact Or.inl rfl
      · intro rank cycle active points
        apply digits data rank cycle
        rw [written]
        obtain ⟨op, i, record, t, _, found, _, target, _, _, time, decoded, _⟩ :=
          (honestPlacement_projects plan execution).2.2.2.2.2 rank active
        obtain ⟨hi, slot⟩ := record_rank p ((rank_eq packing tiles.1 rank).trans found)
        have stored := (reads op i hi).2.2
        have pointer : cycles op i = cycle := by
          have equal := Option.some.inj (target.symm.trans points)
          rw [← equal]
          change Fin.ofNat _ (((records op i).map Constraints.Run.CommittedMRecord.cycle).getD 0) = t
          simp only [records, decoded, Option.map_some, Option.getD_some,
            Constraints.Run.MRecord.committed, time]
          exact Fin.ext (Nat.mod_eq_of_lt t.isLt)
        rw [slot, pointer] at stored
        exact stored
    exact ⟨placed, HonestPlacement.selected execution Verifier.Transcript.F128 _ _ _
      same.traceLength same.widths native,
      honestPlacement_bridge plan execution _ view data placed⟩

end BinaryJoltQed.Piop.Integer
