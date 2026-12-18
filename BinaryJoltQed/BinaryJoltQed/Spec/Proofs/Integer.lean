import BinaryJoltQed.Spec.Proofs.Straddle

/-!
# Recovering the committed fields of the live M ranks

Reading the shared ranks recovers the committed integer records up to the permutation that
groups them by opcode.
-/

noncomputable section

namespace BinaryJoltQed.Spec

open Rv64i Protocol
open Constraints.Run (MOp MRecord IntegerFields)
open Piop.Integer.Records (MOpcode)
open Protocol.Tables (logKRam)

variable {shape : Shape} (inst : Instance shape)

/-- The reserved capacities of the selected placement. -/
local notation "reserved" => shape.placement.integerCapacity

/-- Every shared rank has room for the low word. A mixed layout also allocates the high
word of every reserved wide record, either interleaved or in a separate segment. -/
private theorem adviceRoom {layout : IntegerPlacement} (live : LiveLayout reserved layout)
    {op : MOp} {rank bit : ℕ} (member : (op, rank) ∈ (inst.integerRanks.map Prod.fst).zipIdx)
    (bound : bit < MOp.width op) :
    let width := 2 ^ layout.adviceWidth
    bit < width ∨ (width = 32 ∧ 32 ≤ bit ∧ bit < 64 ∧
      (layout.inWord = true ∨ layout.upper = some (wideCount reserved, 5))) := by
  intro width
  have cap : bit < 64 := by cases op <;> simp [MOp.width] at bound <;> omega
  by_cases shared : bit < width
  · exact .inl shared
  let wide := wideCount reserved
  let total := ∑ op, reserved op
  have widthLaw : width = (if wide = total then 64 else 32) := by
    dsimp only [width]
    rw [(adviceProperties live).1]
    change 2 ^ (if wide = total then 6 else 5) = _
    split <;> rfl
  have mixed : wide ≠ total := by
    intro eq
    rw [widthLaw, ite_eq_left eq] at shared
    contradiction
  rw [ite_eq_right mixed] at widthLaw
  refine .inr ⟨widthLaw, by omega, cap, ?_⟩
  by_cases packed : layout.inWord = true
  · exact .inl packed
  have enough : wide ≤ total := wideCount_le _
  have existsWide : 0 < wide := by
    have active : 0 < wideCount inst.header.integerCount := by
      rw [← wideRanks]
      exact List.length_pos_of_mem (List.mem_filter.mpr ⟨member, decide_eq_true (by
        change 32 < MOp.width op; omega)⟩)
    exact active.trans_le (wideCount_mono (capacityBound inst))
  refine .inr ?_
  rw [(adviceProperties live).2, ite_eq_left]
  simp only [Bool.and_eq_true, decide_eq_true_eq, Bool.not_eq_true']
  exact ⟨⟨existsWide, enough.lt_of_ne mixed⟩, Bool.eq_false_iff.mpr packed⟩

/-- A live opcode has both its rank span and its indexed entry in the advice order. -/
private theorem rankLocation {layout : IntegerPlacement} (live : LiveLayout reserved layout)
    {op : MOp} {rank index : ℕ} (entry : inst.integerRanks[rank]? = some (op, index)) :
    rank ∈ (recordSpans (List.range layout.ranks)).flatten ∧
    (op, rank) ∈ (inst.integerRanks.map Prod.fst).zipIdx := by
  obtain ⟨_, _, _, ok⟩ := live
  constructor
  · rw [flattenSpans, List.mem_range]
    have bound := (List.getElem?_eq_some_iff.mp entry).choose
    rw [rankCount] at bound
    exact bound.trans_le ((Finset.sum_le_sum fun i _ => capacityBound inst i).trans ok.ranks)
  · apply List.mem_zipIdx_iff_getElem?.mpr
    simp only [List.getElem?_map, entry, Option.map_some]

/-- Every committed advice bit is in the common block, its interleaved half, or the upper
segment. -/
private theorem adviceCell {layout : IntegerPlacement} (live : LiveLayout reserved layout)
    {op : MOp} {rank index : ℕ} (entry : inst.integerRanks[rank]? = some (op, index))
    (bit : ℕ) (bound : bit < MOp.width op) :
    RecordCell.advice rank bit ∈
      (integerCells shape.logT layout (inst.integerRanks.map Prod.fst)).flatten := by
  obtain ⟨hr, hm⟩ := rankLocation inst live entry
  obtain ⟨span, hs, inside⟩ := List.mem_flatten.mp hr
  simp only [integerCells, List.flatten_append, List.mem_append]
  left
  rcases adviceRoom inst live hm bound with shared | ⟨hw, high, cap, packed | upper⟩
  · refine .inl (List.mem_flatten.mpr ⟨_, List.mem_map.mpr ⟨span, hs, rfl⟩,
      List.mem_flatMap.mpr ⟨rank, inside, List.mem_flatMap.mpr
        ⟨bit, List.mem_range.mpr shared, ?_⟩⟩⟩)
    split <;> exact List.mem_cons_self
  · rw [hw]
    refine .inl (List.mem_flatten.mpr ⟨_, List.mem_map.mpr ⟨span, hs, rfl⟩,
      List.mem_flatMap.mpr ⟨rank, inside, List.mem_flatMap.mpr
        ⟨bit - 32, List.mem_range.mpr (by omega), ?_⟩⟩⟩)
    simp [packed, Nat.add_sub_of_le high]
  · rw [hw, upper]
    let wide := ((inst.integerRanks.map Prod.fst).zipIdx.filter fun x => 32 < MOp.width x.1).map
      Prod.snd
    have isWide : rank ∈ wide := List.mem_map.mpr ⟨(op, rank), List.mem_filter.mpr ⟨hm,
      decide_eq_true (show 32 < MOp.width op by omega)⟩, rfl⟩
    obtain ⟨slot, hslot⟩ := List.mem_iff_getElem?.mp isWide
    have below : slot < wideCount reserved := by
      have := (List.getElem?_eq_some_iff.mp hslot).1
      rw [List.length_map, wideRanks] at this
      exact this.trans_le (wideCount_mono (capacityBound inst))
    have inRange : slot ∈ (recordSpans (List.range (wideCount reserved))).flatten := by
      rw [flattenSpans]; exact List.mem_range.mpr below
    obtain ⟨group, hg, inGroup⟩ := List.mem_flatten.mp inRange
    refine .inr (List.mem_flatten.mpr ⟨_, List.mem_flatMap.mpr ⟨(wideCount reserved, 5),
      List.mem_singleton_self _, List.mem_map.mpr ⟨group, hg, rfl⟩⟩,
        List.mem_flatMap.mpr ⟨slot, inGroup, ?_⟩⟩)
    change RecordCell.advice rank bit ∈ (wide[slot]?).toList.flatMap _
    rw [hslot]
    simp only [Option.toList_some, List.flatMap_singleton, List.mem_map, List.mem_range]
    exact ⟨bit - 32, by omega, by simp [Nat.add_sub_of_le high]⟩

/-- The product of indicator spans and rank spans includes every live cycle indicator. -/
private theorem pointerCell {layout : IntegerPlacement} (live : LiveLayout reserved layout)
    {op : MOp} {rank index : ℕ} (entry : inst.integerRanks[rank]? = some (op, index))
    (d : PointerIndicator)
    (mem : d ∈ (pointerIndicators (Layout.balancedWidths shape.logT layout.pointerChunks)).flatten) :
    RecordCell.pointer rank d ∈
      (integerCells shape.logT layout (inst.integerRanks.map Prod.fst)).flatten := by
  obtain ⟨span, hs, inside⟩ := List.mem_flatten.mp (rankLocation inst live entry).1
  rw [← flattenSpans (pointerIndicators (Layout.balancedWidths shape.logT
    layout.pointerChunks)).flatten] at mem
  obtain ⟨block, hb, hd⟩ := List.mem_flatten.mp mem
  simp only [integerCells, List.flatten_append, List.mem_append]
  exact .inr (List.mem_flatten.mpr ⟨_, List.mem_flatMap.mpr ⟨block, hb,
    List.mem_map.mpr ⟨span, hs, rfl⟩⟩, List.mem_flatMap.mpr ⟨rank, inside,
    List.mem_map.mpr ⟨d, hd, rfl⟩⟩⟩)

variable (table : Fin (2 ^ shape.logT) → Fin 256 → Bool)
  (straddle : List StraddleRecord) (integer : List MRecord)

/-- Every bit in the selected M rectangles has the value written by the encoder. -/
private theorem integerRead {layout : IntegerPlacement}
    (selected : shape.placement.integer = some layout)
    (cell : RecordCell) (mem : cell ∈
      (integerCells shape.logT layout (inst.integerRanks.map Prod.fst)).flatten) :
    inst.readRecord (inst.placeRecords table straddle integer) cell =
      inst.recordBit straddle integer cell := by
  apply readPlaced inst (blockSizes inst)
  obtain ⟨block, hb, hc⟩ := List.mem_flatten.mp mem
  exact List.mem_flatten.mpr ⟨block, List.mem_append_right _ (List.mem_flatMap.mpr
    ⟨layout, by simp [selected], hb⟩), hc⟩

-- CHECK: `crates/binary-jolt-arith/src/integer/rv64m.rs::Record` commits only the low
-- bits of the advice word, with the width determined by the operation.
/-- The decoder zero-extends the advice bits that the operation commits. -/
private theorem adviceWord (r : MRecord) (read : ℕ → Bool)
    (bits : ∀ i < MOp.width r.op, read i = r.committed.advice.getLsbD i) :
    (BitVec.ofFnLE fun i : Fin 64 => decide (i.val < MOp.width r.op) && read i.val) =
      r.committed.advice.setWidth 64 := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  rw [BitVec.getLsbD_ofFnLE, dite_eq_left hi, BitVec.getLsbD_setWidth, decide_eq_true hi,
    Bool.true_and]
  by_cases small : i < MOp.width r.op
  · simp [small, bits i small]
  · simp only [MRecord.committed, BitVec.getLsbD_setWidth, decide_eq_false small, Bool.false_and]

-- CHECK: `crates/binary-jolt-arith/src/integer/rv64m.rs::Record::write_trace_fields`
-- writes the position and flags to the native trace.
/-- Position and flags come from the native table and are independent of the advice input. -/
private theorem committedTrace (r : MRecord) (member : r ∈ integer)
    (agree : TraceFieldsAgree inst.admitted.widths table integer) :
    traceFields inst.admitted.widths (inst.placeRecords table straddle integer
      ⟨0, Nat.two_pow_pos _⟩) r.cycle (r.committed.advice.setWidth 64) =
        r.withCommittedAdvice.fields := by
  rw [tracePlaced]
  have base := agree r member
  have replace := congrArg (fun f : IntegerFields =>
    { f with advice := r.committed.advice.setWidth 64 }) base
  unfold traceFields at replace ⊢
  split at replace <;> rename_i h <;> simp only [h, ↓reduceDIte] <;> exact replace

-- CHECK: `crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::tiles`
-- assigns each committed record its opcode and class-local index.
/-- The committed record at an opcode and class-local index, before sorting the tiles. -/
private def atClass (integer : List MRecord) (key : MOp × ℕ) :
    Option Constraints.Run.CommittedMRecord :=
  ((integer.filter fun r => r.op = key.1)[key.2]?).map MRecord.committed

/-- In class order the rank lookups enumerate every record once, with no padding. -/
private theorem classOrder (fits : inst.witnessGeometry.Fits straddle integer) :
    (inst.integerRanks.filterMap (atClass integer)).Perm (integer.map MRecord.committed) := by
  apply ((rankOrder inst).filterMap (atClass integer)).trans
  apply List.Perm.trans _ ((groupedInteger integer).map MRecord.committed)
  rw [List.filterMap_flatMap, List.map_flatMap]
  apply List.Perm.of_eq
  apply List.flatMap_congr
  intro op _
  rw [List.filterMap_map]
  exact filterMapRange _ _ _ _ (fits.1 op).le (by intros; rfl)

/-- An in-range class index points to a record with exactly the tile's opcode. -/
private theorem recordAtRank (fits : inst.witnessGeometry.Fits straddle integer)
    {op : MOp} {index : ℕ} (member : (op, index) ∈ inst.integerRanks) :
    ∃ r ∈ integer, r.op = op ∧ (integer.filter fun x => x.op = op)[index]? = some r := by
  obtain ⟨a, _, group⟩ := List.mem_flatMap.mp ((rankOrder inst).mem_iff.mp member)
  obtain ⟨i, hi, eq⟩ := List.mem_map.mp group
  cases eq
  have bound : index < (integer.filter fun x => x.op = op).length := by
    rw [fits.1]
    exact List.mem_range.mp hi
  have hit := List.getElem?_eq_getElem bound
  have found := List.mem_filter.mp (List.mem_iff_getElem?.mpr ⟨index, hit⟩)
  exact ⟨_, found.1, of_decide_eq_true found.2, hit⟩

-- CHECK: `crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::tiles`
-- orders the committed projections of both lists by the live tile permutation.
/-- Reading in shared rank order recovers the committed records up to the tile permutation. -/
theorem integerDecoded (fits : inst.witnessGeometry.Fits straddle integer)
    (rep : Constraints.Run.RecordsRepresentable (2 ^ shape.logT)
      (2 ^ logKRam inst.admitted.widths) straddle integer)
    (agree : TraceFieldsAgree inst.admitted.widths table integer) :
    ((inst.decodeInteger (inst.placeRecords table straddle integer)).map MRecord.committed).Perm
      (integer.map MRecord.committed) := by
  apply List.Perm.trans _ (classOrder inst straddle integer fits)
  apply List.Perm.of_eq
  have chosen := selectedLayout inst
  unfold Instance.decodeInteger
  cases selected : shape.placement.integer with
  | none =>
    rw [selected] at chosen
    have empty := List.length_eq_zero_iff.mp ((rankCount inst).trans chosen)
    rw [empty]; rfl
  | some layout =>
    rw [selected] at chosen
    have live : LiveLayout reserved layout := chosen
    have chunks : 0 < layout.pointerChunks := by
      obtain ⟨_, _, pos, ok⟩ := live
      rw [ok.pointer]; exact pos
    simp only [Option.toList_some, List.flatMap_singleton, List.map_map]
    conv_rhs => rw [← List.zipIdx_map_fst 0 inst.integerRanks, List.filterMap_map]
    rw [← List.filterMap_eq_map]
    apply List.filterMap_congr
    rintro ⟨⟨op, index⟩, rank⟩ mem
    have entry : inst.integerRanks[rank]? = some (op, index) :=
      List.mem_zipIdx_iff_getElem?.mp mem
    obtain ⟨r, member, eq, hit⟩ := recordAtRank inst straddle integer fits
      (List.mem_iff_getElem?.mpr ⟨rank, entry⟩)
    subst op
    let read := inst.readRecord (inst.placeRecords table straddle integer)
    have cycle : readPointer (Layout.balancedWidths shape.logT layout.pointerChunks)
        (fun d => read (.pointer rank d)) = r.cycle := by
      apply readDigits
      · rw [balancedSum _ _ chunks]
        exact rep.2 r member
      · intro d hd
        refine (integerRead inst table straddle integer selected _
          (pointerCell inst live entry d hd)).trans ?_
        simp [Instance.recordBit, entry, hit]
    have advice := adviceWord r (fun bit => read (.advice rank bit)) (by
      intro i hi
      refine (integerRead inst table straddle integer selected _
        (adviceCell inst live entry i hi)).trans ?_
      simp [Instance.recordBit, entry, hit])
    simp only [Function.comp_apply, atClass, hit, Option.map_some,
      ← show read = inst.readRecord (inst.placeRecords table straddle integer) from rfl]
    rw [cycle, advice, committedTrace inst table straddle integer r member agree]
    have adviceBack : (r.committed.advice.setWidth 64).setWidth (MOp.width r.op) =
        r.committed.advice := by
      apply BitVec.eq_of_getLsbD_eq
      intro i hi
      have bound : i < 64 := by
        have width : MOp.width r.op ≤ 64 := by cases r.op <;> simp [MOp.width]
        exact hi.trans_le width
      simp only [BitVec.getLsbD_setWidth, decide_eq_true hi, decide_eq_true bound, Bool.true_and]
      rfl
    change some (⟨r.cycle, r.op, (r.committed.advice.setWidth 64).setWidth (MOp.width r.op)⟩ :
      Constraints.Run.CommittedMRecord) = some r.committed
    rw [adviceBack] <;> rfl

end BinaryJoltQed.Spec
