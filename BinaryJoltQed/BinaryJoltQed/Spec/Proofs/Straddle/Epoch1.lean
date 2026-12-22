import BinaryJoltQed.Spec.Proofs.Cells.Epoch1
import BinaryJoltQed.Spec.Proofs.Counts.Epoch1
import BinaryJoltQed.Spec.Proofs.Integer
import BinaryJoltQed.Spec.Proofs.Selection.Epoch1
import BinaryJoltQed.Spec.Defs.Relation.Epoch1
import BinaryJoltQed.Piop.Straddle.Proofs.Projection

/-!
# Epoch-1 crossing tables decode to their projections

The class of a crossing rank is public, so decoding a table returns one projected row per rank.
Three facts describe it, each proved separately:

* **Suffix.** A rank of the implicit suffix $[R, 2^m)$ has no cells, so it decodes to the blank
  row in every committed witness.
* **Live inverse.** In the witness that places representable records, every stored rank
  $g < R$ decodes to the honest row: the projection of the record that the public tiles place at
  $g$, or the blank row when there is none. When the records of each class number its live count,
  every live rank has a record, so it decodes to the projection of that record.
* **Inactive.** The stored inactive ranks $[L, R)$ of that witness decode to the blank row.

The M records keep the epoch-5 encoding. Decoding recovers only their committed parts (cycle,
operation and truncated advice), which do not depend on the native flags, so it needs no
agreement between the records and the native table. The geometry is therefore lawful for every M
table, live records included. The selected layout comes from `selectedIntegerLayout`, not from a
selection trial.

## Main results

* `classType_straddlePair`, `straddleType_classType`: the record type of a public class.
* `PlacedHeader.census_live`, `PlacedHeader.census_live_le_ranks`, `PlacedHeader.ranks_le_pow`:
  the table dimensions.
* `PlacedHeader.decodeRow_suffix`, `PlacedHeader.decodeRow_placed`, `PlacedHeader.decodeRow_live`,
  `PlacedHeader.decodeRow_live_record`, `PlacedHeader.decodeRow_inactive`: decoding a crossing
  table.
* `PlacedHeader.decodeInteger_perm`: decoding the M records.
* `PlacedHeader.witnessGeometry_lawful`: the epoch-1 geometry is lawful.
-/

noncomputable section

namespace BinaryJoltQed.Spec.Epoch1

open Bytecode Rv64i Protocol
open Constraints.Run (MOp MRecord RecordsRepresentable)
open Piop.Integer.Records (MOpcode SharedTile)
open Piop.Straddle (Projected familyRecords)

/-- The record type of a public class carries that class's pair. -/
theorem classType_straddlePair (family : Piop.Straddle.Family) (h : Fin family.flagCount) :
    (classType family h).straddlePair? = some (family.pair h) := by
  have atIndex : family.pairs[h.val]? = some (family.pair h) :=
    List.getElem?_eq_getElem h.isLt
  cases family <;> exact atIndex

/-- The record type that the relation counts for the pair of a public class is that class's
record type. -/
theorem straddleType_classType (family : Piop.Straddle.Family) (h : Fin family.flagCount) :
    straddleType (family.pair h) = some (classType family h) := by
  exact (straddleType_eq_some_iff _ _).mpr (classType_straddlePair family h)

namespace PlacedHeader

variable (frame : PlacedHeader)

/-- Admission validates the entries before checking their capacities. -/
private theorem entriesValid : frame.header.records.valid = true :=
  (Bool.and_eq_true_iff.mp frame.records).1

/-- Each M class has space for its live records. -/
private theorem countBound (i : Fin Verifier.mClassCount) :
    frame.header.integerCount i ≤ frame.header.integerCapacity i :=
  Full.Epoch1.RecordEntries.liveCount_le_capacityOf frame.entriesValid (.m i)

/-- The census of a family counts the live records that the header declares for the family. -/
theorem census_live (family : Piop.Straddle.Family) :
    (frame.census family).live = frame.header.familyLive (familyKind family) := by
  have classes : Full.Epoch1.familyTypes (familyKind family) =
      (List.finRange family.flagCount).map (classType family) := by
    cases family <;> decide
  rw [Header.familyLive, Full.Epoch1.familyLive_eq_sum frame.entriesValid, classes, List.map_map]
  rfl

/-- The live ranks of a family fit its reservation: $L \le R$. -/
theorem census_live_le_ranks (family : Piop.Straddle.Family) :
    (frame.census family).live ≤ frame.ranks family := by
  rw [frame.census_live]
  exact Full.Epoch1.familyLive_le_familyCapacity frame.entriesValid _

/-- The reservation fits the record dimension: $R \le 2^m$. -/
theorem ranks_le_pow (family : Piop.Straddle.Family) :
    frame.ranks family ≤ 2 ^ frame.logRecords family :=
  Nat.le_pow_clog (by norm_num) _

/-- The epoch-1 dimensions are admitted: each M live count is at most its capacity, and
$L \le R \le 2^m$ for each crossing family. -/
theorem witnessGeometry_admitted : frame.witnessGeometry.Admitted := by
  refine ⟨?_, fun family => ⟨frame.census_live_le_ranks family, frame.ranks_le_pow family⟩⟩
  intro op
  change frame.header.integerCount (MOpcode.index op) ≤
    frame.placement.integerCapacity (MOpcode.index op)
  rw [selectedCapacity frame.admitted.1]
  exact frame.countBound _

/-- With no indicator set, each digit decodes to zero. -/
private theorem readZero (widths : List ℕ) (read : PointerIndicator → Bool)
    (zero : ∀ d, read d = false) : readPointer widths read = 0 := by
  apply readDigits _ _ _ (Nat.two_pow_pos _)
  intro d hd
  obtain ⟨digit, mem, hd⟩ := List.mem_flatten.mp hd
  obtain ⟨⟨_, _⟩, _, rfl⟩ := List.mem_map.mp mem
  obtain ⟨_, _, rfl⟩ := List.mem_map.mp hd
  simp [zero, PointerIndicator.bit]

/-- **Suffix.** Every rank from $R$ on decodes to the blank row in every committed witness. -/
theorem decodeRow_suffix (witness : frame.Sheets) (family : Piop.Straddle.Family) {g : ℕ}
    (high : frame.ranks family ≤ g) :
    frame.decodeRow witness family g = Projected.blank family := by
  obtain ⟨cycle, base, delta⟩ := frame.not_mem_of_ranks_le high
  have increment : (if family = .store then
      some (BitVec.ofFnLE fun bit : Fin 128 =>
        frame.readRecord witness (.crossing (.delta g bit.val))) else none) =
      (if family = .store then some 0 else none) := by
    split
    · rename_i store
      apply congrArg some
      apply BitVec.eq_of_getLsbD_eq
      intro bit low
      rw [BitVec.getLsbD_ofFnLE, dite_eq_left low,
        frame.readRecord_of_not_mem witness _ (delta store bit)]
      simp
    · rfl
  refine congr (congr (congrArg Projected.mk ?_) ?_) increment
  · exact readZero _ _ (fun d => frame.readRecord_of_not_mem witness _ (cycle d))
  · exact readZero _ _ (fun d => frame.readRecord_of_not_mem witness _ (base d))

/-- The suffix rule of the epoch-1 geometry. -/
theorem witnessGeometry_suffix : frame.witnessGeometry.Suffix :=
  fun witness family _ high => frame.decodeRow_suffix witness family high

/-- A blank row and the projection of any input record both fit the pointer widths.
Only store rows have an increment. -/
private theorem honestRow_fields {straddle : List StraddleRecord} {integer : List MRecord}
    (rep : RecordsRepresentable (2 ^ frame.logT) (2 ^ frame.logKRam) straddle integer)
    (family : Piop.Straddle.Family) (g : ℕ) :
    let row := frame.honestRow family straddle g
    row.cycle < 2 ^ frame.logT ∧ row.baseWord < 2 ^ frame.logKRam ∧
      ∃ value : BitVec 128, row.delta = if family = .store then some value else none := by
  unfold honestRow Piop.Straddle.honestRow
  cases found : Piop.Straddle.arrange family (frame.census family)
      (familyRecords family straddle) g with
  | none => exact ⟨Nat.two_pow_pos _, Nat.two_pow_pos _, 0, rfl⟩
  | some r =>
    obtain ⟨⟨h, i⟩, _, hit⟩ := Option.bind_eq_some_iff.mp found
    have mem : r ∈ Piop.Straddle.classRecords family h (familyRecords family straddle) :=
      List.mem_iff_getElem?.mpr ⟨i, hit⟩
    obtain ⟨cycle, base⟩ := rep.1 r (List.mem_filter.mp (List.mem_filter.mp mem).1).1
    exact ⟨cycle, Nat.lt_of_succ_lt base, Piop.Straddle.deltaPair r, rfl⟩

/-- **Stored ranks.** In the witness that places representable records, every stored rank decodes
to its honest row. No count condition is needed: the honest row of a rank is the projection of a
record of the list, or the blank row. -/
theorem decodeRow_placed (table : Fin (2 ^ frame.logT) → Fin 256 → Bool)
    (straddle : List StraddleRecord) (integer : List MRecord)
    (rep : RecordsRepresentable (2 ^ frame.logT) (2 ^ frame.logKRam) straddle integer)
    (family : Piop.Straddle.Family) {g : ℕ} (stored : g < frame.ranks family) :
    frame.decodeRow (frame.placeRecords table straddle integer) family g =
      frame.honestRow family straddle g := by
  obtain ⟨hc, hb, value, hd⟩ := frame.honestRow_fields rep family g
  let read := frame.readRecord (frame.placeRecords table straddle integer)
  have cycle : readPointer (straddleWidths frame.logT)
      (fun d => read (.crossing (.cycle family g d))) =
        (frame.honestRow family straddle g).cycle := by
    apply readDigits
    · rwa [straddleSum]
    · intro d mem
      exact frame.readPlaced table straddle integer _ (frame.mem_cycle stored mem)
  have base : readPointer (straddleWidths frame.logKRam)
      (fun d => read (.crossing (.base family g d))) =
        (frame.honestRow family straddle g).baseWord := by
    apply readDigits
    · rwa [straddleSum]
    · intro d mem
      exact frame.readPlaced table straddle integer _ (frame.mem_base stored mem)
  have delta : (if family = .store then
      some (BitVec.ofFnLE fun bit : Fin 128 => read (.crossing (.delta g bit.val)))
      else none) = (frame.honestRow family straddle g).delta := by
    rw [hd]
    split
    · subst family
      apply congrArg some
      apply BitVec.eq_of_getLsbD_eq
      intro bit low
      rw [BitVec.getLsbD_ofFnLE, dite_eq_left low]
      refine (frame.readPlaced table straddle integer _ (frame.mem_delta stored low)).trans ?_
      simp [recordBit, hd]
    · rfl
  have row := congr (congr (congrArg Projected.mk cycle) base) delta
  exact row

/-- **Live inverse.** Each live rank of the placed witness decodes to its honest row. This row is
the projection of the record that the public tiles place there when one exists, and the blank row
otherwise; `decodeRow_live_record` rules out the second case when the counts match. -/
theorem decodeRow_live (table : Fin (2 ^ frame.logT) → Fin 256 → Bool)
    (straddle : List StraddleRecord) (integer : List MRecord)
    (rep : RecordsRepresentable (2 ^ frame.logT) (2 ^ frame.logKRam) straddle integer)
    (family : Piop.Straddle.Family) {g : ℕ} (live : g < (frame.census family).live) :
    frame.decodeRow (frame.placeRecords table straddle integer) family g =
      frame.honestRow family straddle g :=
  frame.decodeRow_placed table straddle integer rep family
    (lt_of_lt_of_le live (frame.census_live_le_ranks family))

/-- **Live record.** When the crossing records of each class number its live count, the live rank
of tile `(h, i)` in the placed witness decodes to the projection of a record of class `h`. -/
theorem decodeRow_live_record (table : Fin (2 ^ frame.logT) → Fin 256 → Bool)
    (straddle : List StraddleRecord) (integer : List MRecord)
    (rep : RecordsRepresentable (2 ^ frame.logT) (2 ^ frame.logKRam) straddle integer)
    (family : Piop.Straddle.Family)
    (counts : Piop.Straddle.CountsMatch family (frame.census family)
      (familyRecords family straddle))
    {g i : ℕ} {h : Fin family.flagCount} (tile : (frame.census family).unrank g = some (h, i)) :
    ∃ record ∈ Piop.Straddle.classRecords family h (familyRecords family straddle),
      frame.decodeRow (frame.placeRecords table straddle integer) family g =
        Piop.Straddle.project family record := by
  obtain ⟨record, mem, _, row⟩ := Piop.Straddle.honestRow_live counts tile
  have live : g < (frame.census family).live :=
    ((frame.census family).unrank_isSome_iff g).mp (by simp [tile])
  exact ⟨record, mem, (frame.decodeRow_live table straddle integer rep family live).trans row⟩

/-- **Inactive.** Each rank of the placed witness from the live count on decodes to the blank row,
when the crossing records match the census. -/
theorem decodeRow_inactive (table : Fin (2 ^ frame.logT) → Fin 256 → Bool)
    (straddle : List StraddleRecord) (integer : List MRecord)
    (rep : RecordsRepresentable (2 ^ frame.logT) (2 ^ frame.logKRam) straddle integer)
    (family : Piop.Straddle.Family)
    (counts : Piop.Straddle.CountsMatch family (frame.census family)
      (familyRecords family straddle))
    {g : ℕ} (inactive : (frame.census family).live ≤ g) :
    frame.decodeRow (frame.placeRecords table straddle integer) family g =
      Projected.blank family := by
  by_cases stored : g < frame.ranks family
  · rw [frame.decodeRow_placed table straddle integer rep family stored]
    exact Piop.Straddle.honestRow_of_live_le counts inactive
  · exact frame.decodeRow_suffix _ family (Nat.le_of_not_lt stored)

/-- The ranks contributed by a tile ignore its global offset after sorting. -/
private def tileRanks (tile : SharedTile) : List (MOp × ℕ) :=
  (List.range (2 ^ tile.logSize)).map fun i => (tile.opcode, tile.localStart + i)

/-- Sorting and attaching offsets permutes the expanded tiles. -/
private theorem sortedRanks (tiles : List SharedTile) :
    let ordered := tiles.mergeSort fun left right => decide (right.logSize ≤ left.logSize)
    ((ordered.zipIdx.map fun (tile, index) =>
      { tile with offset := ((ordered.take index).map fun prior => 2 ^ prior.logSize).sum }).flatMap
        tileRanks).Perm (tiles.flatMap tileRanks) := by
  intro ordered
  refine List.Perm.trans ?_ ((List.mergeSort_perm tiles
    (fun x y => decide (y.logSize ≤ x.logSize))).flatMap_right tileRanks)
  rw [List.flatMap_map]
  exact List.Perm.of_eq (show _ = ordered.flatMap tileRanks from by
    conv_rhs => rw [← List.zipIdx_map_fst 0 ordered, List.flatMap_map]
    rfl)

/-- The rank list differs from the simple per-opcode enumeration only by order. -/
private theorem rankOrder :
    frame.integerRanks.Perm (MOpcode.all.flatMap fun op =>
      (List.range (frame.header.integerCount (MOpcode.index op))).map (Prod.mk op)) := by
  unfold integerRanks mTiles
  apply (sortedRanks _).trans
  rw [List.flatMap_assoc]
  apply List.Perm.of_eq
  apply List.flatMap_congr
  intro op _
  rw [List.flatMap_map, ← spanIndices (frame.header.integerCount (MOpcode.index op)), List.map_flatMap]
  apply List.flatMap_congr
  intro k _
  rw [List.map_map]
  rfl

/-- The narrow and wide class counts together give the number of ranks. -/
private theorem rankCount :
    frame.integerRanks.length = ∑ op, frame.header.integerCount op := by
  rw [(rankOrder frame).length_eq, List.length_flatMap]
  simp only [List.length_map, List.length_range]
  exact catalogueSum _

/-- Counting the wide ranks gives exactly the active wide census of the header. The advice
allocator instead uses the reserved wide capacity, which is at least this count. -/
private theorem wideRanks :
    ((frame.integerRanks.map Prod.fst).zipIdx.filter fun x => 32 < MOp.width x.1).length =
      wideCount frame.header.integerCount := by
  have eraseIndex (ops : List MOp) (start : ℕ) :
      ((ops.zipIdx start).filter fun x => 32 < MOp.width x.1).length =
      (ops.filter fun op => 32 < MOp.width op).length := by
    induction ops generalizing start with
    | nil => rfl
    | cons op ops ih => simp only [List.zipIdx_cons, List.filter_cons]; split <;> simp [ih]
  rw [eraseIndex, (((rankOrder frame).map Prod.fst).filter (fun op => 32 < MOp.width op)).length_eq,
    List.map_flatMap, List.filter_flatMap, List.length_flatMap]
  unfold wideCount
  congr 1
  apply List.map_congr_left
  rintro (op | op) _
  all_goals simp [Function.comp_def, MOp.width, MOpcode.width]

/-- Every shared rank has room for the low word. A mixed layout also allocates the high
word of every reserved wide record, either interleaved or in a separate segment. -/
private theorem adviceRoom {layout : IntegerPlacement}
    (live : LiveLayout frame.header.integerCapacity layout)
    {op : MOp} {rank bit : ℕ} (member : (op, rank) ∈ (frame.integerRanks.map Prod.fst).zipIdx)
    (bound : bit < MOp.width op) :
    let width := 2 ^ layout.adviceWidth
    bit < width ∨ (width = 32 ∧ 32 ≤ bit ∧ bit < 64 ∧
      (layout.inWord = true ∨ layout.upper = some (wideCount frame.header.integerCapacity, 5))) := by
  intro width
  have cap : bit < 64 := by cases op <;> simp [MOp.width] at bound <;> omega
  by_cases shared : bit < width
  · exact .inl shared
  let wide := wideCount frame.header.integerCapacity
  let total := ∑ op, frame.header.integerCapacity op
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
    have active : 0 < wideCount frame.header.integerCount := by
      rw [← wideRanks]
      exact List.length_pos_of_mem (List.mem_filter.mpr ⟨member, decide_eq_true (by
        change 32 < MOp.width op; omega)⟩)
    exact active.trans_le (wideCount_mono frame.countBound)
  refine .inr ?_
  rw [(adviceProperties live).2, ite_eq_left]
  simp only [Bool.and_eq_true, decide_eq_true_eq, Bool.not_eq_true']
  exact ⟨⟨existsWide, enough.lt_of_ne mixed⟩, Bool.eq_false_iff.mpr packed⟩

/-- A live opcode has both its rank span and its indexed entry in the advice order. -/
private theorem rankLocation {layout : IntegerPlacement}
    (live : LiveLayout frame.header.integerCapacity layout)
    {op : MOp} {rank index : ℕ} (entry : frame.integerRanks[rank]? = some (op, index)) :
    rank ∈ (recordSpans (List.range layout.ranks)).flatten ∧
    (op, rank) ∈ (frame.integerRanks.map Prod.fst).zipIdx := by
  obtain ⟨_, _, _, ok⟩ := live
  constructor
  · rw [flattenSpans, List.mem_range]
    have bound := (List.getElem?_eq_some_iff.mp entry).choose
    rw [rankCount] at bound
    exact bound.trans_le ((Finset.sum_le_sum fun i _ => frame.countBound i).trans ok.ranks)
  · apply List.mem_zipIdx_iff_getElem?.mpr
    simp only [List.getElem?_map, entry, Option.map_some]

/-- Every committed advice bit is in the common block, its interleaved half, or the upper
segment. -/
private theorem adviceCell {layout : IntegerPlacement}
    (live : LiveLayout frame.header.integerCapacity layout)
    {op : MOp} {rank index : ℕ} (entry : frame.integerRanks[rank]? = some (op, index))
    (bit : ℕ) (bound : bit < MOp.width op) :
    Spec.RecordCell.advice rank bit ∈
      (integerCells frame.logT layout (frame.integerRanks.map Prod.fst)).flatten := by
  obtain ⟨hr, hm⟩ := rankLocation frame live entry
  obtain ⟨span, hs, inside⟩ := List.mem_flatten.mp hr
  simp only [integerCells, List.flatten_append, List.mem_append]
  left
  rcases adviceRoom frame live hm bound with shared | ⟨hw, high, cap, packed | upper⟩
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
    let wide := ((frame.integerRanks.map Prod.fst).zipIdx.filter fun x => 32 < MOp.width x.1).map
      Prod.snd
    have isWide : rank ∈ wide := List.mem_map.mpr ⟨(op, rank), List.mem_filter.mpr ⟨hm,
      decide_eq_true (show 32 < MOp.width op by omega)⟩, rfl⟩
    obtain ⟨slot, hslot⟩ := List.mem_iff_getElem?.mp isWide
    have below : slot < wideCount frame.header.integerCapacity := by
      have := (List.getElem?_eq_some_iff.mp hslot).1
      rw [List.length_map, wideRanks] at this
      exact this.trans_le (wideCount_mono frame.countBound)
    have inRange : slot ∈ (recordSpans (List.range (wideCount frame.header.integerCapacity))).flatten := by
      rw [flattenSpans]; exact List.mem_range.mpr below
    obtain ⟨group, hg, inGroup⟩ := List.mem_flatten.mp inRange
    refine .inr (List.mem_flatten.mpr ⟨_, List.mem_flatMap.mpr ⟨(wideCount frame.header.integerCapacity, 5),
      List.mem_singleton_self _, List.mem_map.mpr ⟨group, hg, rfl⟩⟩,
        List.mem_flatMap.mpr ⟨slot, inGroup, ?_⟩⟩)
    change Spec.RecordCell.advice rank bit ∈ (wide[slot]?).toList.flatMap _
    rw [hslot]
    simp only [Option.toList_some, List.flatMap_singleton, List.mem_map, List.mem_range]
    exact ⟨bit - 32, by omega, by simp [Nat.add_sub_of_le high]⟩

/-- The product of indicator spans and rank spans includes every live cycle indicator. -/
private theorem pointerCell {layout : IntegerPlacement}
    (live : LiveLayout frame.header.integerCapacity layout)
    {op : MOp} {rank index : ℕ} (entry : frame.integerRanks[rank]? = some (op, index))
    (d : PointerIndicator)
    (mem : d ∈ (pointerIndicators (Layout.balancedWidths frame.logT layout.pointerChunks)).flatten) :
    Spec.RecordCell.pointer rank d ∈
      (integerCells frame.logT layout (frame.integerRanks.map Prod.fst)).flatten := by
  obtain ⟨span, hs, inside⟩ := List.mem_flatten.mp (rankLocation frame live entry).1
  rw [← flattenSpans (pointerIndicators (Layout.balancedWidths frame.logT
    layout.pointerChunks)).flatten] at mem
  obtain ⟨block, hb, hd⟩ := List.mem_flatten.mp mem
  simp only [integerCells, List.flatten_append, List.mem_append]
  exact .inr (List.mem_flatten.mpr ⟨_, List.mem_flatMap.mpr ⟨block, hb,
    List.mem_map.mpr ⟨span, hs, rfl⟩⟩, List.mem_flatMap.mpr ⟨rank, inside,
    List.mem_map.mpr ⟨d, hd, rfl⟩⟩⟩)

/-- Each M cell in the selected layout belongs to the integer part of the placement. -/
private theorem integerRead (table : Fin (2 ^ frame.logT) → Fin 256 → Bool)
    (straddle : List StraddleRecord) (integer : List MRecord) {layout : IntegerPlacement}
    (selected : frame.placement.integer = some layout)
    (cell : Spec.RecordCell) (mem : cell ∈
      (integerCells frame.logT layout (frame.integerRanks.map Prod.fst)).flatten) :
    frame.readRecord (frame.placeRecords table straddle integer) (.integer cell) =
      frame.recordBit straddle integer (.integer cell) := by
  apply frame.readPlaced
  obtain ⟨block, hb, hc⟩ := List.mem_flatten.mp mem
  exact List.mem_flatten.mpr ⟨block.map RecordCell.integer, List.mem_append_right _
    (List.mem_flatMap.mpr ⟨layout, by simp [selected], List.mem_map.mpr ⟨block, hb, rfl⟩⟩),
    List.mem_map.mpr ⟨cell, hc, rfl⟩⟩

/-- The committed advice consists of exactly the bits below the opcode width. -/
private theorem committedAdvice (r : MRecord) (read : ℕ → Bool)
    (bits : ∀ i < MOp.width r.op, read i = r.committed.advice.getLsbD i) :
    (BitVec.ofFnLE fun i : Fin 64 => decide (i.val < MOp.width r.op) && read i.val).setWidth
      (MOp.width r.op) = r.committed.advice := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  have width : MOp.width r.op ≤ 64 := by cases r.op <;> simp [MOp.width]
  rw [BitVec.getLsbD_setWidth, decide_eq_true hi, Bool.true_and, BitVec.getLsbD_ofFnLE,
    dite_eq_left (hi.trans_le width), decide_eq_true hi, Bool.true_and]
  exact bits i hi

/-- Reading the native flags and position preserves the advice word. -/
private theorem traceAdvice {T : ℕ} (widths : Layout.ChunkWidths)
    (table : Fin T → Fin 256 → Bool) (cycle : ℕ) (advice : Word) :
    (traceFields widths table cycle advice).advice = advice := by
  unfold traceFields
  split <;> rfl

/-- The committed record at an opcode and class-local index, before sorting the tiles. -/
private def atClass (integer : List MRecord) (key : MOp × ℕ) :
    Option Constraints.Run.CommittedMRecord :=
  ((integer.filter fun r => r.op = key.1)[key.2]?).map MRecord.committed

/-- In class order the rank lookups enumerate every record once, with no padding. -/
private theorem classOrder (straddle : List StraddleRecord) (integer : List MRecord)
    (fits : frame.witnessGeometry.Fits straddle integer) :
    (frame.integerRanks.filterMap (atClass integer)).Perm (integer.map MRecord.committed) := by
  apply ((rankOrder frame).filterMap (atClass integer)).trans
  apply List.Perm.trans _ ((groupedInteger integer).map MRecord.committed)
  rw [List.filterMap_flatMap, List.map_flatMap]
  apply List.Perm.of_eq
  apply List.flatMap_congr
  intro op _
  rw [List.filterMap_map]
  exact filterMapRange _ _ _ _ (fits.1 op).le (by intros; rfl)

/-- An in-range class index points to a record with exactly the tile's opcode. -/
private theorem recordAtRank (straddle : List StraddleRecord) (integer : List MRecord)
    (fits : frame.witnessGeometry.Fits straddle integer)
    {op : MOp} {index : ℕ} (member : (op, index) ∈ frame.integerRanks) :
    ∃ r ∈ integer, r.op = op ∧ (integer.filter fun x => x.op = op)[index]? = some r := by
  obtain ⟨a, _, group⟩ := List.mem_flatMap.mp ((rankOrder frame).mem_iff.mp member)
  obtain ⟨i, hi, eq⟩ := List.mem_map.mp group
  cases eq
  have bound : index < (integer.filter fun x => x.op = op).length := by
    rw [fits.1]
    exact List.mem_range.mp hi
  have hit := List.getElem?_eq_getElem bound
  have found := List.mem_filter.mp (List.mem_iff_getElem?.mpr ⟨index, hit⟩)
  exact ⟨_, found.1, of_decide_eq_true found.2, hit⟩

/-- Decoding the placed witness gives back the committed parts of the M records. The trace fields
that decoding reads from the native table do not enter the committed parts. -/
theorem decodeInteger_perm (table : Fin (2 ^ frame.logT) → Fin 256 → Bool)
    (straddle : List StraddleRecord) (integer : List MRecord)
    (fits : frame.witnessGeometry.Fits straddle integer)
    (rep : RecordsRepresentable (2 ^ frame.logT) (2 ^ frame.logKRam) straddle integer) :
    ((frame.decodeInteger (frame.placeRecords table straddle integer)).map
      MRecord.committed).Perm (integer.map MRecord.committed) := by
  apply List.Perm.trans _ (classOrder frame straddle integer fits)
  apply List.Perm.of_eq
  have chosen := selectedIntegerLayout frame.admitted.1
  unfold decodeInteger
  cases selected : frame.placement.integer with
  | none =>
    rw [selected] at chosen
    have bound := Finset.sum_le_sum (s := Finset.univ) fun i _ => frame.countBound i
    have empty := List.length_eq_zero_iff.mp
      (frame.rankCount.trans (Nat.eq_zero_of_le_zero (bound.trans chosen.le)))
    rw [empty]; rfl
  | some layout =>
    rw [selected] at chosen
    have live : LiveLayout frame.header.integerCapacity layout := chosen.2
    have chunks : 0 < layout.pointerChunks := by
      obtain ⟨_, _, pos, ok⟩ := live
      rw [ok.pointer]; exact pos
    simp only [Option.toList_some, List.flatMap_singleton, List.map_map]
    conv_rhs => rw [← List.zipIdx_map_fst 0 frame.integerRanks, List.filterMap_map]
    rw [← List.filterMap_eq_map]
    apply List.filterMap_congr
    rintro ⟨⟨op, index⟩, rank⟩ mem
    have entry : frame.integerRanks[rank]? = some (op, index) :=
      List.mem_zipIdx_iff_getElem?.mp mem
    obtain ⟨r, member, eq, hit⟩ := recordAtRank frame straddle integer fits
      (List.mem_iff_getElem?.mpr ⟨rank, entry⟩)
    subst op
    let read := frame.readRecord (frame.placeRecords table straddle integer)
    have cycle : readPointer (Layout.balancedWidths frame.logT layout.pointerChunks)
        (fun d => read (.integer (.pointer rank d))) = r.cycle := by
      apply readDigits
      · rw [balancedSum _ _ chunks]
        exact rep.2 r member
      · intro d hd
        refine (integerRead frame table straddle integer selected _
          (pointerCell frame live entry d hd)).trans ?_
        simp [recordBit, entry, hit]
    have advice := committedAdvice r (fun bit => read (.integer (.advice rank bit))) (by
      intro i hi
      refine (frame.integerRead table straddle integer selected _
        (frame.adviceCell live entry i hi)).trans ?_
      simp [recordBit, entry, hit])
    simp only [Function.comp_apply, atClass, hit, Option.map_some,
      ← show read = frame.readRecord (frame.placeRecords table straddle integer) from rfl]
    rw [cycle]
    simp only [MRecord.committed, traceAdvice] at advice ⊢
    rw [advice]

/-- Placing records that fit and are representable gives a witness that projects back to them. -/
theorem witnessGeometry_projects (table : Fin (2 ^ frame.logT) → Fin 256 → Bool)
    (straddle : List StraddleRecord) (integer : List MRecord)
    (fits : frame.witnessGeometry.Fits straddle integer)
    (rep : RecordsRepresentable (2 ^ frame.logT) (2 ^ frame.logKRam) straddle integer) :
    frame.witnessGeometry.Projects (frame.witnessGeometry.place table straddle integer) table
      straddle integer where
  native j c native := frame.placeRecords_native table straddle integer j c native
  live family _ live := frame.decodeRow_live table straddle integer rep family live
  inactive family _ inactive :=
    frame.decodeRow_inactive table straddle integer rep family (fits.2 family) inactive
  integer := frame.decodeInteger_perm table straddle integer fits rep

/-- **The epoch-1 geometry is lawful** over the RAM size, live M records included. Its native
columns are those of the selected widths. -/
theorem witnessGeometry_lawful :
    frame.witnessGeometry.nativeColumns = Layout.usedColumns frame.widths ∧
      frame.witnessGeometry.Lawful (2 ^ frame.logKRam) :=
  ⟨rfl, frame.witnessGeometry_admitted, frame.witnessGeometry_suffix,
    fun table straddle integer _ fits rep => frame.witnessGeometry_projects table straddle integer
      fits rep⟩

end PlacedHeader

end BinaryJoltQed.Spec.Epoch1
