import BinaryJoltQed.Piop.Integer.Records.Proofs.Layout

/-!
# Source order in the two admitted placements

In both layouts, the source scan lists each class once and preserves the order of the decoder
pieces within each block.
-/

namespace BinaryJoltQed.Piop.Integer.Records.LeafProof

open LayoutProof
open private dyadic_ranges from BinaryJoltQed.Piop.Integer.Records.Proofs.Layout.Geometry

/-- A class is keyed by its opcode and physical source. -/
abbrev Entry := MOpcode × LeafSource

/-- A first-use scan leaves previously seen entries in place. -/
def collect (xs : List Entry) (seen : List Entry := []) : List Entry :=
  xs.foldl (fun acc a => if a ∈ acc then acc else acc ++ [a]) seen

/-- The scan retains all and only sources seen before or in the input. -/
theorem mem_collect (xs seen : List Entry) (a : Entry) :
    a ∈ collect xs seen ↔ a ∈ seen ∨ a ∈ xs := by
  induction xs generalizing seen with
  | nil => simp [collect]
  | cons b xs ih =>
    unfold collect at *
    rw [List.foldl_cons, ih]
    split <;> simp_all <;> grind

/-- A source is inserted at most once. -/
theorem distinct_collect (xs seen : List Entry) (h : seen.Nodup) :
    (collect xs seen).Nodup := by
  unfold collect
  induction xs generalizing seen with
  | nil => exact h
  | cons b xs ih =>
    rw [List.foldl_cons]
    apply ih
    split
    · exact h
    · simp_all [List.nodup_append]; grind

/-- Discarding other opcodes commutes with the first-use scan. -/
private theorem filter_collect (p : Entry → Bool) (xs seen : List Entry) :
    (collect xs seen).filter p = collect (xs.filter p) (seen.filter p) := by
  induction xs generalizing seen with
  | nil => rfl
  | cons b xs ih =>
    unfold collect at *
    rw [List.foldl_cons, ih]
    by_cases hp : p b <;> by_cases hm : b ∈ seen <;> simp [hp, hm]

/-- The unpadded class scan for one opcode. -/
def catalog (op : MOpcode) := collect (op.columnClasses 0 op.integerClass.logicalBits)

/-- Every view in the class uses the operand width of the opcode. -/
theorem class_width_eq (op : MOpcode) : op.integerClass.width = op.width := by
  unfold MOpcode.integerClass
  cases op.shape <;> rfl

/-- Looking up a column by its offset agrees with concatenating the views in order.
The default empty list accounts for padding after the last view. -/
theorem source_reads_eq (op : MOpcode) (col : ℕ) :
    op.sourceReads col = ((op.integerClass.views.flatMap fun view =>
      (List.range (view.bitWidth op.width)).map (view.sourceReads op.width))[col]?).getD [] := by
  simp only [MOpcode.sourceReads, IntegerClass.viewOffset, class_width_eq]
  generalize op.integerClass.views = views
  induction views generalizing col with
  | nil => rfl
  | cons view views ih =>
    rw [List.zipIdx_cons', List.flatMap_cons, List.flatMap_map, List.flatMap_cons]
    simp only [List.take_zero, List.map_nil, List.sum_nil, Nat.zero_le, ↓reduceIte,
      Nat.sub_zero, Prod.map, id_eq, List.take_succ_cons, List.map_cons,
      List.sum_cons]
    by_cases low : col < view.bitWidth op.width
    · rw [List.getElem?_append_left (by simpa using low), List.getElem?_map,
        List.getElem?_range low, List.flatMap_eq_nil_iff.mpr]
      · simp
      · intro entry _
        exact ite_eq_right (by omega)
    · rw [List.getElem?_append_right (by simpa using Nat.le_of_not_lt low),
        List.length_map, List.length_range, ← ih]
      have empty : view.sourceReads op.width col = [] := ite_eq_right low
      rw [empty, List.nil_append]
      apply List.flatMap_congr
      rintro ⟨kind, index⟩ _
      simp only [Nat.sub_sub, Nat.le_sub_iff_add_le' (Nat.le_of_not_lt low)]

/-- Scanning the views in order visits exactly the unpadded logical columns. -/
theorem catalog_views (op : MOpcode) :
    catalog op = collect ((op.integerClass.views.flatMap fun view =>
      (List.range (view.bitWidth op.width)).map (view.sourceReads op.width)).flatten.map
        fun read => (op, read.1)) := by
  let columns := op.integerClass.views.flatMap fun view =>
    (List.range (view.bitWidth op.width)).map (view.sourceReads op.width)
  have scan : (List.range op.integerClass.logicalBits).map op.sourceReads = columns := by
    apply List.ext_getElem
    · simp [columns, List.length_flatMap, IntegerClass.logicalBits, class_width_eq]
    intro i _ bound
    rw [List.getElem_map, List.getElem_range, source_reads_eq, List.getElem?_eq_getElem bound]
    rfl
  change _ = collect (columns.flatten.map _)
  rw [← scan]
  simp only [catalog, MOpcode.columnClasses, Nat.zero_add, List.map_flatten, List.map_map,
    Function.comp_def, List.flatMap_def]

/-- Padded columns are silent and the split mask leaves first uses unchanged. -/
private theorem catalog_parts (op : MOpcode) (split : Bool) :
    collect ((classParts op.integerClass.logicalBits split).flatMap fun pair =>
          op.columnClasses pair.1 (2 ^ pair.2)) = catalog op := by
  unfold catalog
  apply congrArg (fun entries => collect entries)
  cases split with
  | true =>
    have ranges := congrArg (List.flatMap fun col =>
      (op.sourceReads col).map fun read => (op, read.1)) (dyadic_ranges op.integerClass.logicalBits)
    simpa only [classParts, dyadicRanges, ↓reduceIte, List.flatMap_map, List.flatMap_assoc,
      Function.comp_def, MOpcode.columnClasses, Nat.zero_add] using ranges
  | false =>
    have padded (n : ℕ) (large : op.integerClass.logicalBits ≤ n) :
        op.columnClasses 0 n = op.columnClasses 0 op.integerClass.logicalBits := by
      obtain ⟨extra, rfl⟩ := Nat.exists_eq_add_of_le large
      simp only [MOpcode.columnClasses, List.range_add, List.flatMap_append, Nat.zero_add]
      rw [List.flatMap_map, (List.flatMap_eq_nil_iff (l := List.range extra)).mpr ?_, List.append_nil]
      intro i _
      rw [source_reads_eq, List.getElem?_eq_none]
      · rfl
      · simp [List.length_flatMap, IntegerClass.logicalBits, class_width_eq]
    simpa [classParts] using padded _ (Nat.le_pow_clog (by decide : 1 < 2) _)

/-- The source list has one occurrence of each source. -/
theorem original_nodup (l : MLayout) : l.originalClasses.Nodup := by
  unfold MLayout.originalClasses
  dsimp only
  rw [← collect]
  exact distinct_collect _ _ (by simp)

/-- The sparse class domains have unique opcode keys.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::m_blocks` -/
theorem keys {l : MLayout} (_ha : l.Admitted) : (l.classBlocks.map Block.opcode).Nodup := class_keys _

/-- Filtering a column scan leaves precisely the sources of the owning opcode. -/
private theorem filter_columns (op other : MOpcode) (start width : ℕ) :
    ((op.columnClasses start width).filter (fun entry => decide (entry.1 = other))) =
      if op = other then op.columnClasses start width else [] := by
  by_cases h : op = other <;>
    simp [MOpcode.columnClasses, List.filter_flatMap, List.filter_map, Function.comp_def, h]

/-- An earlier span of the same opcode contributes at least one rank.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::rank_start` -/
private theorem rank_pos {l : MLayout} {rs : List Rectangle} (hp : l.placement = .perClass rs)
    {i j : ℕ} {a b : Block} (left : l.blocks[i]? = some a) (right : l.blocks[j]? = some b)
    (same : a.opcode = b.opcode) (lt : i < j) : 0 < l.rankStarts.getD j 0 := by
  have mem : a ∈ l.blocks.take j := List.mem_iff_getElem?.mpr ⟨i, by
    rw [List.getElem?_take, ite_eq_left lt, left]⟩
  have hit : a ∈ (l.blocks.take j).filter (fun prior => prior.opcode == b.opcode) :=
    List.mem_filter.mpr ⟨mem, beq_iff_eq.mpr same⟩
  simp [MLayout.rankStarts, hp, List.getD_eq_getElem?_getD, List.getElem?_map,
    List.getElem?_zipIdx, right]
  exact (show 0 < 2 ^ a.logCapacity by positivity).trans_le
    (List.single_le_sum (fun _ _ => Nat.zero_le _) _ (List.mem_map.mpr ⟨a, hit, rfl⟩))

/-- Only the span starting at rank zero contributes to the class catalogue.
`crates/binary-jolt-verifier/src/bitz/leaves/compile/sizes.rs::original_sizes` -/
theorem by_opcode {l : MLayout} (ha : l.Admitted) {b : Block} (hb : b ∈ l.blocks) :
    l.originalClasses.filter (fun entry => decide (entry.1 = b.opcode)) = catalog b.opcode := by
  have nd := keys ha
  unfold MLayout.originalClasses
  cases hp : l.placement with
  | perClass rs =>
    obtain ⟨i, first, get, same, zero⟩ := first_block (l := l)
      (List.mem_map_of_mem (f := Block.opcode) hb)
    obtain ⟨split, localEq⟩ := local_parts hp ha get
    rw [same] at localEq
    have scan (rects : List Rectangle) :
        (((rects.filter fun r => l.rankStarts.getD r.block 0 == 0).flatMap fun r =>
          match l.blocks[r.block]? with
          | none => []
          | some a => a.opcode.columnClasses r.firstBit (2 ^ r.logWidth)).filter
            (fun entry => decide (entry.1 = b.opcode))) =
          (partsOf i rects).flatMap fun p => b.opcode.columnClasses p.1 (2 ^ p.2) := by
      induction rects with
      | nil => rfl
      | cons r rects ih =>
        unfold partsOf at *
        simp only [List.filter_cons, beq_iff_eq, decide_eq_true_eq]
        by_cases eq : r.block = i
        · simp only [eq, zero, ↓reduceIte, List.flatMap_cons, List.filter_append, get,
            filter_columns, same, List.map_cons, ih]
        by_cases start : l.rankStarts.getD r.block 0 = 0
        · have ne : ∀ a, l.blocks[r.block]? = some a → a.opcode ≠ b.opcode := by
            intro a h e
            rcases lt_or_gt_of_ne eq with lt | gt
            · exact (rank_pos hp h get (e.trans same.symm) lt).ne' zero
            · exact (rank_pos hp get h (same.trans e.symm) gt).ne' start
          cases found : l.blocks[r.block]? with
          | none => simp only [eq, start, found, ↓reduceIte, List.flatMap_cons, List.nil_append, ih]
          | some a => simp only [eq, start, found, ↓reduceIte, List.flatMap_cons, List.filter_append,
              filter_columns, ne _ found, List.nil_append, ih]
        · simp only [start, eq, ↓reduceIte, ih]
    dsimp only
    rw [← collect, filter_collect]
    erw [scan rs, localEq]
    exact catalog_parts _ _
  | shared w ts =>
    rw [← (shared_geometry hp ha).1] at nd
    have only (bs : List Block) (hnd : (bs.map Block.opcode).Nodup) (mem : b ∈ bs) :
        ((bs.flatMap fun a => a.opcode.columnClasses 0 a.opcode.integerClass.logicalBits).filter
          fun entry => decide (entry.1 = b.opcode)) =
          b.opcode.columnClasses 0 b.opcode.integerClass.logicalBits := by
      induction bs with
      | nil => contradiction
      | cons a bs ih =>
        obtain ⟨out, tail⟩ := List.nodup_cons.mp hnd
        rw [List.flatMap_cons, List.filter_append, filter_columns]
        rcases List.mem_cons.mp mem with rfl | mem
        · rw [List.filter_flatMap, List.flatMap_eq_nil_iff.mpr]
          · simp
          intro c hc
          rw [filter_columns, ite_eq_right]
          exact fun e => out (List.mem_map.mpr ⟨c, hc, e⟩)
        · have ne : a.opcode ≠ b.opcode := fun e => out (List.mem_map.mpr ⟨b, mem, e.symm⟩)
          rw [ite_eq_right ne, List.nil_append, ih tail mem]
    dsimp only
    rw [← collect, filter_collect, only _ nd hb]
    rfl

/-- Each class in the scan is backed by a block. -/
theorem owner (l : MLayout) {op : MOpcode} {src : LeafSource}
    (mem : (op, src) ∈ l.originalClasses) : ∃ b ∈ l.blocks, b.opcode = op := by
  have same (a : Block) (s w : ℕ) (h : (op, src) ∈ a.opcode.columnClasses s w) :
      a.opcode = op := by
    obtain ⟨_, _, h⟩ := List.mem_flatMap.mp h
    obtain ⟨_, _, eq⟩ := List.mem_map.mp h
    exact (Prod.mk.inj eq).1
  unfold MLayout.originalClasses at mem
  dsimp only at mem
  rw [← collect, mem_collect] at mem
  have h := mem.resolve_left (by simp)
  split at h
  · obtain ⟨r, _, h⟩ := List.mem_flatMap.mp h
    split at h
    · contradiction
    next b get => exact ⟨b, List.mem_iff_getElem?.mpr ⟨_, get⟩, same _ _ _ h⟩
  · obtain ⟨b, hb, h⟩ := List.mem_flatMap.mp h
    exact ⟨b, hb, same _ _ _ h⟩

/-- A live opcode has a block in either placement. -/
theorem present {l : MLayout} (ha : l.Admitted) {op : MOpcode} (h : l.counts op ≠ 0) :
    ∃ b ∈ l.blocks, b.opcode = op := by
  obtain ⟨_, _, slot⟩ := live_slot ha (Nat.pos_of_ne_zero h)
  exact List.mem_map.mp (slot_class ha slot)

/-- A logical read occurs in the catalog of its block. -/
theorem original_mem {l : MLayout} (ha : l.Admitted) {b : Block} (hb : b ∈ l.blocks)
    {col bit : ℕ} {src : LeafSource} (hc : col < b.opcode.integerClass.logicalBits)
    (read : (src, bit) ∈ b.opcode.sourceReads col) :
    (b.opcode, src) ∈ l.originalClasses := by
  have mem : (b.opcode, src) ∈ catalog b.opcode := by
    rw [catalog, mem_collect]
    exact Or.inr (List.mem_flatMap.mpr ⟨col, List.mem_range.mpr hc,
      List.mem_map.mpr ⟨(src, bit), by simpa using read, rfl⟩⟩)
  rw [← by_opcode ha hb] at mem
  exact (List.mem_filter.mp mem).1

/-- An admitted layout has a block. A positive capacity reserves a P1 rank span, and each
live class has a shared block.
`crates/binary-jolt-arith/src/family/capacity/slots.rs::SlotSpans::new`,
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::from_shared` -/
theorem block_exists {l : MLayout} (ha : l.Admitted) : ∃ b, b ∈ l.blocks := by
  obtain ⟨op, pos⟩ := ha.2.1.1
  have mem : op ∈ l.classBlocks.map Block.opcode := by
    simp [MLayout.classBlocks, Function.comp_def, pos, catalog_mem]
  obtain ⟨b, hb, _⟩ := List.mem_map.mp ((class_opcodes ha op).mpr mem)
  exact ⟨b, hb⟩

/-- Every admitted layout contains a first-operand class. -/
theorem nonempty {l : MLayout} (ha : l.Admitted) : 0 < l.originalClasses.length := by
  obtain ⟨b, hb⟩ := block_exists ha
  have read (o : MOpcode) : 0 < o.integerClass.logicalBits ∧
      (LeafSource.column (.word .rs1), 0) ∈ o.sourceReads 0 := by
    rcases o with o | o <;> cases o <;> decide
  exact List.length_pos_of_mem (original_mem ha hb (read _).1 (read _).2)

/-- The ordinal domain of the original splits has no dummy element. -/
theorem piece_count {p : SparsePlan} (h : p.Admitted) :
    p.leafSources.pieceCount = p.layout.originalClasses.length := by
  have := nonempty h.1
  change p.layout.originalClasses.length.pred + 1 = _
  exact Nat.succ_pred_eq_of_pos this

/-- Forget the ordinal of a decoder source. -/
def partOf : Entry → Option DecoderPart
  | (_, .decoder part) => some part
  | _ => none

/-- The decoder uses exactly two sources in the signed remainder classes. -/
private theorem catalog_decoder (op : MOpcode) :
    (catalog op).filterMap partOf =
      if SparseShape.hasDecoder op then [.quotient, .gap] else [] := by
  rw [catalog_views]
  rcases op with op | op <;> cases op <;> decide +kernel

/-- Numbering the sources before projection preserves the order within a block.
`crates/binary-jolt-verifier/src/bitz/leaves/compile/sizes.rs::original_sizes` -/
theorem parts {p : SparsePlan} (ha : p.Admitted) {b : Block} (hb : b ∈ p.layout.classBlocks) :
    (p.shape.piecesOf b.opcode).map DecoderSource.part =
      if SparseShape.hasDecoder b.opcode then [.quotient, .gap] else [] := by
  obtain ⟨span, hs, eq⟩ := List.mem_map.mp ((class_opcodes ha.1 b.opcode).mpr
    (List.mem_map_of_mem (f := Block.opcode) hb))
  have scan := by_opcode ha.1 hs
  rw [eq] at scan
  rw [← catalog_decoder, ← scan]
  change ((p.layout.decoderInventory.filter _).map _) = _
  unfold MLayout.decoderInventory
  generalize p.layout.originalClasses = xs
  generalize 0 = start
  induction xs generalizing start with
  | nil => rfl
  | cons e xs ih =>
    rcases e with ⟨op, _ | part⟩ <;> by_cases eq : op = b.opcode <;>
      simp [List.zipIdx_cons, List.filterMap_cons, partOf, eq, ih]

/-- An inventory entry remembers the index of the class before filtering. -/
theorem decoder_get (l : MLayout) {d : DecoderSource} (hd : d ∈ l.decoderInventory) :
    l.originalClasses[d.piece]? = some (d.opcode, .decoder d.part) := by
  obtain ⟨⟨⟨op, src⟩, i⟩, hi, eq⟩ := List.mem_filterMap.mp hd
  have get : l.originalClasses[i]? = some (op, src) := by
    obtain ⟨_, len, he⟩ := List.mem_zipIdx hi
    simp only [Nat.zero_add, Nat.sub_zero] at len he
    rw [List.getElem?_eq_getElem len, ← he]
  cases src with
  | column => contradiction
  | decoder part =>
    cases eq
    exact get

/-- Planned decoder entries always have an owning signed remainder block.
`crates/binary-jolt-verifier/src/bitz/leaves/compile/sizes.rs::original_sizes` -/
theorem decoder_owner {p : SparsePlan} (ha : p.Admitted) {d : DecoderSource}
    (hd : d ∈ p.shape.decoderPieces) :
    SparseShape.hasDecoder d.opcode ∧ ∃ b ∈ p.shape.blocks, b.opcode = d.opcode := by
  obtain ⟨b, hb, eq⟩ := owner _ (List.mem_iff_getElem?.mpr ⟨_, decoder_get p.layout hd⟩)
  obtain ⟨c, hc, ce⟩ := List.mem_map.mp ((class_opcodes ha.1 d.opcode).mp
    (List.mem_map.mpr ⟨b, hb, eq⟩))
  refine ⟨?_, c, hc, ce⟩
  have h := parts ha hc
  rw [ce] at h
  have mem : d.part ∈ (p.shape.piecesOf d.opcode).map DecoderSource.part :=
    List.mem_map.mpr ⟨d, List.mem_filter.mpr ⟨hd, by simp⟩, rfl⟩
  rw [h] at mem
  split at mem
  · assumption
  · contradiction

end BinaryJoltQed.Piop.Integer.Records.LeafProof
