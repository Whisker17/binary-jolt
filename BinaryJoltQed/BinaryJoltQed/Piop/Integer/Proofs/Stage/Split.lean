import BinaryJoltQed.Piop.Integer.Proofs.Stage.Reads

/-!
# Reconstruction of a weighted logical vector

The live source values and the public contribution of the padding slots sum to
the weighted evaluation of the logical bits.
-/

namespace BinaryJoltQed.Piop.Integer.StageProof

open Records Verifier.Transcript

/-- A successful per-class address lookup identifies both the block and its rectangle. -/
private theorem locate {l : MLayout} {rs : List Rectangle} (placement : l.placement = .perClass rs)
    {s c p : ℕ} (pos : l.bitPosition s c = some p) :
    ∃ r ∈ rs, ∃ b, l.blocks[r.block]? = some b ∧
      l.slotRecord s = some (b.opcode, l.rankStarts.getD r.block 0 + (s - b.offset)) ∧
      b.offset ≤ s ∧ r.firstBit ≤ c ∧ c < r.firstBit + 2 ^ r.logWidth ∧
      p = r.offset + (c - r.firstBit + 2 ^ r.logWidth * (s - b.offset)) ∧
      (r.offset ≤ p ∧ p < r.offset + 2 ^ rectangleLogSize l.blocks r) := by
  unfold MLayout.bitPosition at pos
  simp only [placement] at pos
  split at pos
  · contradiction
  rename_i i hi
  split at pos
  · contradiction
  rename_i b hb
  obtain ⟨r, hr, rfl⟩ := Option.map_eq_some_iff.mp pos
  have h := List.find?_some hr
  simp only [decide_eq_true_eq] at h
  obtain ⟨rfl, low, high⟩ := h
  obtain ⟨bound, found, _⟩ := List.findIdx?_eq_some_iff_getElem.mp hi
  rw [List.getElem?_eq_getElem bound] at hb
  cases hb
  simp only [decide_eq_true_eq] at found
  obtain ⟨start, stop⟩ := found
  refine ⟨r, List.mem_of_find?_eq_some hr, _, List.getElem?_eq_getElem bound, ?_,
    start, low, high, Nat.add_assoc .., ?_⟩
  · simp only [MLayout.slotRecord, placement, hi, Option.bind_some,
      List.getElem?_eq_getElem bound, Option.map_some]
  · simp only [rectangleLogSize, List.getElem?_eq_getElem bound, Option.map_some, Option.getD_some,
      pow_add]
    have stop' := Nat.mul_le_mul_left (2 ^ r.logWidth)
      (show s - l.blocks[r.block].offset + 1 ≤ 2 ^ l.blocks[r.block].logCapacity by omega)
    rw [Nat.mul_succ] at stop'
    omega

/-- Every primitive read at an allocated logical column appears in the catalogue.
`crates/binary-jolt-verifier/src/bitz/leaves/compile/sizes.rs::original_sizes` -/
private theorem covered (plan : ConfiguredLayout) {s c p : ℕ} {op : MOpcode} {j : ℕ}
    (slot : plan.layout.slotRecord s = some (op, j)) (pos : plan.layout.bitPosition s c = some p)
    {reads : List Read} (column : (columnReads op)[c]? = some reads)
    {term : Read} (mem : term ∈ reads) : (op, term.1) ∈ sourceOrder plan.layout := by
  unfold sourceOrder
  simp only [List.mem_reverse, List.mem_dedup]
  cases hp : plan.layout.placement with
  | perClass rs =>
    have low := (List.getElem?_eq_some_iff.mp column).choose
    rw [column_count] at low
    obtain ⟨r, hr, first, b, hb, opcode, start, stop⟩ :=
      LayoutProof.first_rectangle hp plan.admitted (LayoutProof.slot_class plan.admitted slot) low
    refine List.mem_flatMap.mpr ⟨r, List.mem_filter.mpr ⟨hr, beq_iff_eq.mpr first⟩, ?_⟩
    simp only [hb, opcode]
    refine List.mem_map.mpr ⟨term, List.mem_flatten.mpr ⟨reads, ?_, mem⟩, rfl⟩
    refine List.mem_iff_getElem?.mpr ⟨c - r.firstBit, ?_⟩
    rw [List.getElem?_take, ite_eq_left (by omega), List.getElem?_drop,
      Nat.add_sub_of_le start, column]
  | shared w ts =>
    obtain ⟨blocks, tiles, _⟩ := LayoutProof.shared_geometry hp plan.admitted
    simp only [MLayout.slotRecord, hp] at slot
    obtain ⟨tile, ht, eq⟩ := Option.map_eq_some_iff.mp slot
    cases eq
    obtain ⟨block, member, opcode⟩ := List.mem_map.mp
      (LayoutProof.tile_block plan.admitted blocks tiles (List.mem_of_find?_eq_some ht))
    refine List.mem_flatMap.mpr ⟨block, member, ?_⟩
    rw [opcode]
    refine List.mem_map.mpr ⟨term, List.mem_flatten.mpr ⟨reads, ?_, mem⟩, rfl⟩
    have low := (List.getElem?_eq_some_iff.mp column).choose
    rw [column_count] at low
    exact List.mem_iff_getElem?.mpr ⟨c, by simpa [List.getElem?_take, low] using column⟩

variable (stage : IntegerStage) (records : MOpcode → ℕ → MRecord)
    (weight : Fin (2 ^ stage.plan.system.logBits) → F128)

/-- Each read occurs at a unique catalogue index, even when several columns use it. -/
private theorem piece_sum {op : MOpcode} {t : Read}
    (present : (op, t.1) ∈ sourceOrder stage.plan.layout) (j : ℕ) :
    (∑ i, if op = (stage.catalogue.entry i).1 then
      if t.1 = (stage.catalogue.entry i).2 then
        readValue (records op j) op.width t else 0 else 0) =
    readValue (records op j) op.width t := by
  have inj : Function.Injective stage.catalogue.entry := by
    rw [← List.nodup_ofFn, stage.catalogue.order, sourceOrder]
    rw [List.nodup_reverse]
    exact List.nodup_dedup _
  rw [← stage.catalogue.order, List.mem_ofFn] at present
  obtain ⟨k, hk⟩ := present
  have pair (i) : op = (stage.catalogue.entry i).1 ∧ t.1 = (stage.catalogue.entry i).2 ↔ k = i := by
    rw [← inj.eq_iff, hk, Prod.ext_iff]
  simp only [← ite_and, pair, Finset.sum_ite_eq, Finset.mem_univ, ↓reduceIte]

/-- The sum of live pieces selects each primitive read of each allocated column. -/
private theorem live_slot (s : Fin (2 ^ stage.plan.layout.logSlots)) (op : MOpcode) (j : ℕ)
    (slot : stage.plan.layout.slotRecord s = some (op, j)) :
    (∑ i, if op = (stage.catalogue.entry i).1 then
      ((columnReads op).zipIdx.map fun col =>
        columnWeight stage.plan weight s col.2 *
          (col.1.map fun t => if t.1 = (stage.catalogue.entry i).2 then
            readValue (records op j) op.width t else 0).sum).sum else 0) =
    ∑ c ∈ Finset.range op.integerClass.logicalBits,
      columnWeight stage.plan weight s c * bitValue ((records op j).logicalBit op c) := by
  let cols := columnReads op
  have distribute {α : Type} (l : List α) (p : Prop) [Decidable p] (f : α → F128) :
      (if p then (l.map f).sum else 0) = (l.map fun a => if p then f a else 0).sum := by
    by_cases h : p <;> simp [h]
  simp only [distribute, ← mul_ite_zero, sum_list, ← Finset.mul_sum]
  rw [← column_count, ← Fin.sum_univ_eq_sum_range
    (fun c => columnWeight stage.plan weight s c * bitValue ((records op j).logicalBit op c))]
  have zip : cols.zipIdx = List.ofFn fun c : Fin cols.length => (cols[c], c.val) := by
    apply List.ext_getElem <;> simp [List.getElem_zipIdx]
  rw [zip, List.map_ofFn, List.sum_ofFn]
  refine Finset.sum_congr rfl fun c _ => ?_
  dsimp only [Function.comp_def, cols]
  rw [column_value, List.getElem?_eq_getElem c.isLt]
  by_cases nonzero : columnWeight stage.plan weight s c = 0
  · rw [nonzero, zero_mul, zero_mul]
  obtain ⟨p, pos⟩ := Option.ne_none_iff_exists'.mp (show stage.plan.layout.bitPosition s c ≠ none by
    intro absent
    simp [columnWeight, absent] at nonzero)
  apply congrArg (_ * ·)
  apply congrArg List.sum
  refine List.map_congr_left fun t ht => ?_
  exact piece_sum stage records (covered stage.plan slot pos (List.getElem?_eq_getElem c.isLt) ht) j

/-- An address gets mass only from the logical column placed there. -/
private def mass (s c : ℕ) (i : Fin (2 ^ stage.plan.system.logBits)) : F128 :=
  if stage.plan.layout.bitPosition s c = some i.val then
    weight i * bitValue (stage.plan.layout.slotBit records s c) else 0

/-- A set bit of the logical vector has exactly one set preimage. -/
private theorem mass_at (i : Fin (2 ^ stage.plan.system.logBits)) :
    weight i * bitValue (stage.plan.bitsOf records i) =
      ∑ s : Fin (2 ^ stage.plan.layout.logSlots),
        match stage.plan.layout.slotRecord s with
        | none => 0
        | some (op, _) => ∑ c ∈ Finset.range op.integerClass.logicalBits, mass stage records weight s c i := by
  classical
  have origin : stage.plan.bitsOf records i = true ↔
      ∃ s < 2 ^ stage.plan.layout.logSlots, ∃ c, stage.plan.layout.bitPosition s c = some i.val ∧
        stage.plan.layout.slotBit records s c = true := decide_eq_true_iff
  by_cases set : stage.plan.bitsOf records i = true
  · obtain ⟨s, bound, c, pos, bit⟩ := origin.mp set
    rw [Finset.sum_eq_single (⟨s, bound⟩ : Fin _)]
    · cases slot : stage.plan.layout.slotRecord s with
      | none => simp [MLayout.slotBit, slot] at bit
      | some pair =>
        obtain ⟨op, j⟩ := pair
        have low : c < op.integerClass.logicalBits := by
          by_contra! high
          rw [← column_count] at high
          have zero := column_value (recordAt stage.plan.layout.counts records op j) op c
          simp [MLayout.slotBit, slot] at bit
          simp [bit, List.getElem?_eq_none high, bitValue] at zero
        dsimp only
        rw [Finset.sum_eq_single c]
        · simp [mass, pos, set, bit]
        · intro d _ ne
          exact ite_eq_right (fun h => ne (LayoutProof.position_injective stage.plan.admitted h pos).2)
        · simp [low]
    · intro t _ ne
      split
      · rfl
      · exact Finset.sum_eq_zero fun d _ => ite_eq_right
          (fun h => ne (Fin.ext (LayoutProof.position_injective stage.plan.admitted h pos).1))
    · simp
  · rw [bitValue, ite_eq_right set, mul_zero]
    symm
    refine Finset.sum_eq_zero fun s _ => ?_
    split
    · rfl
    · refine Finset.sum_eq_zero fun c _ => ?_
      unfold mass
      split
      · rename_i h
        have clear : ¬ stage.plan.layout.slotBit records s c = true :=
          fun hc => set (origin.mpr ⟨s, s.isLt, c, h, hc⟩)
        simp [bitValue, clear]
      · rfl

/-- Summing a column over addresses applies its weight or gives zero for an unused address. -/
private theorem mass_column (s c : ℕ) :
    (∑ i, mass stage records weight s c i) = columnWeight stage.plan weight s c *
      bitValue (stage.plan.layout.slotBit records s c) := by
  unfold mass columnWeight
  cases stage.plan.layout.bitPosition s c with
  | none => simp
  | some k =>
    by_cases bound : k < 2 ^ stage.plan.system.logBits
    · have eq (i : Fin (2 ^ stage.plan.system.logBits)) : k = i.val ↔ (⟨k, bound⟩ : Fin _) = i :=
        by rw [Fin.ext_iff]
      simp [bound, eq]
    · have ne (i : Fin (2 ^ stage.plan.system.logBits)) : k ≠ i.val := by omega
      simp [ne, bound]

/-- Reindex by slot, using the public constant exactly for the dummy suffix. -/
theorem reconstruct : SourceSplitReconstructs := by
  intro st rs w
  dsimp only
  simp_rw [primitive st rs w, mass_at st rs w]
  dsimp only [SourceCatalogue.binding, paddingValue, sourceSum]
  rw [Finset.sum_comm, Finset.sum_comm (s := Finset.univ (α := Fin st.sources.pieceCount)),
    ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun s _ => ?_
  cases slot : st.plan.layout.slotRecord s with
  | none => simp
  | some pair =>
    obtain ⟨op, j⟩ := pair
    dsimp only
    rw [Finset.sum_comm]
    simp only [mass_column, MLayout.slotBit, slot]
    by_cases live : j < st.plan.layout.counts op
    · simp only [live, and_true, ↓reduceIte, zero_add, recordAt]
      symm
      refine Eq.trans ?_ (live_slot st rs w s op j slot)
      refine Finset.sum_congr rfl fun i _ => ?_
      generalize st.catalogue.entry i = entry
      obtain ⟨o, src⟩ := entry
      by_cases same : op = o
      · subst o
        simp only [↓reduceIte, readValue]
        apply congrArg List.sum
        refine List.map_congr_left fun col _ => congrArg (_ * ·) ?_
        apply congrArg List.sum
        refine List.map_congr_left fun t _ => ?_
        split <;> simp_all only
      · simp [same]
    · simp [live, recordAt]

end BinaryJoltQed.Piop.Integer.StageProof
