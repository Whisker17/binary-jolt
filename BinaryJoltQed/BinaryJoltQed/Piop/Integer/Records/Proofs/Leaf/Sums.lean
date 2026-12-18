import BinaryJoltQed.Piop.Integer.Records.Proofs.Leaf.Bits

/-!
# Changing the split coordinates of the original claims

The corrections to native and advice claims cancel in pairs, leaving only the public padding in
the change to the total.
-/

noncomputable section
namespace BinaryJoltQed.Piop.Integer.Records.LeafProof

open LayoutProof
variable {p : SparsePlan} (h : p.Admitted) (t : LeafTranscript p) (o : SparseOracle)

/-- The contribution of a logical bit to its primary class. -/
def logicalTerm (e : Entry) (s : ℕ) (r : MRecord) (col : ℕ) :=
  if (e.1.sourceReads col).head?.map Prod.fst = some e.2 then
    t.slotWeight s col * boolField (r.logicalBit e.1 col) else 0

/-- The logical sum over the slots owned by one opcode. -/
def logicalTotal (e : Entry) :=
  ∑ s ∈ Finset.range (2 ^ p.layout.logSlots),
    match p.layout.slotRecord s with
    | none => 0
    | some (op, i) => if op = e.1 then
        ∑ col ∈ Finset.range e.1.integerClass.logicalBits,
          logicalTerm t e s (recordAt p.layout.counts o.records op i) col
      else 0

/-- The physical sum uses only live records. -/
def physicalTotal (e : Entry) :=
  ∑ i ∈ Finset.range (p.layout.counts e.1), ∑ b ∈ Finset.range 64,
    p.originalWeight t.claims e.1 e.2 i b * raw o e.1 i e.2 b

/-- The correction for the public dummy suffix and signed-division complement. -/
def adjust (e : Entry) :=
  t.padding e.1 e.2 + if receives e.2 then t.signTransfer o e.1 else 0

include h

/-- The bit-vector sum of a claim can be indexed by occupied logical cells. -/
private theorem cell_sum (f : Fin (2 ^ p.layout.logBits) → SparseField) :
    (∑ x, f x * bitValue (p.layout.logicalVector o.records x)) =
    ∑ s ∈ Finset.range (2 ^ p.layout.logSlots),
      match p.layout.slotRecord s with
      | none => 0
      | some (op, i) =>
          ∑ col ∈ Finset.range op.integerClass.logicalBits,
            ∑ x, if p.layout.bitPosition s col = some x.val then
              f x * boolField ((recordAt p.layout.counts o.records op i).logicalBit op col)
            else 0 := by
  classical
  let g := fun (x : Fin (2 ^ p.layout.logBits)) s =>
    match p.layout.slotRecord s with
    | none => 0
    | some (op, i) =>
      ∑ col ∈ Finset.range op.integerClass.logicalBits,
        if p.layout.bitPosition s col = some x.val then
          f x * boolField ((recordAt p.layout.counts o.records op i).logicalBit op col) else 0
  refine Eq.trans (b := ∑ x, ∑ s ∈ Finset.range (2 ^ p.layout.logSlots), g x s) ?_ ?_
  · apply Finset.sum_congr rfl
    intro x _
    cases bit : p.layout.logicalVector o.records x with
    | false =>
      simp only [bitValue, Bool.false_eq_true, ↓reduceIte, mul_zero]
      symm
      apply Finset.sum_eq_zero
      intro s hs
      unfold g
      cases get : p.layout.slotRecord s with
      | none => rfl
      | some pair =>
        obtain ⟨op,i⟩ := pair
        apply Finset.sum_eq_zero
        intro c hc
        split
        · next pos =>
            have read := mLayout_projectBit_logicalVector _ h.1 o.records s op i
              (Finset.mem_range.mp hs) get c (Finset.mem_range.mp hc)
            simp only [MLayout.projectBit, pos, x.isLt, ↓reduceDIte, bit] at read
            simp [← read, boolField]
        · rfl
    | true =>
      have witness := bit
      rw [MLayout.logicalVector, decide_eq_true_eq] at witness
      obtain ⟨s, hs, c, pos, val⟩ := witness
      unfold MLayout.slotBit at val
      split at val
      · contradiction
      next op i get =>
        have hc : c < op.integerClass.logicalBits := by
          by_contra! le
          have small := (packed_bits op (recordAt p.layout.counts o.records op i)).1
          exact Bool.false_ne_true ((Nat.testBit_lt_two_pow
            (small.trans_le (Nat.pow_le_pow_right (by decide) le))).symm.trans val)
        rw [Finset.sum_eq_single_of_mem s (Finset.mem_range.mpr hs)]
        · simp only [g, get]
          rw [Finset.sum_eq_single_of_mem c (Finset.mem_range.mpr hc)]
          · simp [pos, val, bitValue, boolField]
          · intro j _ ne
            exact ite_eq_right fun eq => ne (position_injective h.1 eq pos).2
        · intro j _ ne
          unfold g
          split
          · rfl
          · exact Finset.sum_eq_zero fun _ _ => ite_eq_right fun eq =>
              ne (position_injective h.1 eq pos).1
  · rw [Finset.sum_comm]
    apply Finset.sum_congr rfl
    intro s _
    unfold g
    cases p.layout.slotRecord s with
    | none => simp
    | some pair => cases pair; exact Finset.sum_comm

/-- A successful source lookup is equivalent to the primary-class test on a placed bit. -/
private theorem primary_iff {s i col pos : ℕ} {op : MOpcode} {e : Entry}
    {k : Fin p.leafSources.pieceCount} (entry : p.layout.originalClasses[k.val]? = some e)
    (hs : s < 2 ^ p.layout.logSlots) (get : p.layout.slotRecord s = some (op, i))
    (hc : col < op.integerClass.logicalBits) (hp : p.layout.bitPosition s col = some pos)
    (hpos : pos < 2 ^ p.layout.logBits) :
    p.leafSources.pieceOf ⟨pos, hpos⟩ = k ↔
      op = e.1 ∧ (op.sourceReads col).head?.map Prod.fst = some e.2 := by
  obtain ⟨⟨src, b⟩, tail, eq⟩ := List.exists_cons_of_ne_nil (read_facts op col hc).2.1
  obtain ⟨a, ha, he⟩ := List.mem_map.mp (slot_class h.1 get)
  subst op
  have mem := original_mem h.1 ha hc (src := src) (bit := b) (by simp [eq])
  have lt := List.idxOf_lt_length_iff.mpr mem
  rw [primary h hs get hc hp hpos (src := src) (by simp [eq]), Fin.ext_iff, ordinal_val h lt]
  simp only [eq, List.head?_cons, Option.map_some, Option.some.injEq]
  constructor
  · intro he
    have same := List.getElem_idxOf lt
    have look := (List.getElem?_eq_getElem lt).trans (congrArg some same)
    rw [he, entry] at look
    exact Prod.mk.inj (Option.some.inj look).symm
  · rintro ⟨ho, hs⟩
    rw [ho, hs, Prod.mk.eta]
    exact idx_get (p := p) entry

/-- Reindexing the logical bit-vector claim gives the slot sum of its primary class. -/
theorem claim_total {e : Entry} {k : Fin p.leafSources.pieceCount}
    (entry : p.layout.originalClasses[k.val]? = some e) :
    (claimAt t k).Holds (p.layout.logicalVector o.records) ↔
      t.splits.1 k = logicalTotal t o e := by
  rw [LogicalClaim.Holds, cell_sum h o]
  apply iff_of_eq
  apply congrArg (Eq (t.splits.1 k))
  apply Finset.sum_congr rfl
  intro s hs
  cases get : p.layout.slotRecord s with
  | none => rfl
  | some pair =>
    obtain ⟨op, i⟩ := pair
    have cell (c : ℕ) (hc : c ∈ Finset.range op.integerClass.logicalBits) :
        (∑ x, if p.layout.bitPosition s c = some x.val then
          (claimAt t k).weight x * boolField ((recordAt p.layout.counts o.records op i).logicalBit op c)
          else 0) =
        if op = e.1 then logicalTerm t e s (recordAt p.layout.counts o.records op i) c else 0 := by
      obtain ⟨pos, lt, hp⟩ := position_exists h.1 (Finset.mem_range.mp hs) get (Finset.mem_range.mp hc)
      rw [Finset.sum_eq_single (⟨pos, lt⟩ : Fin (2 ^ p.layout.logBits))]
      · have iff := primary_iff h entry (Finset.mem_range.mp hs) get (Finset.mem_range.mp hc) hp lt
        by_cases same : op = e.1
        · subst op
          simp only [claimAt, hp, ↓reduceIte, iff, true_and, logicalTerm, LeafTranscript.slotWeight,
            weight, ite_mul, zero_mul]
        · simp [claimAt, hp, iff, same]
      · intro x _ ne
        exact ite_eq_right fun he => ne (Fin.ext (Option.some.inj (he.symm.trans hp)))
      · simp
    dsimp only
    rw [Finset.sum_congr rfl cell]
    by_cases same : op = e.1 <;> simp [same]

/-- Reorder physical contributions by slot and column, retaining the live-record guard. -/
theorem physical_slots (op : MOpcode) (src : LeafSource) :
    physicalTotal t o (op, src) =
      ∑ s ∈ Finset.range (2 ^ p.layout.logSlots),
        match p.layout.slotRecord s with
        | none => 0
        | some (owner, i) =>
          if owner = op ∧ i < p.layout.counts op then
            ∑ c ∈ Finset.range op.integerClass.logicalBits, t.slotWeight s c *
              ∑ b ∈ Finset.range 64,
                if (src, b) ∈ op.sourceReads c then raw o op i src b else 0
          else 0 := by
  simp only [physicalTotal, original h, Finset.sum_mul]
  simp_rw [show ∀ i, (∑ b ∈ Finset.range 64,
      ∑ s ∈ Finset.range (2 ^ p.layout.logSlots),
      (if p.layout.slotRecord s = some (op, i) then
        ∑ c ∈ Finset.range op.integerClass.logicalBits,
          if (src, b) ∈ op.sourceReads c then t.slotWeight s c else 0 else 0) *
          raw o op i src b) = _ from fun i => Finset.sum_comm]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro s _
  cases get : p.layout.slotRecord s with
  | none => simp
  | some pair =>
    obtain ⟨owner, j⟩ := pair
    by_cases ho : owner = op
    · subst owner
      rw [Finset.sum_comm]
      simp only [Option.some.injEq, Prod.mk.injEq, true_and, ite_mul, zero_mul,
        Finset.sum_ite_eq, Finset.mem_range]
      by_cases hj : j < p.layout.counts op
      · simp [hj, Finset.mul_sum, Finset.sum_mul, ite_mul, mul_ite]
        exact Finset.sum_comm
      · simp [hj]
    · simp [ho]

/-- The slot-wise correction converts the logical total to the physical one. -/
theorem change_total (op : MOpcode) (src : LeafSource) :
    logicalTotal t o (op, src) = physicalTotal t o (op, src) + adjust t o (op, src) := by
  rw [physical_slots h, adjust, LeafTranscript.padding, LeafTranscript.signTransfer]
  unfold logicalTotal
  dsimp only
  split
  · next hr =>
      rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
      apply Finset.sum_congr rfl
      intro s _
      cases get : p.layout.slotRecord s with
      | none => simp
      | some pair =>
        obtain ⟨owner, i⟩ := pair
        by_cases same : owner = op
        · subst owner
          by_cases live : i < p.layout.counts op
          · simp only [live, recordAt, ↓reduceIte, Nat.not_le.mpr live, and_self, and_false,
              zero_add, ← Finset.sum_add_distrib]
            apply Finset.sum_congr rfl
            intro c hc
            have eq := read_transfer o op i c (Finset.mem_range.mp hc) src
            rw [ite_eq_left hr] at eq
            have localEq := congrArg (t.slotWeight s c * ·) eq
            simp only [logicalTerm, cross, mul_add, mul_ite, mul_zero] at localEq ⊢
            rw [localEq]
            congr 1
            split <;> rename_i he <;> simp [he]
          · simp [live, Nat.le_of_not_lt live, recordAt, logicalTerm]
        · simp [same]
  · next hr =>
      rw [add_zero, ← Finset.sum_add_distrib]
      apply Finset.sum_congr rfl
      intro s _
      cases get : p.layout.slotRecord s with
      | none => simp
      | some pair =>
        obtain ⟨owner, i⟩ := pair
        by_cases same : owner = op
        · subst owner
          by_cases live : i < p.layout.counts op
          · simp only [live, recordAt, ↓reduceIte, Nat.not_le.mpr live, and_self, and_false, add_zero]
            apply Finset.sum_congr rfl
            intro c hc
            have eq := read_transfer o op i c (Finset.mem_range.mp hc) src
            rw [ite_eq_right hr, add_zero] at eq
            simpa only [logicalTerm, mul_ite, mul_zero] using congrArg (t.slotWeight s c * ·) eq
          · simp [live, Nat.le_of_not_lt live, recordAt, logicalTerm]
        · simp [same]

/-- The algebraic transfer has no effect on the decoder values. -/
theorem decoder_adjust {d : DecoderSource} (hd : d ∈ p.shape.decoderPieces) :
    adjust t o (d.opcode, .decoder d.part) = 0 := by
  simp only [adjust, receives, Bool.false_eq_true, ↓reduceIte, add_zero, LeafTranscript.padding]
  apply Finset.sum_eq_zero
  intro s _
  split
  · rfl
  · split
    · apply Finset.sum_eq_zero
      intro c hc
      split
      · next head =>
        rw [dummy_bit _ (decoder_owner h hd).1 _ c (Finset.mem_range.mp hc) head, mul_zero]
      · rfl
    · rfl

omit h in
/-- The adjustment at a split index depends only on its entry and the oracle. -/
theorem split_at {k : Fin p.leafSources.pieceCount} {e : Entry}
    (get : p.layout.originalClasses[k.val]? = some e) :
    (t.changeSplits o).splits.1 k = t.splits.1 k + adjust t o e := by
  rcases e with ⟨op, col | part⟩
  · cases col with
    | word w => cases w <;> simp [LeafTranscript.changeSplits, get, adjust, receives]
    | flag | position => simp [LeafTranscript.changeSplits, get, adjust, receives]
  · simp [LeafTranscript.changeSplits, get, adjust, receives]

/-- All first components of splits have class entries. -/
theorem entry_exists (k : Fin p.leafSources.pieceCount) :
    ∃ e, p.layout.originalClasses[k.val]? = some e :=
  ⟨_, List.getElem?_eq_getElem (k.isLt.trans_eq (piece_count h))⟩

/-- Adding the same correction twice cancels in the binary field. -/
theorem involution : (t.changeSplits o).changeSplits o = t := by
  have first : ((t.changeSplits o).changeSplits o).splits.1 = t.splits.1 := by
    funext k
    obtain ⟨e, get⟩ := entry_exists h k
    rw [split_at _ _ get, split_at _ _ get]
    change t.splits.1 k + adjust t o e + adjust t o e = _
    rw [add_assoc, CharTwo.add_self_eq_zero, add_zero]
  exact congrArg (fun f => { t with splits := (f, t.splits.2) }) first

/-- Physical coefficients are independent of all reported split values. -/
theorem unchanged_weight (op : MOpcode) (src : LeafSource) :
    p.originalWeight (t.changeSplits o).claims op src = p.originalWeight t.claims op src := by
  funext i b
  rw [original h, original h]
  rfl

/-- Both kinds of prologue input are unchanged by the split conversion. -/
theorem unchanged_input : p.projectInput (t.changeSplits o).claims = p.projectInput t.claims := by
  have decoder : (t.changeSplits o).claims.decoder = t.claims.decoder := by
    rw [decoder_scan h, decoder_scan h]
    apply List.map_congr_left
    intro d hd
    have get := decoder_get p.layout hd
    have eq : p.layout.originalClasses[(ordinal p d.piece).val]? =
        some (d.opcode, .decoder d.part) := by
      rw [ordinal_val h (List.getElem?_eq_some_iff.mp get).choose, get]
    have he := split_at t o eq
    rw [decoder_adjust h t o hd, add_zero] at he
    exact congrArg (fun v => {claimAt t (ordinal p d.piece) with value := v}) he
  unfold SparsePlan.projectInput
  simp only [decoder, unchanged_weight h t o]
  rfl

/-- Every nonzero transfer has both a native and an advice entry. -/
private theorem transfer_pair (op : MOpcode) (ne : t.signTransfer o op ≠ 0) :
    (op, LeafSource.column (.word .rs1)) ∈ p.layout.originalClasses ∧
    (op, LeafSource.column (.word .advice)) ∈ p.layout.originalClasses := by
  obtain ⟨s, _, ns⟩ := Finset.exists_ne_zero_of_sum_ne_zero ne
  split at ns
  · contradiction
  next owner i get =>
    split at ns
    · next live =>
      obtain ⟨rfl, _⟩ := live
      obtain ⟨a, ha, eq⟩ := List.mem_map.mp (slot_class h.1 get)
      subst owner
      obtain ⟨c, hc, nc⟩ := Finset.exists_ne_zero_of_sum_ne_zero ns
      split at nc
      · next j top reads =>
        exact ⟨original_mem h.1 ha (Finset.mem_range.mp hc) (bit := top) (by simp [reads]),
          original_mem h.1 ha (Finset.mem_range.mp hc) (bit := j) (by simp [reads])⟩
      · contradiction
    · contradiction

/-- Equal transfers to the two affected classes cancel in the sum over original classes. -/
private theorem transfer_sum :
    (p.layout.originalClasses.map fun e =>
      if receives e.2 then t.signTransfer o e.1 else 0).sum = 0 := by
  let entries := p.layout.originalClasses.toFinset
  let term := fun (op : MOpcode) (e : Entry) =>
    if e.1 = op ∧ receives e.2 then t.signTransfer o op else 0
  have each (op : MOpcode) : ∑ e ∈ entries, term op e = 0 := by
    by_cases nz : t.signTransfer o op = 0
    · simp [term, nz]
    have pair := transfer_pair h t o op nz
    have splitTerm (e : Entry) : term op e =
        (if e = (op, .column (.word .rs1)) then t.signTransfer o op else 0) +
        (if e = (op, .column (.word .advice)) then t.signTransfer o op else 0) := by
      rcases e with ⟨a, (_ | _ | _) | _⟩
      · rename_i w
        cases w <;> simp [term, receives]
      all_goals simp [term, receives]
    simp only [splitTerm, Finset.sum_add_distrib]
    simp [entries, pair.1, pair.2, CharTwo.add_self_eq_zero]
  rw [← List.sum_toFinset _ (original_nodup _)]
  refine Eq.trans (b := ∑ e ∈ entries, ∑ op ∈ MOpcode.all.toFinset, term op e) ?_ ?_
  · apply Finset.sum_congr rfl
    intro e _
    by_cases hr : receives e.2 <;> simp [term, hr, catalog_mem]
  · rw [Finset.sum_comm]
    exact Finset.sum_eq_zero fun op _ => each op

/-- In the total split value only the public padding survives. -/
theorem split_sum :
    (∑ i, (t.changeSplits o).splits.1 i) = (∑ i, t.splits.1 i) +
      (p.layout.originalClasses.map fun e => t.padding e.1 e.2).sum := by
  let entry := fun k : Fin p.leafSources.pieceCount => p.layout.originalClasses[k.val]'(
    k.isLt.trans_eq (piece_count h))
  have scan : (List.finRange p.leafSources.pieceCount).map entry = p.layout.originalClasses := by
    apply List.ext_getElem
    · simp [piece_count h]
    · intro i hi hj
      simp [entry]
  have changeEq (k : Fin p.leafSources.pieceCount) :
      (t.changeSplits o).splits.1 k = t.splits.1 k + adjust t o (entry k) :=
    split_at t o (List.getElem?_eq_getElem _)
  simp only [changeEq, Finset.sum_add_distrib]
  congr 1
  have sum : (∑ k, adjust t o (entry k)) = (p.layout.originalClasses.map (adjust t o)).sum := by
    rw [← scan, List.map_map, ← List.sum_toFinset _ (List.nodup_finRange _)]
    simp
  rw [sum]
  unfold adjust
  rw [List.sum_map_add, transfer_sum h, add_zero]

end BinaryJoltQed.Piop.Integer.Records.LeafProof
