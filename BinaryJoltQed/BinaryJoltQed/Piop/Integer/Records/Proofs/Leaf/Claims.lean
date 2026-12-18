import BinaryJoltQed.Piop.Integer.Records.Proofs.SourceOrder

/-!
# Matching the indexed source scan with the bound exponent claims

The source scan assigns each decoder bit to its own piece and each auxiliary coefficient to the
corresponding nonterminal level.
-/

namespace BinaryJoltQed.Piop.Integer.Records.LeafProof

open LayoutProof

variable {p : SparsePlan} (ha : p.Admitted) (t : LeafTranscript p)

/-- The unpartitioned exponent weight on the original bits. -/
def weight (x : Fin (2 ^ p.layout.logBits)) : SparseField :=
  p.schedule.tableWeight t.point t.leafPoint t.coefficients 0 x

/-- The claim before the verifier separates the three lists. -/
def claimAt (i : Fin p.leafSources.pieceCount) : LogicalClaim p.layout.logBits :=
  ⟨i.val, p.leafSources.kind i, fun x => if p.leafSources.pieceOf x = i then weight t x else 0,
    t.splits.1 i⟩

/-- Original claims in source order. -/
def bound := (List.finRange p.leafSources.pieceCount).map (claimAt t)

/-- The bounded ordinal of an original entry. -/
def ordinal (p : SparsePlan) (i : ℕ) : Fin p.leafSources.pieceCount :=
  Fin.ofNat (p.layout.originalClasses.length.pred + 1) i

include ha

/-- A valid index is unaffected by the total indexing convention. -/
theorem ordinal_val {i : ℕ} (hi : i < p.layout.originalClasses.length) :
    (ordinal p i).val = i := by
  exact Nat.mod_eq_of_lt (show i < p.leafSources.pieceCount by rw [piece_count ha]; exact hi)

/-- The kind is obtained from the source, independently of all challenges. -/
theorem kind_get {e : Entry} {i : ℕ} (h : p.layout.originalClasses[i]? = some e) :
    p.leafSources.kind (ordinal p i) = e.2.kind := by
  have eq := ordinal_val ha (List.getElem?_eq_some_iff.mp h).choose
  change ((p.layout.originalClasses[(ordinal p i).val]?).map _).getD _ = _
  rw [eq, h]
  rfl

/-- Enumerating valid ordinals is equivalent to numbering the original classes. -/
theorem bound_scan : bound t = p.layout.originalClasses.zipIdx.map
    (fun x => claimAt t (ordinal p x.2)) := by
  apply List.ext_getElem
  · simp [bound, piece_count ha]
  intro i hi hj
  have h : i < p.layout.originalClasses.length := by simpa using hj
  simp only [bound, List.getElem_map, List.getElem_finRange, List.getElem_zipIdx, Nat.zero_add]
  exact congrArg (claimAt t) (Fin.ext (ordinal_val ha h).symm)

/-- Decoder filtering commutes with looking up the bound claim. -/
theorem decoder_scan : t.claims.decoder = p.shape.decoderPieces.map
    (fun d => claimAt t (ordinal p d.piece)) := by
  change ((bound t).filter fun c => c.kind.IsDecoder) = p.layout.decoderInventory.map _
  rw [bound_scan ha, List.filter_map, MLayout.decoderInventory, List.map_filterMap]
  generalize he : p.layout.originalClasses.zipIdx = xs
  have ok : ∀ e ∈ xs, p.leafSources.kind (ordinal p e.2) = e.1.2.kind := by
    rw [← he, List.forall_mem_zipIdx']
    intro i hi
    exact kind_get ha (List.getElem?_eq_getElem hi)
  clear he
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    have k := ok x (by simp)
    specialize ih (fun e h => ok e (List.mem_cons_of_mem _ h))
    rw [List.filter_cons, Function.comp_apply, show (claimAt t (ordinal p x.2)).kind =
      x.1.2.kind from k]
    rcases x with ⟨⟨op, col | part⟩, i⟩
    · cases col with
      | word w => cases w <;> exact ih
      | flag | position => exact ih
    · cases part <;> exact congrArg (List.cons _) ih

/-- Every decoder claim retains its original ordinal. -/
theorem decoder_indices : t.claims.decoder.map LogicalClaim.piece =
    p.shape.decoderPieces.map DecoderSource.piece := by
  rw [decoder_scan ha, List.map_map]
  apply List.map_congr_left
  intro d hd
  exact ordinal_val ha (List.getElem?_eq_some_iff.mp (decoder_get p.layout hd)).choose

/-- Each normalized list is a stable filter of the unsplit list. -/
theorem normalized_indices (k : PieceKind) (hk : k.IsDecoder = false) :
    (((bound t).filter fun c => !c.kind.IsDecoder).filter fun c =>
      decide (c.kind = k)).map LogicalClaim.piece =
      p.layout.originalClasses.zipIdx.filterMap fun ((_, src), i) =>
        if src.kind = k then some i else none := by
  rw [bound_scan ha, List.filter_filter, List.filter_map, List.map_map]
  generalize he : p.layout.originalClasses.zipIdx = xs
  have ok : ∀ e ∈ xs, (claimAt t (ordinal p e.2)).kind = e.1.2.kind ∧
      (claimAt t (ordinal p e.2)).piece = e.2 := by
    rw [← he, List.forall_mem_zipIdx']
    intro i hi
    exact ⟨kind_get ha (List.getElem?_eq_getElem hi), ordinal_val ha hi⟩
  clear he
  induction xs with
  | nil => rfl
  | cons e xs ih =>
    obtain ⟨kind, num⟩ := ok e (by simp)
    specialize ih (fun a h => ok a (List.mem_cons_of_mem _ h))
    rcases e with ⟨⟨op, src⟩, i⟩
    by_cases h : src.kind = k <;>
      simp [Function.comp_def, kind, num, h, hk] at ih ⊢ <;> exact ih

omit ha in
/-- Splitting off both decoder kinds leaves exactly the columns. -/
theorem columns_iff (c : LogicalClaim p.layout.logBits) :
    c ∈ t.claims.normalized.native ++ t.claims.normalized.advice ↔
      c ∈ bound t ∧ c.kind.IsDecoder = false := by
  change c ∈ (((bound t).filter fun c => !c.kind.IsDecoder).filter fun c => c.kind = .native) ++
    (((bound t).filter fun c => !c.kind.IsDecoder).filter fun c => c.kind = .advice) ↔ _
  simp only [List.mem_append, List.mem_filter, decide_eq_true_eq]
  cases c.kind <;> simp [PieceKind.IsDecoder]

/-- Every normalized claim points to a column and hence survives endpoint construction. -/
theorem column_get {c : LogicalClaim p.layout.logBits}
    (h : c ∈ t.claims.normalized.native ++ t.claims.normalized.advice) :
    ∃ op col, p.layout.originalClasses[c.piece]? = some (op, .column col) := by
  obtain ⟨mem, k⟩ := (columns_iff t c).mp h
  obtain ⟨i, _, rfl⟩ := List.mem_map.mp mem
  have hi : i.val < p.layout.originalClasses.length := (piece_count ha) ▸ i.isLt
  change ∃ op col, p.layout.originalClasses[i.val]? = _
  change (((p.layout.originalClasses[i.val]?).map fun e : Entry => e.2.kind).getD PieceKind.native).IsDecoder = false at k
  rw [List.getElem?_eq_getElem hi] at k ⊢
  generalize p.layout.originalClasses[i.val] = entry at k ⊢
  rcases entry with ⟨op, col | part⟩
  · exact ⟨op, col, rfl⟩
  · cases part <;> contradiction

/-- No original column disappears from the unconsumed claims. -/
theorem earlier_length :
    (p.earlier t.claims).length =
      t.claims.normalized.native.length + t.claims.normalized.advice.length := by
  rw [← List.length_append, SparsePlan.earlier, List.filterMap_length_eq_length]
  intro c hc
  obtain ⟨op, col, h⟩ := column_get ha t hc
  rw [h]
  rfl

omit ha in
/-- Inventory indices form a strictly increasing subsequence of the original ordinals. -/
theorem decoder_order (l : MLayout) :
    (l.decoderInventory.map DecoderSource.piece).Pairwise (· < ·) := by
  unfold MLayout.decoderInventory
  rw [List.pairwise_map, List.pairwise_filterMap]
  have h : (l.originalClasses.zipIdx.map Prod.snd).Pairwise (· < ·) := by
    rw [List.zipIdx_map_snd, ← List.range_eq_range']
    exact List.pairwise_lt_range
  apply (List.pairwise_map.mp h).imp
  rintro ⟨⟨op, src⟩, i⟩ ⟨⟨op', src'⟩, j⟩ h d hd e he
  cases src <;> cases src' <;> cases hd <;> cases he
  exact h

omit ha in
/-- Partitioning by kind does not change the sum of the weights. -/
private theorem sum_split {n : ℕ} (cs : List (LogicalClaim n)) (pos : Fin (2 ^ n)) :
    let col := cs.filter fun c => !c.kind.IsDecoder
    (((cs.filter fun c => c.kind.IsDecoder) ++ (col.filter fun c => c.kind = .native) ++
      (col.filter fun c => c.kind = .advice)).map fun c => c.weight pos).sum =
        (cs.map fun c => c.weight pos).sum := by
  intro col
  have advice : col.filter (fun c => decide (c.kind = .advice)) =
      col.filter (fun c => !decide (c.kind = .native)) := by
    apply List.filter_congr
    intro claim member
    have ordinary := (List.mem_filter.mp member).2
    cases kind : claim.kind <;> simp [kind, PieceKind.IsDecoder] at ordinary ⊢
  rw [List.append_assoc, advice]
  have split := List.filter_append_perm (fun c => decide (c.kind = .native)) col
  exact (((split.append_left _).trans
    (List.filter_append_perm (fun c => c.kind.IsDecoder) cs)).map _).sum_eq

/-- The logical weight on an occupied bit is the unique nonzero restriction. -/
theorem logical {slot col i : ℕ} {op : MOpcode} (hs : slot < 2 ^ p.layout.logSlots)
    (get : p.layout.slotRecord slot = some (op, i)) (hc : col < op.integerClass.logicalBits) :
    p.logicalWeight t.claims slot col = t.slotWeight slot col := by
  obtain ⟨x, hx, hpos⟩ := position_exists ha.1 hs get hc
  rw [SparsePlan.logicalWeight, LeafTranscript.slotWeight, hpos]
  simp only [hx, ↓reduceDIte]
  refine (sum_split (bound t) ⟨x, hx⟩).trans ?_
  rw [bound, List.map_map, ← List.sum_toFinset _ (List.nodup_finRange _)]
  simp [Function.comp_def, claimAt, weight]

/-- The cross-source complement occurs only in signed division. -/
private def complementOK : ViewKind → Bool
  | .complement w s => decide (w = .advice ∧ s = .rs1)
  | _ => true

omit ha in
/-- Each logical column has a view whose reads agree with the flattened scan. -/
theorem locate_column (op : MOpcode) (col : ℕ) (hc : col < op.integerClass.logicalBits) :
    ∃ v < op.integerClass.views.length, ∃ k, op.integerClass.views[v]? = some k ∧
      ∃ j < k.bitWidth op.width, col = op.integerClass.viewOffset v + j ∧
        op.sourceReads col = k.sourceReads op.width j ∧
        (match k with
          | .complement w s => w = .advice ∧ s = .rs1
          | _ => True) := by
  have valid : op.integerClass.views.all complementOK = true := by
    unfold MOpcode.integerClass
    cases op.shape <;> rfl
  rw [source_reads_eq]
  simp only [IntegerClass.viewOffset, IntegerClass.logicalBits, class_width_eq] at hc ⊢
  generalize op.integerClass.views = views at valid hc ⊢
  induction views generalizing col with
  | nil => simp at hc
  | cons view views ih =>
    rw [List.all_cons, Bool.and_eq_true_iff] at valid
    obtain ⟨allowed, rest⟩ := valid
    rw [List.map_cons, List.sum_cons] at hc
    rw [List.flatMap_cons]
    by_cases low : col < view.bitWidth op.width
    · refine ⟨0, Nat.zero_lt_succ _, view, rfl, col, low, by simp, ?_, ?_⟩
      · rw [List.getElem?_append_left (by simpa using low), List.getElem?_map,
          List.getElem?_range low]
        rfl
      · cases view <;> simp [complementOK] at allowed ⊢
        exact allowed
    · obtain ⟨index, bound, kind, found, bit, fit, offset, reads, allowed⟩ :=
        ih (col - view.bitWidth op.width) rest (by omega)
      refine ⟨index + 1, Nat.succ_lt_succ bound, kind, found, bit, fit, ?_, ?_, allowed⟩
      · rw [List.take_succ_cons, List.map_cons, List.sum_cons]
        omega
      · rw [List.getElem?_append_right (by simpa using Nat.le_of_not_lt low),
          List.length_map, List.length_range]
        exact reads

omit ha in
/-- Read lists are nonempty, have distinct bits and only singleton decoder reads. -/
theorem read_facts (op : MOpcode) (col : ℕ) (hc : col < op.integerClass.logicalBits) :
    (op.sourceReads col).Nodup ∧ (op.sourceReads col ≠ []) ∧
    ∀ r ∈ op.sourceReads col, r.2 < 64 ∧
      (r.1.kind.IsDecoder → op.sourceReads col = [r] ∧ r.2 < op.width) ∧
      (∀ flag, r.1 = .column (.flag flag) → r.2 = 0) := by
  have check : ∀ i : Fin op.integerClass.logicalBits,
      (op.sourceReads i).Nodup ∧ (op.sourceReads i ≠ []) ∧
      ∀ r ∈ op.sourceReads i, r.2 < 64 ∧
        (r.1.kind.IsDecoder → op.sourceReads i = [r] ∧ r.2 < op.width) ∧
        (match r.1 with | .column (.flag _) => decide (r.2 = 0) | _ => true) = true := by
    intro i
    obtain ⟨_, _, view, _, bit, fit, _, reads, allowed⟩ := locate_column op i i.isLt
    have width : op.width ≤ 64 := by cases op <;> simp [MOpcode.width]
    rw [reads, ViewKind.sourceReads, ite_eq_left fit]
    cases view with
    | complement word sign =>
      obtain ⟨rfl, rfl⟩ := allowed
      change bit < op.width at fit
      simp [LeafSource.kind, PieceKind.IsDecoder, fit.trans_le width, show op.width - 1 < 64 by omega]
    | tagged word =>
      change bit < op.width at fit
      have ordinary : (LeafSource.column (.word word)).kind.IsDecoder = false := by
        cases word <;> rfl
      by_cases top : bit = op.width - 1 <;>
        simp [top, ordinary, fit.trans_le width, show op.width - 1 < 64 by omega]
    | gapWithZero =>
      change bit < op.width at fit
      by_cases top : bit = op.width - 1 <;>
        simp [top, LeafSource.kind, PieceKind.IsDecoder, fit, fit.trans_le width]
    | word word =>
      change bit < op.width at fit
      cases word <;> simp [LeafSource.kind, PieceKind.IsDecoder, fit.trans_le width]
    | quotient =>
      change bit < op.width at fit
      simp [fit, fit.trans_le width]
    | flag => simp [LeafSource.kind, PieceKind.IsDecoder]
  obtain ⟨nd, ne, all⟩ := check ⟨col, hc⟩
  refine ⟨nd, ne, fun r hr => ⟨(all r hr).1, (all r hr).2.1, ?_⟩⟩
  intro flag eq
  have last := (all r hr).2.2
  rw [eq] at last
  exact of_decide_eq_true last

/-- The bit scan has exactly one contribution for a given source read. -/
theorem original (op : MOpcode) (src : LeafSource) (record bit : ℕ) :
    p.originalWeight t.claims op src record bit =
      ∑ slot ∈ Finset.range (2 ^ p.layout.logSlots),
        if p.layout.slotRecord slot = some (op, record) then
          ∑ col ∈ Finset.range op.integerClass.logicalBits,
            if (src, bit) ∈ op.sourceReads col then t.slotWeight slot col else 0
        else 0 := by
  apply Finset.sum_congr rfl
  intro slot hs
  split
  · next get =>
      apply Finset.sum_congr rfl
      intro col hc
      rw [← List.sum_toFinset _ (read_facts _ _ (Finset.mem_range.mp hc)).1,
        logical ha t (Finset.mem_range.mp hs) get (Finset.mem_range.mp hc)]
      simp
  · rfl

/-- Only the owning slot and logical column survive the position search. -/
theorem primary {s i col pos : ℕ} {op : MOpcode} {src : LeafSource}
    (hs : s < 2 ^ p.layout.logSlots) (get : p.layout.slotRecord s = some (op, i))
    (hc : col < op.integerClass.logicalBits) (hp : p.layout.bitPosition s col = some pos)
    (hpos : pos < 2 ^ p.layout.logBits)
    (head : (op.sourceReads col).head?.map Prod.fst = some src) :
    p.leafSources.pieceOf ⟨pos, hpos⟩ =
      ordinal p (p.layout.originalClasses.idxOf (op, src)) := by
  have single {α : Type} (n k : ℕ) (hk : k < n) (f : ℕ → List α)
      (hz : ∀ j, j ≠ k → f j = []) : (List.range n).flatMap f = f k := by
    have split : List.range n = List.range k ++ k :: List.range' (k+1) (n-(k+1)) := by
      conv => lhs; rw [show n = k + 1 + (n - (k+1)) by omega, List.range_add, List.range_succ]
      simp [List.range'_eq_map_range]
    rw [split, List.flatMap_append, List.flatMap_cons,
      List.flatMap_eq_nil_iff.mpr (fun j h => hz j (Nat.ne_of_lt (List.mem_range.mp h))),
      List.flatMap_eq_nil_iff.mpr (fun j h => hz j (by have := List.mem_range'.mp h; omega))]
    simp
  unfold SparsePlan.leafSources MLayout.primaryPiece
  dsimp only
  rw [single _ _ hs, get]
  · dsimp only
    rw [single _ _ hc, ite_eq_left hp, List.head?_map]
    · cases h : (op.sourceReads col).head? <;> simp [h] at head ⊢
      rw [head]
      rfl
    · intro j ne
      exact ite_eq_right fun h => ne (position_injective ha.1 h hp).2
  · intro j ne
    split
    · rfl
    · apply List.flatMap_eq_nil_iff.mpr
      intro k _
      exact ite_eq_right fun h => ne (position_injective ha.1 h hp).1

omit ha in
/-- The ordinal in a successful lookup is the index of the unique class. -/
theorem idx_get {i : ℕ} {e : Entry} (h : p.layout.originalClasses[i]? = some e) :
    p.layout.originalClasses.idxOf e = i := by
  obtain ⟨hi, rfl⟩ := List.getElem?_eq_some_iff.mp h
  exact (original_nodup _).idxOf_getElem i hi

/-- Every decoder bit is assigned to its own piece in the logical partition. -/
theorem decoder_coefficient {d : DecoderSource} (hd : d ∈ p.shape.decoderPieces)
    (record bit : ℕ) :
    p.originalWeight t.claims d.opcode (.decoder d.part) record bit =
      ∑ s ∈ Finset.range (2 ^ p.layout.logSlots),
        if p.layout.slotRecord s = some (d.opcode, record) then
          ∑ col ∈ Finset.range d.opcode.integerClass.logicalBits,
            if (.decoder d.part, bit) ∈ d.opcode.sourceReads col then
              ∑ pos, if p.layout.bitPosition s col = some pos.val then
                (claimAt t (ordinal p d.piece)).weight pos else 0
            else 0
        else 0 := by
  rw [original ha]
  apply Finset.sum_congr rfl
  intro s hs
  split
  · next get =>
      apply Finset.sum_congr rfl
      intro col hc
      split
      · next read =>
          have hcol := Finset.mem_range.mp hc
          have single := ((read_facts _ _ hcol).2.2 _ read).2.1 (by cases d.part <;> rfl)
          obtain ⟨x, hx, hpos⟩ := position_exists ha.1 (Finset.mem_range.mp hs) get hcol
          have h := primary ha (Finset.mem_range.mp hs) get hcol hpos hx
            (src := .decoder d.part) (by rw [single.1]; rfl)
          rw [idx_get (p := p) (decoder_get p.layout hd)] at h
          rw [Finset.sum_eq_single (⟨x, hx⟩ : Fin (2 ^ p.layout.logBits))]
          · simp [LeafTranscript.slotWeight, hpos, claimAt, h, weight]
          · intro pos _ hne
            have ne : x ≠ pos.val := fun eq => hne (Fin.ext eq.symm)
            simp [hpos, ne]
          · simp
      · rfl
  · rfl

omit ha in
/-- The auxiliary ordinals are exactly the nonterminal levels. -/
theorem aux_count (p : SparsePlan) : p.shape.auxiliaryClaims = p.schedule.nonterminalCount := by
  by_cases h : p.schedule.nonterminalCount = 0 <;>
    simp [SparseShape.auxiliaryClaims, SparsePlan.shape, SparsePlan.capacity, h]

omit ha in
/-- Translating a local index by its offset selects the original partial-table coefficient. -/
theorem aux_at (level : Fin p.schedule.nonterminalCount)
    (i : Fin (2 ^ p.schedule.logBits (level.val + 1))) :
    p.payloadWeight t.claims level (p.offset level + i.val) =
      (t.claims.normalized.auxiliary level).weight i := by
  simp [SparsePlan.payloadWeight, i.isLt]

end BinaryJoltQed.Piop.Integer.Records.LeafProof
