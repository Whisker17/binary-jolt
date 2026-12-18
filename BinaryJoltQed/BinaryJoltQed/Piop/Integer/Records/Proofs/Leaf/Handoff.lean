import BinaryJoltQed.Piop.Integer.Records.Proofs.Admission.Size
import BinaryJoltQed.Piop.Integer.Records.Proofs.Leaf.Sums

/-!
# Equivalence of physical and logical claims on one oracle

Converting a reported split from stored reads to logical bits preserves the truth of each
claim, even for a dishonest report.
-/

noncomputable section
namespace BinaryJoltQed.Piop.Integer.Records.LeafProof

open LayoutProof

/-- The sparse verifier uses the class capacity to size the domain and the live count
to delimit native reads. Every class fits the logical bit cube.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::m_blocks` -/
theorem block_info {l : MLayout} (ha : l.Admitted) {b : Block} (hb : b ∈ l.classBlocks) :
    0 < l.capacities b.opcode ∧ b.records = l.counts b.opcode ∧
      b.logCapacity = Nat.clog 2 (l.capacities b.opcode) ∧ b.logCapacity ≤ l.logBits := by
  obtain ⟨op, hm, rfl⟩ := List.mem_map.mp hb
  refine ⟨Nat.pos_of_ne_zero (of_decide_eq_true (List.mem_filter.mp hm).2), rfl, rfl, ?_⟩
  change Nat.clog 2 (l.capacities op) ≤ l.logBits
  have slots := ha.2.2
  cases hp : l.placement with
  | shared w ts =>
    rw [hp] at slots
    have le : l.capacities op ≤ (MOpcode.all.map l.capacities).sum :=
      List.single_le_sum (fun _ _ => Nat.zero_le _) _ (List.mem_map.mpr ⟨_, catalog_mem op, rfl⟩)
    rw [slots.2.2.2.1, slots.2.1]
    exact (Nat.clog_mono_right 2 le).trans (Nat.le_add_right _ _)
  | perClass rs =>
    rw [hp] at slots
    obtain ⟨mask, _, same⟩ := slots
    have positive : 1 ≤ op.integerClass.logicalBits := by
      rcases op with op | op <;> cases op <;> decide
    have le : l.capacities op ≤
        (MOpcode.all.map fun a => a.integerClass.logicalBits * l.capacities a).sum :=
      (Nat.le_mul_of_pos_left _ positive).trans
        (List.single_le_sum (fun _ _ => Nat.zero_le _) _
          (List.mem_map.mpr ⟨op, catalog_mem op, rfl⟩))
    conv_rhs => rw [same]
    exact Nat.clog_mono_right 2 (le.trans (Admission.minimal_area l.capacities mask).2.1)

variable {p : SparsePlan} (h : p.Admitted) (t : LeafTranscript p) (o : SparseOracle)

include h

/-- Conversion preserves truth at every individual split, including dishonest splits. -/
theorem split_iff {e : Entry} {k : Fin p.leafSources.pieceCount}
    (get : p.layout.originalClasses[k.val]? = some e) :
    (claimAt t k).Holds (p.layout.logicalVector o.records) ↔
      (t.changeSplits o).splits.1 k = physicalTotal (t.changeSplits o) o e := by
  rcases e with ⟨op, src⟩
  rw [claim_total h t o get, change_total h, split_at _ _ get]
  have eq : physicalTotal (t.changeSplits o) o (op, src) = physicalTotal t o (op, src) := by
    simp only [physicalTotal, unchanged_weight h t o]
  rw [eq]
  constructor
  · intro he
    rw [he, add_assoc, CharTwo.add_self_eq_zero, add_zero]
  · intro he
    rw [← he, add_assoc, CharTwo.add_self_eq_zero, add_zero]

omit h in
/-- A linear endpoint tests the physical sum of its word or scalar source. -/
private theorem endpoint_iff (op : MOpcode) (col : SparseColumn) (v : SparseField) :
    (SparsePending.linear op col (p.layout.counts op)
      (fun i b => if i < p.layout.counts op then
        p.originalWeight t.claims op (.column col) i b.val else 0) v).Holds o ↔
      v = physicalTotal t o (op, .column col) := by
  rw [SparsePending.Holds]
  apply iff_of_eq
  apply congrArg (Eq v)
  apply Finset.sum_congr rfl
  intro i hi
  rw [Finset.sum_range]
  apply Finset.sum_congr rfl
  intro b _
  simp [raw, Finset.mem_range.mp hi, Fin.ofNat_eq_cast]

/-- The two normalized lists give exactly the earlier physical endpoints. -/
theorem columns_hold :
    ((∀ c ∈ t.claims.normalized.native, c.Holds (p.layout.logicalVector o.records)) ∧
     (∀ c ∈ t.claims.normalized.advice, c.Holds (p.layout.logicalVector o.records))) ↔
      ∀ c ∈ p.earlier (t.changeSplits o).claims, c.Holds o := by
  rw [← List.forall_mem_append]
  let u := t.changeSplits o
  have mem (v : LeafTranscript p) (k : Fin p.leafSources.pieceCount)
      (hk : (p.leafSources.kind k).IsDecoder = false) :
      claimAt v k ∈ v.claims.normalized.native ++ v.claims.normalized.advice :=
    (columns_iff v _).mpr ⟨List.mem_map.mpr ⟨k, List.mem_finRange _, rfl⟩, hk⟩
  constructor
  · intro all c hc
    obtain ⟨a, ha, eq⟩ := List.mem_filterMap.mp hc
    obtain ⟨op, col, get⟩ := column_get h u ha
    obtain ⟨memA, kind⟩ := (columns_iff u a).mp ha
    obtain ⟨k, _, rfl⟩ := List.mem_map.mp memA
    simp [get] at eq
    subst c
    exact (endpoint_iff u o op col _).mpr ((split_iff h t o (k := k) get).mp (all _ (mem t k kind)))
  · intro all a ha
    obtain ⟨op, col, get⟩ := column_get h t ha
    obtain ⟨memA, kind⟩ := (columns_iff t a).mp ha
    obtain ⟨k, _, rfl⟩ := List.mem_map.mp memA
    apply (split_iff h t o (k := k) get).mpr
    apply (endpoint_iff u o op col _).mp
    apply all
    refine List.mem_filterMap.mpr ⟨claimAt u k, mem u k kind, ?_⟩
    change p.layout.originalClasses[k.val]? = some (op, LeafSource.column col) at get
    simp [claimAt, get, u]

/-- The decoder projection is supported on live records and bits below the opcode width.
`crates/binary-jolt-verifier/src/bitz/leaves/compile.rs::original` -/
theorem projection (j : Fin p.shape.decoderPieces.length) (a : Block) (ha : a ∈ p.layout.classBlocks)
    (same : a.opcode = p.shape.decoderPieces[j].opcode) :
    let d := p.shape.decoderPieces[j]
    let piece := (p.projectInput t.claims).piece j
    physicalTotal t o (d.opcode, .decoder d.part) =
      decoderProjection d.opcode a.logCapacity
        (recordAt p.layout.counts o.records d.opcode) piece := by
  intro d piece
  have hd := (decoder_owner h (d := d) (List.getElem_mem _)).1
  obtain ⟨_, _, cap, _⟩ := block_info h.1 ha
  have fits : p.layout.counts d.opcode ≤ 2 ^ a.logCapacity := by
    rw [cap, same]
    exact (h.1.live_le _).trans (Nat.le_pow_clog (by decide) _)
  have width : d.opcode.width ≤ 64 := by cases d.opcode <;> simp [MOpcode.width]
  let w := p.originalWeight t.claims d.opcode (.decoder d.part)
  change (∑ i ∈ Finset.range (p.layout.counts d.opcode), ∑ b ∈ Finset.range 64,
      w i b * decoded d.opcode (o.records d.opcode i) d.part b) =
    ∑ i ∈ Finset.range (2 ^ a.logCapacity), ∑ b ∈ Finset.range d.opcode.width,
      w i b * decoded d.opcode (recordAt p.layout.counts o.records d.opcode i) d.part b
  refine Eq.trans ?_ (Finset.sum_subset (Finset.range_mono fits) ?_)
  · apply Finset.sum_congr rfl
    intro i hi
    rw [recordAt, ite_eq_left (Finset.mem_range.mp hi)]
    symm
    apply Finset.sum_subset (Finset.range_mono width)
    intro b _ hb
    have hz : w i b = 0 := by
      unfold w
      rw [original h]
      apply Finset.sum_eq_zero
      intro s _
      split
      · apply Finset.sum_eq_zero
        intro c hc
        apply ite_eq_right
        intro read
        exact hb (Finset.mem_range.mpr
          (((read_facts _ _ (Finset.mem_range.mp hc)).2.2 _ read).2.1
            (by cases d.part <;> rfl)).2)
      · rfl
    rw [hz, zero_mul]
  · intro i _ hi
    simp [recordAt, mt Finset.mem_range.mpr hi, dummy_decoded _ hd]

/-- Decoder truth is unchanged after projecting the physical split.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::m_blocks` -/
theorem decoder_hold :
    (∀ c ∈ t.claims.decoder, c.Holds (p.layout.logicalVector o.records)) ↔
    ∀ j : Fin p.shape.decoderPieces.length,
      let input := p.projectInput (t.changeSplits o).claims
      let piece := input.piece j
      ∃ b ∈ p.layout.classBlocks, b.opcode = piece.opcode ∧ input.decoderValues j =
        decoderProjection piece.opcode b.logCapacity
          (recordAt p.layout.counts o.records piece.opcode) piece := by
  let u := t.changeSplits o
  rw [decoder_scan h, List.forall_mem_map, List.forall_mem_iff_get]
  apply forall_congr'
  intro j
  let d := p.shape.decoderPieces[j]
  have hd : d ∈ p.shape.decoderPieces := List.getElem_mem _
  have get := decoder_get p.layout hd
  have eq : p.layout.originalClasses[(ordinal p d.piece).val]? =
      some (d.opcode, .decoder d.part) := by
    rw [ordinal_val h (List.getElem?_eq_some_iff.mp get).choose, get]
  have val : (p.projectInput u.claims).decoderValues j = u.splits.1 (ordinal p d.piece) := by
    simp only [SparsePlan.projectInput, decoder_scan h, List.getElem?_map,
      List.getElem?_eq_getElem j.isLt, Option.map_some, Option.getD_some]
    rfl
  change (claimAt t (ordinal p d.piece)).Holds (p.layout.logicalVector o.records) ↔ _
  rw [split_iff h t o eq]
  constructor
  · intro truth
    obtain ⟨_, b, hb, he⟩ := decoder_owner h hd
    exact ⟨b, hb, he, val.trans (truth.trans (projection h u o j b hb he))⟩
  · rintro ⟨b, hb, he, truth⟩
    exact val.symm.trans (truth.trans (projection h u o j b hb he).symm)

/-- Extension by zero identifies each local table sum with its offset payload sum. -/
theorem auxiliary_hold (payload : ℕ → Bool) :
    (∀ l, (t.claims.normalized.auxiliary l).HoldsOnTable (p.tables payload l)) ↔
    ∀ j : Fin p.shape.auxiliaryClaims,
      let input := p.projectInput (t.changeSplits o).claims
      input.auxiliaryValues j = ∑ b ∈ Finset.range (2 ^ p.variableCount),
        input.auxiliaryWeight j b * boolField (payload b) := by
  rw [unchanged_input h t o]
  refine (Equiv.forall_congr (finCongr (aux_count p).symm) ?_)
  intro l
  simp only [SparsePlan.projectInput, finCongr_apply, Fin.val_cast, l.isLt, ↓reduceDIte,
    AuxiliaryClaim.HoldsOnTable]
  apply iff_of_eq
  apply congrArg (Eq _)
  let offset := fun i : Fin (2 ^ p.schedule.logBits (l.val + 1)) => p.offset l + i.val
  have fit := (h.2.2.2.2.2.2 l).2.2
  refine Finset.sum_of_injOn offset ?_ ?_ ?_ ?_
  · exact fun _ _ _ _ eq => Fin.ext (Nat.add_left_cancel eq)
  · intro i _
    exact Finset.mem_range.mpr ((Nat.add_lt_add_left i.isLt _).trans_le fit)
  · intro b _ out
    simp only [SparsePlan.payloadWeight]
    split
    · split
      · next hb hi =>
        exact False.elim (out ⟨⟨_, hi⟩, Finset.mem_univ _, Nat.add_sub_of_le hb⟩)
      · simp
    · simp
  · intro i _
    unfold offset
    rw [aux_at]
    rfl

end BinaryJoltQed.Piop.Integer.Records.LeafProof
