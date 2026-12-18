import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Views
import BinaryJoltQed.Piop.Integer.Records.Proofs.Layout.Geometry

/-!
# Unique positions and compiler coverage for both layouts

In either layout, each placed bit determines its slot and column, and the compiler lists every
source needed to read it.
-/

namespace BinaryJoltQed.Piop.Integer

open Records

/-- A later prefix includes the entire earlier entry. -/
private theorem prefix_bound {α : Type} (l : List α) (size : α → ℕ) {i j : ℕ}
    (hi : i < l.length) (hij : i < j) :
    ((l.take i).map size).sum + size l[i] ≤ ((l.take j).map size).sum := by
  have ht := List.take_append_drop (i + 1) (l.take j)
  rw [List.take_take, Nat.min_eq_left hij, List.take_succ_eq_append_getElem hi] at ht
  have he := congrArg (fun xs => (xs.map size).sum) ht
  simp only [List.map_append, List.sum_append, List.map_cons, List.map_nil, List.sum_cons,
    List.sum_nil, add_zero] at he
  exact he ▸ Nat.le_add_right _ _

/-- Packed rectangles that contain the same address coincide. -/
private theorem same_rectangle {l : MLayout} {rs : List Rectangle} {a b : Rectangle}
    (h : LayoutProof.Packed rs Rectangle.offset (rectangleLogSize l.blocks) (2 ^ l.logBits))
    (ha : a ∈ rs) (hb : b ∈ rs)
    (hab : a.offset < b.offset + 2 ^ rectangleLogSize l.blocks b)
    (hba : b.offset < a.offset + 2 ^ rectangleLogSize l.blocks a) : a = b := by
  have sizeA := Nat.two_pow_pos (rectangleLogSize l.blocks a)
  have sizeB := Nat.two_pow_pos (rectangleLogSize l.blocks b)
  exact h.unique ha hb (i := max a.offset b.offset)
    (by omega) (by omega)

/-- Each per-class lookup recovers the opcode's class rank and its rectangle bounds.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::rank_start` -/
private theorem locate {l : MLayout} {rs : List Rectangle} (h : l.placement = .perClass rs)
    {s i p : ℕ} (hp : l.bitPosition s i = some p) :
    ∃ (r : Rectangle) (b : Block), r ∈ rs ∧ l.blocks[r.block]? = some b ∧
      l.slotRecord s = some (b.opcode, l.rankStarts.getD r.block 0 + (s - b.offset)) ∧
      b.offset ≤ s ∧ s < b.offset + 2 ^ b.logCapacity ∧
      r.firstBit ≤ i ∧ i < r.firstBit + 2 ^ r.logWidth ∧
      p = r.offset + (i - r.firstBit) + 2 ^ r.logWidth * (s - b.offset) := by
  simp only [MLayout.bitPosition, h] at hp
  split at hp
  · contradiction
  rename_i j hj
  split at hp
  · contradiction
  rename_i b hb
  obtain ⟨r, hr, rfl⟩ := Option.map_eq_some_iff.mp hp
  have hr' := List.find?_some hr
  simp only [decide_eq_true_eq] at hr'
  obtain ⟨he, hl, hu⟩ := hr'
  have hf : l.blocks.find? (fun block => decide
      (block.offset ≤ s ∧ s < block.offset + 2 ^ block.logCapacity)) = some b := by
    rw [List.find?_eq_bind_findIdx?_getElem?, hj]
    exact hb
  have hs := List.find?_some hf
  simp only [decide_eq_true_eq] at hs
  exact ⟨r, b, List.mem_of_find?_eq_some hr, he.symm ▸ hb,
    by simp only [MLayout.slotRecord, h, hj, Option.bind_some, hb, Option.map_some, he],
    hs.1, hs.2, hl, hu, rfl⟩

/-- The local rectangle index is strictly below its area. -/
private theorem address_lt {l : MLayout} {r : Rectangle} {b : Block} {s i : ℕ}
    (hb : l.blocks[r.block]? = some b) (hs : s < b.offset + 2 ^ b.logCapacity)
    (hi : i < r.firstBit + 2 ^ r.logWidth) :
    r.offset + (i - r.firstBit) + 2 ^ r.logWidth * (s - b.offset) <
      r.offset + 2 ^ rectangleLogSize l.blocks r := by
  simp only [rectangleLogSize, hb, Option.map_some, Option.getD_some, pow_add, Nat.add_assoc]
  have hcap := Nat.two_pow_pos b.logCapacity
  have hw := Nat.two_pow_pos r.logWidth
  have hm := Nat.mul_le_mul_left (2 ^ r.logWidth)
    (show s - b.offset + 1 ≤ 2 ^ b.logCapacity by omega)
  rw [Nat.mul_succ] at hm
  omega

/-- Quotient and remainder recover both coordinates of a flat address. -/
private theorem unflatten {a b i j w : ℕ} (hi : i < w) (hj : j < w)
    (he : i + w * a = j + w * b) : a = b ∧ i = j := by
  have hd := congrArg (· / w) he
  simp only [Nat.add_mul_div_left _ _ (Nat.zero_lt_of_lt hi), Nat.div_eq_of_lt hi,
    Nat.div_eq_of_lt hj, zero_add] at hd
  subst b
  exact ⟨rfl, Nat.add_right_cancel he⟩

/-- A placed position determines its slot and logical bit. -/
theorem position_injective (l : MLayout) (ha : l.Admitted) {s t i j p : ℕ}
    (h : l.bitPosition s i = some p) (h' : l.bitPosition t j = some p) :
    s = t ∧ i = j := by
  cases he : l.placement with
  | shared w ts =>
    simp only [MLayout.bitPosition, he] at h h'
    split at h <;> [skip; contradiction]
    split at h' <;> [skip; contradiction]
    exact unflatten (by assumption) (by assumption) (Option.some.inj (h.trans h'.symm))
  | perClass rs =>
    have packed := (LayoutProof.per_geometry he ha).2.2.1
    obtain ⟨a, b, ha, hb, _, hs, hs', hi, hi', hp⟩ := locate he h
    obtain ⟨a', b', ha', hb', _, ht, ht', hj, hj', hp'⟩ := locate he h'
    have hx := address_lt hb hs' hi'
    have hy := address_lt hb' ht' hj'
    obtain rfl := same_rectangle (l := l) packed ha ha' (by omega) (by omega)
    obtain rfl := Option.some.inj (hb.symm.trans hb')
    rw [Nat.add_assoc] at hp hp'
    have hf := unflatten (show i - a.firstBit < 2 ^ a.logWidth by omega)
      (show j - a.firstBit < 2 ^ a.logWidth by omega) (Nat.add_left_cancel (hp.symm.trans hp'))
    omega

/-- Every placed read has a class, including reads from later spans.
The first span supplies all classes used by that opcode.
`crates/binary-jolt-verifier/src/bitz/leaves/compile/sizes.rs::original_sizes` -/
theorem placed_class (s : LeafSources) {slot i p record : ℕ} {op : MOpcode}
    (hs : s.layout.slotRecord slot = some (op, record)) (hp : s.layout.bitPosition slot i = some p)
    {cs : List (LeafSource × ℕ)} (hc : (recordReads op)[i]? = some cs)
    {c : LeafSource × ℕ} (hm : c ∈ cs) : PieceClass.mk op c.1 ∈ s.classes := by
  unfold LeafSources.classes
  apply List.mem_eraseDups.mpr
  cases he : s.layout.placement with
  | perClass rs =>
    obtain ⟨_, b, _, hb, hslot, _⟩ := locate he hp
    have hop := (Prod.mk.inj (Option.some.inj (hs.symm.trans hslot))).1
    have hi := (List.getElem?_eq_some_iff.mp hc).choose
    rw [reads_length] at hi
    obtain ⟨r, hr, first, a, get, eq, hl, hu⟩ :=
      LayoutProof.first_rectangle he s.admitted
        (List.mem_map.mpr ⟨b, List.mem_of_getElem? hb, hop.symm⟩) hi
    refine List.mem_flatMap.mpr ⟨r, List.mem_filter.mpr ⟨hr, beq_iff_eq.mpr first⟩, ?_⟩
    rw [get]
    simp only [eq]
    refine List.mem_map.mpr ⟨c, List.mem_flatten.mpr ⟨cs, ?_, hm⟩, rfl⟩
    apply List.mem_of_getElem? (i := i - r.firstBit)
    rw [List.getElem?_take, List.getElem?_drop, Nat.add_sub_of_le hl]
    simp [show i - r.firstBit < 2 ^ r.logWidth by omega, hc]
  | shared w ts =>
    obtain ⟨block, present, rfl⟩ := List.mem_map.mp (LayoutProof.slot_class s.admitted hs)
    refine List.mem_flatMap.mpr ⟨block, present, ?_⟩
    exact List.mem_map.mpr ⟨c, List.mem_flatten.mpr ⟨cs, List.mem_of_getElem? hc, hm⟩, rfl⟩

end BinaryJoltQed.Piop.Integer
