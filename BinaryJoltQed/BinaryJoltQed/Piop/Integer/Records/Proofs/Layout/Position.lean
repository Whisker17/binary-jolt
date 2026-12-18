import BinaryJoltQed.Piop.Integer.Records.Proofs.Layout.Geometry

/-!
# The positions of logical bits

Every logical bit of an occupied slot has a unique position, and even padded columns occupy
distinct cells.
-/

namespace BinaryJoltQed.Piop.Integer.Records.LayoutProof

variable {l : MLayout} {rs : List Rectangle} {s bit pos i j : ℕ} {b : Block}

/-- A local row and column together fit in the product interval. -/
theorem cell_lt {col width row height : ℕ} (hc : col < width) (hr : row < height) :
    col + width * row < width * height := by
  have h := Nat.mul_le_mul_left width hr
  rw [Nat.mul_succ] at h
  omega

/-- The low digit and the quotient are unique. -/
private theorem cell_inj {a b i j w : ℕ} (ha : a < w) (hb : b < w)
    (he : a + w * i = b + w * j) : i = j ∧ a = b := by
  have eq : i = j := by
    rcases lt_trichotomy i j with h | h | h
    · have := cell_lt ha h
      omega
    · exact h
    · have := cell_lt hb h
      omega
  exact ⟨eq, by subst j; omega⟩

/-- The physical position of a cell in a full-height rectangle. -/
theorem rectangle_position (hp : l.placement = .perClass rs) (ha : l.Admitted)
    (get : l.blocks[i]? = some b) (hj : j < 2 ^ b.logCapacity)
    {r : Rectangle} (hr : r ∈ rs.filter fun x => decide (x.block = i))
    {c : ℕ} (hc : c < 2 ^ r.logWidth) :
    l.bitPosition (b.offset + j) (r.firstBit + c) =
      some (r.offset + c + 2 ^ r.logWidth * j) := by
  obtain ⟨n, _, perm⟩ := rectangle_columns hp ha get
  have nd := perm.nodup_iff.mpr List.nodup_range
  obtain ⟨mem, key⟩ := List.mem_filter.mp hr
  have hit : r.firstBit ≤ r.firstBit + c ∧ r.firstBit + c < r.firstBit + 2 ^ r.logWidth := by omega
  have find : (rs.find? fun x => decide (x.block = i ∧ x.firstBit ≤ r.firstBit + c ∧
      r.firstBit + c < x.firstBit + 2 ^ x.logWidth)) = some r := by
    apply find_unique mem (decide_eq_true ⟨of_decide_eq_true key, hit⟩)
    intro x hx h
    obtain ⟨hkey, hspan⟩ := of_decide_eq_true h
    exact unique_span nd (List.mem_filter.mpr ⟨hx, decide_eq_true hkey⟩) hr
      (mem_span.mpr hspan) (mem_span.mpr hit)
  simp only [MLayout.bitPosition, hp, block_index hp ha get hj, get, find,
    Option.map_some, Nat.add_sub_cancel_left]

/-- A successful position search locates a cell inside a single rectangle. -/
private theorem locate (hp : l.placement = .perClass rs)
    (h : l.bitPosition s bit = some pos) :
    ∃ r ∈ rs, ∃ b : Block, l.blocks[r.block]? = some b ∧
      b.offset ≤ s ∧ r.firstBit ≤ bit ∧ bit - r.firstBit < 2 ^ r.logWidth ∧
      pos = r.offset + (bit - r.firstBit) + 2 ^ r.logWidth * (s - b.offset) ∧
      r.offset ≤ pos ∧ pos < r.offset + 2 ^ rectangleLogSize l.blocks r := by
  simp only [MLayout.bitPosition, hp] at h
  split at h
  · contradiction
  next k hk =>
    split at h
    · contradiction
    next b get =>
      obtain ⟨r, find, rfl⟩ := Option.map_eq_some_iff.mp h
      have test := List.find?_some find
      obtain ⟨rkey, lo, hi⟩ := of_decide_eq_true test
      obtain ⟨hk', hit, _⟩ := List.findIdx?_eq_some_iff_getElem.mp hk
      rw [List.getElem?_eq_getElem hk'] at get
      obtain rfl := Option.some.inj get
      obtain ⟨base, last⟩ := of_decide_eq_true hit
      have cell := cell_lt (show bit - r.firstBit < 2 ^ r.logWidth by omega)
        (show s - l.blocks[k].offset < 2 ^ l.blocks[k].logCapacity by omega)
      refine ⟨r, List.mem_of_find?_eq_some find, l.blocks[k], by rw [rkey]; simp, base, lo,
        by omega, rfl, by omega, ?_⟩
      simp only [rectangleLogSize, rkey, List.getElem?_eq_getElem hk', Option.map_some,
        Option.getD_some, pow_add]
      omega

/-- Occupied slots have a physical position for every logical bit.
`crates/binary-jolt-verifier/src/bitz/piop/weight/mod.rs::coefficient_at` -/
theorem position_exists (ha : l.Admitted) {op : MOpcode} (hs : s < 2 ^ l.logSlots)
    (hrec : l.slotRecord s = some (op, i)) (hbit : bit < op.integerClass.logicalBits) :
    ∃ p < 2 ^ l.logBits, l.bitPosition s bit = some p := by
  cases hp : l.placement with
  | shared w ts =>
    obtain ⟨_, _, _, hw, hn⟩ := shared_geometry hp ha
    have lt := hbit.trans_le (stride_le hw (slot_class ha hrec))
    refine ⟨bit + 2 ^ w * s, ?_, by simp [MLayout.bitPosition, hp, lt]⟩
    rw [hn, Nat.add_comm l.logSlots, pow_add]
    exact cell_lt lt hs
  | perClass rs =>
    simp only [MLayout.slotRecord, hp] at hrec
    obtain ⟨index, found, mapped⟩ := Option.bind_eq_some_iff.mp hrec
    obtain ⟨a, get, eq⟩ := Option.map_eq_some_iff.mp mapped
    obtain ⟨hi, hit, _⟩ := List.findIdx?_eq_some_iff_getElem.mp found
    obtain ⟨n, width, perm⟩ := rectangle_columns hp ha get
    rw [(Prod.mk.inj eq).1] at width
    obtain ⟨r, hr, mem⟩ := List.mem_flatMap.mp (perm.mem_iff.mpr
      (List.mem_range.mpr (hbit.trans_le width)))
    obtain ⟨lo, last⟩ := mem_span.mp mem
    have pos : l.bitPosition s bit = some
        (r.offset + (bit - r.firstBit) + 2 ^ r.logWidth * (s - a.offset)) := by
      have key := (List.getElem?_eq_some_iff.mp get).2
      have slot := of_decide_eq_true hit
      rw [key] at slot
      have atCell := rectangle_position hp ha get
        (show s - a.offset < 2 ^ a.logCapacity by omega) hr
        (show bit - r.firstBit < 2 ^ r.logWidth by omega)
      rw [Nat.add_sub_of_le slot.1, Nat.add_sub_of_le lo] at atCell
      exact atCell
    obtain ⟨rect, member, _, _, _, _, _, _, _, bound⟩ := locate hp pos
    exact ⟨_, bound.trans_le ((per_geometry hp ha).2.2.1.bound member), pos⟩

/-- Even padded columns cannot alias another cell. -/
theorem position_injective (ha : l.Admitted) {s' bit' : ℕ}
    (h : l.bitPosition s bit = some pos) (h' : l.bitPosition s' bit' = some pos) :
    s = s' ∧ bit = bit' := by
  cases hp : l.placement with
  | shared w ts =>
    simp only [MLayout.bitPosition, hp] at h h'
    split at h <;> split at h' <;> try contradiction
    exact cell_inj (by assumption) (by assumption) ((Option.some.inj h).trans (Option.some.inj h').symm)
  | perClass rs =>
    obtain ⟨_, _, pack, _⟩ := per_geometry hp ha
    obtain ⟨r, hr, b, get, hs, hb, hc, eq, hit⟩ := locate hp h
    obtain ⟨r', hr', b', get', hs', hb', hc', eq', hit'⟩ := locate hp h'
    obtain rfl := pack.unique hr hr' hit hit'
    obtain rfl := Option.some.inj (get.symm.trans get')
    rw [add_assoc] at eq eq'
    have := cell_inj hc hc' (Nat.add_left_cancel (eq.symm.trans eq'))
    omega

end BinaryJoltQed.Piop.Integer.Records.LayoutProof
