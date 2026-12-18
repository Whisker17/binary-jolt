import BinaryJoltQed.Piop.Integer.ConfiguredStatements
import BinaryJoltQed.Piop.Integer.Records.Proofs.Layout
import BinaryJoltQed.Piop.Integer.Records.Proofs.Layout.Geometry

/-!
# Weights of configured M records

An aligned tile fixes the high coordinates of the record. Its low coordinates sum to one
for a constant and to an equality polynomial for a bit query.
-/

namespace BinaryJoltQed.Piop.Integer

open Records

namespace ConfiguredWeights

variable {R : Type} [CommRing R] {n : ℕ}

/-- A low-first index splits the equality weight at the boundary between two fields. -/
private theorem cubeWeight_split {lo hi : ℕ} (size : n = lo + hi) (point : Fin n → R)
    (high low : ℕ) (bound : low < 2 ^ lo) :
    cubeWeight point (2 ^ lo * high + low) =
      cubeWeight (subPoint point 0 lo) low * cubeWeight (subPoint point lo hi) high := by
  subst n
  unfold cubeWeight
  rw [Fin.prod_univ_add]
  congr 1
  · refine Finset.prod_congr rfl fun j _ => ?_
    have hj : j.val < lo + hi := by omega
    simp only [Fin.val_castAdd, Nat.testBit_two_pow_mul_add high bound, ite_eq_left j.isLt,
      subPoint, dite_eq_left hj, Nat.zero_add]
    rfl
  · refine Finset.prod_congr rfl fun j _ => ?_
    have hj : lo + j.val < lo + hi := by omega
    simp only [Fin.val_natAdd, Nat.testBit_two_pow_mul_add high bound,
      ite_eq_right (Nat.not_lt.mpr (Nat.le_add_right lo j.val)), Nat.add_sub_cancel_left,
      subPoint, dite_eq_left hj]
    rfl

/-- Summing a product indexed by bits sums each factor over its two values. -/
private theorem sum_bitProduct (factor : Fin n → Bool → R) :
    (∑ i ∈ Finset.range (2 ^ n), ∏ j, factor j (i.testBit j)) =
      ∏ j, (factor j false + factor j true) := by
  let f (j : Fin n) (b : Fin 2) := factor j (decide (b.val = 1))
  calc
    _ = ∑ i : Fin (2 ^ n), ∏ j, f j (finFunctionFinEquiv.symm i j) := by
      rw [← Fin.sum_univ_eq_sum_range (fun i => ∏ j, factor j (i.testBit j))]
      simp only [f, Nat.testBit_eq_decide_div_mod_eq, finFunctionFinEquiv_symm_apply_val]
    _ = ∏ j, ∑ b, f j b := by
      rw [Fintype.prod_sum]
      exact finFunctionFinEquiv.symm.sum_comp (fun b => ∏ j, f j (b j))
    _ = _ := by simp [Fin.sum_univ_two, f]

/-- The second record point contributes a weight only in a bit query. -/
private def rowWeight (rows : Option (Fin n → R)) (slot : ℕ) : R :=
  match rows with
  | none => 1
  | some point => cubeWeight point slot

/-- The contribution of one tile to the mass of its opcode. -/
private def tileMass (point : Fin n → R) (rows : Option (Fin n → R)) (tile : SharedTile) : R :=
  let h := tile.logSize
  let high := fun p : Fin n → R =>
    cubeWeight (subPoint p h (n - h)) (tile.offset / 2 ^ h)
  high point * match rows with
    | none => 1
    | some p => high p * Records.pointEq (subPoint point 0 h) (subPoint p 0 h)

/-- The product of two equality weights sums to equality of their points. -/
private theorem sum_cubeWeight_mul (x y : Fin n → R) :
    (∑ i ∈ Finset.range (2 ^ n), cubeWeight x i * cubeWeight y i) = Records.pointEq x y := by
  simp only [cubeWeight, ← Finset.prod_mul_distrib]
  rw [sum_bitProduct (fun j b => (if b then x j else 1 - x j) * (if b then y j else 1 - y j))]
  simp only [Records.pointEq, Bool.false_eq_true, ↓reduceIte, add_comm]

/-- Aligned offsets leave the low coordinates free throughout a tile. -/
private theorem sum_tile (point : Fin n → R) (rows : Option (Fin n → R)) (tile : SharedTile)
    (aligned : tile.offset % 2 ^ tile.logSize = 0)
    (fits : tile.offset + 2 ^ tile.logSize ≤ 2 ^ n) :
    (∑ s : Fin (2 ^ n), if tile.offset ≤ s.val ∧ s.val < tile.offset + 2 ^ tile.logSize
      then cubeWeight point s * rowWeight rows s else 0) = tileMass point rows tile := by
  have height : tile.logSize ≤ n :=
    (Nat.pow_le_pow_iff_right (by decide : 1 < 2)).mp (by omega)
  have split (p : Fin n → R) (i : ℕ) (hi : i < 2 ^ tile.logSize) :
      cubeWeight p (tile.offset + i) =
        cubeWeight (subPoint p 0 tile.logSize) i *
          cubeWeight (subPoint p tile.logSize (n - tile.logSize)) (tile.offset / 2 ^ tile.logSize) := by
    have off : 2 ^ tile.logSize * (tile.offset / 2 ^ tile.logSize) = tile.offset :=
      Nat.mul_div_cancel' (Nat.dvd_of_mod_eq_zero aligned)
    simpa only [off] using cubeWeight_split (Nat.add_sub_of_le height).symm p
      (tile.offset / 2 ^ tile.logSize) i hi
  calc
    _ = ∑ i ∈ Finset.range (2 ^ tile.logSize),
        cubeWeight point (tile.offset + i) * rowWeight rows (tile.offset + i) := by
      rw [← Finset.sum_filter]
      symm
      refine Finset.sum_bij (fun i hi => (⟨tile.offset + i, by
        have := Finset.mem_range.mp hi
        omega⟩ : Fin (2 ^ n))) ?_ ?_ ?_ ?_
      · intro i hi
        have := Finset.mem_range.mp hi
        simp only [Finset.mem_filter, Finset.mem_univ, true_and]
        omega
      · intro a ha b hb h
        exact Nat.add_left_cancel (congrArg Fin.val h)
      · intro s hs
        obtain ⟨_, hlo, hhi⟩ := Finset.mem_filter.mp hs
        exact ⟨s.val - tile.offset, Finset.mem_range.mpr (by omega), Fin.ext (by simp [hlo])⟩
      · intros
        rfl
    _ = _ := by
      cases rows with
      | none =>
        have total (p : Fin tile.logSize → R) :
            (∑ i ∈ Finset.range (2 ^ tile.logSize), cubeWeight p i) = 1 := by
          simpa [cubeWeight] using sum_bitProduct (fun j b => if b then p j else 1 - p j)
        simp only [rowWeight, tileMass, mul_one]
        conv_rhs => rw [← one_mul (cubeWeight _ _), ← total (subPoint point 0 tile.logSize),
          Finset.sum_mul]
        exact Finset.sum_congr rfl fun i hi => split point i (Finset.mem_range.mp hi)
      | some other =>
        simp only [rowWeight, tileMass, ← sum_cubeWeight_mul, Finset.mul_sum]
        refine Finset.sum_congr rfl fun i hi => ?_
        rw [split point i (Finset.mem_range.mp hi), split other i (Finset.mem_range.mp hi)]
        ring

/-- The tile lookup used by the shared layout. -/
private def tileAt (tiles : List SharedTile) (s : ℕ) : Option SharedTile :=
  tiles.find? fun t => decide (t.offset ≤ s ∧ s < t.offset + 2 ^ t.logSize)

/-- In the shared layout the tile determines both the opcode and the local record. -/
private theorem slotRecord_shared {layout : MLayout} {width : ℕ} {tiles : List SharedTile}
    (placement : layout.placement = .shared width tiles) (s : ℕ) :
    layout.slotRecord s = (tileAt tiles s).map
      (fun t => (t.opcode, t.localStart + (s - t.offset))) := by
  simp only [MLayout.slotRecord, placement, tileAt]

/-- Disjoint tiles contribute their entire mass to their own opcode. -/
private theorem sum_tiles (point : Fin n → R) (rows : Option (Fin n → R)) (value : MOpcode → R)
    (ops : Finset MOpcode) (tiles : List SharedTile)
    (valid : ∀ t ∈ tiles, t.offset % 2 ^ t.logSize = 0 ∧
      t.offset + 2 ^ t.logSize ≤ 2 ^ n ∧ t.opcode ∈ ops)
    (disjoint : tiles.Pairwise (fun a b => a.offset + 2 ^ a.logSize ≤ b.offset ∨
      b.offset + 2 ^ b.logSize ≤ a.offset)) :
    (∑ s : Fin (2 ^ n), match tileAt tiles s with
      | none => 0
      | some t => cubeWeight point s * rowWeight rows s * value t.opcode) =
      ∑ op ∈ ops, sharedMass tiles op point rows * value op := by
  induction tiles with
  | nil => simp [tileAt, sharedMass]
  | cons t ts ih =>
    obtain ⟨aligned, fits, live⟩ := valid t List.mem_cons_self
    obtain ⟨separate, rest⟩ := List.pairwise_cons.mp disjoint
    have mass (op : MOpcode) :
        sharedMass (t :: ts) op point rows =
          (if t.opcode = op then tileMass point rows t else 0) + sharedMass ts op point rows := by
      by_cases hop : t.opcode = op <;> cases rows <;> simp [sharedMass, tileMass, hop]
    simp only [mass, add_mul, ite_mul, zero_mul, Finset.sum_add_distrib, Finset.sum_ite_eq,
      ite_eq_left live]
    rw [← ih (fun a ha => valid a (List.mem_cons_of_mem _ ha)) rest,
      ← sum_tile point rows t aligned fits, Finset.sum_mul, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun s _ => ?_
    by_cases hit : t.offset ≤ s.val ∧ s.val < t.offset + 2 ^ t.logSize
    · have miss : tileAt ts s = none := by
        rw [tileAt, List.find?_eq_none]
        intro a ha
        have := separate a ha
        simp only [decide_eq_true_eq]
        omega
      rw [miss]
      simp [tileAt, hit]
    · simp [tileAt, hit]

/-- Every present class occurs once in the live blocks.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::from_shared` -/
private theorem sum_shared (point : Fin n → R) (rows : Option (Fin n → R))
    (value : MOpcode → R) (layout : MLayout) (tiles : List SharedTile)
    (ha : layout.Admitted) (valid : TilesAdmitted layout.counts n tiles) :
    (∑ s : Fin (2 ^ n), match tileAt tiles s with
      | none => 0
      | some t => cubeWeight point s * rowWeight rows s * value t.opcode) =
      (layout.classBlocks.map fun block =>
        sharedMass tiles block.opcode point rows * value block.opcode).sum := by
  have nodup : MOpcode.all.Nodup := by decide
  have all (op : MOpcode) : op ∈ MOpcode.all := by
    rcases op with op | op <;> cases op <;> decide
  simp only [MLayout.classBlocks, List.map_map, Function.comp_def]
  rw [← List.sum_toFinset _ (nodup.filter _)]
  have packing := LayoutProof.tile_packing valid
  refine sum_tiles _ _ _ _ _ ?_ ?_
  · intro tile member
    have live := (LayoutProof.tile_mem layout.counts tile.opcode tile.localStart).mp
      ⟨tile, valid.2.2.2 ▸ member, 0, Nat.two_pow_pos _, rfl, Nat.add_zero _⟩
    have present := Nat.ne_of_gt (lt_of_le_of_lt (Nat.zero_le _) (live.trans_le (ha.live_le _)))
    exact ⟨Nat.mod_eq_zero_of_dvd (packing.aligned tile member), packing.bound member,
      by simp [all, present]⟩
  · have unique : (tiles.flatMap fun tile =>
        LayoutProof.span tile.offset (2 ^ tile.logSize)).Nodup := by
      rw [packing.cover]
      exact List.nodup_range
    apply (List.nodup_flatMap.mp unique).2.imp
    intro left right disjoint
    by_contra overlap
    have leftSize := Nat.two_pow_pos left.logSize
    have rightSize := Nat.two_pow_pos right.logSize
    have shared : max left.offset right.offset ∈ LayoutProof.span left.offset (2 ^ left.logSize) :=
      LayoutProof.mem_span.mpr (by omega)
    exact disjoint shared (LayoutProof.mem_span.mpr (by omega))

end ConfiguredWeights

open ConfiguredWeights

/-- The constant formula sums all padded slots per class or all live slots per tile.
`crates/binary-jolt-verifier/src/bitz/piop/claims.rs::block_constant` -/
theorem configuredFormConstantProof : ConfiguredFormConstantAt := by
  intro plan prime equation side point
  cases hp : plan.layout.placement with
  | perClass rectangles =>
    exact perClass_formConstantAt plan.layout rectangles hp plan.admitted
      plan.bounded prime equation side point
  | shared width tiles =>
    have hadm := plan.admitted.2.2
    rw [hp] at hadm
    obtain ⟨blocks, _, _, _, valid⟩ := hadm
    let value (op : MOpcode) : ZMod prime := op.integerClass.formConstant equation side
    refine Eq.trans ?_ ((sum_shared point none value plan.layout tiles plan.admitted valid).trans ?_)
    · unfold IntegerSystem.formConstantAt multilinearAt
      refine Finset.sum_congr rfl fun s _ => ?_
      change cubeWeight point s * ((plan.layout.slotForm equation side s).constant : ZMod prime) = _
      simp only [MLayout.slotForm, slotRecord_shared hp]
      cases tileAt tiles s <;> simp [value, rowWeight]
    · exact congrArg (fun bs : List Block => (bs.map fun b =>
        sharedMass tiles b.opcode point none * value b.opcode).sum) blocks.symm

namespace ConfiguredWeights

/-- Group the bit query by record, retaining the equation, side and bit sums inside it. -/
private theorem query_by_record (system : IntegerSystem) (prime : ℕ)
    (point : Fin system.logRecords → ZMod prime)
    (claims : Fin (3 * system.equationCount) → ZMod prime)
    (bits : Fin system.logBits → ZMod prime) :
    multilinearAt bits (system.queryWeight prime point claims) =
      ∑ s : Fin (2 ^ system.logRecords), cubeWeight point s.val *
        ∑ e, ∑ d, claims (system.claimIndex e d) *
          ∑ i : Fin (2 ^ system.logBits), cubeWeight bits i.val *
            ((system.form e d s).coefficient i : ZMod prime) := by
  simp only [multilinearAt, IntegerSystem.queryWeight, Finset.mul_sum]
  calc
    _ = ∑ i : Fin (2 ^ system.logBits), ∑ s : Fin (2 ^ system.logRecords),
        ∑ e, ∑ d, cubeWeight bits i * (claims (system.claimIndex e d) *
          (cubeWeight point s * ((system.form e d s).coefficient i : ZMod prime))) :=
      Finset.sum_congr rfl fun _ _ => Finset.sum_comm_cycle
    _ = _ := by
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun s _ => ?_
      rw [← Finset.sum_comm_cycle]
      refine Finset.sum_congr rfl fun e _ => Finset.sum_congr rfl fun d _ =>
        Finset.sum_congr rfl fun i _ => ?_
      ring

/-- Unused equation slots have zero coefficient in the class. -/
private theorem sum_claims (system : IntegerSystem) (prime : ℕ)
    (claims : Fin (3 * system.equationCount) → ZMod prime)
    (op : MOpcode) (count : op.integerClass.equations.length ≤ system.equationCount)
    (c : ℕ) :
    (∑ e, ∑ d, claims (system.claimIndex e d) *
      (op.integerClass.bitCoefficient e d c : ZMod prime)) =
      classBitWeight op (fun i => if h : i < 3 * system.equationCount then claims ⟨i, h⟩ else 0) c := by
  rw [Finset.sum_fin_eq_sum_range, classBitWeight]
  symm
  refine Eq.trans ?_ (Finset.sum_subset (Finset.range_mono count) ?_)
  · refine Finset.sum_congr rfl fun e he => ?_
    have he' := lt_of_lt_of_le (Finset.mem_range.mp he) count
    rw [dite_eq_left he']
    refine Finset.sum_congr rfl fun d _ => ?_
    have hd := d.index.isLt
    rw [dite_eq_left (show 3 * e + d.index.val < 3 * system.equationCount by omega)]
    rfl
  · intro e he hne
    have past : op.integerClass.equations.length ≤ e := Nat.le_of_not_lt
      (fun h => hne (Finset.mem_range.mpr h))
    simp [Finset.mem_range.mp he, IntegerClass.bitCoefficient, List.getElem?_eq_none past]

/-- Each logical column appears at one position in a shared row. -/
private theorem shared_column (layout : MLayout) (prime width : ℕ) (tiles : List SharedTile)
    (placement : layout.placement = .shared width tiles)
    (size : layout.logBits = layout.logSlots + width)
    (bits : Fin layout.logBits → ZMod prime) (s : Fin (2 ^ layout.logSlots))
    (op : MOpcode) (idx : ℕ) (slot : layout.slotRecord s = some (op, idx))
    (fits : op.integerClass.logicalBits ≤ 2 ^ width) (e : ℕ) (d : FormSide) :
    (∑ i : Fin (2 ^ layout.logBits), cubeWeight bits i *
      ((layout.slotForm e d s).coefficient i : ZMod prime)) =
      ∑ c ∈ Finset.range op.integerClass.logicalBits,
        cubeWeight (subPoint bits 0 width) c * cubeWeight (subPoint bits width layout.logSlots) s *
          (op.integerClass.bitCoefficient e d c : ZMod prime) := by
  simp only [MLayout.slotForm, slot, Int.cast_sum, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun c hc => ?_
  have low := lt_of_lt_of_le (Finset.mem_range.mp hc) fits
  have bound : c + 2 ^ width * s.val < 2 ^ layout.logBits := by
    rw [size, Nat.add_comm layout.logSlots, pow_add]
    have : 2 ^ width * (s.val + 1) ≤ 2 ^ width * 2 ^ layout.logSlots :=
      Nat.mul_le_mul_left _ s.isLt
    rw [Nat.mul_succ] at this
    omega
  let pos : Fin (2 ^ layout.logBits) := ⟨c + 2 ^ width * s.val, bound⟩
  rw [Finset.sum_eq_single pos]
  · have hpos : layout.bitPosition s c = some pos.val := by
      simp [MLayout.bitPosition, placement, low, pos]
    rw [ite_eq_left hpos]
    have hweight := cubeWeight_split (size.trans (Nat.add_comm _ _)) bits s c low
    rw [show pos.val = 2 ^ width * s.val + c from Nat.add_comm _ _, hweight]
  · intro i _ hne
    have diff : layout.bitPosition s c ≠ some i.val := by
      simp only [MLayout.bitPosition, placement, ite_eq_left low, ne_eq, Option.some.injEq]
      exact fun h => hne (Fin.ext h.symm)
    simp [diff]
  · simp

/-- Sum the equation weights of a shared row after splitting off its high coordinates. -/
private theorem shared_row (layout : MLayout) (bounded : layout.ResidualBounded)
    (prime width : ℕ) (tiles : List SharedTile) (placement : layout.placement = .shared width tiles)
    (size : layout.logBits = layout.logSlots + width) (bits : Fin layout.logBits → ZMod prime)
    (claims : Fin (3 * layout.equationCount) → ZMod prime)
    (s : Fin (2 ^ layout.logSlots)) (op : MOpcode) (idx : ℕ)
    (slot : layout.slotRecord s = some (op, idx)) (fits : op.integerClass.logicalBits ≤ 2 ^ width)
    (count : op.integerClass.equations.length ≤ layout.equationCount) :
    (∑ e, ∑ d, claims ((layout.toIntegerSystem bounded).claimIndex e d) *
        ∑ i : Fin (2 ^ layout.logBits), cubeWeight bits i *
          ((layout.slotForm e d s).coefficient i : ZMod prime)) =
      cubeWeight (subPoint bits width layout.logSlots) s *
        ∑ c ∈ Finset.range op.integerClass.logicalBits,
          cubeWeight (subPoint bits 0 width) c *
            classBitWeight op (fun i => if h : i < 3 * layout.equationCount then claims ⟨i, h⟩ else 0) c := by
  simp only [shared_column layout prime width tiles placement size bits s op idx slot fits,
    Finset.mul_sum]
  rw [Finset.sum_comm_cycle]
  refine Finset.sum_congr rfl fun c _ => ?_
  refine Eq.trans ?_ (congrArg (fun v => cubeWeight (subPoint bits width layout.logSlots) s *
    (cubeWeight (subPoint bits 0 width) c * v))
    (sum_claims (layout.toIntegerSystem bounded) prime claims op count c))
  simp only [Finset.mul_sum]
  refine Finset.sum_congr rfl fun e _ => Finset.sum_congr rfl fun d _ => ?_
  ring

end ConfiguredWeights

open ConfiguredWeights

/-- Per-class rectangles and shared tiles both evaluate the logical bit query.
`crates/binary-jolt-verifier/src/bitz/piop/weight/mod.rs::coefficient_at` -/
theorem configuredCoefficientProof : ConfiguredCoefficientAt := by
  intro plan prime point claims bits
  let weights := fun i : ℕ =>
    if h : i < 3 * plan.system.equationCount then claims ⟨i, h⟩ else 0
  dsimp only
  cases hp : plan.layout.placement with
  | perClass rectangles =>
    exact perClass_coefficientAt plan.layout rectangles hp plan.admitted plan.bounded prime
      point claims bits
  | shared width tiles =>
    have hadm := plan.admitted.2.2
    rw [hp] at hadm
    obtain ⟨blocks, _, widthEq, size, valid⟩ := hadm
    let rows := subPoint bits width plan.layout.logSlots
    let value (op : MOpcode) := ∑ c ∈ Finset.range op.integerClass.logicalBits,
      cubeWeight (subPoint bits 0 width) c * classBitWeight op weights c
    rw [query_by_record]
    refine Eq.trans ?_ ((sum_shared point (some rows) value plan.layout tiles plan.admitted valid).trans ?_)
    · refine Finset.sum_congr rfl fun s _ => ?_
      cases hit : tileAt tiles s with
      | none =>
        have empty : plan.layout.slotRecord s = none := by
          simp only [slotRecord_shared hp, hit, Option.map_none]
        simp [ConfiguredLayout.system, MLayout.toIntegerSystem, MLayout.slotForm, empty]
      | some t =>
        have present := LayoutProof.tile_block (l := plan.layout) plan.admitted blocks valid.2.2.2
          (List.mem_of_find?_eq_some hit)
        have occurs (f : MOpcode → ℕ) :
            f t.opcode ≤ (plan.layout.blocks.map fun b => f b.opcode).foldr max 0 := by
          refine List.le_max_of_le ?_ le_rfl
          obtain ⟨block, member, opcode⟩ := List.mem_map.mp present
          exact List.mem_map.mpr ⟨block, member, congrArg f opcode⟩
        have fits : t.opcode.integerClass.logicalBits ≤ 2 ^ width := by
          rw [widthEq]
          exact le_trans (occurs fun op => op.integerClass.logicalBits)
            (Nat.le_pow_clog (by decide) _)
        have count : t.opcode.integerClass.equations.length ≤ plan.layout.equationCount :=
          le_trans (occurs fun op => op.integerClass.equations.length) (le_max_right _ _)
        have found : plan.layout.slotRecord s = some (t.opcode, t.localStart + (s.val - t.offset)) := by
          simp only [slotRecord_shared hp, hit, Option.map_some]
        exact (congrArg (cubeWeight point s * ·)
          (shared_row plan.layout plan.bounded prime width tiles hp size bits claims s t.opcode _
            found fits count)).trans (mul_assoc _ _ _).symm
    · exact congrArg (fun bs : List Block => (bs.map fun b =>
        sharedMass tiles b.opcode point (some rows) * value b.opcode).sum) blocks.symm

end BinaryJoltQed.Piop.Integer
