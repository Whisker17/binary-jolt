import BinaryJoltQed.Piop.Integer.Records.Defs.Layout

/-!
# Dyadic intervals of the M layouts

In both layouts, every live record occurs in the slot table and the rectangles of each block
cover its logical columns exactly once. A P1 block holds one rank span of its class.
-/

namespace BinaryJoltQed.Piop.Integer.Records.LayoutProof

variable {α : Type}

/-- The consecutive indices of an interval, in local order. -/
def span (offset size : ℕ) : List ℕ := (List.range size).map (offset + ·)

/-- Membership in a half-open interval. -/
theorem mem_span {start size x : ℕ} :
    x ∈ span start size ↔ start ≤ x ∧ x < start + size := by
  simp only [span, List.mem_map, List.mem_range]
  constructor
  · rintro ⟨i, hi, rfl⟩
    omega
  · intro h
    exact ⟨x - start, by omega, by omega⟩

/-- A packing is consecutive, and each offset is a multiple of the interval size. -/
structure Packed (xs : List α) (off lg : α → ℕ) (limit : ℕ) : Prop where
  cover : xs.flatMap (fun x => span (off x) (2 ^ lg x)) =
    List.range (xs.map fun x => 2 ^ lg x).sum
  aligned : ∀ x ∈ xs, 2 ^ lg x ∣ off x
  fits : (xs.map fun x => 2 ^ lg x).sum ≤ limit

/-- Placing powers of two in descending order preserves alignment. -/
private theorem pack_sorted (off lg : α → ℕ) (place : ℕ → List α → List α)
    (put : α → ℕ → α) (empty : ∀ n, place n [] = [])
    (step : ∀ n a xs, place n (a :: xs) = put a n :: place (n + 2 ^ lg a) xs)
    (hoff : ∀ a n, off (put a n) = n) (hlg : ∀ a n, lg (put a n) = lg a)
    (xs : List α) (limit : ℕ)
    (fits : ((place 0 (xs.mergeSort fun a b => decide (lg b ≤ lg a))).map
      fun x => 2 ^ lg x).sum ≤ limit) :
    Packed (place 0 (xs.mergeSort fun a b => decide (lg b ≤ lg a))) off lg limit := by
  have go (ys : List α) (sorted : ys.Pairwise fun a b => lg b ≤ lg a)
      (n : ℕ) (div : ∀ a ∈ ys, 2 ^ lg a ∣ n) :
      (List.range n ++ (place n ys).flatMap fun a => span (off a) (2 ^ lg a)) =
        List.range (n + ((place n ys).map fun a => 2 ^ lg a).sum) ∧
      ∀ a ∈ place n ys, 2 ^ lg a ∣ off a := by
    induction ys generalizing n with
    | nil => simp [empty]
    | cons a ys ih =>
      obtain ⟨smaller, sorted⟩ := List.pairwise_cons.mp sorted
      obtain ⟨cover, aligned⟩ := ih sorted (n + 2 ^ lg a) fun b hb =>
        dvd_add (div b (by simp [hb])) (pow_dvd_pow _ (smaller b hb))
      rw [step, List.flatMap_cons, List.map_cons, List.sum_cons, hoff, hlg,
        ← List.append_assoc, ← Nat.add_assoc, List.forall_mem_cons]
      rw [hoff, hlg]
      exact ⟨by simpa [List.range_add, span, List.append_assoc] using cover,
        div a (by simp), aligned⟩
  have sorted := List.pairwise_mergeSort (le := fun a b => decide (lg b ≤ lg a))
    (by simp; intros; omega) (by simp; intros; omega) xs
  obtain ⟨cover, aligned⟩ := go _ (sorted.imp fun h => of_decide_eq_true h) 0
    (fun _ _ => dvd_zero _)
  exact ⟨by simpa using cover, aligned, fits⟩

/-- An interval ends within the packing. -/
theorem Packed.bound {xs : List α} {off lg : α → ℕ} {limit : ℕ}
    (p : Packed xs off lg limit) {a : α} (ha : a ∈ xs) : off a + 2 ^ lg a ≤ limit := by
  have pos : 0 < 2 ^ lg a := by positivity
  have h : off a + 2 ^ lg a - 1 ∈ xs.flatMap (fun x => span (off x) (2 ^ lg x)) :=
    List.mem_flatMap.mpr ⟨a, ha, mem_span.mpr (by omega)⟩
  rw [p.cover, List.mem_range] at h
  have := p.fits
  omega

/-- Disjoint flattened ranges give a unique containing entry. -/
theorem unique_span {xs : List α} {f : α → List ℕ} (h : (xs.flatMap f).Nodup)
    {a b : α} (ha : a ∈ xs) (hb : b ∈ xs) {i : ℕ} (hia : i ∈ f a) (hib : i ∈ f b) :
    a = b := by
  by_contra ne
  have pair := (List.nodup_flatMap.mp h).2
  let : Std.Symm (fun x y => List.Disjoint (f x) (f y)) := ⟨fun _ _ d => d.symm⟩
  exact pair.forall ha hb ne hia hib

/-- The unique matching entry is the result of the search. -/
theorem find_unique {xs : List α} {p : α → Bool} {x : α} (hx : x ∈ xs) (hit : p x)
    (uniq : ∀ y ∈ xs, p y → y = x) : xs.find? p = some x := by
  cases h : xs.find? p with
  | none => exact False.elim (List.find?_eq_none.mp h x hx hit)
  | some y => exact congrArg some (uniq _ (List.mem_of_find?_eq_some h) (List.find?_some h))

/-- A unique key determines the matching index. -/
theorem index_of_key {β : Type} {xs : List α} {key : α → β} (nd : (xs.map key).Nodup)
    {p : α → Bool} {a : α} {i : ℕ} (get : xs[i]? = some a) (hit : p a)
    (uniq : ∀ b ∈ xs, p b → key b = key a) : xs.findIdx? p = some i := by
  obtain ⟨hi, rfl⟩ := List.getElem?_eq_some_iff.mp get
  refine List.findIdx?_eq_some_iff_getElem.mpr ⟨hi, hit, ?_⟩
  intro j hji hj
  have hj' := hji.trans hi
  have he : (xs.map key)[j]'(by simpa) = (xs.map key)[i]'(by simpa) := by
    simpa using uniq xs[j] (List.getElem_mem _) hj
  exact hji.ne (nd.getElem_inj_iff.mp he)

/-- Reading the set bits from high to low enumerates consecutive intervals. -/
private theorem dyadic_ranges (n : ℕ) :
    (dyadicExponents n).flatMap (fun j =>
      (List.range (2 ^ j)).map (dyadicStart n j + ·)) = List.range n := by
  let cut := fun k : ℕ => n / 2 ^ k * 2 ^ k
  have cover (k : ℕ) :
      List.range (cut k) ++
        (((List.range k).filter n.testBit).reverse.flatMap fun j =>
          (List.range (2 ^ j)).map (dyadicStart n j + ·)) = List.range n := by
    induction k with
    | zero => simp [cut]
    | succ k ih =>
      have step : cut k = cut (k + 1) + n / 2 ^ k % 2 * 2 ^ k := by
        unfold cut
        rw [pow_succ, ← Nat.div_div_eq_div_mul, mul_comm (2 ^ k) 2, ← mul_assoc,
          ← add_mul, Nat.div_add_mod' (n / 2 ^ k) 2]
      rw [List.range_succ, List.filter_append, List.reverse_append, List.flatMap_append,
        ← List.append_assoc]
      by_cases h : n / 2 ^ k % 2 = 1
      · rw [h, one_mul] at step
        rw [step, List.range_add] at ih
        simpa [Nat.testBit_eq_decide_div_mod_eq, h, dyadicStart, cut] using ih
      · have hz : n / 2 ^ k % 2 = 0 := by omega
        rw [hz, zero_mul, add_zero] at step
        rw [step] at ih
        simpa [Nat.testBit_eq_decide_div_mod_eq, h] using ih
  simpa [cut, Nat.div_eq_of_lt (Nat.lt_log2_self (n := n)), dyadicExponents] using
    cover (n.log2 + 1)

/-- The local records of a tile do not depend on its global offset. -/
private def tileRecords (tile : SharedTile) : List (MOpcode × ℕ) :=
  (List.range (2 ^ tile.logSize)).map fun i => (tile.opcode, tile.localStart + i)

/-- Assigning global offsets leaves the sequence of local records unchanged. -/
private theorem place_records (tiles : List SharedTile) (start : ℕ) :
    (placeTiles start tiles).flatMap tileRecords = tiles.flatMap tileRecords := by
  induction tiles generalizing start with
  | nil => rfl
  | cons tile rest ih => rw [placeTiles, List.flatMap_cons, ih, List.flatMap_cons]; rfl

/-- Sorting the dyadic tiles permutes the concatenated live opcode ranges. -/
private theorem records_perm (counts : MOpcode → ℕ) :
    ((canonicalTiles counts).flatMap tileRecords).Perm
      (MOpcode.all.flatMap fun op => (List.range (counts op)).map (Prod.mk op)) := by
  unfold canonicalTiles
  rw [place_records]
  refine (List.Perm.flatMap_right _ (List.mergeSort_perm _ _)).trans ?_
  rw [List.flatMap_assoc]
  apply List.Perm.flatMap (List.Perm.refl _)
  intro op _
  rw [List.flatMap_map]
  exact List.Perm.of_eq (by
    simpa [List.map_flatMap, List.map_map, Function.comp_def, tileRecords] using
      congrArg (List.map (Prod.mk op)) (dyadic_ranges (counts op)))

/-- Packing gives disjoint intervals. -/
theorem Packed.unique {xs : List α} {off lg : α → ℕ} {limit : ℕ}
    (p : Packed xs off lg limit) {a b : α} (ha : a ∈ xs) (hb : b ∈ xs) {i : ℕ}
    (hia : off a ≤ i ∧ i < off a + 2 ^ lg a) (hib : off b ≤ i ∧ i < off b + 2 ^ lg b) :
    a = b :=
  unique_span (f := fun a => span (off a) (2 ^ lg a)) (by rw [p.cover]; exact List.nodup_range)
    ha hb (mem_span.mpr hia) (mem_span.mpr hib)

/-- Each present opcode occurs in exactly one block. -/
theorem live_keys (counts : MOpcode → ℕ) :
    ((liveBlocks counts).map Block.opcode).Nodup := by
  have nd : MOpcode.all.Nodup := by decide
  simpa [liveBlocks, Function.comp_def] using nd.filter (fun op => decide (counts op ≠ 0))

/-- Membership in the catalog is exhaustive. -/
theorem catalog_mem (op : MOpcode) : op ∈ MOpcode.all := by
  rcases op with op | op <;> cases op <;> decide

/-- The live list includes the canonical block of any nonempty class. -/
theorem live_mem {counts : MOpcode → ℕ} {op : MOpcode} (h : counts op ≠ 0) :
    (⟨op, counts op, Nat.clog 2 (counts op), 0⟩ : Block) ∈ liveBlocks counts :=
  List.mem_map.mpr ⟨op, List.mem_filter.mpr ⟨catalog_mem _, decide_eq_true h⟩, rfl⟩

/-- A prefix sum of nonincreasing powers of two gives aligned offsets and no gaps.
`crates/binary-jolt-arith/src/family/capacity/slots.rs::SlotSpans::with_widen_mask` -/
private theorem prefix_pack {β : Type} (xs : List α) (size : α → ℕ) (put : α → ℕ → β)
    (off lg : β → ℕ) (sorted : xs.Pairwise fun a b => size b ≤ size a)
    (offset : ∀ a n, off (put a n) = n) (height : ∀ a n, lg (put a n) = size a) :
    let placed := xs.zipIdx.map fun (a, i) => put a ((xs.take i).map fun x => 2 ^ size x).sum
    Packed placed off lg (2 ^ Nat.clog 2 (placed.map fun b => 2 ^ lg b).sum) := by
  let place := fun (n : ℕ) (ys : List α) => ys.zipIdx.map fun (a, i) =>
    put a (n + ((ys.take i).map fun x => 2 ^ size x).sum)
  have step (a : α) (ys : List α) (n : ℕ) :
      place n (a :: ys) = put a n :: place (n + 2 ^ size a) ys := by
    simp only [place, List.zipIdx_cons, List.zipIdx_succ, List.map_cons, List.map_map,
      Function.comp_def, List.take_zero, List.map_nil, List.sum_nil, Nat.add_zero,
      List.take_succ_cons, List.sum_cons, ← Nat.add_assoc]
  have go (n : ℕ) (div : ∀ x ∈ xs, 2 ^ size x ∣ n) :
      List.range n ++ (place n xs).flatMap (fun b => span (off b) (2 ^ lg b)) =
        List.range (n + ((place n xs).map fun b => 2 ^ lg b).sum) ∧
      ∀ b ∈ place n xs, 2 ^ lg b ∣ off b := by
    induction xs generalizing n with
    | nil => simp [place]
    | cons a xs ih =>
      obtain ⟨smaller, tail⟩ := List.pairwise_cons.mp sorted
      obtain ⟨cover, aligned⟩ := ih tail (n + 2 ^ size a) fun b hb =>
        dvd_add (div b (by simp [hb])) (pow_dvd_pow _ (smaller b hb))
      rw [step, List.flatMap_cons, List.map_cons, List.sum_cons, offset, height,
        ← List.append_assoc, ← Nat.add_assoc, List.forall_mem_cons, offset, height]
      exact ⟨by simpa [List.range_add, span, List.append_assoc] using cover,
        div a (by simp), aligned⟩
  obtain ⟨cover, aligned⟩ := go 0 (fun _ _ => dvd_zero _)
  exact ⟨by simpa [place] using cover, by simpa [place] using aligned,
    Nat.le_pow_clog (by decide) _⟩

/-- Changing representation preserves a packing when the heights and offsets agree.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::from_bigint_plan` -/
private theorem Packed.map {β : Type} {xs : List α} {off lg : α → ℕ} {n : ℕ}
    (pack : Packed xs off lg n) (f : α → β) (base size : β → ℕ)
    (offset : ∀ a, base (f a) = off a) (height : ∀ a ∈ xs, size (f a) = lg a) :
    Packed (xs.map f) base size n := by
  have sizes : (xs.map f).map (fun b => 2 ^ size b) = xs.map (fun a => (2 : ℕ) ^ lg a) := by
    rw [List.map_map]
    exact List.map_congr_left fun a ha => congrArg (fun k => (2 : ℕ) ^ k) (height a ha)
  constructor
  · rw [sizes, ← pack.cover, List.flatMap_map]
    rw [List.flatMap_def, List.flatMap_def]
    exact congrArg List.flatten (List.map_congr_left fun a ha => by simp [offset, height a ha])
  · intro b hb
    obtain ⟨a, ha, rfl⟩ := List.mem_map.mp hb
    rw [offset, height a ha]
    exact pack.aligned a ha
  · rw [sizes]
    exact pack.fits

/-- Both P1 sorts order the largest intervals first. Ties use opcode and local offsets.
`crates/binary-jolt-arith/src/family/capacity/slots.rs::SlotSpans::with_widen_mask` -/
private theorem slot_packing (caps : MOpcode → ℕ) (mask : ℕ) :
    let layout := slotSpansWith caps mask
    Packed layout.spans SlotSpan.slotBase SlotSpan.logHeight (2 ^ Nat.clog 2 layout.equations) ∧
    Packed layout.pieces BitPiece.offset BitPiece.logArea (2 ^ Nat.clog 2 layout.bits) ∧
    layout.pieces.Pairwise (fun a b => b.logArea ≤ a.logArea) ∧
    ∀ p ∈ layout.pieces, p.span ∈ layout.spans := by
  unfold slotSpansWith
  extract_lets ranks sorted spans unplaced ordered pieces layout
  have inj : Function.Injective MOpcode.index := by
    intro x y
    rcases x with x | x <;> rcases y with y | y <;> cases x <;> cases y <;> decide
  have hs : sorted.Pairwise (fun a b => b.2.2 ≤ a.2.2) := by
    unfold sorted
    refine (List.pairwise_mergeSort ?_ ?_ _).imp ?_
    · intros; simp only [decide_eq_true_eq, ← inj.eq_iff] at *; omega
    · intros; simp only [Bool.or_eq_true, decide_eq_true_eq, ← inj.eq_iff]; omega
    · intro a b h; simp only [decide_eq_true_eq] at h; omega
  have ho : ordered.Pairwise (fun a b => b.logArea ≤ a.logArea) := by
    unfold ordered
    refine (List.pairwise_mergeSort ?_ ?_ _).imp ?_
    · intros; simp only [decide_eq_true_eq, ← inj.eq_iff] at *; omega
    · intros; simp only [Bool.or_eq_true, decide_eq_true_eq, ← inj.eq_iff]; omega
    · intro a b h; simp only [decide_eq_true_eq] at h; omega
  refine ⟨prefix_pack sorted (fun a => a.2.2)
    (fun a n => ⟨a.1, a.2.1, a.2.2, n⟩) SlotSpan.slotBase SlotSpan.logHeight hs
      (fun _ _ => rfl) (fun _ _ => rfl), prefix_pack ordered BitPiece.logArea
    (fun p n => {p with offset := n}) BitPiece.offset BitPiece.logArea ho
      (fun _ _ => rfl) (fun _ _ => rfl), ?_, ?_⟩
  · have equal : pieces.map BitPiece.logArea = ordered.map BitPiece.logArea := by
      conv_rhs => rw [← List.zipIdx_map_fst 0 ordered, List.map_map]
      simp only [pieces, List.map_map]
      rfl
    apply (List.pairwise_map (R := fun a b : ℕ => b ≤ a) (f := BitPiece.logArea)).mp
    change (pieces.map BitPiece.logArea).Pairwise _
    rw [equal, List.pairwise_map]
    exact ho
  intro p hp
  obtain ⟨⟨q, i⟩, hq, rfl⟩ := List.mem_map.mp hp
  have member : q ∈ ordered := by
    have m := List.mem_map_of_mem (f := Prod.fst) hq
    simpa only [List.zipIdx_map_fst] using m
  obtain ⟨a, ha, part⟩ := List.mem_flatMap.mp (List.mem_mergeSort.mp member)
  dsimp only at part
  split at part
  · obtain rfl := List.mem_singleton.mp part
    exact ha
  · obtain ⟨⟨_, _⟩, _, rfl⟩ := List.mem_map.mp part
    exact ha

/-- A P1 layout packs its blocks consecutively in the slot cube and its rectangles
consecutively in the bit cube, each aligned to its size. The layout is the P1 layout of some
declared capacities that bound the live counts.
`crates/binary-jolt-arith/src/family/capacity/slots.rs::SlotSpans::new`,
`crates/binary-jolt-verifier/src/bitz/plan/layout.rs::Layout::place` -/
theorem per_geometry {l : MLayout} {rs : List Rectangle}
    (hp : l.placement = .perClass rs) (ha : l.Admitted) :
    (∃ capacities : MOpcode → ℕ, (∀ op, l.counts op ≤ capacities op) ∧
      ∃ widenMask, l = p1Layout capacities l.counts widenMask) ∧
    Packed l.blocks Block.offset Block.logCapacity (2 ^ l.logSlots) ∧
    Packed rs Rectangle.offset (rectangleLogSize l.blocks) (2 ^ l.logBits) ∧
    ∀ r ∈ rs, r.block < l.blocks.length := by
  have selected := ha.2.2
  rw [hp] at selected
  obtain ⟨mask, _, eq⟩ := selected
  refine ⟨⟨l.capacities, ha.live_le, mask, eq⟩, ?_⟩
  generalize l.capacities = caps at eq
  generalize l.counts = counts at eq
  subst l
  obtain ⟨slots, bits, _, owners⟩ := slot_packing caps mask
  unfold p1Layout at hp ⊢
  extract_lets layout blocks rects
  have same : rects = rs := Placement.perClass.inj hp
  subst rs
  refine ⟨slots.map _ _ _ (fun _ => rfl) (fun _ _ => rfl),
    bits.map _ _ _ (fun _ => rfl) ?_, ?_⟩
  · intro p mem
    have found : layout.spans[layout.spans.findIdx (· == p.span)]? = some p.span :=
      List.getElem?_idxOf (owners p mem)
    simp only [rectangleLogSize, blocks, List.getElem?_map, found, Option.map_some, Option.getD_some]
    rfl
  · intro r hr
    obtain ⟨p, mem, rfl⟩ := List.mem_map.mp hr
    rw [List.length_map]
    exact List.idxOf_lt_length_iff.mpr (owners p mem)

/-- The number of slots of the canonical tiles is the sum of the counts. -/
private theorem tile_total (counts : MOpcode → ℕ) :
    ((canonicalTiles counts).map fun t => 2 ^ t.logSize).sum = (MOpcode.all.map counts).sum := by
  have h := (records_perm counts).length_eq
  simpa [List.length_flatMap, tileRecords] using h

/-- Admitted tiles occupy aligned intervals in the slot cube. The capacity check bounds
the total number of live records, and sorting by decreasing size gives alignment.
`crates/binary-jolt-arith/src/family/dyadic_tiles.rs::DyadicTiledTable::rv64m` -/
theorem tile_packing {counts : MOpcode → ℕ} {logSlots : ℕ} {tiles : List SharedTile}
    (admitted : TilesAdmitted counts logSlots tiles) :
    Packed tiles SharedTile.offset SharedTile.logSize (2 ^ logSlots) := by
  obtain ⟨_, _, fit, rfl⟩ := admitted
  rw [← tile_total] at fit
  unfold canonicalTiles at fit ⊢
  exact pack_sorted _ _ placeTiles (fun t n => {t with offset := n})
    (by intros; rfl) (by intros; rfl) (by intros; rfl) (by intros; rfl) _ _ fit

/-- The local intervals of distinct tiles of one opcode do not overlap. Sorting and
placing the tiles permutes the local records of each opcode.
`crates/binary-jolt-arith/src/family/dyadic_tiles.rs::DyadicTiledTable::from_counts` -/
theorem tile_intervals (counts : MOpcode → ℕ) :
    (canonicalTiles counts).Pairwise (fun a b => a.opcode = b.opcode →
      a.localStart + 2 ^ a.logSize ≤ b.localStart ∨ b.localStart + 2 ^ b.logSize ≤ a.localStart) := by
  have unique : ((canonicalTiles counts).flatMap tileRecords).Nodup := by
    apply (records_perm counts).nodup_iff.mpr
    refine List.nodup_flatMap.mpr ⟨fun op _ => List.nodup_range.map (by
      intro i j equal
      exact congrArg Prod.snd equal), ?_⟩
    have distinct : MOpcode.all.Nodup := by decide
    apply distinct.imp
    intro a b different record first second
    obtain ⟨i, _, rfl⟩ := List.mem_map.mp first
    obtain ⟨j, _, equal⟩ := List.mem_map.mp second
    exact different (congrArg Prod.fst equal.symm)
  apply (List.nodup_flatMap.mp unique).2.imp
  intro a b disjoint same
  by_contra overlap
  have sizeA := Nat.two_pow_pos a.logSize
  have sizeB := Nat.two_pow_pos b.logSize
  let i := max a.localStart b.localStart
  have first : (a.opcode, i) ∈ tileRecords a := by
    refine List.mem_map.mpr ⟨i - a.localStart, List.mem_range.mpr ?_, ?_⟩
    · unfold i
      omega
    · exact Prod.ext rfl (Nat.add_sub_of_le (le_max_left _ _))
  apply disjoint first
  rw [same]
  refine List.mem_map.mpr ⟨i - b.localStart, List.mem_range.mpr ?_, ?_⟩
  · unfold i
    omega
  · exact Prod.ext rfl (Nat.add_sub_of_le (le_max_right _ _))

/-- Shared admission supplies the common width and an aligned tile packing.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::from_shared` -/
theorem shared_geometry {l : MLayout} {w : ℕ} {ts : List SharedTile}
    (hp : l.placement = .shared w ts) (ha : l.Admitted) :
    l.blocks = l.classBlocks ∧ ts = canonicalTiles l.counts ∧
    Packed ts SharedTile.offset SharedTile.logSize (2 ^ l.logSlots) ∧
    w = Nat.clog 2 ((l.blocks.map fun b => b.opcode.integerClass.logicalBits).foldr max 0) ∧
    l.logBits = l.logSlots + w := by
  have h := ha.2.2
  rw [hp] at h
  obtain ⟨hb, _, hw, hn, admitted⟩ := h
  exact ⟨hb, admitted.2.2.2, tile_packing admitted, hw, hn⟩

/-- Each reserved opcode has one class block, independently of the number of rank spans.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::m_blocks` -/
theorem class_keys (l : MLayout) : (l.classBlocks.map Block.opcode).Nodup := by
  simpa [MLayout.classBlocks, liveBlocks, Function.comp_def] using live_keys l.capacities

/-- The class scan and the span scan visit the same opcodes. Only the span scan can repeat one.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::packed` -/
theorem class_opcodes {l : MLayout} (ha : l.Admitted) (op : MOpcode) :
    op ∈ l.blocks.map Block.opcode ↔ op ∈ l.classBlocks.map Block.opcode := by
  have h := ha.2.2
  cases hp : l.placement with
  | shared w ts => rw [(shared_geometry hp ha).1]
  | perClass rs =>
    rw [hp] at h
    obtain ⟨mask, _, same⟩ := h
    let caps := l.capacities
    let ranks := MOpcode.all.flatMap fun opcode =>
      (dyadicRanges (caps opcode)).map fun (first, log) => (opcode, first, log)
    let le := fun (left right : MOpcode × ℕ × ℕ) =>
      decide (right.2.2 < left.2.2 ∨ right.2.2 = left.2.2 ∧
        (left.1.index < right.1.index ∨ left.1 = right.1 ∧ left.2.1 ≤ right.2.1))
    have order : (l.blocks.map Block.opcode).Perm (ranks.map Prod.fst) := by
      conv_lhs => rw [same]
      simp only [p1Layout, slotSpansWith, List.map_map, Function.comp_def]
      refine List.Perm.trans ?_ ((List.mergeSort_perm ranks le).map Prod.fst)
      conv_rhs => rw [← List.zipIdx_map_fst 0 (ranks.mergeSort le), List.map_map]
      exact List.Perm.refl _
    rw [order.mem_iff]
    have nonempty : (∃ range, range ∈ dyadicRanges (caps op)) ↔ caps op ≠ 0 := by
      constructor
      · rintro ⟨x, hx⟩ zero
        simp [zero, dyadicRanges, dyadicExponents] at hx
      · intro pos
        apply List.exists_mem_of_ne_nil
        intro empty
        have ranges := dyadic_ranges (caps op)
        have none : dyadicExponents (caps op) = [] := List.map_eq_nil_iff.mp empty
        simp [none, pos] at ranges
    have classes : op ∈ l.classBlocks.map Block.opcode ↔ caps op ≠ 0 := by
      simp [MLayout.classBlocks, Function.comp_def, catalog_mem, caps]
    rw [classes, ← nonempty]
    constructor
    · intro member
      obtain ⟨⟨o, a, b⟩, hm, rfl⟩ := List.mem_map.mp member
      obtain ⟨c, _, hc⟩ := List.mem_flatMap.mp hm
      obtain ⟨⟨x,y⟩, hx, he⟩ := List.mem_map.mp hc
      cases he
      exact ⟨_, hx⟩
    · rintro ⟨⟨x, y⟩, hxy⟩
      exact List.mem_map.mpr ⟨(op, x, y), List.mem_flatMap.mpr
        ⟨op, catalog_mem op, List.mem_map.mpr ⟨(x, y), hxy, rfl⟩⟩, rfl⟩

/-- Tiles contain exactly the live local records. -/
theorem tile_mem (counts : MOpcode → ℕ) (op : MOpcode) (i : ℕ) :
    (∃ t ∈ canonicalTiles counts, ∃ j < 2 ^ t.logSize, t.opcode = op ∧ t.localStart + j = i) ↔
      i < counts op := by
  have h := (records_perm counts).mem_iff (a := (op, i))
  simpa [tileRecords, catalog_mem] using h

/-- Every tile belongs to a present class.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::from_shared` -/
theorem tile_block {l : MLayout} {ts : List SharedTile}
    (ha : l.Admitted) (hb : l.blocks = l.classBlocks) (ht : ts = canonicalTiles l.counts)
    {t : SharedTile} (mem : t ∈ ts) : t.opcode ∈ l.blocks.map Block.opcode := by
  subst ts
  have h := (tile_mem l.counts t.opcode t.localStart).mp
    ⟨t, mem, 0, by positivity, rfl, Nat.add_zero _⟩
  rw [hb]
  have pos := (Nat.zero_le _).trans_lt (h.trans_le (ha.live_le _))
  exact List.mem_map.mpr ⟨_, List.mem_map.mpr ⟨_, List.mem_filter.mpr
    ⟨catalog_mem _, decide_eq_true pos.ne'⟩, rfl⟩, rfl⟩

/-- The maximum dominates the value of every member. -/
theorem le_fold {xs : List α} {a : α} (ha : a ∈ xs) (f : α → ℕ) :
    f a ≤ (xs.map f).foldr max 0 := by
  induction xs with
  | nil => simp at ha
  | cons b xs ih =>
    rw [List.map_cons, List.foldr_cons]
    rcases List.mem_cons.mp ha with rfl | h
    · exact le_max_left _ _
    · exact le_trans (ih h) (le_max_right _ _)

/-- The stride accommodates every block's logical width. -/
theorem stride_le {l : MLayout} {w : ℕ}
    (hw : w = Nat.clog 2 ((l.blocks.map fun b => b.opcode.integerClass.logicalBits).foldr max 0))
    {op : MOpcode} (mem : op ∈ l.blocks.map Block.opcode) :
    op.integerClass.logicalBits ≤ 2 ^ w := by
  obtain ⟨b, hb, rfl⟩ := List.mem_map.mp mem
  rw [hw]
  exact (le_fold hb fun x => x.opcode.integerClass.logicalBits).trans (Nat.le_pow_clog (by decide) _)

/-- The global slot search finds a block at any of its local indices.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::packed` -/
theorem block_index {l : MLayout} {rs : List Rectangle} (hp : l.placement = .perClass rs)
    (ha : l.Admitted) {i : ℕ} {b : Block} (get : l.blocks[i]? = some b)
    {j : ℕ} (hj : j < 2 ^ b.logCapacity) :
    (l.blocks.findIdx? fun x => decide (x.offset ≤ b.offset + j ∧
      b.offset + j < x.offset + 2 ^ x.logCapacity)) = some i := by
  have pack := (per_geometry hp ha).2.1
  have distinct : (l.blocks.flatMap fun x => span x.offset (2 ^ x.logCapacity)).Nodup := by
    rw [pack.cover]
    exact List.nodup_range
  have disjoint := (List.nodup_flatMap.mp distinct).2
  obtain ⟨hi, rfl⟩ := List.getElem?_eq_some_iff.mp get
  have hit : l.blocks[i].offset ≤ l.blocks[i].offset + j ∧
      l.blocks[i].offset + j < l.blocks[i].offset + 2 ^ l.blocks[i].logCapacity := by omega
  refine List.findIdx?_eq_some_iff_getElem.mpr ⟨hi, decide_eq_true hit, ?_⟩
  intro k lt matchAt
  exact List.pairwise_iff_getElem.mp disjoint k i (lt.trans hi) hi lt
    (mem_span.mpr (of_decide_eq_true matchAt)) (mem_span.mpr hit)

/-- The slot of a block reads the record at the block's first rank plus the local index,
including padding.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::from_bigint_plan` -/
theorem slot_block {l : MLayout} {rs : List Rectangle} (hp : l.placement = .perClass rs)
    (ha : l.Admitted) {i : ℕ} {b : Block} (get : l.blocks[i]? = some b)
    {j : ℕ} (hj : j < 2 ^ b.logCapacity) :
    l.slotRecord (b.offset + j) = some (b.opcode, l.rankStarts.getD i 0 + j) := by
  simp only [MLayout.slotRecord, hp, block_index hp ha get hj, get, Option.bind_some,
    Option.map_some, Nat.add_sub_cancel_left]

/-- A slot of a shared tile reads its local record. -/
theorem slot_tile {l : MLayout} {w : ℕ} {ts : List SharedTile}
    (hp : l.placement = .shared w ts) (ha : l.Admitted)
    {t : SharedTile} (ht : t ∈ ts) {j : ℕ} (hj : j < 2 ^ t.logSize) :
    l.slotRecord (t.offset + j) = some (t.opcode, t.localStart + j) := by
  obtain ⟨_, _, pack, _⟩ := shared_geometry hp ha
  have hit : t.offset ≤ t.offset + j ∧ t.offset + j < t.offset + 2 ^ t.logSize := by omega
  have find := find_unique (p := fun x => decide (x.offset ≤ t.offset + j ∧
      t.offset + j < x.offset + 2 ^ x.logSize)) ht (decide_eq_true hit)
    fun _ hx h => pack.unique hx ht (of_decide_eq_true h) hit
  simp only [MLayout.slotRecord, hp, find, Option.map_some, Nat.add_sub_cancel_left]

/-- P1 orders spans by decreasing height. The heights for one opcode are precisely the
set bits of its reserved capacity.
`crates/binary-jolt-arith/src/family/capacity/slots.rs::SlotSpans::with_widen_mask` -/
theorem span_heights {l : MLayout} (ha : l.Admitted) {rs : List Rectangle}
    (hp : l.placement = .perClass rs) (op : MOpcode) :
    l.blocks.Pairwise (fun a b => b.logCapacity ≤ a.logCapacity) ∧
    (((l.blocks.filter fun b => b.opcode == op).map Block.logCapacity).Perm
      (dyadicExponents (l.capacities op))) := by
  have h := ha.2.2
  rw [hp] at h
  obtain ⟨mask, _, same⟩ := h
  let group := fun a : MOpcode =>
    (dyadicRanges (l.capacities a)).map fun (first, log) => (a, first, log)
  let ranks := MOpcode.all.flatMap group
  let le := fun (a b : MOpcode × ℕ × ℕ) =>
    decide (b.2.2 < a.2.2 ∨ b.2.2 = a.2.2 ∧
      (a.1.index < b.1.index ∨ a.1 = b.1 ∧ a.2.1 ≤ b.2.1))
  let key := fun b : Block => (b.opcode, b.logCapacity)
  let tag := fun a : MOpcode × ℕ × ℕ => (a.1, a.2.2)
  have keys : l.blocks.map key = (ranks.mergeSort le).map tag := by
    conv_lhs => rw [same]
    simp only [p1Layout, slotSpansWith, List.map_map]
    conv_rhs => rw [← List.zipIdx_map_fst 0 (ranks.mergeSort le), List.map_map]
    rfl
  constructor
  · have inj : Function.Injective MOpcode.index := by
      intro x y
      rcases x with x | x <;> rcases y with y | y <;> cases x <;> cases y <;> decide
    have sorted := List.pairwise_mergeSort (le := le)
      (by
        intro x y z hxy hyz
        simp only [le, decide_eq_true_eq] at hxy hyz ⊢
        rcases hxy with hxy | ⟨hxy, hxy'⟩
        · omega
        rcases hyz with hyz | ⟨hyz, hyz'⟩
        · omega
        refine Or.inr ⟨hyz.trans hxy, ?_⟩
        rcases hxy' with hxy' | ⟨eq1, hxy'⟩ <;> rcases hyz' with hyz' | ⟨eq2, hyz'⟩
        · exact Or.inl (hxy'.trans hyz')
        · exact Or.inl (eq2 ▸ hxy')
        · exact Or.inl (eq1.symm ▸ hyz')
        · exact Or.inr ⟨eq1.trans eq2, hxy'.trans hyz'⟩)
      (by
        intro a b
        simp only [le, Bool.or_eq_true, decide_eq_true_eq]
        rcases lt_trichotomy a.2.2 b.2.2 with lt | ht | gt
        · exact Or.inr (Or.inl lt)
        · rcases lt_trichotomy a.1.index b.1.index with lt | eq | gt
          · exact Or.inl (Or.inr ⟨ht.symm, Or.inl lt⟩)
          · rcases le_total a.2.1 b.2.1 with lo | hi
            · exact Or.inl (Or.inr ⟨ht.symm, Or.inr ⟨inj eq, lo⟩⟩)
            · exact Or.inr (Or.inr ⟨ht, Or.inr ⟨inj eq.symm, hi⟩⟩)
          · exact Or.inr (Or.inr ⟨ht, Or.inl gt⟩)
        · exact Or.inl (Or.inl gt)) ranks
    apply (List.pairwise_map (R := fun a b : MOpcode × ℕ => b.2 ≤ a.2) (f := key)).mp
    rw [keys, List.pairwise_map]
    exact sorted.imp fun h => (of_decide_eq_true h).elim Nat.le_of_lt (fun e => e.1.le)
  · have perm := ((List.Perm.of_eq keys).trans ((List.mergeSort_perm ranks le).map tag))
    have order := (perm.filter fun x => x.1 == op).map Prod.snd
    simp only [List.filter_map, List.map_map, Function.comp_def, tag, key, ranks,
      List.filter_flatMap] at order
    have eq (xs : List MOpcode) :
        (xs.flatMap fun a => (group a).filter fun x => x.1 == op) =
          (xs.filter fun a => a == op).flatMap group := by
      induction xs with
      | nil => rfl
      | cons a xs ih =>
        rw [List.flatMap_cons, ih]
        by_cases he : a = op
        · subst a; simp [group, List.filter_map, Function.comp_def]
        · simp [group, List.filter_map, he, Function.comp_def]
    have singleton : (MOpcode.all.filter fun a => a == op) = [op] := by
      rcases op with op | op <;> cases op <;> decide
    rw [eq, singleton] at order
    simpa [group, dyadicRanges, Function.comp_def] using order

/-- Each class occupies exactly its reserved number of slots across the P1 spans.
`crates/binary-jolt-arith/src/family/capacity/slots.rs::SlotSpans::with_widen_mask` -/
theorem span_total {l : MLayout} (ha : l.Admitted) {rs : List Rectangle}
    (hp : l.placement = .perClass rs) (op : MOpcode) :
    ((l.blocks.filter fun a => a.opcode == op).map fun a => 2 ^ a.logCapacity).sum =
      l.capacities op := by
  have cover := congrArg List.length (dyadic_ranges (l.capacities op))
  simp only [List.length_flatMap, List.length_map, List.length_range] at cover
  simpa only [List.map_map, Function.comp_def] using
    (((span_heights ha hp op).2.map fun j => (2 : ℕ) ^ j).sum_eq.trans cover)

/-- Every rank in the reserved prefix has a local index in one of its class spans.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::rank_start` -/
private theorem find_span (op : MOpcode) (bs : List Block) (j : ℕ)
    (lt : j < ((bs.filter fun b => b.opcode == op).map fun b => 2 ^ b.logCapacity).sum) :
    ∃ i b k, bs[i]? = some b ∧ b.opcode = op ∧ k < 2 ^ b.logCapacity ∧
      (((bs.take i).filter fun b => b.opcode == op).map fun b => 2 ^ b.logCapacity).sum + k = j := by
  induction bs generalizing j with
  | nil => simp at lt
  | cons a bs ih =>
    by_cases eq : a.opcode = op
    · by_cases inside : j < 2 ^ a.logCapacity
      · exact ⟨0, a, j, rfl, eq, inside, by simp⟩
      simp only [List.filter_cons, beq_iff_eq, eq, ↓reduceIte, List.map_cons, List.sum_cons] at lt
      obtain ⟨i, b, k, get, same, small, sum⟩ := ih (j - 2 ^ a.logCapacity) (by omega)
      refine ⟨i + 1, b, k, get, same, small, ?_⟩
      simp only [List.take_succ_cons, List.filter_cons, beq_iff_eq, eq, ↓reduceIte,
        List.map_cons, List.sum_cons]
      omega
    · simp only [List.filter_cons, beq_iff_eq, eq, ↓reduceIte] at lt
      obtain ⟨i, b, k, get, same, small, sum⟩ := ih j lt
      refine ⟨i + 1, b, k, get, same, small, ?_⟩
      simpa only [List.take_succ_cons, List.filter_cons, beq_iff_eq, eq, ↓reduceIte] using sum

/-- Every live record occurs in the slot cube.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::packed` -/
theorem live_slot {l : MLayout} (ha : l.Admitted) {op : MOpcode} {j : ℕ}
    (hj : j < l.counts op) :
    ∃ s < 2 ^ l.logSlots, l.slotRecord s = some (op, j) := by
  cases hp : l.placement with
  | perClass rs =>
    have bound := hj.trans_le (ha.live_le op)
    rw [← span_total ha hp] at bound
    obtain ⟨i, b, k, get, same, small, sum⟩ := find_span op l.blocks j bound
    have endSlot := (per_geometry hp ha).2.1.bound (List.mem_of_getElem? get)
    refine ⟨b.offset + k, by omega, ?_⟩
    rw [slot_block hp ha get small]
    simp [MLayout.rankStarts, hp, List.getD_eq_getElem?_getD, List.getElem?_map,
      List.getElem?_zipIdx, get, same, sum]
  | shared w ts =>
    obtain ⟨_, ht, pack, _⟩ := shared_geometry hp ha
    subst ts
    obtain ⟨t, mem, k, hk, rfl, rfl⟩ := (tile_mem _ _ _).mpr hj
    exact ⟨_, (Nat.add_lt_add_left hk _).trans_le (pack.bound mem), slot_tile hp ha mem hk⟩

/-- Every occupied slot has a class represented in the block list.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::packed` -/
theorem slot_class {l : MLayout} (ha : l.Admitted) {s i : ℕ} {op : MOpcode}
    (hs : l.slotRecord s = some (op, i)) : op ∈ l.blocks.map Block.opcode := by
  unfold MLayout.slotRecord at hs
  cases hp : l.placement with
  | perClass rs =>
    rw [hp] at hs
    obtain ⟨index, -, he⟩ := Option.bind_eq_some_iff.mp hs
    obtain ⟨b, get, he⟩ := Option.map_eq_some_iff.mp he
    exact List.mem_map.mpr ⟨b, List.mem_of_getElem? get, (Prod.mk.inj he).1⟩
  | shared w ts =>
    obtain ⟨hb, ht, _⟩ := shared_geometry hp ha
    rw [hp] at hs
    obtain ⟨t, find, he⟩ := Option.map_eq_some_iff.mp hs
    rw [← (Prod.mk.inj he).1]
    exact tile_block ha hb ht (List.mem_of_find?_eq_some find)

/-- Each occupied slot has enough equation slots and a large enough residual bound. -/
theorem class_limits {l : MLayout} (ha : l.Admitted) {s i : ℕ} {op : MOpcode}
    (hs : l.slotRecord s = some (op, i)) :
    op.integerClass.equations.length ≤ l.equationCount ∧ defectBits op ≤ l.logBound := by
  obtain ⟨b, hb, rfl⟩ := List.mem_map.mp (slot_class ha hs)
  exact ⟨(le_fold hb fun x => x.opcode.integerClass.equations.length).trans (le_max_right _ _),
    le_fold hb fun x => defectBits x.opcode⟩

end BinaryJoltQed.Piop.Integer.Records.LayoutProof

namespace BinaryJoltQed.Piop.Integer.Records.LeafProof

/-- Rectangles of a single block retain their local offsets and widths after placement.
`crates/binary-jolt-arith/src/family/capacity/slots.rs::SlotSpans::with_widen_mask` -/
def partsOf (i : ℕ) (rs : List Rectangle) : List (ℕ × ℕ) :=
  (rs.filter fun r => decide (r.block = i)).map fun r => (r.firstBit, r.logWidth)

/-- The local first bits and width exponents of the pieces of one rank span of a class with
`width` logical bits: one padded piece, or one piece per set bit of the width.
`crates/binary-jolt-arith/src/family/capacity/slots.rs::SlotSpans::with_widen_mask` -/
def classParts (width : ℕ) (split : Bool) : List (ℕ × ℕ) :=
  if split then dyadicRanges width else [(0, Nat.clog 2 width)]

open LayoutProof

/-- The span offsets are distinct because the packed intervals have positive size.
`crates/binary-jolt-arith/src/family/capacity/slots.rs::SlotSpans::with_widen_mask` -/
private theorem distinct_spans {xs : List SlotSpan} {n : ℕ}
    (pack : Packed xs SlotSpan.slotBase SlotSpan.logHeight n) : xs.Nodup := by
  have distinct : (xs.flatMap fun x => span x.slotBase (2 ^ x.logHeight)).Nodup := by
    rw [pack.cover]
    exact List.nodup_range
  refine (List.nodup_flatMap.mp distinct).2.imp ?_
  rintro a b disjoint rfl
  have hit : a.slotBase ∈ span a.slotBase (2 ^ a.logHeight) :=
    mem_span.mpr ⟨le_rfl, Nat.lt_add_of_pos_right (Nat.two_pow_pos _)⟩
  exact disjoint hit hit

/-- A split width has one piece per exponent in decreasing order. The first bit
is determined by that exponent.
`crates/binary-jolt-arith/src/family/capacity/slots.rs::SlotSpans::with_widen_mask` -/
private theorem ordered_parts {xs : List (ℕ × ℕ)} {width : ℕ} {split : Bool}
    (order : xs.Pairwise fun a b => b.2 ≤ a.2)
    (perm : xs.Perm (classParts width split)) : xs = classParts width split := by
  refine List.Perm.eq_of_pairwise ?_ order ?_ perm
  · intro a b ha hb hab hba
    have ha' := perm.mem_iff.mp ha
    cases split with
    | false => simp [classParts] at ha' hb; exact ha'.trans hb.symm
    | true =>
      obtain ⟨i, _, rfl⟩ := List.mem_map.mp ha'
      obtain ⟨j, _, rfl⟩ := List.mem_map.mp hb
      exact congrArg (fun k => (dyadicStart width k, k)) (Nat.le_antisymm hba hab)
  · cases split with
    | false => simp [classParts]
    | true =>
      simp only [classParts, ↓reduceIte, dyadicRanges, List.pairwise_map,
        dyadicExponents, List.pairwise_reverse]
      exact (List.pairwise_lt_range.filter _).imp fun h => h.le

/-- Filtering by one index retains the pieces of just its owner.
`crates/binary-jolt-verifier/src/bitz/plan/layout.rs::Layout::place` -/
private theorem one_span {xs : List SlotSpan} (unique : xs.Nodup)
    (pieces : SlotSpan → List BitPiece) (pick : SlotSpan → Bool)
    (owns : ∀ a p, p ∈ pieces a → p.span = a)
    {a : SlotSpan} (mem : a ∈ xs) (selected : ∀ b ∈ xs, pick b = true ↔ b = a) :
    ((xs.flatMap pieces).filter fun p => pick p.span) = pieces a := by
  induction xs with
  | nil => contradiction
  | cons b xs ih =>
    obtain ⟨absent, distinct⟩ := List.nodup_cons.mp unique
    rw [List.flatMap_cons, List.filter_append]
    rcases List.mem_cons.mp mem with rfl | tail
    · rw [List.filter_eq_self.mpr, List.filter_eq_nil_iff.mpr, List.append_nil]
      · intro p h hp
        obtain ⟨c, hc, hit⟩ := List.mem_flatMap.mp h
        rw [owns c p hit] at hp
        exact absent (((selected _ (List.mem_cons_of_mem _ hc)).mp hp) ▸ hc)
      · intro p h
        rw [owns _ p h]
        exact (selected _ List.mem_cons_self).mpr rfl
    · rw [List.filter_eq_nil_iff.mpr, List.nil_append]
      · exact ih distinct tail (fun c hc => selected c (List.mem_cons_of_mem _ hc))
      · intro p h hp
        rw [owns b p h] at hp
        exact absent (((selected _ List.mem_cons_self).mp hp).symm ▸ tail)

/-- Sorting by area preserves the decreasing column widths within a fixed span.
`crates/binary-jolt-arith/src/family/capacity/slots.rs::SlotSpans::with_widen_mask` -/
private theorem span_parts (caps : MOpcode → ℕ) (mask : ℕ) (i : ℕ) (a : SlotSpan)
    (get : (slotSpansWith caps mask).spans[i]? = some a) :
    let layout := slotSpansWith caps mask
    ∃ split, ((layout.pieces.filter fun p =>
        decide (layout.spans.findIdx (· == p.span) = i)).map fun p => (p.firstBit, p.logWidth)) =
      classParts a.opcode.integerClass.logicalBits split := by
  obtain ⟨pack, _, sortedPieces, owners⟩ := slot_packing caps mask
  have unique := distinct_spans pack
  unfold slotSpansWith
  extract_lets ranks sorted spans unplaced ordered pieces layout
  change spans[i]? = some a at get
  change spans.Nodup at unique
  let pick := fun s : SlotSpan => decide (spans.findIdx (· == s) = i)
  have selected (b : SlotSpan) (hb : b ∈ spans) : pick b = true ↔ b = a := by
    change decide (spans.idxOf b = i) = true ↔ _
    rw [decide_eq_true_eq]
    constructor
    · intro eq
      rw [← eq, List.getElem?_idxOf hb] at get
      exact Option.some.inj get
    · rintro rfl
      obtain ⟨hi, rfl⟩ := List.getElem?_eq_some_iff.mp get
      exact unique.idxOf_getElem i hi
  let columns := fun p : BitPiece => (p.firstBit, p.logWidth)
  let group := fun s : SlotSpan =>
    let width := s.opcode.integerClass.logicalBits
    if isPowerOfTwo width || (mask &&& widenBit s.opcode != 0) then
      [(⟨s, 0, Nat.clog 2 width, 0⟩ : BitPiece)]
    else (dyadicRanges width).map fun (first, log) => (⟨s, first, log, 0⟩ : BitPiece)
  have owns (s : SlotSpan) (p : BitPiece) (hp : p ∈ group s) : p.span = s := by
    unfold group at hp
    dsimp only at hp
    split at hp
    · obtain rfl := List.mem_singleton.mp hp
      rfl
    · obtain ⟨⟨_, _⟩, _, rfl⟩ := List.mem_map.mp hp
      rfl
  have matched : (unplaced.filter fun p => pick p.span) = group a :=
    one_span unique group pick owns (List.mem_of_getElem? get) selected
  let key := fun p : BitPiece => (p.span, p.firstBit, p.logWidth)
  have keys : pieces.map key = ordered.map key := by
    conv_rhs => rw [← List.zipIdx_map_fst 0 ordered, List.map_map]
    simp only [pieces, List.map_map]
    rfl
  have perm : (pieces.map key).Perm (unplaced.map key) := by
    rw [keys]
    exact (List.mergeSort_perm _ _).map _
  have eq := (perm.filter fun x => pick x.1).map Prod.snd
  simp only [List.filter_map, List.map_map, Function.comp_def, key, matched] at eq
  have localOrder : ((pieces.filter fun p => pick p.span).map columns).Pairwise
      (fun u v => v.2 ≤ u.2) := by
    rw [List.pairwise_map]
    change pieces.Pairwise _ at sortedPieces
    refine (sortedPieces.filter _).imp_of_mem ?_
    intro x y hx hy le
    obtain ⟨mx, px⟩ := List.mem_filter.mp hx
    obtain ⟨my, py⟩ := List.mem_filter.mp hy
    have ex := (selected x.span (owners x mx)).mp px
    have ey := (selected y.span (owners y my)).mp py
    rw [BitPiece.logArea, BitPiece.logArea, ex, ey] at le
    exact Nat.le_of_add_le_add_right le
  have canonical : ∃ split, (group a).map columns =
      classParts a.opcode.integerClass.logicalBits split := by
    unfold group
    dsimp only
    split
    · exact ⟨false, rfl⟩
    · refine ⟨true, ?_⟩
      simp [classParts, columns, dyadicRanges, Function.comp_def]
  obtain ⟨split, he⟩ := canonical
  exact ⟨split, ordered_parts localOrder (eq.trans (List.Perm.of_eq he))⟩

/-- A block's local rectangles have a fixed order even when the bit order interleaves blocks.
`crates/binary-jolt-arith/src/family/capacity/slots.rs::SlotSpans::with_widen_mask`,
`crates/binary-jolt-verifier/src/bitz/plan/layout.rs::Layout::place` -/
theorem local_parts {l : MLayout} {rs : List Rectangle} (hp : l.placement = .perClass rs)
    (ha : l.Admitted) {i : ℕ} {b : Block} (get : l.blocks[i]? = some b) :
    ∃ split, partsOf i rs = classParts b.opcode.integerClass.logicalBits split := by
  obtain ⟨⟨caps, _, mask, eq⟩, _⟩ := per_geometry hp ha
  generalize l.counts = counts at eq
  subst l
  unfold p1Layout at hp get
  simp only [List.getElem?_map] at get
  obtain ⟨a, ha, rfl⟩ := Option.map_eq_some_iff.mp get
  cases hp
  simp only [partsOf, List.filter_map, List.map_map, Function.comp_def]
  exact span_parts caps mask i a ha

end BinaryJoltQed.Piop.Integer.Records.LeafProof

namespace BinaryJoltQed.Piop.Integer.Records.LayoutProof

/-- Filtered rectangles cover each column exactly once, possibly with a padded suffix.
`crates/binary-jolt-arith/src/family/capacity/slots.rs::SlotSpans::with_widen_mask` -/
theorem rectangle_columns {l : MLayout} {rs : List Rectangle}
    (hp : l.placement = .perClass rs) (ha : l.Admitted) {i : ℕ} {b : Block}
    (get : l.blocks[i]? = some b) :
    ∃ n ≥ b.opcode.integerClass.logicalBits,
      (((rs.filter fun r => decide (r.block = i))).flatMap fun r =>
        span r.firstBit (2 ^ r.logWidth)).Perm (List.range n) := by
  obtain ⟨split, pieces⟩ := LeafProof.local_parts hp ha get
  have cover := congrArg (List.flatMap fun p : ℕ × ℕ => span p.1 (2 ^ p.2)) pieces
  simp only [LeafProof.partsOf, List.flatMap_map] at cover
  rw [cover]
  cases split with
  | false =>
    refine ⟨_, Nat.le_pow_clog (by decide : 1 < 2) _, List.Perm.of_eq ?_⟩
    simp [LeafProof.classParts, span]
  | true =>
    refine ⟨_, le_rfl, List.Perm.of_eq ?_⟩
    simpa only [LeafProof.classParts, ↓reduceIte, dyadicRanges, List.flatMap_map,
      Function.comp_def, span] using dyadic_ranges b.opcode.integerClass.logicalBits

/-- Each represented opcode has a first span starting at class rank zero.
The leaf compiler visits its rectangles even when no rank is live.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::rank_start`,
`crates/binary-jolt-verifier/src/bitz/leaves/compile/sizes.rs::original_sizes` -/
theorem first_block {l : MLayout} {op : MOpcode} (mem : op ∈ l.blocks.map Block.opcode) :
    ∃ i a, l.blocks[i]? = some a ∧ a.opcode = op ∧ l.rankStarts.getD i 0 = 0 := by
  have first (bs : List Block) (present : op ∈ bs.map Block.opcode) :
      ∃ i a, bs[i]? = some a ∧ a.opcode = op ∧
        ((bs.take i).filter fun prior => prior.opcode == op) = [] := by
    induction bs with
    | nil => contradiction
    | cons b bs ih =>
      by_cases eq : b.opcode = op
      · exact ⟨0, b, rfl, eq, rfl⟩
      · obtain ⟨i, a, get, hop, empty⟩ := ih (by
          simpa only [List.map_cons, List.mem_cons, Ne.symm eq, false_or] using present)
        refine ⟨i + 1, a, get, hop, ?_⟩
        simp only [List.take_succ_cons, List.filter_cons, beq_iff_eq, eq, ↓reduceIte, empty]
  obtain ⟨i, a, get, hop, empty⟩ := first l.blocks mem
  refine ⟨i, a, get, hop, ?_⟩
  unfold MLayout.rankStarts
  cases l.placement <;>
    simp [List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_zipIdx, get, hop, empty]

/-- The first span alone covers all logical columns, including those read by later spans.
`crates/binary-jolt-verifier/src/bitz/leaves/compile/sizes.rs::original_sizes` -/
theorem first_rectangle {l : MLayout} {rs : List Rectangle} (hp : l.placement = .perClass rs)
    (ha : l.Admitted) {op : MOpcode} {i : ℕ} (mem : op ∈ l.blocks.map Block.opcode)
    (hi : i < op.integerClass.logicalBits) :
    ∃ r ∈ rs, l.rankStarts.getD r.block 0 = 0 ∧ ∃ b, l.blocks[r.block]? = some b ∧
      b.opcode = op ∧ r.firstBit ≤ i ∧ i < r.firstBit + 2 ^ r.logWidth := by
  obtain ⟨j, b, get, hop, first⟩ := first_block (l := l) mem
  obtain ⟨n, width, perm⟩ := rectangle_columns hp ha get
  rw [hop] at width
  obtain ⟨r, present, hit⟩ := List.mem_flatMap.mp
    (perm.mem_iff.mpr (List.mem_range.mpr (hi.trans_le width)))
  obtain ⟨hr, index⟩ := List.mem_filter.mp present
  have eq := of_decide_eq_true index
  exact ⟨r, hr, by rw [eq, first], b, by rw [eq, get], hop, mem_span.mp hit⟩

end BinaryJoltQed.Piop.Integer.Records.LayoutProof
