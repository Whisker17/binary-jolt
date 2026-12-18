import BinaryJoltQed.Piop.Integer.Records.Proofs.Fetch
import BinaryJoltQed.Piop.Integer.Records.Proofs.Layout.Geometry
import BinaryJoltQed.Piop.Integer.Records.Proofs.NativeTransfer
import BinaryJoltQed.Piop.Integer.Records.Proofs.VerifiedDigits
import BinaryJoltQed.Piop.Integer.Records.Statements

/-!
# Proofs of the coverage registration statements

The bridge gathers the native claims of both the exponent argument and the first
Sum-check batch. The remaining claims use their own commitment coordinates.

## Main definitions

The statements are in `Piop/Integer/Records/Statements.lean`.

## Main results

* `BridgeSources.prepare_iff` characterizes reuse of the admitted read plan.
* `bridge_registration_exists` gives the ordered sources and live support.
* `RecordPlacement.digits_valid` recovers all digits from the certificate and position checks.
* `RecordPlacement.checked_reads` identifies the pointer and membership reads.
* `bridge_registration_iff` identifies the coverage input with the native claims and membership.
-/

namespace BinaryJoltQed.Piop.Integer.Records

open Interactive

/-! ### Live ranks -/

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

/-- Every M opcode occurs in the catalog. -/
private theorem opcode_mem (op : MOpcode) : op ∈ MOpcode.all := by
  rcases op with op | op <;> cases op <;> decide

/-- Each opcode and live local index occurs exactly once in the packed list. -/
private theorem records_nodup (counts : MOpcode → ℕ) :
    ((canonicalTiles counts).flatMap tileRecords).Nodup := by
  apply (records_perm counts).nodup_iff.mpr
  refine List.nodup_flatMap.mpr ⟨fun op _ => List.nodup_range.map (by
    intro i j heq
    exact congrArg Prod.snd heq), ?_⟩
  have distinct : MOpcode.all.Nodup := by decide
  apply distinct.imp
  intro a b h x hx hy
  obtain ⟨i, _, rfl⟩ := List.mem_map.mp hx
  obtain ⟨j, _, heq⟩ := List.mem_map.mp hy
  exact h (congrArg Prod.fst heq.symm)

/-- Membership in the packed list is the local count bound. -/
private theorem mem_records (counts : MOpcode → ℕ) (op : MOpcode) (i : ℕ) :
    (op, i) ∈ (canonicalTiles counts).flatMap tileRecords ↔ i < counts op := by
  rw [(records_perm counts).mem_iff]
  simp [opcode_mem]

/-- The length of the packed list is the total live count. -/
private theorem records_length (counts : MOpcode → ℕ) :
    ((canonicalTiles counts).flatMap tileRecords).length = (MOpcode.all.map counts).sum := by
  rw [(records_perm counts).length_eq, List.length_flatMap]
  simp

/-- Looking up a global rank in consecutive tiles indexes the expanded list. -/
private theorem lookup_placed (tiles : List SharedTile) (start rank : ℕ) (h : start ≤ rank) :
    ((placeTiles start tiles).find? fun tile =>
      decide (tile.offset ≤ rank ∧ rank < tile.offset + 2 ^ tile.logSize)).map
        (fun tile => (tile.opcode, tile.localStart + (rank - tile.offset))) =
      ((placeTiles start tiles).flatMap tileRecords)[rank - start]? := by
  induction tiles generalizing start with
  | nil => simp [placeTiles]
  | cons tile rest ih =>
    rw [placeTiles, List.find?_cons, List.flatMap_cons]
    by_cases hEnd : rank < start + 2 ^ tile.logSize
    · have hi : rank - start < 2 ^ tile.logSize := by omega
      rw [List.getElem?_append_left (by simpa [tileRecords] using hi)]
      simp [h, hEnd, tileRecords, List.getElem?_range hi]
    · rw [List.getElem?_append_right (by simp [tileRecords]; omega)]
      simp only [tileRecords, List.length_map, List.length_range, Nat.sub_sub]
      simpa [hEnd, tileRecords] using ih (start + 2 ^ tile.logSize) (by omega)

/-- A local record in a placed tile is found at its assigned offset. -/
private theorem placed_index (tiles : List SharedTile) (start : ℕ) (tile : SharedTile)
    (ht : tile ∈ placeTiles start tiles) (i : ℕ) (hi : i < 2 ^ tile.logSize) :
    start ≤ tile.offset ∧
    ((placeTiles start tiles).flatMap tileRecords)[tile.offset + i - start]? =
      some (tile.opcode, tile.localStart + i) := by
  induction tiles generalizing start with
  | nil => simp [placeTiles] at ht
  | cons head rest ih =>
    rw [placeTiles, List.mem_cons] at ht
    rw [placeTiles, List.flatMap_cons]
    rcases ht with rfl | ht
    · change i < 2 ^ head.logSize at hi
      simp only [le_refl, Nat.add_sub_cancel_left, true_and]
      rw [List.getElem?_append_left (by simpa [tileRecords] using hi)]
      simp [tileRecords, List.getElem?_range hi]
    · obtain ⟨hoff, hget⟩ := ih _ ht
      refine ⟨(Nat.le_add_right _ _).trans hoff, ?_⟩
      rw [List.getElem?_append_right (by simp [tileRecords]; omega)]
      simpa [tileRecords, Nat.sub_sub] using hget

variable (p : RecordPlacement)

/-- The rank lookup is the optional index into the packed list. -/
private theorem rank_lookup (r : ℕ) :
    p.atRank r = ((canonicalTiles p.counts).flatMap tileRecords)[r]? := by
  unfold RecordPlacement.atRank canonicalTiles
  exact lookup_placed _ 0 r (Nat.zero_le _)

/-- The forward placement of a live record inverts the global lookup. -/
private theorem rank_record (op : MOpcode) (i : ℕ) (hi : i < p.counts op) :
    p.atRank (p.recordRanks op i).1 = some (op, i) := by
  let contains := fun t : SharedTile =>
    decide (t.opcode = op ∧ t.localStart ≤ i ∧ i < t.localStart + 2 ^ t.logSize)
  rw [rank_lookup]
  unfold RecordPlacement.recordRanks
  cases h : (canonicalTiles p.counts).find? contains with
  | none =>
    obtain ⟨t, ht, hit⟩ := List.mem_flatMap.mp ((mem_records _ _ _).mpr hi)
    obtain ⟨j, hj, heq⟩ := List.mem_map.mp hit
    simp only [Prod.mk.injEq] at heq
    have hj' := List.mem_range.mp hj
    exact False.elim (List.find?_eq_none.mp h t ht (by simp [contains, heq.1]; omega))
  | some t =>
    have hcontains := List.find?_some h
    simp only [contains, decide_eq_true_eq] at hcontains
    obtain ⟨hop, hlo, hhi⟩ := hcontains
    have ht := List.mem_of_find?_eq_some h
    have hget := (placed_index _ 0 t ht (i - t.localStart) (by omega)).2
    simp only [Nat.sub_zero, Nat.add_sub_of_le hlo, hop] at hget
    simp only [contains] at h
    simp only [h]
    exact hget

/-- A successful lookup determines both the live bound and the original rank. -/
private theorem record_rank {r i : ℕ} {op : MOpcode} (h : p.atRank r = some (op, i)) :
    i < p.counts op ∧ (p.recordRanks op i).1 = r := by
  rw [rank_lookup] at h
  have hi := (mem_records _ _ _).mp (List.mem_of_getElem? h)
  have inv := rank_record p op i hi
  rw [rank_lookup] at inv
  obtain ⟨_, h₁⟩ := List.getElem?_eq_some_iff.mp inv
  obtain ⟨_, h₂⟩ := List.getElem?_eq_some_iff.mp h
  exact ⟨hi, (records_nodup _).getElem_inj_iff.mp (h₁.trans h₂.symm)⟩

/-- A rank is unused exactly when it lies beyond the live prefix. -/
private theorem rank_none (r : ℕ) :
    p.atRank r = none ↔ (MOpcode.all.map p.counts).sum ≤ r := by
  rw [rank_lookup, List.getElem?_eq_none_iff, records_length]

/-- The rank of each live record fits the bridge domain without reduction. -/
private theorem rank_lt (hLive : (MOpcode.all.map p.counts).sum ≤ 2 ^ Nat.clog 2 p.ranks)
    {op : MOpcode} {i : ℕ} (hi : i < p.counts op) :
    (p.recordRanks op i).1 < 2 ^ Nat.clog 2 p.ranks := by
  apply lt_of_lt_of_le _ hLive
  rw [← not_le, ← rank_none, rank_record p op i hi]
  simp

/-- Source codes distinguish the flags and both position digits. -/
private theorem code_injective : Function.Injective BridgeSource.code := by
  intro a b
  rcases a with _ | _ | _ | (_ | _ | _) | a | _ | _ <;>
    rcases b with _ | _ | _ | (_ | _ | _) | b | _ | _ <;>
    simp [BridgeSource.code] <;> omega

/-- Enumerate the image of the endpoint sources and the two membership sources in code order. -/
private theorem ordered_sources (endpoints : List NativeEndpoint) :
    ∃ count, Nonempty (BridgeSources endpoints count) := by
  let : LinearOrder BridgeSource := LinearOrder.lift' BridgeSource.code code_injective
  let src := fun i : Fin endpoints.length => (endpoints.get i).source
  let used : Finset BridgeSource := insert .advice (insert .imm (Finset.univ.image src))
  let order := used.orderIsoOfFin rfl
  let index := fun s : BridgeSource => fun hs : s ∈ used => order.symm ⟨s, hs⟩
  have read (s : BridgeSource) (hs : s ∈ used) : (order (index s hs)).val = s :=
    congrArg Subtype.val (order.apply_symm_apply _)
  have claimed (i) : src i ∈ used := by simp [used]
  have advice : BridgeSource.advice ∈ used := by simp [used]
  have imm : BridgeSource.imm ∈ used := by simp [used]
  refine ⟨used.card, ⟨{
    source := fun i => (order i).val
    ordered := fun _ _ h => order.strictMono h
    endpointSource := fun i => index (src i) (claimed i)
    endpoint_eq := fun i => read _ _
    adviceSource := index .advice advice
    advice_eq := read _ _
    immSource := index .imm imm
    imm_eq := read _ _
    advice_ne_imm := ?_
    sources_registered := ?_ }⟩⟩
  · intro h
    have heq := congrArg (fun i => (order i).val) h
    simp only [read] at heq
    contradiction
  · intro i
    have registered := (order i).property
    simp only [used, Finset.mem_insert, Finset.mem_image, Finset.mem_univ, true_and] at registered
    rcases registered with h | h | ⟨j, hj⟩
    · exact .inr (.inl (order.injective (Subtype.ext (h.trans (read _ _).symm))))
    · exact .inr (.inr (order.injective (Subtype.ext (h.trans (read _ _).symm))))
    · exact .inl ⟨j, order.injective (Subtype.ext ((read _ _).trans hj))⟩

/-- The ordered gathers exist and their endpoint weights vanish off the live ranks.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
theorem bridge_registration_exists : BridgeRegistrationExists := by
  intro placement admitted live
  obtain ⟨_, _, _, traceBound, _, _, allocation, _⟩ := admitted
  have capacity : live ≤ (MOpcode.all.map placement.capacity).sum :=
    List.sum_le_sum fun op _ => allocation.1 op
  have reserved : live ≤ placement.ranks := by
    dsimp only [RecordPlacement.ranks]
    split
    · exact capacity.trans (Nat.le_pow_clog (by decide) _)
    · exact capacity
  have fitsTable := reserved.trans (Nat.le_pow_clog (by decide : 1 < 2) _)
  refine ⟨fitsTable, ?_⟩
  intro endpoints fits
  constructor
  · intro empty
    cases endpoints with
    | nil => rfl
    | cons e es =>
      have positive := (fits e (by simp)).1
      have le : placement.capacity e.opcode ≤ (MOpcode.all.map placement.capacity).sum :=
        List.le_sum_of_mem (List.mem_map.mpr ⟨_, opcode_mem _, rfl⟩)
      dsimp only [RecordPlacement.ranks] at empty
      split at empty
      · exact False.elim ((Nat.two_pow_pos _).ne' empty)
      · omega
  · intro _
    have height : Nat.clog 2 placement.ranks ≤ placement.logT := by
      have bound := Nat.clog_le_of_le_pow allocation.2.1
      dsimp only [RecordPlacement.ranks]
      split
      · rw [Nat.clog_pow _ _ (by decide)]
        exact bound
      · exact bound
    have counts (opcode : MOpcode) : placement.counts opcode < 2 ^ 32 := by
      have le : placement.counts opcode ≤ live :=
        List.le_sum_of_mem (List.mem_map.mpr ⟨_, opcode_mem _, rfl⟩)
      exact lt_of_le_of_lt (le.trans (capacity.trans allocation.2.1))
        (Nat.pow_lt_pow_right (by decide) (by omega))
    have packed (slot : ℕ) : slot < live ↔ ∃ tile ∈ canonicalTiles placement.counts,
        tile.offset ≤ slot ∧ slot < tile.offset + 2 ^ tile.logSize := by
      rw [← not_le, ← rank_none placement slot]
      simp only [RecordPlacement.atRank, Option.map_eq_none_iff, List.find?_eq_none,
        Bool.not_eq_true, decide_eq_false_iff_not]
      push Not
      rfl
    let table : Bridge.RecordPlacement (Nat.clog 2 placement.ranks) :=
      { counts := placement.counts
        tiles := canonicalTiles placement.counts
        admitted := ⟨counts, height.trans traceBound, fitsTable, rfl⟩
        ranks := placement.ranks
        live_le := reserved
        height := rfl
        packed := packed }
    refine ⟨ordered_sources endpoints, table, rfl, rfl, ?_⟩
    intro count sources index rank bit out
    change (endpoints.get index).onTiles placement rank.val bit = 0
    rw [NativeEndpoint.onTiles, (rank_none placement _).mpr out]

/-! ### Pointer digits -/

/-- Balanced chunks cover all the bits when there is at least one chunk. -/
private theorem balanced_sum (bits chunks : ℕ) (h : 0 < chunks) :
    (Protocol.Layout.balancedWidths bits chunks).sum = bits := by
  have partialSum (n : ℕ) :
      ((List.range n).map fun i => bits / chunks + if i < bits % chunks then 1 else 0).sum =
        n * (bits / chunks) + min n (bits % chunks) := by
    induction n with
    | zero => simp
    | succ n ih =>
      rw [List.sum_range_succ, ih, Nat.succ_mul]
      split <;> omega
  rw [Protocol.Layout.balancedWidths, partialSum, min_eq_right (Nat.mod_lt _ h).le,
    Nat.div_add_mod]

/-- Equal little-endian digits characterize numbers in the represented range. -/
private theorem digits_injective (widths : List ℕ) {x y : ℕ}
    (hx : x < 2 ^ widths.sum) (hy : y < 2 ^ widths.sum)
    (digits : ∀ i : Fin widths.length,
      x / 2 ^ (widths.take i.val).sum % 2 ^ widths[i] =
      y / 2 ^ (widths.take i.val).sum % 2 ^ widths[i]) : x = y := by
  induction widths generalizing x y with
  | nil => simp at hx hy; omega
  | cons w ws ih =>
    simp only [List.sum_cons, pow_add] at hx hy
    have low : x % 2 ^ w = y % 2 ^ w := by simpa using digits ⟨0, by simp⟩
    have high : x / 2 ^ w = y / 2 ^ w := by
      apply ih (Nat.div_lt_of_lt_mul hx) (Nat.div_lt_of_lt_mul hy)
      intro i
      simpa [pow_add, Nat.div_div_eq_div_mul] using digits ⟨i.val + 1, by simp⟩
    rw [← Nat.mod_add_div x (2 ^ w), low, high, Nat.mod_add_div]

/-- The affine correction for an omitted zero digit completes the equality indicator. -/
private theorem digit_indicator {size stored query : ℕ} (hs : stored < size) (hq : query < size)
    (read : ℕ → Bool) (valid : ∀ v, 1 ≤ v → v < size → read v = decide (stored = v)) :
    (if query = 0 then 1 + ∑ i ∈ Finset.range (size - 1), boolField (read (i + 1))
     else boolField (read query)) = boolField (decide (stored = query)) := by
  by_cases hq0 : query = 0
  · subst query
    rw [ite_eq_left rfl]
    by_cases hs0 : stored = 0
    · rw [Finset.sum_eq_zero]
      · simp [boolField, hs0]
      · intro i hi
        rw [Finset.mem_range] at hi
        simp [valid (i + 1) (by omega) (by omega), hs0, boolField]
    · rw [Finset.sum_eq_single_of_mem (stored - 1) (Finset.mem_range.mpr (by omega))]
      · rw [Nat.sub_add_cancel (by omega), valid _ (by omega) hs]
        simp [boolField, hs0, CharTwo.add_self_eq_zero]
      · intro i hi hne
        rw [Finset.mem_range] at hi
        rw [valid _ (by omega) (by omega)]
        simp [boolField, show stored ≠ i + 1 by omega]
  · rw [ite_eq_right hq0, valid _ (by omega) hq]

/-- On a live record the product of the chunk indicators selects the decoded cycle. -/
private theorem pointer_indicator (chunks : 0 < p.pointerChunks) (w : p.Witness)
    (valid : p.DigitsValid w) {op : MOpcode} {i : ℕ} (hi : i < p.counts op)
    (cycle : Fin (2 ^ p.logT)) :
    p.pointerIndicator w (p.recordRanks op i).1 cycle =
      boolField (decide ((p.pointer w op i).val = cycle.val)) := by
  have points : p.PointsTo w (p.recordRanks op i).1 (p.pointer w op i) := by
    have existsCycle := valid.2.1 op i hi
    rw [RecordPlacement.pointer, dite_eq_left existsCycle]
    exact existsCycle.choose_spec
  let digit := fun x : ℕ => fun j : Fin p.pointerWidths.length =>
    x / 2 ^ (p.pointerWidths.take j.val).sum % 2 ^ p.pointerWidths[j]
  have product : p.pointerIndicator w (p.recordRanks op i).1 cycle =
      ∏ j, boolField (decide (digit (p.pointer w op i).val j = digit cycle.val j)) := by
    apply Finset.prod_congr rfl
    intro j _
    exact digit_indicator (Nat.mod_lt _ (Nat.two_pow_pos _)) (Nat.mod_lt _ (Nat.two_pow_pos _))
      _ (points j)
  rw [product]
  by_cases heq : (p.pointer w op i).val = cycle.val
  · simp [heq, boolField]
  · have mismatch : ∃ j, digit (p.pointer w op i).val j ≠ digit cycle.val j := by
      by_contra! same
      have width : p.pointerWidths.sum = p.logT := balanced_sum _ _ chunks
      apply heq
      apply digits_injective p.pointerWidths _ _ same
      · rw [width]; exact (p.pointer w op i).isLt
      · rw [width]; exact cycle.isLt
    obtain ⟨j, hj⟩ := mismatch
    rw [Finset.prod_eq_zero (Finset.mem_univ j) (by simp [boolField, hj])]
    simp [boolField, heq]

section View

variable {endpoints : List NativeEndpoint} {count : ℕ} (sources : BridgeSources endpoints count)
    {bundle : OracleBundle} (read : bundle.Data → p.Witness)
    (context : Bridge.BridgeView bundle) (same : p.SameCommitment read context)
    (checked : sources.Prepared context) (data : bundle.Data)

-- CHECK: crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register
-- checks the ordered sources before it accepts the new registration.
/-- The verifier can use the prepared reads exactly when the source lists agree. -/
theorem BridgeSources.prepare_iff :
    (sources.prepare context).isSome = true ↔ sources.Prepared context := by
  unfold BridgeSources.prepare BridgeSources.Prepared
  split <;> simp_all

-- CHECK: crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register
-- preserves the complete composition and hence the number of gathers.
/-- A successful registration preserves the identities and size of the prepared read plan. -/
theorem BridgeSources.view_composition :
    (sources.view context checked).composition = context.composition ∧
      (sources.view context checked).sourceCount = context.sourceCount := by
  refine ⟨checked, ?_⟩
  change count = context.sourceCount
  unfold BridgeSources.Prepared at checked
  simpa [Bridge.BridgeView.composition] using congrArg List.length checked

include same

-- CHECK: crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register
-- keeps the original commitment for all the gathers.
/-- The configured row decoder sees the same trace, chunks and public fields. -/
private theorem fetched_row (cycle : Fin (2 ^ context.logT)) :
    context.fetchedRow data cycle = p.row (read data) (Fin.ofNat _ cycle.val) := by
  have decode (logT : ℕ) (widths : Protocol.Layout.ChunkWidths)
      (trace : Fin (2 ^ logT) → Fin 256 → Bool)
      (rows : Protocol.Tables.PublicRows (Protocol.Tables.logKRam widths)
        (Protocol.Tables.logKBytecode widths))
      (lengthEq : logT = p.logT) (widthsEq : widths = p.widths)
      (traceEq : HEq trace (p.native (read data))) (rowsEq : HEq rows p.publicRows)
      (time : Fin (2 ^ logT)) :
      Constraints.Run.laneRow p.registration.configuration trace widths rows time =
        p.row (read data) (Fin.ofNat _ time.val) := by
    subst logT widths
    rw [eq_of_heq traceEq, eq_of_heq rowsEq,
      show Fin.ofNat (2 ^ p.logT) time.val = time from Fin.ext (Nat.mod_eq_of_lt time.isLt)]
    rfl
  unfold Bridge.BridgeView.fetchedRow
  rw [same.configuration]
  exact decode _ _ _ _ same.traceLength same.widths (same.trace data) same.publicRows cycle

-- CHECK: crates/binary-jolt-verifier/src/bitz/bridge/certificate.rs::PointerCertificate::new
-- checks padding through the reserved height. `committed_bridge` supplies the placement and
-- `selected_placement_admitted` gives the digit widths.
/-- The verifier reserves at least one pointer chunk for any positive rank capacity.
`crates/binary-jolt-verifier/src/bitz/bridge/certificate.rs::PointerCertificate::new` -/
private theorem positive_chunks (allocation : p.AllocationValid) : 0 < p.pointerChunks := by
  have positive : 0 < p.ranks := by
    rw [← same.ranks]
    exact context.reserved_pos
  obtain ⟨_, _, _, bounds, _⟩ := allocation
  rw [ite_eq_right positive.ne'] at bounds
  exact bounds.1

-- CHECK: crates/binary-jolt-verifier/src/bitz/bridge/certificate.rs::PointerCertificate::new
-- gives the digit products via `pointer_identities_iff`. The two position chunks checked by
-- crates/binary-jolt-verifier/src/stages/reduce/cycles/chunk_mirror.rs::ChunkMirror::new_shared
-- give the position via `Bridge.selected_chunks`. `selected_placement_admitted`
-- checks the allocation and `committed_bridge` identifies the commitment.
/-- The verified digits of any committed witness satisfy the sparse decoder's checks.
The live tiles determine the occupied ranks. Every remaining reserved rank selects cycle zero. -/
theorem RecordPlacement.digits_valid (allocation : p.AllocationValid)
    (hot : context.pointer.OneHot context.live data)
    (positions : Protocol.PositionSelected (fieldTable (context.trace data))) :
    p.DigitsValid (read data) := by
  have covers : p.pointerWidths.sum = p.logT :=
    balanced_sum _ _ (positive_chunks p read context same allocation)
  have selected := p.checked_pointer read context same data covers hot
  have height := context.registration.placement.height.trans (congrArg (Nat.clog 2) same.ranks)
  have live : context.live = (MOpcode.all.map p.counts).sum := by
    rw [context.live_eq, same.counts]
  refine ⟨p.checked_position read context same data positions, ?_, ?_⟩
  · intro opcode index active
    have fits : (p.recordRanks opcode index).1 < 2 ^ context.logRecords := by
      rw [height]
      refine rank_lt p ?_ active
      rw [← live, ← height]
      exact context.live_le
    obtain ⟨cycle, _, points⟩ := selected ⟨_, fits⟩
    exact ⟨cycle, points⟩
  · intro rank reserved unused
    have fits : rank < 2 ^ context.logRecords := by
      rw [height]
      exact reserved.trans_le (Nat.le_pow_clog (by decide) _)
    obtain ⟨cycle, padding, points⟩ := selected ⟨rank, fits⟩
    have zero : cycle = ⟨0, Nat.two_pow_pos _⟩ := Fin.ext (padding (live.le.trans unused))
    rw [← zero]
    exact points

-- CHECK: crates/binary-jolt-verifier/src/stages/reduce/cycles/chunk_mirror.rs::ChunkMirror::new_shared
-- checks the bytecode address separately from the record pointer. `Bridge.selected_chunks`
-- gives the selected row, `positive_chunks` the chunk count, and `digits_valid` the digit checks.
/-- The selected bytecode row determines the advice bit and immediate. Valid record
digits select a cycle for each live tile. -/
theorem RecordPlacement.reads_bridge (chunks : 0 < p.pointerChunks)
    (valid : p.DigitsValid (read data)) (selected : Bridge.BytecodeSelected context data) :
    p.ReadsBridge (read data) context context.registration data := by
  let view := context
  have live : context.live = (MOpcode.all.map p.counts).sum := by
    rw [context.live_eq, same.counts]
  refine ⟨same.traceLength, live, ?_, ?_⟩
  · intro cycle
    have fetch := bridge_fetch view data selected cycle
    have row : view.fetchedRow data cycle = p.row (read data) (Fin.ofNat _ cycle.val) :=
      fetched_row p read context same data cycle
    rw [row] at fetch
    refine ⟨fetch.1, rfl, ?_, ?_⟩
    · change view.nativeSource (view.registration.source view.registration.adviceSource)
        data 0 cycle = view.adviceTable data cycle
      rw [view.registration.advice_eq]
      rfl
    · intro bit
      change view.nativeSource (view.registration.source view.registration.immSource)
        data bit cycle = _
      rw [view.registration.imm_eq]
      exact fetch.2 bit
  · intro opcode index localBound
    let rank := Fin.ofNat (2 ^ context.logRecords) (p.recordRanks opcode index).1
    have bound : (p.recordRanks opcode index).1 < 2 ^ context.logRecords := by
      apply lt_of_lt_of_le _ context.live_le
      rw [live, ← not_le, ← rank_none, rank_record p opcode index localBound]
      simp
    have rankValue : rank.val = (p.recordRanks opcode index).1 := Nat.mod_eq_of_lt bound
    have lookup : context.registration.placement.recordAt rank = some (opcode, index) := by
      unfold Bridge.RecordPlacement.recordAt
      rw [context.registration.placement.admitted.2.2.2, same.counts, rankValue]
      exact rank_record p opcode index localBound
    constructor
    · change context.registration.recordCode rank = _
      rw [Bridge.Registration.recordCode, lookup]
    · intro cycle
      refine (same.indicators data rank cycle).trans ?_
      rw [rankValue, pointer_indicator p chunks _ valid localBound]
      have cycleBound : cycle.val < 2 ^ p.logT := by
        rw [← same.traceLength]
        exact cycle.isLt
      simp only [Fin.val_ofNat, Nat.mod_eq_of_lt cycleBound]

-- CHECK: crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register
-- uses the original witness. `digits_valid` supplies the decoded pointers and positions, and
-- `Bridge.selected_chunks` supplies the selected bytecode row.
/-- The verified pointers and address chunks give both reads of the same committed records. -/
theorem RecordPlacement.checked_reads (allocation : p.AllocationValid)
    (hot : context.pointer.OneHot context.live data)
    (positions : Protocol.PositionSelected (fieldTable (context.trace data)))
    (selected : Bridge.BytecodeSelected context data) :
    p.ReadsBridge (read data) context context.registration data :=
  p.reads_bridge read context same data (positive_chunks p read context same allocation)
    (p.digits_valid read context same data allocation hot positions) selected

-- CHECK: crates/binary-jolt-verifier/src/bitz/bridge/weights.rs::Omega::add_on_tiles
-- reindexes each weight without decoding the record pointer.
-- CHECK: crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register
-- uses the source agreement established by `BridgeSources.prepare_iff`.
/-- Moving a local coefficient to the live tiles gives the weight that coverage uses.
Every other rank, including reserved padding, has weight zero. -/
private theorem endpoint_weight (index : Fin endpoints.length) :
    (sources.view context checked).registration.endpointWeight index =
      fun rank => (endpoints.get index).onTiles p rank.val := by
  funext rank bit
  change (match context.registration.placement.recordAt rank with
    | some (opcode, localIndex) => if opcode = (endpoints.get index).opcode then
        (endpoints.get index).weight localIndex bit else 0
    | none => 0) = _
  unfold Bridge.RecordPlacement.recordAt
  rw [context.registration.placement.admitted.2.2.2, same.counts]
  rfl

end View

/-! ### Counts and scalar support -/

/-- A claim imposes a fit condition only when it registers a native endpoint. -/
private def ClaimFits (claim : SparsePending) : Prop :=
  ∀ e, claim.native? = some e → e.Fits p

/-- A linear claim on a reserved class needs only the bit-zero condition for a flag column.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
private theorem linear_fits {op : MOpcode} {n : ℕ} (live : 0 < p.capacity op ∧ n = p.counts op)
    (column : SparseColumn) (weight : ℕ → Fin 64 → SparseField) (value : SparseField)
    (scalar : ∀ flag, column = .flag flag → ∀ i < n, ∀ b : Fin 64,
      b.val ≠ 0 → weight i b = 0) :
    ClaimFits p (.linear op column n weight value) := by
  intro e he
  rcases column with (_ | _ | _ | _) | flag | digit <;>
    simp [SparsePending.native?] at he <;> subst e <;>
    refine ⟨live.1, live.2, ?_⟩ <;> simp
  simpa using scalar flag rfl

/-- A sparse block uses one reserved opcode and its whole live prefix.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::m_blocks` -/
private theorem block_counts (layout : MLayout) (counts : layout.counts = p.counts)
    (capacities : layout.capacities = p.capacity) :
    ∀ b ∈ layout.classBlocks, 0 < p.capacity b.opcode ∧ b.records = p.counts b.opcode := by
  intro b hb
  rw [MLayout.classBlocks] at hb
  obtain ⟨op, hop, rfl⟩ := List.mem_map.mp hb
  have pos : 0 < layout.capacities op :=
    Nat.pos_of_ne_zero (of_decide_eq_true (List.mem_filter.mp hop).2)
  exact ⟨pos.trans_eq (congrFun capacities op), congrFun counts op⟩

/-- Every original source class comes from a reserved block, even after deduplication.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::NormalizedLeaves::append_sparse` -/
private theorem original_reserved (layout : MLayout) (admitted : layout.Admitted)
    (blocks : ∀ b ∈ layout.classBlocks, 0 < p.capacity b.opcode ∧ b.records = p.counts b.opcode) :
    ∀ entry ∈ layout.originalClasses, 0 < p.capacity entry.1 := by
  have columns (b : Block) (hb : b ∈ layout.blocks) (start width : ℕ) :
      ∀ entry ∈ b.opcode.columnClasses start width, 0 < p.capacity entry.1 := by
    intro entry he
    obtain ⟨_, _, hm⟩ := List.mem_flatMap.mp he
    obtain ⟨_, _, rfl⟩ := List.mem_map.mp hm
    have mem := (LayoutProof.class_opcodes admitted b.opcode).mp
      (List.mem_map.mpr ⟨b, hb, rfl⟩)
    obtain ⟨other, ho, heq⟩ := List.mem_map.mp mem
    simpa only [heq] using (blocks other ho).1
  dsimp only [MLayout.originalClasses]
  apply List.foldlRecOn (motive := fun classes : List (MOpcode × LeafSource) =>
    ∀ entry ∈ classes, 0 < p.capacity entry.1)
  · simp
  · intro classes ih source hs
    have pos : 0 < p.capacity source.1 := by
      split at hs
      · obtain ⟨rect, _, hr⟩ := List.mem_flatMap.mp hs
        split at hr
        · contradiction
        · rename_i b hb
          exact columns b (List.mem_of_getElem? hb) _ _ _ hr
      · obtain ⟨b, hb, hm⟩ := List.mem_flatMap.mp hs
        exact columns b hb _ _ _ hm
    split
    · exact ih
    · simpa only [List.forall_mem_append, List.forall_mem_singleton] using And.intro ih pos

/-- The view expansion reads no flag at a positive bit position. -/
private theorem flag_not_read (op : MOpcode) (column : ℕ) (flag : RecordFlag) (b : ℕ)
    (hb : b ≠ 0) : (LeafSource.column (.flag flag), b) ∉ op.sourceReads column := by
  intro h
  obtain ⟨⟨view, index⟩, _, read⟩ := List.mem_flatMap.mp h
  dsimp only at read
  split at read
  · unfold ViewKind.sourceReads at read
    split at read
    · cases view <;> simp [hb] at read <;> split at read <;> simp [hb] at read
    · contradiction
  · contradiction

/-- Summing the original reads cannot put weight on a nonzero flag bit. -/
private theorem flag_weight (plan : SparsePlan) (claims : LogicalClaims plan.schedule)
    (op : MOpcode) (flag : RecordFlag) (i b : ℕ) (hb : b ≠ 0) :
    plan.originalWeight claims op (.column (.flag flag)) i b = 0 := by
  unfold SparsePlan.originalWeight
  apply Finset.sum_eq_zero
  intro slot _
  split
  · apply Finset.sum_eq_zero
    intro column _
    apply List.sum_eq_zero
    intro x hx
    obtain ⟨read, hr, rfl⟩ := List.mem_map.mp hx
    split
    · rename_i he
      exact False.elim (flag_not_read op column flag b hb (he ▸ hr))
    · rfl
  · rfl

/-- The exponent leaves use the block count and the scalar support of the original reads.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::NormalizedLeaves::append_sparse` -/
private theorem earlier_fits (plan : SparsePlan) (leaves : LeafTranscript plan)
    (admitted : plan.layout.Admitted) (counts : plan.layout.counts = p.counts)
    (blocks : ∀ b ∈ plan.layout.classBlocks, 0 < p.capacity b.opcode ∧ b.records = p.counts b.opcode) :
    ∀ claim ∈ plan.earlier leaves.claims, ClaimFits p claim := by
  intro claim hc
  unfold SparsePlan.earlier at hc
  obtain ⟨original, _, h⟩ := List.mem_filterMap.mp hc
  simp only [Option.bind_eq_bind, Option.bind_eq_some_iff] at h
  obtain ⟨⟨op, source⟩, entry, h⟩ := h
  cases source with
  | decoder => cases h
  | column col =>
    simp only [Option.pure_def, Option.some.injEq] at h
    subst claim
    have pos : 0 < p.capacity op :=
      original_reserved p plan.layout admitted blocks _ (List.mem_of_getElem? entry)
    have eq := congrFun counts op
    let weight := fun record (bit : Fin 64) =>
      if record < plan.layout.counts op then
        plan.originalWeight leaves.claims op (.column col) record bit.val else 0
    have scalar : ∀ flag, col = .flag flag → ∀ i < plan.layout.counts op, ∀ b : Fin 64,
        b.val ≠ 0 → weight i b = 0 := by
      intro flag hflag i hi b hb
      simp only [weight, hi, ↓reduceIte, hflag, flag_weight plan leaves.claims op flag i b.val hb]
    exact linear_fits p (op := op) ⟨pos, eq⟩ col weight original.value scalar

/-- Registering a word preserves the count unless it is advice, which bypasses the bridge.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
private theorem word_fits {op : MOpcode} {n m : ℕ} (live : 0 < p.capacity op ∧ n = p.counts op)
    (point : Fin m → SparseField) (word : RecordWord) (table : Fin 64 → SparseField)
    (value : SparseField) : ClaimFits p (registerColumn op n point (.word word) table value) := by
  cases word
  · exact linear_fits p live (.word .rs1) _ _ (by simp)
  · exact linear_fits p live (.word .rs2) _ _ (by simp)
  · exact linear_fits p live (.word .rd) _ _ (by simp)
  · intro _ h; contradiction

/-- Each comparison key is a word claim, including the complemented keys.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
private theorem key_fits {op : MOpcode} {n m : ℕ} (live : 0 < p.capacity op ∧ n = p.counts op)
    (point : Fin m → SparseField) (key : ComparisonKey) (bits : Fin 6 → SparseField)
    (value : SparseField) : ClaimFits p (registerKey op n point key bits value) := by
  cases key <;> apply word_fits p live

/-- The scalar comparison table masks all bits above zero.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
private theorem scalar_fits {op : MOpcode} {n m : ℕ} (live : 0 < p.capacity op ∧ n = p.counts op)
    (point : Fin m → SparseField) (flag : RecordFlag) (value : SparseField) :
    ClaimFits p (registerColumn op n point (.flag flag)
      (fun bit => if bit.val = 0 then 1 else 0) value) := by
  unfold registerColumn
  dsimp only
  refine linear_fits p live (.flag flag) _ _ ?_
  intro _ _ _ _ bit hbit
  simp only [ite_eq_right hbit, mul_zero, ite_self]

/-- Both normalized position digits use the same live record range.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
private theorem positions_fit {op : MOpcode} {n m : ℕ} (live : 0 < p.capacity op ∧ n = p.counts op)
    (point : Fin m → SparseField) (bits : Fin 6 → SparseField) (low high : SparseField) :
    ∀ c ∈ registerPositions op n point bits low high, ClaimFits p c := by
  intro c hc
  obtain ⟨digit, rfl⟩ := List.mem_ofFn.mp hc
  exact linear_fits p live (.position digit) _ _ (by simp)

/-- The comparison report adds keys, scalar flags, an optional sign and two digits.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
private theorem comparison_fits {op : MOpcode} {n m : ℕ} (live : 0 < p.capacity op ∧ n = p.counts op)
    (comparison : Comparison) (point : Fin (12 + m) → SparseField)
    (reported : Fin comparison.target.endpointCount → SparseField) :
    ∀ c ∈ registerComparison op n comparison point reported, ClaimFits p c := by
  simp only [registerComparison, List.forall_mem_append, List.forall_mem_cons]
  refine ⟨⟨⟨key_fits p live _ _ _ _, key_fits p live _ _ _ _, key_fits p live _ _ _ _,
    scalar_fits p live _ _ _, scalar_fits p live _ _ _, by simp⟩, ?_⟩, positions_fit p live _ _ _ _⟩
  split
  · simp
  · rw [List.forall_mem_singleton]
    apply word_fits p live

/-- Every member's registration respects the header for every point and report. -/
private def MemberFits (member : HostedMemberData) : Prop :=
  ∀ point reported, ∀ claim ∈ member.register point reported, ClaimFits p claim

/-- Comparison and decoder members use their own block's count.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
private theorem block_members_fit (shape : SparseShape) (input : PrologueInput shape)
    (sources : SparseSources shape) (draws : Fin shape.drawCount → SparseField)
    (index : ℕ) (block : Block) (live : 0 < p.capacity block.opcode ∧ block.records = p.counts block.opcode) :
    ∀ m ∈ shape.blockMembers input sources draws index block, MemberFits p m := by
  dsimp only [SparseShape.blockMembers]
  rw [List.forall_mem_append]
  constructor
  · split
    · rw [List.forall_mem_singleton]
      exact fun point reported => comparison_fits p live _ point reported
    · simp
  · split
    · rw [List.forall_mem_singleton]
      intro point reported
      dsimp only [decoderMember, registerDecoder]
      rw [List.forall_mem_cons]
      exact ⟨word_fits p live _ _ _ _, positions_fit p live _ _ _ _⟩
    · simp

/-- The auxiliary member has no native endpoint, so only the block registrations matter.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
private theorem members_fit (shape : SparseShape) (input : PrologueInput shape)
    (sources : SparseSources shape) (draws : Fin shape.drawCount → SparseField)
    (blocks : ∀ b ∈ shape.blocks, 0 < p.capacity b.opcode ∧ b.records = p.counts b.opcode) :
    ∀ m ∈ shape.sparseMembers input sources draws, MemberFits p m := by
  rw [SparseShape.sparseMembers, List.forall_mem_append]
  constructor
  · intro m hm
    obtain ⟨index, _, h⟩ := List.mem_flatMap.mp hm
    split at h
    · contradiction
    · rename_i b hb
      exact block_members_fit p shape input sources draws index b
        (blocks b (List.mem_of_getElem? hb)) _ h
  · split
    · simp
    · rw [List.forall_mem_singleton]
      intro point reported
      dsimp only [auxiliaryMember, registerAuxiliary]
      rw [List.forall_mem_singleton]
      intro e he
      contradiction

/-- The prologue's sign extensions are destination words on the same reserved blocks.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
private theorem signs_fit (shape : SparseShape) (draws : Fin shape.drawCount → SparseField)
    (blocks : ∀ b ∈ shape.blocks, 0 < p.capacity b.opcode ∧ b.records = p.counts b.opcode) :
    ∀ c ∈ shape.signRegistrations draws, ClaimFits p c := by
  intro c hc
  obtain ⟨index, _, h⟩ := List.mem_filterMap.mp hc
  cases hb : shape.blocks[index]? with
  | none => simp [hb] at h
  | some b =>
    cases hs : b.opcode.integerClass.signExtension with
    | none => simp [hb, hs] at h
    | some sign =>
      simp [hb, hs] at h
      subst c
      exact linear_fits p (blocks b (List.mem_of_getElem? hb)) (.word .rd) _ _ (by simp)

/-- The host prepends sign extensions to a partition of the member registrations.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
private theorem pending_fits {bundle : OracleBundle} {shapes : List Hosted.MemberShape}
    (host : SparseHost bundle shapes) (shape : SparseShape)
    (sources : bundle.Data → SparseSources shape)
    (input : PrologueInput shape) (draws : Fin shape.drawCount → SparseField)
    (realizes : host.Realizes shape sources input draws) (data : bundle.Data)
    (blocks : ∀ b ∈ shape.blocks, 0 < p.capacity b.opcode ∧ b.records = p.counts b.opcode)
    {rounds : ℕ} (point : Fin rounds → SparseField) (reported : SparseHost.Reports shapes) :
    ∀ c ∈ host.pending shape draws point reported, ClaimFits p c := by
  have member (j : Fin shapes.length) : MemberFits p (host.memberData data j) := by
    apply members_fit p shape input (sources data) draws blocks
    rw [← realizes.1 data]
    exact List.mem_ofFn.mpr ⟨j, rfl⟩
  intro c hc
  simp only [SparseHost.pending, List.partition_eq_filter_filter, List.mem_append,
    List.mem_filter] at hc
  rcases hc with (((hs | ⟨⟨⟨hr, _⟩, _⟩, _⟩) | ⟨⟨⟨hr, _⟩, _⟩, _⟩) | ⟨⟨hr, _⟩, _⟩) | ⟨hr, _⟩
  · exact signs_fit p shape draws blocks c hs
  all_goals
    obtain ⟨j, _, h⟩ := List.mem_flatMap.mp hr
    exact member j (Hosted.tailPoint (shapes.get j).windowLength point) (reported j) c h

/-- A selected plan uses the placement's counts for its blocks and its earlier leaves.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
private theorem plan_fits (plan : Option SparsePlan)
    (selected : ∀ s, plan = some s → s.Admitted ∧ s.layout.counts = p.counts ∧
      s.layout.capacities = p.capacity)
    (leaves : PendingLeaves plan) :
    (∀ b ∈ (shapeOfPlan plan).blocks, 0 < p.capacity b.opcode ∧ b.records = p.counts b.opcode) ∧
    ∀ c ∈ earlierLeaves plan leaves, ClaimFits p c := by
  cases plan with
  | none => simp [shapeOfPlan, earlierLeaves]
  | some s =>
    obtain ⟨admitted, counts, capacities⟩ := selected s rfl
    have blocks := block_counts p s.layout counts capacities
    exact ⟨blocks, earlier_fits p s leaves admitted.1 counts blocks⟩

/-- The configured bundle always contains the zero witness, with a zero payload if needed. -/
private theorem bundle_nonempty (aux : Option AuxiliaryGeometry) :
    Nonempty (sparseBundle p aux).Data := by
  cases aux with
  | none => exact ⟨fun _ _ _ => false⟩
  | some _ => exact ⟨(fun _ _ _ => false, fun _ => false)⟩

-- CHECK: crates/binary-jolt-verifier/src/bitz/bridge/weights.rs::Omega::on_tiles
-- moves local weights to the corresponding live ranks. `reads_bridge` gives the live
-- count and `bridge_registration_iff` proves that the endpoint uses the whole class.
/-- A tiled claim sums exactly its opcode's live records. The live count fits the
bridge domain, so converting the rank to a table index never wraps. -/
private theorem claim_on_tiles {logRecords : ℕ} (endpoint : NativeEndpoint)
    (table : Fin (2 ^ logRecords) → Fin 64 → SparseField)
    (count : endpoint.records = p.counts endpoint.opcode)
    (bound : (MOpcode.all.map p.counts).sum ≤ 2 ^ logRecords) :
    Bridge.virtualClaim (fun rank => endpoint.onTiles p rank.val) table =
      ∑ index ∈ Finset.range endpoint.records, ∑ bit,
        endpoint.weight index bit * table (Fin.ofNat _ (p.recordRanks endpoint.opcode index).1) bit := by
  let rank := fun index => Fin.ofNat (2 ^ logRecords) (p.recordRanks endpoint.opcode index).1
  have inverse (index : ℕ) (live : index ∈ Finset.range endpoint.records) :
      p.atRank (rank index).val = some (endpoint.opcode, index) := by
    have lookup := rank_record p endpoint.opcode index ((Finset.mem_range.mp live).trans_eq count)
    have fits : (p.recordRanks endpoint.opcode index).1 < 2 ^ logRecords := by
      apply lt_of_lt_of_le _ bound
      rw [← not_le, ← rank_none, lookup]
      simp
    exact (congrArg p.atRank (Nat.mod_eq_of_lt fits)).trans lookup
  unfold Bridge.virtualClaim
  symm
  refine Finset.sum_of_injOn rank ?_ (fun _ _ => Finset.mem_univ _) ?_ ?_
  · intro left liveLeft right liveRight equal
    have lookup := inverse left liveLeft
    rw [equal, inverse right liveRight] at lookup
    exact (Prod.mk.inj (Option.some.inj lookup)).2.symm
  · intro record _ outside
    cases lookup : p.atRank record.val with
    | none => simp [NativeEndpoint.onTiles, lookup]
    | some pair =>
      obtain ⟨opcode, index⟩ := pair
      by_cases matchesOpcode : opcode = endpoint.opcode
      · subst opcode
        obtain ⟨live, placed⟩ := record_rank p lookup
        apply False.elim
        apply outside
        refine ⟨index, Finset.mem_range.mpr (live.trans_eq count.symm), Fin.ext ?_⟩
        exact (Nat.mod_eq_of_lt (placed.trans_lt record.isLt)).trans placed
      · simp [NativeEndpoint.onTiles, lookup, matchesOpcode]
  · intro index live
    simp only [NativeEndpoint.onTiles, inverse index live, ↓reduceIte]
    rfl

/-- Coverage registers native leaves, native reports and membership using the same placement.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` and
`crates/binary-jolt-verifier/src/bitz/leaves.rs::NormalizedLeaves::append_sparse` -/
theorem bridge_registration_iff : BridgeRegistrationIff := by
  intro front admitted placement stage draws shapes host realizes earlier rounds point reported
    pending endpoints
  obtain ⟨_, _, _, _, _, _, _, suffix, _, planMatch⟩ := admitted.1
  have selected (s : SparsePlan) (hs : front.plan = some s) :
      s.Admitted ∧ s.layout.counts = placement.counts ∧
      s.layout.capacities = placement.capacity := by
    refine ⟨admitted.2 s hs, ?_⟩
    cases hplan : front.admitted.bitzPlan with
    | none => simp [hs, hplan] at planMatch
    | some _ =>
      rw [hs, hplan] at planMatch
      exact ⟨planMatch.1, planMatch.2.1⟩
  obtain ⟨blocks, leaves⟩ := plan_fits placement front.plan selected stage.2
  obtain ⟨sample⟩ := bundle_nonempty placement front.shape.auxiliary
  have reports := pending_fits placement host front.shape front.sources (front.projectInput stage)
    draws realizes sample blocks point reported
  have fits : ∀ e ∈ endpoints, e.Fits placement := by
    intro e he
    obtain ⟨c, hc, hn⟩ := List.mem_filterMap.mp he
    rcases List.mem_append.mp hc with hl | hr
    · exact leaves c hl e hn
    · exact reports c hr e hn
  refine ⟨fits, ?_⟩
  intro count sources context readWitness same checked table view registration data witness oracle
    nativeClaims adviceClaims auxiliaryClaims decodedClaims
  have shared : placement.SameCommitment readWitness view :=
    ⟨same.traceLength, same.counts, same.ranks, same.configuration, same.widths, same.publicRows,
      same.trace, same.indicators⟩
  have chunks := positive_chunks placement readWitness view shared suffix.1
  have coverage : (sources.values table, data) ∈ Bridge.coverageInputLanguage view ↔
      Bridge.MembershipHolds view data ∧ nativeClaims := by
    have weights := endpoint_weight placement sources readWitness context same checked
    constructor
    · rintro ⟨values, membership⟩
      refine ⟨membership, fun index => ?_⟩
      have value := values index
      rw [weights index] at value
      exact value
    · rintro ⟨membership, values⟩
      refine ⟨fun index => ?_, membership⟩
      rw [weights index]
      exact values index
  have reads := placement.reads_bridge readWitness view shared data chunks
  have registered : (nativeClaims ∧ adviceClaims ∧ auxiliaryClaims) ∧
      Bridge.MembershipHolds view data ↔
      (sources.values table, data) ∈ Bridge.coverageInputLanguage view ∧
      adviceClaims ∧ auxiliaryClaims := by
    rw [coverage]
    exact ⟨fun ⟨⟨native, other⟩, membership⟩ => ⟨⟨membership, native⟩, other⟩,
      fun ⟨⟨membership, native⟩, other⟩ => ⟨⟨native, other⟩, membership⟩⟩
  refine ⟨fun valid selection => ⟨reads valid selection, fun _ _ _ _ => rfl⟩,
    coverage, registered, ?_⟩
  have decoded_of_valid (valid : placement.DigitsValid witness)
      (selection : Bridge.BytecodeSelected view data) : decodedClaims := by
    have decoded := reads valid selection
    let holds := fun endpoint : NativeEndpoint =>
      endpoint.value = Bridge.virtualClaim (fun rank => endpoint.onTiles placement rank.val)
        (view.recordBit endpoint.source.sourceId data)
    have transfer : ∀ claim ∈ pending, ∀ endpoint, claim.native? = some endpoint →
        (claim.Holds oracle ↔ holds endpoint) := by
      intro claim mem endpoint native
      have support := fits endpoint (List.mem_filterMap.mpr ⟨claim, mem, native⟩)
      unfold holds
      rw [claim_on_tiles placement endpoint _ support.2.1 (decoded.2.1.symm.le.trans view.live_le)]
      exact native_claim_iff placement readWitness context same data
        (payloadOf placement front.shape.auxiliary data) claim endpoint native support
        (fun opcode index live => (decoded.2.2.2 opcode index live).2)
    refine ⟨transfer, ?_⟩
    have gathers : nativeClaims ↔ ∀ index, holds (endpoints.get index) := by
      apply forall_congr'
      intro index
      change ((endpoints.get index).value = Bridge.virtualClaim _
        (view.recordBit (sources.source (sources.endpointSource index)).sourceId data)) ↔ _
      rw [sources.endpoint_eq]
    rw [pending_claims_iff oracle pending holds transfer]
    exact ((and_congr (and_congr gathers.symm Iff.rfl) Iff.rfl).trans registered)
  refine ⟨decoded_of_valid, ?_⟩
  intro hot positions selection
  have valid := placement.digits_valid readWitness view shared data suffix.1 hot positions
  exact ⟨valid, reads valid selection, decoded_of_valid valid selection⟩

end BinaryJoltQed.Piop.Integer.Records
