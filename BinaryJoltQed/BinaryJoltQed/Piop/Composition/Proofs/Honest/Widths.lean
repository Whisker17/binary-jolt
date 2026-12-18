import BinaryJoltQed.Piop.Composition.Proofs.Honest.Advice
import BinaryJoltQed.Piop.Integer.Proofs.PlacementTiles

/-!
# Word geometry of the live advice claims

The arithmetic layout scans the 32-bit counts and the writer uses dyadic tiles.
Their shared ranks coincide. Filtering either enumeration to the wide ranks also
gives the same order for the separate upper halves. The physical width comes from the
reserved capacities. The storage mode also depends on the interleaving choice, as in the
admitted layout.
-/

namespace BinaryJoltQed.Piop.Composition

open Integer Integer.Records Spec
open Integer.Records.Admission
open private shared_tiles from BinaryJoltQed.Piop.Integer.Records.Proofs.Admission.Plan
open private tileRecords rank_lookup records_length opcode_mem from
  BinaryJoltQed.Piop.Integer.Records.Proofs.Bridge

/-- An entry of a filtered range has as many earlier retained indices as its position. -/
private theorem filtered_range_index {n rank i : ℕ} {keep : ℕ → Bool}
    (entry : ((List.range n).filter keep)[i]? = some rank) :
    ((List.range rank).filter keep).length = i := by
  obtain ⟨member, kept⟩ := List.mem_filter.mp (List.mem_of_getElem? entry)
  have bound := List.mem_range.mp member
  have split : List.range n = List.range rank ++ rank ::
      (List.range (n - (rank + 1))).map (fun i => rank + 1 + i) := by
    conv => lhs; rw [show n = rank + 1 + (n - (rank + 1)) by omega, List.range_add,
      List.range_succ]
    simp
  have here : ((List.range n).filter keep)[((List.range rank).filter keep).length]? =
      some rank := by
    rw [split, List.filter_append, List.filter_cons, ite_eq_left kept,
      List.getElem?_append_right (by exact le_rfl), Nat.sub_self]
    rfl
  obtain ⟨_, left⟩ := List.getElem?_eq_some_iff.mp here
  obtain ⟨_, right⟩ := List.getElem?_eq_some_iff.mp entry
  exact (List.nodup_range.filter keep).getElem_inj_iff.mp (left.trans right.symm)

variable {shape : Spec.Shape} {inst : Instance shape} (live : LivePlan inst)

/-- Both counts are the same header projection, including classes with no active records. -/
private theorem counts_eq :
    live.front.packing.placement.counts = live.front.stage.plan.layout.counts :=
  funext fun op => (live.valid.census op).symm

/-- The 32-bit scan visits exactly the nonzero dyadic tiles used by the writer. -/
private theorem tiles_eq :
    recordTiles live.front.stage.plan.layout.counts =
      canonicalTiles live.front.packing.placement.counts := by
  rw [← counts_eq live]
  symm
  let p := live.front.packing.placement
  apply canonicalTiles_eq_recordTiles
  intro op
  have admitted : p.Admitted := live.placement_admitted
  have allocation := admitted.2.2.2.2.2.2.1
  have time := admitted.2.2.2.1
  have capacity : p.capacity op ≤ (MOpcode.all.map p.capacity).sum :=
    List.le_sum_of_mem (List.mem_map.mpr ⟨_, opcode_mem _, rfl⟩)
  exact lt_of_le_of_lt ((allocation.1 op).trans (capacity.trans allocation.2.1))
    (Nat.pow_lt_pow_right (by decide) (by omega))

/-- The public record list expands the canonical tiles in their packed order. -/
private theorem records_eq :
    inst.integerRanks = (canonicalTiles live.front.packing.placement.counts).flatMap tileRecords := by
  rw [Instance.integerRanks, shared_tiles]
  rfl

/-- The arithmetic and placement readers agree at every rank, including padding. -/
theorem LivePlan.rank_record_eq (rank : ℕ) :
    live.front.stage.plan.rankRecord rank = live.front.packing.placement.atRank rank := by
  unfold ConfiguredLayout.rankRecord RecordPlacement.atRank
  rw [tiles_eq live]

/-- Every reserved record is wide exactly when the placement reserves no narrow records. -/
theorem LivePlan.shared_width :
    live.physical.sharedWidth = 2 ^ live.integer.adviceWidth := by
  let p := live.front.packing.placement
  have selected := selectedLayout inst
  rw [live.placed] at selected
  have layout : LiveLayout shape.placement.integerCapacity live.integer := selected
  have capacity : p.capacity = fun op => shape.placement.integerCapacity op.index := rfl
  have high : wideCount shape.placement.integerCapacity = p.wideCount := by
    simp [wideCount, RecordPlacement.wideCount, capacity, MOpcode.all, MOpcode.width,
      List.filter]
  have total : (MOpcode.all.map p.capacity).sum = ∑ op, shape.placement.integerCapacity op :=
    census_sum p capacity
  change (if p.wideCount = (MOpcode.all.map p.capacity).sum then 64 else 32) = _
  rw [(adviceProperties layout).1, high, total]
  split <;> rfl

/-- Every active opcode is at least as wide as the shared width. -/
theorem LivePlan.width_le (op : MOpcode) (index : ℕ)
    (active : index < live.front.packing.placement.counts op) :
    live.physical.sharedWidth ≤ op.width := by
  let p := live.front.packing.placement
  change index < p.counts op at active
  have reserved : 0 < p.capacity op :=
    lt_of_le_of_lt (Nat.zero_le _) (active.trans_le (capacityBound inst op.index))
  change (if p.wideCount = (MOpcode.all.map p.capacity).sum then 64 else 32) ≤ _
  by_cases same : p.wideCount = (MOpcode.all.map p.capacity).sum
  · rw [if_pos same]
    rcases op with o | o
    · simp [MOpcode.width]
    · exfalso
      simp only [RecordPlacement.wideCount] at same
      cases o <;> simp [MOpcode.all, MOpcode.width, List.filter] at same <;> omega
  · rw [if_neg same]
    rcases op with o | o <;> simp [MOpcode.width]

/-- Filtering the rank numbers by the lookup keeps the indices of exactly the wide rows. -/
private theorem upper_indices (width : live.physical.sharedWidth = 32) :
    let keep := fun rank => (live.front.stage.plan.rankRecord rank).any fun entry =>
      decide (live.physical.sharedWidth < entry.1.width)
    ((inst.integerRanks.map Prod.fst).zipIdx.filter fun pair =>
      decide (32 < Constraints.Run.MOp.width pair.1)).map Prod.snd =
        (List.range inst.integerRanks.length).filter keep := by
  intro keep
  have order : (inst.integerRanks.map Prod.fst).zipIdx.map Prod.snd =
      List.range inst.integerRanks.length := by
    rw [List.zipIdx_map_snd, ← List.range_eq_range', List.length_map]
  rw [← order, List.filter_map]
  apply congrArg (List.map Prod.snd)
  apply List.filter_congr
  rintro ⟨op, rank⟩ member
  have entry : (inst.integerRanks.map Prod.fst)[rank]? = some op :=
    List.mem_zipIdx_iff_getElem?.mp member
  rw [List.getElem?_map] at entry
  obtain ⟨⟨other, index⟩, hit, eq⟩ := Option.map_eq_some_iff.mp entry
  change other = op at eq
  subst other
  rw [records_eq live, ← rank_lookup] at hit
  simp only [Function.comp_def, keep, live.rank_record_eq, hit, Option.any_some, width]
  cases op <;> rfl

/-- The upper-word rank counts precisely the wide records preceding this shared rank. -/
theorem LivePlan.upper_slot (op : MOpcode) (index : ℕ)
    (active : index < live.front.packing.placement.counts op) (wide : op.width = 64)
    (mixed : live.front.packing.placement.mixed) :
    let p := live.front.packing.placement
    live.physical.upperSlot (p.recordRanks op index).1 =
      (p.recordRanks op index).2 := by
  intro p
  have width := live.shared_width.trans (live.half_width mixed)
  have entry := congrArg (Option.map Prod.snd) (live.upper_entry op index active wide)
  rw [← List.getElem?_map, upper_indices live width, Option.map_some] at entry
  exact filtered_range_index entry

/-- The interleaving predicate compares the same two rounded capacities as the allocator. -/
theorem LivePlan.in_word : live.physical.inWord = live.front.packing.placement.interleaved := by
  let p := live.front.packing.placement
  change (p.interleaved && decide (live.physical.sharedWidth = 32 ∧ 0 < p.wideCount ∧
    Nat.clog 2 p.wideCount = Nat.clog 2 (MOpcode.all.map p.capacity).sum)) = p.interleaved
  cases h : p.interleaved with
  | false => rfl
  | true =>
    obtain ⟨mixed, same⟩ := live.placement_admitted.2.2.2.2.2.2.1.2.2.1 h
    have width := live.shared_width.trans (live.half_width mixed)
    have pos : 0 < p.wideCount := by
      have hm : p.mixed = true := mixed
      simp [RecordPlacement.mixed] at hm
      exact Nat.pos_of_ne_zero hm.1
    have height : Nat.clog 2 p.ranks = Nat.clog 2 (MOpcode.all.map p.capacity).sum := by
      simp only [RecordPlacement.ranks]
      split
      · exact Nat.clog_pow 2 _ (by decide)
      · rfl
    have equal : Nat.clog 2 p.wideCount = Nat.clog 2 (MOpcode.all.map p.capacity).sum :=
      same.trans height
    simp [width, pos, equal]

end BinaryJoltQed.Piop.Composition
