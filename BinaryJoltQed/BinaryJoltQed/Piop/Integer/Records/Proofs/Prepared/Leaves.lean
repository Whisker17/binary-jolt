import BinaryJoltQed.Piop.Integer.Records.Proofs.Leaf.Claims
import BinaryJoltQed.Piop.Integer.Records.Proofs.Prepared.Order

/-!
# The prepared sources of the original leaves

The verifier visits a class once even when its columns span several rectangles.
The reservation fixes the source set before the verifier binds the live counts.

## Main definitions

* `HasSource` records whether a pending claim needs a given cycle read.

## Main results

* `planned_membership` reads the plan on the blocks of either admitted layout.
* `first_operand` rules out a membership-only read plan for every admitted layout.
* `earlier_sources` identifies the native sources of the normalized leaves for every transcript.
-/

namespace BinaryJoltQed.Piop.Integer.Records.Prepared

open Bridge (SourceId)
open LeafProof LayoutProof

/-- Each reserved opcode occurs exactly once in the sparse class list, in catalogue order.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::m_blocks` -/
theorem block_opcodes (layout : MLayout) :
    layout.classBlocks.map Block.opcode = (liveBlocks layout.capacities).map Block.opcode := by
  simp [MLayout.classBlocks, liveBlocks, Function.comp_def]

/-- Reordering the blocks preserves the set of reads when the same opcodes occur. -/
private theorem reorder (source : SourceId) (left right : List Block)
    (same : ∀ op, op ∈ left.map Block.opcode ↔ op ∈ right.map Block.opcode)
    (f : MOpcode → List SourceId) :
    (∃ b ∈ left, source ∈ f b.opcode) ↔ ∃ b ∈ right, source ∈ f b.opcode := by
  constructor
  · rintro ⟨b, hb, h⟩
    obtain ⟨c, hc, eq⟩ := List.mem_map.mp ((same b.opcode).mp
      (List.mem_map_of_mem (f := Block.opcode) hb))
    exact ⟨c, hc, eq.symm ▸ h⟩
  · rintro ⟨b, hb, h⟩
    obtain ⟨c, hc, eq⟩ := List.mem_map.mp ((same b.opcode).mpr
      (List.mem_map_of_mem (f := Block.opcode) hb))
    exact ⟨c, hc, eq.symm ▸ h⟩

/-- The catalogue and the sparse layout have the same per-opcode reads. -/
private theorem unpack (layout : MLayout) (source : SourceId) (reads : MOpcode → List SourceId) :
    source ∈ ((liveBlocks layout.capacities).flatMap fun b =>
      (reads b.opcode).map (b.opcode, ·)).map Prod.snd ↔
    ∃ b ∈ layout.classBlocks, source ∈ reads b.opcode := by
  rw [← reorder source (liveBlocks layout.capacities) layout.classBlocks
    (fun _ => by rw [block_opcodes]) reads]
  rw [List.mem_map]
  constructor
  · rintro ⟨entry, mem, rfl⟩
    obtain ⟨block, hb, h⟩ := List.mem_flatMap.mp mem
    obtain ⟨_, hs, rfl⟩ := List.mem_map.mp h
    exact ⟨block, hb, hs⟩
  · rintro ⟨b, hb, h⟩
    exact ⟨(b.opcode, source), List.mem_flatMap.mpr ⟨b, hb,
      List.mem_map.mpr ⟨source, h, rfl⟩⟩, rfl⟩

/-- The verifier reads leaves from packed spans and sparse claims from rounded class blocks.
Both scans cover the reserved opcodes, including classes whose live prefix is empty.
`crates/binary-jolt-verifier/src/bitz/prepared.rs::PinnedArithmetic::from_layout` -/
theorem planned_membership {layout : MLayout} (admitted : layout.Admitted) (source : SourceId) :
    source ∈ (plannedEndpoints layout.capacities).map Prod.snd ↔
      (∃ block ∈ layout.blocks, source ∈ plannedLeaves block.opcode) ∨
      (∃ block ∈ layout.classBlocks, source ∈ plannedSign block.opcode) ∨
      (∃ block ∈ layout.classBlocks, source ∈ plannedSparse block.opcode) := by
  have partition (entries : List (MOpcode × SourceId)) :
      source ∈ (entries.filter (fun e => !plannedPosition e) ++
        entries.filter plannedPosition).map Prod.snd ↔ source ∈ entries.map Prod.snd := by
    rw [List.mem_map, List.mem_map]
    apply exists_congr
    intro entry
    cases h : plannedPosition entry <;> simp [h]
  rw [plannedEndpoints, List.map_append, List.mem_append]
  simp only [plannedSparseEndpoints]
  rw [partition, unpack layout source plannedLeaves,
    unpack layout source (fun op => plannedSparse op ++ plannedSign op),
    reorder source layout.blocks layout.classBlocks (class_opcodes admitted) plannedLeaves]
  simp only [List.mem_append, and_or_left, exists_or]
  exact or_congr Iff.rfl or_comm

/-- A pending claim names at most one native source. -/
def pendingSource : SparsePending → Option SourceId
  | .linear _ column .. => plannedColumn column
  | .auxiliary .. => none

/-- A source occurs if some claim reads it, even when all its weights vanish. -/
def HasSource (claims : List SparsePending) (source : SourceId) : Prop :=
  ∃ claim ∈ claims, pendingSource claim = some source

/-- Appending the claims takes the union of their sources. -/
theorem append (left right : List SparsePending) (source : SourceId) :
    HasSource (left ++ right) source ↔ HasSource left source ∨ HasSource right source := by
  simp only [HasSource, List.mem_append, or_and_right, exists_or]

/-- Selecting the native endpoints discards precisely the claims with no cycle read. -/
theorem native (claims : List SparsePending) (source : SourceId) :
    (∃ e ∈ SparsePending.nativeEndpoints claims, e.source.sourceId = source) ↔
      HasSource claims source := by
  have single (c : SparsePending) :
      (∃ e, c.native? = some e ∧ e.source.sourceId = source) ↔ pendingSource c = some source := by
    rcases c with ⟨_, (⟨(_ | _ | _ | _)⟩ | _ | _), _, _, _⟩ | _ <;>
      simp [SparsePending.native?, pendingSource, plannedColumn, BridgeSource.sourceId]
  simp only [HasSource, ← single, SparsePending.nativeEndpoints, List.mem_filterMap]
  grind

/-- A block contributes its own catalogue even when its rectangles are separated. -/
theorem original_sources {layout : MLayout} (admitted : layout.Admitted) (source : SourceId) :
    (∃ entry ∈ layout.originalClasses, plannedLeaf entry.2 = some source) ↔
      ∃ block ∈ layout.blocks, source ∈ plannedLeaves block.opcode := by
  constructor
  · rintro ⟨⟨op, col⟩, mem, eq⟩
    obtain ⟨b, hb, rfl⟩ := owner _ mem
    refine ⟨b, hb, List.mem_filterMap.mpr ⟨(b.opcode, col), ?_, eq⟩⟩
    change (b.opcode, col) ∈ catalog b.opcode
    rw [← by_opcode admitted hb]
    exact List.mem_filter.mpr ⟨mem, decide_eq_true rfl⟩
  · rintro ⟨b, hb, mem⟩
    obtain ⟨entry, he, eq⟩ := List.mem_filterMap.mp mem
    change entry ∈ catalog b.opcode at he
    rw [← by_opcode admitted hb] at he
    exact ⟨entry, (List.mem_filter.mp he).1, eq⟩

/-- For either layout the gather indices recover the actual leaf order, followed by
comparison and sign-extension claims and finally the normalized positions.
`crates/binary-jolt-verifier/src/bitz/prepared.rs::PinnedArithmetic::from_layout` -/
theorem layout_order {layout : MLayout} (admitted : layout.Admitted) :
    ∃ count, ∃ order : Bridge.SourceOrder count,
      List.ofFn order.source = preparedComposition layout.capacities ∧
      List.ofFn (fun i => ((order.endpoint i).opcode, order.source (order.endpointSource i))) =
        layout.plannedEndpoints := by
  apply prepared_order_for _ admitted.reserved
  intro source
  rw [MLayout.plannedEndpoints, plannedEndpoints, List.map_append, List.map_append,
    List.mem_append, List.mem_append]
  refine or_congr ?_ Iff.rfl
  rw [unpack layout source plannedLeaves,
    ← reorder source layout.blocks layout.classBlocks (class_opcodes admitted) plannedLeaves,
    ← original_sources admitted, List.map_filterMap, List.mem_filterMap]
  apply exists_congr
  intro entry
  cases plannedLeaf entry.2 <;> simp

-- CHECK: crates/binary-jolt-verifier/src/bitz/prepared.rs::PinnedArithmetic::from_layout
-- includes the native leaf schedule even when no opcode has a sparse member.
/-- Every admitted arithmetic plan reads the first operand, even if every reserved class
has zero live records.
`crates/binary-jolt-verifier/src/bitz/prepared.rs::PinnedArithmetic::from_layout` -/
theorem first_operand {layout : MLayout} (admitted : layout.Admitted) :
    SourceId.rs1 ∈ preparedComposition layout.capacities := by
  rw [prepared_mem _ _ admitted.reserved, planned_membership admitted, ← original_sources admitted]
  obtain ⟨block, member⟩ := block_exists admitted
  have read (operation : MOpcode) : 0 < operation.integerClass.logicalBits ∧
      (LeafSource.column (.word .rs1), 0) ∈ operation.sourceReads 0 := by
    rcases operation with operation | operation <;> cases operation <;> decide
  exact .inr (.inr (.inl ⟨_, original_mem admitted member (read _).1 (read _).2, rfl⟩))

-- CHECK: crates/binary-jolt-verifier/src/bitz/leaves.rs::BoundLeaves::normalize_endpoints
-- uses the planned original classes, regardless of the reported split values.
/-- Every transcript leaves exactly the planned native sources on the original table. -/
theorem earlier_sources {plan : SparsePlan} (admitted : plan.Admitted)
    (leaves : LeafTranscript plan) (source : SourceId) :
    HasSource (plan.earlier leaves.claims) source ↔
      ∃ block ∈ plan.layout.blocks, source ∈ plannedLeaves block.opcode := by
  rw [← original_sources admitted.1]
  constructor
  · rintro ⟨claim, mem, eq⟩
    obtain ⟨piece, hp, h⟩ := List.mem_filterMap.mp mem
    obtain ⟨opcode, column, get⟩ := column_get admitted leaves hp
    refine ⟨(opcode, .column column), List.mem_of_getElem? get, ?_⟩
    rw [get] at h
    cases h
    exact eq
  · rintro ⟨⟨op, col | part⟩, mem, eq⟩
    · obtain ⟨i, get⟩ := List.mem_iff_getElem?.mp mem
      let piece := claimAt leaves (ordinal plan i)
      have hp : piece ∈ leaves.claims.normalized.native ++ leaves.claims.normalized.advice := by
        apply (columns_iff leaves piece).mpr
        refine ⟨List.mem_map.mpr ⟨_, List.mem_finRange _, rfl⟩, ?_⟩
        change (plan.leafSources.kind (ordinal plan i)).IsDecoder = false
        rw [kind_get admitted get]
        cases col with
        | word w => cases w <;> rfl
        | flag | position => rfl
      have val : piece.piece = i :=
        ordinal_val admitted (List.getElem?_eq_some_iff.mp get).choose
      let weight := fun record (bit : Fin 64) => if record < plan.layout.counts op then
        plan.originalWeight leaves.claims op (.column col) record bit.val else 0
      refine ⟨.linear op col (plan.layout.counts op) weight piece.value,
        List.mem_filterMap.mpr ⟨piece, hp, ?_⟩, eq⟩
      rw [val, get]
      rfl
    · contradiction

end BinaryJoltQed.Piop.Integer.Records.Prepared
