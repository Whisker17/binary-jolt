import BinaryJoltQed.Piop.Integer.Bridge.Defs.Arithmetic.Plan
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.Arithmetic.Catalogue

/-!
# The sparse geometry of the configured front

The verifier numbers the original splits before projecting the decoder pieces.
Each nonterminal level contributes one table in the auxiliary commitment.

## Main definitions

* `decoderIndex` retains the original split number for a quotient or gap.

## Main results

* `pinned_levels` identifies the layout, the level chain and the logical leaves.
* `pinned_shape` identifies the blocks, decoder indices and auxiliary geometry.
* `pinned_tables` identifies all partial bits, including on arbitrary payloads.
-/

namespace BinaryJoltQed.Piop.Integer.Bridge

open Records

/-- A decoder opening keeps its ordinal in the original list of splits. -/
private def decoderIndex (entries : List (MOpcode × RecordSource))
    (entry : MOpcode × RecordSource) : Option DecoderSource :=
  match entry.2 with
  | .quotient => some ⟨entries.idxOf entry, entry.1, .quotient⟩
  | .gap => some ⟨entries.idxOf entry, entry.1, .gap⟩
  | .word _ | .flag _ => none

/-- First-use order makes the ordinal computed by searching the catalogue unique. -/
private theorem decoder_inventory (layout : MLayout) :
    (sourceOrder layout).filterMap (decoderIndex (sourceOrder layout)) =
      layout.decoderInventory := by
  have unique : (sourceOrder layout).Nodup := by
    unfold sourceOrder
    apply List.nodup_reverse.mpr
    exact List.nodup_dedup _
  have mapped : layout.originalClasses.zipIdx =
      (sourceOrder layout).zipIdx.map fun entry => (physicalEntry entry.1, entry.2) := by
    rw [catalogue_order]
    apply List.ext_getElem <;> simp [List.getElem_zipIdx]
  conv_lhs =>
    arg 2
    rw [← List.zipIdx_map_fst 0 (sourceOrder layout)]
  rw [List.filterMap_map, MLayout.decoderInventory, mapped, List.filterMap_map]
  apply List.filterMap_congr
  rintro ⟨⟨opcode, source⟩, index⟩ member
  have lookup : (sourceOrder layout)[index]? = some (opcode, source) :=
    List.mem_zipIdx_iff_getElem?.mp member
  have same : (sourceOrder layout).idxOf (opcode, source) = index := by
    obtain ⟨bound, found⟩ := List.getElem?_eq_some_iff.mp lookup
    rw [← found]
    exact unique.idxOf_getElem index bound
  cases source <;> simp only [Function.comp_apply, decoderIndex, physicalEntry, physicalSource,
    same]

/-- The split values and weights have no effect on the decoder ordinals. -/
private theorem decoder_indices (stage : IntegerStage) (split : stage.Split) :
    (stage.sparseShape split).decoderPieces = stage.plan.layout.decoderInventory := by
  rw [← decoder_inventory, ← stage.catalogue.order]
  simp only [IntegerStage.sparseShape, IntegerStage.decoderEntries, List.map_filterMap,
    List.ofFn_eq_map, List.filterMap_map]
  apply List.filterMap_congr
  intro piece _
  simp only [Function.comp_apply, decoderIndex]
  cases entry : stage.catalogue.entry piece with
  | mk opcode source => cases source <;> rfl

/-- A nonempty payload has eight column coordinates and at least one row coordinate.
A one-level chain needs no commitment. -/
private theorem auxiliary_shape (sparse : SparsePlan) :
    (if sparse.schedule.nonterminalCount = 0 then none else
      some (⟨sparse.schedule.payloadVariables, sparse.schedule.nonterminalCount⟩ :
        AuxiliaryGeometry)) = sparse.shape.auxiliary := by
  simp only [SparsePlan.shape, SparsePlan.capacity, SparsePlan.variableCount,
    ExponentSchedule.payloadVariables, Planner.auxiliaryLog]
  split_ifs <;> simp only [Option.map_none, Option.map_some, Option.getD_some] <;>
    congr 2 <;> omega

-- CHECK: crates/binary-jolt-verifier/src/bitz/prepared.rs::PinnedArithmetic::from_layout
-- fixes the levels and leaves together. `pinned_front` supplies the recovered plan.
/-- The original equations, exponent wire and source partition all use the admitted
layout. Their index types agree through the equality of the two layouts. -/
theorem pinned_levels {front : CommittedFront} {sparse : SparsePlan}
    (pinned : front.Pinned sparse) :
    front.stage.plan.layout = sparse.layout ∧ HEq front.stage.levels sparse.schedule ∧
      HEq front.stage.sources sparse.leafSources := by
  rw [← pinned.1]
  exact ⟨rfl, HEq.rfl, heq_of_eq pinned.2⟩

-- CHECK: crates/binary-jolt-verifier/src/bitz/prepared.rs::ArithmeticShape::from_schedule
-- uses the decoder count of the planned leaves. `pinned_front` recovers their indices.
/-- Every split uses the admitted sparse shape, including the ordinal of each decoder
claim and the number and dimension of the auxiliary tables.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::verify` -/
theorem pinned_shape {front : CommittedFront} {sparse : SparsePlan}
    (pinned : front.Pinned sparse) (split : front.stage.Split) :
    front.stage.sparseShape split = sparse.shape := by
  rw [← pinned.1]
  have indices := decoder_indices front.stage split
  have auxiliary := auxiliary_shape front.sparsePlan
  exact congrArg₂ (fun pieces tables =>
    (⟨front.plan.layout.classBlocks, pieces, tables⟩ : SparseShape)) indices auxiliary

/-- Summing the preceding table sizes gives the same offset in both representations. -/
theorem offset_eq (sparse : SparsePlan) (level : Fin sparse.schedule.nonterminalCount) :
    tableOffset sparse.schedule level = sparse.offset level := by
  unfold tableOffset SparsePlan.offset
  rw [← List.sum_toFinset _ List.nodup_range, List.toFinset_range]

-- CHECK: crates/binary-jolt-verifier/src/bitz/plan/geometry.rs::Levels::aux_layout
-- uses `offset_eq` for the stride of each table. No assumption on the payload is required.
/-- Projecting the commitment at each scheduled offset gives precisely the partials
of the configured exponent verifier. -/
theorem pinned_tables (front : CommittedFront) (payload : front.levels.Payload) :
    front.levels.tablesOf payload =
      front.sparsePlan.tables (front.levels.payloadBit payload) := by
  funext level index
  exact congrArg (fun offset => front.levels.payloadBit payload (offset + index.val))
    (offset_eq front.sparsePlan level)

end BinaryJoltQed.Piop.Integer.Bridge
