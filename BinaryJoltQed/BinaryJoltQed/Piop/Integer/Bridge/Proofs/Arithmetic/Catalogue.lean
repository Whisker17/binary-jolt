import BinaryJoltQed.Piop.Integer.Proofs.Stage.Reads
import BinaryJoltQed.Piop.Integer.Records.Proofs.Leaf.Bits

/-!
# The source catalogue of the admitted integer layout

The configured front and the sparse front traverse the same rectangles. A complemented
bit contributes two reads to both traversals. Only the first occurrence of each source
gets a split index.

## Main definitions

* `physicalSource` expresses a configured read in the sparse plan's vocabulary.
* `admittedCatalogue` assigns split indices to the original claims of the sparse plan.

## Main results

* `catalogue_order` identifies the complete ordered lists of physical sources.
-/

namespace BinaryJoltQed.Piop.Integer.Bridge

open Records
open private LeafProof.locate_view from BinaryJoltQed.Piop.Integer.Records.Proofs.Leaf.Bits

/-- Both readers distinguish the two decoder pieces from words and flags.
`crates/binary-jolt-verifier/src/bitz/leaves/source.rs::LeafSource` -/
def physicalSource : RecordSource → Records.LeafSource
  | .word field => .column (.word field)
  | .flag field => .column (.flag field)
  | .quotient => .decoder .quotient
  | .gap => .decoder .gap

/-- Convert one entry without changing its opcode. -/
def physicalEntry (entry : MOpcode × RecordSource) : LeafProof.Entry :=
  (entry.1, physicalSource entry.2)

/-- No two leaves of the original commitment collapse to the same physical entry. -/
private theorem entry_injective : Function.Injective physicalEntry := by
  rintro ⟨left, leftSource⟩ ⟨right, rightSource⟩ same
  cases leftSource <;> cases rightSource <;> simp [physicalEntry, physicalSource] at same ⊢ <;>
    exact same

/-- The view traversal places the given bit just after the preceding views. -/
private theorem at_view (opcode : MOpcode) (index : ℕ) (view : ViewKind)
    (found : opcode.integerClass.views[index]? = some view)
    (bit : ℕ) (inside : bit < view.bitWidth opcode.width) :
    (columnReads opcode)[opcode.integerClass.viewOffset index + bit]? =
      some (RecordSource.viewReads opcode.width bit view) := by
  obtain ⟨bound, rfl⟩ := List.getElem?_eq_some_iff.mp found
  let scan := fun source : ViewKind => (List.range (source.bitWidth opcode.width)).map
    fun position => RecordSource.viewReads opcode.width position source
  have width : opcode.integerClass.width = opcode.width := by
    unfold MOpcode.integerClass
    cases opcode.shape <;> rfl
  have offset : ((opcode.integerClass.views.take index).flatMap scan).length =
      opcode.integerClass.viewOffset index := by
    simp [scan, List.length_flatMap, IntegerClass.viewOffset, width]
  change (opcode.integerClass.views.flatMap scan)[_]? = _
  conv_lhs =>
    arg 1
    rw [← List.take_append_drop index opcode.integerClass.views, List.flatMap_append,
      List.drop_eq_getElem_cons bound, List.flatMap_cons]
  rw [List.getElem?_append_right (by omega), offset, Nat.add_sub_cancel_left,
    List.getElem?_append_left (by simpa [scan] using inside)]
  simp only [scan, List.getElem?_map, List.getElem?_range inside, Option.map_some]

/-- Every view ends inside the logical width, so padding contributes no reads. -/
private theorem pad_reads (opcode : MOpcode) (column : ℕ)
    (padding : opcode.integerClass.logicalBits ≤ column) : opcode.sourceReads column = [] := by
  have last : ∀ index : Fin opcode.integerClass.views.length,
      opcode.integerClass.viewOffset index +
        (opcode.integerClass.views.get index).bitWidth opcode.integerClass.width ≤
          opcode.integerClass.logicalBits := by
    rcases opcode with op | op <;> cases op <;> decide
  apply List.flatMap_eq_nil_iff.mpr
  rintro ⟨view, index⟩ member
  have found : opcode.integerClass.views[index]? = some view := List.mem_zipIdx_iff_getElem?.mp member
  obtain ⟨bound, rfl⟩ := List.getElem?_eq_some_iff.mp found
  have stop := last ⟨index, bound⟩
  simp only [List.get_eq_getElem] at stop
  simp only [ViewKind.sourceReads]
  split_ifs <;> first | rfl | omega

/-- Every logical column contributes the same reads in order, including the dividend
sign after the advice bit in signed division. -/
private theorem column_reads (opcode : MOpcode) (column : ℕ) :
    (opcode.sourceReads column).map Prod.fst =
      (((columnReads opcode)[column]?).getD []).map fun read => physicalSource read.1 := by
  by_cases inside : column < opcode.integerClass.logicalBits
  · obtain ⟨index, _, view, found, bit, valid, offset, reads, _⟩ :=
      LeafProof.locate_view opcode column inside
    rw [reads, offset, at_view opcode index view found bit valid, Option.getD_some,
      ViewKind.sourceReads, ite_eq_left valid]
    cases view <;> simp only [RecordSource.viewReads] <;> first | rfl | split_ifs <;> rfl
  · rw [pad_reads opcode column (Nat.le_of_not_lt inside),
      List.getElem?_eq_none (by rw [StageProof.column_count]; omega)]
    rfl

/-- The same range of logical columns contributes the same physical sources, including
when a padded rectangle extends past the last logical column. -/
private theorem column_range (opcode : MOpcode) (start width : ℕ) :
    opcode.columnClasses start width =
      ((((columnReads opcode).drop start).take width).flatten.map fun read =>
        (opcode, read.1)).map physicalEntry := by
  induction width with
  | zero => simp [MOpcode.columnClasses]
  | succ width previous =>
    have reads := congrArg (List.map fun source => (opcode, source))
      (column_reads opcode (start + width))
    simp only [List.map_map, Function.comp_def] at reads
    unfold MOpcode.columnClasses at *
    rw [List.range_succ, List.flatMap_append, List.flatMap_singleton, previous, reads]
    by_cases present : width < ((columnReads opcode).drop start).length
    · rw [List.take_succ_eq_append_getElem present, List.flatten_append, List.map_append,
        ← List.getElem?_drop, List.getElem?_eq_getElem present]
      simp [Function.comp_def, physicalEntry]
    · rw [List.getElem?_eq_none (by simp only [List.length_drop] at present; omega),
        List.take_of_length_le (Nat.le_of_not_lt present), List.take_of_length_le (by omega)]
      simp

/-- Discarding repetitions from the end of the reversed scan keeps the first use of
each source in the original order. -/
private theorem first_uses (entries : List LeafProof.Entry) :
    LeafProof.collect entries = entries.reverse.dedup.reverse := by
  induction entries using List.reverseRecOn with
  | nil => rfl
  | append_singleton entries source previous =>
    simp only [LeafProof.collect, List.foldl_append, List.foldl_cons, List.foldl_nil] at previous ⊢
    rw [List.reverse_append, List.reverse_singleton, List.singleton_append]
    have seen : source ∈ LeafProof.collect entries ↔ source ∈ entries.reverse := by
      simp [LeafProof.mem_collect]
    split
    · rename_i present
      rw [List.dedup_cons_of_mem (seen.mp present), previous]
    · rename_i absent
      rw [List.dedup_cons_of_notMem (seen.not.mp absent), List.reverse_cons, previous]

-- CHECK: crates/binary-jolt-verifier/src/bitz/leaves/compile/sizes.rs::original_sizes
-- traverses the same rectangles as `column_range` before numbering first uses.
/-- The original leaf order of the sparse plan is exactly the configured split order.
The shared layout traverses blocks, and the primary layout traverses rectangles. -/
theorem catalogue_order (layout : MLayout) :
    layout.originalClasses = (sourceOrder layout).map physicalEntry := by
  unfold MLayout.originalClasses sourceOrder
  dsimp only
  rw [← LeafProof.collect, first_uses, List.map_reverse,
    ← List.dedup_map_of_injective entry_injective, List.map_reverse]
  congr 3
  cases layout.placement with
  | shared width tiles =>
    rw [List.map_flatMap]
    exact List.flatMap_congr fun block _ => column_range block.opcode 0 _
  | perClass rectangles =>
    rw [List.map_flatMap]
    apply List.flatMap_congr
    intro rectangle _
    cases layout.blocks[rectangle.block]? with
    | none => rfl
    | some block => exact column_range block.opcode _ _

-- CHECK: crates/binary-jolt-verifier/src/bitz/prepared.rs::PinnedArithmetic::from_layout
-- constructs the split classes. `catalogue_order` identifies the complete enumeration.
/-- The catalogue has one entry per original split in the admitted plan. A live class
has a first source, so the spare index for the empty partition is unnecessary. -/
def admittedCatalogue (plan : ConfiguredLayout) (sources : LogicalSources plan.system.logBits)
    (count : sources.pieceCount = plan.layout.originalClasses.length)
    (kinds : ∀ index, sources.kind index =
      (plan.layout.originalClasses.get (Fin.cast count index)).2.kind) :
    SourceCatalogue plan sources := by
  have length : sources.pieceCount = (sourceOrder plan.layout).length := by
    rw [count, catalogue_order, List.length_map]
  refine ⟨fun index => (sourceOrder plan.layout).get (Fin.cast length index), ?_, ?_⟩
  · apply List.ext_getElem
    · simp [length]
    · intro index within valid
      simp [List.get_eq_getElem]
  · intro index
    rw [kinds]
    have found : plan.layout.originalClasses.get (Fin.cast count index) =
        physicalEntry ((sourceOrder plan.layout).get (Fin.cast length index)) := by
      have ordinal := congrArg (fun entries => entries[index.val]?) (catalogue_order plan.layout)
      simp only [List.getElem?_map, List.getElem?_eq_getElem (show index.val <
        plan.layout.originalClasses.length by rw [← count]; exact index.isLt),
        List.getElem?_eq_getElem (show index.val < (sourceOrder plan.layout).length by
          rw [← length]; exact index.isLt), Option.map_some] at ordinal
      exact Option.some.inj ordinal
    rw [found]
    generalize (sourceOrder plan.layout).get (Fin.cast length index) = entry
    rcases entry with ⟨_, ((_ | _ | _ | _) | _ | _ | _)⟩ <;> rfl

end BinaryJoltQed.Piop.Integer.Bridge
