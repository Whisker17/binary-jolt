import BinaryJoltQed.Piop.Composition.Defs.SparseWindows

/-!
# Agreement of the sparse reports and the public windows

The sparse batch represents the wire descriptions on every table. Reading their
rounds and output counts suffices to recover the host specification.

## Main definitions

`sparseWindows` lists the public comparison, decoder and auxiliary windows.

## Main results

* `LivePlan.split_shape` identifies the sparse plan at every split.
* `LivePlan.member_windows` fixes the windows before the sparse draw.
-/

namespace BinaryJoltQed.Piop.Composition

open Interactive Integer Integer.Records Integer.Bridge Hosted Verifier.Transcript

/-- All data of a host shape are recovered from its window key. -/
private theorem window_key_injective : Function.Injective windowKey := by
  rintro ⟨rounds, degrees, positive, outputs, deferred⟩
    ⟨other, later, valid, count, delayed⟩ same
  cases same
  rfl

-- CHECK: crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::draw
/-- Removing the summands and values leaves exactly the public degrees and report
sizes of the block. -/
private theorem block_keys (shape : SparseShape) (input : PrologueInput shape)
    (sources : SparseSources shape) (draws : Fin shape.drawCount → F128) (index : ℕ)
    (block : Block) :
    (shape.blockMembers input sources draws index block).map reportKey =
      (blockWindows block).map windowKey := by
  dsimp only [SparseShape.blockMembers, blockWindows]
  split_ifs <;> rfl

-- CHECK: crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream
/-- Block indices follow the layout. Only a plan with partials has a final
auxiliary report. -/
private theorem sparse_keys (shape : SparseShape) (input : PrologueInput shape)
    (sources : SparseSources shape) (draws : Fin shape.drawCount → F128) :
    (shape.sparseMembers input sources draws).map reportKey =
      (sparseWindows shape).map windowKey := by
  unfold SparseShape.sparseMembers sparseWindows
  rw [List.map_append, List.map_append]
  refine congrArg₂ List.append ?_ ?_
  · have indices : (List.finRange shape.blocks.length).map Fin.val =
        List.range shape.blocks.length := by
      apply List.ext_getElem <;> simp
    rw [← indices, List.flatMap_map]
    conv_rhs => rw [← List.map_get_finRange shape.blocks, List.flatMap_map]
    rw [List.map_flatMap, List.map_flatMap]
    apply List.flatMap_congr
    intro index _
    rw [List.getElem?_eq_getElem index.isLt]
    exact block_keys shape input sources draws index _
  · split <;> rename_i choice <;> (conv_rhs => rw [choice]) <;> rfl

/-- The sign flags and wire reports have equal length. The target already
determines the output count, so the wire projection keeps every report. -/
private theorem wire_reports (flags : List Bool) (members : List HostedMemberData)
    (same : flags.length = members.length) :
    List.zipWith wireMember flags members = members := by
  apply List.ext_getElem
  · simp [same]
  · intros
    rw [List.getElem_zipWith]
    rfl

-- CHECK: crates/binary-jolt-verifier/src/bitz/sparse.rs::EndpointValues
/-- A representation fixes the shape of every member, including the absence of
deferral. One table suffices to read those fields of the representation. -/
theorem represented_windows {bundle : OracleBundle} (batch : SparseBatch bundle)
    {shape : SparseShape} {input : PrologueInput shape}
    {sources : bundle.Data → SparseSources shape} {draws : Fin shape.drawCount → F128}
    (represents : batch.Represents shape input sources draws) (data : bundle.Data) :
    batch.shapes = sparseWindows shape := by
  obtain ⟨sizes, reports⟩ := represents.2 data
  rw [wire_reports _ _ sizes] at reports
  apply List.map_injective_iff.mpr window_key_injective
  rw [← sparse_keys shape input (sources data) draws, reports, List.map_ofFn]
  conv_lhs => rw [← List.ofFn_get batch.shapes, List.map_ofFn]
  apply congrArg List.ofFn
  funext index
  simp only [Function.comp_apply, windowKey, reportKey, (represents.1 index).1]

namespace LivePlan

variable {shape : Spec.Shape} {inst : Spec.Instance shape} (live : LivePlan inst)

-- CHECK: crates/binary-jolt-verifier/src/bitz/prepared.rs::PinnedArithmetic::from_layout
/-- The configured front uses the capacity computed from the selected level chain. -/
theorem pinned : live.front.Pinned live.sparse := by
  have capacity := (admitted_sparse inst _ live.admitted_plan).2.2.2.2.1
  exact ⟨congrArg (fun root => (⟨live.sparse.layout, live.sparse.schedule, root⟩ : SparsePlan))
    capacity.symm, rfl⟩

-- CHECK: crates/binary-jolt-verifier/src/bitz/prepared.rs::ArithmeticShape::from_schedule
/-- The split supplies weights and values at the decoder indices of the header. -/
theorem split_shape (split : live.front.stage.Split) :
    live.front.stage.sparseShape split = live.sparse.shape :=
  pinned_shape live.pinned split

-- CHECK: crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream
/-- No split or sparse draw changes the windows of the joint outer batch. -/
theorem member_windows (split : live.front.stage.Split)
    (prologue : SparseOutput Unit (live.front.stage.sparseShape split).drawCount) :
    (live.members split prologue).shapes = sparseWindows live.sparse.shape := by
  let stage := live.front.stage
  have represents := (sparseBatch_exists stage.extended (stage.sparseShape split)
    (stage.sparseInput split) (stage.sourcesForSparse (stage.sparseShape split))
    (stage.prologueOutput split prologue).2 (configured_routing stage split).1.valid).choose_spec
  exact (represented_windows _ represents ⟨fun _ _ _ => false, fun _ => false⟩).trans
    (congrArg sparseWindows (live.split_shape split))

end LivePlan

end BinaryJoltQed.Piop.Composition
