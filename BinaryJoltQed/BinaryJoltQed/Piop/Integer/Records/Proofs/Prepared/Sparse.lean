import BinaryJoltQed.Piop.Integer.Records.Proofs.Prepared.Leaves

/-!
# Sources of the sparse reports

A zero report changes an evaluation but leaves the corresponding endpoint in the
registration. The verifier determines the sources from the member shapes alone.

## Main definitions

* `Covers` relates all reports of a batch to their planned sources.

## Main results

* `pending_sources` identifies the native sources after the verifier separates
  positions, advice and auxiliary openings. It holds for every host point and report.
-/

namespace BinaryJoltQed.Piop.Integer.Records.Prepared

open Interactive
open Bridge (SourceId)

/-- A comparison key contributes its word even when the verifier corrects the sign bit. -/
private theorem key_source {m : ℕ} (op : MOpcode) (count : ℕ)
    (record : Fin m → SparseField) (key : ComparisonKey) (point : Fin 6 → SparseField)
    (value : SparseField) :
    pendingSource (registerKey op count record key point value) = plannedKey key := by
  cases key <;> rfl

/-- The two position claims always use the indicator tables. -/
private theorem position_sources {m : ℕ} (op : MOpcode) (count : ℕ)
    (record : Fin m → SparseField) (position : Fin 6 → SparseField)
    (low high : SparseField) (source : SourceId) :
    HasSource (registerPositions op count record position low high) source ↔
      source ∈ [.positionOneHot 0, .positionOneHot 1] := by
  simp [HasSource, registerPositions, registerColumn, pendingSource, plannedColumn, eq_comm]

/-- A read comes from the first claim or a later one. -/
private theorem cons (claim : SparsePending) (rest : List SparsePending) (source : SourceId) :
    HasSource (claim :: rest) source ↔ pendingSource claim = some source ∨ HasSource rest source := by
  simp [HasSource]

/-- An empty claim list makes no reads. -/
private theorem empty (source : SourceId) : ¬ HasSource [] source := by simp [HasSource]

/-- The optional signed target adds the divisor sign and changes no other source. -/
private theorem comparison_sources {m : ℕ} (op : MOpcode) (count : ℕ) (comparison : Comparison)
    (point : Fin (12 + m) → SparseField) (report : Fin comparison.target.endpointCount → SparseField)
    (source : SourceId) :
    HasSource (registerComparison op count comparison point report) source ↔
      source ∈ plannedComparison comparison := by
  rcases comparison with ⟨left, right, target⟩
  cases target <;>
    simp only [registerComparison, plannedComparison, append, cons, empty, key_source,
      position_sources, List.mem_append, List.mem_filterMap, List.mem_cons, List.not_mem_nil] <;>
    simp only [registerColumn, pendingSource, plannedColumn, BridgeSource.sourceId, Option.some.injEq]
    <;> grind

/-- Every report reads only these sources. Each listed source has a member that reads
it at every point and value, so zero reports cannot remove a planned read. -/
private def Covers (members : List HostedMemberData) (sources : List SourceId) : Prop :=
  (∀ member ∈ members, ∀ point report source,
    HasSource (member.register point report) source → source ∈ sources) ∧
  ∀ source ∈ sources, ∃ member ∈ members, ∀ point report,
    HasSource (member.register point report) source

/-- A batch with no members needs no reads. -/
private theorem covers_nil : Covers [] [] := by simp [Covers]

/-- One member covers a list when each report uses exactly its sources. -/
private theorem covers_one (member : HostedMemberData) (sources : List SourceId)
    (reads : ∀ point report source,
      HasSource (member.register point report) source ↔ source ∈ sources) :
    Covers [member] sources := by
  simp only [Covers, List.mem_singleton, forall_eq, exists_eq_left]
  exact ⟨fun p v s => (reads p v s).mp, fun s h p v => (reads p v s).mpr h⟩

/-- Concatenating batches preserves coverage, including sources read by both. -/
private theorem covers_append {left right : List HostedMemberData} {a b : List SourceId}
    (first : Covers left a) (second : Covers right b) : Covers (left ++ right) (a ++ b) := by
  constructor
  · intro member mem point report source read
    rcases List.mem_append.mp mem with h | h
    · exact List.mem_append_left _ (first.1 _ h _ _ _ read)
    · exact List.mem_append_right _ (second.1 _ h _ _ _ read)
  · intro source mem
    rcases List.mem_append.mp mem with h | h
    · obtain ⟨m, hm, reads⟩ := first.2 _ h
      exact ⟨m, List.mem_append_left _ hm, reads⟩
    · obtain ⟨m, hm, reads⟩ := second.2 _ h
      exact ⟨m, List.mem_append_right _ hm, reads⟩

variable (shape : SparseShape) (input : PrologueInput shape) (sources : SparseSources shape)
  (draws : Fin shape.drawCount → SparseField)

/-- The class geometry determines which members register claims. -/
private theorem block_sources (index : ℕ) (block : Block) :
    Covers (shape.blockMembers input sources draws index block) (plannedSparse block.opcode) := by
  unfold SparseShape.blockMembers plannedSparse
  apply covers_append
  · split
    · apply covers_one
      intro point report source
      exact comparison_sources block.opcode block.records (comparisonOf block.opcode)
        (m := block.logCapacity) point report source
    · exact covers_nil
  · split
    · apply covers_one
      intro point report source
      dsimp only [decoderMember, registerDecoder]
      rw [cons, position_sources]
      simp [pendingSource, registerColumn, plannedColumn]
    · exact covers_nil

/-- The auxiliary member has a separate commitment. Only the live blocks contribute. -/
private theorem member_sources :
    Covers (shape.sparseMembers input sources draws)
      (shape.blocks.flatMap fun b => plannedSparse b.opcode) := by
  unfold SparseShape.sparseMembers
  rw [← List.append_nil (shape.blocks.flatMap _)]
  apply covers_append
  · constructor
    · intro member mem point report source read
      obtain ⟨i, hi, h⟩ := List.mem_flatMap.mp mem
      have get := List.getElem?_eq_getElem (List.mem_range.mp hi)
      rw [get] at h
      exact List.mem_flatMap.mpr ⟨_, List.mem_of_getElem? get,
        (block_sources shape input sources draws i _).1 _ h point report _ read⟩
    · intro source mem
      obtain ⟨b, hb, h⟩ := List.mem_flatMap.mp mem
      obtain ⟨i, get⟩ := List.mem_iff_getElem?.mp hb
      obtain ⟨m, hm, reads⟩ := (block_sources shape input sources draws i b).2 _ h
      refine ⟨m, List.mem_flatMap.mpr ⟨i, List.mem_range.mpr
        (List.getElem?_eq_some_iff.mp get).choose, ?_⟩, reads⟩
      rw [get]
      exact hm
  · split
    · exact covers_nil
    · apply covers_one
      intro point report source
      simp [HasSource, auxiliaryMember, registerAuxiliary, pendingSource]

/-- The direct sign checks read the destination precisely on W blocks. -/
private theorem sign_sources (source : SourceId) :
    HasSource (shape.signRegistrations draws) source ↔
      ∃ block ∈ shape.blocks, source ∈ plannedSign block.opcode := by
  constructor
  · rintro ⟨c, mem, eq⟩
    obtain ⟨index, hi, h⟩ := List.mem_filterMap.mp mem
    have get := List.getElem?_eq_getElem (List.mem_range.mp hi)
    refine ⟨_, List.mem_of_getElem? get, ?_⟩
    cases hs : (shape.blocks[index]'(List.mem_range.mp hi)).opcode.integerClass.signExtension with
    | none => simp [get, hs] at h
    | some sign =>
      simp [get, hs] at h
      subst c
      simpa [plannedSign, hs, eq_comm] using
        (show some SourceId.rdOut = some source from eq)
  · rintro ⟨block, mem, h⟩
    obtain ⟨i, get⟩ := List.mem_iff_getElem?.mp mem
    cases hs : block.opcode.integerClass.signExtension with
    | none => simp [plannedSign, hs] at h
    | some sign =>
      simp [plannedSign, hs] at h
      subst source
      let start := shape.blockStart i + SparseShape.comparisonDraws block + shape.decoderDraws block
      refine ⟨registerSignExtension block.opcode block.records sign
        (drawRange draws start block.logCapacity) (drawRange draws (start + block.logCapacity) 6),
        List.mem_filterMap.mpr ⟨i,
          List.mem_range.mpr (List.getElem?_eq_some_iff.mp get).choose, ?_⟩, rfl⟩
      simp [get, hs, start]

-- CHECK: crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::register
-- preserves all planned sources. `member_sources` accounts for each shape and
-- `sign_sources` handles the W blocks without a hosted comparison.
/-- Partitioning the reports and adding direct sign checks gives the sparse part of the plan. -/
theorem pending_sources {bundle : OracleBundle} {shapes : List Hosted.MemberShape}
    (host : SparseHost bundle shapes) (read : bundle.Data → SparseSources shape)
    (realizes : host.Realizes shape read input draws) (data : bundle.Data)
    {rounds : ℕ} (point : Fin rounds → SparseField) (reported : SparseHost.Reports shapes)
    (source : SourceId) :
    HasSource (host.pending shape draws point reported) source ↔
      (∃ block ∈ shape.blocks, source ∈ plannedSign block.opcode) ∨
      ∃ block ∈ shape.blocks, source ∈ plannedSparse block.opcode := by
  have covers := member_sources shape input (read data) draws
  rw [← realizes.1 data] at covers
  have partition (claim : SparsePending) :
      claim ∈ host.pending shape draws point reported ↔
        claim ∈ shape.signRegistrations draws ∨
        ∃ i, claim ∈ host.register i (Hosted.tailPoint (shapes.get i).windowLength point)
          (reported i) := by
    simp only [SparseHost.pending, List.partition_eq_filter_filter, List.mem_append,
      List.mem_filter, List.mem_flatMap, List.mem_finRange, true_and]
    grind
  rw [← sign_sources shape draws]
  constructor
  · rintro ⟨claim, mem, eq⟩
    rcases (partition claim).mp mem with h | ⟨i, hi⟩
    · exact .inl ⟨claim, h, eq⟩
    · exact .inr (List.mem_flatMap.mp (covers.1 _ (List.mem_ofFn.mpr ⟨i, rfl⟩)
        (Hosted.tailPoint (shapes.get i).windowLength point) (reported i) source ⟨claim, hi, eq⟩))
  · rintro (⟨claim, mem, eq⟩ | h)
    · exact ⟨claim, (partition _).mpr (.inl mem), eq⟩
    · obtain ⟨m, hm, reads⟩ := covers.2 source (List.mem_flatMap.mpr h)
      obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hm
      obtain ⟨claim, mem, eq⟩ := reads
        (Hosted.tailPoint (shapes.get i).windowLength point) (reported i)
      exact ⟨claim, (partition _).mpr (.inr ⟨i, mem⟩), eq⟩

end BinaryJoltQed.Piop.Integer.Records.Prepared
