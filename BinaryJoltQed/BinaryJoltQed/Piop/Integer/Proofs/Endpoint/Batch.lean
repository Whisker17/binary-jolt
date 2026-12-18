import BinaryJoltQed.Piop.Integer.Proofs.Endpoint.Members

/-!
# Matching the registered block list to the sparse batch

The registered sparse claims hold exactly when the host reports the correct block outputs and
all direct sign-extension claims vanish.
-/

namespace BinaryJoltQed.Piop.Integer

open Interactive Hosted Records Bridge Verifier.Transcript

namespace Endpoints

variable {rounds : ℕ} (point : Fin rounds → F128)
  (plan : ConfiguredLayout) (records : MOpcode → ℕ → MRecord)
  (shape : SparseShape) (sources : SparseSources shape)

/-- Each indexed block reads the same live and dummy records as the front.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparseGeometry` -/
def ReadsBlocks : Prop :=
  ∀ block index, (block, index) ∈ shape.blocks.zipIdx →
    block ∈ plan.layout.classBlocks ∧
    sources.records index = recordAt plan.layout.counts records block.opcode

/-- Index lookup recovers the block paired with that index. -/
private theorem indexedBlock {block : Block} {index : ℕ} (h : (block, index) ∈ shape.blocks.zipIdx) :
    shape.blocks[index]? = some block := by
  obtain ⟨_, bound, eq⟩ := List.mem_zipIdx h
  simp only [Nat.zero_add, Nat.sub_zero] at bound eq
  rw [List.getElem?_eq_getElem bound, eq]

/-- The configured witness supplies the sparse records at their original indices.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparseGeometry` -/
theorem readsBlocks (stage : IntegerStage) (data : stage.extended.Data)
    (blocks : shape.blocks = stage.plan.layout.classBlocks) :
    ReadsBlocks stage.plan (stage.plan.recordsOf (stage.witness data.1)) shape
      (stage.sourcesForSparse shape data) := by
  intro block index h
  have found := indexedBlock shape h
  have mem : block ∈ stage.plan.layout.classBlocks := blocks ▸ List.mem_of_getElem? found
  refine ⟨mem, ?_⟩
  funext i
  simp [IntegerStage.sourcesForSparse, ConfiguredLayout.sparseSources, SparseSources.records,
    found, (dimensions stage.plan block mem).1, recordAt]

variable (draws : Fin shape.drawCount → F128) (reads : ReadsBlocks plan records shape sources)

include reads in
/-- Sign claims are indexed by all blocks, including those with no hosted member. -/
private theorem signs_iff :
    (∀ c ∈ signEndpoints shape draws, Valid plan records c) ↔
      ∀ value ∈ shape.signExtensionClaims sources draws, value = 0 := by
  rw [signEndpoints, List.forall_mem_filterMap, SparseShape.signExtensionClaims,
    List.range_eq_range', ← List.zipIdx_map_snd, List.flatMap_map, List.forall_mem_flatMap]
  refine forall_congr' fun ⟨block, index⟩ => forall_congr' fun h => ?_
  obtain ⟨mem, same⟩ := reads block index h
  simp only [indexedBlock shape h]
  cases hs : block.opcode.integerClass.signExtension with
  | none => simp
  | some sign =>
    simp [same, -mul_ite]
    exact sign_iff plan records block mem sign hs _ _

/-- A member exactly checks its block for every report of the prescribed size. -/
private def Checks (block : Block) (member : HostedMemberData) :=
  ∀ values : List F128, values.length = member.endpointCount →
    (MemberValid plan records (memberEndpoints point block values) ↔ values = expected point member)

/-- Which sign outputs are omitted for this block. -/
private def omissions (block : Block) :=
  (if SparseShape.hasComparison block.opcode then
    [(comparisonOf block.opcode).target != .signedDivisor] else []) ++
  (if SparseShape.hasDecoder block.opcode then [false] else [])

/-- The decoder and the comparison belong to disjoint opcode classes. -/
private theorem exclusive (op : MOpcode) (hc : SparseShape.hasComparison op = true) :
    SparseShape.hasDecoder op = false := by
  unfold SparseShape.hasComparison MOpcode.integerClass at hc
  unfold SparseShape.hasDecoder
  cases h : op.shape <;> first | rfl | rw [h] at hc; contradiction

variable (input : PrologueInput shape)

/-- An indexed block contributes its comparison or decoder before any auxiliary member. -/
private noncomputable def membersAt (entry : Block × ℕ) :=
  shape.blockMembers input sources draws entry.2 entry.1

include reads in
/-- Blockwise zipping preserves alignment even when a block contributes no member. -/
private theorem aligned (entries : List (Block × ℕ)) (subset : entries ⊆ shape.blocks.zipIdx) :
    let blocks := entries.map Prod.fst
    let flags := blocks.flatMap omissions
    let members := entries.flatMap (membersAt shape sources draws input)
    flags.length = members.length ∧
      List.Forall₂ (Checks point plan records)
        (blocks.filter fun b => SparseShape.hasComparison b.opcode || SparseShape.hasDecoder b.opcode)
        (List.zipWith wireMember flags members) := by
  induction entries with
  | nil => exact ⟨rfl, .nil⟩
  | cons entry rest ih =>
    obtain ⟨block, index⟩ := entry
    obtain ⟨mem, same⟩ := reads block index (subset (by simp))
    obtain ⟨len, tail⟩ := ih (fun _ h => subset (List.mem_cons_of_mem _ h))
    dsimp only at len tail ⊢
    rw [List.map_cons, List.flatMap_cons, List.flatMap_cons, List.filter_cons]
    have atBlock : membersAt shape sources draws input (block, index) =
        shape.blockMembers input sources draws index block := rfl
    rw [atBlock, SparseShape.blockMembers, same, omissions]
    by_cases comp : SparseShape.hasComparison block.opcode = true
    · have dec := exclusive block.opcode comp
      simp only [comp, dec, Bool.false_eq_true, Bool.true_or, ↓reduceIte, List.append_nil,
        List.cons_append, List.nil_append, List.length_cons, len, List.zipWith_cons_cons,
        List.forall₂_cons, tail, and_true, true_and]
      intro values size
      exact comparisonReport point plan records block mem values dec _ _ _ _ size
    · cases dec : SparseShape.hasDecoder block.opcode with
      | true =>
        simp [comp, len, tail]
        intro values size
        exact decoderReport point plan records block mem values dec _ size
      | false =>
        simp [comp, len, tail]

include reads in
/-- The registered blocks match the prefix of the wire, leaving the auxiliary member alone. -/
private theorem wirePrefix :
    let wire := List.zipWith wireMember (omittedSigns shape)
      (shape.sparseMembers input sources draws)
    List.Forall₂ (Checks point plan records) (sparseBlocks shape)
      (wire.take (sparseBlocks shape).length) := by
  have h := aligned point plan records shape sources draws reads input shape.blocks.zipIdx
    (fun _ h => h)
  simp only [List.zipIdx_map_fst] at h
  obtain ⟨len, paired⟩ := h
  unfold omittedSigns SparseShape.sparseMembers
  have members : ((List.range shape.blocks.length).flatMap fun i =>
      match shape.blocks[i]? with
      | none => []
      | some block => shape.blockMembers input sources draws i block) =
      shape.blocks.zipIdx.flatMap (membersAt shape sources draws input) := by
    rw [List.range_eq_range', ← List.zipIdx_map_snd, List.flatMap_map]
    apply List.flatMap_congr
    rintro ⟨block, index⟩ h
    simp [indexedBlock shape h, membersAt]
  erw [members]
  dsimp only
  erw [List.zipWith_append len]
  have size := paired.length_eq
  unfold sparseBlocks
  erw [size, List.take_left]
  exact paired

/-- The split list of words and digits checks both parts of each member. -/
private theorem pairs_iff (pairs : List (List MEndpoint × List MEndpoint)) :
    ((∀ c ∈ pairs.flatMap Prod.fst, Valid plan records c) ∧
      ∀ c ∈ pairs.flatMap Prod.snd, Valid plan records c) ↔
    ∀ pair ∈ pairs, MemberValid plan records pair := by
  simp only [List.forall_mem_flatMap, MemberValid]
  exact ⟨fun ⟨left, right⟩ pair h => ⟨left pair h, right pair h⟩,
    fun both => ⟨fun pair h => (both pair h).1, fun pair h => (both pair h).2⟩⟩

/-- Zipping an indexed report with the blocks restricts the tests to the block prefix. -/
private theorem zipReports {n : ℕ} (blocks : List Block) (wire : Fin n → HostedMemberData)
    (values : Fin n → List F128) (len : ∀ i, (values i).length = (wire i).endpointCount)
    (paired : List.Forall₂ (Checks point plan records) blocks
      ((List.ofFn wire).take blocks.length)) :
    (∀ pair ∈ List.zipWith (memberEndpoints point) blocks (List.ofFn values),
      MemberValid plan records pair) ↔
    ∀ i : Fin n, i.val < blocks.length → values i = expected point (wire i) := by
  have check (i : Fin n) (hi : i.val < blocks.length) :
      MemberValid plan records (memberEndpoints point blocks[i.val] (values i)) ↔
        values i = expected point (wire i) := by
    have valid := paired.get hi (by rw [← paired.length_eq]; exact hi)
    simp only [List.get_eq_getElem, List.getElem_take, List.getElem_ofFn] at valid
    exact valid _ (len i)
  rw [List.forall_mem_iff_getElem]
  constructor
  · intro h i hi
    apply (check i hi).mp
    have member := h i.val (by simp [hi, i.isLt])
    rw [List.getElem_zipWith, List.getElem_ofFn] at member
    exact member
  · intro h j hj
    have bound : j < blocks.length ∧ j < n := by simpa using hj
    rw [List.getElem_zipWith, List.getElem_ofFn]
    exact (check ⟨j, bound.2⟩ bound.1).mpr (h _ bound.1)

/-- The host representation identifies the sent vectors, leaving only the direct signs. -/
theorem sparse_holds {bundle : OracleBundle} (allSources : bundle.Data → SparseSources shape)
    (data : bundle.Data) (atData : ReadsBlocks plan records shape (allSources data))
    (batch : SparseBatch bundle) (represents : batch.Represents shape input allSources draws)
    (native : NativeShape) (output : HostOutput native batch.shapes) :
    (sparseEndpoints (nativeShape := native) shape draws batch output).Holds plan records ↔
      (∀ i : Fin batch.shapes.length, i.val < (sparseBlocks shape).length →
        output.2.2.2.1 i = (batch.members i).outputs data
          (tailPoint (batch.shapes.get i).windowLength output.1)) ∧
      ∀ value ∈ shape.signExtensionClaims (allSources data) draws, value = 0 := by
  have paired := wirePrefix output.1 plan records shape (allSources data) draws atData input
  dsimp only at paired
  rw [(represents.2 data).2] at paired
  rw [sparseEndpoints, ofList_holds]
  simp only [List.forall_mem_append]
  rw [and_assoc, signs_iff plan records shape _ draws atData, and_comm, pairs_iff]
  refine and_congr_left fun _ => ?_
  rw [zipReports output.1 plan records _ _ _ (by intro i; exact List.length_ofFn) paired]
  refine forall_congr' fun i => imp_congr_right fun _ => ?_
  exact List.ofFn_injective.eq_iff

end Endpoints

end BinaryJoltQed.Piop.Integer
