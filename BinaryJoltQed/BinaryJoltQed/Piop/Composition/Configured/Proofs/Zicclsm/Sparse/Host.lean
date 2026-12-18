import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Sparse.Members

/-!
# Soundness interpretation of the mixed outer host

At fixed committed data the comparison and decoder members can be replaced
by the terminal polynomials evaluated on the physical columns. The verifier
uses the same member shapes and final claims. The optional last member still
opens the original auxiliary payload.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Configured.PhysicalSparse

open Interactive Hosted Integer Integer.Records Integer.Bridge Verifier.Transcript
open private Endpoints.indexedBlock Endpoints.exclusive Endpoints.membersAt from
  BinaryJoltQed.Piop.Integer.Proofs.Endpoint.Batch
open private description from BinaryJoltQed.Piop.Integer.Proofs.Phases
open private flag_count from BinaryJoltQed.Piop.Integer.Proofs.Payload

section Wire

variable (cols : Columns) (shape : SparseShape) (sources : SparseSources shape)
  (draws : Fin shape.drawCount → F128) (input : PrologueInput shape)

private theorem aligned (entries : List (Block × ℕ)) :
    let blocks := entries.map Prod.fst
    List.Forall₂ (Realizes cols)
      (blocks.filter fun b => SparseShape.hasComparison b.opcode || SparseShape.hasDecoder b.opcode)
      (entries.flatMap (Endpoints.membersAt shape sources draws input)) := by
  induction entries with
  | nil => exact .nil
  | cons entry rest ih =>
    obtain ⟨block, index⟩ := entry
    dsimp only at ih ⊢
    rw [List.map_cons, List.flatMap_cons, List.filter_cons]
    unfold Endpoints.membersAt
    rw [SparseShape.blockMembers]
    by_cases comp : SparseShape.hasComparison block.opcode = true
    · have dec := Endpoints.exclusive block.opcode comp
      simp only [comp, dec, Bool.false_eq_true, Bool.true_or, ↓reduceIte, List.append_nil,
        List.cons_append, List.nil_append]
      exact .cons (comparison_realizes cols block _ _ _ _ _ dec) ih
    · cases dec : SparseShape.hasDecoder block.opcode with
      | true =>
        simp only [comp, Bool.or_true, ↓reduceIte]
        exact .cons (decoder_realizes cols block _ dec _) ih
      | false =>
        simp [comp]
        exact ih

private theorem unchanged (flags : List Bool) (ms : List HostedMemberData)
    (len : flags.length = ms.length) :
    List.zipWith wireMember flags ms = ms := by
  induction flags generalizing ms with
  | nil => simpa using len.symm
  | cons f flags ih =>
    cases ms with
    | nil => simp at len
    | cons m ms => rw [List.zipWith_cons_cons, ih ms (by simpa using len)]; rfl

private theorem prefix_realizes :
    List.Forall₂ (Realizes cols) (sparseBlocks shape)
      ((shape.sparseMembers input sources draws).take (sparseBlocks shape).length) := by
  have paired := aligned cols shape sources draws input shape.blocks.zipIdx
  simp only [List.zipIdx_map_fst] at paired
  have members : ((List.range shape.blocks.length).flatMap fun i =>
      match shape.blocks[i]? with
      | none => []
      | some block => shape.blockMembers input sources draws i block) =
      shape.blocks.zipIdx.flatMap (Endpoints.membersAt shape sources draws input) := by
    rw [List.range_eq_range', ← List.zipIdx_map_snd, List.flatMap_map]
    apply List.flatMap_congr
    rintro ⟨block, index⟩ h
    simp [Endpoints.indexedBlock shape h, Endpoints.membersAt]
  unfold SparseShape.sparseMembers sparseBlocks
  erw [members, paired.length_eq, List.take_left]
  exact paired

end Wire

variable (stage : IntegerStage) (split : stage.Split) (data : stage.extended.Data)
  (draws : Fin (stage.sparseShape split).drawCount → F128)
  (batch : SparseBatch stage.extended)
  (represents : batch.Represents (stage.sparseShape split) (stage.sparseInput split)
    (stage.sourcesForSparse (stage.sparseShape split)) draws)
  (cols : Columns)

private def Reports {s : NativeShape} (output : HostOutput s batch.shapes) :=
  let claims := stage.endpoints (nativeShape := s) split (stage.sparseShape split) draws batch output
  (∀ c ∈ claims.native ++ claims.advice, cols.Holds c) ∧
    ∀ pending, stage.pendingOpening (nativeShape := s) split batch output =
      some pending → pending.Holds data.2

private theorem pair {s : NativeShape} (output : HostOutput s batch.shapes)
    (reports : Reports stage split data draws batch cols (s := s) output)
    (i : Fin batch.shapes.length)
    (hi : i.val < (sparseBlocks (stage.sparseShape split)).length) :
    PairHolds cols (memberEndpoints output.1 (sparseBlocks (stage.sparseShape split))[i.val]
      (List.ofFn (output.2.2.2.1 i))) := by
  let vals := List.ofFn fun j => List.ofFn (output.2.2.2.1 j)
  let pairs := List.zipWith (memberEndpoints output.1) (sparseBlocks (stage.sparseShape split)) vals
  have mem : memberEndpoints output.1 (sparseBlocks (stage.sparseShape split))[i.val]
      (List.ofFn (output.2.2.2.1 i)) ∈ pairs := by
    have lt : i.val < pairs.length := by simp [pairs, vals, hi, i.isLt]
    have atIndex := List.getElem_mem lt
    rw [List.getElem_zipWith, List.getElem_ofFn] at atIndex
    exact atIndex
  have holds := reports.1
  simp only [IntegerStage.endpoints, MEndpoints.append, sparseEndpoints, MEndpoints.ofList,
    List.forall_mem_append, List.forall_mem_filter] at holds
  have either (c : MEndpoint) (inPairs : c ∈ pairs.flatMap Prod.fst ∨ c ∈ pairs.flatMap Prod.snd) :
      cols.Holds c := by
    cases h : c.source.router with
    | none =>
      rcases inPairs with left | right
      · exact holds.2.2.1.2 c left (by simp [h])
      · exact holds.2.2.2 c right (by simp [h])
    | some _ =>
      rcases inPairs with left | right
      · exact holds.1.2.1.2 c left (by simp [h])
      · exact holds.1.2.2 c right (by simp [h])
  exact ⟨fun c h => either c (.inl (List.mem_flatMap.mpr ⟨_, mem, h⟩)),
    fun c h => either c (.inr (List.mem_flatMap.mpr ⟨_, mem, h⟩))⟩

include represents

private theorem realized (i : Fin batch.shapes.length)
    (hi : i.val < (sparseBlocks (stage.sparseShape split)).length) :
    Realizes cols (sparseBlocks (stage.sparseShape split))[i.val] (description batch data i) := by
  obtain ⟨aligned, wire⟩ := represents.2 data
  rw [unchanged _ _ aligned] at wire
  have paired := prefix_realizes cols _ (stage.sourcesForSparse (stage.sparseShape split) data)
    draws (stage.sparseInput split)
  rw [wire] at paired
  have valid := paired.get hi (by rw [← paired.length_eq]; exact hi)
  simp only [List.get_eq_getElem, List.getElem_take, List.getElem_ofFn] at valid
  exact valid

private theorem last {s : NativeShape} (output : HostOutput s batch.shapes)
    (reports : Reports stage split data draws batch cols (s := s) output)
    (i : Fin batch.shapes.length)
    (hi : ¬i.val < (sparseBlocks (stage.sparseShape split)).length) :
    output.2.2.2.1 i = (batch.members i).outputs data
      (tailPoint (batch.shapes.get i).windowLength output.1) := by
  have auxiliary := auxiliary_host_endpoint stage split data draws batch s output represents
  have live : 0 < stage.levels.nonterminalCount := by
    by_contra! empty
    obtain ⟨aligned, wire⟩ := represents.2 data
    have size := congrArg List.length wire
    rw [List.length_ofFn, List.length_zipWith, ← aligned, min_self, flag_count] at size
    have absent : (stage.sparseShape split).auxiliary = none := by
      simp [IntegerStage.sparseShape, Nat.eq_zero_of_le_zero empty]
    rw [absent, Option.toList_none, List.length_nil, Nat.add_zero] at size
    exact hi (size.symm ▸ i.isLt)
  obtain ⟨j, pending, pos, len, _, _, found, ok⟩ := auxiliary.2 live
  have same : i = j := Fin.ext (by omega)
  subst j
  exact ok.mp (reports.2 pending found)


private theorem terminal (i : Fin batch.shapes.length) :
    TerminalMatchesSummand (description batch data i) := by
  apply sparseMembers_terminalMatch (stage.sparseShape split)
    (configured_routing stage split).1.valid (stage.sparseInput split)
    (stage.sourcesForSparse (stage.sparseShape split) data) draws
  obtain ⟨aligned, wire⟩ := represents.2 data
  rw [unchanged _ _ aligned] at wire
  rw [wire]
  exact List.mem_ofFn.mpr ⟨i, rfl⟩

variable (bundle : OracleBundle)

private theorem one (i : Fin batch.shapes.length) :
    ∃ m : HostedMember bundle (batch.shapes.get i),
      m.expectedFinalClaim = (batch.members i).expectedFinalClaim ∧
      (∀ d x, batch.terminal i x (m.outputs d x) = MvPolynomial.eval x (m.summand d)) ∧
      ∀ {s : NativeShape} (output : HostOutput s batch.shapes) (d : bundle.Data),
        Reports stage split data draws batch cols (s := s) output →
        output.2.2.2.1 i = m.outputs d (tailPoint (batch.shapes.get i).windowLength output.1) := by
  by_cases hi : i.val < (sparseBlocks (stage.sparseShape split)).length
  · obtain ⟨out, ⟨p, degree, eval⟩, ok⟩ :=
      realized stage split data draws batch represents cols i hi
    refine ⟨⟨fun _ => p, fun _ => degree, fun _ => out, (batch.members i).expectedFinalClaim⟩,
      rfl, fun _ x => (eval x).symm, ?_⟩
    intro s output d h
    exact ok output.1 _ (pair stage split data draws batch cols (s := s) output h i hi)
  · let member := batch.members i
    refine ⟨⟨fun _ => member.summand data, fun _ => member.degreeOf_summand_le data,
      fun _ => member.outputs data, member.expectedFinalClaim⟩, rfl,
      fun _ => terminal stage split data draws batch represents i, ?_⟩
    intro s output d h
    exact last stage split data draws batch represents cols (s := s) output h i hi

/-- The mixed host has an interpretation on the actual commitment with unchanged verifier terms. -/
theorem members :
    ∃ ms : HostedMembers bundle batch.shapes,
      (∀ i, (ms i).expectedFinalClaim = (batch.members i).expectedFinalClaim) ∧
      (∀ {s : NativeShape} (native : NativePart bundle s), MemberTermsAgree native ms) ∧
      ∀ {s : NativeShape} (output : HostOutput s batch.shapes) (d : bundle.Data),
        let claims := stage.endpoints (nativeShape := s) split (stage.sparseShape split) draws batch output
        (∀ c ∈ claims.native ++ claims.advice, cols.Holds c) →
        (∀ pending, stage.pendingOpening (nativeShape := s) split batch output =
          some pending → pending.Holds data.2) →
        ∀ i, output.2.2.2.1 i = (ms i).outputs d
          (tailPoint (batch.shapes.get i).windowLength output.1) := by
  choose ms same terms outputs using one stage split data draws batch represents cols bundle
  refine ⟨ms, same, ?_, ?_⟩
  · intro s native i _ d point
    rw [same, (represents.1 i).2]
    exact terms i d _
  · intro s output d claims checked pending i
    exact outputs i (s := s) output d ⟨checked, pending⟩

omit represents in
/-- Only sources without a gather index contribute an advice tensor. -/
theorem unrouted {s : NativeShape} (output : HostOutput s batch.shapes) :
    let claims := stage.endpoints (nativeShape := s) split (stage.sparseShape split) draws batch output
    ∀ c ∈ claims.advice, c.source.router = none := by
  simp only [IntegerStage.endpoints, MEndpoints.append, frontEndpoints, sparseEndpoints,
    MEndpoints.ofList, List.forall_mem_append, List.forall_mem_filter, Option.isNone_iff_eq_none]
  simp

end BinaryJoltQed.Piop.Composition.Configured.PhysicalSparse
