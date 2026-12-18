import BinaryJoltQed.Piop.Composition.Defs.Registration
import BinaryJoltQed.Piop.Composition.Proofs.SparseWindows

/-!
# Counts of the registered claims

The values in a split and the reports of the outer batch change the weights
and claimed values. Erasing those fields recovers the two lists of sources.

## Main definitions

`leafKinds` and `sparseKinds` give the sources of the original and sparse claims.

## Main results

* `LivePlan.endpoint_counts` identifies the two vector sizes for every outer report.
-/

namespace BinaryJoltQed.Piop.Composition

open Interactive Integer Integer.Records Hosted Verifier.Transcript

-- CHECK: crates/binary-jolt-verifier/src/bitz/leaves.rs::BoundLeaves::normalize_endpoints
/-- The original split keeps exactly the word and flag sources of the catalogue. -/
private theorem leaf_kinds (stage : IntegerStage)
    (weight : Fin (2 ^ stage.plan.system.logBits) → F128)
    (values : Fin stage.sources.pieceCount → F128) :
    ∃ leaves, frontEndpoints stage weight values = MEndpoints.ofList leaves ∧
      leaves.map MEndpoint.source = leafKinds stage.plan.layout := by
  unfold frontEndpoints
  refine ⟨_, rfl, ?_⟩
  rw [List.map_filterMap, leafKinds, ← stage.catalogue.order, List.ofFn_eq_map, List.filterMap_map]
  apply List.filterMap_congr
  intro piece _
  dsimp only [Function.comp_apply]
  cases (stage.catalogue.entry piece).2 <;> rfl

-- CHECK: crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs::sign_extension
/-- The record and bit points of a sign check change only its weights. -/
private theorem sign_kinds (shape : SparseShape) (draws : Fin shape.drawCount → F128) :
    (signEndpoints shape draws).map MEndpoint.source =
      (signEndpoints shape 0).map MEndpoint.source := by
  rw [signEndpoints, signEndpoints, List.map_filterMap, List.map_filterMap]
  apply List.filterMap_congr
  intro entry _
  cases sign : entry.1.opcode.integerClass.signExtension <;> simp [sign]

-- CHECK: crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs::key
/-- Changing a key's point or value keeps the same word, even for a complement. -/
private theorem key_kind (block : Block) (record : Fin block.logCapacity → F128)
    (point : Fin Bridge.wordBits → F128) (key : ComparisonKey) (value : F128) :
    (keyEndpoint block record point key value).source =
      (keyEndpoint block 0 0 key 0).source := by
  cases key <;> rfl

-- CHECK: crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs::register
/-- The two position digits and the optional sign are determined by the opcode.
This comparison applies to any report, regardless of the length of the host point. -/
private theorem member_kinds {rounds : ℕ} (point : Fin rounds → F128) (block : Block)
    (values : List F128) :
    let claims := memberEndpoints point block values
    (claims.1.map MEndpoint.source, claims.2.map MEndpoint.source) = memberKinds block := by
  dsimp only [memberKinds, memberEndpoints]
  by_cases signed : (comparisonOf block.opcode).target = .signedDivisor <;>
    split_ifs <;> simp only [List.map_append, List.map_cons, List.map_nil, key_kind,
    List.map_ofFn, Function.comp_def, liveEndpoint]

-- CHECK: crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::register
/-- Every active block gets a report. The auxiliary member can add one more. -/
private theorem enough_reports (shape : SparseShape) :
    (sparseBlocks shape).length ≤ (sparseWindows shape).length := by
  rw [sparseWindows, List.length_append]
  apply Nat.le_add_right_of_le
  unfold sparseBlocks
  induction shape.blocks with
  | nil => simp
  | cons block blocks previous =>
    rw [List.flatMap_cons, List.length_append, List.filter_cons]
    have count : (blockWindows block).length =
        (SparseShape.hasComparison block.opcode).toNat + (SparseShape.hasDecoder block.opcode).toNat := by
      dsimp only [blockWindows]
      split_ifs <;> simp_all
    rw [count]
    cases comparison : SparseShape.hasComparison block.opcode <;>
      cases decoder : SparseShape.hasDecoder block.opcode <;>
        simp only [Bool.or_false, Bool.or_true, Bool.false_eq_true, ↓reduceIte, List.length_cons,
          Bool.toNat_true, Bool.toNat_false] <;> omega

-- CHECK: crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::register
/-- Pairing the blocks with their reports leaves the source list unchanged.
The optional final auxiliary report has no block and contributes no source. -/
private theorem report_kinds {rounds : ℕ} (point : Fin rounds → F128) (shape : SparseShape)
    (values : List (List F128)) (enough : (sparseBlocks shape).length ≤ values.length) :
    (List.zipWith (memberEndpoints point) (sparseBlocks shape) values).map
      (fun claims => (claims.1.map MEndpoint.source, claims.2.map MEndpoint.source)) =
        (sparseBlocks shape).map memberKinds := by
  apply List.ext_getElem
  · simp [min_eq_left enough]
  · intros
    rw [List.getElem_map, List.getElem_zipWith, List.getElem_map]
    exact member_kinds _ _ _

-- CHECK: crates/binary-jolt-verifier/src/bitz/leaves.rs::NormalizedLeaves::append_sparse
/-- The sign claims precede the other member reports and the position claims
come last. This order preserves both the native and advice counts. -/
private theorem sparse_kinds {rounds : ℕ} (point : Fin rounds → F128) (shape : SparseShape)
    (draws : Fin shape.drawCount → F128) (values : List (List F128))
    (enough : (sparseBlocks shape).length ≤ values.length) :
    let members := List.zipWith (memberEndpoints point) (sparseBlocks shape) values
    (signEndpoints shape draws ++ members.flatMap Prod.fst ++ members.flatMap Prod.snd).map
      MEndpoint.source = sparseKinds shape := by
  dsimp only [sparseKinds]
  rw [← report_kinds point shape values enough]
  simp only [List.map_append, List.map_flatMap, List.flatMap_map, sign_kinds shape draws]

-- CHECK: crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register
/-- Filtering the two successive groups of endpoints counts each claim once.
The membership claims are added separately by the coverage protocol. -/
private theorem endpoint_sizes (front sparse : List MEndpoint) (kinds : List MSource)
    (same : front.map MEndpoint.source ++ sparse.map MEndpoint.source = kinds) :
    let claims := (MEndpoints.ofList front).append (MEndpoints.ofList sparse)
    claims.native.length = (kinds.filter fun source => source.router.isSome).length ∧
    claims.advice.length = (kinds.filter fun source => source.router.isNone).length := by
  subst kinds
  simp only [MEndpoints.append, MEndpoints.ofList, List.filter_append, List.filter_map,
    List.length_append, List.length_map, Function.comp_def, and_self]

-- CHECK: crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer
/-- Every split and outer report gives the native and advice counts computed
from the header. No assumption about the reported values is needed. -/
theorem LivePlan.endpoint_counts {shape : Spec.Shape} {inst : Spec.Instance shape}
    (live : LivePlan inst) (split : live.front.stage.Split)
    (prologue : SparseOutput Unit (live.front.stage.sparseShape split).drawCount)
    {nativeShape : NativeShape}
    (result : HostOutput nativeShape (live.members split prologue).shapes) :
    let stage := live.front.stage
    let endpoints := stage.endpoints (nativeShape := nativeShape) split (stage.sparseShape split)
      (stage.prologueOutput split prologue).2 (live.members split prologue) result
    let windows := recordWindows shape live.integer live.sparse
    endpoints.native.length = windows.endpoints ∧ endpoints.advice.length = windows.advice := by
  intro stage endpoints windows
  let reports := List.ofFn fun index => List.ofFn (result.2.2.2.1 index)
  have enough : (sparseBlocks (stage.sparseShape split)).length ≤ reports.length := by
    unfold reports
    rw [List.length_ofFn, live.member_windows, live.split_shape]
    exact enough_reports _
  obtain ⟨leaves, front, listed⟩ := leaf_kinds stage (stage.originalWeight split) split.values.1
  have members := sparse_kinds result.1 (stage.sparseShape split)
    (stage.prologueOutput split prologue).2 reports enough
  have same := congrArg₂ List.append listed
    (members.trans (congrArg sparseKinds (live.split_shape split)))
  unfold endpoints IntegerStage.endpoints
  rw [front]
  exact endpoint_sizes _ _ _ same

end BinaryJoltQed.Piop.Composition
