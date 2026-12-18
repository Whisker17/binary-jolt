import BinaryJoltQed.Piop.Integer.Proofs.PreparedCatalogue
import BinaryJoltQed.Piop.Integer.Defs.Placement
import BinaryJoltQed.Piop.Integer.Records.Defs.Committed

/-!
# The integer stage uses the prepared reads

Membership and the normalized endpoints together determine the order in which
the verifier reads the cycle sources of the M argument.

## Main definitions

The stage builds `IntegerStage.endpoints` in `Defs/Endpoints.lean`. The read plan is
`preparedComposition` in `Records/Defs/Prepared.lean`.

## Main results

* `IntegerStage.prepared_sources` proves equality of the two source lists before
  the verifier compares them.
* `IntegerStage.prepared_order` supplies the gather indices on the committed bridge.
-/

namespace BinaryJoltQed.Piop.Integer

open Interactive Hosted Records Bridge Verifier.Transcript
open private source_mem from BinaryJoltQed.Piop.Integer.Proofs.Endpoints

namespace Endpoints

open private exclusive wirePrefix from BinaryJoltQed.Piop.Integer.Proofs.Endpoint.Batch

/-- The destination is registered once for each sign-extended class. -/
private theorem sign_sources (shape : SparseShape) (draws : Fin shape.drawCount → F128)
    (source : SourceId) :
    source ∈ (signEndpoints shape draws).filterMap routed ↔
      ∃ b ∈ shape.blocks, source ∈ plannedSign b.opcode := by
  rw [signEndpoints, List.filterMap_filterMap, List.mem_filterMap]
  have indexed : (∃ b ∈ shape.blocks, source ∈ plannedSign b.opcode) ↔
      ∃ entry ∈ shape.blocks.zipIdx, source ∈ plannedSign entry.1.opcode := by
    conv => lhs; rw [← List.zipIdx_map_fst 0 shape.blocks]
    simp only [List.mem_map]
    grind
  rw [indexed]
  apply exists_congr
  rintro ⟨block, index⟩
  cases hs : block.opcode.integerClass.signExtension <;>
    simp [hs, plannedSign, routed, MSource.router, RecordSource.router, CycleSource.sourceId, eq_comm]

/-- The complement changes weights but keeps the key on the same word. -/
private theorem key_source (block : Block) (record : Fin block.logCapacity → F128)
    (point : Fin wordBits → F128) (key : ComparisonKey) (value : F128) :
    routed (keyEndpoint block record point key value) = plannedKey key := by
  rcases key with field | ⟨field, sign⟩ <;> cases field <;> rfl

/-- Each sparse block registers its planned reads in report order. The block must
have a comparison or decoder because only those blocks have reports. -/
private theorem member_sources {rounds : ℕ} (point : Fin rounds → F128)
    (block : Block) (values : List F128)
    (active : (SparseShape.hasComparison block.opcode || SparseShape.hasDecoder block.opcode)) :
    let pair := memberEndpoints point block values
    (pair.1 ++ pair.2).filterMap routed = plannedSparse block.opcode := by
  by_cases comparison : SparseShape.hasComparison block.opcode
  · have decoder := exclusive _ comparison
    cases target : (comparisonOf block.opcode).target <;>
      simp only [memberEndpoints, plannedSparse, decoder, comparison, target, plannedComparison,
        Bool.false_eq_true, ↓reduceIte, List.append_nil, List.filterMap_append,
        List.filterMap_cons, List.filterMap_nil, key_source, List.ofFn_succ] <;>
      simp [routed, liveEndpoint, MSource.router, RecordSource.router, CycleSource.sourceId]
    all_goals
      cases plannedKey (comparisonOf block.opcode).left <;>
        cases plannedKey (comparisonOf block.opcode).right <;> rfl
  · have decoder : SparseShape.hasDecoder block.opcode := by simpa [comparison] using active
    simp only [memberEndpoints, plannedSparse, decoder, comparison, ↓reduceIte]
    rfl

/-- The host can append an auxiliary report, but the prefix contains one report
per sparse block. Every report leaves the planned sources of that block. -/
private theorem reports {rounds : ℕ} (point : Fin rounds → F128) (shape : SparseShape)
    (values : List (List F128)) (enough : (sparseBlocks shape).length ≤ values.length)
    (source : SourceId) :
    let pairs := List.zipWith (memberEndpoints point) (sparseBlocks shape) values
    source ∈ (pairs.flatMap Prod.fst ++ pairs.flatMap Prod.snd).filterMap routed ↔
      ∃ b ∈ shape.blocks, source ∈ plannedSparse b.opcode := by
  intro pairs
  have pair_mem : source ∈ (pairs.flatMap Prod.fst ++ pairs.flatMap Prod.snd).filterMap routed ↔
      ∃ pair ∈ pairs, source ∈ (pair.1 ++ pair.2).filterMap routed := by
    simp only [List.mem_filterMap, List.mem_append, List.mem_flatMap]
    grind
  rw [pair_mem]
  constructor
  · rintro ⟨pair, mem, h⟩
    obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp mem
    have bound : i < (sparseBlocks shape).length ∧ i < values.length := by
      simpa [pairs] using hi
    obtain ⟨hb, active⟩ := List.mem_filter.mp
      (List.getElem_mem (l := sparseBlocks shape) (n := i) bound.1)
    unfold pairs at h
    rw [List.getElem_zipWith, member_sources point _ _ active] at h
    exact ⟨_, hb, h⟩
  · rintro ⟨b, hb, hs⟩
    have active : (SparseShape.hasComparison b.opcode || SparseShape.hasDecoder b.opcode) := by
      by_contra h
      simp only [Bool.or_eq_true, not_or] at h
      simp [plannedSparse, h.1, h.2] at hs
    have mem : b ∈ sparseBlocks shape := List.mem_filter.mpr ⟨hb, active⟩
    obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp mem
    have bound : i < pairs.length := by simp [pairs, hi, hi.trans_le enough]
    refine ⟨pairs[i], List.getElem_mem _, ?_⟩
    unfold pairs
    rw [List.getElem_zipWith, member_sources point _ _ active]
    exact hs

/-- The sparse batch registers the direct sign checks and the hosted members.
The batch contains a report for every sparse member of a reserved class.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::draw` -/
private theorem sparse_sources (stage : IntegerStage) (data : stage.extended.Data)
    (shape : SparseShape) (input : PrologueInput shape) (draws : Fin shape.drawCount → F128)
    (batch : SparseBatch stage.extended) (nativeShape : NativeShape)
    (output : HostOutput nativeShape batch.shapes)
    (blocks : shape.blocks = stage.plan.layout.classBlocks)
    (represents : batch.Represents shape input (stage.sourcesForSparse shape) draws)
    (source : SourceId) :
    source ∈ (sparseEndpoints (nativeShape := nativeShape) shape draws batch output).native.filterMap
      routed ↔ (∃ b ∈ shape.blocks, source ∈ plannedSign b.opcode) ∨
      ∃ b ∈ shape.blocks, source ∈ plannedSparse b.opcode := by
  have reads := readsBlocks shape stage data blocks
  have paired := wirePrefix output.1 stage.plan _ shape (stage.sourcesForSparse shape data)
    draws reads input
  dsimp only at paired
  rw [(represents.2 data).2] at paired
  have size := paired.length_eq
  rw [List.length_take, List.length_ofFn] at size
  have enough : (sparseBlocks shape).length ≤ batch.shapes.length := by omega
  rw [sparseEndpoints, routed_native, List.append_assoc, List.filterMap_append, List.mem_append,
    sign_sources]
  exact or_congr Iff.rfl (reports _ _ _ (by simpa using enough) _)

/-- Source codes give the same order on the cycle router and the bridge. -/
private theorem sources_sorted (claims : MEndpoints) :
    (claims.sources.map CycleSource.sourceId).Pairwise (fun a b => a.code < b.code) := by
  have code (source : CycleSource) : source.sourceId.code = source.code := by
    cases source <;> rfl
  rw [List.pairwise_map]
  simp only [code]
  apply List.Pairwise.filter
  decide

/-- The router gathers every native source and both membership sources. -/
private theorem sources_mem (claims : MEndpoints) (source : SourceId) :
    source ∈ claims.sources.map CycleSource.sourceId ↔
      source = .advice ∨ source = .imm ∨ source ∈ claims.native.filterMap routed := by
  rw [List.mem_map, List.mem_filterMap]
  constructor
  · rintro ⟨s, mem, rfl⟩
    rcases (source_mem claims s).mp mem with rfl | rfl | ⟨i, eq⟩
    · exact .inl rfl
    · exact .inr (.inl rfl)
    · exact .inr (.inr ⟨_, claims.native.get_mem i, by rw [routed, eq]; rfl⟩)
  · rintro (rfl | rfl | ⟨e, mem, eq⟩)
    · exact ⟨.advice, (source_mem _ _).mpr (.inl rfl), rfl⟩
    · exact ⟨.immediate, (source_mem _ _).mpr (.inr (.inl rfl)), rfl⟩
    · obtain ⟨s, h, rfl⟩ := Option.map_eq_some_iff.mp eq
      obtain ⟨i, rfl⟩ := List.mem_iff_get.mp mem
      exact ⟨s, (source_mem _ _).mpr (.inr (.inr ⟨i, h⟩)), rfl⟩

end Endpoints

namespace IntegerStage

variable (stage : IntegerStage) (data : stage.extended.Data) (split : stage.Split)
    (shape : SparseShape) (input : PrologueInput shape) (draws : Fin shape.drawCount → F128)
    (batch : SparseBatch stage.extended) (nativeShape : NativeShape)
    (output : HostOutput nativeShape batch.shapes)
    (blocks : shape.blocks = stage.plan.layout.classBlocks)
    (represents : batch.Represents shape input (stage.sourcesForSparse shape) draws)

include data blocks represents

-- CHECK: crates/binary-jolt-verifier/src/bitz/prepared.rs::PreparedInteger::with_arithmetic
-- adds membership to the planned leaves and sparse sources. `front_sources` and
-- `sparse_sources` identify both lists for every split and report.
/-- The generated list of gathers agrees with the prepared list, in order, on
every output of a batch implementing the admitted sparse geometry.
`crates/binary-jolt-verifier/src/bitz/prepared.rs::PreparedInteger::with_arithmetic` -/
theorem prepared_sources :
    let claims := stage.endpoints (nativeShape := nativeShape) split shape draws batch output
    claims.sources.map CycleSource.sourceId = preparedComposition stage.plan.layout.capacities := by
  intro claims
  apply prepared_eq _ _ stage.plan.admitted.reserved (Endpoints.sources_sorted claims)
  intro source
  rw [Endpoints.sources_mem, Prepared.planned_membership stage.plan.admitted]
  dsimp only [claims, endpoints, MEndpoints.append]
  rw [List.filterMap_append, List.mem_append, Endpoints.front_sources,
    Endpoints.sparse_sources stage data shape input draws batch nativeShape output blocks represents,
    blocks]

-- CHECK: crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer
-- reuses the pinned plan. `prepared_sources` proves the comparison, and
-- `honestPlacement_packedBridge` supplies the matching context on the honest witness.
/-- The verifier can register the stage's claims on the prepared commitment without
assuming agreement of the source lists.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer` -/
theorem prepared_order (packing : stage.plan.Packing) {bundle : OracleBundle}
    (program : BridgeProgram packing.placement bundle) (view : BridgeView bundle)
    (matchesProgram : program.Matches view) (increment : Bool) :
    let claims := stage.endpoints (nativeShape := nativeShape) split shape draws batch output
    ∃ plan : CyclePlan view, List.ofFn plan.source = claims.sources ∧
      plan.hasIncrement = increment ∧ Nonempty (EndpointOrder plan claims) := by
  apply (endpoint_order_exists stage split shape draws batch nativeShape output view increment).mp
  have capacities : packing.placement.capacity = stage.plan.layout.capacities :=
    stage.plan.reservation
  rw [matchesProgram.2.2.1, program.planned, capacities]
  exact stage.prepared_sources data split shape input draws batch nativeShape output blocks represents

end IntegerStage

end BinaryJoltQed.Piop.Integer
