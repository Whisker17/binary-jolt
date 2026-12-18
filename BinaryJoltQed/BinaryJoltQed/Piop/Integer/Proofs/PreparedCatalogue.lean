import BinaryJoltQed.Piop.Integer.Proofs.Endpoints
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.Arithmetic.Catalogue
import BinaryJoltQed.Piop.Integer.Records.Proofs.Prepared.Leaves

/-!
# The configured front and the prepared leaf catalogue

The configured front scans the reads of each logical column. The sparse front groups
the same reads by physical source, including both reads of a complemented bit.

## Main definitions

* `routed` gives the cycle source of an endpoint, if it needs a cycle read.

## Main results

* `catalogue_sources` identifies the sources of both physical traversals.
* `front_sources` shows that normalization preserves every native source.
-/

namespace BinaryJoltQed.Piop.Integer.Endpoints

open Interactive Hosted Records Bridge Verifier.Transcript

/-- Each physical entry routes the same cycle read as the corresponding configured source.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::BoundLeaves::normalize_endpoints` -/
private theorem physical_router (field : RecordSource) :
    plannedLeaf (physicalSource field) = field.router.map CycleSource.sourceId := by
  rcases field with (_ | _ | _ | _) | (_ | _ | _) | _ | _ <;> rfl

/-- The first span of every reserved opcode determines its original sources, even
when the live prefix is empty.
`crates/binary-jolt-verifier/src/bitz/leaves/compile/sizes.rs::original_sizes`,
`crates/binary-jolt-verifier/src/bitz/prepared.rs::PinnedArithmetic::from_layout` -/
theorem catalogue_sources (stage : IntegerStage) (source : SourceId) :
    (∃ i, (stage.catalogue.entry i).2.router.map CycleSource.sourceId = some source) ↔
      ∃ b ∈ stage.plan.layout.blocks, source ∈ plannedLeaves b.opcode := by
  rw [← Prepared.original_sources stage.plan.admitted, catalogue_order, ← stage.catalogue.order]
  constructor
  · rintro ⟨i, hi⟩
    exact ⟨physicalEntry (stage.catalogue.entry i),
      List.mem_map_of_mem (List.mem_ofFn.mpr ⟨i, rfl⟩), (physical_router _).trans hi⟩
  · rintro ⟨entry, member, h⟩
    obtain ⟨pair, mem, rfl⟩ := List.mem_map.mp member
    obtain ⟨i, rfl⟩ := List.mem_ofFn.mp mem
    exact ⟨i, (physical_router _).symm.trans h⟩

/-- The projection forgets the endpoint's weights and reported value. -/
def routed (claim : MEndpoint) : Option SourceId :=
  claim.source.router.map CycleSource.sourceId

/-- Discarding the advice endpoints leaves all cycle reads in order. -/
theorem routed_native (claims : List MEndpoint) :
    (MEndpoints.ofList claims).native.filterMap routed = claims.filterMap routed := by
  induction claims with
  | nil => rfl
  | cons claim claims ih =>
    change (claims.filter _).filterMap routed = _ at ih
    cases h : claim.source.router <;>
      simp only [MEndpoints.ofList, List.filter_cons, h, Option.isSome_some, Option.isSome_none,
        Bool.false_eq_true, ↓reduceIte, List.filterMap_cons, ih]
    simp [routed, h]

-- CHECK: crates/binary-jolt-verifier/src/bitz/leaves.rs::BoundLeaves::normalize_endpoints
-- retains native sources even on zero reports. `catalogue_sources` identifies their indices.
/-- The front's registered native sources are independent of the split and challenges. -/
theorem front_sources (stage : IntegerStage) (weight : Fin (2 ^ stage.plan.system.logBits) → F128)
    (values : Fin stage.sources.pieceCount → F128) (source : SourceId) :
    source ∈ (frontEndpoints stage weight values).native.filterMap routed ↔
      ∃ b ∈ stage.plan.layout.blocks, source ∈ plannedLeaves b.opcode := by
  rw [← catalogue_sources, frontEndpoints, routed_native, List.filterMap_filterMap]
  simp only [List.mem_filterMap, List.mem_finRange, true_and]
  apply exists_congr
  intro piece
  cases h : (stage.catalogue.entry piece).2 <;> rfl

end BinaryJoltQed.Piop.Integer.Endpoints
