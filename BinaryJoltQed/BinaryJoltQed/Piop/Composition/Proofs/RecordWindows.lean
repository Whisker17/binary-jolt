import BinaryJoltQed.Piop.Composition.Proofs.EndpointCounts
import BinaryJoltQed.Piop.Composition.Proofs.Registration

/-!
# The prepared and registered windows coincide

The header fixes the height of the reserved ranks and the widths of their
cycle pointers. Each distinct source contributes its own list of reads.

## Main definitions

`recordWindows` computes the sizes before the outer batch.

## Main results

* `LivePlan.record_windows` recovers the same sizes from the registered reports.
-/

namespace BinaryJoltQed.Piop.Composition

open Interactive Integer Integer.Records Integer.Bridge Hosted Verifier.Transcript

variable {shape : Spec.Shape} {inst : Spec.Instance shape} {bundle : OracleBundle}

-- CHECK: crates/binary-jolt-verifier/src/bitz/bridge/reads.rs::SourceId::reads
/-- The router and the prepared bridge use the same columns for each source. -/
private theorem source_reads (source : CycleSource) :
    source.reads = source.sourceId.reads := by
  cases source <;> rfl

-- CHECK: crates/binary-jolt-verifier/src/bitz/bridge/reads.rs::ReadPlan::new
/-- The gather reads the concatenation in source order. Equal columns at different
positions are counted separately. -/
private theorem plan_reads {view : BridgeView bundle} (plan : CyclePlan view) :
    plan.reads = ((List.ofFn plan.source).map CycleSource.sourceId).flatMap SourceId.reads := by
  rw [CyclePlan.reads, List.ofFn_eq_map, List.flatMap_map, List.flatMap_map]
  exact List.flatMap_congr fun index _ => source_reads (plan.source index)

namespace LivePlan

variable (live : LivePlan inst)

-- CHECK: crates/binary-jolt-arith/src/integer/advice.rs::AdviceLayout::ranks
/-- Rounding the reservation up to a power of two preserves its record exponent.
`crates/binary-jolt-arith/src/integer/advice.rs::AdviceLayout::ranks` -/
theorem height_eq :
    Nat.clog 2 live.front.packing.placement.ranks = Nat.clog 2 live.integer.ranks := by
  let placed := live.front.packing.placement
  have total := census_sum placed (capacities := shape.placement.integerCapacity) rfl
  obtain ⟨interleave, chunks, padded, _, selected⟩ :=
    selected_parameters (Spec.shapeLayout inst).1
      (Spec.capacityReserved inst (recovered_reserved inst _ live.admitted_plan))
  have integer := Option.some.inj (live.placed.symm.trans selected)
  change Nat.clog 2 placed.ranks = _
  rw [Records.RecordPlacement.ranks, total, integer]
  simp only [reservedLayout, Spec.adviceLayout]
  split_ifs <;> simp only [Nat.clog_pow 2 _ (by decide)]

-- CHECK: crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register
/-- Registration updates the values of the claims. The prepared read order,
coverage size, pointer widths and advice count fit every such update.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
theorem record_windows {read : bundle.Data → Witness shape} {view : BridgeView bundle}
    (matched : live.Matches read view) (split : live.front.stage.Split)
    (prologue : SparseOutput Unit (live.front.stage.sparseShape split).drawCount)
    (result : HostOutput (outerShape view.logT) (live.members split prologue).shapes) :
    let stage := live.front.stage
    let endpoints := stage.endpoints (nativeShape := outerShape view.logT) split
      (stage.sparseShape split) (stage.prologueOutput split prologue).2
      (live.members split prologue) result
    ∀ plan : CyclePlan view, List.ofFn plan.source = endpoints.sources →
      ∀ order : EndpointOrder plan endpoints,
        registeredWindows order.registeredView plan.reads endpoints =
          recordWindows shape live.integer live.sparse := by
  intro stage endpoints plan same order
  have represents := (sparseBatch_exists stage.extended (stage.sparseShape split)
    (stage.sparseInput split) (stage.sourcesForSparse (stage.sparseShape split))
    (stage.prologueOutput split prologue).2 (configured_routing stage split).1.valid).choose_spec
  have sources : endpoints.sources.map CycleSource.sourceId =
      preparedComposition live.sparse.layout.capacities :=
    stage.prepared_sources ⟨fun _ _ _ => false, fun _ => false⟩ split _ _ _ _
      (outerShape view.logT) result rfl represents
  have reads := plan_reads plan
  rw [same, sources] at reads
  have count := congrArg List.length (same ▸ sources :
    (List.ofFn plan.source).map CycleSource.sourceId = preparedComposition live.sparse.layout.capacities)
  rw [List.length_map, List.length_ofFn] at count
  have height := view.registration.placement.height
  rw [matched.commitment.ranks, live.height_eq] at height
  obtain ⟨native, advice⟩ := live.endpoint_counts split prologue
    (nativeShape := outerShape view.logT) result
  unfold registeredWindows recordWindows
  rw [RecordWindows.mk.injEq]
  exact ⟨height, count, congrArg List.length reads, native, advice, matched.digits⟩

end LivePlan

end BinaryJoltQed.Piop.Composition
