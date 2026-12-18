import BinaryJoltQed.Piop.Composition.Configured.Defs.Arithmetic

/-!
# Record counts, endpoint order and the auxiliary claim of a configured plan

Each lemma restates a `Composition.LivePlan` lemma for the configured plan.
None of the mask-3 proofs uses the mask.

## Main results

* `LivePlan.reserved_count` and `LivePlan.allocated` show that the plan reserves at least one rank.
* `LivePlan.geometry_eq` identifies the two descriptions of port occupancy.
* `LivePlan.order_exists` gives the source indices of the outer reports.
* `LivePlan.auxiliary_present` gives the pending auxiliary claim of a multilevel plan.
-/

namespace BinaryJoltQed.Piop.Composition.Configured

open Interactive Integer Integer.Bridge Reduce.Ports Hosted Verifier.Transcript

variable {shape : Spec.Shape} {inst : Spec.Instance shape} {bundle : OracleBundle}

namespace LivePlan

variable (live : LivePlan inst)

/-- A selected arithmetic plan needs positive capacity even when every live count is zero.
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_selected` -/
theorem reserved_count :
    0 < (Records.MOpcode.all.map live.front.packing.placement.capacity).sum := by
  let placed := live.front.packing.placement
  change 0 < (Records.MOpcode.all.map placed.capacity).sum
  rw [Records.census_sum placed (capacities := shape.placement.integerCapacity) rfl]
  exact Nat.pos_of_ne_zero (Spec.capacityReserved inst (Records.recovered_reserved inst _ live.admitted_plan))

/-- Both padded and unpadded layouts allocate at least one rank for a nonempty reservation.
`crates/binary-jolt-arith/src/integer/advice.rs::AdviceLayout::ranks` -/
theorem allocated : 0 < live.front.packing.placement.ranks := by
  rw [Records.RecordPlacement.ranks]
  split
  · exact Nat.two_pow_pos _
  · exact live.reserved_count

-- CHECK: crates/binary-jolt-verifier/src/hosting.rs::Hosting::with_port_schedule
/-- The bridge and the port schedule use the same two occupancy bits. -/
theorem geometry_eq {read : bundle.Data → Witness shape} {view : BridgeView bundle}
    (matched : live.Matches read view) :
    portGeometry inst view.straddleLoad view.straddleStore =
      PortGeometry.ofAdmitted inst.admitted := by
  unfold portGeometry
  rw [matched.load, matched.store]
  generalize PortGeometry.ofAdmitted inst.admitted = geometry
  cases geometry
  dsimp only
  congr 1
  funext family
  cases family <;> rfl

/-- The selected sparse batch represents the prologue for every split and draw. -/
private theorem members_represent (split : live.front.stage.Split)
    (prologue : Records.SparseOutput Unit (live.front.stage.sparseShape split).drawCount) :
    let stage := live.front.stage
    (live.members split prologue).Represents (stage.sparseShape split) (stage.sparseInput split)
      (stage.sourcesForSparse (stage.sparseShape split)) (stage.prologueOutput split prologue).2 := by
  intro stage
  exact (sparseBatch_exists stage.extended (stage.sparseShape split) (stage.sparseInput split)
    (stage.sourcesForSparse (stage.sparseShape split)) (stage.prologueOutput split prologue).2
    (configured_routing stage split).1.valid).choose_spec

-- CHECK: crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::SourceComposition::of
/-- Registration uses exactly the primitive endpoints obtained from this split, the
sparse challenges and the reports at the joint outer point.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
theorem order_exists {read : bundle.Data → Witness shape} {view : BridgeView bundle}
    (matched : live.Matches read view) (split : live.front.stage.Split)
    (prologue : Records.SparseOutput Unit (live.front.stage.sparseShape split).drawCount)
    (result : HostOutput (outerShape view.logT) (live.members split prologue).shapes) :
    let stage := live.front.stage
    let endpoints := stage.endpoints (nativeShape := outerShape view.logT) split
      (stage.sparseShape split) (stage.prologueOutput split prologue).2
      (live.members split prologue) result
    ∃ plan : CyclePlan view, List.ofFn plan.source = endpoints.sources ∧
      plan.hasIncrement = view.straddleLoad ∧ Nonempty (EndpointOrder plan endpoints) := by
  intro stage endpoints
  let draws := (stage.prologueOutput split prologue).2
  have counts : live.front.packing.placement.capacity = stage.plan.layout.capacities :=
    stage.plan.reservation
  apply (endpoint_order_exists stage split (stage.sparseShape split) draws
    (live.members split prologue) (outerShape view.logT) result view view.straddleLoad).mp
  rw [matched.sources, counts]
  exact stage.prepared_sources (⟨fun _ _ _ => false, fun _ => false⟩ : stage.extended.Data)
    split _ _ draws _ (outerShape view.logT) result rfl (live.members_represent split prologue)

-- CHECK: crates/binary-jolt-verifier/src/bitz/auxiliary/reduce.rs::AuxCommitted::into_pending
/-- The multilevel batch reports all 128 partials at the tail point of the auxiliary
window. Its host cannot omit the auxiliary member. -/
theorem auxiliary_present (multiple : live.front.levels.nonterminalCount ≠ 0)
    (split : live.front.stage.Split)
    (prologue : Records.SparseOutput Unit (live.front.stage.sparseShape split).drawCount)
    {nativeShape : NativeShape}
    (result : HostOutput nativeShape (live.members split prologue).shapes) :
    ∃ pending, live.front.stage.pendingOpening (nativeShape := nativeShape) split
      (live.members split prologue) result = some pending := by
  let stage := live.front.stage
  let draws := (stage.prologueOutput split prologue).2
  have endpoint := auxiliary_host_endpoint stage split ⟨fun _ _ _ => false, fun _ => false⟩
    draws (live.members split prologue) nativeShape result (live.members_represent split prologue)
  exact Option.isSome_iff_exists.mp (Option.isSome_iff_ne_none.mpr (endpoint.1.not.mpr multiple))

end LivePlan

end BinaryJoltQed.Piop.Composition.Configured
