import BinaryJoltQed.Piop.Integer.EndpointStatements
import BinaryJoltQed.Piop.Integer.Proofs.Endpoint.Batch
import BinaryJoltQed.Piop.Integer.Proofs.Endpoint.Ranks

/-!
# Proofs for the registered M claims

## Main definitions

The propositions are in `Piop/Integer/EndpointStatements.lean`.

## Main results

* `registered_endpoints_exact` checks every sparse output and sign claim.
* `endpoint_order_exists` supplies the ordered source indices.
* `coverage_input_of_endpoints` identifies the claims that enter coverage registration.
-/

namespace BinaryJoltQed.Piop.Integer

open Interactive Hosted Records Bridge Verifier.Transcript

/-- The router codes distinguish even the two encodings of each position digit. -/
private theorem code_injective : Function.Injective CycleSource.code := by
  intro a b
  cases a <;> cases b <;> simp [CycleSource.code] <;> intros <;> omega

/-- Filtering the source catalogue keeps exactly the two membership and all native sources. -/
private theorem source_mem (claims : MEndpoints) (source : CycleSource) :
    source ∈ claims.sources ↔ source = .advice ∨ source = .immediate ∨
      ∃ i, (claims.native.get i).source.router = some source := by
  unfold MEndpoints.sources
  rw [List.mem_filter, and_iff_right, List.any_eq_true]
  · simp only [beq_iff_eq, code_injective.eq_iff, exists_eq_right, List.mem_append,
      List.mem_cons, List.not_mem_nil, or_false, List.mem_filterMap]
    simp only [List.mem_iff_get]
    constructor
    · rintro (h | ⟨claim, ⟨i, rfl⟩, h⟩)
      · exact h.elim Or.inl (Or.inr ∘ Or.inl)
      · exact .inr (.inr ⟨i, h⟩)
    · rintro (h | h | ⟨i, h⟩)
      · exact .inl (.inl h)
      · exact .inl (.inr h)
      · exact .inr ⟨_, ⟨i, rfl⟩, h⟩
  · cases source <;> simp
    all_goals rename_i chunk; fin_cases chunk <;> simp

/-- Each routed claim has a unique index since the plan is in strictly increasing order. -/
private theorem order_of_sources {bundle : OracleBundle} {view : BridgeView bundle}
    (plan : CyclePlan view) (claims : MEndpoints) (listed : List.ofFn plan.source = claims.sources)
    (routed : ∀ claim ∈ claims.native, claim.source.router.isSome) :
    Nonempty (EndpointOrder plan claims) := by
  have used (source : CycleSource) := (List.mem_ofFn (f := plan.source) (a := source)).symm.trans
    ((show source ∈ List.ofFn plan.source ↔ source ∈ claims.sources by rw [listed]).trans
      (source_mem claims source))
  have injective : Function.Injective plan.source :=
    fun _ _ h => plan.ordered.injective (congrArg CycleSource.code h)
  have locate (i : Fin claims.native.length) :
      ∃ j, (claims.native.get i).source.router = some (plan.source j) := by
    obtain ⟨s, hs⟩ := Option.isSome_iff_exists.mp (routed _ (claims.native.get_mem i))
    obtain ⟨j, rfl⟩ := (used s).mpr (.inr (.inr ⟨i, hs⟩))
    exact ⟨j, hs⟩
  choose index source using locate
  obtain ⟨advice, ha⟩ := (used .advice).mpr (.inl rfl)
  obtain ⟨imm, hi⟩ := (used .immediate).mpr (.inr (.inl rfl))
  refine ⟨⟨index, source, advice, imm, ha, hi, ?_, ?_⟩⟩
  · intro h
    rw [h, hi] at ha
    contradiction
  · intro j
    rcases (used _).mp ⟨j, rfl⟩ with h | h | ⟨i, h⟩
    · exact .inr (.inl (injective (h.trans ha.symm)))
    · exact .inr (.inr (injective (h.trans hi.symm)))
    · exact .inl ⟨i, injective (Option.some.inj ((source i).symm.trans h))⟩

/-- The registered claims give exactly the primitive and sparse evaluations. -/
theorem registered_endpoints_exact : RegisteredEndpointsExact := by
  intro stage data shape input draws batch nativeShape output split blocks represents
  have reads := Endpoints.readsBlocks shape stage data blocks
  have sparse := Endpoints.sparse_holds stage.plan _ shape draws input
    (stage.sourcesForSparse shape) data reads batch represents nativeShape output
  dsimp only [IntegerStage.endpoints]
  rw [Endpoints.append_holds, Endpoints.front_holds, sparse]
  rfl

-- CHECK: crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer
-- compares all gather identities before it reuses the prepared read plan.
/-- Matching the prepared composition supplies all indices of the normalized claims. -/
theorem endpoint_order_exists : EndpointOrderExists := by
  intro stage split shape draws batch nativeShape output bundle view increment claims
  constructor
  · intro prepared
    have size : view.sourceCount = claims.sources.length := by
      simpa [BridgeView.composition] using (congrArg List.length prepared).symm
    have sorted : claims.sources.Pairwise (fun x y => x.code < y.code) := by
      apply List.Pairwise.filter
      decide
    let source := fun i : Fin view.sourceCount => claims.sources.get (Fin.cast size i)
    have listed : List.ofFn source = claims.sources :=
      (List.ofFn_congr size.symm claims.sources.get).symm.trans (List.ofFn_get _)
    have same : List.ofFn (fun i => (source i).sourceId) = view.composition := by
      rw [← listed, List.map_ofFn] at prepared
      exact prepared
    let plan : CyclePlan view :=
      ⟨source, fun i j lt => List.pairwise_iff_get.mp sorted _ _ lt, increment, same⟩
    refine ⟨plan, listed, rfl, order_of_sources plan claims listed ?_⟩
    intro claim mem
    rcases List.mem_append.mp mem with front | sparse
    · exact (List.mem_filter.mp front).2
    · exact (List.mem_filter.mp sparse).2
  · rintro ⟨plan, listed, _, _⟩
    rw [← listed, List.map_ofFn]
    exact plan.prepared

-- CHECK: crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer
-- uses the plan constructed by `endpoint_order_exists` for the new registration.
/-- Registering the normalized claims preserves the complete prepared source order. -/
theorem EndpointOrder.registeredView_composition {bundle : OracleBundle} {view : BridgeView bundle}
    {plan : CyclePlan view} {claims : MEndpoints} (order : EndpointOrder plan claims) :
    order.registeredView.composition = view.composition :=
  plan.prepared

/-- The native endpoint values and membership are the input of the bridge. -/
theorem coverage_input_of_endpoints : CoverageInputOfEndpoints := by
  intro bundle view plan layout claims order data records tiles live agree
  change ((∀ i : Fin claims.native.length, (claims.native.get i).value =
    virtualClaim (order.registration.endpointWeight i)
      (order.registeredView.virtualSource (order.index i) data)) ∧
      MembershipHolds order.registeredView data) ↔ _
  rw [and_comm, List.forall_mem_iff_get]
  refine and_congr_right fun _ => forall_congr' fun i => ?_
  have weights : order.registration.endpointWeight i =
      fun rank : Fin (2 ^ view.logRecords) => (claims.native.get i).onTiles layout rank := by
    funext rank bit
    have placed : order.registration.placement.recordAt rank = layout.rankRecord rank.val := by
      change view.registration.placement.recordAt rank = _
      unfold Bridge.RecordPlacement.recordAt ConfiguredLayout.rankRecord
      rw [tiles]
    unfold Registration.endpointWeight MEndpoint.onTiles
    rw [placed]
    rfl
  rw [weights]
  exact iff_of_eq (congrArg ((claims.native.get i).value = ·)
    (Endpoints.virtualEvaluation order.registeredView layout _ records _ live (agree i)))

end BinaryJoltQed.Piop.Integer
