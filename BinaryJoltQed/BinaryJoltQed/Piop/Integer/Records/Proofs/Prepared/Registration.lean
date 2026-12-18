import BinaryJoltQed.Piop.Integer.Records.Proofs.Committed
import BinaryJoltQed.Piop.Integer.Records.Proofs.Prepared.Sparse

/-!
# Registering the sparse front on the prepared bridge

The selected layout supplies the capacities for both the leaf catalogue and the sparse
members. This determines the verifier's reads before the prover sends any reports.

## Main definitions

`BridgeSources.Prepared` in `Records/Defs/Bridge.lean` compares all source identities.

## Main results

* `SparseFront.prepared_sources` identifies the complete list for every report.
* `SparseFront.prepared_registration` constructs the checked registration on the
  same committed witness that supplies the sparse front.
-/

namespace BinaryJoltQed.Piop.Integer.Records

open Interactive
open Bridge (SourceId)
open private ordered_sources bundle_nonempty from BinaryJoltQed.Piop.Integer.Records.Proofs.Bridge

namespace Prepared

/-- The reservation fixes the source identities for the leaf and sparse checks together.
`crates/binary-jolt-verifier/src/bitz/prepared.rs::PreparedInteger::with_arithmetic` -/
private theorem selected_sources (placement : RecordPlacement) (plan : Option SparsePlan)
    (checked : match plan with
      | none => (∀ op, placement.counts op = 0) ∧ ∀ op, placement.capacity op = 0
      | some sparse => sparse.layout.counts = placement.counts ∧
          sparse.layout.capacities = placement.capacity)
    (valid : ∀ sparse ∈ plan, sparse.Admitted) (leaves : PendingLeaves plan) (source : SourceId) :
    (HasSource (earlierLeaves plan leaves) source ∨
      (∃ block ∈ (shapeOfPlan plan).blocks, source ∈ plannedSign block.opcode) ∨
      ∃ block ∈ (shapeOfPlan plan).blocks, source ∈ plannedSparse block.opcode) ↔
        source ∈ (plannedEndpoints placement.capacity).map Prod.snd := by
  cases plan with
  | none =>
    simp [HasSource, earlierLeaves, shapeOfPlan, plannedEndpoints, plannedSparseEndpoints,
      liveBlocks, checked.2]
  | some sparse =>
    obtain admitted := valid sparse rfl
    rw [← checked.2, planned_membership admitted.1]
    exact or_congr (earlier_sources admitted leaves source) Iff.rfl

/-- Strict order and exhaustiveness identify the complete enumeration, including
the two membership reads for the pointer.
`crates/binary-jolt-verifier/src/bitz/prepared.rs::PreparedInteger::with_arithmetic` -/
private theorem sources_eq {claims : List SparsePending} {count : ℕ}
    (sources : BridgeSources (SparsePending.nativeEndpoints claims) count) (counts : MOpcode → ℕ)
    (reserved : 0 < (MOpcode.all.map counts).sum)
    (same : ∀ s, HasSource claims s ↔ s ∈ (plannedEndpoints counts).map Prod.snd) :
    List.ofFn (fun i => (sources.source i).sourceId) = preparedComposition counts := by
  apply prepared_eq _ _ reserved
  · have code (s : BridgeSource) : s.sourceId.code = s.code := by
      rcases s with _ | _ | _ | (_ | _ | _) | _ | _ | _ <;> rfl
    rw [List.pairwise_iff_getElem]
    intro i j hi hj lt
    simp only [List.getElem_ofFn, code]
    exact sources.ordered (show (⟨i, by simpa using hi⟩ : Fin count) < ⟨j, by simpa using hj⟩ from lt)
  · intro source
    rw [List.mem_ofFn, ← same, ← native]
    constructor
    · rintro ⟨i, rfl⟩
      rcases sources.sources_registered i with ⟨j, rfl⟩ | rfl | rfl
      · exact .inr (.inr ⟨_, List.get_mem _ j,
          congrArg BridgeSource.sourceId (sources.endpoint_eq j).symm⟩)
      · exact .inl (congrArg BridgeSource.sourceId sources.advice_eq)
      · exact .inr (.inl (congrArg BridgeSource.sourceId sources.imm_eq))
    · rintro (rfl | rfl | ⟨e, he, rfl⟩)
      · exact ⟨_, congrArg BridgeSource.sourceId sources.advice_eq⟩
      · exact ⟨_, congrArg BridgeSource.sourceId sources.imm_eq⟩
      · obtain ⟨i, rfl⟩ := List.mem_iff_get.mp he
        exact ⟨_, congrArg BridgeSource.sourceId (sources.endpoint_eq i)⟩

end Prepared

namespace SparseFront

variable (front : SparseFront) (valid : front.Admitted)
    (stage : front.Stage) (draws : Fin front.shape.drawCount → SparseField)
    {shapes : List Hosted.MemberShape} (host : SparseHost front.bundle shapes)
    (realizes : host.Realizes front.shape front.sources (front.projectInput stage) draws)
    {rounds : ℕ} (point : Fin rounds → SparseField) (reported : SparseHost.Reports shapes)

include valid realizes

-- CHECK: crates/binary-jolt-verifier/src/bitz/prepared.rs::PinnedArithmetic::from_layout
-- plans the native leaves and sparse members. `selected_checks` supplies the capacities,
-- and `pending_sources` identifies the reports at every point.
/-- When the placement reserves ranks, the generated sources agree with the pinned
catalogue for every choice of challenges and reported values.
`crates/binary-jolt-verifier/src/bitz/prepared.rs::PreparedInteger::with_arithmetic` -/
theorem prepared_sources {count : ℕ} (sources : BridgeSources
    (SparsePending.nativeEndpoints (earlierLeaves front.plan stage.2 ++
      host.pending front.shape draws point reported)) count)
    (reserved : 0 < front.placement.ranks) :
    List.ofFn (fun i => (sources.source i).sourceId) = preparedComposition front.placement.capacity := by
  obtain ⟨data⟩ := bundle_nonempty front.placement front.shape.auxiliary
  have positive : 0 < (MOpcode.all.map front.placement.capacity).sum := by
    by_contra h
    have empty := Nat.eq_zero_of_not_pos h
    simp [RecordPlacement.ranks, empty] at reserved
  apply Prepared.sources_eq _ _ positive
  intro source
  rw [Prepared.append, Prepared.pending_sources front.shape (front.projectInput stage) draws
    host front.sources realizes data point reported]
  exact Prepared.selected_sources front.placement front.plan
    (selected_checks _ front.admitted front.plan valid.1).2.2.2 valid.2 stage.2 source

-- CHECK: crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer
-- reuses the same committed reads. `committed_bridge` constructs the context and
-- `prepared_sources` proves the equality tested at registration.
/-- The admitted sparse front can register all its claims on the original commitment.
The verifier builds a bridge whenever the placement reserves ranks.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer` -/
theorem prepared_registration (program : BridgeProgram front.placement front.bundle)
    (reserved : 0 < front.placement.ranks) :
    let claims := earlierLeaves front.plan stage.2 ++ host.pending front.shape draws point reported
    ∃ (view : Bridge.BridgeView front.bundle) (count : ℕ)
      (sources : BridgeSources (SparsePending.nativeEndpoints claims) count),
      program.Matches view ∧
      front.placement.SameCommitment (witnessOf front.placement front.shape.auxiliary) view ∧
      sources.Prepared view ∧ (sources.prepare view).isSome = true := by
  intro claims
  obtain ⟨view, matchesProgram, same, _, _⟩ := front.committed_bridge valid program reserved
  obtain ⟨count, ⟨sources⟩⟩ := ordered_sources (SparsePending.nativeEndpoints claims)
  have checked : sources.Prepared view :=
    (front.prepared_sources valid stage draws host realizes point reported sources reserved).trans
      (matchesProgram.2.2.1.trans program.planned).symm
  exact ⟨view, count, sources, matchesProgram, same, checked,
    (sources.prepare_iff view).mpr checked⟩

end SparseFront

end BinaryJoltQed.Piop.Integer.Records
