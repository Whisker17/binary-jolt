import BinaryJoltQed.Piop.Composition.Defs.Correspondence
import BinaryJoltQed.Piop.Composition.Defs.Error
import BinaryJoltQed.Piop.Composition.Proofs.Position.Schedule

/-!
# Positions in the mask-3 ledger

A single challenge can carry the coefficients for several tests.

## Main definitions

`PhaseCorrespondence` compares the local identifiers with the ledger in verifier order.

## Main results

* `phase_correspondence` identifies the phase of each charged challenge.
* `phasePosition_lt` bounds the number of preceding draws by the ledger length.
* `phaseAt_lt` rules out a missing entry for every charged node.
-/

namespace BinaryJoltQed.Piop.Composition

open Interactive Interaction Ledger

/-- Restricting the labels past the commitment recovers the labels of every instance. -/
private theorem labelled_tail (shape : Spec.Shape) (mask : shape.configuration.mask = 3)
    (possible : Nonempty (Spec.Instance shape)) :
    ∃ labels : PhaseMap (remainingSpec shape mask),
      Spells labels ((ledger shape (ScheduleInputs.ofShape shape)).map Phase.id) ∧
      ∀ inst : Spec.Instance shape, (afterCommit inst mask).Labels
        (afterCommit_follows inst mask) labels := by
  let data : (original shape).Data := fun _ _ _ => false
  have labelled := fun inst : Spec.Instance shape =>
    (afterCommit_names inst mask).labels data (afterCommit_follows inst mask)
  obtain ⟨inst⟩ := possible
  obtain ⟨labels, _, spells⟩ := labelled inst
  refine ⟨labels, spells, fun other => ?_⟩
  obtain ⟨names, agrees, same⟩ := labelled other
  exact (same.unique spells) ▸ agrees

/-- The unique preimage of each position gives the required equivalence on a path. -/
private theorem ordered_positions {shape : Spec.Shape} {mask : shape.configuration.mask = 3}
    {phases : PhaseMap (binaryJoltSpec shape mask)}
    (h : Spells phases ((ledger shape (ScheduleInputs.ofShape shape)).map Phase.id))
    (path : PFunctor.FreeM.Path (binaryJoltSpec shape mask)) :
    ∃ position : ChargedOn shape mask path ≃ Fin (ledger shape (ScheduleInputs.ofShape shape)).length,
      ∀ node, (position node).val = phasePosition (binaryJoltUniform shape mask).uniform node.val ∧
        phases node.val = some ((ledger shape (ScheduleInputs.ofShape shape)).get (position node)).id := by
  let entries := ledger shape (ScheduleInputs.ofShape shape)
  have bound (node : ChargedOn shape mask path) : before node.val < entries.length := by
    by_contra! outside
    have missing := (h.lookup node.val).2 node.property.2
    rw [List.getElem?_eq_none (by rw [List.length_map]; exact outside)] at missing
    exact node.property.2 ((h.lookup node.val).1.mp missing)
  let index (node : ChargedOn shape mask path) : Fin entries.length :=
    ⟨before node.val, bound node⟩
  have bijective : Function.Bijective index := by
    constructor
    · intro a b equal
      obtain ⟨_, _, unique⟩ := h.ordered path (before a.val) (by
        rw [List.length_map]; exact bound a)
      have same : before b.val = before a.val := congrArg Fin.val equal.symm
      exact Subtype.ext ((unique _ ⟨a.property.1, a.property.2, rfl⟩).trans
        (unique _ ⟨b.property.1, b.property.2, same⟩).symm)
    · intro i
      obtain ⟨c, ⟨mem, charged, atIndex⟩, _⟩ := h.ordered path i.val (by
        rw [List.length_map]; exact i.isLt)
      exact ⟨⟨c, mem, charged⟩, Fin.ext atIndex⟩
  refine ⟨Equiv.ofBijective index bijective, fun node =>
    ⟨before_eq (binaryJoltUniform shape mask).uniform node.val, ?_⟩⟩
  rw [(h.lookup node.val).2 node.property.2, List.getElem?_map,
    List.getElem?_eq_getElem (bound node)]
  rfl

-- CHECK: crates/binary-jolt-verifier/src/grinding/coverage.rs::PhaseTable::for_checked
-- CHECK: crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::rows
/-- For mask 3 the identifiers supplied by the batches, in order on any admitted
path, are exactly the ledger identifiers. Membership is absent for zero record bits.
The shared pointer certificate and column draw occupies just one position. -/
theorem phase_correspondence (shape : Spec.Shape) (mask : shape.configuration.mask = 3) :
    ∃ phases, PhaseCorrespondence shape mask phases := by
  by_cases possible : Nonempty (Spec.Instance shape)
  · obtain ⟨labels, tail, batches⟩ := labelled_tail shape mask possible
    let phases : PhaseMap (binaryJoltSpec shape mask) := fun
      | ⟨.inl _, impossible⟩ => nomatch impossible
      | ⟨.inr ⟨⟨⟩, node⟩, challenge⟩ => labels ⟨node, challenge⟩
    have full : Spells phases ((ledger shape (ScheduleInputs.ofShape shape)).map Phase.id) :=
      .oracle tail
    exact ⟨phases, batches, fun node => (full.lookup node).1,
      fun node _ => ⟨possible, full.reachable node⟩, fun _ => ordered_positions full⟩
  · have empty : remainingSpec shape mask = OracleProtocolSpec.done := by
      unfold remainingSpec headerMoves
      rw [dite_eq_right possible]
      rfl
    have noNode (node : ChallengeNode oracleRoles (binaryJoltSpec shape mask)) : False := by
      unfold binaryJoltSpec at node
      rw [empty] at node
      rcases node with ⟨_ | ⟨⟨⟩, child⟩, challenge⟩
      · exact nomatch challenge
      · exact child.elim
    exact ⟨fun _ => none, fun inst => (possible ⟨inst⟩).elim,
      fun node => (noNode node).elim, fun node => (noNode node).elim,
      fun inhabited => (possible inhabited).elim⟩

-- CHECK: crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::rows
-- groups the certificate and read weights at one position.
/-- Every nontrivial draw has a phase. Empty membership points and other draws with
no coordinates need no entry. The schedule and the ledger both use the mask-3 header. -/
theorem phasePosition_lt (shape : Spec.Shape) (mask : shape.configuration.mask = 3)
    (node : ChallengeNode oracleRoles (binaryJoltSpec shape mask))
    (charged : ¬ Subsingleton ((challengeSpec oracleRoles (binaryJoltSpec shape mask)).Range node)) :
    phasePosition (binaryJoltUniform shape mask).uniform node <
      (ledger shape (ScheduleInputs.ofShape shape)).length := by
  obtain ⟨_, correspondence⟩ := phase_correspondence shape mask
  obtain ⟨inhabited, path, onPath⟩ := correspondence.reachable node charged
  obtain ⟨position, agrees⟩ := correspondence.ordered inhabited path
  let challenge : ChargedOn shape mask path := ⟨node, onPath, charged⟩
  exact (agrees challenge).1 ▸ (position challenge).isLt

-- CHECK: crates/binary-jolt-verifier/src/grinding/coverage.rs::PhaseTable::for_checked
/-- Every position returned by `phaseAt` lies in the ledger. The infinite charge
for a missing entry therefore never occurs on the mask-3 schedule. -/
theorem phaseAt_lt (shape : Spec.Shape) (mask : shape.configuration.mask = 3)
    (node : ChallengeNode oracleRoles (binaryJoltSpec shape mask)) (position : ℕ)
    (charged : phaseAt shape mask node = .inl position) :
    position < (ledger shape (ScheduleInputs.ofShape shape)).length := by
  unfold phaseAt at charged
  split at charged
  · contradiction
  · rename_i nontrivial
    rw [← Sum.inl.inj charged]
    exact phasePosition_lt shape mask node nontrivial

end BinaryJoltQed.Piop.Composition
