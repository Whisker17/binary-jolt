import BinaryJoltQed.Piop.Composition.Configured.Defs.Protocol
import BinaryJoltQed.Piop.Composition.Defs.Correspondence

/-!
# Matching the challenges of a configured path to Rust's phases

This file restates `Composition.PhaseCorrespondence` for a configuration in scope.
The batch labels are `Composition.Batches.Labels`, which do not depend on the configuration.

## Main definitions

* `ChargedOn` collects the challenges with more than one possible value on a path.
* `PhaseCorrespondence` matches these challenges in order to the ledger identifiers.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Configured

open Interactive Interaction PFunctor FreeM Ledger

variable (shape : Spec.Shape) (scope : shape.configuration.InScope = true)

/-- The nontrivial challenge nodes on one path of the configured protocol.
`crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::rows` -/
abbrev ChargedOn (path : Path (binaryJoltSpec shape scope)) :=
  {node : ChallengeNode oracleRoles (binaryJoltSpec shape scope) //
    node ∈ challengeNodesOn oracleRoles (binaryJoltSpec shape scope) path ∧
      ¬ Subsingleton ((challengeSpec oracleRoles (binaryJoltSpec shape scope)).Range node)}

-- CHECK: crates/binary-jolt-verifier/src/grinding/coverage.rs::PhaseTable::for_checked
/-- The phase of every charged challenge agrees with its ledger entry.
The fields are those of `Composition.PhaseCorrespondence` for the configured batches.
`crates/binary-jolt-verifier/src/grinding/coverage.rs::PhaseTable::for_checked` -/
structure PhaseCorrespondence (phases : PhaseMap (binaryJoltSpec shape scope)) : Prop where
  /-- Removing the initial oracle message recovers the labels of the configured batches. -/
  batches : ∀ inst : Spec.Instance shape, (afterCommit inst scope).Labels
    (afterCommit_follows inst scope)
    (fun node => phases ⟨.inr ⟨⟨⟩, node.val⟩, node.property⟩)
  /-- Exactly the challenges with at most one possible value have no phase. -/
  omitted : ∀ node, phases node = none ↔
    Subsingleton ((challengeSpec oracleRoles (binaryJoltSpec shape scope)).Range node)
  /-- Every charged node lies on a path of an inhabited shape. -/
  reachable : ∀ node, ¬ Subsingleton
      ((challengeSpec oracleRoles (binaryJoltSpec shape scope)).Range node) →
    Nonempty (Spec.Instance shape) ∧
      ∃ path, node ∈ challengeNodesOn oracleRoles (binaryJoltSpec shape scope) path
  /-- The number of preceding nontrivial draws gives the index. The batch that makes the
  draw gives the identifier at that index. Every ledger entry occurs. -/
  ordered : Nonempty (Spec.Instance shape) → ∀ path,
    ∃ position : ChargedOn shape scope path ≃
        Fin (ledger shape (ScheduleInputs.ofShape shape)).length,
      ∀ node, (position node).val = phasePosition (binaryJoltUniform shape scope).uniform node.val ∧
        phases node.val = some ((ledger shape (ScheduleInputs.ofShape shape)).get (position node)).id

end BinaryJoltQed.Piop.Composition.Configured
