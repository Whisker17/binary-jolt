import BinaryJoltQed.Piop.Composition.Defs.Protocol

/-!
# Matching the challenges of a path to Rust's phases

The batch scripts supply the identifiers. The admitted header supplies the ledger.
Their agreement has to hold after every possible sequence of prover messages.

## Main definitions

* `Batches.Labels` combines the local phase maps along the same binds as `Batches.run`.
* `ChargedOn` collects the challenges with more than one possible value on a path.
* `PhaseCorrespondence` matches these challenges in order to the ledger identifiers.

## Main results

`phase_correspondence` states this agreement for the mask-3 protocol.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition

open Interactive Interaction PFunctor FreeM Ledger

-- CHECK: crates/binary-jolt-verifier/src/grinding/coverage.rs::PhaseTable::for_checked
/-- The names at a bind come from the batch and its continuation. Every possible
output must give the same names for the remaining moves. The equality of schedules
is the one used to bind the scripts in `Batches.run`. -/
def Batches.Labels : {bundle : OracleBundle} → (batches : Batches bundle) →
    {spec : OracleProtocolSpec} → batches.Follows spec → PhaseMap spec → Prop
  | _, .finish, _, _, _ => True
  | _, @Batches.step _ _ Output first _ localPhases rest, spec, follows, phases =>
    let tail := follows.choose
    let same : spec = first.append (fun _ => tail) := follows.choose_spec.1
    Nonempty Output ∧ ∃ later : PhaseMap tail,
      phases = (same.symm ▸ PhaseMap.append first tail localPhases later) ∧
      ∀ output, (rest output).Labels (follows.choose_spec.2 output) later

variable (shape : Spec.Shape) (mask : shape.configuration.mask = 3)

/-- The nontrivial challenge nodes on one path. An empty membership point stays in
the protocol but has no place in this type.
`crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::rows` -/
abbrev ChargedOn (path : Path (binaryJoltSpec shape mask)) :=
  {node : ChallengeNode oracleRoles (binaryJoltSpec shape mask) //
    node ∈ challengeNodesOn oracleRoles (binaryJoltSpec shape mask) path ∧
      ¬ Subsingleton ((challengeSpec oracleRoles (binaryJoltSpec shape mask)).Range node)}

-- CHECK: crates/binary-jolt-verifier/src/grinding/coverage.rs::PhaseTable::for_checked
-- CHECK: crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::rows
/-- The phase of every charged mask-3 challenge agrees with its ledger entry.
The batch labels distinguish membership from gathering and assign one identifier to
the joint certificate and column draw. The bijection checks both their order and
their names, including the layer and the draw or round number. -/
structure PhaseCorrespondence (phases : PhaseMap (binaryJoltSpec shape mask)) : Prop where
  /-- Removing the initial oracle message recovers the labels of the configured batches. -/
  batches : ∀ inst : Spec.Instance shape, (afterCommit inst mask).Labels
    (afterCommit_follows inst mask)
    (fun node => phases ⟨.inr ⟨⟨⟩, node.val⟩, node.property⟩)
  /-- Exactly the challenges with at most one possible value have no phase. -/
  omitted : ∀ node, phases node = none ↔
    Subsingleton ((challengeSpec oracleRoles (binaryJoltSpec shape mask)).Range node)
  /-- Every charged node lies on a path of an inhabited shape. An empty instance type
  gives a script with no challenges. -/
  reachable : ∀ node, ¬ Subsingleton
      ((challengeSpec oracleRoles (binaryJoltSpec shape mask)).Range node) →
    Nonempty (Spec.Instance shape) ∧
      ∃ path, node ∈ challengeNodesOn oracleRoles (binaryJoltSpec shape mask) path
  /-- The number of preceding nontrivial draws gives the index, and the batch that
  makes the draw gives the identifier at that index. Every ledger entry occurs. -/
  ordered : Nonempty (Spec.Instance shape) → ∀ path,
    ∃ position : ChargedOn shape mask path ≃ Fin (ledger shape (ScheduleInputs.ofShape shape)).length,
      ∀ node, (position node).val = phasePosition (binaryJoltUniform shape mask).uniform node.val ∧
        phases node.val = some ((ledger shape (ScheduleInputs.ofShape shape)).get (position node)).id

end BinaryJoltQed.Piop.Composition
