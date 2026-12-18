import BinaryJoltQed.Piop.Composition.Configured.Defs.Families
import BinaryJoltQed.Piop.Composition.Configured.Statements

/-!
# Ledger positions of a configured path

A phase correspondence places every charged challenge at a distinct ledger position.
The proofs follow `Composition.phaseAt_lt` and `Composition.phaseAt_injective`.

## Main results

* `phaseAt_lt` keeps every charged position inside the ledger.
* `phaseAt_injective` separates the charged challenges on one path.
* `pathError_le` bounds the error of each path by the ledger error.
-/

namespace BinaryJoltQed.Piop.Composition.Configured

open Interactive Interaction PFunctor FreeM Ledger

variable (shape : Spec.Shape) (scope : shape.configuration.InScope = true)

-- CHECK: crates/binary-jolt-verifier/src/grinding/coverage.rs::PhaseTable::for_checked
/-- Every position returned by `phaseAt` lies in the ledger. The infinite charge for a missing
entry therefore never occurs. -/
theorem phaseAt_lt {phases : PhaseMap (binaryJoltSpec shape scope)}
    (correspondence : PhaseCorrespondence shape scope phases)
    (node : ChallengeNode oracleRoles (binaryJoltSpec shape scope)) (position : ℕ)
    (charged : phaseAt shape scope node = .inl position) :
    position < (ledger shape (ScheduleInputs.ofShape shape)).length := by
  unfold phaseAt at charged
  split at charged
  · contradiction
  · rename_i nontrivial
    rw [← Sum.inl.inj charged]
    obtain ⟨inhabited, path, onPath⟩ := correspondence.reachable node nontrivial
    obtain ⟨position, agrees⟩ := correspondence.ordered inhabited path
    let challenge : ChargedOn shape scope path := ⟨node, onPath, nontrivial⟩
    exact (agrees challenge).1 ▸ (position challenge).isLt

-- CHECK: crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::rows
/-- Within a path, two challenges with the same ledger position are the same node. -/
theorem phaseAt_injective {phases : PhaseMap (binaryJoltSpec shape scope)}
    (correspondence : PhaseCorrespondence shape scope phases)
    (path : Path (binaryJoltSpec shape scope))
    (left right : ChallengeNode oracleRoles (binaryJoltSpec shape scope))
    (onLeft : left ∈ challengeNodesOn oracleRoles (binaryJoltSpec shape scope) path)
    (onRight : right ∈ challengeNodesOn oracleRoles (binaryJoltSpec shape scope) path)
    (position : ℕ)
    (leftAt : phaseAt shape scope left = .inl position)
    (rightAt : phaseAt shape scope right = .inl position) : left = right := by
  unfold phaseAt at leftAt rightAt
  split at leftAt
  · contradiction
  rename_i leftCharged
  split at rightAt
  · contradiction
  rename_i rightCharged
  obtain ⟨index, agrees⟩ := correspondence.ordered
    (correspondence.reachable left leftCharged).1 path
  let first : ChargedOn shape scope path := ⟨left, onLeft, leftCharged⟩
  let second : ChargedOn shape scope path := ⟨right, onRight, rightCharged⟩
  have same : index first = index second := by
    apply Fin.ext
    rw [(agrees first).1, (agrees second).1]
    exact (Sum.inl.inj leftAt).trans (Sum.inl.inj rightAt).symm
  exact congrArg Subtype.val (index.injective same)

-- CHECK: crates/binary-jolt-verifier/src/grinding/phase.rs::loss
/-- Each charged challenge on a path consumes a distinct ledger position. The sum of the
node errors is therefore at most the ledger error. -/
theorem pathError_le {phases : PhaseMap (binaryJoltSpec shape scope)}
    (correspondence : PhaseCorrespondence shape scope phases)
    (path : Path (binaryJoltSpec shape scope)) :
    ∑ node ∈ challengeNodesOn oracleRoles (binaryJoltSpec shape scope) path,
      binaryJoltNodeError shape scope node ≤ binaryJoltError shape := by
  classical
  let entries := ledger shape (ScheduleInputs.ofShape shape)
  let nodes := challengeNodesOn oracleRoles (binaryJoltSpec shape scope) path
  let charged := nodes.filter fun node => binaryJoltNodeError shape scope node ≠ 0
  have priced (node : charged) : ∃ i : Fin entries.length,
      phaseAt shape scope node.val = .inl i.val ∧
      binaryJoltNodeError shape scope node.val = entries[i.val].error := by
    cases atPhase : phaseAt shape scope node.val with
    | inl i =>
      have inBounds := phaseAt_lt shape scope correspondence node.val i atPhase
      refine ⟨⟨i, inBounds⟩, rfl, ?_⟩
      simp only [binaryJoltNodeError, atPhase, List.getElem?_eq_getElem inBounds, entries]
    | inr _ =>
      have nonzero := (Finset.mem_filter.mp node.property).2
      exact (nonzero (by rw [binaryJoltNodeError, atPhase])).elim
  choose position atPosition price using priced
  have distinct : Function.Injective position := by
    intro left right same
    apply Subtype.ext
    exact phaseAt_injective shape scope correspondence path left.val right.val
      (Finset.mem_filter.mp left.property).1 (Finset.mem_filter.mp right.property).1
      (position right).val (by rw [atPosition left, same]) (atPosition right)
  rw [← Finset.sum_filter_ne_zero, ← Finset.sum_attach charged, binaryJoltError, pathError,
    ← Fin.sum_univ_fun_getElem entries Phase.error]
  exact Finset.sum_le_sum_of_injOn position distinct.injOn (Finset.subset_univ _)
    (fun node _ => (price node).le) (fun _ _ _ => bot_le)

/-- The base family's ledger obligation bounds the error of every configured path. -/
theorem pathErrorLe_of_ledger (ledgers : FamilyLedger .base) : BinaryJoltPathErrorLe := by
  intro shape scope path
  obtain ⟨_, correspondence⟩ := ledgers shape scope
  exact pathError_le shape scope correspondence path

end BinaryJoltQed.Piop.Composition.Configured
