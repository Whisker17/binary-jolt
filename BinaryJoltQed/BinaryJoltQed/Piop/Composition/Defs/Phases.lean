import ArkLib.Interactive.Choreo.Draw
import BinaryJoltQed.Piop.Ledger.Defs

/-!
# Phase identifiers at the batch boundaries

Each batch names its own challenges before the scripts are bound. The local names
depend only on the moves of that batch and its public parameters.

## Main definitions

* `PhaseMap` assigns an identifier to every charged challenge of a script.
* `PhaseMap.append` keeps the two sets of names when binding two scripts.
* `PhaseMap.hosted` distinguishes the preliminary draws from the Sum-check rounds.

## Main results

`phase_correspondence` compares these names with the ledger of the admitted shape.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition

open Interactive Interaction PFunctor FreeM Interaction.TwoParty.Lens Ledger

/-- The Rust phase of each verifier challenge. A missing identifier is allowed only
for a draw with a unique value.
`crates/binary-jolt-verifier/src/grinding/coverage.rs::PhaseTable::for_checked` -/
abbrev PhaseMap (spec : OracleProtocolSpec) :=
  ChallengeNode oracleRoles spec → Option PhaseId

namespace PhaseMap

/-- Use the phase of the script containing the node, independently of the number of
challenges in the other script. -/
def append (first rest : OracleProtocolSpec) (before : PhaseMap first) (after : PhaseMap rest) :
    PhaseMap (first.append fun _ => rest) :=
  combineDraw (m := fun _ => Option PhaseId) oracleRoles first (fun _ => rest)
    before (fun _ => after)

/-- The index of a verifier move within one batch, counting even empty challenges.
The sender's messages never advance this index. -/
def localIndex : {spec : OracleProtocolSpec} → ChallengeNode oracleRoles spec → ℕ
  | .pure _, node => node.val.elim
  | .liftBind _ _, ⟨.inl _, _⟩ => 0
  | .liftBind move next, ⟨.inr ⟨value, node⟩, challenge⟩ =>
    (match owner oracleRoles move with
      | .sender => 0
      | .receiver => 1) + localIndex (spec := next value) ⟨node, challenge⟩

/-- The hosted batches draw their parameters and batching coefficients before the
first round. Round numbers start at zero in each batch.
`crates/binary-jolt-verifier/src/grinding/coverage.rs::PhaseTable::for_checked` -/
def hosted {spec : OracleProtocolSpec} (batch : Batch) (draws : ℕ) : PhaseMap spec :=
  fun node =>
    let index := localIndex node
    some ⟨batch, 0, if index < draws then .draw index else .round (index - draws)⟩

end PhaseMap

end BinaryJoltQed.Piop.Composition
