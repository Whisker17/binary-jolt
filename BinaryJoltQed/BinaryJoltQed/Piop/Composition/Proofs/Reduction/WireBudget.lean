import BinaryJoltQed.Piop.Composition.Proofs.Reduction.BudgetSlots
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.WireShape

/-!
# The public wire budget through slots

`public_noM` transports the grouped slot split to the shape's sampler.
The lookup equation holds even on a stopped branch or with too few later rows.
Fit and the path bound require the actual continuation from cycles to fit the
remaining ledger.

This is positional accounting. With occupied crossings the reduction groups
native and family coefficients into one receiver while replay lists two rows.
Fit alone cannot identify the later lookups with the checked reduction errors.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.WireBudget

open scoped ENNReal
open Interactive Interaction PFunctor FreeM Verifier Verifier.Transcript
open Spec.Epoch1 (Shape Instance)
open CrossingRegistration
open CrossingRegistration.AdmittedShape (Auxiliary)
open PathBudget (Fits atNode)
open BudgetSlots (Split along)
open Router.Slots (Errors)
open Memory.Bytecode.HostComposition (errors)
open SheetExtraction (withSheetsSpec withSheetsError)

variable {s : Shape}

/-- Use the sampler of the public wire, even when its representative differs
from the instance supplying the script. -/
abbrev uniform (s : Shape) := (WireShape.specUniform s).uniform

abbrev sheetsUniform (s : Shape) :=
  (@SheetExtraction.withSheetsUniform s (WireShape.spec s) (WireShape.specUniform s)).uniform

/-- The outer rows and the single grouped exchange leave the ledger starting
at cycles. The tail uses the original positional lookup, including its penalty
for a missing row.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body`,
`crates/binary-jolt-verifier/src/grinding/phase.rs::PhaseGroups::straddle_gather` -/
def localRate (i : Instance s) (a : Auxiliary) : Errors (WireShape.localWire i) :=
  errors (p := IndexedOuter.spec s) (q := GroupedSlots.wire i.frame (ResumeCycles.localTail i).spec)
    (BinaryDraws.price (PublicRows.outerRows s))
    (BudgetSlots.wirePrice i.frame
      (atNode (ResumeCycles.localTail i).uniform (PublicRows.later (AdmittedShape.replay i a))))

private theorem reindex {p q : OracleProtocolSpec} (eq : p = q)
    (u : Choreo.UniformChallenges p) (v : Choreo.UniformChallenges q)
    (ns : List Ledger.Epoch1.Node) :
    (Fits u ns ↔ Fits v ns) ∧ atNode u ns = along eq (atNode v ns) := by
  cases eq
  exact PathBudget.uniform_independent u v ns

/-- Transport along the same equality as the script and transcript. The
samplers on the two sides need no equality assumption. -/
theorem public_local (i : Instance s) :
    (Fits (uniform s) (Configured.publicNodes s) ↔
      Fits (WireShape.localWireUniform i).uniform (Configured.publicNodes s)) ∧
    atNode (uniform s) (Configured.publicNodes s) =
      along (WireShape.spec_eq i)
        (atNode (WireShape.localWireUniform i).uniform (Configured.publicNodes s)) :=
  reindex (WireShape.spec_eq i) (uniform s) (WireShape.localWireUniform i).uniform
    (Configured.publicNodes s)

/-- Disabled M and enabled M without a reservation use the same split.
Only the fit implication needs a suffix premise. -/
theorem public_noM (i : Instance s) (a : Auxiliary) (off : s.placement.integer = none) :
    Split (Fits (ResumeCycles.localTail i).uniform (PublicRows.later (AdmittedShape.replay i a)))
      (uniform s) (Configured.publicNodes s) (along (WireShape.spec_eq i) (localRate i a)) := by
  obtain ⟨fit, rate⟩ := public_local i
  obtain ⟨extend, priced⟩ := BudgetSlots.public_noM i a off (ResumeCycles.localTail i).uniform
    (WireShape.localWireUniform i).uniform
  exact ⟨fun tail => fit.mpr (extend tail),
    rate.trans (congrArg (along (WireShape.spec_eq i)) priced)⟩

/-- A public challenge uses the local rate at its own transported node. -/
theorem atNode_noM (i : Instance s) (a : Auxiliary) (off : s.placement.integer = none)
    (c : ChallengeNode oracleRoles (WireShape.spec s)) :
    atNode (uniform s) (Configured.publicNodes s) c =
      localRate i a (cast (congrArg (fun p => ChallengeNode oracleRoles p) (WireShape.spec_eq i)) c) := by
  have applyRate {p : OracleProtocolSpec} (eq : p = WireShape.localWire i)
      (node : ChallengeNode oracleRoles p) :
      along eq (localRate i a) node =
        localRate i a (cast (congrArg (fun q => ChallengeNode oracleRoles q) eq) node) := by
    subst p
    rfl
  exact (congrFun (public_noM i a off).2 c).trans (applyRate (WireShape.spec_eq i) c)

/-- Sending the committed sheets consumes no position in the public ledger. -/
theorem sheets_atNode (s : Shape) :
    atNode (sheetsUniform s) (Configured.publicNodes s) =
      withSheetsError s (atNode (uniform s) (Configured.publicNodes s)) :=
  PathBudget.withSheets_atNode s (uniform s) (Configured.publicNodes s)

/-- The same fit implication and pointwise split hold on the full sheet tree. -/
theorem sheets_split (i : Instance s) (a : Auxiliary) (off : s.placement.integer = none) :
    Split (Fits (ResumeCycles.localTail i).uniform (PublicRows.later (AdmittedShape.replay i a)))
      (sheetsUniform s) (Configured.publicNodes s)
      (withSheetsError s (along (WireShape.spec_eq i) (localRate i a))) := by
  obtain ⟨fit, rate⟩ := public_noM i a off
  exact ⟨fit, (sheets_atNode s).trans
    (congrArg (withSheetsError s (rest := WireShape.spec s)) rate)⟩

private theorem path_along (i : Instance s) (a : Auxiliary) (off : s.placement.integer = none)
    (tail : Fits (ResumeCycles.localTail i).uniform (PublicRows.later (AdmittedShape.replay i a)))
    {p : OracleProtocolSpec} (eq : p = WireShape.localWire i) (path : Path (withSheetsSpec s p)) :
    (∑ c ∈ challengeNodesOn oracleRoles _ path, withSheetsError s (along eq (localRate i a)) c) ≤
      Configured.publicError s := by
  subst p
  exact BudgetSlots.withSheets_noM i a off (ResumeCycles.localTail i).uniform
    (WireShape.localWireUniform i).uniform tail path

/-- The bound for every typed path uses the shape's lookup, including paths
that stop at a malformed load or store response. -/
theorem withSheets_noM (i : Instance s) (a : Auxiliary) (off : s.placement.integer = none)
    (tail : Fits (ResumeCycles.localTail i).uniform (PublicRows.later (AdmittedShape.replay i a)))
    (path : Path (withSheetsSpec s (WireShape.spec s))) :
    (∑ c ∈ challengeNodesOn oracleRoles _ path,
      withSheetsError s (atNode (uniform s) (Configured.publicNodes s)) c) ≤
      Configured.publicError s := by
  rw [(public_noM i a off).2]
  exact path_along i a off tail (WireShape.spec_eq i) path

theorem sheets_path_le (i : Instance s) (a : Auxiliary) (off : s.placement.integer = none)
    (tail : Fits (ResumeCycles.localTail i).uniform (PublicRows.later (AdmittedShape.replay i a)))
    (path : Path (withSheetsSpec s (WireShape.spec s))) :
    (∑ c ∈ challengeNodesOn oracleRoles _ path,
      atNode (sheetsUniform s) (Configured.publicNodes s) c) ≤ Configured.publicError s := by
  rw [sheets_atNode]
  exact withSheets_noM i a off tail path

/-- An empty shape has just the initial sheet message and a terminal child.
No instance or auxiliary index is needed. -/
theorem empty (h : ¬ Nonempty (Instance s)) :
    Fits (uniform s) (Configured.publicNodes s) ∧
    Fits (sheetsUniform s) (Configured.publicNodes s) ∧ Configured.publicError s = 0 := by
  have fit : Fits (uniform s) (Configured.publicNodes s) :=
    (reindex (WireShape.spec_empty h) (uniform s) .done (Configured.publicNodes s)).1.mpr trivial
  exact ⟨fit, fit, Configured.publicError_empty h⟩

theorem withSheets_empty (h : ¬ Nonempty (Instance s))
    (path : Path (withSheetsSpec s (WireShape.spec s))) :
    (∑ c ∈ challengeNodesOn oracleRoles _ path,
      withSheetsError s (atNode (uniform s) (Configured.publicNodes s)) c) = 0 := by
  have bound := PathBudget.withSheets_path_le s (uniform s) (Configured.publicNodes s)
    (empty h).1 path
  exact le_antisymm (bound.trans (Configured.publicError_empty h).le) bot_le

end BinaryJoltQed.Piop.Composition.Epoch1.WireBudget
