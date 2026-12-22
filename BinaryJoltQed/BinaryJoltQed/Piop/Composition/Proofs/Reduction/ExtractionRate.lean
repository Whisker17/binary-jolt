import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.CompressedBudget
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.RouteCycles
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.StagedBind

/-!
# Extraction at the compressed sheet rate without an integer reservation

The public route is fixed before the commitment. The checked tree may use the
live cycles of the received sheets because the entire remaining evaluation
agrees on every pulled transcript. Only the local certificate for the sheet
identities is conditional. The path bound needs no such certificate.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.ExtractionRate

open scoped ENNReal
open Interactive Interaction PFunctor FreeM Verifier Verifier.Transcript
open Spec.Epoch1 (Shape Instance HaltingSailRun)
open Constraints.Run.Epoch1 (stepsOfSheets)
open CrossingRegistration
open CrossingRegistration.AdmittedShape (Auxiliary)
open Router.Slots (Checked Errors)
open Commitment (Bundle)
open CompressedBudget (localRate publicRate sheetRate)
open SheetExtraction (selectedRows)
open UnreservedVerifier (Route)
local notation "identitiesRelation" => SheetExtraction.identitiesRelation
local notation "remaining" => UnreservedVerifier.remaining
open private CrossingRegistration.uniform_tree from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.StagedBind

/-- Reindex a certificate along the wire used for the transcript. After
eliminating the cast, change the uniform witness and transfer both parts
of the leaf test on the very same play. -/
theorem checked_transport {O M : OracleBundle} {X : Type} {p q : OracleProtocolSpec}
    (eq : p = q) (u : Choreo.HasUniformChallenges p) (v : Choreo.HasUniformChallenges q)
    (target : Script O M X p) (source : Script O M X q) (d : O.Data)
    {state : Prop} {post : X → M.Data → Prop} {rate : Errors q}
    (same : ∀ tr, target.eval d tr = source.eval d (GroupedSlots.pull eq tr))
    (cert : @Checked O M X q v source d state post rate) :
    @Checked O M X p u target d state post (BudgetSlots.along eq rate) := by
  subst q
  change @Checked O M X p u target d state post rate
  have changed : @Checked O M X p u source d state post rate :=
    CrossingRegistration.uniform_tree (u := v) (v := u) cert
  obtain ⟨tree⟩ := changed
  refine ⟨tree.weaken (fun hn => hn) ?_⟩
  intro tr h
  change (∀ chk ∈ (target.eval d tr).1, chk.holds = true) ∧
    post (target.eval d tr).2.1 (target.eval d tr).2.2 at h
  rw [same tr] at h
  exact h

variable {s : Shape} (off : s.placement.integer = none) (route : Route)

/-- The remaining obligation ranges over all data, before any remaining
challenge. It retains the empty-front Advice implication when M is enabled. -/
def LocalIdentities (aux : Auxiliary) : Prop :=
  ∀ (i : Instance s) (d : (Bundle s).Data),
    @Checked (Bundle s) .empty Unit (RunSlots.localWire i) (RunSlots.uniform i)
      (RunSlots.run off i (RunSlots.routeAt i d.2)) d
      (identitiesRelation i d.2) (fun _ _ => True) (localRate i aux)

/-- Registration failures retain their ordered checks. Only the route used
for local analysis is asserted to agree with the live ranks. -/
theorem remaining_at (i : Instance s) (d : (Bundle s).Data)
    (tr : OracleTranscript (WireShape.spec s)) :
    (remaining off route i).eval d tr =
      (RunSlots.run off i (RunSlots.routeAt i d.2)).eval d (WireShape.pull i tr) ∧
    ∀ xs : Selections i.frame,
      CrossingWeight.Route (ResumeCycles.plan off i (RunSlots.routeAt i d.2) xs).source d.2 := by
  obtain ⟨same, live⟩ := RouteCycles.run_at off i route d (WireShape.pull i tr)
  exact ⟨(UnreservedVerifier.remaining_eval off route i d tr).trans same, live⟩

theorem checked_remaining (aux : Auxiliary) (i : Instance s) (d : (Bundle s).Data)
    (cert : @Checked (Bundle s) .empty Unit (RunSlots.localWire i) (RunSlots.uniform i)
      (RunSlots.run off i (RunSlots.routeAt i d.2)) d
      (identitiesRelation i d.2) (fun _ _ => True) (localRate i aux)) :
    Checked (remaining off route i) d (identitiesRelation i d.2)
      (fun _ _ => True) (publicRate s) := by
  rw [(CompressedBudget.public_budget i aux off).2]
  exact checked_transport (WireShape.spec_eq i) (WireShape.specUniform s) (RunSlots.uniform i)
    (remaining off route i) (RunSlots.run off i (RunSlots.routeAt i d.2)) d
    (fun tr => (remaining_at off route i d tr).1) cert

/-- The public verifier uses one price for all inputs and all sheet data. -/
theorem remaining_sound (aux : Auxiliary) (cert : LocalIdentities off aux) :
    (Choreo.oracleVerifier (remaining off route)).rbrSoundness
      {input | identitiesRelation input.1 input.2.2} Set.univ (publicRate s) := by
  rw [Choreo.rbrSoundness_iff_uniformDraw]
  refine Router.Slots.Checked.sound (s := remaining off route) ?_
  intro i d
  exact checked_remaining off route aux i d (cert i d)

/-- Extraction reads the first message even on rejection. The length
returned on a rejected play need not witness a halting run. -/
theorem extract_run (aux : Auxiliary) (cert : LocalIdentities off aux) :
    ∃ state : (Choreo.oracleVerifier (UnreservedVerifier.run off route)).KnowledgeStateFunction
        (fun input steps => HaltingSailRun input.1 steps) (fun _ _ _ (_ : Unit) => True),
      state.LocallyBounded ⟨Choreo.uniformDraw (UnreservedVerifier.spec s)⟩ (sheetRate s) ∧
      ∀ input tr, state.extractAlong input tr () =
        some (stepsOfSheets input.1.frame input.1.source (selectedRows input.1) tr.1) :=
  SheetExtraction.extract_run (remaining off route) (publicRate s) (remaining_sound off route aux cert)

theorem knowledge_sound (aux : Auxiliary) (cert : LocalIdentities off aux) :
    (Choreo.oracleVerifier (UnreservedVerifier.run off route)).rbrKnowledgeSoundness
      (fun input => HaltingSailRun input.1) (fun _ _ _ (_ : Unit) => True) (sheetRate s) := by
  obtain ⟨state, bounded, _⟩ := extract_run off route aux cert
  rw [Choreo.rbrKnowledgeSoundness_iff_uniformDraw,
    OracleVerifier.rbrKnowledgeSoundnessUsing_iff_exists_locallyBounded]
  exact ⟨state, bounded⟩

/-- No reader exists in this case, so the certificate family has no inputs. -/
theorem empty_local (h : ¬ Nonempty (Instance s)) (aux : Auxiliary) :
    LocalIdentities off aux :=
  fun i => (h ⟨i⟩).elim

theorem empty_knowledge (h : ¬ Nonempty (Instance s)) :
    (Choreo.oracleVerifier (UnreservedVerifier.run off route)).rbrKnowledgeSoundness
      (fun input => HaltingSailRun input.1) (fun _ _ _ (_ : Unit) => True) (sheetRate s) :=
  knowledge_sound off route ⟨⟨0, 0⟩, 0, []⟩ (empty_local off h _)

/-- The initial message is an oracle send and the empty tail is done. -/
theorem empty_challenges (h : ¬ Nonempty (Instance s)) :
    IsEmpty (ChallengeNode oracleRoles (UnreservedVerifier.spec s)) := by
  rw [UnreservedVerifier.spec, WireShape.spec_empty h]
  constructor
  rintro ⟨_ | ⟨⟨⟩, child⟩, hc⟩
  · exact nomatch hc
  · exact child.elim

theorem empty_path (h : ¬ Nonempty (Instance s)) (path : Path (UnreservedVerifier.spec s)) :
    (∑ c ∈ challengeNodesOn oracleRoles _ path, sheetRate s c) = 0 :=
  Finset.sum_eq_zero fun c _ => ((empty_challenges h).false c).elim

include off in
/-- The compressed ledger covers the sheet wire even when there is no
instance from which to construct a local price table. -/
theorem sheet_budget :
    PathBudget.Fits (WireBudget.sheetsUniform s) (RowBlocks.selected s).compressed ∧
    PathBudget.atNode (WireBudget.sheetsUniform s) (RowBlocks.selected s).compressed =
      sheetRate s := by
  by_cases h : Nonempty (Instance s)
  · obtain ⟨i⟩ := h
    obtain ⟨fit, paid, _⟩ := CompressedBudget.sheets i ⟨⟨0, 0⟩, 0, []⟩ off
    exact ⟨fit, paid⟩
  · refine ⟨(PathBudget.fits_iff _ _).mpr ?_, ?_⟩
    · exact fun c => ((empty_challenges h).false c).elim
    · funext c
      exact ((empty_challenges h).false c).elim

include off in
/-- Every path is bounded independently of extraction. The replay metadata
only instantiates the structural budget and contributes no sampler premise. -/
theorem sheet_path_le (path : Path (UnreservedVerifier.spec s)) :
    (∑ c ∈ challengeNodesOn oracleRoles _ path, sheetRate s c) ≤ Configured.publicError s := by
  by_cases h : Nonempty (Instance s)
  · obtain ⟨i⟩ := h
    have bound := CompressedBudget.sheet_path i ⟨⟨0, 0⟩, 0, []⟩ off path
    exact le_self_add.trans bound.2.2
  · exact (empty_path h path).le.trans (Configured.publicError_empty h).ge

end BinaryJoltQed.Piop.Composition.Epoch1.ExtractionRate
