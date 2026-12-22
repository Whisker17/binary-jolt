import BinaryJoltQed.Piop.Composition.Proofs.Reduction.CoreMatching
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.Prices

/-!
# Soundness of the crossing key phase

For a fixed statement and oracle datum the challenge event keeps the five
router claims, the conditional join and matching at the sampled vector. The
prover then supplies all targets. Core membership includes pending at those
targets, so it implies the same event regardless of the response.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.Native

open scoped ENNReal
open Interactive Interaction OracleComp Verifier Verifier.Transcript Router.Cycles
open Ledger Ledger.Epoch1
open Reduce.Cycles (TableView)

variable {admitted : Admitted} {oracles : ConfiguredOracles admitted}

-- Keep the phase abstract until the split so that the statement, batch and
-- matching predicate all specialize to the same draw and target types.
private theorem sound_of_matching {S : Type} {phase : Option LinkPhase}
    (batch : NativeConfiguration admitted oracles S phase)
    (fixed : S → oracles.bundle.Data → Prop)
    (matching : S → oracles.bundle.Data → (Fin (linkDrawCount phase) → F128) → Prop)
    (error : ℝ≥0∞)
    (project : ∀ linked data, (linked, data) ∈ configuredCoreInputLanguage batch none →
      fixed linked.statement data ∧ matching linked.statement data linked.links.draws)
    (rebuild : ∀ statement data, fixed statement data → (∀ x, matching statement data x) →
      (statement, data) ∈ configuredInputLanguage phase batch none)
    (bound : ∀ statement data, (∃ witness, ¬ matching statement data witness) →
      Pr{let x ← $ᵗ (Fin (linkDrawCount phase) → F128)}[matching statement data x] ≤ error) :
    LinkPhaseSound error phase batch none := by
  cases phase with
  | none => trivial
  | some phase =>
    rw [LinkPhaseSound]
    refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _
      fun ⟨statement, data⟩ bad => ?_
    let good := fun x : Fin phase.draws → F128 =>
      fixed statement data ∧ matching statement data x
    refine .oracleChallenge good (fun _ => ?_) fun draws => .messageKeep fun targets =>
      .done fun failed accepted => failed ?_
    · change Pr{let x ← $ᵗ (Fin phase.draws → F128)}[good x] ≤ error
      by_cases holds : fixed statement data
      · have discrepancy : ¬ ∀ x, matching statement data x :=
          fun allDraws => bad (rebuild statement data holds allDraws)
        exact (prEvent_mono _ _ _ fun _ h => h.2).trans
          (bound statement data (not_forall.mp discrepancy))
      · exact (prEvent_eq_zero_of_forall_not _ _ fun _ h => holds h.1).trans_le bot_le
    · erw [Choreo.oracleVerifier_validAcceptance_iff] at accepted
      exact project (LinkedInput.mk statement draws targets) data accepted.2

/-- The checked native configuration charges the full link vector once, at the
ledger loss of the occupied families. The quantitative premise concerns only
matching on a fresh uniform vector given a counterexample at the same statement
and datum. With no link phase there is no challenge or target message.
`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::draw_links`,
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleDraws::draw_groups`,
`crates/binary-jolt-verifier/src/proof/router_cycle/stream.rs::CycleInputs::read`,
`crates/binary-jolt-verifier/src/grinding/phase.rs::loss` -/
theorem key_link_sound {view : TableView admitted oracles.bundle} {placement : Placement view}
    (plan : Native oracles placement) {shape : ReplayShape}
    (dims : CycleDimensions plan.host shape)
    (matching_bound : CycleDimensions plan.host shape →
      ∀ (statement : plan.Statement) (data : oracles.bundle.Data),
        (∃ witness, ¬ plan.source.KeyMatching statement data witness) →
        Pr{let x ← $ᵗ (Fin (linkDrawCount plan.host.phase) → F128)}[
          plan.source.KeyMatching statement data x] ≤ nodeError (phaseLoss shape.linkGroups)) :
    LinkPhaseSound (nodeError (phaseLoss shape.linkGroups)) plan.host.phase
      plan.source.checkedBatch.toNativeConfiguration none := by
  refine sound_of_matching (S := plan.Statement) plan.source.checkedBatch.toNativeConfiguration
    plan.KeyFixed plan.source.KeyMatching _ ?_ ?_ (matching_bound dims)
  · intro linked data core
    obtain ⟨fixed, _, matching⟩ := (plan.key_core_iff linked data).mp core
    exact ⟨fixed, matching⟩
  · intro statement data fixed allDraws
    exact (plan.key_input_iff statement data).mpr ⟨fixed, allDraws⟩

end BinaryJoltQed.Piop.Composition.Epoch1.Native
