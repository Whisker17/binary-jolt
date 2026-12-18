import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Flow
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Schedule
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.Statements

/-!
# Gather openings in the live integer bridge

The preparation challenge checks both the record sum and the folded reads. Its input
language identifies the pushed weights at the cycle point without interpreting the
integer advice. The verifier's schedule charges this draw at the pointer certificate.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Configured

open Interactive Interaction Hosted Integer Integer.Bridge Ledger Verifier.Transcript
open private BinaryJoltQed.Piop.Composition.Configured.LivePlan.height_eq from BinaryJoltQed.Piop.Composition.Configured.Proofs.Schedule
open private pointer_nonempty pointer_losses shared_charge from
  BinaryJoltQed.Piop.Ledger.Proofs.Statements
open private endpoint_live gather_on_live from BinaryJoltQed.Piop.Integer.Bridge.Proofs.Configured
open private pushed_at_point from BinaryJoltQed.Piop.Integer.Bridge.Proofs.Statements

variable {shape : Spec.Shape} {inst : Spec.Instance shape} {O : OracleBundle}
  {view : BridgeView O} {read : O.Data → Witness shape}

/-- The gather outputs agree with the pushed weights and the bit reads of the view. -/
def GatherFacts (host : CycleHost O) (out : host.Output) (d : O.Data) : Prop :=
  (∀ source, (host.projectInput out).pushed source = multilinearAt
    (host.cyclePoint out) (atBitPoint (host.bitPoint out)
      (pushedWeightTable host.view (host.weights source) d))) ∧
  ∀ i, (host.projectInput out).reads i = readValue host.view d (host.bitPoint out)
    (host.cyclePoint out) (host.reads i)

private theorem gather_of_prepared (host : CycleHost O) (out : host.Output) (d : O.Data)
    (cert : PointerCertificateView host.view)
    (prepared : (host.projectInput out, d) ∈ recordPreparationInputLanguage host.view cert
      host.weights (host.bitPoint out) (host.cyclePoint out) host.reads) : GatherFacts host out d :=
  ⟨fun i => (prepared.1 i).trans (pushed_at_point host.view cert d _ _ _
    (gather_on_live host.view host.membershipPoint host.coefficients (endpoint_live host.view) i)).symm,
    prepared.2.2.1⟩

/-- The placement fixes the record height and digit widths for all reserved M classes.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::m_blocks` -/
private theorem LivePlan.bridge_size (live : LivePlan inst)
    (matched : live.Matches read view) (certificate : PointerCertificateView view) :
    ∃ b, (ScheduleInputs.ofShape shape).bridge = some b ∧
      view.logRecords = b.logRecords ∧ certificate.digitCount = b.widths.length := by
  let blocks := (shape.bitzPlan.map fun plan =>
    (plan.boundLayout (shape.header 0).integerCapacity
      (shape.header 0).integerCount).classBlocks).getD []
  refine ⟨bridgePlan shape.logT live.integer blocks, ?_, ?_, ?_⟩
  · simp only [ScheduleInputs.ofShape, live.placed, Option.map_some]
    rfl
  · have height := view.registration.placement.height
    rw [matched.commitment.ranks, BinaryJoltQed.Piop.Composition.Configured.LivePlan.height_eq live] at height
    exact height
  · have digits := congrArg List.length matched.digits
    rw [List.length_ofFn] at digits
    exact digits

/-- The record reduction of a matched bridge has the degrees of the scheduled bridge plan. -/
theorem LivePlan.bridge_degrees (live : LivePlan inst) (matched : live.Matches read view)
    (certificate : PointerCertificateView view) :
    [List.ofFn (recordShape view certificate).degrees] =
      (ScheduleInputs.ofShape shape).bridge.toList.map BridgePlan.degrees := by
  obtain ⟨b, plan, height, digits⟩ := live.bridge_size matched certificate
  simp [plan, recordShape, BridgePlan.degrees, List.ofFn_const, height, digits]

private theorem LivePlan.pointer_cost (live : LivePlan inst) (matched : live.Matches read view)
    (cert : PointerCertificateView view) (n : ℕ)
    (node : ChallengeNode oracleRoles (sharedRecordProtocolSpec view cert n)) :
    recordPreparationRbrError view cert n node =
      bridgeCharge shape (recordPhaseId view cert n node) := by
  obtain ⟨b, plan, height, digits⟩ := live.bridge_size matched cert
  obtain ⟨sources, mirrors⟩ := pointer_nonempty (certificate := cert) plan digits
  change nodeError (view.logRecords + 3) = bridgeCharge shape (some (bridgeId .pointerCertificate))
  rw [height, shared_charge plan (pointer_losses sources mirrors).2]

/-- The coverage batch proves the claim whenever every continuation after it proves the claim. -/
theorem bridge_coverage (view : BridgeView O) (d : O.Data) (P : Prop)
    (rest : CoverageOutput view.logRecords view.sourceCount view.registration.endpointCount →
      Batches O)
    (tail : ∀ cov, (rest cov).Proves shape d P) :
    (Batches.applyBatch (coverageProtocol view) view.registration.endpointValues
      (coveragePhaseId view.logRecords view.registration.endpointCount) rest).Proves shape d P := by
  refine Batches.proves_step (M := fun _ => P) (.direct fun _ h => h.2) ?_
  intro tr
  exact tail _

/-- The record preparation batch proves the claim whenever every continuation after it proves
the claim. -/
theorem bridge_records (host : CycleHost O) (out : host.Output) (d : O.Data)
    (cert : PointerCertificateView host.view) (live : LivePlan inst)
    (matched : live.Matches read host.view) (P : Prop)
    (rest : RecordPreparationInput host.view.sourceCount host.readCount ×
      RecordPreparation host.view cert host.readCount → Batches O)
    (tail : ∀ prep, (rest prep).Proves shape d
      ((prep,d) ∈ recordPreparationOutputLanguage host.view cert host.weights
        (host.bitPoint out) (host.cyclePoint out) host.reads ∧ P)) :
    (Batches.applyBatch (prepareSharedRecords host.view cert (host.cyclePoint out) host.readCount)
      (host.projectInput out) (recordPhaseId host.view cert host.readCount) rest).Proves shape d
      (GatherFacts host out d ∧ P) := by
  apply Batches.Proves.and
  · refine Batches.Proves.mono ?_ (gather_of_prepared host out d cert)
    refine Batches.proves_apply (prepareRecords_round_by_round_sound host.view cert host.weights
      (host.bitPoint out) (host.cyclePoint out) host.reads)
      (fun node => (live.pointer_cost matched cert _ node).le) ?_
    intro tr
    exact (tail _).mono And.left
  · refine Batches.proves_step (M := fun _ => P) (.direct fun _ h => h.2) ?_
    intro tr
    exact (tail _).mono And.right

end BinaryJoltQed.Piop.Composition.Configured
