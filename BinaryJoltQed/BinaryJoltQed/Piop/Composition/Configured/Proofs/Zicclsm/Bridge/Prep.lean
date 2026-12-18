import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Bridge.Tail
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Placement.Transfer

/-!
# Record preparation and registration on arbitrary sheets

The live router determines the common cycle and slot points of the gather. Record
preparation checks its readings at these points, and the reduction also authenticates
the original advice tensors and any pending auxiliary opening. The two registration
draws test exactly the membership and gather equations of the selected layout.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Configured

open Interactive Interaction Hosted Integer Integer.Bridge Ledger Verifier.Transcript
  Reduce.Ports Reduce.Cycles Memory Protocol Router
open private bridgeCharge_of_mem linear_loss nodeError_one
  from BinaryJoltQed.Piop.Ledger.Proofs.Statements

theorem selected_of_hot {a : Verifier.Admitted} {bits : BitTable a}
    (hot : ChunksOneHot a.widths (fieldTable bits)) :
    BytecodeRowSelected a.widths (fieldTable bits) := by
  intro j
  have h := Constraints.Run.hot_of_embed bits _ (fun _ _ => rfl) hot
  obtain ⟨k, fetch⟩ := bytecodeRowSelected_bytecodeIndex (R := F128) a.widths bits j
    (fun c hc => h j c (by simp [Layout.constraintChunks, hc]))
  exact ⟨⟨_, k⟩, fetch⟩

namespace LivePlan

open private bridge_size from BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Bridge

variable {shape : Spec.Shape} {inst : Spec.Instance shape} {O : OracleBundle}
  (live : LivePlan inst) (view : BridgeView O)
  (placement : PortPlacement (portGeometry inst view.straddleLoad view.straddleStore)
    (committedTable view))
  (cert : PointerCertificateView view) (reads : List BridgeRead) (endpoints : MEndpoints)
  (opening : LastOpening (committedTable view)) (d : O.Data)
  {read : O.Data → Witness shape} (matched : live.Matches read view)

include matched cert in
private theorem coverage_cost
    (node : ChallengeNode oracleRoles (coverageProtocolSpec view.logRecords
      view.registration.endpointCount)) :
    coverageRbrError view.logRecords view.registration.endpointCount node =
      bridgeCharge shape (coveragePhaseId view.logRecords view.registration.endpointCount node) := by
  obtain ⟨b, plan, height, _⟩ := bridge_size live matched cert
  rcases node with ⟨_ | ⟨_, _ | ⟨_, empty⟩⟩, _⟩
  · change nodeError view.logRecords =
      bridgeCharge shape (if view.logRecords = 0 then none else some (bridgeId .membership))
    rw [height]
    split
    · rename_i zero
      simp [zero, nodeError, bridgeCharge]
    · rename_i pos
      symm
      apply bridgeCharge_of_mem plan
        (phase := ⟨bridgeId .membership, "bridge.membership", .binary b.logRecords⟩)
      simp [coveragePhases, pos, drawPhases, bridgeId, binaryDraw]
  · change (Fintype.card F128 : ENNReal)⁻¹ = bridgeCharge shape (some (bridgeId .gather))
    rw [← nodeError_one]
    symm
    apply bridgeCharge_of_mem plan (phase := ⟨bridgeId .gather, "bridge.gather", .binary 1⟩)
    simp [coveragePhases, drawPhases, bridgeId, groupDraw, binaryDraw, linear_loss]
  · cases empty

include matched cert in
theorem coverage_valid (P : Prop)
    (rest : CoverageOutput view.logRecords view.sourceCount view.registration.endpointCount →
      Batches O)
    (tail : ∀ cov, (rest cov).Proves shape d ((cov,d) ∈ coverageOutputLanguage view ∧ P)) :
    (Batches.applyBatch (coverageProtocol view) view.registration.endpointValues
      (coveragePhaseId view.logRecords view.registration.endpointCount) rest).Proves shape d
      ((view.registration.endpointValues,d) ∈ coverageInputLanguage view ∧ P) := by
  apply Batches.Proves.and
  · refine Batches.proves_apply (coverage_round_by_round_sound view)
      (fun node => (coverage_cost live view cert matched node).le) ?_
    intro tr
    exact (tail _).mono And.left
  · exact bridge_coverage view d P rest fun cov => (tail cov).mono And.right

variable (coverage : CoverageOutput view.logRecords view.sourceCount view.registration.endpointCount)
  (record : SlotRecord view)

def afterCycles (out : (gatherHost inst view placement coverage record reads).batch.Out) :
    Batches O :=
  let g := portGeometry inst view.straddleLoad view.straddleStore
  let host := gatherHost inst view placement coverage record reads
  let router := routerClaims g record.projectInput out.2.2.1 out.1.native.2.1 out.2.1 out.2.2.2
  Batches.applyBatch (prepareSharedRecords view cert router.cycle reads.length)
    (host.projectInput out.1) (recordPhaseId view cert reads.length)
    (live.tail view placement cert reads endpoints opening host.weights router)

def earlier : Prop :=
  PortClaimsHold (committedTable view) d
    (endpoints.advice.map (live.physical.adviceClaim (committedTable view))) ∧ opening.Holds d

include matched in
theorem afterCycles_valid {failure : Prop}
    (sound : live.tailSound view placement cert reads endpoints opening d failure) :
    let host := gatherHost inst view placement coverage record reads
    let g := portGeometry inst view.straddleLoad view.straddleStore
    ∀ linked point op,
      let out := host.batch.output linked point op
      let router := routerClaims g record.projectInput out.2.2.1 out.1.native.2.1 out.2.1 out.2.2.2
      let suffix := live.afterCycles view placement cert reads endpoints opening coverage record out
      suffix.Proves shape d (MemoryFacts view.bytecode placement (view.trace d) (view.straddles d)
          d router ∧ RouterMirrors (view.trace d) router.slot router.cycle ∧ GatherFacts host out.1 d ∧
          live.earlier view endpoints opening d) ∧
        (failure → suffix.Proves shape d False) := by
  intro host g linked point op out router suffix
  have step := fun prepared => sound host.weights router prepared (by apply router_shared)
  constructor
  · let Q := MemoryFacts view.bytecode placement (view.trace d) (view.straddles d) d router ∧
      RouterMirrors (view.trace d) router.slot router.cycle ∧ live.earlier view endpoints opening d
    refine (bridge_records host out.1 d cert live matched Q
      (live.tail view placement cert reads endpoints opening host.weights router) ?_).mono
      (fun h => ⟨h.2.1, h.2.2.1, h.1, h.2.2.2⟩)
    intro prepared
    refine (step prepared).1 (live.earlier view endpoints opening d) ?_
    intro claims addr pointers tensors projected _ _ reduced
    exact ⟨fun c hc => reduced.integerClaims c (List.mem_append_right pointers hc), reduced.holds⟩
  · intro fail
    unfold suffix afterCycles
    refine Batches.proves_step (M := fun _ => False) (.direct fun _ h => h.2) ?_
    intro tr
    exact (step _).2 fail

end LivePlan

end BinaryJoltQed.Piop.Composition.Configured
