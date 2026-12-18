import BinaryJoltQed.Piop.Composition.Configured.Proofs.Base.ReadSound
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Shared.Router

/-!
# Base identities on the committed sheets

The slot and cycle restrictions recover the entry, halt, protection and output
checks before either draw. The outer lane equations and the decoded records
justify disjointness on the same sheets, even when the verifier opens an
auxiliary commitment.
-/

namespace BinaryJoltQed.Piop.Composition.Configured.BaseResiduals

open Interactive Interaction Protocol Hosted Integer Integer.Bridge
open Verifier.Transcript Reduce.Ports Router LinkProof
open private skip from BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Empty
open private LivePlan.members_represent from BinaryJoltQed.Piop.Composition.Configured.Proofs.Sources

variable {s : Spec.Shape} {inst : Spec.Instance s} {B : OracleBundle}

set_option maxRecDepth 4096
set_option maxHeartbeats 1200000

private theorem with_fact {b : Batches B} {d : B.Data} {P Q : Prop}
    (h : b.Proves s d P) (next : P → b.Proves s d Q) : b.Proves s d Q := by
  by_cases hp : P
  · exact next hp
  · exact h.mono fun p => (hp p).elim

/-- The native router checks the original sheets without a gather prefix.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
theorem unreserved (inst : Spec.Instance s) (scope : s.configuration.InScope = true)
    (empty : s.bitzPlan = none) (d : Witness s) :
    (emptyBatches inst scope).Proves s d (BaseIdentities inst d) := by
  refine with_fact (SharedRouter.native inst scope empty d) ?_
  rintro ⟨facts, lanes, routed, _⟩
  unfold emptyBatches
  extract_lets a n rows v g p trace tables load routing
  let P := Initial n (readHooks n p) (trace d) d
  refine Batches.Proves.mono (P := P) ?_ ?_
  · apply skip
    refine Batches.proves_step (M := fun _ => P) (.direct fun _ h => h.2) ?_
    rintro ⟨tau, tr⟩
    dsimp only [Choreo.eval]
    rw [Reduce.Cycles.host_data]
    apply skip
    refine native n (readHooks n p) d trace rows.1 (header_ports inst) routing _
      (fun u => withoutGather n trace inst.decodeStraddle p (project u))
      (fun u => (withoutGather_stage n trace (project u) scope rows id p).contract) _ ?_
    intro u _ l y o
    let r := routerClaims g (project u) y o.1 l o.2
    apply skip
    exact native_point inst scope (absence inst empty) d facts r rfl
      (by apply router_shared) routed.decoded
  · rintro ⟨halt, entry, protect, outputs⟩
    exact baseIdentities_of_residuals inst d n p trace inst.decodeStraddle d rows
      (original_trace rows.1 d) rfl rfl rfl (port_rectangles rows rfl rfl) (fun _ _ => rfl)
      routed.decoded routed.hot lanes halt entry routed.links routed.compared protect outputs

/-- With a reservation, restrict the same residuals through the prefixed slots
at every coverage output. The implication postpones the crossing premise until
the outer batch establishes the lane equations.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::prepare`,
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
theorem registered (live : LivePlan inst) {read : B.Data → Witness s}
    (v : BridgeView B) (matched : live.Matches read v)
    (p : PortPlacement (portGeometry inst v.straddleLoad v.straddleStore) (committedTable v))
    (rects : p.configured.placement.rects = s.placement.rects)
    (cert : PointerCertificateView v) (reads : List BridgeRead) (endpoints : MEndpoints)
    (opening : LastOpening (committedTable v)) (d : B.Data) (input : Slots.Input ⟨v.logT⟩)
    (ordered : ReadPlanMatches v reads.get) (ok : AccessCorrect opening) :
    (live.registered v p cert reads endpoints input opening).Proves s d
      (SharedRouter.RegistrationFacts live v endpoints opening d input read ∧
        Routed v.bytecode p v.trace v.straddles d ∧
        (CrossingFacts inst (read d) → Initial v.bytecode (readHooks v.bytecode p) (v.trace d) d)) := by
  have h := SharedRouter.gather live v p cert reads endpoints opening d matched rects input ordered ok
  refine with_fact h ?_
  rintro ⟨reg, routed, _⟩
  by_cases facts : CrossingFacts inst (read d)
  · refine Batches.Proves.mono (P := Initial v.bytecode (readHooks v.bytecode p) (v.trace d) d)
      ?_ (fun checked => ⟨reg, routed, fun _ => checked⟩)
    unfold LivePlan.registered
    apply bridge_coverage
    intro cov
    refine gather v.bytecode (readHooks v.bytecode p) d v.trace matched.native.1
      ((live.geometry_eq matched).trans (header_ports inst)) v _ cov input
      (fun u => (gatherHost inst v p cov u reads).configured)
      (fun u => (gatherHost_stage v p cov u reads live matched live.scope ordered).contract)
      (live.afterCycles v p cert reads endpoints opening cov) ?_
    intro u _
    exact gather_point live v matched p rects cert reads endpoints opening d ordered ok
      facts routed.decoded cov u
  · exact h.mono fun _ => ⟨reg, routed, fun f => (facts f).elim⟩

private theorem outer_base (live : LivePlan inst) {read : B.Data → Witness s}
    (view : BridgeView B) (matched : live.Matches read view) (certificate : PointerCertificateView view)
    (extend : B.Data → live.front.stage.extended.Data) (split : live.front.stage.Split)
    (prologue : Records.SparseOutput Unit (live.front.stage.sparseShape split).drawCount)
    (opening : ∀ view : BridgeView B,
      HostOutput (outerShape view.logT) (live.members split prologue).shapes →
        LastOpening (committedTable view))
    (d : B.Data) (ok : ∀ result, AccessCorrect (opening view result))
    (opens : ∀ result, (opening view result).Holds d → ∀ pending, live.front.stage.pendingOpening
        (nativeShape := outerShape view.logT) split (live.members split prologue) result =
          some pending → pending.Holds (extend d).2) :
    (live.outerWithBridge view matched certificate extend split prologue opening).Proves s d
      (BaseIdentities inst (read d)) := by
  unfold LivePlan.outerWithBridge
  extract_lets p batch tables
  let stage := live.front.stage
  let draws := (stage.prologueOutput split prologue).2
  have rep := LivePlan.members_represent live split prologue
  obtain ⟨ms, same, terms, reported⟩ := PhysicalSparse.members stage split (extend d) draws batch
    rep (PhysicalSparse.columns view live.physical d) B
  have rects := port_rectangles (view := committedTable view) matched.native matched.sheets
    (live.geometry_eq matched)
  let P := LivePlan.Agreement inst (read d) ∧ Routed view.bytecode p view.trace view.straddles d ∧
    (CrossingFacts inst (read d) → Initial view.bytecode (readHooks view.bytecode p) (view.trace d) d)
  refine (proves_outer tables view.straddleLoad d
    (projectMembers (bundle := B) (extended := stage.extended) extend batch.members) ms batch.claims
    same (fun _ => terms _) (fun i => (rep.1 i).1) matched.native.1
    (live.outer_degrees split prologue matched.native.1) _ P ?_).mono ?_
  · intro result
    let existsOrder := live.order_exists matched split prologue result
    let order := Classical.choice existsOrder.choose_spec.2.2
    let claims := stage.endpoints (nativeShape := outerShape view.logT) split
      (stage.sparseShape split) draws batch result
    let input := slotInput (domain := ⟨view.logT⟩) (shapes := batch.shapes) result
    let cert : PointerCertificateView order.registeredView :=
      ⟨certificate.ranks, certificate.ranks_eq, certificate.placed⟩
    refine (registered live order.registeredView (live.registered_matches matched order) p rects
      cert existsOrder.choose.reads claims (opening view result) d input
      (Composition.LivePlan.registered_reads order) (ok result)).mono ?_
    rintro ⟨⟨covered, slot, _, agreement, advice, valid⟩, routed, check⟩
    refine ⟨slot, reported (s := outerShape view.logT) result d ?_ (opens result valid),
      agreement, routed, check⟩
    refine PhysicalSparse.endpoints view live.physical d order covered ?_
      (PhysicalSparse.unrouted stage split draws batch (s := outerShape view.logT) result)
    intro c hc
    exact (advice _ (List.mem_map.mpr ⟨c,hc,rfl⟩)).symm
  · rintro ⟨lanes, agreement, routed, check⟩
    obtain ⟨hot, projected⟩ := StraddlePlacement.native_projection inst (read d) view.bytecode
      view.trace view.straddles d view.straddleLoad matched.native (matched.commitment.trace d)
      (congrFun matched.records d) matched.load routed.hot lanes
    obtain ⟨halt, entry, protect, outputs⟩ := check ⟨projected, hot, agreement⟩
    exact baseIdentities_of_residuals inst (read d) view.bytecode p view.trace view.straddles d
      matched.native (matched.commitment.trace d) (congrFun matched.records d)
      (live.geometry_eq matched) matched.sheets rects
      (fun j z => congrArg Records.boolField (matched.cells d j z))
      routed.decoded routed.hot lanes halt entry routed.links routed.compared protect outputs

/-- The batches after commitment prove the base identities for arbitrary sheets.
The single-level branch opens the original sheets. At multiple levels the same
outer report fixes the pending opening of the auxiliary commitment.
`crates/binary-jolt-verifier/src/verifier.rs::verify_body`,
`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` -/
theorem base_suffix (scope : s.configuration.InScope = true) (inst : Spec.Instance s)
    (d : Witness s) : (afterCommit inst scope).Proves s d (BaseIdentities inst d) := by
  unfold afterCommit
  split
  · exact unreserved inst scope ‹s.bitzPlan = none› d
  · rename_i plan selected
    extract_lets recovered integer sparse live
    refine live.front_proves d ?_
    intro bundle read extend split prologue opening x view same _ ok pending
    rw [← same]
    exact outer_base live view (live.bridge_matches read)
      ⟨view.registration.placement.ranks, rfl, live.certificate_placed read⟩
      extend split prologue opening x ok pending

end BinaryJoltQed.Piop.Composition.Configured.BaseResiduals
