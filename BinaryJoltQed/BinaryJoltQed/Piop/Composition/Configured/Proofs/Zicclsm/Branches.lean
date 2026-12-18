import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Outer
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Suffix
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Bridge.Run
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Front
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Sparse.Host

/-!
# The two integer census branches

For a live plan the registered coverage and advice endpoints determine the physical
sparse outputs. Both branches then check the same native lane equations and one-hot
digits, together with agreement at every decoded straddle record.
-/

noncomputable section
namespace BinaryJoltQed.Piop.Composition.Configured

open Interactive Interaction Protocol Hosted Integer Integer.Records Integer.Bridge
open Verifier.Transcript Reduce.Ports Reduce.Cycles Router
open private LivePlan.members_represent from BinaryJoltQed.Piop.Composition.Configured.Proofs.Sources

variable {s : Spec.Shape} {inst : Spec.Instance s} {B : OracleBundle}

def CrossingFacts (inst : Spec.Instance s) (w : Witness s) : Prop :=
  (∀ i j, Tables.laneResidual Encoding.theta
    (Constraints.Run.routedWitness inst.admitted.widths (traceBits w) (inst.decodeStraddle w)
      (publicRows inst) (routes inst)) i j = 0) ∧
    ChunksOneHot inst.admitted.widths (traceBits w) ∧ LivePlan.Agreement inst w

namespace LivePlan

variable (live : LivePlan inst)

def RoutesAll :=
  ∀ {O : OracleBundle} {read : O.Data → Witness s} (view : BridgeView O)
    (p : PortPlacement (portGeometry inst view.straddleLoad view.straddleStore)
      (committedTable view)) (reads : List BridgeRead)
    (_ : live.Matches read view) (_ : ReadPlanMatches view reads.get)
    (d : O.Data) (input : Slots.Input ⟨view.logT⟩) coverage,
    RoutesGather view p reads d input coverage

set_option maxRecDepth 4096 in
set_option maxHeartbeats 1200000 in
private theorem outer_bridge (routesOk : live.RoutesAll) {read : B.Data → Witness s}
    (view : BridgeView B) (matched : live.Matches read view) (certificate : PointerCertificateView view)
    (extend : B.Data → live.front.stage.extended.Data) (split : live.front.stage.Split)
    (prologue : SparseOutput Unit (live.front.stage.sparseShape split).drawCount)
    (opening : ∀ view : BridgeView B,
      HostOutput (outerShape view.logT) (live.members split prologue).shapes →
        LastOpening (committedTable view))
    (d : B.Data) (ok : ∀ result, AccessCorrect (opening view result))
    (opens : ∀ result, (opening view result).Holds d → ∀ pending, live.front.stage.pendingOpening
        (nativeShape := outerShape view.logT) split (live.members split prologue) result =
          some pending → pending.Holds (extend d).2) :
    (live.outerWithBridge view matched certificate extend split prologue opening).Proves s d
      (CrossingFacts inst (read d)) := by
  unfold outerWithBridge
  extract_lets placement batch tables
  let stage := live.front.stage
  let draws := (stage.prologueOutput split prologue).2
  let cols := PhysicalSparse.columns view live.physical d
  have rep := LivePlan.members_represent live split prologue
  obtain ⟨ms, same, terms, reported⟩ :=
    PhysicalSparse.members stage split (extend d) draws batch rep cols B
  let P := ChunksOneHot view.admitted.widths (fieldTable (view.trace d)) ∧ Agreement inst (read d)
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
    have rectangles := port_rectangles (view := committedTable view) matched.native matched.sheets
      (live.geometry_eq matched)
    have reg := live.registered_matches matched order
    have ordered := Composition.LivePlan.registered_reads order
    let cert : PointerCertificateView order.registeredView :=
      ⟨certificate.ranks, certificate.ranks_eq, certificate.placed⟩
    have tail := live.prove_tail order.registeredView reg placement rectangles cert
      existsOrder.choose.reads claims (opening view result) d ordered (ok result)
    refine (live.registered_of_router order.registeredView placement cert existsOrder.choose.reads
      claims (opening view result) d reg rectangles input tail
      (routesOk order.registeredView placement existsOrder.choose.reads reg ordered d input)).mono ?_
    rintro ⟨covered, slot, hot, records, advice, valid⟩
    refine ⟨slot, reported (s := outerShape view.logT) result d ?_ (opens result valid),
      hot, records⟩
    refine PhysicalSparse.endpoints view live.physical d order covered ?_
      (PhysicalSparse.unrouted stage split draws batch (s := outerShape view.logT) result)
    intro c hc
    exact (advice _ (List.mem_map.mpr ⟨c,hc,rfl⟩)).symm
  · rintro ⟨lanes, hot, records⟩
    obtain ⟨h,l⟩ := StraddlePlacement.native_projection inst (read d) view.bytecode view.trace
      view.straddles d view.straddleLoad matched.native (matched.commitment.trace d)
      (congrFun matched.records d) matched.load hot lanes
    exact ⟨l,h,records⟩

theorem prove_batches (routesOk : live.RoutesAll) (w : Witness s) :
    live.batches.Proves s w (CrossingFacts inst w) := by
  refine live.front_proves w ?_
  intro bundle read extend split prologue opening x view same _ ok pending
  rw [← same]
  exact live.outer_bridge routesOk view (live.bridge_matches read)
    ⟨view.registration.placement.ranks, rfl, live.certificate_placed read⟩
    extend split prologue opening x ok pending

end LivePlan

end BinaryJoltQed.Piop.Composition.Configured
