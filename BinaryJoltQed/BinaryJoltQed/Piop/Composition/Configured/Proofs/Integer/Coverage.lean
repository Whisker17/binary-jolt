import BinaryJoltQed.Piop.Composition.Configured.Proofs.Integer.CycleResiduals

/-!
# Integer coverage at the outer exit

Without an M reservation the empty batches rule out advice rows. With a reservation
the verifier checks coverage before drawing the pointer challenges, even when the live
prefix is empty. The coverage and pointer checks share one certificate charge.
-/

namespace BinaryJoltQed.Piop.Composition.Configured.Coverage

open Interactive Interaction Protocol Hosted Integer Integer.Bridge Router Reduce.Ports
open Verifier.Transcript

variable {s : Spec.Shape} {inst : Spec.Instance s} {B : OracleBundle}

/-- For enabled M, only the reserved branch needs a proof from the arithmetic front.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::check_coverage` -/
theorem afterCommit_of_reserved (inst : Spec.Instance s) (scope : s.configuration.InScope = true)
    (enabled : s.configuration.m = true) (d : Witness s)
    (reserved : ∀ live : LivePlan inst, live.batches.Proves s d (IntegerIdentities inst d)) :
    (afterCommit inst scope).Proves s d (IntegerIdentities inst d) := by
  unfold afterCommit
  split
  · exact CycleResiduals.unreserved inst scope enabled ‹s.bitzPlan = none› d
  · exact reserved _

/-- The slot input and endpoints are separate parameters. `outer_exit` derives both
from the same outer report. The earlier claims include the advice tensors and the last
opening on this bundle.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
structure Facts (live : LivePlan inst) (read : B.Data → Witness s) (v : BridgeView B)
    (endpoints : MEndpoints) (input : Slots.Input ⟨v.logT⟩)
    (opening : LastOpening (committedTable v)) (d : B.Data) : Prop where
  covered : (v.registration.endpointValues, d) ∈ coverageInputLanguage v
  slot : (input, d) ∈ Slots.inputLanguage (Slots.NativeRouting.configured
    (machineTables (bundle := B) v.bytecode v.trace v.straddles) v.straddleLoad)
  hot : ChunksOneHot v.admitted.widths (fieldTable (v.trace d))
  agreement : LivePlan.Agreement inst (read d)
  earlier : live.earlier v endpoints opening d
  parity : ParityCoverage v d
  pointers : v.pointer.OneHot v.live d
  selected : BytecodeSelected v d
  bridge : live.front.packing.placement.BridgeHolds (read d)

/-- Membership holds at every live rank, including repeated records. -/
theorem Facts.membership {live : LivePlan inst} {read : B.Data → Witness s} {v : BridgeView B}
    {endpoints : MEndpoints} {input : Slots.Input ⟨v.logT⟩}
    {opening : LastOpening (committedTable v)} {d : B.Data}
    (facts : Facts live read v endpoints input opening d) : MembershipHolds v d :=
  facts.covered.2

set_option maxRecDepth 4096 in
/-- The continuation of `LivePlan.outerWithBridge` proves all the coverage facts
for each outer output. The memory tail handles address failure. Projecting the
committed bridge from the registered checks keeps the single certificate charge.
`crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream`,
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::prepare` -/
theorem outer_exit (live : LivePlan inst) {read : B.Data → Witness s}
    (view : BridgeView B) (matched : live.Matches read view)
    (certificate : PointerCertificateView view) (split : live.front.stage.Split)
    (prologue : Records.SparseOutput Unit (live.front.stage.sparseShape split).drawCount)
    (result : HostOutput (outerShape view.logT) (live.members split prologue).shapes)
    (opening : LastOpening (committedTable view)) (d : B.Data) (ok : AccessCorrect opening) :
    let placement := portPlacement matched.native (committedTable view) matched.sheets _
      (live.geometry_eq matched)
    let stage := live.front.stage
    let batch := live.members split prologue
    let endpoints := stage.endpoints (nativeShape := outerShape view.logT) split
      (stage.sparseShape split) (stage.prologueOutput split prologue).2 batch result
    let existsOrder := live.order_exists matched split prologue result
    let order := Classical.choice existsOrder.choose_spec.2.2
    let cert : PointerCertificateView order.registeredView :=
      ⟨certificate.ranks, certificate.ranks_eq, certificate.placed⟩
    let input := slotInput (domain := ⟨view.logT⟩) (shapes := batch.shapes) result
    (live.registered order.registeredView placement cert existsOrder.choose.reads
      endpoints input opening).Proves s d
        (Facts live read order.registeredView endpoints input opening d) := by
  intro placement stage batch endpoints existsOrder order cert input
  have reg := live.registered_matches matched order
  have ordered := Composition.LivePlan.registered_reads order
  have rectangles := port_rectangles (view := committedTable view) matched.native matched.sheets
    (live.geometry_eq matched)
  have tail := live.prove_tail order.registeredView reg placement rectangles cert
    existsOrder.choose.reads endpoints opening d ordered ok
  apply (CycleResiduals.registered live order.registeredView reg placement cert
    existsOrder.choose.reads endpoints opening d tail input rectangles ordered).mono
  rintro ⟨⟨covered, slot, hot, agreement, earlier⟩, parity, pointers⟩
  obtain ⟨selected, bridge⟩ := CycleResiduals.committed live order.registeredView reg d
    hot parity pointers covered.2
  exact ⟨covered, slot, hot, agreement, earlier, parity, pointers, selected, bridge⟩

end BinaryJoltQed.Piop.Composition.Configured.Coverage
