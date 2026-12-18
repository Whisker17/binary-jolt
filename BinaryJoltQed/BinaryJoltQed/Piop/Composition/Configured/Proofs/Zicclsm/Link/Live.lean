import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Link.Early
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Bridge.Run
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Bridge.Gather
import BinaryJoltQed.Piop.Composition.Proofs.Header

/-!
# Routing with the M gather

The registered gather has the same terminal for either RAM report. Thus both
the corrected and ordinary cycle batches restrict the slot claims at the same
point. The ordinary batch returns the native folds and the pending integer
claim to the prefixed slot verifier.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Configured.LinkProof

open Interactive Router Reduce.Ports Verifier.Transcript Integer.Bridge Protocol
open Integer.Bridge.AdapterProofs
open private forall_append common_points gather_terminal from
  BinaryJoltQed.Piop.Integer.Bridge.Proofs.Bridge.Adapter
open private live_router_terminal from
  BinaryJoltQed.Piop.Composition.Configured.Proofs.Base.Router

variable {shape : Spec.Shape} {inst : Spec.Instance shape} {B : OracleBundle}
  (v : BridgeView B)
  (p : PortPlacement (portGeometry inst v.straddleLoad v.straddleStore) (committedTable v))
  (coverage : CoverageOutput v.logRecords v.sourceCount v.registration.endpointCount)
  (record : SlotRecord v) (reads : List BridgeRead)
  (live : LivePlan inst) {read : B.Data → Witness shape}
  (matched : live.Matches read v) (scope : shape.configuration.InScope = true)
  (ordered : ReadPlanMatches v reads.get)

set_option maxRecDepth 4096
set_option maxHeartbeats 800000

private def changed :
    Fin (gatherHost inst v p coverage record reads).gatherBatch.count → Cycles.CycleMember v.admitted B :=
  Fin.append (revised v.bytecode p v.trace v.straddles record.projectInput)
    (Fin.append (Fin.elim0 : Fin 0 → Cycles.CycleMember v.admitted B)
      ![(gatherHost inst v p coverage record reads).cycleMember ()])

private def changedClaims : Set ((gatherHost inst v p coverage record reads).Output × B.Data) :=
  {q | q.1.native.2.1 = adjust (routerValues v.bytecode v.trace v.straddles record.projectInput
    v.straddleLoad true v.straddleStore q.1.native.1 q.2)
    (overlap v.bytecode p v.trace record.projectInput q.2 q.1.native.1) ∧
    GatherFacts (gatherHost inst v p coverage record reads) q.1 q.2}

include matched scope ordered in
private theorem changed_terminal :
    let host := gatherHost inst v p coverage record reads
    (revisedBatch v.trace host.gatherBatch (changed v p coverage record reads)
      (changedClaims v p coverage record reads)).toMemberBatch.TerminalAgrees := by
  intro host l y op data valid
  obtain ⟨hv, hw, hr⟩ := valid
  obtain ⟨contract, _, terminal⟩ := live_router_terminal v.bytecode v.trace scope matched.native
    read v.straddles matched.records record.projectInput p (live.geometry_eq matched)
  let cells := routerValues v.bytecode v.trace v.straddles record.projectInput v.straddleLoad
    true v.straddleStore y data
  let z := overlap v.bytecode p v.trace record.projectInput data y
  change op.1 = adjust cells z at hv
  let P (a : F128) (m : Cycles.CycleMember v.admitted B) :=
    a = (m.poly (Cycles.FixedCycleCoordinates.initial v.admitted) data).eval y
  change ∀ i, P (host.gatherBatch.terminal l y op i) (changed v p coverage record reads i)
  unfold changed
  dsimp only [CycleHost.gatherBatch]
  apply (forall_append P _ _ _ _).mpr
  refine ⟨revised_terminal v.bytecode p v.trace v.straddles record.projectInput data y true op.1
    terminal hv, (forall_append P _ _ _ _).mpr ⟨fun i => Fin.elim0 i, ?_⟩⟩
  intro i
  rw [Fin.eq_zero i]
  have agree := gather_openings live v matched p coverage record reads ordered
  have native := (agree.2.1 l y cells data rfl).1
  obtain ⟨hbit, hcycle⟩ := common_points host contract l y op
  erw [hbit, hcycle] at hw hr
  change (host.gather ()).expectedFinalClaim ⟨y,op.2.2,List.ofFn y,op.1.expanded,[]⟩ =
    ((host.cycleMember ()).poly (Cycles.FixedCycleCoordinates.initial v.admitted) data).eval y
  rw [hv]
  exact (live.gather_ram v p coverage record reads matched y op.2.2 cells
    (cells.base.ramRead - z)).trans
    (gather_terminal host () data y op.2.2 _ agree.1 native hw hr)

include matched in
private theorem present : v.bytecode.configuration.adv = true := by
  rw [matched.native.2.2.1]
  have supported := live.valid.supported
  obtain ⟨hm, hz, hg, hk, hb⟩ := supported
  cases hc : shape.configuration.zicclsm <;>
    simp [Bytecode.Configuration.adv, Bytecode.Configuration.mask, hm, hz, hg, hk, hb, hc]

include matched scope ordered in
/-- The two router stages at every coverage output of the registered verifier. -/
theorem live_run (d : B.Data) (input : Slots.Input ⟨v.logT⟩) :
    LivePlan.RoutesGather v p reads d input coverage := by
  unfold LivePlan.RoutesGather
  intro g tables r count safe rest callback address
  let host := fun s => gatherHost inst v p coverage s reads
  let child := fun s => cycleRun v.trace (g := g) (host s).configured (rest s)
  let parent := Batches.applyBatch (slotsWithGather v r coverage) input
    (PhaseMap.hosted .routerSlots 2) child
  let w := gatherWeight v.registration v.live coverage.membershipPoint coverage.coefficients
  let passes (s : SlotRecord v) := (nativeSlots v s,d) ∈ Slots.outputLanguage r ∧
    (s.pending,d) ∈ pendingLanguage v w
  let Q := (input,d) ∈ Slots.inputLanguage r ∧ (coverage,d) ∈ coverageOutputLanguage v
  have geom : g = headerPorts shape := (live.geometry_eq matched).trans (header_ports inst)
  refine (pipeline v.bytecode p v.trace v.straddles d (fun s : SlotRecord v => s.projectInput)
    child parent passes Q safe ?_ ?_ ?_).mono (fun h => ⟨h.1.1, h.1.2, h.2⟩)
  · intro s
    let checked := gatherHost_stage v p coverage s reads live matched scope ordered
    have adv := present v live matched
    refine make_step v.bytecode p v.trace v.straddles d s.projectInput (host s).configured
      checked matched.native.1 geom (rest s) _ ?_ ?_ (fun bad => address bad s) ?_
    · intro ok
      obtain ⟨folds, _, pending⟩ := gatherHost_input_claims v p coverage s reads (nativeSlots v s)
        d (nativeSlots_project v s) ok
      exact ⟨folds, pending⟩
    · intro l y o
      apply (callback s l y o).mono
      rintro ⟨facts, mirror, gather⟩
      refine ⟨reports_of_output v.bytecode p v.trace v.straddles d s.projectInput l y
        o.1.1 o.2 facts mirror, ?_⟩
      intro hot decoded req
      obtain ⟨nv, op, pending⟩ := router_output v.bytecode p v.trace v.straddles d s.projectInput
        y l true o.1.1 o.2 count (fun _ => adv) hot decoded req facts
      exact ⟨⟨⟨nv, trivial, gather⟩, op⟩, pending⟩
    · intro hot decoded
      refine early_links v.bytecode p v.trace v.straddles s.projectInput d true
        (host s).gatherBatch (fun o => o.1) (changed v p coverage s reads)
        (changedClaims v p coverage s reads) matched.native.1 geom checked.contract
        (fun _ _ => rfl) (changed_terminal v p coverage s reads live matched scope ordered)
        (fun _ _ _ _ h => h.1) (rest s) ?_
      intro l y o
      apply (callback s l y o).mono
      rintro ⟨facts, _, gather⟩
      obtain ⟨nv, op, pending⟩ := adjusted_output v.bytecode p v.trace v.straddles s.projectInput
        d y l true o.1.1 o.2 count (fun _ => adv) hot decoded facts
      exact ⟨⟨nv, gather⟩, op, pending⟩
  · intro tail
    apply Batches.Proves.mono (gather_slots_run d (ι := Empty) (fun _ => 0)
      (fun _ _ => 0) (fun i => nomatch i) v r coverage input
      (Slots.configured_initial tables _) (Slots.configured_terminal tables _) child
      (fun s _ => (tail s).mono fun h => ⟨h.1, h.2, fun i => nomatch i⟩))
    exact fun h => ⟨h.1,h.2.1⟩
  · intro m q deg tail
    exact gather_restrict d v r coverage input q deg child (fun s _ => tail s)

end BinaryJoltQed.Piop.Composition.Configured.LinkProof
