import BinaryJoltQed.Piop.Composition.Configured.Proofs.Base.Links

/-!
# The cycle host with a live gather

These lemmas prove that the cycle host with a live gather preserves the oracle and reports the
native and link openings at one point.
-/

namespace BinaryJoltQed.Piop.Composition.Configured

section

open Interactive Interaction OracleComp Router Verifier.Transcript Integer.Bridge Reduce.Ports
open Integer.Bridge.AdapterProofs
open private forall_append pass_phase from BinaryJoltQed.Piop.Integer.Bridge.Proofs.Bridge.Adapter

attribute [local instance] SpartanOuter.fieldComparison SpartanOuter.lawfulFieldComparison

variable {shape : Spec.Shape} {inst : Spec.Instance shape} {bundle : OracleBundle}

/-- The live router uses the admitted geometry and reads the original straddle records. -/
private theorem live_router_terminal {admitted : Verifier.Admitted}
    {table : Reduce.Cycles.TableView admitted bundle} {geometry : PortGeometry}
    (native : Memory.Bytecode.NativeConfiguration admitted) (trace : bundle.Data → BitTable admitted)
    (scope : shape.configuration.InScope = true) (rows : NativeRows inst native)
    (read : bundle.Data → Witness shape) (records : bundle.Data → List Rv64i.StraddleRecord)
    (decoded : records = inst.decodeStraddle ∘ read)
    (input : Cycles.Input admitted) (placement : PortPlacement geometry table)
    (selected : geometry = PortGeometry.ofAdmitted inst.admitted) :
    let base := nativeRouter (bundle := bundle) native trace records input geometry placement.tables true
    base.OutputContract ∧ base.batch.toMemberBatch.HonestOpenings ∧
      base.batch.toMemberBatch.TerminalAgrees := by
  subst geometry records
  exact router_terminal native trace scope rows read input placement true

variable (view : BridgeView bundle)
  (placement : PortPlacement (portGeometry inst view.straddleLoad view.straddleStore)
    (committedTable view))
  (coverage : CoverageOutput view.logRecords view.sourceCount view.registration.endpointCount)
  (record : SlotRecord view) (reads : List BridgeRead) (data : bundle.Data)

-- Comparing the two nested batches expands dependent projections through the empty port batch.
set_option maxHeartbeats 600000 in
/-- The advice opening adds no input sum, and the empty port batch adds no members. -/
private theorem live_router_input :
    let host := gatherHost inst view placement coverage record reads
    let base := withoutGather view.bytecode view.trace view.straddles placement record.projectInput
    ((), data) ∈ Cycles.configuredInputLanguage host.phase base none →
      ((), data) ∈ Cycles.configuredInputLanguage host.phase host.withoutGather none := by
  intro host base valid
  refine (pass_phase host.withoutGather base rfl rfl (fun _ => True) data ?_ ()).mpr ⟨valid, trivial⟩
  intro linked
  let P (a : F128) (m : Cycles.CycleMember view.admitted bundle) :=
    ((a, Cycles.FixedCycleCoordinates.initial view.admitted), data) ∈
      m.toSummand.language ![0, 1] view.logT
  let native := host.native.batch
  let ports := host.ports
  let links := host.straddles
  let pending := host.native.pendingLinks record.projectInput.slotPoint linked.links data
  change ((∀ i, P (Fin.append (Fin.append (native.claim linked) (ports.claim linked))
      (links.claim linked) i) (Fin.append (Fin.append (native.member linked) (ports.member linked))
      (links.member linked) i)) ∧ pending) ↔
    ((∀ i, P (Fin.append (native.claim linked) (links.claim linked) i)
      (Fin.append (native.member linked) (links.member linked) i)) ∧ pending) ∧ True
  erw [forall_append P, forall_append P, forall_append P]
  have empty : ∀ i, P (ports.claim linked i) (ports.member linked i) := fun i => Fin.elim0 i
  constructor
  · rintro ⟨⟨⟨routers, _⟩, straddles⟩, targets⟩
    exact ⟨⟨⟨routers, straddles⟩, targets⟩, trivial⟩
  · rintro ⟨⟨⟨routers, straddles⟩, targets⟩, _⟩
    exact ⟨⟨⟨routers, empty⟩, straddles⟩, targets⟩

-- The output keeps the typed gather values, native router cells and occupied links in one pair.
set_option maxHeartbeats 850000 in
/-- The cycle host preserves the oracle and reports the native and link openings at one point. -/
theorem gather_cycles_complete (live : LivePlan inst) {read : bundle.Data → Witness shape}
    (matched : live.Matches read view) (scope : shape.configuration.InScope = true)
    (ordered : ReadPlanMatches view reads.get)
    (slots : Slots.Output ⟨view.logT⟩)
    (reported : (slots, data) ∈ Slots.outputLanguage (Slots.NativeRouting.configured
      (machineTables (bundle := bundle) view.bytecode view.trace view.straddles) view.straddleLoad))
    (projected : record.projectInput = ⟨slots.input.cyclePoint, slots.claims.slotPoint,
      fun index => slots.claims.folds (Cycles.memberCatalogueRouter index)⟩) :
    let host := gatherHost inst view placement coverage record reads
    (record.pending, data) ∈ pendingLanguage view host.weights →
    host.native.familyHolds () data →
    ∀ o ∈ support ((host.run ()).jointRunAux () data true),
      o.2.2 = some o.2.1.1 ∧ o.2.1.1.2 = data ∧
      (o.2.1.1.1, data) ∈ Cycles.configuredOutputLanguage host.configured none ∧
      ∃ (linked : Cycles.LinkedStatement Unit host.phase) (point : Fin view.logT → F128)
          (values : host.Values),
        o.2.1.1.1 = host.batch.output linked point
          ((host.native.batch.openingAt linked point data, (), values),
            host.straddles.openingAt linked point data) ∧
        host.native.pendingLinks record.projectInput.slotPoint linked.links data := by
  intro host pending families o ho
  have agree := gather_openings live view matched placement coverage record reads ordered
  obtain ⟨contract, honest, terminal⟩ := live_router_terminal view.bytecode view.trace scope
    matched.native read view.straddles matched.records record.projectInput placement
    (live.geometry_eq matched)
  obtain ⟨_, terms, openings, inputs⟩ := AdapterProofs.configured_cycle_adapter host agree
    contract terminal honest (fun _ _ _ _ _ i => Fin.elim0 i) (fun _ _ _ => trivial)
  have initial : ((), data) ∈ Cycles.configuredInputLanguage host.phase host.configured none := by
    refine (inputs () data).mpr ⟨live_router_input view placement coverage record reads data ?_,
      pending⟩
    change (withoutGather view.bytecode view.trace view.straddles placement
      record.projectInput).familyHolds () data at families
    rw [projected] at families ⊢
    have valid := Configured.withoutGather_input (bundle := bundle)
      (geometry := portGeometry inst view.straddleLoad view.straddleStore)
      (view := committedTable view) view.bytecode view.trace view.straddles placement slots data
      reported
    exact valid families
  obtain ⟨accepted, kept, valid, linked, point, opening, built, targets⟩ :=
    cycle_report_complete host.configured terms openings data ((), data) () ⟨initial, rfl⟩ o ho
  change (o.2.1.1.1, o.2.1.1.2) ∈ host.batch.outputClaims at valid
  rw [built, kept] at valid
  refine ⟨accepted, kept, ?_, linked, point, opening.1.2.2, ?_, targets⟩
  · rw [built]
    exact ⟨valid, targets⟩
  · have native : opening.1.1 = host.native.batch.openingAt linked point data := valid.1.1
    have links : opening.2 = host.straddles.openingAt linked point data := valid.2
    exact built.trans (congrArg (host.batch.output linked point)
      (Prod.ext (Prod.ext native (Prod.ext (show opening.1.2.1 = () from rfl) rfl)) links))

end

end BinaryJoltQed.Piop.Composition.Configured
