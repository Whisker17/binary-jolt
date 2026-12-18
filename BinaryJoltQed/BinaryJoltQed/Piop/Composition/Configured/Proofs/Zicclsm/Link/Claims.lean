import BinaryJoltQed.Piop.Composition.Configured.Proofs.Base.Router
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Link
import BinaryJoltQed.Piop.Router.Cycles.Proofs.Configured

/-!
# Claims carried by the configured cycle batch

The configured cycle protocol carries the slot claims, the polynomial residuals
and the links on the committed tables. Projecting its input recovers the five
slot folds and the straddle identities with or without a live M gather.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Configured.LinkProof

open Interactive Interaction OracleComp Verifier.Transcript Router Reduce.Ports
open Integer.Bridge Integer.Bridge.AdapterProofs Protocol
open scoped ENNReal
open private forall_append from BinaryJoltQed.Piop.Integer.Bridge.Proofs.Bridge.Adapter
open private link_terminal_without_advice from BinaryJoltQed.Piop.Composition.Proofs.Honest.Slots
open private live_router_terminal from BinaryJoltQed.Piop.Composition.Configured.Proofs.Base.Router
open private cycle_sum selector_product from BinaryJoltQed.Piop.Composition.Proofs.Interfaces

variable {shape : Spec.Shape} {inst : Spec.Instance shape}
  {admitted : Verifier.Admitted} {bundle : OracleBundle}
  {oracles : Cycles.ConfiguredOracles admitted} {phase : Option Cycles.LinkPhase}
  {geometry : PortGeometry}

/-- The obligations of the cycle batch used by the polynomial and table carry lemmas. -/
structure Stage (batch : Cycles.NativeConfiguration admitted oracles Unit phase)
    (loss : ℕ) : Prop where
  terminal : batch.batch.toMemberBatch.TerminalAgrees
  contract : batch.OutputContract
  link : Cycles.LinkPhaseSound (Ledger.nodeError loss) phase batch none

variable {batch : Cycles.NativeConfiguration admitted oracles Unit phase} {loss : ℕ}

/-- Polynomial carry allows residuals that use the joint record and cycle challenges. -/
theorem Stage.polynomials (checked : Stage batch loss) {ι : Type}
    (residual : ι → (Fin 17 → F128) → oracles.bundle.Data →
      Cycles.ConfiguredResidual phase admitted.logT)
    (carried : (Fin 17 → F128) → oracles.bundle.Data → Prop)
    (degree : ∀ i x d j, (residual i x d).degreeOf (.inr j) ≤ 2)
    (budget : ∀ i x d, ((∑ j, (residual i x d).degreeOf (.inl j) : ℕ) : ℝ≥0∞) /
      (Fintype.card F128 : ℝ≥0∞) ≤ Ledger.nodeError loss) :
    (Choreo.oracleVerifier (Cycles.configuredProtocol admitted phase batch none)).rbrSoundnessUsing
      (Cycles.configuredPolynomialInputLanguage phase batch none residual carried)
      (Cycles.configuredPolynomialOutputLanguage batch none residual carried)
      ⟨Choreo.uniformDraw
        (Cycles.configuredProtocolSpec admitted.logT phase batch.batch.count batch.batch.Opening)⟩
      (Cycles.configuredRoundError admitted.logT (Ledger.nodeError loss) phase
        batch.batch.count batch.batch.Opening) :=
  Cycles.configured_carries_polynomial_residuals admitted oracles Unit phase batch none _
    residual carried checked.terminal checked.contract checked.link degree budget

/-- The cycle table version keeps the slot claims while evaluating the residuals at r₃. -/
theorem Stage.tables (checked : Stage batch loss) {ι : Type}
    (residual : ι → (Fin 17 → F128) → oracles.bundle.Data → Fin (2 ^ admitted.logT) → F128)
    (carried : (Fin 17 → F128) → oracles.bundle.Data → Prop) :
    (Choreo.oracleVerifier (Cycles.configuredProtocol admitted phase batch none)).rbrSoundnessUsing
      (Cycles.configuredCarriedInputLanguage phase batch none residual carried)
      (Cycles.configuredCarriedOutputLanguage batch none residual carried)
      ⟨Choreo.uniformDraw
        (Cycles.configuredProtocolSpec admitted.logT phase batch.batch.count batch.batch.Opening)⟩
      (Cycles.configuredRoundError admitted.logT (Ledger.nodeError loss) phase
        batch.batch.count batch.batch.Opening) :=
  Cycles.configured_carries_deferred_claims admitted oracles Unit phase batch none _
    residual carried checked.terminal checked.contract checked.link

variable (native : Memory.Bytecode.NativeConfiguration admitted)
  (trace : bundle.Data → BitTable admitted) (records : bundle.Data → List Rv64i.StraddleRecord)
  (input : Cycles.Input admitted)

set_option maxHeartbeats 600000 in
/-- Without a gather, the straddle links use the native destination and increment openings. -/
theorem withoutGather_stage {view : Reduce.Cycles.TableView admitted bundle}
    (scope : shape.configuration.InScope = true) (rows : NativeRows inst native)
    (read : bundle.Data → Witness shape)
    (placement : PortPlacement (PortGeometry.ofAdmitted inst.admitted) view) :
    Stage (withoutGather native trace (inst.decodeStraddle ∘ read) placement input)
      (straddleLinkLoss (PortGeometry.ofAdmitted inst.admitted)) := by
  refine ⟨?_, fun _ _ _ => ⟨rfl, rfl, rfl⟩,
    withoutGather_link_sound native trace _ input placement⟩
  let g := PortGeometry.ofAdmitted inst.admitted
  let recs := inst.decodeStraddle ∘ read
  let base := nativeRouter (bundle := bundle) native trace recs input g placement.tables false
  let straddles := links (bundle := bundle) g native trace placement.tables input
  have terms := (router_terminal native trace scope rows read input placement false).2.2
  intro linked point op d valid
  obtain ⟨hn, hs⟩ := valid
  let P (a : F128) (m : Cycles.CycleMember admitted bundle) :=
    a = (m.poly (Cycles.FixedCycleCoordinates.initial admitted) d).eval point
  change ∀ i, P (Fin.append (base.batch.terminal linked point op.1)
    (straddles.terminal linked op.1 op.2) i)
    (Fin.append (base.batch.member linked) (straddles.member linked) i)
  apply (forall_append P _ _ _ _).mpr
  refine ⟨terms linked point op.1 d hn, ?_⟩
  change op.1 = routerValues (bundle := bundle) native trace recs input
    (g.occupied .load) false (g.occupied .store) point d at hn
  change op.2 = straddles.openingAt linked point d at hs
  rw [hn, hs]
  exact link_terminal_without_advice straddles linked point
    (routerValues (bundle := bundle) native trace recs input (g.occupied .load)
      false (g.occupied .store) point d) d
    (shared_words native trace recs placement input false linked point d)

variable (view : BridgeView bundle)
  (placement : PortPlacement (portGeometry inst view.straddleLoad view.straddleStore)
    (committedTable view))
  (coverage : CoverageOutput view.logRecords view.sourceCount view.registration.endpointCount)
  (record : SlotRecord view) (reads : List BridgeRead)

/-- The gather shares the native terminal and claims only its own extra openings. -/
theorem gatherHost_stage (live : LivePlan inst) {read : bundle.Data → Witness shape}
    (matched : live.Matches read view) (scope : shape.configuration.InScope = true)
    (ordered : ReadPlanMatches view reads.get) :
    Stage (gatherHost inst view placement coverage record reads).configured
      (straddleLinkLoss (portGeometry inst view.straddleLoad view.straddleStore)) := by
  let host := gatherHost inst view placement coverage record reads
  have agree := gather_openings live view matched placement coverage record reads ordered
  obtain ⟨contract, honest, terminal⟩ := live_router_terminal view.bytecode view.trace scope
    matched.native read view.straddles matched.records record.projectInput placement
    (live.geometry_eq matched)
  obtain ⟨c, t, _⟩ := AdapterProofs.configured_cycle_adapter host agree contract terminal honest
    (fun _ _ _ _ _ i => Fin.elim0 i) (fun _ _ _ => trivial)
  exact ⟨t, c, gatherHost_link_sound inst view placement coverage record reads⟩


private theorem core_input (batch : Cycles.NativeConfiguration admitted oracles Unit phase)
    (d : oracles.bundle.Data)
    (valid : ((), d) ∈ Cycles.configuredInputLanguage phase batch none)
    (empty : phase = none → batch.familyHolds () d) :
    batch.familyHolds () d ∧
      ∃ linked, (linked, d) ∈ Cycles.configuredCoreInputLanguage batch none := by
  cases phase with
  | none => exact ⟨empty rfl, (), valid⟩
  | some p => exact ⟨valid.1, Cycles.LinkedInput.mk () 0 (batch.linkClaimsAt () 0 d), valid.2 0⟩

private theorem absent {g : PortGeometry} (h : linkPhase g = none) :
    occupiedFamilies g = [] := by
  dsimp only [linkPhase] at h
  split at h
  · exact List.isEmpty_iff.mp (by assumption)
  · contradiction

/-- Recover the five configured folds from the native cycle member claims. -/
theorem slots_of_routers (load advice store : Bool)
    (linked : Cycles.LinkedStatement Unit phase)
    (slots : Slots.Output ⟨admitted.logT⟩) (data : bundle.Data) :
    let projected : Cycles.Input admitted :=
      ⟨slots.input.cyclePoint, slots.claims.slotPoint,
        fun index => slots.claims.folds (Cycles.memberCatalogueRouter index)⟩
    (linked, data) ∈ (routers (bundle := bundle) native trace records projected load advice store
      phase).toMemberBatch.inputLanguage →
    (slots, data) ∈ Slots.outputLanguage (Slots.NativeRouting.configured
      (machineTables (bundle := bundle) native trace records) load) := by
  intro projected claims
  apply ((Slots.configured_languages_iff_tables _ _
    (machineTables (bundle := bundle) native trace records) load data).2 slots).mpr
  have cover : Function.Surjective Cycles.memberCatalogueRouter := by
    intro router
    cases router
    · exact ⟨0,rfl⟩
    · exact ⟨1,rfl⟩
    · exact ⟨2,rfl⟩
    · exact ⟨3,rfl⟩
    · exact ⟨4,rfl⟩
  intro router
  obtain ⟨index, rfl⟩ := cover router
  have claim := claims index
  change (∑ v : Fin admitted.logT → Fin 2,
    (Cycles.cycleProduct (Cycles.FixedCycleCoordinates.initial admitted)
      (factors native trace records projected load index data)).eval (![0, 1] ∘ v)) =
    slots.claims.folds (Cycles.memberCatalogueRouter index) at claim
  rw [cycle_sum] at claim
  rw [← claim]
  unfold Slots.MachineTables.foldAt
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [Fin.prod_univ_five]
  let r := Cycles.memberCatalogueRouter index
  let selected := selectors native slots.claims.slotPoint (trace data) r.toLane
  let col := factors native trace records projected load index data
  change col 0 j * col 1 j * selected 0 j * selected 1 j * selected 2 j =
    col 0 j * col 1 j * EvalContext.mleAt (fun i => slots.claims.slotPoint (r.toLane.selectSlot i))
      (fun a => Tables.select admitted.widths (fieldTable (trace data)) native.pub r.toLane a j)
  rw [selector_product native]
  simp only [selected, mul_assoc]

/-- Project the native slot claims and the all-draw link identities in the empty M plan. -/
theorem withoutGather_input_claims {table : Reduce.Cycles.TableView admitted bundle}
    (place : PortPlacement geometry table)
    (slots : Slots.Output ⟨admitted.logT⟩) (data : bundle.Data) :
    let projected : Cycles.Input admitted :=
      ⟨slots.input.cyclePoint, slots.claims.slotPoint,
        fun index => slots.claims.folds (Cycles.memberCatalogueRouter index)⟩
    let batch := withoutGather native trace records place projected
    ((),data) ∈ Cycles.configuredInputLanguage (linkPhase geometry) batch none →
    (slots,data) ∈ Slots.outputLanguage (Slots.NativeRouting.configured
      (machineTables (bundle := bundle) native trace records) (geometry.occupied .load)) ∧
      batch.familyHolds () data := by
  intro projected batch valid
  obtain ⟨family, linked, core⟩ := core_input batch data valid (by
    intro h f mem
    rw [absent h] at mem
    contradiction)
  let base := nativeRouter (bundle := bundle) native trace records projected geometry place.tables false
  let s := links (bundle := bundle) geometry native trace place.tables projected
  let P (a : F128) (m : Cycles.CycleMember admitted bundle) :=
    ((a, Cycles.FixedCycleCoordinates.initial admitted), data) ∈
      m.toSummand.language ![0, 1] admitted.logT
  have prev := ((forall_append P (base.batch.claim linked) (s.claim linked)
    (base.batch.member linked) (s.member linked)).mp core.1).1
  exact ⟨slots_of_routers (bundle := bundle) native trace records (geometry.occupied .load) false
    (geometry.occupied .store) linked slots data prev, family⟩

open private core_iff from BinaryJoltQed.Piop.Integer.Bridge.Proofs.Bridge.Adapter

/-- The live M plan additionally authenticates the gather residual at the same slot point. -/
theorem gatherHost_input_claims (slots : Slots.Output ⟨view.logT⟩) (data : bundle.Data)
    (projected : record.projectInput = ⟨slots.input.cyclePoint, slots.claims.slotPoint,
      fun index => slots.claims.folds (Cycles.memberCatalogueRouter index)⟩) :
    let host := gatherHost inst view placement coverage record reads
    ((),data) ∈ Cycles.configuredInputLanguage host.phase host.configured none →
    (slots,data) ∈ Slots.outputLanguage (Slots.NativeRouting.configured
      (machineTables (bundle := bundle) view.bytecode view.trace view.straddles) view.straddleLoad) ∧
      host.native.familyHolds () data ∧ (record.pending,data) ∈ pendingLanguage view host.weights := by
  intro host valid
  let g := portGeometry inst view.straddleLoad view.straddleStore
  obtain ⟨family, linked, core⟩ := core_input host.configured data valid (by
    intro h f mem
    change f ∈ occupiedFamilies g at mem
    rw [absent (g := g) h] at mem
    contradiction)
  obtain ⟨rest, pending⟩ := (core_iff host linked data).mp core
  let P (a : F128) (m : Cycles.CycleMember view.admitted bundle) :=
    ((a, Cycles.FixedCycleCoordinates.initial view.admitted), data) ∈
      m.toSummand.language ![0, 1] view.logT
  have pre := ((forall_append P (host.portBatch.claim linked) (host.straddles.claim linked)
    (host.portBatch.member linked) (host.straddles.member linked)).mp rest.1).1
  have prev := ((forall_append P (host.native.batch.claim linked) (host.ports.claim linked)
    (host.native.batch.member linked) (host.ports.member linked)).mp pre).1
  refine ⟨?_, family, pending⟩
  apply slots_of_routers (bundle := bundle) view.bytecode view.trace view.straddles view.straddleLoad
    true view.straddleStore (phase := host.phase) linked slots data
  rw [← projected]
  exact prev

end BinaryJoltQed.Piop.Composition.Configured.LinkProof
