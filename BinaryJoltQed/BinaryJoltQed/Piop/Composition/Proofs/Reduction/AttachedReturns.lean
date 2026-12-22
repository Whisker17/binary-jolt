import BinaryJoltQed.Piop.Composition.Proofs.Reduction.ActiveExit
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.ActiveWeights
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.MaskedEndpoints
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.MatchedDelta
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.ReportProjection

/-!
# Attached memory returns at a closing store

The read fixes the record used by value. The bytecode witness on the returned
sheets protects the two endpoint vectors and the allocated store opening.
Only the implication back to the cycle and slot claims needs the read input.
The cycle weights use the returned betas, while the RAM fields keep the slot
alpha and prefix point.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open Interactive Interaction Verifier Verifier.Transcript
open Memory
open Reduce.Ports (occupiedFamilies)
open Router.Slots.Virtual (honestPortFields)
open Straddle (Family ValueFields)
open FinalGather (History)
open private outer_data cycle_data from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.CheckedOuter
open private cycle_coverage from BinaryJoltQed.Piop.Composition.Proofs.Reduction.StagedBind
open private cycle_wire from BinaryJoltQed.Piop.Composition.Proofs.Reduction.OccupiedWeights
open private Native.bound_split from BinaryJoltQed.Piop.Composition.Proofs.Reduction.ReverseJoin
open private occupied_gathers from BinaryJoltQed.Piop.Composition.Proofs.Reduction.OccupiedBind
open private virtual_type from BinaryJoltQed.Piop.Composition.Proofs.Reduction.EvaluatedSlot

namespace ActualGather.NoM

variable {a : Admitted} {f : Spec.Epoch1.PlacedHeader}
    {ht : f.logT = a.logT} {hr : f.logKRam = a.logKRam} {hw : f.widths = a.widths}

/-- Deterministic continuation at the memory boundary. The two guard lists and
the returned record are available independently of the protected finish state.
The store opening and the read implication have no free memory transcript. -/
def AtStoreReturns
    (plan : Native (Original.oracles f a ht) (Original.placement f a ht hr hw))
    (v : Result (Original.placement f a ht hr hw))
    (y : CycleResult plan.host plan.source.links (Original.placement f a ht hr hw))
    (d : f.Sheets) (x : Point f .store) (sent : ValueFields F128) : Prop :=
  let p := Original.placement f a ht hr hw
  let s := plan.source
  let g := portGeometry f
  let rp := (readPlan g).toPortPlan
  let sources := (Crossings.fromRouter y.after).sources s.records
  let reads := y.reads s.native
  let target := slotTarget g y.fields
  let hooks := readHooks (geometry := g) s.native sources
  let cfg := readConfig s.native
  let input := EpochReadChecked.configuredClaims cfg reads.toInput target rp
  let truth := (input, d) ∈ Read.configuredInputLanguage cfg (Original.bundle f) s.trace rp hooks
  let ports := v.port = honestPortFields a.logT plan.host.registered.gathers (exitOf p)
    v.alpha v.prefixPoint d
  let keep := StoreOpening p d x sent ∧ (truth → LivePost s y d ∧ ports)
  ∀ (trRead : OracleTranscript (Read.configuredProtocolSpec rp a.logKRam a.logT))
    (trValue : OracleTranscript (Value.valueEvaluationProtocolSpec a.logT (Read.writerCount rp))),
    let rd := (Read.Epoch1.readProtocol cfg (Original.bundle f) s.trace (readPlan g)
      hooks (reads.toInput, target)).eval d trRead
    let standard := (Read.configuredProtocol cfg (Original.bundle f) s.trace rp hooks input).eval
      d trRead
    let r := Read.ConfiguredOutput.native rp rd.2.1
    let report := Composition.MemoryClaims.portReport (config := cfg) rp rd.2.1
    let upstream := valueView (geometry := g) s.native (Original.table f a) sources reads
    let values := (Value.recordProtocol _ upstream r).eval rd.2.2 trValue
    let m : MemoryClaims (geometry := g) s.native (Original.table f a) sources :=
      ⟨reads, target, slotTarget_present g y.fields, rd.2.1, values.2.1.2⟩
    rd.2.2 = d ∧ r.p = reads.toInput.p ∧ values.2.1.1 = r ∧ values.2.2 = rd.2.2 ∧
      values.2.2 = d ∧ rd.2 = standard.2 ∧
      rd.1.map Choreo.VerifierCheck.holds =
        Read.Epoch1.targetPresent rp target :: standard.1.map Choreo.VerifierCheck.holds ∧
      ((∀ chk ∈ rd.1 ++ values.1, chk.holds = true) ↔
        (∀ chk ∈ rd.1, chk.holds = true) ∧ (∀ chk ∈ values.1, chk.holds = true)) ∧
      ((CheckedPorts.BeforeCoefficients s y m values.2.2 ∧
        BytecodeFinish.Retained s y m values.2.2) →
        (CheckedPorts.BeforeCoefficients s y m d ∧ BytecodeFinish.Retained s y m d) ∧
        AddressReports s y m d ∧
        values.2.1.2.portValues = Value.portValuesAt
          (valueTables (geometry := g) s.native (Original.table f a) sources)
          r.aRam r.p values.2.1.2.r₅ d ∧
        RecordValueChecked.Reports s y rd.2.2 m ∧
        report.endpoints = Read.portEndpoints cfg hooks d r.p report.draws r.aRam r.r₄ ∧ keep)

variable (base : Native (Original.oracles f a ht) (Original.placement f a ht hr hw))
    (route : Family → ℕ → ℕ) (history : History f .store)
    (d : f.Sheets) (tr : OracleTranscript (outerSpec a.logT))
    (x : Point f .store) (msg : Message .store) (sent : ValueFields F128)
    (ok : decode .store msg = some sent)

set_option maxRecDepth 8192 in
set_option maxHeartbeats 1200000 in
/-- Use the passing cycle evaluation of this very slot statement. The retained
packet supplies its own address and port output. No later transcript is fixed
by the caller, and no read or value acceptance is inferred from that packet.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify`,
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::Straddles::bind` -/
theorem selected_returns (coeff : Triple) (v : Result (Original.placement f a ht hr hw))
    (cycles : BadCycle.Valid (Original.placement f a ht hr hw) d)
    (bases : ∀ address, BasePoint f ((Original.placement f a ht hr hw).bit d) address) :
    let u := decoded base route history d tr x msg sent ok
    let xs := u.selections coeff
    let plan := selected base route xs
    let stmt := statement plan (occupied history) v
    Route plan.source d →
    Protocol.ChunksOneHot a.widths (Read.readFieldTable (plan.trace d)) →
    ∀ t : OracleTranscript plan.source.checkedSpec,
      let run := (plan.source.run stmt).eval d t
      (∀ chk ∈ run.1, chk.holds = true) →
      AtStoreReturns plan v run.2.1 d x sent := by
  intro u xs plan stmt routed chunks t run passed
  unfold AtStoreReturns
  intro p s g rp sources reads target hooks cfg input truth ports keep
  have fields : truth → ports := fun read =>
    (ActiveExit.ram_and_ports base (occupied history) route xs v d cycles bases
      chunks t passed read).2
  clear_value run
  intro trRead trValue rd standard r report upstream values m
  have stable : rd.2.2 = d :=
    EpochReadChecked.read_stable cfg (Original.bundle f) s.trace (readPlan g) hooks
      reads.toInput target d trRead
  have point : r.p = reads.toInput.p :=
    readProtocol_point cfg (Original.bundle f) s.trace (readPlan g) hooks
      (reads.toInput, target) d trRead
  obtain ⟨record, same⟩ := RecordValueChecked.kept _ upstream r rd.2.2 trValue
  have unchanged : values.2.2 = d := same.trans stable
  have guards := EpochReadChecked.read_eval cfg (Original.bundle f) s.trace (readPlan g)
    hooks reads.toInput target d trRead
  refine ⟨stable, point, record, same, unchanged, guards.1, guards.2, List.forall_mem_append, ?_⟩
  let y := run.2.1
  have live : CheckedPorts.BeforeCoefficients s y m d → BytecodeFinish.Retained s y m d →
      truth → LivePost s y d :=
    live_post_of_returns plan y d trRead trValue routed cycles bases
  clear_value values
  clear_value rd
  intro root
  have original : CheckedPorts.BeforeCoefficients s y m d ∧ BytecodeFinish.Retained s y m d :=
    Eq.mp (congrArg (fun e => CheckedPorts.BeforeCoefficients s y m e ∧
      BytecodeFinish.Retained s y m e) unchanged) root
  obtain ⟨before, retained⟩ := original
  have reports := BytecodeFinish.reports_of_retained s y m plan.absent d before
    retained.1 retained.2
  have endpoints := MaskedEndpoints.endpoints_of_members s y d m cycles bases before.2
  have native := (CheckedPorts.before_iff s y m d).mp before
  have projected : RecordValueChecked.Reports s y d m :=
    ⟨native.1.2.1.1, BytecodeFinish.retained_canonical s y m d retained, endpoints.1⟩
  refine ⟨⟨before, retained⟩, reports.1, endpoints.2.2,
    Eq.mpr (congrArg (fun e => RecordValueChecked.Reports s y e m) stable) projected,
    endpoints.2.1, ?_, ?_⟩
  · obtain ⟨out, _, _, delta⟩ := retained.2
    exact original_store_opening s y m out.ports d u coeff rfl delta
  · exact fun read => ⟨live before retained read, fields read⟩

private theorem outer_keeps {o : Router.Cycles.ConfiguredOracles a}
    {view : Reduce.Cycles.TableView a o.bundle} {placed : Placement view}
    (plan : Native o placed) (data : o.bundle.Data) (t : OracleTranscript (outerSpec a.logT)) :
    ((outer plan).eval data t).2.2 = data :=
  outer_data (B := o.bundle) (n := a.logT)
    (routedPart (bundle := o.bundle) (outerWitness (oracles := o) placed plan.program)) data t

-- Keep the cycle proof independent of the evaluation that produced the slot.
set_option maxHeartbeats 1200000 in
private theorem cycle_returns
    (plan : Native (Original.oracles f a ht) (Original.placement f a ht hr hw))
    (v : Result (Original.placement f a ht hr hw))
    (occ : occupiedFamilies (portGeometry f) ≠ [])
    (shape : plan.host.exit = exitOf (Original.placement f a ht hr hw))
    (size : v.count = plan.registered.gathers.length)
    (later : ∀ t : OracleTranscript plan.source.checkedSpec,
      let run := (plan.source.run (statement plan occ v)).eval d t
      (∀ chk ∈ run.1, chk.holds = true) → AtStoreReturns plan v run.2.1 d x sent) :
    let stmt := statement plan occ v
    plan.registered.split v.pending v.portExit = some (plan.host.joined stmt) ∧
    ∀ t : OracleTranscript plan.source.checkedSpec,
      let run := (plan.source.run stmt).eval d t
      let y := run.2.1
      (∀ chk ∈ run.1, chk.holds = true) →
      run.2.2 = d ∧ y.after.output.linked.statement = stmt ∧
      plan.host.registered.splits (plan.host.slots stmt) = true ∧
      plan.host.otherCounts y.after.output y.after.outcome = plan.host.advice y.after.output ∧
      (plan.host.crossingPrefix y.after).map (fun entry => (entry.ram, entry.alpha)) =
        plan.host.registered.ram.map
          (fun g => (g, plan.host.scalarAlpha y.after.output.linked.statement)) ∧
      AtStoreReturns plan v y d x sent := by
  intro stmt
  have present := occupied_gathers plan occ
  let pack := virtual_type (domain := ⟨a.logT⟩) shape present
  refine ⟨Native.bound_split plan shape present pack v size, ?_⟩
  intro t run y passed
  have wire := cycle_wire plan.source stmt d t passed
  exact ⟨cycle_data plan.source stmt d t, wire.1, wire.2,
    cycle_coverage plan.source stmt d t passed rfl, plan.host.crossingPrefix_ram y.after,
    later t passed⟩

set_option maxRecDepth 8192 in
set_option maxHeartbeats 1200000 in
/-- Specialize to the selected store alone or after the earlier load. The
virtual return is the one retained by the grouped draw. Its count determines
the split, even on an idle reservation. Passing cycle guards supply coverage
and the linked statement. Memory starts on the unchanged original sheets.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::Pending::split`,
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::Straddles::prefix` -/
theorem attached_returns (z : Five)
    (unread : OracleTranscript (Unread (exitOf (Original.placement f a ht hr hw))))
    (cycles : BadCycle.Valid (Original.placement f a ht hr hw) d)
    (bases : ∀ address, BasePoint f ((Original.placement f a ht hr hw).bit d) address) :
    let _p := Original.placement f a ht hr hw
    let u := decoded base route history d tr x msg sent ok
    let last := u.sample (triple z)
    let xs := u.selections (triple z)
    let plan := selected base route xs
    let slot := (u.slots last).eval d ⟨lanes z, unread⟩
    let v := slot.2.1
    let stmt := statement plan (occupied history) v
    (∀ family ∈ occupiedFamilies (portGeometry f), ∀ i < (f.census family).live,
      route family i = ((plan.source.tables d family).table.row i).cycle) →
    Protocol.ChunksOneHot a.widths (Read.readFieldTable (plan.trace d)) →
    ((outer base).eval d tr).2.2 = d ∧
      u.grouped.eval d ⟨z, unread⟩ = (slot.1, (z, v), slot.2.2) ∧
      slot.2.2 = d ∧ v.claims.laneCoefficients = lanes z ∧
      v.count = plan.registered.gathers.length ∧
      plan.registered.split v.pending v.portExit = some (plan.host.joined stmt) ∧
      ∀ t : OracleTranscript plan.source.checkedSpec,
        let run := (plan.source.run stmt).eval d t
        let y := run.2.1
        (∀ chk ∈ run.1, chk.holds = true) →
        run.2.2 = d ∧ y.after.output.linked.statement = stmt ∧
        plan.host.registered.splits (plan.host.slots stmt) = true ∧
        plan.host.otherCounts y.after.output y.after.outcome = plan.host.advice y.after.output ∧
        (plan.host.crossingPrefix y.after).map (fun entry => (entry.ram, entry.alpha)) =
          plan.host.registered.ram.map
            (fun g => (g, plan.host.scalarAlpha y.after.output.linked.statement)) ∧
        AtStoreReturns plan v y d x sent := by
  intro p u last xs plan
  have origin := outer_keeps (a := a) (o := Original.oracles f a ht)
    (view := Original.table f a) (placed := p) base d tr
  have facts := u.slot_eval d z unread
  dsimp -zeta only [last]
  dsimp only at facts
  generalize (u.slots (u.sample (triple z))).eval d ⟨lanes z, unread⟩ = result at facts ⊢
  intro slot v stmt agree chunks
  have aligned := alignment base route xs
  have gathers : plan.registered.gathers = u.gathers last := aligned.2.2
  have size : v.count = plan.registered.gathers.length :=
    facts.2.2.2.trans (congrArg List.length gathers.symm)
  refine ⟨origin, facts.1, facts.2.1, facts.2.2.1, size, ?_⟩
  have routed : Route plan.source d :=
    CrossingWeight.route_of_registration plan.source d u.first route xs rfl agree
  have later := selected_returns base route history d tr x msg sent ok (triple z) v cycles bases
    routed chunks
  have full := cycle_returns d x sent plan v (occupied history) aligned.2.1 size later
  clear_value plan
  dsimp only at full
  dsimp only [stmt]
  exact full

end ActualGather.NoM

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
