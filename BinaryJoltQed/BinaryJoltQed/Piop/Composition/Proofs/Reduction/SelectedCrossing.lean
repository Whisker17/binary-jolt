import BinaryJoltQed.Piop.Composition.Proofs.Reduction.Front
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.LiveRouting

/-!
# Crossing selection on the rebound M host

The endpoint order fixes the coverage input. The two draws and the successful
crossing messages fix the slot gathers before evaluation on any oracle data.
Reservation determines selection, while live rows determine the pairings.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration.Placed

open Interactive Interaction Verifier Verifier.Transcript Router.Cycles Integer Integer.Bridge Hosted
open Straddle (Family)
open Reduce.Ports.Epoch1 (Parameters oneHotMember placedRows)
open Router.Slots.Virtual (liveWeight)
open VirtualOperands (pair)

variable {bundle : OracleBundle}

/-- A bad response ends the actual one-family interaction before the coefficient
draw, regardless of the proposed continuation. -/
theorem reject_before_suffix {admitted : Admitted} {view : Reduce.Cycles.TableView admitted bundle}
    (placed : Placement view) (s : Sources bundle) {out : OracleBundle} {Result : Type}
    {tail : OracleProtocolSpec} {family : Family}
    (stop : Script bundle out Result OracleProtocolSpec.done)
    (next : Sample placed.frame family → Script bundle out Result tail)
    (x : Point placed.frame family) (msg : Message family) (bad : decode family msg = none)
    (data : bundle.Data) :
    afterSpec tail (decode family msg) = OracleProtocolSpec.done ∧
      ∀ tr : OracleTranscript (afterSpec tail (decode family msg)),
        ((one placed s family stop next).eval data ⟨x, msg, tr⟩).1.all Choreo.VerifierCheck.holds =
          false := by
  refine ⟨congrArg (afterSpec tail) bad, ?_⟩
  intro tr
  rw [one_eval placed s stop next x msg data tr]
  have failed (answer : Option (Straddle.ValueFields F128)) (eq : decode family msg = answer)
      (h : answer = none) (t : OracleTranscript (afterSpec tail answer)) :
      ((afterMessage stop next x msg answer eq).eval data t).1.all Choreo.VerifierCheck.holds =
        false := by
    cases answer with
    | none =>
      cases t
      exact reject stop next x msg eq data
    | some _ => contradiction
  exact failed _ rfl bad tr

variable {bridge : BridgeView bundle} {placed : Placement (committedTable bridge)}

/-- The two RAM products read the old pair at rank. The trace product retains
the difference between the fixed push and the decoded cycle push. -/
def PairedReads (placed : Placement (committedTable bridge)) (route : Family → ℕ → ℕ)
    (data : bundle.Data) (c : Join.CrossingGather bundle) : Prop :=
  let t := table placed data c.family
  let cycles := cycle placed bridge.bytecode data
  let old := oldPair placed bridge.bytecode data c.family
  (Straddle.ValueReads t c.shape.deltaView cycles old
    (registeredWitness c data (witness placed bridge.bytecode data c.family).committed) ↔
    ∀ i, route c.family i = (t.row i).cycle) ∧
  (∀ i < t.census.live, (t.row i).cycle < 2 ^ bridge.logT ∧
    c.gather.products.map (fun p => p.source data (p.table.pointer i)) =
      [Straddle.wordBits (Straddle.cycleValueWord c.family (cycles (route c.family i)))] ∧
    c.ram.products.map (fun p => p.source data i) =
      [Straddle.pairBits (old i) 0, Straddle.pairBits (old i) 1]) ∧
  c.ram.products.map (fun p => p.pairing bridge.logT data) =
    [pair t.logRecords (liveWeight t.records (c.laneWeight 0))
       (fun i => Straddle.pairBits (old i) 0),
     pair t.logRecords (liveWeight t.records (c.laneWeight 1))
       (fun i => Straddle.pairBits (old i) 1)] ∧
  c.gather.products.map (fun p => p.pairing bridge.logT data) =
    [(∑ i ∈ Finset.range t.census.live, ∑ b ∈ Finset.range 64,
       c.weight i b * Straddle.wordBits (F := F128) (Straddle.cycleValueWord c.family
         (cycles (t.row i).cycle)) b) +
     pair bridge.logT (c.table.push c.weight - t.records.push c.weight) (c.source data)]

private theorem selection (first : Earlier placed.frame bundle bridge.logT) (s : Sources bundle)
    (samples : Selections placed.frame)
    (parts : CycleParts (cycleOracles bridge) placed.frame (register first s samples).gathers) :
    let host := cycleHost (oracles := cycleOracles bridge) first s samples parts
    let gs := (register first s samples).gathers
    ∀ (links : CycleKeys host) (y : CycleResult host links placed) (family : Family),
      let found := Crossings.fromRouter y.after family
      let occupied := (portGeometry placed.frame).occupied family
      (occupied = true ↔ ∃ x : JoinHost.CrossingInput bundle, found = some x ∧
        x.crossing.gather ∈ gs ∧ x.crossing.ram ∈ gs) ∧
      (occupied = false ↔ found = none) := by
  intro host gs links y family found occupied
  constructor
  · constructor
    · intro h
      obtain ⟨x, hx⟩ := y.has_crossing family h
      have mem := (registered_of_selected (host := host) (after := y.after) hx).1
      change x.crossing ∈ (register first s samples).crossings at mem
      have included : ∀ g ∈ [x.crossing.gather, x.crossing.ram], g ∈ gs := by
        intro g hg
        unfold gs
        rw [gather_order]
        exact List.mem_append.mpr (.inr (List.mem_flatMap.mpr ⟨x.crossing, mem, hg⟩))
      exact ⟨x, hx, included x.crossing.gather (by simp), included x.crossing.ram (by simp)⟩
    · rintro ⟨x, hx, _, _⟩
      exact y.occupied_of_found (family := family) (c := x) hx
  · constructor
    · intro h
      cases hx : found with
      | none => rfl
      | some x =>
        have active : occupied = true := y.occupied_of_found (family := family) (c := x) hx
        exact (Bool.false_ne_true (h.symm.trans active)).elim
    · intro h
      cases hocc : occupied with
      | false => rfl
      | true =>
        obtain ⟨x, hx⟩ := y.has_crossing family hocc
        exact (Option.some_ne_none x (hx.symm.trans h)).elim

set_option maxHeartbeats 1200000 in
/-- The source order and slot input come from this report. M gathers precede
the crossing pairs even if only a store is reserved. The cycle run receives
both the statement and the oracle data returned by the slot evaluation. -/
theorem selected_m_crossing {front : CommittedFront} {queries : FrontOracles bundle front.stage}
    (setup : FrontSetup front queries) (split : front.stage.Split)
    (out : Integer.Records.SparseOutput front.stage.Stage (front.stage.sparseShape split).drawCount)
    (output : HostOutput (outerShape setup.bridge.logT) (Prologue.ofSparse queries split out).batch.shapes)
    (configuration : setup.bridge.bytecode.configuration = setup.placed.frame.registration.configuration)
    (pointer : ℕ → ℕ) (route : Family → ℕ → ℕ) :
    let r := setup.rebind split out output
    let b := r.order.registeredView
    let result := (Prologue.ofSparse queries split out).finish (logT := setup.bridge.logT) output
    List.ofFn r.plan.source = result.endpoints.sources ∧
    r.plan.hasIncrement = setup.bridge.straddleLoad ∧
    b.composition = Integer.Records.preparedComposition front.stage.plan.layout.capacities ∧
    List.ofFn b.registration.endpoint = result.endpoints.native.filterMap HostedProofs.primitive ∧
    b.registration.endpointValues = result.endpoints.values ∧
    r.layout.front.slots = slotInput (domain := ⟨setup.bridge.logT⟩)
      (shapes := (Prologue.ofSparse queries split out).batch.shapes) output ∧
    ∀ (point : Fin b.logRecords → F128) (coeffs : Fin (b.registration.endpointCount + 2) → F128),
      let draw := fun data : bundle.Data =>
        (coverageProtocol b b.registration.endpointValues).eval data ⟨point, coeffs, ⟨⟩⟩
      let cov : Coverage b := ⟨point, coeffs,
        gatherValue b.registration b.live point coeffs b.registration.endpointValues⟩
      let first := fromM r.layout pointer cov
      let s := fixed setup.placed b.bytecode route
      (∀ data, draw data = ([], cov, data)) ∧
      ∀ samples : Selections setup.placed.frame,
        let gs := (register first s samples).gathers
        ∀ parts : CycleParts (cycleOracles b) setup.placed.frame gs,
          let host := cycleHost (oracles := cycleOracles b) first s samples parts
          let bind := binding (oracles := cycleOracles b) first s samples parts
          ∃ fit : BridgeShape (bridge := b) setup.placed,
            let m : MJoin b := ⟨host, cov, pointer, rfl, ⟨fit.load, fit.store⟩⟩
            let integer : IntegerSource m setup.placed :=
              ⟨parts.contract, fit.configuration, rfl, layout first s samples⟩
            let source := integer.checked
            let slots := Router.Slots.Virtual.configuredProtocol ⟨b.logT⟩ source.routing host.exit gs
            gs = first.provider.toList.flatMap Join.Provider.gathers ++
              (register first s samples).crossings.flatMap (fun c => [c.gather, c.ram]) ∧
            ((portGeometry setup.placed.frame).occupied .load = false →
              (portGeometry setup.placed.frame).occupied .store = true →
              (register first s samples).crossings.map (·.family) = [.store]) ∧
            withM r.layout pointer fit r.certificate r.access s cov samples parts =
              Batches.applyBatch slots r.layout.front.slots (PhaseMap.hosted .routerSlots 2)
                (fun q => source.staged (bind.statement q)
                  (withInteger m integer r.certificate r.layout r.access)) ∧
            ∀ (data : bundle.Data)
                (ts : OracleTranscript (Router.Slots.Virtual.configuredProtocolSpec host.exit gs))
                (tc : OracleTranscript (PFunctor.FreeM.append
                  (host.runSpec (keyBatch host source.links).toBatch) fun _ =>
                    PFunctor.FreeM.append host.afterBatchSpec fun _ => OracleProtocolSpec.done)),
                let q := (slots r.layout.front.slots).eval (draw data).2.2 ts
                let y := ((source.run (bind.statement q.2.1)).eval q.2.2 tc).2.1
                ∀ family : Family,
                  let found := Crossings.fromRouter y.after family
                  let occupied := (portGeometry setup.placed.frame).occupied family
                  (occupied = true ↔ ∃ x : JoinHost.CrossingInput bundle, found = some x ∧
                    x.crossing.gather ∈ gs ∧ x.crossing.ram ∈ gs) ∧
                  (occupied = false ↔ found = none) ∧
                  (occupied = true →
                    (∀ (u : Reduce.Ports.Epoch1.Input (.ofPlaced setup.placed.frame))
                        (params : Parameters (.ofPlaced setup.placed.frame) family),
                      (oneHotMember (.ofPlaced setup.placed.frame) family u params).sum
                        (placedRows setup.placed.frame (setup.placed.bit data)) = 0) →
                    ∃ x : JoinHost.CrossingInput bundle, found = some x ∧
                      x.crossing.family = family ∧
                      x.crossing.gather ∈ gs ∧ x.crossing.ram ∈ gs ∧
                      PairedReads (bridge := b) setup.placed route data x.crossing ∧
                      ((setup.placed.frame.census family).live = 0 →
                        x.crossing.gather.products.map (fun p => p.pairing b.logT data) = [0] ∧
                        x.crossing.ram.products.map (fun p => p.pairing b.logT data) = [0, 0])) := by
  intro r b result
  have order := (setup.order_exists split out output).choose_spec
  have report := setup.registered_output split out output
  refine ⟨order.1, order.2.1, r.order.registeredView_composition.trans setup.sources,
    report.1, report.2.1, report.2.2, ?_⟩
  intro point coeffs draw cov first s
  refine ⟨fun _ => rfl, ?_⟩
  intro samples gs parts host bind
  have geom := matchesGeometry_of_families host (geometry := .ofPlaced setup.placed.frame)
    (integer := setup.placed.frame.placement.integer.isSome) rfl
  refine ⟨⟨configuration, setup.load.trans geom.load.symm, setup.store.trans geom.store.symm⟩, ?_⟩
  intro m integer source slots
  refine ⟨gather_order s first samples, ?_, rfl, ?_⟩
  · intro load store
    refine (layout first s samples).1.trans ?_
    change Reduce.Ports.occupiedFamilies (portGeometry setup.placed.frame) = [.store]
    simp [Reduce.Ports.occupiedFamilies, load, store]
  intro data ts tc q y family found occupied
  have pick := selection (bridge := b) (placed := setup.placed) first s samples parts
    source.links y family
  refine ⟨pick.1, pick.2, ?_⟩
  intro active checks
  obtain ⟨x, hx, traceMem, ramMem⟩ := pick.1.mp active
  have kind := (registered_of_selected (host := host) (after := y.after)
    (family := family) (input := x) hx).2
  have reads := selected_m_reads (bridge := b) (placed := setup.placed)
    r.layout pointer route cov samples parts y.after (family := family) (input := x) hx data checks
  have live := selected_m_live_routing (bridge := b) (placed := setup.placed)
    r.layout pointer route cov samples parts y.after (family := family) (input := x) hx data checks
  refine ⟨x, hx, kind, traceMem, ramMem, reads.2.2, ?_⟩
  intro empty
  apply live.2.2.1
  change (setup.placed.frame.census x.crossing.family).live = 0
  rw [kind, empty]

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration.Placed
