import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.IntegerSchedule

/-!
# Advice coverage on the reserved M path

The slot output supplies the checked cycle statement. Record preparation reads
the contribution at the head of the continuation on the resulting oracle data.
The charge bound covers the cycle fragment alone.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration.IntegerHost

open Interactive Interaction PFunctor FreeM Verifier Verifier.Transcript Router.Cycles
open Integer.Bridge Ledger Ledger.Epoch1
open Choreo (VerifierCheck)
open private integerMoves from BinaryJoltQed.Piop.Composition.Proofs.Reduction.IntegerSchedule

variable {bundle : OracleBundle} {bridge : BridgeView bundle}

/-- Cancel the common contribution message before identifying the remaining draws. -/
private theorem message_tail {left right : OracleProtocolSpec}
    (same : (OracleProtocolSpec.message F128 fun _ => left) =
      (OracleProtocolSpec.message F128 fun _ => right)) : left = right := by
  obtain ⟨_, children⟩ := (liftBind_inj _ _ _ _).mp same
  exact congrFun children (0 : F128)

/-- Recover the first check on the given transcript even though `Batches.run`
chooses its remaining schedule from a proof of `Follows`. -/
private theorem record_checked (certificate : PointerCertificateView bridge)
    (point : Fin bridge.logT → F128) (n : ℕ) (input : RecordPreparationInput bridge.sourceCount n)
    (rest : RecordPreparationInput bridge.sourceCount n × RecordPreparation bridge certificate n →
      Batches bundle)
    {later : OracleProtocolSpec}
    (h : (Batches.applyBatch (prepareSharedRecords bridge certificate point n) input
      (recordPhaseId bridge certificate n) rest).Follows
        (OracleProtocolSpec.message F128 fun _ => later))
    (data : bundle.Data) (tt : OracleTranscript (OracleProtocolSpec.message F128 fun _ => later))
    (check : ∀ (contribution : F128) (draws : Fin (pointerDrawCount bridge certificate + n) → F128),
      ((prepareSharedRecords bridge certificate point n input).eval data
        ⟨contribution, draws, ⟨⟩⟩).1 =
        [⟨"advice coverage", decide (contribution + input.otherCounts = input.advice)⟩])
    (accepted : (((Batches.applyBatch (prepareSharedRecords bridge certificate point n) input
      (recordPhaseId bridge certificate n) rest).run _ h).eval data tt).1.all
        VerifierCheck.holds = true) :
    let contribution : F128 := tt.1
    contribution + input.otherCounts = input.advice := by
  have follows : ∃ tail : OracleProtocolSpec,
      (OracleProtocolSpec.message F128 fun _ => later) =
        FreeM.append (sharedRecordProtocolSpec bridge certificate n) (fun _ => tail) ∧
      ∀ output, (rest output).Follows tail := h
  obtain ⟨tail, same, runs⟩ := follows
  have shape : later = OracleProtocolSpec.challenge
      (Fin (pointerDrawCount bridge certificate + n) → F128) tail := message_tail same
  subst later
  obtain ⟨contribution, draws, remaining⟩ := tt
  have checks := step_checks (tail := tail) (prepareSharedRecords bridge certificate point n input)
    (recordPhaseId bridge certificate n) rest runs data
    (Generic.Transcript.append (sharedRecordProtocolSpec bridge certificate n) (fun _ => tail)
      ⟨contribution, draws, ⟨⟩⟩ remaining)
  simp only [Generic.Transcript.split_append] at checks
  have passed := (checks.mp accepted).1
  rw [check contribution draws] at passed
  simpa only [List.all_cons, List.all_nil, Bool.and_true, decide_eq_true_eq] using passed

private theorem path_follows {X Y : Type} {s t u : OracleProtocolSpec}
    (slots : Script bundle bundle X s) (cycles : X → Script bundle bundle Y t)
    (sp : PhaseMap s) (cp : PhaseMap t) (rest : Y → Batches bundle)
    (runs : ∀ y, (rest y).Follows u) :
    (Batches.step slots sp fun x => Batches.step (cycles x) cp rest).Follows
      (FreeM.append s fun _ => FreeM.append t fun _ => u) :=
  ⟨FreeM.append t (fun _ => u), rfl, fun _ => ⟨u, rfl, runs⟩⟩

set_option maxHeartbeats 1000000 in
/-- Expose record preparation at a fixed cycle result, before specializing the
host and the continuation transcript to the evaluated path. -/
private theorem continuation_coverage {placed : Placement (committedTable bridge)}
    (m : MJoin bridge) (integer : IntegerSource m placed)
    (certificate : PointerCertificateView bridge) (front : IntegerLayout placed)
    (access : FrontAccess front) (result : CycleResult m.toJoinHost integer.checked.links placed)
    (data : bundle.Data)
    (check : ∀ (contribution : F128)
        (draws : Fin (pointerDrawCount bridge certificate +
          (Integer.Bridge.readPlan bridge).length) → F128),
      let after := result.after
      let input := m.mInput after.output after.outcome
      let point := m.toJoinHost.cyclePoint after.output
      ((prepareSharedRecords bridge certificate point (Integer.Bridge.readPlan bridge).length
        input).eval data ⟨contribution, draws, ⟨⟩⟩).1 =
          [⟨"advice coverage", decide (contribution + input.otherCounts = input.advice)⟩])
    (run : (withInteger m integer certificate front access result).Follows
      (integerMoves bridge.admitted placed.frame front.reservation front.front.stage.plan.layout
        front.front.stage.levels.nonterminalCount).spec)
    (tt : OracleTranscript (integerMoves bridge.admitted placed.frame front.reservation
      front.front.stage.plan.layout front.front.stage.levels.nonterminalCount).spec) :
    (((withInteger m integer certificate front access result).run _ run).eval
      data tt).1.all VerifierCheck.holds = true →
    let contribution : F128 := tt.1
    contribution + m.toJoinHost.otherCounts result.after.output result.after.outcome =
      m.toJoinHost.advice result.after.output := by
  exact record_checked certificate (m.toJoinHost.cyclePoint result.after.output)
    (Integer.Bridge.readPlan bridge).length (m.mInput result.after.output result.after.outcome)
    _ run data tt check

set_option maxHeartbeats 1800000 in
/-- One schedule fits all typed transcripts starting at the registered slots.
The cycle prefix ends at a failing terminal and includes the crossing draw
on success when present. The continuation checks its first message against
the output of the evaluated cycle batch.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles`,
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::read_coverage`,
`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::check_advice_coverage` -/
theorem reserved_path {placed : Placement (committedTable bridge)}
    (front : IntegerLayout placed) (fit : BridgeShape placed)
    (pointer : ℕ → ℕ) (route : Straddle.Family → ℕ → ℕ)
    (point : Fin bridge.logRecords → F128)
    (coeffs : Fin (bridge.registration.endpointCount + 2) → F128)
    (samples : Selections placed.frame) (metadata : Ledger.Epoch1.FrontShape) (data : bundle.Data) :
    let moves := integerMoves bridge.admitted placed.frame front.reservation
      front.front.stage.plan.layout front.front.stage.levels.nonterminalCount
    let draw := (coverageProtocol bridge bridge.registration.endpointValues).eval
      data ⟨point, coeffs, ⟨⟩⟩
    let cov : Coverage bridge := ⟨point, coeffs,
      gatherValue bridge.registration bridge.live point coeffs bridge.registration.endpointValues⟩
    let first := fromM front pointer cov
    let s := Placed.fixed placed bridge.bytecode route
    let reg := register first s samples
    let pieces := parts front pointer route cov samples
    let host := cycleHost (oracles := cycleOracles bridge) first s samples pieces
    let bind := binding (oracles := cycleOracles bridge) first s samples pieces
    let m : MJoin bridge := ⟨host, cov, pointer, rfl, ⟨fit.load, fit.store⟩⟩
    let integer : IntegerSource m placed :=
      ⟨pieces.contract, fit.configuration, rfl, layout first s samples⟩
    let source := integer.checked
    let sh := cycleReplay front metadata
    let spec := Router.Slots.Virtual.configuredProtocolSpec host.exit reg.gathers
    let slots := Router.Slots.Virtual.configuredProtocol ⟨bridge.logT⟩ source.routing
      host.exit reg.gathers front.front.slots
    draw = ([], cov, data) ∧
    ∀ (certificate : PointerCertificateView bridge) (access : FrontAccess front),
      let later := FreeM.append source.checkedSpec fun _ => moves.spec
      let schedule := FreeM.append spec fun _ => later
      let start := withM front pointer fit certificate access s cov samples pieces
      ∃ (runs : ∀ result, (withInteger m integer certificate front access result).Follows moves.spec)
        (h : start.Follows schedule),
        ∀ (ts : OracleTranscript spec) (tc : OracleTranscript source.checkedSpec)
            (tt : OracleTranscript moves.spec),
          let tr := Generic.Transcript.append spec (fun _ => later) ts
            (Generic.Transcript.append source.checkedSpec (fun _ => moves.spec) tc tt)
          let q := slots.eval draw.2.2 ts
          let y := (source.run (bind.statement q.2.1)).eval q.2.2 tc
          let k := (y.1.takeWhile VerifierCheck.holds).length
          let ok := y.1.all VerifierCheck.holds
          let batch := (Generic.Transcript.split (host.runSpec source.checkedBatch)
            (fun _ => FreeM.append host.afterBatchSpec fun _ => OracleProtocolSpec.done) tc).1
          let nodes := challengeNodesOn oracleRoles source.checkedSpec (Generic.Transcript.path tc)
          let stop : ℕ := if k = 0 then 0 else if k = bridge.logT + 3 then
              (challengeNodesOn oracleRoles (host.runSpec source.checkedBatch) batch.path).card
            else nodes.card
          let paid := (if ok then checkedCycleEvents sh else cycleBatchEvents sh).flatMap Event.nodes
          let after := y.2.1.after
          let contribution : F128 := tt.1
          let covered := contribution + host.otherCounts after.output after.outcome =
            host.advice after.output
          let accepted := ((start.run schedule h).eval draw.2.2 tr).1.all VerifierCheck.holds
          let continued := (((withInteger m integer certificate front access y.2.1).run moves.spec
            (runs y.2.1)).eval y.2.2 tt).1.all VerifierCheck.holds
          q.2.2 = data ∧
          (k = (if ok then bridge.logT + 5 else bridge.logT + 3) ∧
            y.1[bridge.logT + 3]? = some ⟨"router cycles", ok⟩ ∧
            stop = paid.length ∧
            stop = bridge.logT + 1 + (if sh.crossings.length = 0 then 0 else if ok then 2 else 1) ∧
            (sh.cycleEvents.flatMap Event.nodes).take stop = paid ∧
            (∑ c ∈ nodes.filter (fun c => before c < stop ∧ source.checkedPhases c ≠ none),
              (((cycleRows (checkedCycleEvents sh))[before c]?).map
                fun row => row.2.price.error).getD 0) =
              (paid.map fun node => node.price.error).sum ∧
            (paid.map fun node => node.price.error).sum ≤
              (((checkedCycleEvents sh).flatMap Event.nodes).map fun node => node.price.error).sum) ∧
          (accepted = true ↔ q.1.all VerifierCheck.holds = true ∧ ok = true ∧ continued = true) ∧
          (continued = true → covered) ∧ (accepted = true → covered) ∧
          (¬ covered → accepted = false) := by
  intro moves draw cov first s reg pieces host bind m integer source sh spec slots
  have charges := reserved_charges front fit pointer route point coeffs samples metadata data
  refine ⟨charges.1, ?_⟩
  intro certificate access later schedule start
  have fitted := integer_schedule_of_data front data fit pointer route cov samples certificate access
  have runs : ∀ result : CycleResult m.toJoinHost integer.checked.links placed,
      (withInteger m integer certificate front access result).Follows moves.spec := fitted.1
  have h : start.Follows schedule :=
    path_follows (s := spec) (t := source.checkedSpec) (u := moves.spec) slots
      (fun out => source.run (bind.statement out)) (PhaseMap.hosted .routerSlots 2)
      source.checkedPhases (withInteger m integer certificate front access) runs
  refine ⟨runs, h, ?_⟩
  intro ts tc tt tr q y k ok batch nodes stop paid after contribution covered accepted continued
  have here := charges.2.2.2.2 ts tc
  have stages : accepted = true ↔
      q.1.all VerifierCheck.holds = true ∧ ok = true ∧ continued = true :=
    (here.2.2.2.2 certificate access moves.spec runs tt).choose_spec
  have required : continued = true → covered :=
    continuation_coverage m integer certificate front access y.2.1 y.2.2
      (fitted.2 y.2.1 y.2.2) (runs y.2.1) tt
  have coverage : accepted = true → covered := fun pass => required (stages.mp pass).2.2
  exact ⟨here.1, here.2.2.2.1.2, stages, required, coverage, fun mismatch =>
    Bool.eq_false_iff.mpr (fun pass => mismatch (coverage pass))⟩

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration.IntegerHost
