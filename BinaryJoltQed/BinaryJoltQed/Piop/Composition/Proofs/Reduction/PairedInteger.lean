import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.PointerFinish

/-!
# Paired evaluations of the reserved M continuation

Split a single planned transcript at the four batch boundaries. Each side
passes its own evaluated claims and datum to the next batch. Accumulating
the checks on the left gives the order used by the pointer finish comparison,
including when the coverage equation or another early check fails.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open Interactive Interaction PFunctor Verifier Verifier.Transcript Router.Cycles
open Integer.Bridge Hosted
open Choreo (VerifierCheck)
open Straddle (Family)
open Reduce.Ports.Epoch1 (crossingShapes portProtocolSpec)
open private tail_eq_of_append_eq from BinaryJoltQed.Piop.Composition.Proofs.Carry
open private step_at from BinaryJoltQed.Piop.Composition.Proofs.Reduction.PortTransport

variable {B : OracleBundle}

section Bind

variable {X Y : Type} {spec tail : OracleProtocolSpec}

private abbrev FinalResult := List VerifierCheck × Unit × OracleBundle.empty.Data

private def prependChecks (prior : List VerifierCheck) (result : FinalResult) : FinalResult :=
  (prior ++ result.1, result.2)

private def Aligned (wire : OracleProtocolSpec) (prior prior' : List VerifierCheck)
    (d d' : B.Data) (L R : Batches B) : Prop :=
  ∀ (fl : L.Follows wire) (fr : R.Follows wire) (tr : OracleTranscript wire),
    prependChecks prior ((L.run wire fl).eval d tr) =
      prependChecks prior' ((R.run wire fr).eval d' tr)

-- The head transcript supplies a path even when some checks are false.
-- Cancel its schedule to recover the actual tail used by Batches.run.
private theorem split_step (first : Choreo .oracle (.base B) B Unit Unit X spec)
    (phases : PhaseMap spec) (k : X → Batches B)
    (run : (Batches.step first phases k).Follows (FreeM.append spec fun _ => tail))
    (prior : List VerifierCheck) (d : B.Data)
    (tr : OracleTranscript (FreeM.append spec fun _ => tail)) :
    let pieces := Generic.Transcript.split spec (fun _ => tail) tr
    let x := first.eval d pieces.1
    ∃ h : (k x.2.1).Follows tail,
      prependChecks prior (((Batches.step first phases k).run _ run).eval d tr) =
        prependChecks (prior ++ x.1) (((k x.2.1).run tail h).eval x.2.2 pieces.2) := by
  intro pieces x
  have schedule : ∃ t : OracleProtocolSpec,
      (FreeM.append spec fun _ => tail) = (FreeM.append spec fun _ => t) ∧
      ∀ v, (k v).Follows t := run
  obtain ⟨t, eq, runs⟩ := schedule
  have same : tail = t := tail_eq_of_append_eq pieces.1.path eq
  subst t
  refine ⟨runs x.2.1, (congrArg (prependChecks prior)
    (step_at first phases id k runs d tr)).trans ?_⟩
  let last := ((k x.2.1).run tail (runs x.2.1)).eval x.2.2 pieces.2
  exact congrArg (fun checks => (checks, last.2)) (List.append_assoc prior x.1 last.1).symm

private theorem paired_step {first : Choreo .oracle (.base B) B Unit Unit X spec}
    {second : Choreo .oracle (.base B) B Unit Unit Y spec}
    {phases phases' : PhaseMap spec} {l : X → Batches B} {r : Y → Batches B}
    {prior prior' : List VerifierCheck} {d d' : B.Data}
    (next : ∀ head : OracleTranscript spec,
      let x := first.eval d head
      let y := second.eval d' head
      Aligned tail (prior ++ x.1) (prior' ++ y.1) x.2.2 y.2.2 (l x.2.1) (r y.2.1)) :
    Aligned (FreeM.append spec fun _ => tail) prior prior' d d'
      (.step first phases l) (.step second phases' r) := by
  intro fl fr tr
  obtain ⟨hl, left⟩ := split_step first phases l fl prior d tr
  obtain ⟨hr, right⟩ := split_step second phases' r fr prior' d' tr
  let pieces := Generic.Transcript.split spec (fun _ => tail) tr
  exact left.trans ((next pieces.1 hl hr pieces.2).trans right.symm)

private theorem aligned_finish {L R : Batches B} {prior prior' : List VerifierCheck}
    {d d' : B.Data}
    (finish : ∃ (fl : L.Follows tail) (fr : R.Follows tail), ∀ tr : OracleTranscript tail,
      let x := (L.run tail fl).eval d tr
      let y := (R.run tail fr).eval d' tr
      x = y ∧ prior ++ x.1 = prior' ++ y.1 ∧
        (prior ++ x.1).all VerifierCheck.holds = (prior' ++ y.1).all VerifierCheck.holds) :
    Aligned tail prior prior' d d' L R := by
  obtain ⟨_, _, same⟩ := finish
  intro fl fr tr
  exact congrArg₂ Prod.mk (same tr).2.1 (congrArg Prod.snd (same tr).1)

private theorem unprefix {prior prior' : List VerifierCheck} {x y : FinalResult}
    (same : prior = prior') (full : prependChecks prior x = prependChecks prior' y) :
    x = y ∧ prior ++ x.1 = prior' ++ y.1 ∧
      (prior ++ x.1).all VerifierCheck.holds = (prior' ++ y.1).all VerifierCheck.holds := by
  subst prior'
  have ordered : prior ++ x.1 = prior ++ y.1 := congrArg Prod.fst full
  have rest := congrArg Prod.snd full
  exact ⟨Prod.ext ((List.append_inj ordered rfl).2) rest, ordered,
    congrArg (fun cs : List VerifierCheck => cs.all VerifierCheck.holds) ordered⟩

end Bind

namespace IntegerHost

open private integerMoves finishMoves registered_plan auxiliary from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.IntegerSchedule

variable {b : BridgeView B} {p : Placement (committedTable b)}

private abbrev lastWire (front : IntegerLayout p) (access : FrontAccess front) :=
  (finishMoves (tableWindows b.bytecode (committedTable b) (portGeometry p.frame))
    p.frame (registeredWindows b (Integer.Bridge.readPlan b) front.front.endpoints)
    access.opening.hasAuxiliary).spec

private abbrev readWire (placed : Placement (committedTable b)) :=
  let plan := (Epoch1.readPlan (portGeometry placed.frame)).toPortPlan
  let config := readConfig b.bytecode
  Memory.Read.configuredProtocolSpec plan config.logKRam config.logT

private abbrev valueWire (placed : Placement (committedTable b)) :=
  let plan := (Epoch1.readPlan (portGeometry placed.frame)).toPortPlan
  Memory.Value.valueEvaluationProtocolSpec b.admitted.logT (Memory.Read.writerCount plan)

private abbrev hostedWire (placed : Placement (committedTable b))
    (certificate : PointerCertificateView b) :=
  let coeff := Fin (17 + Memory.Bytecode.addedDraws b.bytecode
    (bytecodeOccupancy placed.frame)) → F128
  OracleProtocolSpec.challenge coeff
    (FreeM.append (portProtocolSpec (.ofPlaced placed.frame) (addressShape b.admitted)
      [recordShape b certificate]) fun _ => OracleProtocolSpec.done)

-- Reindex the entire comparison once, before splitting either evaluation.
private theorem planned_wire {m : MJoin b} (i : IntegerSource m p)
    (front : IntegerLayout p) (access : FrontAccess front)
    (certificate : PointerCertificateView b) (data : B.Data) :
    (integerMoves b.admitted p.frame front.reservation front.front.stage.plan.layout
      front.front.stage.levels.nonterminalCount).spec =
      FreeM.append (Ledger.sharedRecordProtocolSpec b certificate (Integer.Bridge.readPlan b).length)
        fun _ => FreeM.append (readWire p) fun _ => FreeM.append (valueWire p)
          fun _ => FreeM.append (hostedWire p certificate) fun _ => lastWire front access := by
  unfold integerMoves
  rw [← i.configuration, ← p.sheets, ← registered_plan front data, ← auxiliary front access]
  unfold hostedWire
  rw [preparation_eq b certificate (Integer.Bridge.readPlan b) front.front.endpoints,
    record_window b certificate (Integer.Bridge.readPlan b) front.front.endpoints]
  rfl

-- Keep the cycle results abstract while opening the four binds. The memory
-- claims stay indexed by their respective sources all the way to the finish.
set_option maxRecDepth 16384 in
set_option maxHeartbeats 900000 in
private theorem join_steps (m n : MJoin b) (i : IntegerSource m p) (j : IntegerSource n p)
    (front : IntegerLayout p) (access : FrontAccess front)
    (y : CycleResult m.toJoinHost i.checked.links p)
    (z : CycleResult n.toJoinHost j.checked.links p)
    (certificate : PointerCertificateView b)
    (prior prior' : List VerifierCheck) (d d' : B.Data) :
    let s := i.checked
    let t := j.checked
    let reads := Integer.Bridge.readPlan b
    let geometry := portGeometry p.frame
    let plan := (Epoch1.readPlan geometry).toPortPlan
    let config := readConfig b.bytecode
    let mc := MemoryClaims (geometry := geometry) b.bytecode (committedTable b)
    let prepare := Ledger.prepareSharedRecords b certificate
      (m.toJoinHost.cyclePoint y.after.output) reads.length (m.mInput y.after.output y.after.outcome)
    let prepare' := Ledger.prepareSharedRecords b certificate
      (n.toJoinHost.cyclePoint z.after.output) reads.length (n.mInput z.after.output z.after.outcome)
    (∀ (tr : OracleTranscript (Ledger.sharedRecordProtocolSpec b certificate reads.length))
        (trRead : OracleTranscript (readWire p)) (trValue : OracleTranscript (valueWire p))
        (trJoint : OracleTranscript (hostedWire p certificate)),
      let a := prepare.eval d tr
      let a' := prepare'.eval d' tr
      let prepared := a.2.1.2
      let prepared' := a'.2.1.2
      let replay := fun (Z : MemorySources B) (trace : B.Data → BitTable b.admitted)
          (src : Memory.Read.ReadSources config)
          (fields : Fin (memoryExitShape geometry).fieldCount → F128) (datum : B.Data) =>
        let target := slotTarget geometry fields
        let rd := (Memory.Read.Epoch1.readProtocol config B trace (Epoch1.readPlan geometry)
          (readHooks (geometry := geometry) b.bytecode Z)
          (src.toInput, target)).eval datum trRead
        let val := (Memory.Value.recordProtocol _
          (valueView (geometry := geometry) b.bytecode (committedTable b) Z src)
          (Memory.Read.ConfiguredOutput.native plan rd.2.1)).eval rd.2.2 trValue
        let c : mc Z := ⟨src, target, slotTarget_present geometry fields, rd.2.1, val.2.1.2⟩
        (rd.1, val.1, c, val.2.2)
      let mem := replay ((Crossings.fromRouter y.after).sources s.records)
        s.trace (y.reads b.bytecode) y.fields a.2.2
      let mem' := replay ((Crossings.fromRouter z.after).sources t.records)
        t.trace (z.reads b.bytecode) z.fields a'.2.2
      let x := (s.bytecodeProtocol y mem.2.2.1 [integerRecord m y.after prepared] ()).eval
        mem.2.2.2 trJoint
      let x' := (t.bytecodeProtocol z mem'.2.2.1 [integerRecord n z.after prepared'] ()).eval
        mem'.2.2.2 trJoint
      let checks := (((prior ++ a.1) ++ mem.1) ++ mem.2.1) ++ x.1
      let checks' := (((prior' ++ a'.1) ++ mem'.1) ++ mem'.2.1) ++ x'.1
      let shapes := crossingShapes (.ofPlaced p.frame)
      let ptr := integerTensors m y.after prepared (shapes := shapes) x.2.1.hosted
      let ptr' := integerTensors n z.after prepared' (shapes := shapes) x'.2.1.hosted
      let advice := front.front.endpoints.advice.map (front.physical.adviceClaim (committedTable b))
      let u := x.2.1.ports
      let w := x'.2.1.ports
      let L := s.finish y mem.2.2.1 x.2.1.address
        (fun _ => ⟨integerColumn m y.after prepared, ptr ++ advice⟩)
        u.draws u.point u.fields access.opening
      let R := t.finish z mem'.2.2.1 x'.2.1.address
        (fun _ => ⟨integerColumn n z.after prepared', ptr' ++ advice⟩)
        w.draws w.point w.fields access.opening
      Aligned (lastWire front access) checks checks' x.2.2 x'.2.2 L R) →
    Aligned (integerMoves b.admitted p.frame front.reservation front.front.stage.plan.layout
      front.front.stage.levels.nonterminalCount).spec prior prior' d d'
      (withInteger m i certificate front access y) (withInteger n j certificate front access z) := by
  intro s t reads geometry plan config mc prepare prepare' ends
  rw [planned_wire i front access certificate d]
  let joint := FreeM.append (hostedWire p certificate) fun _ => lastWire front access
  let values := FreeM.append (valueWire p) fun _ => joint
  let ram := FreeM.append (readWire p) fun _ => values
  unfold withInteger
  refine paired_step (spec := Ledger.sharedRecordProtocolSpec b certificate reads.length)
    (tail := ram) ?_
  intro tr a a'
  refine paired_step (spec := readWire p) (tail := values) ?_
  intro trRead rd rd'
  refine paired_step (spec := valueWire p) (tail := joint) ?_
  intro trValue val val'
  refine paired_step (spec := hostedWire p certificate) (tail := lastWire front access) ?_
  intro trJoint x x'
  -- Normalize the table and wire indices without reducing the value protocol.
  have h := ends tr trRead trValue trJoint
  dsimp only [valueTables, Memory.Value.ValueConfig.withRecords, readWire, valueWire,
    hostedWire, IntegerSource.checked, cycleOracles, s, t, reads, geometry, plan, config,
    mc, prepare, prepare', a, a', rd, rd', val, val', x, x'] at h ⊢
  exact h

set_option maxRecDepth 32768 in
set_option maxHeartbeats 900000 in
/-- With a fixed reserved M front, pointer and coverage, transporting the cycle
parts along a change of crossing routes preserves the entire continuation.
The slots and cycles use corresponding typed transcripts. Both continuations
use one planned wire and start with their respective returned oracle data.
Equality includes the ordered checks, even for idle reservations, an empty
column plan or a rejected prefix. No acceptance or liveness premise is needed.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::prepare`,
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify`,
`crates/binary-jolt-verifier/src/verifier/reduce.rs::verify_stream`,
`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` -/
theorem paired_integer (front : IntegerLayout p) (access : FrontAccess front)
    (fit : BridgeShape p)
    (pointer : ℕ → ℕ) (cov : Coverage b) (xs : Selections p.frame)
    (ρ σ : Family → ℕ → ℕ)
    (parts : CycleParts (cycleOracles b) p.frame
      (register (fromM front pointer cov) (Placed.fixed p b.bytecode ρ) xs).gathers) :
    let e := fromM front pointer cov
    let l := Placed.fixed p b.bytecode ρ
    let r := Placed.fixed p b.bytecode σ
    let moved := transportParts (oracles := cycleOracles b) p b.bytecode e xs ρ σ parts
    let left := cycleHost (oracles := cycleOracles b) e l xs parts
    let right := cycleHost (oracles := cycleOracles b) e r xs moved
    let m : MJoin b := ⟨left, cov, pointer, rfl, ⟨fit.load, fit.store⟩⟩
    let n : MJoin b := ⟨right, cov, pointer, rfl, ⟨fit.load, fit.store⟩⟩
    let i : IntegerSource m p := ⟨parts.contract, fit.configuration, rfl, layout e l xs⟩
    let j : IntegerSource n p := ⟨moved.contract, fit.configuration, rfl, layout e r xs⟩
    let s := i.checked
    let t := j.checked
    let spec := fun h : JoinHost b.admitted (cycleOracles b) =>
      Router.Slots.Virtual.configuredProtocolSpec h.exit h.registered.gathers
    let moves := integerMoves b.admitted p.frame front.reservation front.front.stage.plan.layout
      front.front.stage.levels.nonterminalCount
    ∃ es : spec left = spec right, ∀ (d : B.Data) (ts : OracleTranscript (spec left)),
      let q := (Router.Slots.Virtual.configuredProtocol ⟨b.logT⟩ s.routing left.exit
        left.registered.gathers front.front.slots).eval d ts
      let q' := (Router.Slots.Virtual.configuredProtocol ⟨b.logT⟩ t.routing right.exit
        right.registered.gathers front.front.slots).eval d
          (cast (congrArg (fun w => OracleTranscript w) es) ts)
      ∃ ec : s.checkedSpec = t.checkedSpec, ∀ tc : OracleTranscript s.checkedSpec,
        let u := (s.run q.2.1).eval q.2.2 tc
        let w := (t.run q'.2.1).eval q'.2.2 (cast (congrArg (fun v => OracleTranscript v) ec) tc)
        let y := u.2.1
        let z := w.2.1
        q.1 = q'.1 ∧ q.2.2 = q'.2.2 ∧ u.1 = w.1 ∧ u.2.2 = w.2.2 ∧
        m.mInput y.after.output y.after.outcome = n.mInput z.after.output z.after.outcome ∧
        ∀ certificate : PointerCertificateView b,
          ∃ (fl : ∀ result, (withInteger m i certificate front access result).Follows moves.spec)
            (fr : ∀ result, (withInteger n j certificate front access result).Follows moves.spec),
            ∀ tr : OracleTranscript moves.spec,
              let x := ((withInteger m i certificate front access y).run moves.spec
                (fl y)).eval u.2.2 tr
              let x' := ((withInteger n j certificate front access z).run moves.spec
                (fr z)).eval w.2.2 tr
              let checks := (q.1 ++ u.1) ++ x.1
              let checks' := (q'.1 ++ w.1) ++ x'.1
              x = x' ∧ checks = checks' ∧
                checks.all VerifierCheck.holds = checks'.all VerifierCheck.holds := by
  intro e l r moved left right m n i j s t spec moves
  obtain ⟨es, slots⟩ := transported_pointer_finish front access fit pointer cov xs ρ σ parts
  obtain ⟨_, prepSlots⟩ := (transported_prepared_reads front fit pointer cov xs ρ σ parts).2
  refine ⟨es, ?_⟩
  intro d ts q q'
  obtain ⟨ec, cycles⟩ := slots d ts
  obtain ⟨_, prepCycles⟩ := prepSlots d ts
  refine ⟨ec, ?_⟩
  intro tc u w y z
  have prep := prepCycles tc
  have slotChecks : q.1 = q'.1 := prep.1
  have cycleChecks : u.1 = w.1 := prep.2.2.1
  refine ⟨slotChecks, prep.2.1, cycleChecks, prep.2.2.2.1, prep.2.2.2.2.2.2.2.1, ?_⟩
  intro certificate
  obtain ⟨_, endpoints⟩ := (cycles tc).2.2
  have path := endpoints certificate
  refine ⟨path.1, path.2.1, ?_⟩
  have aligned : Aligned moves.spec (q.1 ++ u.1) (q'.1 ++ w.1) u.2.2 w.2.2
      (withInteger m i certificate front access y) (withInteger n j certificate front access z) := by
    refine join_steps m n i j front access y z certificate (q.1 ++ u.1) (q'.1 ++ w.1)
      u.2.2 w.2.2 ?_
    intro head trRead trValue trJoint
    obtain ⟨contribution, draws, ⟨⟩⟩ := head
    have joint := (path.2.2 contribution draws).2.2 trRead trValue trJoint
    have result := aligned_finish joint.2.2.2.2.2.2.2.2.2.2.2.2
    dsimp +zetaDelta only [lastWire, readWire, valueWire, hostedWire,
      CycleSource.AddressCoefficients, cycleOracles] at result ⊢
    with_reducible exact result
  intro tr x x' checks checks'
  exact unprefix (congrArg₂ List.append slotChecks cycleChecks)
    (aligned (path.1 y) (path.2.1 z) tr)

end IntegerHost

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
