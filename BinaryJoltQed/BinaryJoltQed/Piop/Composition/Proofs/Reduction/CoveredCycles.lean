import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.CoverageJoin
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.Exchange
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.ResumeCycles

/-!
# Resuming checked cycles after M coverage and grouped slots

The coverage return fixes the first provider. The exchange adds the occupied
crossings and hands its indexed slot result directly to the five native routers.
The callback consumes only the cycle and integer transcripts. A datum witnesses
the sparse window calculation, while evaluation uses the data returned at each cut.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open Interactive Interaction PFunctor Verifier Verifier.Transcript Router.Cycles
open Integer Integer.Bridge Protocol Hosted
open Integer.Records (SparseOutput)
open Straddle (Family)
open Commitment (Closing)
open private ResumeCycles.step_eval ResumeCycles.checked_head from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.ResumeCycles
open private postMoves from BinaryJoltQed.Piop.Composition.Proofs.Reduction.UniformSchedule

namespace IntegerHost

open private reservedCycles joinedCore prefix_specs registration_sizes from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.EnclosingInteger
open private integerMoves registered_plan planned from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.IntegerSchedule
open private m_first coverage_keeps from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.ConcreteInteger

namespace CoveredCycles

variable {B : OracleBundle} {b : BridgeView B} {p : Placement (committedTable b)}

/-- Fix the routing on the placed sheets before either family replies.
`crates/binary-jolt-verifier/src/stages/router/slots/verify.rs::from_upstream` -/
def routing (placed : Placement (committedTable b)) :
    Router.Slots.NativeRouting ⟨b.admitted.logT⟩ B where
  configuration := b.bytecode.configuration
  factorTriple fixed data :=
    let witness := outerWitness (oracles := cycleOracles b) placed b.bytecode data
    (Router.Slots.outerFactor fixed (Tables.laneA witness),
      Router.Slots.outerFactor fixed (Tables.laneB Encoding.theta witness),
      Router.Slots.outerFactor fixed (Tables.laneC Encoding.theta witness))
  routeWeight := Router.Slots.configuredWeight (Router.Slots.canonicalRoutes
    b.bytecode.configuration b.admitted.widths b.admitted.lowestAddress.toBitVec
    ((portGeometry placed.frame).occupied .load))
  foldTable data point router index selector :=
    let bits := fieldTable (Placed.trace placed data)
    ∑ cycle, Router.Slots.cycleWeight point cycle *
      (Constraints.Run.Epoch1.source b.admitted.widths bits (Placed.rows placed data)
        b.bytecode.pub b.bytecode.configuration.zicclsm ((portGeometry placed.frame).occupied .load)
        router.toLane index cycle *
        Tables.select b.admitted.widths bits b.bytecode.pub router.toLane selector cycle)

variable (front : IntegerLayout p) (fit : BridgeShape p) (pointer : ℕ → ℕ)
    (route : Family → ℕ → ℕ) (cov : Coverage b)

/-- The slot input comes from the same joint report as the coverage endpoints. -/
def closing : Closing p :=
  ⟨fromM front pointer cov, route, routing p, front.front.slots⟩

abbrev gathers (xs : Selections p.frame) :=
  GroupedSlots.Gs p b.bytecode (closing front pointer route cov) xs

abbrev Result (xs : Selections p.frame) :=
  SlotResult b.admitted p.frame (gathers front pointer route cov xs)

/-- M alone already forces the prefix, including on an idle reservation.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body` -/
theorem registration (xs : Selections p.frame) :
    let src := Placed.fixed p b.bytecode route
    let weights := gatherWeight b.registration b.live cov.membershipPoint cov.coefficients
    let gs := gathers front pointer route cov xs
    gs ≠ [] ∧ gs = mGathers b weights cov.gatherValues pointer ++
      ((xs.load.entry src).toList ++ (xs.store.entry src).toList).flatMap
        (fun c => [c.gather, c.ram]) := by
  intro src weights gs
  exact ⟨(registration_sizes front pointer src cov xs).1, m_first front pointer cov src xs⟩

def joined (xs : Selections p.frame) : MJoin b :=
  let first := fromM front pointer cov
  let src := Placed.fixed p b.bytecode route
  let host := cycleHost (oracles := cycleOracles b) first src xs (parts front pointer route cov xs)
  ⟨host, cov, pointer, rfl, ⟨fit.load, fit.store⟩⟩

theorem integer (xs : Selections p.frame) : IntegerSource (joined front fit pointer route cov xs) p :=
  ⟨(parts front pointer route cov xs).contract, fit.configuration, rfl,
    layout (fromM front pointer cov) (Placed.fixed p b.bytecode route) xs⟩

/-- M, the optional column reads and the crossings share one joined member. -/
theorem joined_size (xs : Selections p.frame) :
    let reg := (joined front fit pointer route cov xs).toJoinHost.registered
    reg.joins = true ∧
      reg.outputCount = b.sourceCount + (Integer.Bridge.readPlan b).length +
        (families p.frame).crossingCount :=
  (registration_sizes front pointer (Placed.fixed p b.bytecode route) cov xs).2

/-- The whole slot output is the statement, including the pending split.
The native view reads the returned points and folds. -/
theorem binding_eq (xs : Selections p.frame) (out : Result front pointer route cov xs) :
    let m := joined front fit pointer route cov xs
    let i := integer front fit pointer route cov xs
    i.checked.routing = (closing front pointer route cov).routing ∧
      m.toJoinHost.native.batch.count = 5 ∧
      m.toJoinHost.slots out = out ∧
      m.toJoinHost.native.view out = inputOf b.admitted p.frame
        (gathers front pointer route cov xs) out :=
  ⟨rfl, rfl, rfl, rfl⟩

/-- Preparation, memory, bytecode, reduction and the front's opening. -/
def remaining : Moves :=
  integerMoves b.admitted p.frame front.reservation front.front.stage.plan.layout
    front.front.stage.levels.nonterminalCount

def localTail : Moves :=
  (reservedCycles b p.frame 5).followedBy (remaining front)

/-- The join adds one member before the crossing keys. The output vector
counts all M sources and reads, including the case of no column reads. -/
theorem schedule (xs : Selections p.frame) :
    (localTail front).spec =
      FreeM.append (integer front fit pointer route cov xs).checked.checkedSpec
        (fun _ => (remaining front).spec) := by
  have same := (prefix_specs front pointer (Placed.fixed p b.bytecode route) cov xs
    (parts front pointer route cov xs) (integer front fit pointer route cov xs).checked).2
  exact congrArg (fun spec : OracleProtocolSpec =>
    FreeM.append spec fun _ => (remaining front).spec) same.symm

variable (certificate : PointerCertificateView b) (access : FrontAccess front) (seed : B.Data)

include seed in
/-- The seed is used only to recover the sparse windows. -/
theorem remaining_follows (xs : Selections p.frame) :
    let m := joined front fit pointer route cov xs
    let i := integer front fit pointer route cov xs
    ∀ y, (withInteger m i certificate front access y).Follows (remaining front).spec :=
  (integer_schedule_of_data front seed fit pointer route cov xs certificate access).1

/-- Start with the pending split, without invoking the slot batch again. -/
def batches (xs : Selections p.frame) (out : Result front pointer route cov xs) : Batches B :=
  IntegerSource.script (joined front fit pointer route cov xs)
    (integer front fit pointer route cov xs) certificate front access out

include seed in
theorem follows (xs : Selections p.frame) (out : Result front pointer route cov xs) :
    (batches front fit pointer route cov certificate access xs out).Follows (localTail front).spec :=
  ⟨(remaining front).spec, schedule front fit pointer route cov xs,
    remaining_follows front fit pointer route cov certificate access seed xs⟩

/-- The dependent callback expected by the grouped exchange. -/
def run (xs : Selections p.frame) (out : Result front pointer route cov xs) :
    Script B .empty Unit (localTail front).spec :=
  (batches front fit pointer route cov certificate access xs out).run _
    (follows front fit pointer route cov certificate access seed xs out)

private theorem staged_eval {a : Admitted} {o : ConfiguredOracles a}
    {v : Reduce.Cycles.TableView a o.bundle} {placed : Placement v} {host : JoinHost a o}
    (source : CycleSource host placed) (stmt : host.Statement)
    (rest : CycleResult host source.links placed → Batches o.bundle)
    {wire tail : OracleProtocolSpec} (same : wire = FreeM.append source.checkedSpec (fun _ => tail))
    (runs : ∀ x, (rest x).Follows tail) (h : (source.staged stmt rest).Follows wire)
    (script : Script o.bundle .empty Unit wire)
    (eq : script = (source.staged stmt rest).run wire h)
    (d : o.bundle.Data) (tr : OracleTranscript wire) :
    let split := Generic.Transcript.split source.checkedSpec (fun _ => tail)
      (cast (congrArg (fun w => OracleTranscript w) same) tr)
    let q := (source.run stmt).eval d split.1
    let last := ((rest q.2.1).run tail (runs q.2.1)).eval q.2.2 split.2
    script.eval d tr = (q.1 ++ last.1, last.2) := by
  subst script
  exact ResumeCycles.step_eval (spec := source.checkedSpec) (tail := tail)
    (source.run stmt) source.checkedPhases rest runs same h d tr

set_option maxHeartbeats 1000000 in
/-- The reported contribution and shared pointer draws belong to the integer
continuation on the returned cycle data. Earlier failed checks are retained.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
theorem run_eval (xs : Selections p.frame) (out : Result front pointer route cov xs)
    (d : B.Data) (tr : OracleTranscript (localTail front).spec) :
    let m := joined front fit pointer route cov xs
    let i := integer front fit pointer route cov xs
    let tail := (remaining front).spec
    let split := Generic.Transcript.split i.checked.checkedSpec (fun _ => tail)
      (cast (congrArg (fun w => OracleTranscript w) (schedule front fit pointer route cov xs)) tr)
    let q := (i.checked.run out).eval d split.1
    let last := ((withInteger m i certificate front access q.2.1).run tail
      (remaining_follows front fit pointer route cov certificate access seed xs q.2.1)).eval
        q.2.2 split.2
    (run front fit pointer route cov certificate access seed xs out).eval d tr =
      (q.1 ++ last.1, last.2) := by
  intro m i tail
  exact staged_eval (wire := (localTail front).spec) (tail := tail) i.checked out
    (withInteger m i certificate front access) (schedule front fit pointer route cov xs)
    (remaining_follows front fit pointer route cov certificate access seed xs)
    (follows front fit pointer route cov certificate access seed xs out)
    (run front fit pointer route cov certificate access seed xs out) rfl d tr

set_option maxHeartbeats 1000000 in
/-- Even a malformed pending vector reaches this check on the unchanged return.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::Pending::split` -/
theorem pending_split (xs : Selections p.frame) (out : Result front pointer route cov xs)
    (d : B.Data) (tr : OracleTranscript (localTail front).spec) :
    let m := joined front fit pointer route cov xs
    ((run front fit pointer route cov certificate access seed xs out).eval d tr).1.head? =
      some ⟨"ProofShape: pending split", m.toJoinHost.registered.splits
        (domain := ⟨b.admitted.logT⟩) (exit := m.toJoinHost.exit) out⟩ := by
  intro m
  rw [run_eval front fit pointer route cov certificate access seed xs out d tr]
  exact ResumeCycles.checked_head (integer front fit pointer route cov xs).checked out d _ _

/-- The grouped reader fixes its wire before coverage returns. The M-only
branch uses the configured prefix even if all its reserved ranks are idle. -/
def moves : Moves :=
  letI : Choreo.HasUniformChallenges (localTail front).spec := ⟨(localTail front).uniform⟩
  Moves.batch (GroupedSlots.wire p.frame (localTail front).spec)

def afterCoverage : Script B .empty Unit (moves front).spec :=
  GroupedSlots.run (q := (localTail front).spec) p b.bytecode (closing front pointer route cov)
    (AdmittedShape.coverage_active front pointer cov) (Batches.discard B ())
    (run front fit pointer route cov certificate access seed)

/-- Failure at either value message stops before that family's gather.
Otherwise the callback sees exactly the configured slot return and its datum. -/
theorem afterCoverage_eval (d : B.Data) (tr : OracleTranscript (moves front).spec) :
    let c := closing front pointer route cov
    let result := (afterCoverage front fit pointer route cov certificate access seed).eval d tr
    (result = (Choreo.check "misaligned value identity" false (Batches.discard B ())).eval d ⟨⟩ ∧
      result.1.all Choreo.VerifierCheck.holds = false) ∨
    ∃ (xs : Selections p.frame)
        (t : OracleTranscript (Router.Slots.Virtual.configuredProtocolSpec
          (families p.frame).exitShape (gathers front pointer route cov xs)))
        (rest : OracleTranscript (localTail front).spec),
      let slot := (GroupedSlots.slots p b.bytecode c xs).eval d t
      let later := (run front fit pointer route cov certificate access seed xs slot.2.1).eval
        slot.2.2 rest
      slot.2.2 = d ∧ Native.Counted (domain := ⟨b.admitted.logT⟩)
        (exit := (families p.frame).exitShape) (gathers front pointer route cov xs) slot.2.1 ∧
      result = (slot.1 ++ later.1, later.2) := by
  intro c result
  have eval := GroupedSlots.run_eval (q := (localTail front).spec) p b.bytecode c
    (AdmittedShape.coverage_active front pointer cov) (Batches.discard B ())
    (run front fit pointer route cov certificate access seed) d tr
  rcases eval with stop | ⟨xs, t, rest, eq⟩
  · exact Or.inl stop
  · obtain ⟨data, counted⟩ := GroupedSlots.slots_eval p b.bytecode c xs d t
    exact Or.inr ⟨xs, t, rest, data, counted, eq⟩

/-- The public dimensions needed for the grouped child after the coverage cut. -/
def wireAt (a : Admitted) (frame : Spec.Epoch1.PlacedHeader)
    (reservation : Spec.IntegerPlacement) (layout : Integer.Records.MLayout)
    (levels : ℕ) (w : RecordWindows) : OracleProtocolSpec :=
  let fs := families frame
  let cycles := (joinedCore a.logT fs 5 (w.sources + w.reads + fs.crossingCount)).followedBy
    ((postMoves fs).followedBy .done)
  GroupedSlots.wire frame (cycles.followedBy (integerMoves a frame reservation layout levels)).spec

include seed in
theorem planned_wire :
    (moves front).spec = wireAt b.admitted p.frame front.reservation
      front.front.stage.plan.layout front.front.stage.levels.nonterminalCount
      (planned p.frame front.reservation front.front.stage.plan.layout) := by
  dsimp only [moves, Moves.batch, localTail, reservedCycles, remaining, wireAt]
  rw [← registered_plan front seed]
  rfl

section Report

variable {committed : CommittedFront} {queries : FrontOracles B committed.stage}
    (setup : FrontSetup committed queries)
    (configuration : setup.bridge.bytecode.configuration =
      setup.placed.frame.registration.configuration)
    (split : committed.stage.Split)
    (sparse : SparseOutput committed.stage.Stage (committed.stage.sparseShape split).drawCount)
    (output : HostOutput (outerShape setup.bridge.logT)
      (Prologue.ofSparse queries split sparse).batch.shapes)

set_option maxRecDepth 8192 in
set_option maxHeartbeats 1000000 in
/-- Specialize the child to the actual coverage return of the rebound report.
The same datum, including any auxiliary commitment, witnesses the schedule
and enters the exchange. The coverage reader itself stays outside the child.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer` -/
theorem at_report (d : B.Data) :
    let r := setup.rebind split sparse output
    let view := r.order.registeredView
    let shape := CoverageJoin.reboundShape setup configuration split sparse output
    let batch := Prologue.ofSparse queries split sparse
    view.registration.endpointValues = (batch.finish (logT := setup.bridge.logT) output).endpoints.values ∧
      ∀ (t : OracleTranscript (coverageProtocolSpec view.logRecords view.registration.endpointCount))
        (tr : OracleTranscript (moves r.layout).spec),
        let q := (coverageProtocol view view.registration.endpointValues).eval d t
        let c := closing r.layout pointer route q.2.1
        let next := run r.layout shape pointer route q.2.1 r.certificate r.access q.2.2
        let child := afterCoverage r.layout shape pointer route q.2.1 r.certificate r.access q.2.2
        q.1 = [] ∧ q.2.2 = d ∧
          c.input = slotInput (domain := ⟨setup.bridge.logT⟩) (shapes := batch.batch.shapes) output ∧
          GroupedSlots.Evaluated setup.placed view.bytecode c (Batches.discard B ()) next
            q.2.2 (child.eval q.2.2 tr) := by
  intro r view shape batch
  have report := setup.registered_output split sparse output
  refine ⟨report.2.1, ?_⟩
  intro t tr q c next child
  have kept := coverage_keeps view d t
  exact ⟨kept.1, kept.2, report.2.2,
    GroupedSlots.run_eval (q := (localTail r.layout).spec) setup.placed view.bytecode c
      (AdmittedShape.coverage_active r.layout pointer q.2.1) (Batches.discard B ()) next q.2.2 tr⟩

end Report

end CoveredCycles

end IntegerHost

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
