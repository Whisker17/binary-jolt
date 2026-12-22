import BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.Commitment
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.UniformSchedule

/-!
# Resuming the original reader at cycles without an M reservation

The public slot routing is fixed before crossing registration. The selections
determine the native host, whose statement is the whole returned slot value.
The continuation starts with the pending split and runs through the original
opening on one schedule, even for returns outside the slot output language.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1

open Interactive Interaction PFunctor FreeM Verifier Verifier.Transcript Router.Cycles
open Integer.Bridge Protocol
open Spec.Epoch1 (Shape Instance)
open Commitment (reader)
open Straddle (Family)
open Router.Slots.Virtual (ConfiguredOutput RoutedGather)
open VirtualOperands (ExitShape)
open private run_applyBatch from BinaryJoltQed.Piop.Composition.Proofs.Carry
open private CycleSource.batch_checks CycleSource.run_checks from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.BatchRejection

namespace CrossingRegistration

open private cycleMoves memoryMoves router_specs memory_follows_all from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.UniformSchedule

namespace ResumeCycles

variable {s : Shape}

/-- Use the original bundle, including every growth sheet of the selected placement. -/
abbrev placement (i : Instance s) :=
  let r := reader i
  Original.placement i.frame r.admitted r.time r.ram r.widths

abbrev oracles (i : Instance s) :=
  Original.oracles i.frame (reader i).admitted (reader i).time

/-- The load reservation selects the routes. The factor triple and the five folds
read the same placed rows, independently of either response or pointer function.
`crates/binary-jolt-verifier/src/stages/router/slots/verify.rs::from_upstream` -/
def routing (i : Instance s) :
    Router.Slots.NativeRouting ⟨(reader i).admitted.logT⟩ (Original.bundle i.frame) where
  configuration := (reader i).program.configuration
  factorTriple fixed data :=
    let witness := outerWitness (oracles := oracles i) (placement i) (reader i).program data
    (Router.Slots.outerFactor fixed (Tables.laneA witness),
      Router.Slots.outerFactor fixed (Tables.laneB Encoding.theta witness),
      Router.Slots.outerFactor fixed (Tables.laneC Encoding.theta witness))
  routeWeight :=
    let r := reader i
    Router.Slots.configuredWeight (Router.Slots.canonicalRoutes r.program.configuration
      r.admitted.widths r.admitted.lowestAddress.toBitVec ((portGeometry i.frame).occupied .load))
  foldTable data point router index selector :=
    let r := reader i
    let bits := fieldTable (Placed.trace (placement i) data)
    ∑ cycle, Router.Slots.cycleWeight point cycle *
      (Constraints.Run.Epoch1.source r.admitted.widths bits (Placed.rows (placement i) data)
        r.program.pub r.program.configuration.zicclsm ((portGeometry i.frame).occupied .load)
        router.toLane index cycle *
        Tables.select r.admitted.widths bits r.program.pub router.toLane selector cycle)

/-- The suffix uses the program of the same reader as the cycle host. -/
abbrev memoryTail (i : Instance s) : Moves :=
  memoryMoves (oracles := oracles i) (reader i).program (placement i)

/-- One cycle batch and its memory, bytecode, reduction and opening continuation. -/
def localTail (i : Instance s) : Moves :=
  (cycleMoves (reader i).admitted.logT (families i.frame)).followedBy (memoryTail i)

/-- The terminal child for a rejected registration, before any further draws. -/
def stop (i : Instance s) : Script (Original.bundle i.frame) .empty Unit OracleProtocolSpec.done :=
  Batches.discard (Original.bundle i.frame) ()

variable (off : s.placement.integer = none) (i : Instance s)

abbrev first := noM (oracles := oracles i) (placement i) (congrArg Option.isSome off)

variable (route : Family → ℕ → ℕ) (xs : Selections i.frame)

abbrev sources := Placed.fixed (placement i) (reader i).program route

/-- The caller fixes the verifier pointer function before receiving either selection.
An occupied family contributes its trace and RAM gathers even at zero live count. -/
def plan : Native (oracles i) (placement i) where
  program := (reader i).program
  configuration := (reader i).config
  scope := (congrArg Bytecode.Configuration.InScope (reader i).config).trans i.scope
  absent := congrArg Option.isSome off
  load := xs.load.entry (sources i route)
  store := xs.store.entry (sources i route)
  loadKind := xs.load.kind (sources i route)
  storeKind := xs.store.kind (sources i route)
  layout := layout (first off i) (sources i route) xs

/-- Every selected host uses the routing available before registration. -/
theorem routing_eq : (plan off i route xs).source.routing = routing i := rfl

abbrev gathers := (register (first off i) (sources i route) xs).gathers

/-- This includes the native return when both selections are absent. -/
abbrev Result := SlotResult (reader i).admitted i.frame (gathers off i route xs)

theorem exit_eq : (plan off i route xs).host.exit = (families i.frame).exitShape :=
  congrArg Join.Families.exitShape (plan off i route xs).families

theorem gathers_eq : (plan off i route xs).host.registered.gathers = gathers off i route xs :=
  (Placed.noM_slots (oracles := oracles i) (placement i) (congrArg Option.isSome off)
    (sources i route) xs).2

/-- Change both indices together, without inspecting the returned coefficients. -/
theorem result_eq : Result off i route xs = (plan off i route xs).Statement :=
  congrArg₂ (ConfiguredOutput (bundle := Original.bundle i.frame) ⟨(reader i).admitted.logT⟩)
    (exit_eq off i route xs).symm (gathers_eq off i route xs).symm

variable (out : Result off i route xs)

/-- The prefix, port exit and pending claim travel with the native slot output.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body` -/
def statement : (plan off i route xs).host.Statement :=
  (plan off i route xs).binding.statement (cast (result_eq off i route xs) out)

theorem keeps :
    (plan off i route xs).host.slots (statement off i route xs out) =
      cast (result_eq off i route xs) out :=
  (plan off i route xs).binding.keeps (cast (result_eq off i route xs) out)

private theorem slot_cast {B : OracleBundle} {domain : Router.Slots.TraceDomain}
    {e e' : ExitShape} {gs gs' : List (RoutedGather B)}
    (exit : e = e') (entries : gs = gs')
    (same : ConfiguredOutput domain e gs = ConfiguredOutput domain e' gs')
    (v : ConfiguredOutput domain e gs) :
    Join.slotOutput (domain := domain) (exit := e') gs' (cast same v) =
      Join.slotOutput (domain := domain) (exit := e) gs v := by
  subst e' gs'
  rfl

/-- The cycle point, slot point and all five folds come from this very return.
`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::from_upstream` -/
theorem input_eq :
    (plan off i route xs).host.native.view (statement off i route xs out) =
      inputOf (reader i).admitted i.frame (gathers off i route xs) out := by
  let p := plan off i route xs
  exact (p.binding.input (cast (result_eq off i route xs) out)).trans
    (congrArg (Join.cycleInput (reader i).admitted)
      (slot_cast (domain := ⟨(reader i).admitted.logT⟩) (exit_eq off i route xs).symm
        (gathers_eq off i route xs).symm (result_eq off i route xs) out))

/-- Start at the checked cycle batch. Registration and slots have already run. -/
def batches : Batches (Original.bundle i.frame) :=
  let p := plan off i route xs
  p.source.noIntegerScript p.absent (Original.access i.frame (reader i).admitted)
    (statement off i route xs out)

theorem schedule :
    (localTail i).spec = FreeM.append (plan off i route xs).source.checkedSpec
      (fun _ => (memoryTail i).spec) :=
  congrArg (fun spec : OracleProtocolSpec => FreeM.append spec fun _ =>
    (memoryTail i).spec) (router_specs (plan off i route xs)).2.symm

/-- No validity condition on the slot result or any intermediate report. -/
theorem follows : (batches off i route xs out).Follows (localTail i).spec :=
  let p := plan off i route xs
  ⟨(memoryTail i).spec, schedule off i route xs,
    memory_follows_all p.source p.absent (Original.access i.frame (reader i).admitted)⟩

/-- Success callback for the exchange on the original sheets. -/
def run : Script (Original.bundle i.frame) .empty Unit (localTail i).spec :=
  (batches off i route xs out).run (localTail i).spec (follows off i route xs out)

private theorem step_eval {B : OracleBundle} {X : Type} {spec tail wire : OracleProtocolSpec}
    (batch : Script B B X spec) (phases : PhaseMap spec) (rest : X → Batches B)
    (runs : ∀ x, (rest x).Follows tail) (same : wire = FreeM.append spec (fun _ => tail))
    (h : (Batches.step batch phases rest).Follows wire)
    (d : B.Data) (tr : OracleTranscript wire) :
    let parts := Generic.Transcript.split spec (fun _ => tail)
      (cast (congrArg (fun w => OracleTranscript w) same) tr)
    let q := batch.eval d parts.1
    let last := ((rest q.2.1).run tail (runs q.2.1)).eval q.2.2 parts.2
    ((Batches.step batch phases rest).run wire h).eval d tr = (q.1 ++ last.1, last.2) := by
  subst wire
  intro parts q last
  have bind : (Batches.step batch phases rest).run _ h =
      batch.bind (fun x => (rest x).run tail (runs x)) :=
    run_applyBatch (fun _ : Unit => batch) id phases (fun _ : Unit => rest)
      (fun _ => runs) (fun _ => h) () tr
  rw [bind]
  conv_lhs => rw [← Generic.Transcript.append_split spec (fun _ => tail) tr]
  exact Choreo.eval_bind batch (fun x => (rest x).run tail (runs x)) d parts.1 parts.2

private theorem staged_eval {a : Admitted} {o : ConfiguredOracles a}
    {view : Reduce.Cycles.TableView a o.bundle} {placed : Placement view}
    {host : JoinHost a o} (source : CycleSource host placed)
    (absent : placed.frame.placement.integer.isSome = false)
    (access : Openings.ColumnAccess view) (stmt : host.Statement)
    {wire tail : OracleProtocolSpec} (same : wire = FreeM.append source.checkedSpec (fun _ => tail))
    (runs : ∀ x, (withoutInteger source absent access x).Follows tail)
    (h : (source.noIntegerScript absent access stmt).Follows wire)
    (script : Script o.bundle .empty Unit wire)
    (eq : script = (source.noIntegerScript absent access stmt).run wire h)
    (d : o.bundle.Data) (tr : OracleTranscript wire) :
    let parts := Generic.Transcript.split source.checkedSpec (fun _ => tail)
      (cast (congrArg (fun w => OracleTranscript w) same) tr)
    let q := (source.run stmt).eval d parts.1
    let last := ((withoutInteger source absent access q.2.1).run tail
      (runs q.2.1)).eval q.2.2 parts.2
    script.eval d tr = (q.1 ++ last.1, last.2) := by
  subst script
  exact step_eval (spec := source.checkedSpec) (tail := tail)
    (source.run stmt) source.checkedPhases (withoutInteger source absent access)
    runs same h d tr

/-- On every transcript the cycle checks precede the checks on the remaining
transcript, with memory reading the returned cycle report and oracle datum.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
theorem run_eval (d : i.frame.Sheets) (tr : OracleTranscript (localTail i).spec) :
    let p := plan off i route xs
    let access := Original.access i.frame (reader i).admitted
    let tail := (memoryTail i).spec
    let parts := Generic.Transcript.split p.source.checkedSpec (fun _ => tail)
      (cast (congrArg (fun w => OracleTranscript w) (schedule off i route xs)) tr)
    let q := (p.source.run (statement off i route xs out)).eval d parts.1
    let last := ((withoutInteger p.source p.absent access q.2.1).run tail
      (memory_follows_all p.source p.absent access q.2.1)).eval q.2.2 parts.2
    (run off i route xs out).eval d tr = (q.1 ++ last.1, last.2) := by
  intro p access tail
  exact staged_eval (wire := (localTail i).spec) (tail := tail) p.source p.absent access
    (statement off i route xs out) (schedule off i route xs)
    (memory_follows_all p.source p.absent access) (follows off i route xs out)
    (run off i route xs out) rfl d tr

private theorem checked_head {a : Admitted} {o : ConfiguredOracles a}
    {view : Reduce.Cycles.TableView a o.bundle} {placed : Placement view}
    {host : JoinHost a o} (source : CycleSource host placed) (stmt : host.Statement)
    (d : o.bundle.Data) (tr : OracleTranscript source.checkedSpec) (cs : List Choreo.VerifierCheck) :
    (((source.run stmt).eval d tr).1 ++ cs).head? =
      some ⟨"ProofShape: pending split", host.registered.splits (host.slots stmt)⟩ := by
  let batch := (Generic.Transcript.split (host.runSpec source.checkedBatch)
    (fun _ => FreeM.append host.afterBatchSpec fun _ => OracleProtocolSpec.done) tr).1
  obtain ⟨_, post⟩ := CycleSource.run_checks source stmt d tr
  obtain ⟨_, checks⟩ := CycleSource.batch_checks source source.checkedBatch stmt d batch
  rewrite [post, checks]
  rfl

/-- A malformed pending vector yields a false first check. No passing split is
required to construct the continuation or to evaluate the rest of its transcript.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::Pending::split` -/
theorem pending_split (d : i.frame.Sheets) (tr : OracleTranscript (localTail i).spec) :
    let p := plan off i route xs
    ((run off i route xs out).eval d tr).1.head? =
      some ⟨"ProofShape: pending split", p.host.registered.splits
        (domain := ⟨(reader i).admitted.logT⟩) (exit := p.host.exit)
        (cast (result_eq off i route xs) out)⟩ := by
  intro p
  rw [run_eval off i route xs out d tr]
  exact checked_head p.source (statement off i route xs out) d _ _

end ResumeCycles

end CrossingRegistration

end BinaryJoltQed.Piop.Composition.Epoch1
