import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.FinishTransport
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.PricesPhases

/-!
# Paired evaluation from slots to the original opening

The transported builder fixes the checked cycle wire before the slot batch runs.
A single transcript then supplies both dependent binds and the memory suffix.
Each side passes its own outputs and oracle data on, including after a failed check.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open Interactive Interaction PFunctor Verifier Verifier.Transcript Router.Cycles Integer.Bridge
open Choreo (VerifierCheck)
open Reduce.Cycles (TableView)
open private step_at from BinaryJoltQed.Piop.Composition.Proofs.Reduction.PortTransport
open private memoryMoves from BinaryJoltQed.Piop.Composition.Proofs.Reduction.UniformSchedule

variable {a : Admitted} {o : ConfiguredOracles a} {v : TableView a o.bundle}

-- An arbitrary builder supplies the native count and opening type. The join
-- changes both the batching vector and the opening sent at the cycle point.
private def coreSchedule (h : JoinHost a o) (joins : Bool) (width : ℕ) : OracleProtocolSpec :=
  let core := fun (n : ℕ) (cells : Type) =>
    FreeM.append (Router.Cycles.configuredProtocolSpec a.logT h.phase
      (n + (straddleFamilies h.load h.store).length)
      (cells × StraddleOpening h.load h.store)) fun _ => OracleProtocolSpec.done
  if joins then
    core (h.native.batch.count + (h.ports.count + 1))
      (h.native.batch.Opening × h.ports.Opening × (Fin width → F128))
  else
    core (h.native.batch.count + h.ports.count) (h.native.batch.Opening × h.ports.Opening)

private theorem core_schedule (h : JoinHost a o) (k : CycleKeys h) :
    h.runSpec (keyBatch h k).toBatch =
      coreSchedule h h.registered.joins h.registered.outputCount := by
  unfold keyBatch coreSchedule
  cases h.registered.joins <;> rfl

set_option maxRecDepth 16384 in
set_option maxHeartbeats 800000 in
private theorem same_core (h g : JoinHost a o) (fam : h.families = g.families)
    (stmt : h.Statement = g.Statement) (native : HEq h.native g.native)
    (ports : HEq h.ports g.ports) (joins : Bool) (width : ℕ) :
    coreSchedule h joins width = coreSchedule g joins width := by
  cases h with
  | mk f X u w r reg slots shared wire tables =>
    cases g with
    | mk f' X' u' w' r' reg' slots' shared' wire' tables' =>
      change f = f' at fam
      change X = X' at stmt
      subst f' X'
      change HEq u u' at native
      change HEq w w' at ports
      have hu : u = u' := eq_of_heq native
      have hw : w = w' := eq_of_heq ports
      subst u' w'
      rfl

private theorem checked_schedule {p : Placement v} {h g : JoinHost a o}
    (s : CycleSource h p) (t : CycleSource g p) (fam : h.families = g.families)
    (stmt : h.Statement = g.Statement) (native : HEq h.native g.native)
    (ports : HEq h.ports g.ports) (joins : h.registered.joins = g.registered.joins)
    (width : h.registered.outputCount = g.registered.outputCount)
    (post : h.afterBatchSpec = g.afterBatchSpec) : s.checkedSpec = t.checkedSpec := by
  have first : h.runSpec (keyBatch h s.links).toBatch = g.runSpec (keyBatch g t.links).toBatch := by
    exact (core_schedule h s.links).trans
      ((same_core h g fam stmt native ports h.registered.joins h.registered.outputCount).trans
        ((congrArg₂ (coreSchedule g) joins width).trans (core_schedule g t.links).symm))
  exact congrArg₂ (fun batch after : OracleProtocolSpec =>
    FreeM.append batch fun _ => FreeM.append after fun _ => OracleProtocolSpec.done) first post

section Evaluation

variable {B : OracleBundle} {I X Y X' Y' : Type} {s t u s' t' : OracleProtocolSpec}

private def addChecks (cs : List VerifierCheck)
    (r : List VerifierCheck × Unit × OracleBundle.empty.Data) :=
  (cs ++ r.1, r.2)

-- The step lemma identifies the continuation chosen by Follows using the
-- transcript itself, so no intermediate statement type must be inhabited.
private theorem read_step (batch : Script B B X s) (phases : PhaseMap s)
    (rest : X → Batches B) (runs : ∀ x, (rest x).Follows t)
    (d : B.Data) (tr : OracleTranscript (FreeM.append s fun _ => t)) :
    let split := Generic.Transcript.split s (fun _ => t) tr
    let q := batch.eval d split.1
    ((Batches.step batch phases rest).run (FreeM.append s fun _ => t)
      ⟨t, rfl, runs⟩).eval d tr =
      addChecks q.1 (((rest q.2.1).run t (runs q.2.1)).eval q.2.2 split.2) :=
  step_at batch phases id rest runs d tr

private abbrev fullWire (s t u : OracleProtocolSpec) :=
  FreeM.append s fun _ => FreeM.append t fun _ => u

private def twoSteps (slots : Script B B X s) (cycles : X → Script B B Y t)
    (sp : PhaseMap s) (cp : PhaseMap t) (rest : Y → Batches B) :=
  Batches.step slots sp fun x => Batches.step (cycles x) cp rest

private theorem two_follows (slots : Script B B X s) (cycles : X → Script B B Y t)
    (sp : PhaseMap s) (cp : PhaseMap t) (rest : Y → Batches B)
    (runs : ∀ y, (rest y).Follows u) :
    (twoSteps slots cycles sp cp rest).Follows (fullWire s t u) :=
  ⟨FreeM.append t fun _ => u, rfl, fun _ => ⟨u, rfl, runs⟩⟩

private theorem read_two (slots : Script B B X s) (cycles : X → Script B B Y t)
    (sp : PhaseMap s) (cp : PhaseMap t) (rest : Y → Batches B)
    (runs : ∀ y, (rest y).Follows u) (d : B.Data) (tr : OracleTranscript (fullWire s t u)) :
    let a₁ := Generic.Transcript.split s (fun _ => FreeM.append t fun _ => u) tr
    let a₂ := Generic.Transcript.split t (fun _ => u) a₁.2
    let q := slots.eval d a₁.1
    let w := (cycles q.2.1).eval q.2.2 a₂.1
    ((twoSteps slots cycles sp cp rest).run (fullWire s t u)
      (two_follows slots cycles sp cp rest runs)).eval d tr =
        addChecks q.1 (addChecks w.1 (((rest w.2.1).run u (runs w.2.1)).eval w.2.2 a₂.2)) := by
  intro a₁ a₂ q w
  let next := fun x => Batches.step (cycles x) cp rest
  have follows : ∀ x, (next x).Follows (FreeM.append t fun _ => u) :=
    fun _ => ⟨u, rfl, runs⟩
  exact (read_step slots sp next follows d tr).trans
    (congrArg (addChecks q.1) (read_step (cycles q.2.1) cp rest runs q.2.2 a₁.2))

-- Eliminate the two spec equalities before splitting. This transports the
-- right phase maps as well as the two transcript domains. The intermediate
-- output types and the continuation functions can differ.
private theorem paired_steps (es : s = s') (ec : t = t')
    (slots : I → Script B B X s) (other : I → Script B B X' s')
    (cycles : X → Script B B Y t) (more : X' → Script B B Y' t')
    (sp : PhaseMap s) (sp' : PhaseMap s') (cp : PhaseMap t) (cp' : PhaseMap t')
    (l : Y → Batches B) (r : Y' → Batches B)
    (fl : ∀ y, (l y).Follows u) (fr : ∀ z, (r z).Follows u)
    (L R : I → Batches B)
    (hl : L = fun i => twoSteps (slots i) cycles sp cp l)
    (hr : R = fun i => twoSteps (other i) more sp' cp' r)
    (paths : ∀ (i : I) (d : B.Data) (ts : OracleTranscript s),
      let q := (slots i).eval d ts
      let q' := (other i).eval d (cast (congrArg (fun w => OracleTranscript w) es) ts)
      ∀ tc : OracleTranscript t,
        let x := (cycles q.2.1).eval q.2.2 tc
        let x' := (more q'.2.1).eval q'.2.2 (cast (congrArg (fun w => OracleTranscript w) ec) tc)
        q.1 = q'.1 ∧ x.1 = x'.1 ∧
          ∀ tr : OracleTranscript u,
            ((l x.2.1).run u (fl x.2.1)).eval x.2.2 tr =
            ((r x'.2.1).run u (fr x'.2.1)).eval x'.2.2 tr) :
    let wire := fullWire s t u
    ∃ (left : ∀ i, (L i).Follows wire) (right : ∀ i, (R i).Follows wire),
      ∀ (i : I) (d : B.Data) (tr : OracleTranscript wire),
        ((L i).run wire (left i)).eval d tr = ((R i).run wire (right i)).eval d tr := by
  intro wire
  subst L R s' t'
  refine ⟨fun i => two_follows (slots i) cycles sp cp l fl,
    fun i => two_follows (other i) more sp' cp' r fr, ?_⟩
  intro i d tr
  let a₁ := Generic.Transcript.split s (fun _ => FreeM.append t fun _ => u) tr
  let a₂ := Generic.Transcript.split t (fun _ => u) a₁.2
  obtain ⟨first, second, last⟩ := paths i d a₁.1 a₂.1
  exact (read_two (slots i) cycles sp cp l fl d tr).trans
    ((congrArg₂ addChecks first (congrArg₂ addChecks second (last a₂.2))).trans
      (read_two (other i) more sp' cp' r fr d tr).symm)

end Evaluation

section Selected

variable (p : Placement v) (prog : Memory.Bytecode.NativeConfiguration a)
    (off : p.frame.placement.integer.isSome = false)
    (xs : Selections p.frame) (ρ σ : Straddle.Family → ℕ → ℕ)
    (parts : CycleParts o p.frame
      (register (noM (oracles := o) p off) (Placed.fixed p prog ρ) xs).gathers)
    (configuration : prog.configuration = p.frame.registration.configuration)
    (access : Openings.ColumnAccess v)

-- Only the type identification from slot transport is needed here. Neither
-- a slot transcript nor an inhabitant of the slot output is supplied.
set_option maxRecDepth 16384 in
set_option maxHeartbeats 1000000 in
private theorem checked_before_slots :
    let e := noM (oracles := o) p off
    let l := Placed.fixed p prog ρ
    let r := Placed.fixed p prog σ
    let moved := transportParts (oracles := o) p prog e xs ρ σ parts
    let left := cycleHost (oracles := o) e l xs parts
    let right := cycleHost (oracles := o) e r xs moved
    let s : CycleSource left p := ⟨parts.contract, prog, configuration, rfl, layout e l xs⟩
    let t : CycleSource right p := ⟨moved.contract, prog, configuration, rfl, layout e r xs⟩
    s.checkedSpec = t.checkedSpec := by
  intro e l r moved left right s t
  obtain ⟨_, native, ports, _, _, _, out, _⟩ :=
    transported_slots (oracles := o) p prog e xs ρ σ parts configuration
  obtain ⟨_, _, _, _, _, _, _, joins, width, _⟩ := register_observables p prog e xs ρ σ
  exact checked_schedule s t rfl out native ports joins width rfl

set_option maxRecDepth 32768 in
set_option maxHeartbeats 2000000 in
/-- At fixed selections and original column access, transport one builder
across arbitrary crossing routes. Both no-M scripts follow the same slot,
checked-cycle and memory-to-opening wire before any input is evaluated.
Their entire evaluations agree on every typed transcript, including the
ordered checks after a failure. This starts at the supplied slot input.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body`,
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::cycle_batch`,
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles`,
`crates/binary-jolt-verifier/src/verifier.rs::verify_body` -/
theorem transported_withoutM :
    let e := noM (oracles := o) p off
    let l := Placed.fixed p prog ρ
    let r := Placed.fixed p prog σ
    let moved := transportParts (oracles := o) p prog e xs ρ σ parts
    let left := cycleHost (oracles := o) e l xs parts
    let right := cycleHost (oracles := o) e r xs moved
    let s : CycleSource left p := ⟨parts.contract, prog, configuration, rfl, layout e l xs⟩
    let t : CycleSource right p := ⟨moved.contract, prog, configuration, rfl, layout e r xs⟩
    let spec := fun host : JoinHost a o =>
      Router.Slots.Virtual.configuredProtocolSpec host.exit host.registered.gathers
    let tail := (memoryMoves prog p).spec
    let wire := FreeM.append (spec left) fun _ => FreeM.append s.checkedSpec fun _ => tail
    let L := withoutM p off prog configuration access l xs parts
    let R := withoutM p off prog configuration access r xs moved
    spec left = spec right ∧ s.checkedSpec = t.checkedSpec ∧
      ∃ (hl : ∀ i, (L i).Follows wire) (hr : ∀ i, (R i).Follows wire),
        ∀ (i : Router.Slots.Input ⟨a.logT⟩) (d : o.bundle.Data) (tr : OracleTranscript wire),
          ((L i).run wire (hl i)).eval d tr = ((R i).run wire (hr i)).eval d tr := by
  intro e l r moved left right s t spec tail wire L R
  have ec : s.checkedSpec = t.checkedSpec :=
    checked_before_slots (o := o) p prog off xs ρ σ parts configuration
  obtain ⟨fl, fr, es, slots⟩ :=
    transported_withoutInteger (o := o) p prog off xs ρ σ parts configuration access
  refine ⟨es, ec, ?_⟩
  refine paired_steps (B := o.bundle) (I := Router.Slots.Input ⟨a.logT⟩)
    (X := Router.Slots.Virtual.ConfiguredOutput ⟨a.logT⟩ left.exit left.registered.gathers)
    (X' := Router.Slots.Virtual.ConfiguredOutput ⟨a.logT⟩ right.exit right.registered.gathers)
    (Y := CycleResult left s.links p) (Y' := CycleResult right t.links p)
    (s := spec left) (s' := spec right) (t := s.checkedSpec) (t' := t.checkedSpec)
    (u := tail) es ec
    (Router.Slots.Virtual.configuredProtocol ⟨a.logT⟩ s.routing left.exit left.registered.gathers)
    (Router.Slots.Virtual.configuredProtocol ⟨a.logT⟩ t.routing right.exit right.registered.gathers)
    s.run t.run (PhaseMap.hosted .routerSlots 2) (PhaseMap.hosted .routerSlots 2)
    s.checkedPhases t.checkedPhases (withoutInteger s off access) (withoutInteger t off access)
    fl fr L R rfl rfl ?_
  intro i d ts q q' tc x x'
  -- Proof irrelevance identifies the path witness with the fixed checked-spec cast.
  obtain ⟨_, cycles⟩ := slots i d ts
  have path := cycles tc
  with_reducible exact ⟨path.1, path.2.2.1, path.2.2.2.2.1⟩

end Selected

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
