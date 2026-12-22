import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.CheckedOuter
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.PairedEvaluation

/-!
# Paired crossing routes from the outer batch

Use the builder of `outer_registration` on the first route and transport its
parts at each selection. The explicit schedule of `selected_native` works for
both routes before the outer witness or registration messages are evaluated.
Only a successful registration has a remaining slot transcript.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open Interactive Interaction PFunctor FreeM Verifier Verifier.Transcript
open Integer.Bridge Hosted Router.Cycles
open Reduce.Cycles (TableView)
open Choreo (VerifierCheck)
open private source_eq from BinaryJoltQed.Piop.Composition.Proofs.Reduction.RegisteredCharges
open private PairReply readBoth both_eval from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.OuterRegistration
open private router_specs memoryMoves tailMoves from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.UniformSchedule
open private outer_data from BinaryJoltQed.Piop.Composition.Proofs.Reduction.CheckedOuter

variable {a : Admitted} {o : ConfiguredOracles a} {v : TableView a o.bundle}

-- Identify the actual wire, independently of whether it has a transcript.
private theorem plan_wire {p : Placement v} (plan : Native o p) {h : JoinHost a o}
    (s : CycleSource h p) (host : h = plan.host) (program : s.native = plan.program) :
    (FreeM.append (Router.Slots.Virtual.configuredProtocolSpec h.exit h.registered.gathers)
      fun _ => FreeM.append s.checkedSpec fun _ => (memoryMoves s.native p).spec) =
      (tailMoves plan.program p).spec := by
  subst h
  rw [source_eq s plan.source program]
  have specs := router_specs plan
  exact congrArg₂ (fun slots cycles : OracleProtocolSpec =>
    FreeM.append slots fun _ => FreeM.append cycles fun _ => (memoryMoves plan.program p).spec)
    specs.1 specs.2

private abbrev PairedRuns {B : OracleBundle} {I : Type} (wire : OracleProtocolSpec)
    (L R : I → Batches B) : Prop :=
  ∃ (hl : ∀ i, (L i).Follows wire) (hr : ∀ i, (R i).Follows wire),
    ∀ (i : I) (d : B.Data) (tr : OracleTranscript wire),
      ((L i).run wire (hl i)).eval d tr = ((R i).run wire (hr i)).eval d tr

private theorem on_wire {B : OracleBundle} {I : Type} {s t : OracleProtocolSpec}
    (L R : I → Batches B) (eq : s = t) (runs : PairedRuns s L R) : PairedRuns t L R := by
  subst t
  exact runs

section Schedule

variable (p : Placement v) (prog : Memory.Bytecode.NativeConfiguration a)
    (cfg : prog.configuration = p.frame.registration.configuration)
    (scope : prog.configuration.InScope = true)
    (off : p.frame.placement.integer.isSome = false)
    (ρ σ : Straddle.Family → ℕ → ℕ)

set_option maxRecDepth 16384 in
set_option maxHeartbeats 1200000 in
private theorem selection_runs :
    let e := noM (oracles := o) p off
    let l := Placed.fixed p prog ρ
    let r := Placed.fixed p prog σ
    let fixed := outer_registration (oracles := o) p prog cfg scope off ρ
    let moved := fun xs : Selections p.frame =>
      transportParts (oracles := o) p prog e xs ρ σ (fixed.choose xs)
    ∀ (access : Openings.ColumnAccess v) (xs : Selections p.frame),
      PairedRuns (tailMoves prog p).spec
        (withoutM p off prog cfg access l xs (fixed.choose xs))
        (withoutM p off prog cfg access r xs (moved xs)) := by
  intro e l r fixed moved access xs
  let plan : Native o p :=
    { program := prog
      configuration := cfg
      scope := scope
      absent := off
      load := xs.load.entry l
      store := xs.store.entry l
      loadKind := xs.load.kind l
      storeKind := xs.store.kind l
      layout := layout e l xs }
  let h := cycleHost (oracles := o) e l xs (fixed.choose xs)
  let s : CycleSource h p := ⟨(fixed.choose xs).contract, prog, cfg, rfl, layout e l xs⟩
  have wire := plan_wire plan s (fixed.choose_spec.1 xs).1 rfl
  exact on_wire (withoutM p off prog cfg access l xs (fixed.choose xs))
    (withoutM p off prog cfg access r xs (moved xs)) wire
    (transported_withoutM (o := o) p prog off xs ρ σ (fixed.choose xs) cfg access).2.2

end Schedule

section Registration

variable {B : OracleBundle} {view : TableView a B} (p : Placement view)
    {X : Type} {pre tail : OracleProtocolSpec}

-- Retain the returned datum as well as the ordered checks of bind_registration.
private theorem outer_result (src : Sources B) (first : Script B B X pre)
    (next : X → Selections p.frame → Script B .empty Unit tail)
    (d : B.Data) (tr : OracleTranscript (FreeM.append pre fun _ => bothSpec p.frame tail)) :
    let pieces := Generic.Transcript.split pre (fun _ => bothSpec p.frame tail) tr
    let q := first.eval d pieces.1
    let response := readBoth p.frame tail pieces.2
    let stop := Batches.discard B ()
    let last := response.toOption.elim
      ((Choreo.check "misaligned value identity" false stop).eval q.2.2 ⟨⟩)
      (fun path => (next q.2.1 path.1).eval q.2.2 path.2)
    (first.bind fun x => both p src stop (next x)).eval d tr =
      (q.1 ++ last.1, last.2) := by
  intro pieces q response stop last
  conv_lhs => rw [← Generic.Transcript.append_split pre (fun _ => bothSpec p.frame tail) tr]
  rw [Choreo.eval_bind]
  exact congrArg (fun z : List VerifierCheck × Unit × OracleBundle.empty.Data =>
    (q.1 ++ z.1, z.2)) (both_eval p src stop (next q.2.1) q.2.2 pieces.2)

private theorem paired_bind (l r : Sources B) (first : Script B B X pre)
    (left right : X → Selections p.frame → Script B .empty Unit tail)
    (same : ∀ x xs d tr, (left x xs).eval d tr = (right x xs).eval d tr)
    (d : B.Data) (tr : OracleTranscript (FreeM.append pre fun _ => bothSpec p.frame tail)) :
    let pieces := Generic.Transcript.split pre (fun _ => bothSpec p.frame tail) tr
    let q := first.eval d pieces.1
    let response := readBoth p.frame tail pieces.2
    let stop := Batches.discard B ()
    let L := (first.bind fun x => both p l stop (left x)).eval d tr
    let R := (first.bind fun x => both p r stop (right x)).eval d tr
    L = R ∧
    (∀ bad, response = .error bad →
      L = (q.1 ++ [⟨"misaligned value identity", false⟩], (stop.eval q.2.2 ⟨⟩).2)) ∧
    ∀ xs rest, response = .ok (xs, rest) →
      let last := (left q.2.1 xs).eval q.2.2 rest
      L = (q.1 ++ last.1, last.2) := by
  intro pieces q response stop L R
  have hl := outer_result p l first left d tr
  have hr := outer_result p r first right d tr
  let finish := fun (answer : PairReply p.frame tail)
      (f : Selections p.frame × OracleTranscript tail →
        List VerifierCheck × Unit × OracleBundle.empty.Data) =>
    let last := answer.toOption.elim
      ((Choreo.check "misaligned value identity" false stop).eval q.2.2 ⟨⟩) f
    (q.1 ++ last.1, last.2)
  have pair : (fun path : Selections p.frame × OracleTranscript tail =>
      (left q.2.1 path.1).eval q.2.2 path.2) =
      (fun path => (right q.2.1 path.1).eval q.2.2 path.2) :=
    funext fun path => same q.2.1 path.1 q.2.2 path.2
  refine ⟨hl.trans ((congrArg (finish response) pair).trans hr.symm), ?_, ?_⟩
  · intro bad reject
    exact hl.trans (congrArg (fun answer => finish answer
      (fun path => (left q.2.1 path.1).eval q.2.2 path.2)) reject)
  · intro xs rest accepted last
    exact hl.trans (congrArg (fun answer => finish answer
      (fun path => (left q.2.1 path.1).eval q.2.2 path.2)) accepted)

end Registration

section

-- Lean 4.36 can capture the local tail in a postponed append instance.
-- Keep the standard ++ expansion and type the singleton before elaborating it.
local macro_rules
  | `($xs ++ [$x]) => `(binop% HAppend.hAppend $xs ([$x] : List VerifierCheck))

set_option maxRecDepth 32768 in
set_option maxHeartbeats 2000000 in
/-- One placed outer witness, one registration response and one tail schedule
for two crossing routes. Both continuations use the slot input of the actual
outer result. Rejection keeps the preceding checks and discards the handles
without reading any suffix. The second builder is the transport of the first.

For the public instance of `selected_native`, take its original placement,
reader, access and zero first pointer. Interpreting the second route as the
committed one requires the live rank identities for the sheets under analysis.
This comparison does not identify independently built hosts or honest messages.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body`,
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint::register`,
`crates/binary-jolt-verifier/src/verifier.rs::verify_body` -/
theorem transported_fromOuter (p : Placement v) (prog : Memory.Bytecode.NativeConfiguration a)
    (cfg : prog.configuration = p.frame.registration.configuration)
    (scope : prog.configuration.InScope = true)
    (off : p.frame.placement.integer.isSome = false)
    (ρ σ : Straddle.Family → ℕ → ℕ) :
    let e := noM (oracles := o) p off
    let l := Placed.fixed p prog ρ
    let r := Placed.fixed p prog σ
    let build := (outer_registration (oracles := o) p prog cfg scope off ρ).choose
    let moved := fun xs : Selections p.frame =>
      transportParts (oracles := o) p prog e xs ρ σ (build xs)
    let tail := (tailMoves (oracles := o) prog p).spec
    let L := fun (access : Openings.ColumnAccess v) (xs : Selections p.frame) =>
      withoutM p off prog cfg access l xs (build xs)
    let R := fun (access : Openings.ColumnAccess v) (xs : Selections p.frame) =>
      withoutM p off prog cfg access r xs (moved xs)
    (∀ xs : Selections p.frame,
      let left := cycleHost (oracles := o) e l xs (build xs)
      let right := cycleHost (oracles := o) e r xs (moved xs)
      let s : CycleSource left p := ⟨(build xs).contract, prog, cfg, rfl, layout e l xs⟩
      let t : CycleSource right p := ⟨(moved xs).contract, prog, cfg, rfl, layout e r xs⟩
      s.routing = t.routing ∧ s.records = t.records ∧
      ∀ d : o.bundle.Data,
        s.trace d = Placed.trace p d ∧ t.trace d = Placed.trace p d ∧
        s.rows d = Placed.rows p d ∧ t.rows d = Placed.rows p d ∧
        s.routed d = outerWitness (oracles := o) p prog d ∧
        t.routed d = outerWitness (oracles := o) p prog d) ∧
    ∃ (fl : ∀ access xs i, (L access xs i).Follows tail)
      (fr : ∀ access xs i, (R access xs i).Follows tail),
      (∀ (access : Openings.ColumnAccess v) (xs : Selections p.frame)
        (i : Router.Slots.Input ⟨a.logT⟩) (d : o.bundle.Data) (rest : OracleTranscript tail),
        ((L access xs i).run tail (fl access xs i)).eval d rest =
        ((R access xs i).run tail (fr access xs i)).eval d rest) ∧
      let pre := OracleProtocolSpec.challenge (Fin (6 + a.logT) → F128)
        (hostProtocolSpec (outerShape a.logT) [])
      let outer : Script o.bundle o.bundle (HostOutput (outerShape a.logT) []) pre :=
        Choreo.challenge (Fin (6 + a.logT) → F128) fun tau =>
          hostProtocol (routedPart (bundle := o.bundle) (outerWitness (oracles := o) p prog) tau)
            (shapes := []) noMembers ![0]
      ∀ (access : Openings.ColumnAccess v) (d : o.bundle.Data)
        (tr : OracleTranscript (FreeM.append pre fun _ => bothSpec p.frame tail)),
        let pieces := Generic.Transcript.split pre (fun _ => bothSpec p.frame tail) tr
        let q := outer.eval d pieces.1
        let input := slotInput (domain := ⟨a.logT⟩) (shapes := []) q.2.1
        let response := readBoth p.frame tail pieces.2
        let A := (fromOuter p off prog cfg access l build tail (fl access)).eval d tr
        let B := (fromOuter p off prog cfg access r moved tail (fr access)).eval d tr
        q.2.2 = d ∧ A = B ∧
        (∀ bad, response = .error bad →
          A = (q.1 ++ [⟨"misaligned value identity", false⟩],
            ((Batches.discard o.bundle ()).eval q.2.2 ⟨⟩).2)) ∧
        ∀ xs rest, response = .ok (xs, rest) →
          let last := ((L access xs input).run tail (fl access xs input)).eval q.2.2 rest
          A = (q.1 ++ last.1, last.2) := by
  intro e l r build moved tail L R
  constructor
  · intro xs left right s t
    exact ⟨rfl, rfl, fun _ => ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩⟩
  have runs := selection_runs (o := o) p prog cfg scope off ρ σ
  let fl : ∀ access xs i, (L access xs i).Follows tail :=
    fun access xs => (runs access xs).choose
  let fr : ∀ access xs i, (R access xs i).Follows tail :=
    fun access xs => (runs access xs).choose_spec.choose
  have same : ∀ (access : Openings.ColumnAccess v) (xs : Selections p.frame)
      (i : Router.Slots.Input ⟨a.logT⟩) (d : o.bundle.Data) (rest : OracleTranscript tail),
      ((L access xs i).run tail (fl access xs i)).eval d rest =
      ((R access xs i).run tail (fr access xs i)).eval d rest :=
    fun access xs => (runs access xs).choose_spec.choose_spec
  refine ⟨fl, fr, same, ?_⟩
  intro pre outer access d tr pieces q input response A B
  have origin : q.2.2 = d := outer_data (B := o.bundle) (n := a.logT)
    (routedPart (bundle := o.bundle) (outerWitness (oracles := o) p prog)) d pieces.1
  refine ⟨origin, ?_⟩
  exact paired_bind (pre := pre) (tail := tail) p l r outer
    (fun output xs =>
      let i := slotInput (domain := ⟨a.logT⟩) (shapes := []) output
      (L access xs i).run tail (fl access xs i))
    (fun output xs =>
      let i := slotInput (domain := ⟨a.logT⟩) (shapes := []) output
      (R access xs i).run tail (fr access xs i))
    (fun output xs => same access xs (slotInput (domain := ⟨a.logT⟩) (shapes := []) output)) d tr

end

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
