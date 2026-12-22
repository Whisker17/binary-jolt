import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.IndexedOuter

/-!
# From the public outer batch to the original sheets

With no M reservation the optional empty front consumes no moves. The outer
batch returns on the first oracle pair. Its slot input is reindexed at the
selected reader's time, and the whole child runs on the original sheets.

The child owns registration, slots and their continuation. A rejected
registration can therefore end on its own branch. No check here establishes
the semantic zero Advice condition for an enabled empty front.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.OuterBind

open Interactive Interaction OracleComp PFunctor FreeM Hosted Verifier.Transcript
open Spec.Epoch1 (Shape Instance)
open Commitment (Bundle reader)
open CrossingRegistration (Script)
open Choreo (VerifierCheck)
open private Commitment.Reader.liveReads from
  BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.Commitment

variable {s : Shape} {q : OracleProtocolSpec} {D : OracleBundle} {Y : Type}

/-- Placement for the child, using the same reader as the outer batch. -/
abbrev placement (i : Instance s) :=
  Original.placement i.frame (reader i).admitted (reader i).time (reader i).ram (reader i).widths

/-- The entire slot exchange, including the continuation on each successful
selection, takes the actual slot input. The output may retain a slot result
or terminate with `Unit` and the empty bundle. -/
abbrev Child (i : Instance s) (D : OracleBundle) (Y : Type) (q : OracleProtocolSpec) :=
  Router.Slots.Input ⟨(reader i).admitted.logT⟩ → Script (Original.bundle i.frame) D Y q

/-- Only the outer wire precedes the child's own dependent schedule. -/
abbrev spec (s : Shape) (q : OracleProtocolSpec) : OracleProtocolSpec :=
  FreeM.append (IndexedOuter.spec s) fun _ => q

/-- Test the actual pointer field on the selected frame.
`crates/binary-jolt-verifier/src/bitz/front.rs::empty_front` -/
def noPointer (i : Instance s) : Bool :=
  !(placement i).frame.placement.integer.isSome

/-- Disabled M skips the front. Enabled M without arithmetic retains its
descriptor check before the first outer challenge.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body` -/
def frontChecks (i : Instance s) : List VerifierCheck :=
  if s.configuration.m then [⟨"FrontError::Shape", noPointer i⟩] else []

theorem noPointer_eq (off : s.placement.integer = none) (i : Instance s) :
    noPointer i = true := by
  have absent : (placement i).frame.placement.integer.isSome = false :=
    (IndexedOuter.unreserved off i).1
  simp only [noPointer, absent, Bool.not_false]

theorem front_disabled (i : Instance s) (disabled : s.configuration.m = false) :
    frontChecks i = [] := by
  simp only [frontChecks, disabled, Bool.false_eq_true, ↓reduceIte]

theorem front_enabled (off : s.placement.integer = none) (i : Instance s)
    (enabled : s.configuration.m = true) :
    s.bitzPlan = none ∧ frontChecks i = [⟨"FrontError::Shape", true⟩] := by
  refine ⟨(IndexedOuter.unreserved off i).2.1, ?_⟩
  rw [frontChecks, ite_eq_left enabled, noPointer_eq off i]

/-- Transport the slot statement forward from the returned public point.
`crates/binary-jolt-verifier/src/stages/router/slots/verify.rs::from_upstream_with_routes` -/
def forward (i : Instance s) (out : HostOutput (outerShape s.logT) []) :
    Router.Slots.Input ⟨(reader i).admitted.logT⟩ :=
  cast (congrArg (fun t => Router.Slots.Input ⟨t⟩) (IndexedOuter.time i))
    (slotInput (domain := ⟨s.logT⟩) (shapes := []) out)

/-- Project once, outside every branch of the child. This keeps all sheet
coordinates available to the original column queries. -/
def callback (i : Instance s) (child : Child i D Y q)
    (out : HostOutput (outerShape s.logT) []) : Script (Bundle s) D Y q :=
  (child (forward i out)).mapBundle (c' := .base (Bundle s)) (Commitment.original s)

private def front (i : Instance s) {p : OracleProtocolSpec} (body : Script (Bundle s) D Y p) :
    Script (Bundle s) D Y p :=
  if s.configuration.m then Choreo.check "FrontError::Shape" (noPointer i) body else body

/-- Run the public outer batch directly. The child receives no transcript
argument and can only use the outer report through its slot statement.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body` -/
def run (off : s.placement.integer = none) (i : Instance s) (child : Child i D Y q) :
    Script (Bundle s) D Y (spec s q) :=
  front i ((IndexedOuter.run off i).bind (callback i child))

/-- When the child wire is common across instances the bind already has
the interface following the first sheet message. -/
def remaining (off : s.placement.integer = none)
    (child : ∀ i : Instance s, Child i .empty Unit q) :
    SheetExtraction.Remaining s (spec s q) :=
  fun i => run off i (child i)

private theorem front_eval (i : Instance s) {p : OracleProtocolSpec}
    (body : Script (Bundle s) D Y p) (d : (Bundle s).Data) (tr : OracleTranscript p) :
    (front i body).eval d tr =
      (frontChecks i ++ (body.eval d tr).1, (body.eval d tr).2) := by
  unfold front frontChecks
  split
  · simp only [Choreo.eval_check, List.cons_append, List.nil_append]
  · rfl

/-- Full evaluation on an arbitrary transcript. The second projection applies
to the datum returned by the outer batch. The entire child result, including
its own oracle data, survives a failed check in either part. -/
theorem run_eval (off : s.placement.integer = none) (i : Instance s) (child : Child i D Y q)
    (d : (Bundle s).Data) (tr : OracleTranscript (spec s q)) :
    let parts := Generic.Transcript.split (IndexedOuter.spec s) (fun _ => q) tr
    let out := (IndexedOuter.run off i).eval d parts.1
    let last := (child (forward i out.2.1)).eval ((Commitment.original s).f out.2.2) parts.2
    (run off i child).eval d tr = (frontChecks i ++ (out.1 ++ last.1), last.2) := by
  intro parts out last
  have body : (((IndexedOuter.run off i).bind (callback i child)).eval d tr) =
      (out.1 ++ last.1, last.2) := by
    conv_lhs => rw [← Generic.Transcript.append_split (IndexedOuter.spec s) (fun _ => q) tr]
    rw [Choreo.eval_bind]
    exact congrArg (fun z : List VerifierCheck × Y × D.Data => (out.1 ++ z.1, z.2))
      (Choreo.eval_mapBundle (c' := .base (Bundle s)) (child (forward i out.2.1))
        (Commitment.original s) out.2.2 parts.2)
  rw [run, front_eval, body]

/-- The reader sees precisely the host checks, its returned slot statement
and the same first message, independently of the verdict. -/
theorem handoff (off : s.placement.integer = none) (i : Instance s)
    (d : (Bundle s).Data) (tr : OracleTranscript (IndexedOuter.spec s)) :
    let out := (IndexedOuter.run off i).eval d tr
    let play := IndexedOuter.readerTranscript i tr
    let host := (hostProtocol (IndexedOuter.part i play.1) (shapes := []) noMembers ![0]).eval
      d play.2
    out.1 = host.1 ∧ out.2.2 = d ∧
      forward i out.2.1 = slotInput (domain := ⟨(reader i).admitted.logT⟩) (shapes := [])
        host.2.1 := by
  intro out play host
  have eq := IndexedOuter.run_eval off i d tr
  exact ⟨congrArg Prod.fst eq, congrArg Prod.snd (congrArg Prod.snd eq),
    IndexedOuter.slotInput_eq off i d tr⟩

/-- The first six coordinates and the following cycle coordinates are taken
from the terminal point. A, B and C come from the same return. -/
theorem forward_fields (off : s.placement.integer = none) (i : Instance s)
    (d : (Bundle s).Data) (tr : OracleTranscript (IndexedOuter.spec s)) :
    let out := ((IndexedOuter.run off i).eval d tr).2.1
    let point : Fin (6 + s.logT) → F128 := out.1
    let values := out.2.2.1
    forward i out = cast (congrArg (fun t => Router.Slots.Input ⟨t⟩) (IndexedOuter.time i))
      (⟨fun j => point (Fin.castAdd s.logT j), fun j => point (Fin.natAdd 6 j),
        values 0, values 1, values 2⟩ : Router.Slots.Input ⟨s.logT⟩) :=
  congrArg (cast (congrArg (fun t => Router.Slots.Input ⟨t⟩) (IndexedOuter.time i)))
    (IndexedOuter.nextInput_fields off i d tr)

/-- On the split transcript use the actual host at the reader's dimension
and run the child on exactly the sheets that entered the outer batch. -/
theorem reader_eval (off : s.placement.integer = none) (i : Instance s) (child : Child i D Y q)
    (d : (Bundle s).Data) (tr : OracleTranscript (spec s q)) :
    let parts := Generic.Transcript.split (IndexedOuter.spec s) (fun _ => q) tr
    let play := IndexedOuter.readerTranscript i parts.1
    let host := (hostProtocol (IndexedOuter.part i play.1) (shapes := []) noMembers ![0]).eval
      d play.2
    let input := slotInput (domain := ⟨(reader i).admitted.logT⟩) (shapes := []) host.2.1
    let last := (child input).eval d.2 parts.2
    (run off i child).eval d tr = (frontChecks i ++ (host.1 ++ last.1), last.2) := by
  intro parts play host input last
  obtain ⟨checks, kept, received⟩ := handoff off i d parts.1
  refine (run_eval off i child d tr).trans ?_
  erw [checks, kept, received]
  rfl

/-- A failed outer check persists, and every child check is required.
Only the typed no-pointer check is discharged using the public branch. -/
theorem checks_iff (off : s.placement.integer = none) (i : Instance s) (child : Child i D Y q)
    (d : (Bundle s).Data) (tr : OracleTranscript (spec s q)) :
    let parts := Generic.Transcript.split (IndexedOuter.spec s) (fun _ => q) tr
    let out := (IndexedOuter.run off i).eval d parts.1
    let last := (child (forward i out.2.1)).eval d.2 parts.2
    ((run off i child).eval d tr).1.all VerifierCheck.holds = true ↔
      out.1.all VerifierCheck.holds = true ∧ last.1.all VerifierCheck.holds = true := by
  intro parts out last
  have passed : (frontChecks i).all VerifierCheck.holds = true := by
    unfold frontChecks
    split
    · change (noPointer i && true) = true
      rw [Bool.and_true, noPointer_eq off i]
    · rfl
  have kept : out.2.2 = d := (handoff off i d parts.1).2.1
  rw [run_eval]
  erw [kept]
  simp only [List.all_append, passed, Bool.true_and, Bool.and_eq_true]
  rfl

/-- A child that keeps its original sheets gives back the same sheets on
the entire wire, with no acceptance premise on either script. -/
theorem run_preserves (off : s.placement.integer = none) (i : Instance s)
    (child : Child i (Original.bundle i.frame) Y q)
    (keep : ∀ input sheets t, ((child input).eval sheets t).2.2 = sheets)
    (d : (Bundle s).Data) (tr : OracleTranscript (spec s q)) :
    ((run off i child).eval d tr).2.2 = d.2 := by
  rw [reader_eval]
  exact keep _ _ _

private theorem front_joint (off : s.placement.integer = none) (i : Instance s)
    {p : OracleProtocolSpec} (body : Script (Bundle s) D Y p) (d : (Bundle s).Data) (ok : Bool) :
    (front i body).jointRunAux () d ok = body.jointRunAux () d ok := by
  unfold front
  split
  · rw [Choreo.jointRunAux_check, noPointer_eq off i, Bool.and_true]
  · rfl

/-- Split or assemble a supported run, including an incoming false verdict.
The outer report determines the slot input even on rejection. The child receives
the cumulative verdict from that same run. -/
theorem run_support_iff (off : s.placement.integer = none) (i : Instance s)
    (child : Child i D Y q) (d : (Bundle s).Data) (ok : Bool) :
    ∀ obs, obs ∈ support ((run off i child).jointRunAux () d ok) ↔
      ∃ mid ∈ support ((IndexedOuter.run off i).jointRunAux () d ok),
        ∃ last ∈ support ((child (forward i ((IndexedOuter.run off i).eval d mid.1).2.1)).jointRunAux
          () d.2 mid.2.2.isSome),
          obs = ⟨Generic.Transcript.append (IndexedOuter.spec s) (fun _ => q) mid.1 last.1,
            last.2⟩ := by
  intro obs
  rw [run, front_joint off]
  refine (Choreo.mem_support_jointRunAux_bindPath_iff (p₂ := fun _ => q)
    (IndexedOuter.run off i) (fun _ => callback i child) () d ok obs).trans ?_
  apply exists_congr
  intro mid
  apply and_congr_right
  intro hm
  have reported : mid.2.1.1 = ((IndexedOuter.run off i).eval d mid.1).2 :=
    Choreo.jointRunAux_claim_eq_evalClaim (IndexedOuter.run off i) () d ok mid hm
  have kept : ((IndexedOuter.run off i).eval d mid.1).2.2 = d := (handoff off i d mid.1).2.1
  have unit : mid.2.1.2 = () := Subsingleton.elim _ _
  rw [reported, unit, kept]
  erw [callback, Choreo.jointRunAux_mapBundle]
  rfl

/-- One encoding supplies the live records on both sides of the projection.
On the original bundle the reader uses the identity, so the child can use
the original column access without reconstructing an oracle pair. -/
theorem original_liveReads (i : Instance s) (d : (Bundle s).Data)
    (committed : Commitment.Committed i d) :
    ∃ records : List Rv64i.StraddleRecord,
      Commitment.LiveReads (IndexedOuter.placement i) (reader i).program d records ∧
      Commitment.LiveReads (placement i) (reader i).program d.2 records := by
  obtain ⟨_, records, _, enc, _, fits, rep, proj, initial, _⟩ := committed.encoding
  refine ⟨records, initial.2, ?_⟩
  exact Commitment.Reader.liveReads (B := Original.bundle i.frame) (reader i) id d.2
    committed.execution enc fits rep proj

end BinaryJoltQed.Piop.Composition.Epoch1.OuterBind
