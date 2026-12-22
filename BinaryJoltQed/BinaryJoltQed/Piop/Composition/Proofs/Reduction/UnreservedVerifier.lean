import BinaryJoltQed.Piop.Composition.Proofs.Reduction.RunSlots
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.WireShape

/-!
# The public verifier without an integer reservation

The first message fixes the entire sheet oracle. Only the dimensions of the
remaining wire come from the shape representative. The actual instance supplies
the reader, and the pointer function is fixed before the first message.
The evaluation laws apply to arbitrary sheets and include stopped exchanges.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.UnreservedVerifier

open Interactive Interaction PFunctor Hosted Verifier.Transcript
open Spec.Epoch1 (Shape Instance)
open Commitment (Bundle reader)
open Choreo (VerifierCheck)
open CrossingRegistration
open Router.Slots.Virtual (configuredProtocolSpec)
open private CrossingRegistration.memory_follows_all from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.UniformSchedule

variable {s : Shape}

abbrev Route := Straddle.Family → ℕ → ℕ

/-- A fixed choice of pointers. Agreement with live record cycles is a separate property. -/
def zeroRoute : Route := fun _ _ => 0

abbrev spec (s : Shape) := SheetExtraction.withSheetsSpec s (WireShape.spec s)

theorem localWire_eq (i : Instance s) : WireShape.localWire i = RunSlots.localWire i := rfl

variable (off : s.placement.integer = none) (route : Route)

/-- Transport the whole script, including the stop on a bad registration. -/
def remaining : SheetExtraction.Remaining s (WireShape.spec s) :=
  WireShape.remaining (s := s) fun i => RunSlots.run off i route

/-- Commit before the empty-front check and the outer challenge.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body` -/
def run : Choreo.OracleScript (Instance s) .empty Unit .empty (spec s) s.Sheets Unit :=
  SheetExtraction.withSheets (remaining off route)

def defaultRemaining : SheetExtraction.Remaining s (WireShape.spec s) :=
  remaining off zeroRoute

def defaultRun : Choreo.OracleScript (Instance s) .empty Unit .empty (spec s) s.Sheets Unit :=
  run off zeroRoute

theorem remaining_eval (i : Instance s) (data : (Bundle s).Data)
    (tail : OracleTranscript (WireShape.spec s)) :
    (remaining off route i).eval data tail =
      (RunSlots.run off i route).eval data (WireShape.pull i tail) :=
  WireShape.remaining_eval (s := s) (fun j => RunSlots.run off j route) i data tail

private theorem attach_eval {q : OracleProtocolSpec} (next : SheetExtraction.Remaining s q)
    (i : Instance s) (d : OracleBundle.empty.Data) (sheets : s.Sheets) (tail : OracleTranscript q) :
    (SheetExtraction.withSheets next i).eval d ⟨sheets, tail⟩ =
      (next i).eval (d, sheets) tail :=
  Choreo.eval_bind (Choreo.attachWitness (In := .empty) (SheetExtraction.sheetInterface s) i)
    next d ⟨sheets, ⟨⟩⟩ tail

variable (i : Instance s) (d : OracleBundle.empty.Data) (tr : OracleTranscript (spec s))

/-- The reader receives the original input paired with exactly the first message. -/
theorem run_eval :
    (run off route i).eval d tr =
      (RunSlots.run off i route).eval (d, tr.1) (WireShape.pull i tr.2) :=
  (attach_eval (remaining off route) i d tr.1 tr.2).trans
    (remaining_eval off route i (d, tr.1) tr.2)

/-- Every local play can also be evaluated through the public sheet wrapper. -/
theorem push_eval (sheets : s.Sheets) (tail : OracleTranscript (RunSlots.localWire i)) :
    (run off route i).eval d ⟨sheets, WireShape.push i tail⟩ =
      (RunSlots.run off i route).eval (d, sheets) tail :=
  (run_eval off route i d ⟨sheets, WireShape.push i tail⟩).trans
    (congrArg (fun t => (RunSlots.run off i route).eval (d, sheets) t)
      (WireShape.pull_push i tail))

/-- Cut only at the end of the actual outer batch. The suffix still includes
the adaptive registration messages and any rejection. -/
def parts :=
  Generic.Transcript.split (IndexedOuter.spec s) (fun _ => RunSlots.exchangeWire i)
    (WireShape.pull i tr.2)

def host :=
  let play := IndexedOuter.readerTranscript i (parts i tr).1
  (hostProtocol (IndexedOuter.part i play.1) (shapes := []) noMembers ![0]).eval
    (d, tr.1) play.2

def input : RunSlots.Input i :=
  slotInput (domain := ⟨(reader i).admitted.logT⟩) (shapes := []) (host i d tr).2.1

def exchange : RunSlots.Outcome :=
  (RunSlots.exchange off i route (input i d tr)).eval tr.1 (parts i tr).2

/-- The public batch returns the same pair. Its forwarded point and three
lane values are those used by the exchange on the unread transcript. -/
theorem handoff :
    let out := (IndexedOuter.run off i).eval (d, tr.1) (parts i tr).1
    out.1 = (host i d tr).1 ∧ out.2.2 = (d, tr.1) ∧
      OuterBind.forward i out.2.1 = input i d tr :=
  OuterBind.handoff off i (d, tr.1) (parts i tr).1

theorem reader_eval :
    (run off route i).eval d tr =
      RunSlots.prepend i (host i d tr).1 (exchange off route i d tr) :=
  (run_eval off route i d tr).trans
    (RunSlots.reader_eval off i route (d, tr.1) (WireShape.pull i tr.2))

/-- This uses the public outer return directly. Only the proved no-pointer
guard for the enabled empty front is discharged. -/
theorem checks_iff :
    let out := (IndexedOuter.run off i).eval (d, tr.1) (parts i tr).1
    let last := (RunSlots.exchange off i route (OuterBind.forward i out.2.1)).eval
      tr.1 (parts i tr).2
    ((run off route i).eval d tr).1.all VerifierCheck.holds = true ↔
      out.1.all VerifierCheck.holds = true ∧ last.1.all VerifierCheck.holds = true := by
  intro out last
  refine Iff.trans (iff_of_eq (congrArg
    (fun r : RunSlots.Outcome => r.1.all VerifierCheck.holds = true)
    (run_eval off route i d tr))) ?_
  exact RunSlots.checks_iff off i route (d, tr.1) (WireShape.pull i tr.2)

/-- A failed identity keeps its false check and discards the handles. In the
other branch the slot result determines the cycle statement even if earlier
checks failed. Neither branch requires an honest first message. -/
theorem run_cases :
    RunSlots.Evaluated off i route (input i d tr) tr.1 (host i d tr).1
      ((run off route i).eval d tr) :=
  (congrArg (RunSlots.Evaluated off i route (input i d tr) tr.1 (host i d tr).1)
    (run_eval off route i d tr)).mpr
      (RunSlots.run_cases off i route (d, tr.1) (WireShape.pull i tr.2))

/-- Acceptance is preserved across the first message for any output predicate. -/
theorem remaining_acceptance_iff (post : Set (Unit × OracleBundle.empty.Data)) :
    (Choreo.oracleVerifier (run off route)).validAcceptance (i, d) tr post ↔
      (Choreo.oracleVerifier (remaining off route)).validAcceptance (i, d, tr.1) tr.2 post := by
  refine (Choreo.oracleVerifier_validAcceptance_iff (run off route) i d tr post).trans ?_
  refine Iff.trans ?_
    (Choreo.oracleVerifier_validAcceptance_iff (remaining off route) i (d, tr.1) tr.2 post).symm
  exact iff_of_eq (congrArg (fun r : RunSlots.Outcome =>
    (∀ c ∈ r.1, c.holds = true) ∧ r.2 ∈ post)
    (attach_eval (remaining off route) i d tr.1 tr.2))

theorem acceptance_checks_iff :
    (Choreo.oracleVerifier (run off route)).validAcceptance (i, d) tr Set.univ ↔
      ((run off route i).eval d tr).1.all VerifierCheck.holds = true := by
  rw [Choreo.oracleVerifier_validAcceptance_iff (run off route) i d,
    List.all_eq_true, and_iff_left (Set.mem_univ _)]

private theorem checks_append (a b : List VerifierCheck) :
    (a ++ b).all VerifierCheck.holds = true ↔
      a.all VerifierCheck.holds = true ∧ b.all VerifierCheck.holds = true := by
  rw [List.all_append, Bool.and_eq_true]

/-- The checks after slots split at the actual cycle return. Memory through
opening uses the returned report and oracle datum with original column access.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
theorem resume_checks_iff (xs : Selections i.frame) (out : ResumeCycles.Result off i route xs)
    (sheets : i.frame.Sheets) (rest : OracleTranscript (ResumeCycles.localTail i).spec) :
    let p := ResumeCycles.plan off i route xs
    let access := Original.access i.frame (reader i).admitted
    let tail := (ResumeCycles.memoryTail i).spec
    let split := Generic.Transcript.split p.source.checkedSpec (fun _ => tail)
      (cast (congrArg (fun w => OracleTranscript w) (ResumeCycles.schedule off i route xs)) rest)
    let q := (p.source.run (ResumeCycles.statement off i route xs out)).eval sheets split.1
    let last := ((withoutInteger p.source p.absent access q.2.1).run tail
      (CrossingRegistration.memory_follows_all p.source p.absent access q.2.1)).eval q.2.2 split.2
    ((ResumeCycles.run off i route xs out).eval sheets rest).1.all VerifierCheck.holds = true ↔
      q.1.all VerifierCheck.holds = true ∧ last.1.all VerifierCheck.holds = true := by
  intro p access tail split q last
  refine Iff.trans (iff_of_eq (congrArg
    (fun r : RunSlots.Outcome => r.1.all VerifierCheck.holds = true)
    (ResumeCycles.run_eval off i route xs out sheets rest))) ?_
  exact checks_append q.1 last.1

/-- An accepting exchange yields checks on one configured slot transcript
and its continuation. The equation identifies their combined result with the
actual exchange result, without asserting uniqueness of the decomposition. -/
def Continued (arg : RunSlots.Input i) (sheets : i.frame.Sheets) (last : RunSlots.Outcome) : Prop :=
  ∃ (xs : Selections i.frame)
      (t : OracleTranscript (configuredProtocolSpec (families i.frame).exitShape
        (ResumeCycles.gathers off i route xs)))
      (rest : OracleTranscript (ResumeCycles.localTail i).spec),
    let slot := (GroupedSlots.slots (ResumeCycles.placement i) (reader i).program
      (RunSlots.closing off i route arg) xs).eval sheets t
    let later := (ResumeCycles.run off i route xs slot.2.1).eval slot.2.2 rest
    last = (slot.1 ++ later.1, later.2) ∧
    slot.2.2 = sheets ∧ RunSlots.Resumed off i route xs slot.2.1 slot.2.2 rest ∧
    slot.1.all VerifierCheck.holds = true ∧ later.1.all VerifierCheck.holds = true

private theorem cancel_checks (cs : List VerifierCheck) {a b : List VerifierCheck}
    (eq : cs ++ a = cs ++ b) : a = b := by
  induction cs with
  | nil => exact eq
  | cons _ _ ih => exact ih (List.cons.inj eq).2

private theorem cancel_prepend (outer : List VerifierCheck) {a b : RunSlots.Outcome}
    (eq : RunSlots.prepend i outer a = RunSlots.prepend i outer b) : a = b :=
  let kept := congrArg Prod.snd eq
  Prod.ext (cancel_checks outer (cancel_checks (OuterBind.frontChecks i) (congrArg Prod.fst eq)))
    kept

private theorem continued_iff (arg : RunSlots.Input i) (sheets : i.frame.Sheets)
    (outer : List VerifierCheck) (last : RunSlots.Outcome)
    (ev : RunSlots.Evaluated off i route arg sheets outer (RunSlots.prepend i outer last)) :
    (RunSlots.prepend i outer last).1.all VerifierCheck.holds = true ↔
      (OuterBind.frontChecks i).all VerifierCheck.holds = true ∧
      outer.all VerifierCheck.holds = true ∧ Continued off route i arg sheets last := by
  have split : (RunSlots.prepend i outer last).1.all VerifierCheck.holds = true ↔
      (OuterBind.frontChecks i).all VerifierCheck.holds = true ∧
      outer.all VerifierCheck.holds = true ∧ last.1.all VerifierCheck.holds = true := by
    simp only [RunSlots.prepend, List.all_append, Bool.and_eq_true]
  constructor
  · intro passed
    rcases ev with ⟨_, failed⟩ | ⟨xs, t, rest, facts⟩
    · exact (Bool.false_ne_true (failed.symm.trans passed)).elim
    obtain ⟨front, first, ok⟩ := split.mp passed
    refine ⟨front, first, xs, t, rest, ?_⟩
    intro slot later
    have eq : last = (slot.1 ++ later.1, later.2) := cancel_prepend i outer facts.1
    refine ⟨eq, facts.2.1, facts.2.2, (checks_append slot.1 later.1).mp ?_⟩
    exact (congrArg (fun r : RunSlots.Outcome => r.1.all VerifierCheck.holds = true) eq).mp ok
  · rintro ⟨front, first, xs, t, rest, facts⟩
    refine split.mpr ⟨front, first, ?_⟩
    exact (congrArg (fun r : RunSlots.Outcome => r.1.all VerifierCheck.holds = true)
      facts.1).mpr ((checks_append _ _).mpr facts.2.2.2)

/-- Exact acceptance at the first message and actual outer split. The stopped
branch is excluded by its false check, independently of the front or host. -/
theorem acceptance_iff :
    (Choreo.oracleVerifier (run off route)).validAcceptance (i, d) tr Set.univ ↔
      (OuterBind.frontChecks i).all VerifierCheck.holds = true ∧
      (host i d tr).1.all VerifierCheck.holds = true ∧
      Continued off route i (input i d tr) tr.1 (exchange off route i d tr) := by
  have eq := reader_eval off route i d tr
  have ev := (congrArg (RunSlots.Evaluated off i route (input i d tr) tr.1 (host i d tr).1)
    eq).mp (run_cases off route i d tr)
  refine (acceptance_checks_iff off route i d tr).trans ?_
  refine Iff.trans (iff_of_eq (congrArg
    (fun r : RunSlots.Outcome => r.1.all VerifierCheck.holds = true) eq)) ?_
  exact continued_iff off route i (input i d tr) tr.1 (host i d tr).1 (exchange off route i d tr) ev

end BinaryJoltQed.Piop.Composition.Epoch1.UnreservedVerifier
